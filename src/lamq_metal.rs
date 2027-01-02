//! LookAtMyQuant packs decoding on Metal ([`crate::lamq::gpu_plan`]): a [`DecodePlan`] of its own
//! that runs the pack model's one-token graph (`QwenModel::exp_gpu_graph`, built for a pack: the
//! folded weights' input transforms as `Op::Fold`s, the routed experts as placeholder
//! `Op::Experts`, no head).
//!
//! - The table-code linears (`lq_mv` in lamq_metal.metal) read their codes in place in the mapped
//!   layer files (wrapped once as buffers), their row scales and tables from a constants buffer;
//!   bf16 / f16 / f32 matrices (the router, the `nvfp4r` linears decoded at load, the steering
//!   file's few) take the same kernel.
//! - The other ops (norms, Gated DeltaNet, QSA attention, hyper-connections, the n-gram gate,
//!   routing, LoRA updates) take the backend's decode kernels (`dec_*`, `lora_*` of
//!   metal_decode.metal and metal_qsa.metal), bound as `MetalPlan` binds them.
//! - With every expert resident, one command buffer runs a step, including the routing and
//!   the selection of the descriptors from a permanent table for each layer.
//! - With demand-loaded experts, the step's command buffer is committed after the routing;
//!   the shared expert's gate and up projections go in a second one, which the device runs while
//!   the host reads the chosen experts back, takes the resident ones from the mapped layer file
//!   and reads the missing cold ones from the layer's cold file into the plan's cold-expert cache
//!   (a shared buffer), writes their descriptors and encodes the layer's expert dispatches
//!   (`lq_x*`) and the rest up to the next layer's routing.
//! - The head: each row bucket's input transform and matvec writing its rows of the logits.
//!
//! The KV caches stay authoritative on the host (as `MetalPlan`'s): device copies synced from the
//! host caches before a step, the step's new rows appended to the host caches after it; the
//! recurrent states are the host's memory wrapped in place (or, where wrapping copies, as in
//! the iOS Simulator, copied up and back).

use super::decode::{FastEnc, Fns};
use super::{Id, MetalBackend, Msg0, MsgNewBufLen, MsgU, MsgVoid};
use crate::ggml::GgmlType;
use crate::gpu::WeightRef;
use crate::gpu::decode::{DecodePlan, Ew, Graph, LinMode, Op, Slot, Step, View};
use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

const SRC: &str = concat!(include_str!("lamq_codes.metal"), include_str!("lamq_metal.metal"));

/// The plan's own kernels (`lq_*`).
struct Pipes {
    mv: Id,
    mv2: Id,
    /// `lq_mvt{1,2,4,8}`: the table in threadgroup memory, 1 to 8 rows a SIMD-group.
    mvt: [Id; 4],
    fold: Id,
    route: Id,
    xnv: Id,
    xgu: Id,
    xmid: Id,
    xdn: Id,
    xunf: Id,
    xsum: Id,
    /// The fused hyper-connection read (`lq_hca`, `lq_hcb`).
    hca: Id,
    hcb: Id,
    hca1: Id,
    hca2: Id,
    /// The prompt passes' experts (`lq_pgemm`, `lq_pcomb`).
    pgemm: Id,
    pnv_fold: Id,
    pnv: Id,
    pcomb: Id,
}
unsafe impl Send for Pipes {}
unsafe impl Sync for Pipes {}

fn pipes(be: &'static MetalBackend) -> Option<&'static Pipes> {
    static P: std::sync::OnceLock<Option<Pipes>> = std::sync::OnceLock::new();
    P.get_or_init(|| compile(be)).as_ref()
}

fn compile(be: &'static MetalBackend) -> Option<Pipes> {
    let o = &be.o;
    let lib = match super::libcache::library(o, be.device, SRC, false) {
        Ok(lib) => lib,
        Err(text) => {
            eprintln!("[LookAtMyQuant metal kernels: {text}]");
            return None;
        }
    };
    // Drop the library on every exit and any pipelines built before a
    // failure. The process-wide table keeps the completed set.
    let mut pending = Owned::new(be);
    pending.take(lib);
    let narrow = |sg: usize| super::libcache::library(o, be.device, &super::guard::narrow_src(SRC, sg), false).ok();
    let mut pipe = |name: &str| {
        super::guard::kernel_pipeline(o, be.device, &be.guard, lib, name, &narrow)
            .ok()
            .map(|p| pending.take(p))
    };
    let pipes = Pipes {
        mv: pipe("lq_mv")?,
        mv2: pipe("lq_mv2")?,
        mvt: [pipe("lq_mvt1")?, pipe("lq_mvt2")?, pipe("lq_mvt4")?, pipe("lq_mvt8")?],
        fold: pipe("lq_fold")?,
        route: pipe("lq_route")?,
        xnv: pipe("lq_xnv")?,
        xgu: pipe("lq_xgu")?,
        xmid: pipe("lq_xmid")?,
        xdn: pipe("lq_xdn")?,
        xunf: pipe("lq_xunf")?,
        xsum: pipe("lq_xsum")?,
        hca: pipe("lq_hca")?,
        hcb: pipe("lq_hcb")?,
        hca1: pipe("lq_hca1")?,
        hca2: pipe("lq_hca2")?,
        pgemm: pipe("lq_pgemm")?,
        pnv_fold: pipe("lq_pnv_fold")?,
        pnv: pipe("lq_pnv")?,
        pcomb: pipe("lq_pcomb")?,
    };
    pending.ids.truncate(1);
    Some(pipes)
}

/// Where a kernel argument lives.
#[derive(Clone, Copy, Debug)]
enum B {
    /// The activation arena, at a byte offset.
    A(usize),
    /// The constants buffer, at a byte offset.
    C(usize),
    /// A buffer of the plan's (a wrapped span, the tables), at a byte offset.
    W(Id, usize),
    /// The step's device copy of KV cache `i`: its keys (false) or values (true).
    Kv(usize, bool),
    /// The step's recurrent state `i`.
    St(usize),
}

/// A compiled op.
enum LOp {
    /// A dispatch with fixed arguments: the pipeline, the buffers and constant words by index,
    /// the threadgroups and their threads.
    D {
        pipe: Id,
        bufs: Vec<(B, usize)>,
        words: Vec<(Vec<u32>, usize)>,
        grid: (usize, usize),
        threads: usize,
    },
    /// `dec_qk_rope` (its position and RoPE row per step).
    QkRope {
        pipe: Id,
        qkv: usize,
        qo: usize,
        kv: usize,
        qn: B,
        kn: B,
        p: [u32; 16],
        cs: usize,
        threads: usize,
    },
    /// `dec_qsa_key`.
    QsaKey {
        pipe: Id,
        k: usize,
        kv: usize,
        w: B,
        p: [u32; 12],
        cs: usize,
    },
    /// `dec_qsa_score` then `dec_qsa_topk`, past `top` complete blocks.
    QsaSel {
        score: Id,
        topk: Id,
        q: usize,
        kv: usize,
        w: B,
        p: [u32; 8],
        cs: usize,
        scores: usize,
        sel: usize,
        top: usize,
        r: usize,
    },
    /// `dec_attn_{D}_{G}`, or `dec_attn_sel_{D}_{G}` over the positions QSA chose, then
    /// `dec_attn_combine` when the keys split.
    Attn {
        plain: Id,
        sel_pipe: Id,
        combine: Id,
        q: usize,
        out: usize,
        kv: usize,
        gate: Option<(usize, usize)>,
        nh: usize,
        nkv: usize,
        hd: usize,
        grp: usize,
        scale: f32,
        sel: usize,
        r: usize,
        top: usize,
    },
    /// The routing of a layer is in: its command buffer is committed (the host waits for it at
    /// the layer's [`LOp::Experts`]).
    RouteDone,
    /// A memory barrier: the dispatches after it see the writes of those before (the encoders
    /// are concurrent).
    Barrier,
    /// The routed experts of [`LamqPlan::layers`]`[i]` over `x` (arena offset), chosen in `sel`,
    /// into `y` (`add`: added).
    Experts {
        i: usize,
        x: usize,
        sel: usize,
        y: usize,
        add: bool,
    },
}

/// One MoE layer's experts as the plan reads them.
#[derive(Clone)]
struct LayerX {
    layer: usize,
    n: usize,
    k: usize,
    h: usize,
    inter: usize,
    /// The gate/up input signs in the constants.
    signs: usize,
    /// Per expert: resident (the descriptor's addresses resolved), or cold (its entry).
    hot: Vec<Option<[u64; 8]>>,
    kinds: Vec<[u32; 2]>,
    tabs: Vec<[u32; 2]>,
    cold: Vec<Option<crate::lamq::ColdDesc>>,
    /// The descriptors' place in the arena (k of [`XD_BYTES`]).
    xtab: usize,
    /// The table of all resident descriptors in the constants.
    all: usize,
    /// Some gate/up side is nvfp4r (`lq_xnv` then runs).
    nv: bool,
    /// The gate/up input transform runs before the routing mark (into `xs[0]`).
    prefolded: bool,
}

/// Bytes of a piece of a cold expert's read (`LamqPlan::read_slots`).
const READ_PIECE: usize = 128 << 10;

/// Rows a SIMD-group of the expert matvecs (`LQ_XR` in lamq_metal.metal).
const XR: usize = 4;

/// The device layout (`XD` in lamq_metal.metal) shared by decode and prompt passes.
#[repr(C)]
struct Descriptor {
    addr: [u64; 8],
    kinds: [u32; 2],
    tabs: [u32; 2],
    weight: f32,
    pad: u32,
}
const XD_BYTES: usize = std::mem::size_of::<Descriptor>();
const _: () = assert!(XD_BYTES == 88);

impl LayerX {
    fn descriptor(&self, x: usize, addr: [u64; 8], weight: f32) -> Descriptor {
        Descriptor {
            addr,
            kinds: self.kinds[x],
            tabs: self.tabs[x],
            weight,
            pad: 0,
        }
    }
}

/// The device cache of cold experts: slots of `slot` bytes in one shared buffer, least recently
/// used out.
struct ColdCache {
    buf: Id,
    base: usize,
    gpu: u64,
    slot: usize,
    slots: crate::lamq::slots::ExpertSlots,
    /// A prefetch started the next layer's pass (its experts' preparation takes the same clock).
    prefetched: bool,
    /// Slots read by a prefetch and not used yet; prefetched experts read and used since load.
    pf: Vec<bool>,
    pf_reads: u64,
    pf_used: u64,
}
unsafe impl Send for ColdCache {}

/// Reads the cold entries `need` (slot, expert, bytes) of layer `l` into their cache slots, in
/// parallel; false (the slots given up) if one failed.
fn read_slots_with(store: &crate::lamq::ColdStore, l: usize, need: &[(usize, usize, usize)], cache: &mut Option<ColdCache>) -> bool {
    let Some(c) = cache.as_ref() else {
        return false;
    };
    let ok = AtomicUsize::new(0);
    let (cbase, slots) = (c.base, &c.slots);
    // Pieces of READ_PIECE bytes, all of them in parallel (a layer's few entries would keep
    // most threads idle: memory copies from the page cache).
    let pieces: Vec<(usize, usize, usize, usize)> = need
        .iter()
        .flat_map(|&(s, x, n)| (0..n.div_ceil(READ_PIECE)).map(move |p| (s, x, p * READ_PIECE, READ_PIECE.min(n - p * READ_PIECE))))
        .collect();
    let run = |i: usize| {
        let (s, x, at, n) = pieces[i];
        // SAFETY: each read fills its own part of a slot of the cache buffer, which no command
        // buffer in flight reads (`claim` keeps the slots of the experts the device may be
        // running).
        let buf = unsafe { std::slice::from_raw_parts_mut((cbase + slots.offset(s) + at) as *mut u8, n) };
        if store.read_entry_at(l, x, at, buf).is_ok() {
            ok.fetch_add(1, Ordering::Relaxed);
        }
    };
    if pieces.len() == 1 {
        run(0);
    } else {
        crate::pool::run(pieces.len(), &run);
    }
    if ok.load(Ordering::Relaxed) == pieces.len() {
        return true;
    }
    // (Leave no slot claiming what it does not hold.)
    if let Some(c) = cache.as_mut() {
        c.slots.discard(need);
    }
    false
}

/// The plan's buffers the expert kernels use.
struct XBufs {
    arena: Id,
    consts: Id,
    tables: Id,
    /// See [`LamqPlan::xs`].
    xs: [usize; 5],
}

/// Encodes the routed experts of a layer of `dims` (`h`, `inter`, `k`) over arena `x` into `y`:
/// the gate/up input transform (signs at `signs` in the constants), then the expert kernels over
/// the `k` descriptors at arena `xtab` (`nv`: some gate/up side is nvfp4r).
#[allow(clippy::too_many_arguments)]
fn encode_experts(
    e: &FastEnc,
    pp: &Pipes,
    b: &XBufs,
    dims: (usize, usize, usize),
    signs: Option<usize>,
    nv: bool,
    xtab: usize,
    x: usize,
    y: usize,
    add: bool,
) {
    let (h, mi, k) = dims;
    let pr = |n_out: usize, n_in: usize| -> [u32; 8] {
        [
            n_out as u32,
            n_in as u32,
            k as u32,
            add as u32,
            (1.0 / ((2 * mi) as f32).sqrt()).to_bits(),
            (1.0 / (mi as f32).sqrt()).to_bits(),
            (1.0 / (h as f32).sqrt()).to_bits(),
            0,
        ]
    };
    let wv = |w: &[u32], i: usize| {
        let f = unsafe { std::slice::from_raw_parts(w.as_ptr() as *const f32, w.len()) };
        e.bytes_slice(f, i);
    };
    let [xr, gbuf, abuf, dbuf, xn] = b.xs;
    // The gate/up input transform (unless it ran before the routing mark).
    if let Some(signs) = signs {
        e.pipe(pp.fold);
        e.buf(b.arena, x, 0);
        e.buf(b.arena, xr, 1);
        e.buf(b.consts, signs, 2);
        wv(&[h as u32, h as u32, 1, (1.0 / (h as f32).sqrt()).to_bits()], 3);
        e.dispatch((1, 1), e.fit((h / 2).min(1024), 32));
        e.barrier();
    }
    if nv {
        e.pipe(pp.xnv);
        e.buf(b.arena, xtab, 0);
        e.buf(b.arena, x, 1);
        e.buf(b.arena, xn, 2);
        wv(&pr(2 * mi, h), 3);
        e.dispatch(((h / 16).div_ceil(64), k), 64);
        e.barrier();
    }
    e.pipe(pp.xgu);
    e.buf(b.arena, xtab, 0);
    e.buf(b.tables, 0, 1);
    e.buf(b.arena, xr, 2);
    e.buf(b.arena, gbuf, 3);
    wv(&pr(2 * mi, h), 4);
    e.buf(b.arena, xn, 5);
    e.dispatch(((2 * mi).div_ceil(8 * XR), k), 256);
    e.barrier();
    e.pipe(pp.xmid);
    e.buf(b.arena, xtab, 0);
    e.buf(b.arena, gbuf, 1);
    e.buf(b.arena, abuf, 2);
    wv(&pr(mi, 2 * mi), 3);
    e.dispatch((k, 1), e.fit(mi.min(1024), 32));
    e.barrier();
    e.pipe(pp.xdn);
    e.buf(b.arena, xtab, 0);
    e.buf(b.tables, 0, 1);
    e.buf(b.arena, abuf, 2);
    e.buf(b.arena, dbuf, 3);
    wv(&pr(h, mi), 4);
    e.dispatch((h.div_ceil(8 * XR), k), 256);
    e.barrier();
    e.pipe(pp.xunf);
    e.buf(b.arena, xtab, 0);
    e.buf(b.arena, dbuf, 1);
    wv(&pr(h, mi), 2);
    e.dispatch((k, 1), e.fit((h / 2).min(1024), 32));
    e.barrier();
    e.pipe(pp.xsum);
    e.buf(b.arena, xtab, 0);
    e.buf(b.arena, dbuf, 1);
    e.buf(b.arena, y, 2);
    wv(&pr(h, mi), 3);
    e.dispatch_flat(h, 1, 256);
    e.barrier();
}

/// A step's device KV copy.
struct KvMirror {
    k: Id,
    v: Id,
    cap: usize,
    synced: usize,
}

/// A recurrent state's host address and length, and its device buffer (with the state's offset in
/// it) and whether that is the host memory itself (else a copy).
type StateBuf = (usize, usize, Option<(Id, usize, bool)>);

/// The plan's state in a session's [`Slot`].
struct LamqSlot {
    plan: usize,
    kv: Vec<KvMirror>,
    states: Vec<StateBuf>,
    release: (MsgVoid, super::Sel),
    /// A step of the session failed once the device had started on it
    /// ([`slot_take_failed`]): the recurrent states it updates in place may hold a part of it.
    failed: bool,
}

/// [`crate::gpu::decode::Slot::take_failed`] for a pack's slot (false for another's).
pub(crate) fn slot_take_failed(s: &mut (dyn std::any::Any + Send + Sync)) -> bool {
    s.downcast_mut::<LamqSlot>().is_some_and(|m| std::mem::take(&mut m.failed))
}
unsafe impl Send for LamqSlot {}
unsafe impl Sync for LamqSlot {}

impl Drop for LamqSlot {
    fn drop(&mut self) {
        let (void, rel) = self.release;
        for m in &self.kv {
            for b in [m.k, m.v] {
                if !b.is_null() {
                    unsafe { void(b, rel) };
                }
            }
        }
        for (_, _, b) in &self.states {
            if let Some((id, _, _)) = b {
                unsafe { void(*id, rel) };
            }
        }
    }
}

static PLAN_IDS: AtomicUsize = AtomicUsize::new(1);

/// A pack model's decode plan (see the module's documentation).
pub(crate) struct LamqPlan {
    be: &'static MetalBackend,
    f: Fns,
    id: usize,
    arena: Id,
    consts: Id,
    /// Objects kept until the plan and its registered prompt entries are gone.
    _owned: Owned,
    /// All buffers the expert kernels reach through addresses.
    res: Vec<Id>,
    tables: Id,
    ops: Vec<LOp>,
    kv: Vec<(usize, usize)>,
    states: Vec<usize>,
    input: (usize, usize),
    input2: Option<(usize, usize)>,
    hidden: (usize, usize),
    capture: Option<(usize, usize)>,
    logits: (usize, usize),
    /// Head ops (after `ops`), when the step wants logits.
    head: Vec<LOp>,
    strengths: Vec<crate::lora::Strength>,
    strengths_off: usize,
    layers: Vec<LayerX>,
    /// Expert scratch in the arena: the rotated input, gate/up outputs, activations, down
    /// outputs, the nvfp4r gate/up sides' inputs.
    xs: [usize; 5],
    /// Attention partials in the arena.
    part: usize,
    cold: Option<std::sync::Arc<crate::lamq::ColdStore>>,
    _allocation: Option<crate::lamq::slots::Allocation>,
    cache: Arc<Mutex<Option<ColdCache>>>,
    /// Steps run one at a time (one arena).
    busy: Mutex<()>,
    pipes: &'static Pipes,
    /// All experts resident: a flag in the arena for a bad selection.
    route_error: Option<usize>,
    /// The device signals `ev_route` when a layer's routing is done, the host `ev_ready` when
    /// its experts are prepared (shared events: the step's command buffers are all committed
    /// ahead and wait on the device); `ev_next`: the next step's first value.
    ev_route: Id,
    ev_ready: Id,
    ev_next: std::sync::atomic::AtomicU64,
    /// The layer (in `layers`) and routing selection (arena) of each `LOp::Experts`, in order,
    /// and where the next one's predicted experts are.
    xorder: Vec<(usize, usize, Option<usize>)>,
    /// Pipelines' names (`OXINFER_LAMQ_PROFILE`).
    names: HashMap<usize, String>,
}
unsafe impl Send for LamqPlan {}
unsafe impl Sync for LamqPlan {}

impl Drop for LamqPlan {
    fn drop(&mut self) {
        // (Before the buffers go: no prompt pass reads them after this.)
        PROMPTS.lock().unwrap_or_else(|e| e.into_inner()).retain(|e| e.plan != self.id);
    }
}

fn words<T>(v: &T) -> Vec<u32> {
    let n = std::mem::size_of::<T>();
    debug_assert!(n.is_multiple_of(4));
    // SAFETY: plain-old-data parameter structs of 4-byte fields.
    unsafe { std::slice::from_raw_parts(v as *const T as *const u32, n / 4) }.to_vec()
}

/// `OXINFER_LAMQ_SHARED_FIRST=0`: the shared expert's down projection after the routed experts
/// (comparisons).
fn shared_first_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("OXINFER_LAMQ_SHARED_FIRST").map_or(true, |v| v != "0"))
}

/// `OXINFER_LAMQ_FUSE_HC=0`: the hyper-connection reads as their graph ops (comparisons).
fn fuse_hc_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("OXINFER_LAMQ_FUSE_HC").map_or(true, |v| v != "0"))
}

/// `[HcPost]`, the per-stream norms of a hyper-connection read and its down projection's input
/// transform (`ops` from the first) as one `lq_hca`: the ops it takes, the op, its access.
#[allow(clippy::type_complexity)]
fn hc_a(bd: &mut Build, pipes: &Pipes, ops: &[Op], byte: &dyn Fn(View) -> usize) -> Option<(usize, Vec<(LOp, Access)>)> {
    let (post, at) = match ops.first()? {
        Op::HcPost { x, y, inj, n, hc } => (Some((*x, *y, *inj, *n, *hc)), 1),
        _ => (None, 0),
    };
    let Op::Norm {
        x: x0,
        out: o0,
        n: h,
        rows: 1,
        add: false,
        eps,
        pre,
        w: Some(w0),
        ..
    } = ops.get(at)?
    else {
        return None;
    };
    if *pre != 1.0 || w0.len() != *h {
        return None;
    }
    // hc norms over consecutive streams of one buffer, their weights consecutive rows.
    let mut hc = 1;
    while let Some(Op::Norm {
        x,
        out,
        n,
        rows: 1,
        add: false,
        eps: e2,
        pre: 1.0,
        w: Some(w),
        ..
    }) = ops.get(at + hc)
    {
        if *n != *h || e2 != eps || *x != x0.at(hc * h) || *out != o0.at(hc * h) || w.as_ptr() as usize != w0.as_ptr() as usize + 4 * hc * h
        {
            break;
        }
        hc += 1;
    }
    let n = hc * h;
    let Some(Op::Fold {
        x: fx,
        out: xf,
        n: fnn,
        fold,
    }) = ops.get(at + hc)
    else {
        return None;
    };
    if *fx != *o0
        || *fnn != n
        || n == 0
        || n > 8192
        || hc > 8
        || !fold.block.is_power_of_two()
        || fold.perm.is_some()
        || fold.regular
        || fold.signs.len() != n
        || !n.is_multiple_of(fold.block)
    {
        return None;
    }
    let e = n / n.min(1024);
    if !n.is_multiple_of(n.min(1024)) || !h.is_multiple_of(e * 32) {
        return None;
    }
    if let Some((px, _, _, pn, phc)) = post
        && (px != *x0 || pn != *h || phc != hc)
    {
        return None;
    }
    // SAFETY: the norms' weights are one slice of the model's (consecutive rows, checked).
    let wall = unsafe { std::slice::from_raw_parts(w0.as_ptr(), n) };
    let (wo, so) = (bd.cst(wall), bd.cst(&fold.signs));
    let (xo, no, fo) = (byte(*x0), byte(*o0), byte(*xf));
    let (yo, io) = post.map_or((xo, xo), |(_, y, inj, _, _)| (byte(y), byte(inj)));
    #[repr(C)]
    struct Hca {
        h: u32,
        hc: u32,
        post: u32,
        eps: f32,
        fscale: f32,
        block: u32,
        _p: [u32; 2],
    }
    let bufs = vec![
        (B::A(xo), 0),
        (B::A(yo), 1),
        (B::A(io), 2),
        (B::C(wo), 3),
        (B::C(so), 4),
        (B::A(no), 5),
        (B::A(fo), 6),
    ];
    let pw = vec![(
        words(&Hca {
            h: *h as u32,
            hc: hc as u32,
            post: post.is_some() as u32,
            eps: *eps,
            fscale: 1.0 / (fold.block as f32).sqrt(),
            block: fold.block as u32,
            _p: [0; 2],
        }),
        7,
    )];
    // More than a threadgroup's 1024 values: two stages (`lq_hca1`, `lq_hca2`), the transform's
    // stages within blocks of 1024 then across them.
    if crate::lamq::split_hc_read(*h, n, fold.block) {
        let mut a1 = Access {
            rd: vec![(xo, xo + 4 * n)],
            wr: vec![(no, no + 4 * n), (fo, fo + 4 * n)],
            ..Default::default()
        };
        let mut a2 = Access {
            rd: vec![(fo, fo + 4 * n)],
            wr: vec![(fo, fo + 4 * n)],
            ..Default::default()
        };
        if post.is_some() {
            for a in [&mut a1, &mut a2] {
                a.rd.push((yo, yo + 4 * h));
                a.rd.push((io, io + 4 * hc));
            }
            a2.rd.push((xo, xo + 4 * n));
            a2.wr.push((xo, xo + 4 * n));
        }
        let o1 = LOp::D {
            pipe: pipes.hca1,
            bufs: bufs.clone(),
            words: pw.clone(),
            grid: (n / 1024, 1),
            threads: 1024,
        };
        let o2 = LOp::D {
            pipe: pipes.hca2,
            bufs,
            words: pw,
            grid: (4, 1),
            threads: 256,
        };
        return Some((at + hc + 1, vec![(o1, a1), (o2, a2)]));
    }
    let op = LOp::D {
        pipe: pipes.hca,
        bufs,
        words: pw,
        grid: (1, 1),
        threads: 1024,
    };
    let mut a = Access {
        rd: vec![(xo, xo + 4 * n)],
        wr: vec![(no, no + 4 * n), (fo, fo + 4 * n)],
        ..Default::default()
    };
    if post.is_some() {
        a.rd.push((yo, yo + 4 * h));
        a.rd.push((io, io + 4 * hc));
        a.wr.push((xo, xo + 4 * n));
    }
    Some((at + hc + 1, vec![(op, a)]))
}

/// The rest of a hyper-connection read after its down projection: the SiLU of the scaled
/// projection, the up projection's input transform, the up projection and the streams' gated mix
/// (`Op::Ew`, `Op::Fold`, `Op::Linear`, `Op::HcPre`, from the first of `ops`) as one `lq_hcb`.
fn hc_b(bd: &mut Build, pipes: &Pipes, ops: &[Op], byte: &dyn Fn(View) -> usize) -> Option<(usize, LOp, Access)> {
    let [
        Op::Ew {
            kind: Ew::SiluScale(act),
            a: lo,
            b: None,
            out: lo2,
            n: lr,
        },
        Op::Fold {
            x: fx,
            out: f2,
            n: fnn,
            fold,
        },
        Op::Linear {
            w,
            w2: None,
            n_out,
            n_in,
            x: lx,
            y: gate,
            mode: LinMode::Store,
            ..
        },
        Op::HcPre {
            gate: g2,
            xn,
            out,
            n: h,
            hc,
        },
        ..,
    ] = ops
    else {
        return None;
    };
    if lo != lo2 || fx != lo || fnn != lr || lx != f2 || n_in != lr || *n_out != hc * h || g2 != gate || *lr > 1024 {
        return None;
    }
    if fold.perm.is_some() || fold.regular || fold.signs.len() != *lr || !lr.is_multiple_of(fold.block) || !lr.is_multiple_of(32) {
        return None;
    }
    let (code, data, sc, rb) = weight(bd, w, *n_out, *n_in)?;
    if code == 300 {
        return None;
    }
    let so = bd.cst(&fold.signs);
    let (loo, xno, oo) = (byte(*lo), byte(*xn), byte(*out));
    #[repr(C)]
    struct Hcb {
        h: u32,
        hc: u32,
        lr: u32,
        kind: u32,
        rb: u32,
        has_scale: u32,
        block: u32,
        has_signs: u32,
        fscale: f32,
        act: f32,
        _p: [u32; 2],
    }
    let op = LOp::D {
        pipe: pipes.hcb,
        bufs: vec![
            (data, 0),
            (B::C(sc.unwrap_or(0)), 1),
            (B::A(loo), 2),
            (B::A(xno), 3),
            (B::A(oo), 4),
            (B::C(so), 5),
        ],
        words: vec![(
            words(&Hcb {
                h: *h as u32,
                hc: *hc as u32,
                lr: *lr as u32,
                kind: code,
                rb: rb as u32,
                has_scale: sc.is_some() as u32,
                block: fold.block as u32,
                has_signs: 1,
                fscale: 1.0 / (fold.block as f32).sqrt(),
                act: *act,
                _p: [0; 2],
            }),
            6,
        )],
        grid: (h.div_ceil(8), 1),
        threads: 256,
    };
    let a = Access {
        rd: vec![(loo, loo + 4 * lr), (xno, xno + 4 * hc * h)],
        wr: vec![(oo, oo + 4 * h)],
        ..Default::default()
    };
    Some((4, op, a))
}

/// `OXINFER_LAMQ_PREFETCH=0`: no prediction of the next layer's experts (comparisons).
fn prefetch_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("OXINFER_LAMQ_PREFETCH").map_or(true, |v| v != "0"))
}

/// `OXINFER_LAMQ_FUSE=1`: folds done by the linears' kernels (comparisons).
fn fuse_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("OXINFER_LAMQ_FUSE").is_ok_and(|v| v != "0"))
}

/// `OXINFER_LAMQ_TRACE=1`: every step's times on stderr.
fn trace() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("OXINFER_LAMQ_TRACE").is_some_and(|v| v != "0"))
}

fn norm_threads(n: usize) -> usize {
    n.div_ceil(8).next_multiple_of(32).clamp(32, 1024)
}

/// The kernel's code for a weight's kind (see lamq_metal.metal).
fn kind_code(k: GgmlType) -> Option<u32> {
    Some(match k {
        GgmlType::RTR1 => 1,
        GgmlType::RTR2 => 2,
        GgmlType::RTR3 => 3,
        GgmlType::RTR4 => 4,
        GgmlType::LM4 => 104,
        GgmlType::LM5 => 105,
        GgmlType::LM6 => 106,
        GgmlType::LM8 => 108,
        GgmlType::BF16 => 200,
        GgmlType::F16 => 201,
        GgmlType::F32 => 202,
        GgmlType::NVFP4 => 300,
        _ => return None,
    })
}

/// Every retained object goes here as it is created. A failed build
/// (including a partially allocated cache) releases the same objects
/// as dropping a finished plan.
struct Owned {
    be: &'static MetalBackend,
    ids: Vec<Id>,
    /// Drop releases the Metal views before these files are unmapped.
    #[cfg(target_os = "macos")]
    files: Vec<memmap2::Mmap>,
}

impl Owned {
    fn new(be: &'static MetalBackend) -> Self {
        Self {
            be,
            ids: Vec::new(),
            #[cfg(target_os = "macos")]
            files: Vec::new(),
        }
    }

    fn take(&mut self, id: Id) -> Id {
        if !id.is_null() {
            self.ids.push(id);
        }
        id
    }

    fn buffer(&mut self, bytes: usize) -> Option<Id> {
        new_buffer(self.be, bytes).map(|id| self.take(id))
    }
}

impl Drop for Owned {
    fn drop(&mut self) {
        let release: MsgVoid = self.be.o.msg_send();
        for &id in &self.ids {
            // SAFETY: one release for each retained result of a new* call.
            unsafe { release(id, self.be.sels.release) };
        }
    }
}

/// What the build accumulates.
struct Build<'b> {
    owned: Owned,
    be: &'static MetalBackend,
    consts: Vec<u8>,
    /// Constants already copied, by address and length.
    seen: HashMap<(usize, usize), usize>,
    spans: Vec<(usize, usize, Id, usize)>,
    tables: Vec<f32>,
    table_at: HashMap<usize, u32>,
    _p: std::marker::PhantomData<&'b ()>,
}

impl Build<'_> {
    fn new(be: &'static MetalBackend) -> Self {
        Self {
            be,
            owned: Owned::new(be),
            consts: vec![0u8; 16],
            seen: HashMap::new(),
            spans: Vec::new(),
            tables: Vec::new(),
            table_at: HashMap::new(),
            _p: std::marker::PhantomData,
        }
    }

    /// Copies `v` into the constants (once per slice): its byte offset.
    fn cst(&mut self, v: &[f32]) -> usize {
        // SAFETY: f32s as bytes.
        let b = unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) };
        self.cst_bytes(b)
    }
    /// [`Self::cst`] of a temporary (never shared by address).
    fn cst_owned(&mut self, v: &[f32]) -> usize {
        let o = self.consts.len().next_multiple_of(16);
        self.consts.resize(o, 0);
        for x in v {
            self.consts.extend_from_slice(&x.to_le_bytes());
        }
        o
    }
    fn cst_u32(&mut self, v: &[u32]) -> usize {
        let b = unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) };
        self.cst_bytes(b)
    }
    fn cst_bytes(&mut self, b: &[u8]) -> usize {
        let key = (b.as_ptr() as usize, b.len());
        if let Some(&o) = self.seen.get(&key) {
            return o;
        }
        let o = self.consts.len().next_multiple_of(16);
        self.consts.resize(o, 0);
        self.consts.extend_from_slice(b);
        self.seen.insert(key, o);
        o
    }
    /// The buffer and offset of `len` bytes at `ptr` (inside a wrapped span, else wrapped now).
    fn wrapped(&mut self, ptr: usize, len: usize) -> Option<B> {
        if let Some(s) = self.spans.iter().find(|s| ptr >= s.0 && ptr + len <= s.1) {
            return Some(B::W(s.2, ptr - s.0 + s.3));
        }
        let (id, off) = self.be.wrap_raw(ptr as *const u8, len)?;
        self.spans.push((ptr, ptr + len, self.owned.take(id), off));
        Some(B::W(id, off))
    }
    /// A slice of floats the kernels read: copied when small, else wrapped in place.
    fn floats(&mut self, v: &[f32]) -> Option<B> {
        if v.len() * 4 < 1 << 16 {
            return Some(B::C(self.cst(v)));
        }
        self.wrapped(v.as_ptr() as usize, v.len() * 4)
    }
    /// The offset (floats) of the table at `addr` (`n` floats) in the tables buffer.
    fn table(&mut self, addr: usize, n: usize) -> u32 {
        if let Some(&o) = self.table_at.get(&addr) {
            return o;
        }
        let o = self.tables.len() as u32;
        // SAFETY: the pack's tables live as long as the model (the plan's owner).
        self.tables
            .extend_from_slice(unsafe { std::slice::from_raw_parts(addr as *const f32, n) });
        self.table_at.insert(addr, o);
        o
    }
}

/// A shared buffer of `bytes` (at least 16).
fn new_buffer(be: &MetalBackend, bytes: usize) -> Option<Id> {
    let new_len: MsgNewBufLen = be.o.msg_send();
    let b = unsafe { new_len(be.device, be.sels.new_buffer_len, bytes.max(16), 0) };
    (!b.is_null()).then_some(b)
}

/// Space left for a cold-expert buffer after the system and session reserves.
/// A shared device must fit both the process and the Metal working set.
fn cache_room(be: &MetalBackend) -> usize {
    use crate::gpu::Backend;
    let free = crate::platform::free_memory()
        .into_iter()
        .chain(crate::platform::process_available_memory())
        .min()
        .unwrap_or(0)
        .saturating_sub(crate::platform::memory_reserve());
    let working = be
        .working_set()
        .zip(be.allocated_memory())
        .map_or(free, |(limit, used)| limit.saturating_sub(used));
    let size: MsgU = be.o.msg_send();
    let max = unsafe { size(be.device, be.o.sel(c"maxBufferLength")) };
    free.min(working).saturating_sub(1 << 30).min(max) as usize
}

/// Keep half the available room free even when the requested budget
/// is larger. A numeric limit covers all the pages Metal would wrap.
#[cfg(target_os = "macos")]
fn mapping_limit(policy: crate::lamq::GpuCache, room: usize) -> usize {
    use crate::lamq::GpuCache;
    match policy {
        GpuCache::MiB(mb) => mb.saturating_mul(1 << 20).min(room / 2),
        GpuCache::Auto | GpuCache::All => room / 2,
    }
}

/// On a Mac with plenty of room, reuse files in the page cache.
/// Only an explicit request for all experts can fill missing pages.
/// Keep at least half the remaining room free. An unaligned entry,
/// a missing page after read-ahead or a refused view declines the mapping.
#[cfg(target_os = "macos")]
fn cached_files(
    bd: &mut Build,
    store: &Arc<crate::lamq::ColdStore>,
    layers: &mut [LayerX],
    room: usize,
    policy: crate::lamq::GpuCache,
) -> Option<(Vec<Id>, crate::lamq::slots::Allocation)> {
    let limit = mapping_limit(policy, room);
    if limit == 0 || crate::platform::memory_pressure().is_some_and(|p| p >= 2) {
        return None;
    }
    // Skip even the page-cache probes on small demand caches. The exact
    // check below includes file padding and per-buffer page rounding.
    let payload = layers
        .iter()
        .flat_map(|l| l.cold.iter().flatten())
        .try_fold(0usize, |n, cd| n.checked_add(cd.nbytes))?;
    if payload > limit {
        return None;
    }
    let mut maps = Vec::new();
    let mut missing = Vec::new();
    let (mut bytes, mut count) = (0usize, 0usize);
    for (i, lx) in layers.iter().enumerate() {
        if lx.cold.iter().all(Option::is_none) {
            continue;
        }
        let (map, file) = store.cold_mapping(lx.layer)?;
        bytes = bytes.checked_add(map.len().checked_next_multiple_of(crate::quant::PAGE)?)?;
        if bytes > limit {
            return None;
        }
        let mut data = 0usize;
        let first = count;
        for cd in lx.cold.iter().flatten() {
            let off = usize::try_from(cd.offset).ok()?;
            if !off.is_multiple_of(16) || off.checked_add(cd.nbytes)? > map.len() {
                return None;
            }
            count += 1;
            data = data.checked_add(cd.nbytes)?;
        }
        if !crate::stream::mapped_in_memory(&map) {
            // Do not read a sparse or oversized layer to get a few
            // entries. The split format aligns each entry to 4 KiB.
            let n = count - first;
            if policy != crate::lamq::GpuCache::All || map.len() > data.checked_add(n.checked_mul(4096)?)? {
                return None;
            }
            missing.push((maps.len(), file, n, data));
        }
        maps.push((i, map));
    }
    // All files and entries have passed the space and layout checks.
    // Read layer files in parallel and count expert bytes without padding.
    if !missing.is_empty() {
        let workers = missing.len().min(8);
        crate::pool::run(workers, &|j| {
            for &(i, file, entries, data) in missing.iter().skip(j).step_by(workers) {
                crate::stream::preload_mapping(file, &maps[i].1);
                store.preload.note(0, entries as u64, data as u64);
            }
        });
        // A hint can fail or displace earlier pages. Check every file
        // once more before publishing the views.
        if crate::platform::memory_pressure().is_some_and(|p| p >= 2) || maps.iter().any(|(_, map)| !crate::stream::mapped_in_memory(map)) {
            return None;
        }
    }
    // Build all views before publishing any device addresses. On failure
    // release the views before the maps and leave every layer untouched.
    let mut views = Owned::new(bd.be);
    for (_, map) in &maps {
        let (id, off) = bd.be.wrap_raw(map.as_ptr(), map.len())?;
        views.take(id);
        if off != 0 || Fns::new(bd.be).contents(id).cast_const() != map.as_ptr() {
            return None;
        }
    }
    for ((i, map), &id) in maps.into_iter().zip(&views.ids) {
        bd.owned.files.push(map);
        let gpu = bd.be.buffer_gpu_address(id);
        let lx = &mut layers[i];
        for (e, cd) in lx.cold.iter().enumerate() {
            if let Some(cd) = cd {
                lx.hot[e] = Some(expert_addrs(gpu + cd.offset, cd));
            }
        }
    }
    let ids = views.ids.clone();
    bd.owned.ids.append(&mut views.ids);
    store.trim();
    Some((ids, crate::lamq::slots::Allocation::new(store, bytes, count, true)))
}

/// Load a split pack's cold weights once into a compact shared buffer. Each
/// entry is page aligned. Each layer then uses the same descriptors as a
/// whole pack. Keep demand loading if the buffer does not fit.
fn preload(
    bd: &mut Build,
    store: &Arc<crate::lamq::ColdStore>,
    layers: &mut [LayerX],
    room: usize,
) -> Result<Option<(Id, crate::lamq::slots::Allocation)>, String> {
    let mut entries = Vec::new();
    let mut bytes = 0usize;
    let mut read = 0usize;
    for (i, lx) in layers.iter().enumerate() {
        for (e, cd) in lx.cold.iter().enumerate() {
            let Some(cd) = cd else { continue };
            let Some(len) = cd.nbytes.checked_next_multiple_of(4096) else {
                return Ok(None);
            };
            if len > room - bytes {
                return Ok(None);
            }
            entries.push((i, lx.layer, e, bytes, cd.nbytes));
            bytes += len;
            read += cd.nbytes;
        }
    }
    let Some(buf) = bd.owned.buffer(bytes) else { return Ok(None) };
    let base = Fns::new(bd.be).contents(buf) as usize;
    let gpu = bd.be.buffer_gpu_address(buf);
    let failed = std::sync::atomic::AtomicBool::new(false);
    crate::pool::run(entries.len(), &|j| {
        let (_, layer, e, at, len) = entries[j];
        // SAFETY: the checked offsets above assign disjoint subranges of
        // the buffer. No pass uses this plan before construction finishes.
        let dest = unsafe { std::slice::from_raw_parts_mut((base + at) as *mut u8, len) };
        if store.read_entry_at(layer, e, 0, dest).is_err() {
            failed.store(true, Ordering::Relaxed);
        }
    });
    if failed.into_inner() {
        return Err("reading cold expert weights for preload".into());
    }
    for &(i, _, e, at, _) in &entries {
        let lx = &mut layers[i];
        lx.hot[e] = Some(expert_addrs(gpu + at as u64, lx.cold[e].as_ref().unwrap()));
    }
    store.preload.note(0, entries.len() as u64, read as u64);
    store.trim();
    Ok(Some((buf, crate::lamq::slots::Allocation::new(store, bytes, entries.len(), true))))
}

/// The plan of `m`'s graph `g` (see [`crate::lamq::gpu_plan`]); None when something in it is not
/// supported (the CPU then decodes).
pub(crate) fn plan(be: &'static MetalBackend, m: &crate::qwen::QwenModel<'_>, g: &Graph<'_>) -> Option<Box<dyn DecodePlan>> {
    let debug = std::env::var_os("OXINFER_GPU_PLAN_DEBUG").is_some();
    match build(be, m, g) {
        Ok(p) => Some(Box::new(p)),
        Err(why) => {
            if debug {
                eprintln!("[LookAtMyQuant metal plan: {why}]");
            }
            None
        }
    }
}

fn build(be: &'static MetalBackend, m: &crate::qwen::QwenModel<'_>, g: &Graph<'_>) -> Result<LamqPlan, String> {
    let pipes = pipes(be).ok_or("its kernels did not compile")?;
    let head = m.lamq_head.as_ref().ok_or("not a pack")?;
    let names: std::cell::RefCell<HashMap<usize, String>> = Default::default();
    let named = |n: &str| {
        let p = be.named_pipeline(n).ok_or_else(|| format!("no kernel {n}"))?;
        names.borrow_mut().entry(p as usize).or_insert_with(|| n.to_owned());
        Ok(p)
    };
    let mut bd = Build::new(be);
    // The pack's mapped files, wrapped once.
    for &(a, l) in head.spans() {
        if let Some((id, off)) = be.wrap_raw(a as *const u8, l) {
            bd.spans.push((a, a + l, bd.owned.take(id), off));
        }
    }
    // The arena: the graph's buffers, then the plan's.
    let mut off = Vec::with_capacity(g.bufs.len());
    let mut at = 0usize;
    for &n in &g.bufs {
        off.push(at);
        at += (n * 4).next_multiple_of(256);
    }
    let mut take = |bytes: usize| {
        let o = at;
        at += bytes.next_multiple_of(256);
        o
    };
    let byte = |v: View| off[v.buf] + v.off * 4;
    let (vocab, cols) = head.shape();
    let logits = take(vocab * 4);
    let head_x = take(head.buckets().len() * cols * 4);
    // Experts: the scratch of the widest layer.
    let mut moe: Vec<&crate::lamq::Experts> = Vec::new();
    for l in &m.layers {
        if let crate::qwen::Ffn::Moe(crate::qwen::Moe { lamq: Some(e), .. }) = &l.ffn {
            moe.push(e);
        }
    }
    let (mut kx, mut hx, mut ix) = (1, 1, 1);
    for e in &moe {
        (kx, hx, ix) = (kx.max(e.top_k), hx.max(e.hidden()), ix.max(e.inter));
    }
    let xs = [
        take(hx * 4),
        take(kx * 2 * ix * 4),
        take(kx * ix * 4),
        take(kx * hx * 4),
        take(kx * hx * 4),
    ];
    let strengths_off = take(g.strengths.len().max(1) * 4);
    // (Attention partials: up to 64 splits of the widest attention.)
    let mut part_floats = 1;
    for op in &g.ops {
        if let Op::AttendSel { nh, hd, .. } = *op {
            part_floats = part_floats.max(nh * 64 * (hd + 2));
        }
    }
    let part = take(part_floats * 4);
    let xtab0 = take(moe.len() * kx * XD_BYTES);
    // The predicted experts: logits scratch, each layer's predicted k ids and weights.
    let plog = take(4 * moe.iter().map(|e| e.n).max().unwrap_or(1));
    let psel0 = take(moe.len() * 2 * kx * 4);
    let mut pred: Vec<Option<usize>> = vec![None; moe.len()];
    // The layers' experts.
    let mut layers = Vec::with_capacity(moe.len());
    let mut cold_store = None;
    for (i, e) in moe.iter().enumerate() {
        let (h, mi) = (e.hidden(), e.inter);
        if 2 * mi > 2048 || h > 4096 || !h.is_power_of_two() || !mi.is_power_of_two() || e.top_k > 32 {
            return Err(format!("experts of {h} x {mi}"));
        }
        let signs = bd.cst(e.gu_in_signs());
        let (mut hot, mut kinds, mut tabs, mut cold) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for x in 0..e.n {
            let tl = |k: GgmlType| crate::lamq::table_len(k);
            let desc = if e.is_hot(x) {
                let d = e
                    .gpu_hot(x)
                    .ok_or_else(|| format!("layer {}: expert {x} in a format the plan does not take", e.layer()))?;
                let mut a = [0u64; 8];
                // (codes, scales, input signs, output signs or the nvfp4r factor) per side.
                let lens = |s: &crate::lamq::XSide, m: usize, n: usize| -> [usize; 4] {
                    if s.kind == GgmlType::NVFP4 {
                        [m * n / 2, m * n / 16, 16, 4]
                    } else {
                        [m * s.kind.row_bytes(n), 2 * m, n / 8, m / 8]
                    }
                };
                let (lg, ld) = (lens(&d.gu, 2 * mi, h), lens(&d.dn, h, mi));
                let parts = [
                    (d.gu.codes, lg[0]),
                    (d.gu.scales, lg[1]),
                    (d.gu.s_in, lg[2]),
                    (d.gu.s_out, lg[3]),
                    (d.dn.codes, ld[0]),
                    (d.dn.scales, ld[1]),
                    (d.dn.s_in, ld[2]),
                    (d.dn.s_out, ld[3]),
                ];
                for (j, &(p, len)) in parts.iter().enumerate() {
                    if p == 0 {
                        continue;
                    }
                    let Some(B::W(id, o)) = bd.wrapped(p, len) else {
                        return Err("an expert's memory could not be wrapped".into());
                    };
                    a[j] = be.buffer_gpu_address(id) + o as u64;
                }
                hot.push(Some(a));
                cold.push(None);
                d
            } else {
                let store = e.cold_store().ok_or("cold experts without a cold store")?;
                cold_store.get_or_insert_with(|| store.clone());
                let c = store
                    .gpu_desc(e.layer(), x)
                    .ok_or_else(|| format!("layer {}: cold expert {x} in a format the plan does not take", e.layer()))?;
                hot.push(None);
                cold.push(Some(c));
                c.x
            };
            kinds.push([
                kind_code(desc.gu.kind).ok_or("expert kind")?,
                kind_code(desc.dn.kind).ok_or("expert kind")?,
            ]);
            let mut tab = |s: &crate::lamq::XSide| {
                if s.kind == GgmlType::NVFP4 {
                    0
                } else {
                    bd.table(s.table, tl(s.kind))
                }
            };
            tabs.push([tab(&desc.gu), tab(&desc.dn)]);
        }
        let nv = kinds.iter().any(|k: &[u32; 2]| k[0] == 300);
        layers.push(LayerX {
            layer: e.layer(),
            n: e.n,
            k: e.top_k,
            h,
            inter: mi,
            signs,
            hot,
            kinds,
            tabs,
            nv,
            prefolded: false,
            cold,
            xtab: xtab0 + i * kx * XD_BYTES,
            all: 0,
        });
    }
    use crate::lamq::GpuCache;
    let policy = cold_store.as_ref().map_or(GpuCache::Auto, |s| s.gpu_cache());
    let room = cold_store.as_ref().map_or(0, |_| cache_room(be));
    // Auto and numeric budgets map only warm files. All can fill the
    // file cache, falling back to the compact buffer if mapping fails.
    let mapped = match &cold_store {
        #[cfg(target_os = "macos")]
        Some(store) => cached_files(&mut bd, store, &mut layers, room, policy),
        _ => None,
    };
    let loaded = match (mapped, &cold_store) {
        (None, Some(store)) if policy == GpuCache::All => preload(&mut bd, store, &mut layers, room)?.map(|(buf, a)| (vec![buf], a)),
        (mapped, _) => mapped,
    };
    let resident = cold_store.is_none() || loaded.is_some();
    let route_error = if resident {
        for lx in &mut layers {
            lx.all = bd.consts.len().next_multiple_of(16);
            bd.consts.resize(lx.all + lx.n * XD_BYTES, 0);
            for (e, addr) in lx.hot.iter().enumerate() {
                let d = lx.descriptor(e, addr.ok_or("missing resident expert")?, 0.);
                // SAFETY: one XD in the newly appended table. The byte
                // vector does not promise alignment for a Descriptor.
                unsafe {
                    bd.consts
                        .as_mut_ptr()
                        .add(lx.all + e * XD_BYTES)
                        .cast::<Descriptor>()
                        .write_unaligned(d)
                };
            }
        }
        Some(take(4))
    } else {
        None
    };
    // The ops.
    let mut ops = Vec::with_capacity(g.ops.len());
    let unit_of = |i: usize| g.units.iter().rev().find(|u| u.0 <= i).map(|u| u.1);
    let mut rope_cs = Vec::with_capacity(g.rope_halves.len());
    let mut acc = 0;
    for &h in &g.rope_halves {
        rope_cs.push(acc);
        acc += 2 * h;
    }
    // Each compiled op's arena reads and writes (and caches and states), from its graph op.
    let mut acc: Vec<Access> = Vec::with_capacity(g.ops.len());
    // A linear at graph op i (with the fold before it whose output only it reads, `fold_in`'s
    // buffers, when the kernel can take it) and the runtime LoRA update after it: one `lq_mv` (the
    // update's `lora_down` beside the fold); `store_gated`: an `AddGated` linear stores instead
    // (the routed experts then add theirs). The graph ops taken, or None.
    let lin = |bd: &mut Build, ops: &mut Vec<LOp>, acc: &mut Vec<Access>, i: usize, store_gated: bool| -> Result<Option<usize>, String> {
        let (fold, li) = match (g.ops.get(i), g.ops.get(i + 1)) {
            (
                Some(Op::Fold { x: fx, out, n, fold }),
                Some(Op::Linear {
                    x: lx,
                    n_in,
                    n_out,
                    w2: None,
                    ..
                }),
            ) if lx == out && n_in == n && *n_out <= 16384 && fusable(fold, *n) && fuse_on() => (Some((*fx, &**fold)), i + 1),
            _ => (None, i),
        };
        let Some(Op::Linear {
            w,
            w2: None,
            n_out,
            n_in,
            x: lx,
            y,
            mode,
            ..
        }) = g.ops.get(li)
        else {
            return Ok(None);
        };
        let lora = match (g.ops.get(li + 1), g.ops.get(li + 2)) {
            (
                Some(down @ Op::LoraDown { u, r, .. }),
                Some(Op::LoraUp {
                    bt,
                    scale,
                    u: u2,
                    y: y2,
                    r: r2,
                    n_out: no2,
                    ..
                }),
            ) if u == u2 && y == y2 && r == r2 && no2 == n_out => Some((down, *u, *r, bt, scale)),
            _ => None,
        };
        let (md, gate) = match mode {
            LinMode::Store => (0, None),
            LinMode::Add => (1, None),
            LinMode::AddGated(v) => (if store_gated { 3 } else { 2 }, Some(byte(*v))),
            _ => return Err("a linear's mode".into()),
        };
        let mut ml = None;
        if let Some((down, u, r, bt, scale)) = lora {
            lower(bd, ops, down, &byte, &named, &|p| be.max_threads(p), pipes, g, &rope_cs).ok_or("a LoRA update")?;
            acc.resize(ops.len(), access(down, &byte));
            let btb = match bt {
                std::borrow::Cow::Borrowed(v) => bd.floats(v).ok_or("a LoRA update")?,
                std::borrow::Cow::Owned(v) => B::C(bd.cst_owned(v)),
            };
            ml = Some(MvLora {
                u: byte(u),
                r,
                nch: crate::gpu::decode::lora_chunks(*n_in),
                bt: btb,
                sc: bd.cst_u32(scale),
            });
        }
        let xin = fold.map_or(byte(*lx), |(fx, _)| byte(fx));
        mv_op_f(
            bd,
            ops,
            pipes,
            w,
            *n_out,
            *n_in,
            xin,
            byte(*y),
            md,
            gate,
            None,
            fold.map(|f| f.1),
            ml,
        )
        .ok_or_else(|| format!("op {li} (linear) is not supported"))?;
        let mut a = access(&g.ops[li], &byte);
        a.rd[0] = (xin, xin + 4 * n_in);
        if md == 3 {
            // (It no longer reads its output.)
            a.rd.retain(|r| *r != (byte(*y), byte(*y) + 4 * n_out));
        }
        if let Some(l) = &ml {
            a.rd.push((l.u, l.u + 4 * l.r * l.nch));
        }
        acc.resize(ops.len(), a);
        Ok(Some((li - i) + 1 + if lora.is_some() { 2 } else { 0 }))
    };
    // Graph ops a fused kernel took already.
    let mut skip = 0usize;
    for (i, op) in g.ops.iter().enumerate() {
        if skip > 0 {
            skip -= 1;
            continue;
        }
        // The hyper-connection read's halves (`lq_hca`, `lq_hcb`).
        if fuse_hc_on() {
            if let Some((used, lops)) = hc_a(&mut bd, pipes, &g.ops[i..], &byte) {
                for (o, a) in lops {
                    ops.push(o);
                    acc.push(a);
                }
                skip = used - 1;
                continue;
            }
            if let Some((used, op, a)) = hc_b(&mut bd, pipes, &g.ops[i..], &byte) {
                ops.push(op);
                acc.push(a);
                skip = used - 1;
                continue;
            }
        }
        // The routed experts' placeholder: the gated shared expert's down projection after it
        // goes before it, stored (it needs no routing: it runs while the host prepares the
        // experts), and the experts add their sum.
        if let Op::Experts(ex) = op
            && ex.gate.is_empty()
            && !ex.add
            && let Some(used) = {
                let ahead = match g.ops.get(i + 1) {
                    Some(Op::Fold { .. }) => g.ops.get(i + 2),
                    o => o,
                };
                match ahead {
                    Some(Op::Linear {
                        y,
                        mode: LinMode::AddGated(_),
                        n_out,
                        ..
                    }) if *y == ex.y && *n_out == ex.h && shared_first_on() => lin(&mut bd, &mut ops, &mut acc, i + 1, true)?,
                    _ => None,
                }
            }
        {
            let li = unit_of(i).ok_or("experts outside a layer")?;
            let xi = layers.iter().position(|l| l.layer == li).ok_or("experts of an unknown layer")?;
            if ex.k != layers[xi].k || ex.h != layers[xi].h {
                return Err("experts' shape".into());
            }
            ops.push(LOp::Experts {
                i: xi,
                x: byte(ex.x),
                sel: byte(ex.sel),
                y: byte(ex.y),
                add: true,
            });
            acc.push(Access::default());
            skip = used;
            continue;
        }
        if let Some(used) = lin(&mut bd, &mut ops, &mut acc, i, false)? {
            skip = used - 1;
            continue;
        }
        lower(&mut bd, &mut ops, op, &byte, &named, &|p| be.max_threads(p), pipes, g, &rope_cs)
            .ok_or_else(|| format!("op {i} ({}) is not supported", op_name(op)))?;
        let a = access(op, &byte);
        acc.resize(ops.len(), a);
        // The routing's own ops: the router's matvec, the shared expert gate's, the top k.
        if let Op::Route {
            x,
            n_exp,
            h,
            k,
            logits,
            sel,
            gate,
            ..
        } = op
        {
            let n = ops.len();
            let (xr, lg) = ((byte(*x), byte(*x) + 4 * h), byte(*logits));
            let mvs = if gate.is_some() { 2 } else { 1 };
            acc[n - 2 - mvs] = Access {
                rd: vec![xr],
                wr: vec![(lg, lg + 4 * n_exp)],
                ..Default::default()
            };
            if gate.is_some() {
                acc[n - 3] = Access {
                    rd: vec![xr],
                    wr: vec![(lg + 4 * n_exp, lg + 4 * n_exp + 4)],
                    ..Default::default()
                };
            }
            acc[n - 2] = Access {
                rd: vec![(lg, lg + 4 * (n_exp + 1))],
                wr: vec![(byte(*sel), byte(*sel) + 8 * k)],
                ..Default::default()
            };
        }
        // The routed experts' input transform (it needs no routing): before the routing's mark.
        if let Op::Route { x, h, .. } = op
            && let Some(li) = unit_of(i)
            && let Some(xi) = layers.iter().position(|l| l.layer == li)
            && layers[xi].h == *h
            && matches!(ops.pop(), Some(LOp::RouteDone))
        {
            acc.pop();
            let (xo, xr) = (byte(*x), xs[0]);
            ops.push(LOp::D {
                pipe: pipes.fold,
                bufs: vec![(B::A(xo), 0), (B::A(xr), 1), (B::C(layers[xi].signs), 2)],
                words: vec![(vec![*h as u32, *h as u32, 1, (1.0 / (*h as f32).sqrt()).to_bits()], 3)],
                grid: (1, 1),
                threads: (h / 2).min(1024),
            });
            acc.push(Access {
                rd: vec![(xo, xo + 4 * h)],
                wr: vec![(xr, xr + 4 * h)],
                ..Default::default()
            });
            ops.push(LOp::RouteDone);
            acc.push(Access::default());
            layers[xi].prefolded = true;
        }
        // The next MoE layer's experts predicted from this one's input (its router over it),
        // before the routing's mark: the host reads them ahead (`prefetch_experts`).
        if let Op::Route { x, h, k, .. } = op
            && !resident
            && prefetch_on()
            && let Some(li) = unit_of(i)
            && let Some(xi) = layers.iter().position(|l| l.layer == li)
            && let Some(nx) = layers.get(xi + 1)
            && let crate::qwen::Ffn::Moe(nm) = &m.layers[nx.layer].ffn
            && nm.router.len() == nx.n * h
            && nx.k == *k
            && matches!(ops.pop(), Some(LOp::RouteDone))
        {
            acc.pop();
            let ps = psel0 + xi * 2 * kx * 4;
            let rw = crate::ggml::GgufMatrix {
                kind: GgmlType::F32,
                // SAFETY: the router lives as long as the model, which keeps the plan.
                data: unsafe {
                    crate::quant::QBuf::borrowed(std::slice::from_raw_parts(nm.router.as_ptr() as *const u8, nm.router.len() * 4))
                },
                n_out: nx.n,
                n_in: *h,
                block_scales: None,
                x4: false,
            };
            mv_op(
                &mut bd,
                &mut ops,
                pipes,
                &WeightRef::Gguf(&rw),
                nx.n,
                *h,
                byte(*x),
                plog,
                0,
                None,
                None,
            )
            .ok_or("the next layer's router")?;
            let (topk, threads) = be.topk_kernel("dec_topk", nx.n).ok_or("the router's top-k kernel")?;
            ops.push(LOp::D {
                pipe: topk,
                bufs: vec![(B::A(plog), 0), (B::A(ps), 1), (B::A(plog), 3)],
                words: vec![(vec![nx.n as u32, *k as u32, 0, 0], 2)],
                grid: (1, 1),
                threads,
            });
            ops.push(LOp::RouteDone);
            let n = ops.len();
            acc.resize(n, Access::default());
            acc[n - 3] = Access {
                rd: vec![(byte(*x), byte(*x) + 4 * h)],
                wr: vec![(plog, plog + 4 * nx.n)],
                ..Default::default()
            };
            acc[n - 2] = Access {
                rd: vec![(plog, plog + 4 * nx.n)],
                wr: vec![(ps, ps + 8 * k)],
                ..Default::default()
            };
            pred[xi] = Some(ps);
        }
        if let Op::Experts(ex) = op {
            if !ex.gate.is_empty() {
                return Err("routed experts other than the pack's".into());
            }
            let li = unit_of(i).ok_or("experts outside a layer")?;
            let xi = layers.iter().position(|l| l.layer == li).ok_or("experts of an unknown layer")?;
            if ex.k != layers[xi].k || ex.h != layers[xi].h {
                return Err("experts' shape".into());
            }
            ops.push(LOp::Experts {
                i: xi,
                x: byte(ex.x),
                sel: byte(ex.sel),
                y: byte(ex.y),
                add: ex.add,
            });
            acc.push(Access::default());
        }
    }
    let ops = with_barriers(ops, &acc);
    let xorder: Vec<(usize, usize, Option<usize>)> = ops
        .iter()
        .filter_map(|o| match o {
            LOp::Experts { i, sel, .. } => Some((*i, *sel, pred[*i])),
            _ => None,
        })
        .collect();
    if xorder.len() != ops.iter().filter(|o| matches!(o, LOp::RouteDone)).count() {
        return Err("routings and experts do not pair".into());
    }
    let new_ev: Msg0 = be.o.msg_send();
    let (ev_route, ev_ready) = if resident {
        (std::ptr::null_mut(), std::ptr::null_mut())
    } else {
        let events = unsafe {
            (
                bd.owned.take(new_ev(be.device, be.o.sel(c"newSharedEvent"))),
                bd.owned.take(new_ev(be.device, be.o.sel(c"newSharedEvent"))),
            )
        };
        if events.0.is_null() || events.1.is_null() {
            return Err("no shared events".into());
        }
        events
    };
    // The head: each bucket's transform (into its own buffer), a barrier, the buckets' rows.
    let mut hops = Vec::new();
    let mut mvs = Vec::new();
    for (bi, (lin, rows)) in head.buckets().iter().enumerate() {
        let mut x = byte(g.hidden);
        if let Some(f) = lin.fold.as_deref() {
            let hx = head_x + bi * cols * 4;
            fold_op(&mut bd, &mut hops, pipes, f, B::A(x), B::A(hx), cols)?;
            x = hx;
        }
        let idx = bd.cst_u32(rows);
        let w = lin.as_ref();
        mv_op(&mut bd, &mut mvs, pipes, &w, rows.len(), cols, x, logits, 0, None, Some(idx))
            .ok_or_else(|| format!("a head bucket of {} rows", rows.len()))?;
    }
    hops.push(LOp::Barrier);
    hops.extend(mvs);
    let arena = bd.owned.buffer(at).ok_or("no arena")?;
    let consts = bd.owned.buffer(bd.consts.len()).ok_or("no constants")?;
    let f = Fns::new(be);
    unsafe { std::ptr::copy_nonoverlapping(bd.consts.as_ptr(), f.contents(consts), bd.consts.len()) };
    let tables = bd.owned.buffer(bd.tables.len() * 4).ok_or("no tables")?;
    unsafe { std::ptr::copy_nonoverlapping(bd.tables.as_ptr(), f.contents(tables) as *mut f32, bd.tables.len()) };
    let mut res: Vec<Id> = bd.spans.iter().map(|s| s.2).collect();
    let mut allocation = loaded.map(|(buffers, a)| {
        res.extend(buffers);
        a
    });
    // The device cold-expert cache.
    let cache: Option<ColdCache> = match &cold_store {
        Some(store) if !resident => {
            let slot = layers
                .iter()
                .flat_map(|l| l.cold.iter().flatten().map(|c| c.nbytes))
                .max()
                .unwrap_or(0)
                .next_multiple_of(4096);
            let default = store.cached().1;
            let budget = match policy {
                GpuCache::MiB(mb) => mb.saturating_mul(1 << 20).min(room),
                _ => default,
            };
            let count: usize = layers.iter().map(|lx| lx.cold.iter().flatten().count()).sum();
            let (slots, bytes) = crate::lamq::slots::ExpertSlots::for_budget(
                layers.iter().map(|l| l.cold.iter().flatten().map(|cd| cd.nbytes)),
                budget,
                slot,
                3 * kx,
                // Allow for the previous and predicted routes in each size class.
                3 * kx,
                count,
            )
            .ok_or("cold-expert cache size overflow")?;
            let n = slots.len();
            let buf = bd.owned.buffer(bytes).ok_or("no cold-expert cache")?;
            allocation = Some(crate::lamq::slots::Allocation::new(store, bytes, n, false));
            Some(ColdCache {
                buf,
                base: f.contents(buf) as usize,
                gpu: be.buffer_gpu_address(buf),
                slot,
                slots,
                prefetched: false,
                pf: vec![false; n],
                pf_reads: 0,
                pf_used: 0,
            })
        }
        _ => None,
    };
    let cache = Arc::new(Mutex::new(cache));
    let id = PLAN_IDS.fetch_add(1, Ordering::Relaxed);
    if let Some(c) = cache.lock().unwrap().as_ref() {
        res.push(c.buf);
    }
    let prompt = Arc::new(PromptCore {
        be,
        pipes,
        consts,
        tables,
        res: res.clone(),
        layers: layers.clone(),
        cold: cold_store.clone(),
        cache: cache.clone(),
        arena: Mutex::new((std::ptr::null_mut(), 0)),
    });
    {
        let mut reg = PROMPTS.lock().unwrap_or_else(|e| e.into_inner());
        for (li, e) in moe.iter().enumerate() {
            reg.push(PromptEntry {
                experts: *e as *const crate::lamq::Experts as usize,
                layer: li,
                plan: id,
                core: prompt.clone(),
            });
        }
    }
    if std::env::var_os("OXINFER_GPU_PLAN_DEBUG").is_some() {
        eprintln!(
            "[LookAtMyQuant metal plan: {} ops ({} barriers), arena {:.1} MB, constants {:.1} MB, tables {} KB, {} wrapped spans, cold cache {}]",
            ops.len(),
            ops.iter().filter(|o| matches!(o, LOp::Barrier)).count(),
            at as f64 / 1e6,
            bd.consts.len() as f64 / 1e6,
            (bd.tables.len() * 4) >> 10,
            bd.spans.len(),
            cache.lock().unwrap().as_ref().map_or_else(
                || if resident { "all resident".into() } else { "none".into() },
                |c| {
                    let size = if c.slots.mixed() { "up to" } else { "of" };
                    format!("{} slots {size} {} KB", c.slots.len(), c.slot >> 10)
                }
            )
        );
    }
    Ok(LamqPlan {
        _allocation: allocation,
        be,
        f,
        id,
        arena,
        consts,
        _owned: bd.owned,
        res,
        tables,
        ops,
        kv: g.kv.clone(),
        states: g.states.clone(),
        input: (byte(g.input), if g.n_input == 0 { g.n_hidden } else { g.n_input }),
        input2: g.input2.map(|(v, n)| (byte(v), n)),
        hidden: (byte(g.hidden), g.n_hidden),
        capture: g.capture.map(|(v, n)| (byte(v), n)),
        logits: (logits, vocab),
        head: hops,
        strengths: g.strengths.clone(),
        strengths_off,
        layers,
        xs,
        part,
        cold: cold_store,
        cache: cache.clone(),
        busy: Mutex::new(()),
        pipes,
        route_error,
        ev_route,
        ev_ready,
        ev_next: std::sync::atomic::AtomicU64::new(1),
        xorder,
        names: {
            let mut m = names.into_inner();
            for (p, n) in [
                (pipes.mv, "lq_mv"),
                (pipes.mv2, "lq_mv2"),
                (pipes.mvt[0], "lq_mvt"),
                (pipes.mvt[1], "lq_mvt2"),
                (pipes.mvt[2], "lq_mvt4"),
                (pipes.mvt[3], "lq_mvt8"),
                (pipes.fold, "lq_fold"),
                (pipes.hca, "lq_hca"),
                (pipes.hcb, "lq_hcb"),
                (pipes.hca1, "lq_hca1"),
                (pipes.hca2, "lq_hca2"),
            ] {
                m.insert(p as usize, n.to_owned());
            }
            m
        },
    })
}

/// What a compiled op touches (see [`with_barriers`]).
#[derive(Clone, Default)]
struct Access {
    /// Arena byte ranges read and written.
    rd: Vec<(usize, usize)>,
    wr: Vec<(usize, usize)>,
    /// KV caches and recurrent states touched (read and written alike).
    kv: Vec<usize>,
    st: Vec<usize>,
}

/// What graph op `op` reads and writes (as the ops' definitions in `crate::gpu::decode` say).
fn access(op: &Op, byte: &dyn Fn(View) -> usize) -> Access {
    let r = |v: View, n: usize| (byte(v), byte(v) + 4 * n.max(1));
    let mut a = Access::default();
    match op {
        Op::Norm {
            x,
            out,
            n,
            rows,
            x_stride,
            out_stride,
            add,
            ..
        } => {
            a.rd.push(r(*x, (rows - 1) * x_stride + n));
            a.wr.push(r(*out, (rows - 1) * out_stride + n));
            if *add {
                a.rd.push(r(*out, (rows - 1) * out_stride + n));
            }
        }
        Op::Linear {
            n_out, n_in, x, y, mode, ..
        } => {
            a.rd.push(r(*x, *n_in));
            a.wr.push(r(*y, *n_out));
            match mode {
                LinMode::Add => a.rd.push(r(*y, *n_out)),
                LinMode::AddGated(gv) => {
                    a.rd.push(r(*y, *n_out));
                    a.rd.push(r(*gv, 1));
                }
                _ => {}
            }
        }
        Op::Fold { x, out, n, .. } => {
            a.rd.push(r(*x, *n));
            a.wr.push(r(*out, *n));
        }
        Op::Ew { a: ea, b, out, n, .. } => {
            a.rd.push(r(*ea, *n));
            if let Some(b) = b {
                a.rd.push(r(*b, *n));
            }
            a.wr.push(r(*out, *n));
        }
        Op::HcPre { gate, xn, out, n, hc } => {
            a.rd.push(r(*gate, hc * n));
            a.rd.push(r(*xn, hc * n));
            a.wr.push(r(*out, *n));
        }
        Op::HcPost { x, y, inj, n, hc } => {
            a.rd.push(r(*y, *n));
            a.rd.push(r(*inj, *hc));
            a.rd.push(r(*x, hc * n));
            a.wr.push(r(*x, hc * n));
        }
        Op::Glu { g, u, out, n, .. } => {
            a.rd.push(r(*g, *n));
            a.rd.push(r(*u, *n));
            a.wr.push(r(*out, *n));
        }
        Op::PleGate { k, q, v, out, n, hc } => {
            a.rd.push(r(*k, hc * n));
            a.rd.push(r(*q, hc * n));
            a.rd.push(r(*v, *n));
            a.wr.push(r(*out, hc * n));
        }
        Op::GdnConv { x, out, state, dim, .. } => {
            a.rd.push(r(*x, *dim));
            a.wr.push(r(*out, *dim));
            a.st.push(*state);
        }
        Op::GdnRule(g) => {
            let vd = g.nv * g.hdv;
            a.rd.push(r(g.c, 2 * g.nk * g.hdk + vd));
            a.rd.push(r(g.z, vd));
            a.rd.push(r(g.b, g.nv));
            a.rd.push(r(g.a, g.nv));
            a.wr.push(r(g.out, vd));
            a.st.push(g.state);
        }
        Op::QkRope {
            qkv,
            q_out,
            kv,
            nh,
            nkv,
            hd,
            q_stride,
            v_off,
            ..
        } => {
            a.rd.push(r(*qkv, (nh * q_stride).max(v_off + nkv * hd)));
            a.wr.push(r(*q_out, nh * hd));
            a.kv.push(*kv);
        }
        Op::QsaKey { k, kv, d, .. } => {
            a.rd.push(r(*k, *d));
            a.kv.push(*kv);
        }
        Op::QsaSelect {
            q,
            kv,
            nh,
            d,
            ratio,
            top,
            scores,
            cap,
            sel,
            ..
        } => {
            a.rd.push(r(*q, nh * d));
            a.wr.push(r(*scores, *cap));
            a.wr.push(r(*sel, (top + 1) * ratio));
            a.kv.push(*kv);
        }
        Op::AttendSel {
            q,
            out,
            kv,
            nh,
            hd,
            gate,
            sel,
            ratio,
            top,
            ..
        } => {
            a.rd.push(r(*q, nh * hd));
            a.rd.push(r(*sel, (top + 1) * ratio));
            if let Some((gv, s)) = gate {
                a.rd.push(r(*gv, nh * s));
            }
            a.wr.push(r(*out, nh * hd));
            a.kv.push(*kv);
            // (The partials: one buffer for every attention.)
            a.wr.push((usize::MAX - 1, usize::MAX));
        }
        Op::Route {
            x,
            n_exp,
            h,
            k,
            logits,
            sel,
            ..
        } => {
            a.rd.push(r(*x, *h));
            a.wr.push(r(*logits, n_exp + 1));
            a.wr.push(r(*sel, 2 * k));
        }
        Op::LoraDown { x, u, r: rk, n_in, .. } => {
            a.rd.push(r(*x, *n_in));
            a.wr.push(r(*u, rk * crate::gpu::decode::lora_chunks(*n_in)));
        }
        Op::LoraUp {
            u,
            y,
            gate,
            r: rk,
            n_in,
            n_out,
            ..
        } => {
            a.rd.push(r(*u, rk * crate::gpu::decode::lora_chunks(*n_in)));
            a.rd.push(r(*y, *n_out));
            if let Some(gv) = gate {
                a.rd.push(r(*gv, 1));
            }
            a.wr.push(r(*y, *n_out));
        }
        _ => {}
    }
    a
}

/// `ops` reordered into stages with a [`LOp::Barrier`] between them (`acc[i]`: op i's access):
/// each op goes to the stage after the last one holding an op it depends on (it reads what that
/// one writes, writes what it reads or writes, or shares a cache or state with it), in the ops'
/// order within a stage. The routing marks, the experts and explicit barriers bound the
/// reordering (they start command buffers or order things themselves).
fn with_barriers(ops: Vec<LOp>, acc: &[Access]) -> Vec<LOp> {
    let hit = |a: &[(usize, usize)], b: &[(usize, usize)]| a.iter().any(|x| b.iter().any(|y| x.0 < y.1 && y.0 < x.1));
    let dep = |i: &Access, j: &Access| {
        hit(&i.wr, &j.rd)
            || hit(&i.wr, &j.wr)
            || hit(&i.rd, &j.wr)
            || i.kv.iter().any(|k| j.kv.contains(k))
            || i.st.iter().any(|s| j.st.contains(s))
    };
    let mut out = Vec::with_capacity(ops.len() * 3 / 2);
    let mut seg: Vec<(LOp, usize)> = Vec::new();
    let flush = |seg: &mut Vec<(LOp, usize)>, out: &mut Vec<LOp>| {
        let mut lvl: Vec<usize> = Vec::with_capacity(seg.len());
        for j in 0..seg.len() {
            let mut l = 0;
            for i in 0..j {
                if lvl[i] + 1 > l && dep(&acc[seg[i].1], &acc[seg[j].1]) {
                    l = lvl[i] + 1;
                }
            }
            lvl.push(l);
        }
        let top = lvl.iter().copied().max().unwrap_or(0);
        let mut taken: Vec<Option<LOp>> = seg.drain(..).map(|(o, _)| Some(o)).collect();
        for l in 0..=top {
            if l > 0 {
                out.push(LOp::Barrier);
            }
            for (j, o) in taken.iter_mut().enumerate() {
                if lvl[j] == l {
                    out.push(o.take().unwrap());
                }
            }
        }
    };
    for (i, op) in ops.into_iter().enumerate() {
        if matches!(op, LOp::RouteDone | LOp::Experts { .. } | LOp::Barrier) {
            if !seg.is_empty() {
                flush(&mut seg, &mut out);
                // (What follows a stage of its own waits for it.)
                if matches!(op, LOp::Barrier) {
                    out.push(op);
                    continue;
                }
            }
            if !matches!(op, LOp::Barrier) {
                out.push(op);
            }
            continue;
        }
        seg.push((op, i));
    }
    if !seg.is_empty() {
        flush(&mut seg, &mut out);
    }
    out
}

fn op_name(op: &Op) -> &'static str {
    match op {
        Op::Norm { .. } => "norm",
        Op::Linear { .. } => "linear",
        Op::QkRope { .. } => "qk rope",
        Op::AddNorm { .. } => "add norm",
        Op::Ew { .. } => "elementwise",
        Op::Attend { .. } => "attention",
        Op::GdnConv { .. } => "conv",
        Op::Mamba2(_) => "mamba2",
        Op::GdnRule(_) => "gated delta rule",
        Op::Route { .. } => "routing",
        Op::Experts(_) => "experts",
        Op::Steer { .. } => "steering",
        Op::NeuronEdit { .. } => "neuron edit",
        Op::Glu { .. } => "glu",
        Op::HcPre { .. } => "hc read",
        Op::HcPost { .. } => "hc write",
        Op::PleGate { .. } => "n-gram gate",
        Op::QsaKey { .. } => "qsa key",
        Op::QsaSelect { .. } => "qsa select",
        Op::LoraDown { .. } => "lora down",
        Op::LoraUp { .. } => "lora up",
        Op::AttendSel { .. } => "qsa attention",
        Op::Fold { .. } => "fold",
        Op::LoopBlend { .. } => "loop blend",
        Op::BlockConv { .. } => "block conv",
    }
}

/// `lq_fold` of `n` values of `x` into `out` with `f`'s blocks and signs.
fn fold_op(bd: &mut Build, ops: &mut Vec<LOp>, pipes: &Pipes, f: &crate::hadamard::Fold, x: B, out: B, n: usize) -> Result<(), String> {
    if f.perm.is_some() || f.regular || f.block > 8192 || !f.block.is_power_of_two() || !n.is_multiple_of(f.block) {
        return Err(format!("a fold of blocks of {}", f.block));
    }
    let has = !f.signs.is_empty();
    if has && f.signs.len() != n {
        return Err("fold signs".into());
    }
    let signs = if has { B::C(bd.cst(&f.signs)) } else { B::C(0) };
    #[repr(C)]
    struct Fp {
        n: u32,
        block: u32,
        has: u32,
        scale: f32,
    }
    ops.push(LOp::D {
        pipe: pipes.fold,
        bufs: vec![(x, 0), (out, 1), (signs, 2)],
        words: vec![(
            words(&Fp {
                n: n as u32,
                block: f.block as u32,
                has: has as u32,
                scale: 1.0 / (f.block as f32).sqrt(),
            }),
            3,
        )],
        grid: (n / f.block, 1),
        threads: (f.block / 2).clamp(1, 1024),
    });
    Ok(())
}

/// `lq_mv` of `w` (`n_out` x `n_in`) over arena `x` into arena `y` (`mode` 0 store, 1 add, 2
/// gated add with the gate at arena `gate`; `idx`: the rows' outputs in the constants).
#[allow(clippy::too_many_arguments)]
fn mv_op(
    bd: &mut Build,
    ops: &mut Vec<LOp>,
    pipes: &Pipes,
    w: &WeightRef,
    n_out: usize,
    n_in: usize,
    x: usize,
    y: usize,
    mode: u32,
    gate: Option<usize>,
    idx: Option<usize>,
) -> Option<()> {
    mv_op_f(bd, ops, pipes, w, n_out, n_in, x, y, mode, gate, idx, None, None)
}

/// [`mv_op`] with the input transform `fold` of the weight done in the kernel (x: its input).
#[allow(clippy::too_many_arguments)]
fn mv_op_f(
    bd: &mut Build,
    ops: &mut Vec<LOp>,
    pipes: &Pipes,
    w: &WeightRef,
    n_out: usize,
    n_in: usize,
    x: usize,
    y: usize,
    mode: u32,
    gate: Option<usize>,
    idx: Option<usize>,
    fold: Option<&crate::hadamard::Fold>,
    lora: Option<MvLora>,
) -> Option<()> {
    if !n_in.is_multiple_of(32) {
        return None;
    }
    let (code, data, sc, rb) = weight(bd, w, n_out, n_in)?;
    let fd = match fold {
        Some(f) => {
            if !fusable(f, n_in) {
                return None;
            }
            let signs = if f.signs.is_empty() { 0 } else { bd.cst(&f.signs) };
            Some((signs, f.block, !f.signs.is_empty(), 1.0 / (f.block as f32).sqrt()))
        }
        None => None,
    };
    // SIMD-groups a row (enough threadgroups for short matrices, a group of 8 weights a lane at
    // least) and rows a SIMD-group (tall matrices: fewer threadgroups, each staging its input).
    let ks = crate::lamq::matvec_groups(n_out, n_in);
    let nr = if n_out >= 8192 && n_in >= 1024 { 2 } else { 1 };
    #[repr(C)]
    struct Mvp {
        n_out: u32,
        n_in: u32,
        kind: u32,
        mode: u32,
        rb: u32,
        has_idx: u32,
        has_scale: u32,
        ks: u32,
        fold: u32,
        block: u32,
        has_signs: u32,
        fscale: f32,
        lr: u32,
        lnch: u32,
        _p: [u32; 2],
    }
    // (The LoRA update's buffers: its partial sums, B transposed, strength ids, strengths.)
    let (lr, lnch, lbufs) = match &lora {
        Some(l) => (
            l.r as u32,
            l.nch as u32,
            vec![(B::A(l.u), 8), (l.bt, 9), (B::C(l.sc), 10), (B::A(usize::MAX), 11)],
        ),
        // Without a LoRA neither buffer is read. Use a valid constants
        // binding even for stand-alone dispatches without a strength table.
        None => (0, 0, vec![(B::A(y), 8), (B::A(y), 9), (B::C(0), 10), (B::C(0), 11)]),
    };
    // Tall matrices without a fused transform: the table in threadgroup memory (table lookups
    // from there; a trellis matrix of 8192 x 2048: 77 -> 38 us on an M3 Ultra, `lq_mv_bench`).
    if fd.is_none() && idx.is_none() && n_out >= 2048 && (code <= 4 || n_out >= 4096) || idx.is_some() && code < 200 {
        ops.push(LOp::D {
            pipe: pipes.mvt[0],
            bufs: vec![
                (data, 0),
                (B::C(sc.unwrap_or(0)), 1),
                (B::A(x), 2),
                (B::A(y), 3),
                (B::A(gate.unwrap_or(y)), 5),
                (B::C(idx.unwrap_or(0)), 6),
            ]
            .into_iter()
            .chain(lbufs.iter().copied())
            .collect(),
            words: vec![(
                words(&Mvp {
                    n_out: n_out as u32,
                    n_in: n_in as u32,
                    kind: code,
                    mode,
                    rb: rb as u32,
                    has_idx: idx.is_some() as u32,
                    has_scale: sc.is_some() as u32,
                    ks: 1,
                    fold: 0,
                    block: 0,
                    has_signs: 0,
                    fscale: 1.0,
                    lr,
                    lnch,
                    _p: [0; 2],
                }),
                4,
            )],
            grid: (n_out.div_ceil(8), 1),
            threads: 256,
        });
        return Some(());
    }
    ops.push(LOp::D {
        pipe: if nr == 2 { pipes.mv2 } else { pipes.mv },
        bufs: vec![
            (data, 0),
            (B::C(sc.unwrap_or(0)), 1),
            (B::A(x), 2),
            (B::A(y), 3),
            (B::A(gate.unwrap_or(y)), 5),
            (B::C(idx.unwrap_or(0)), 6),
            (B::C(fd.map_or(0, |f| f.0)), 7),
        ]
        .into_iter()
        .chain(lbufs.iter().copied())
        .collect(),
        words: vec![(
            words(&Mvp {
                n_out: n_out as u32,
                n_in: n_in as u32,
                kind: code,
                mode,
                rb: rb as u32,
                has_idx: idx.is_some() as u32,
                has_scale: sc.is_some() as u32,
                ks: ks as u32,
                fold: fd.is_some() as u32,
                block: fd.map_or(0, |f| f.1 as u32),
                has_signs: fd.is_some_and(|f| f.2) as u32,
                fscale: fd.map_or(1.0, |f| f.3),
                lr,
                lnch,
                _p: [0; 2],
            }),
            4,
        )],
        grid: (n_out.div_ceil(8 / ks * nr), 1),
        threads: 256,
    });
    Some(())
}

/// A weight as `lq_mv` reads it: its kind's code, its data (in place), its row scales then table in
/// the constants (table-code kinds), its row bytes. None: a format the kernels do not take.
fn weight(bd: &mut Build, w: &WeightRef, n_out: usize, n_in: usize) -> Option<(u32, B, Option<usize>, usize)> {
    let (kind, data, sc) = match w {
        WeightRef::Bf16(v) => {
            if v.len() != n_out * n_in {
                return None;
            }
            (GgmlType::BF16, bd.wrapped(v.as_ptr() as usize, v.len() * 2)?, None)
        }
        WeightRef::Gguf(m) => {
            if m.n_out != n_out || m.n_in != n_in || m.x4 {
                return None;
            }
            let sc = if m.kind.is_lamq() {
                let bs = m.block_scales.as_ref()?;
                if bs.e8m0.is_some() || bs.s.len() != n_out + crate::lamq::table_len(m.kind) {
                    return None;
                }
                Some(bd.cst(&bs.s))
            } else if matches!(m.kind, GgmlType::F32 | GgmlType::F16 | GgmlType::BF16) && m.block_scales.is_none() {
                None
            } else {
                return None;
            };
            // (Table codes take any address: the kernel reads their rows from the word before.)
            let align = match m.kind {
                GgmlType::F16 | GgmlType::BF16 => 2,
                GgmlType::F32 => 4,
                _ => 1,
            };
            if !(m.data.as_ptr() as usize).is_multiple_of(align) {
                return None;
            }
            (m.kind, bd.wrapped(m.data.as_ptr() as usize, m.data.len())?, sc)
        }
        _ => return None,
    };
    let code = kind_code(kind)?;
    let rb = match kind {
        GgmlType::BF16 | GgmlType::F16 => 2 * n_in,
        GgmlType::F32 => 4 * n_in,
        k => k.row_bytes(n_in),
    };
    Some((code, data, sc, rb))
}

/// A runtime LoRA update added by `lq_mv` itself (the graph's `Op::LoraUp` after the linear): the
/// arena offset of `lora_down`'s partial sums, rank, chunks, B transposed, the strength ids.
#[derive(Clone, Copy)]
struct MvLora {
    u: usize,
    r: usize,
    nch: usize,
    bt: B,
    sc: usize,
}

/// Whether `lq_mv` can take fold `f` of an `n_in`-wide input itself (in its threadgroup memory).
fn fusable(f: &crate::hadamard::Fold, n_in: usize) -> bool {
    f.perm.is_none()
        && !f.regular
        && n_in <= 4096
        && f.block.is_power_of_two()
        && n_in.is_multiple_of(f.block)
        && (f.signs.is_empty() || f.signs.len() == n_in)
}

/// Translates one graph op (the placeholder experts: nothing, see `build`).
#[allow(clippy::too_many_arguments)]
fn lower(
    bd: &mut Build,
    ops: &mut Vec<LOp>,
    op: &Op,
    byte: &dyn Fn(View) -> usize,
    named: &dyn Fn(&str) -> Result<Id, String>,
    max_threads: &dyn Fn(Id) -> usize,
    pipes: &Pipes,
    g: &Graph,
    rope_cs: &[usize],
) -> Option<()> {
    let p = |n: &str| named(n).ok();
    let a = |v: View| B::A(byte(v));
    let ew = |ops: &mut Vec<LOp>, pa: View, pb: View, out: View, n: usize, pr: [f32; 4]| -> Option<()> {
        ops.push(LOp::D {
            pipe: p("dec_ew")?,
            bufs: vec![(a(pa), 0), (a(pb), 1), (a(out), 2)],
            words: vec![(pr.iter().map(|v| v.to_bits()).collect(), 3), (vec![n as u32], 4)],
            grid: (n.div_ceil(256), 1),
            threads: 256,
        });
        Some(())
    };
    match op {
        Op::Norm {
            x,
            out,
            w,
            pre,
            n,
            rows,
            x_stride,
            out_stride,
            eps,
            add,
        } => {
            let (wb, per) = match w {
                Some(w) if w.len() == *n => (B::C(bd.cst(w)), 0),
                Some(w) if w.len() == n * rows => (B::C(bd.cst(w)), *n),
                Some(_) => return None,
                None => (B::C(0), 0),
            };
            #[repr(C)]
            struct Np {
                n: u32,
                eps: f32,
                has_w: u32,
                add: u32,
                xs: u32,
                os: u32,
                pre: f32,
                per: u32,
            }
            ops.push(LOp::D {
                pipe: p("dec_rms_norm")?,
                bufs: vec![(a(*x), 0), (a(*out), 1), (wb, 2)],
                words: vec![(
                    words(&Np {
                        n: *n as u32,
                        eps: *eps,
                        has_w: w.is_some() as u32,
                        add: *add as u32,
                        xs: *x_stride as u32,
                        os: *out_stride as u32,
                        pre: *pre,
                        per: per as u32,
                    }),
                    3,
                )],
                grid: (*rows, 1),
                threads: norm_threads(*n),
            });
        }
        Op::Linear {
            w,
            w2: None,
            n_out,
            n_in,
            x,
            y,
            mode,
            ..
        } => {
            let (md, gate) = match mode {
                LinMode::Store => (0, None),
                LinMode::Add => (1, None),
                LinMode::AddGated(v) => (2, Some(byte(*v))),
                _ => return None,
            };
            mv_op(bd, ops, pipes, w, *n_out, *n_in, byte(*x), byte(*y), md, gate, None)?;
        }
        Op::Fold { x, out, n, fold } => fold_op(bd, ops, pipes, fold, a(*x), a(*out), *n).ok()?,
        Op::Ew { kind, a: ea, b, out, n } => {
            let pr = match *kind {
                Ew::Scale(s) => [0.0, s, 0.0, 0.0],
                Ew::Combine { sa, sb, s } => [2.0, sa, sb, s],
                Ew::SiluScale(s) => [3.0, s, 0.0, 0.0],
                _ => return None,
            };
            ew(ops, *ea, b.unwrap_or(*ea), *out, *n, pr)?;
        }
        Op::HcPre { gate, xn, out, n, hc } => ew(ops, *gate, *xn, *out, *n, [4.0, *hc as f32, 0.0, 1.0 / *hc as f32])?,
        Op::HcPost { x, y, inj, n, hc } => ew(ops, *y, *inj, *x, hc * n, [5.0, *n as f32, 1.0 / *hc as f32, 0.0])?,
        Op::Glu { g: gg, u, out, n, gelu } => ops.push(LOp::D {
            pipe: p("dec_glu")?,
            bufs: vec![(a(*gg), 0), (a(*u), 1), (a(*out), 2)],
            words: vec![(vec![*n as u32, *gelu as u32], 3)],
            grid: (n.div_ceil(256), 1),
            threads: 256,
        }),
        Op::PleGate { k, q, v, out, n, hc } => ops.push(LOp::D {
            pipe: p("dec_ple_gate")?,
            bufs: vec![(a(*k), 0), (a(*q), 1), (a(*v), 2), (a(*out), 3)],
            words: vec![(vec![*n as u32, *hc as u32], 4)],
            grid: (*hc, 1),
            threads: 1024,
        }),
        Op::GdnConv {
            x,
            out,
            state,
            w,
            dim,
            kc,
            bias: None,
        } => {
            if g.states.get(*state) != Some(&((kc - 1) * dim)) {
                return None;
            }
            ops.push(LOp::D {
                pipe: p("dec_gdn_conv")?,
                bufs: vec![(a(*x), 0), (a(*out), 1), (B::St(*state), 2), (bd.floats(w)?, 3), (B::St(*state), 5)],
                words: vec![(vec![*dim as u32, *kc as u32], 4)],
                grid: (dim.div_ceil(256), 1),
                threads: 256,
            });
        }
        Op::GdnRule(r) => {
            let ok = r.hdk.is_multiple_of(32)
                && r.hdk <= 256
                && r.hdv.is_multiple_of(32)
                && r.hdk / 32 * r.hdv <= 1024
                && r.hdv >= r.hdk.min(32)
                && r.nk > 0
                && r.nv.is_multiple_of(r.nk);
            if !ok || g.states.get(r.state) != Some(&(r.nv * r.hdk * r.hdv)) || r.norm_w.len() != r.hdv {
                return None;
            }
            let mut v = r.decay_coef.to_vec();
            v.extend_from_slice(r.dt_bias);
            v.extend_from_slice(r.norm_w);
            let c = bd.cst_owned(&v);
            #[repr(C)]
            struct Gr {
                nk: u32,
                nv: u32,
                key_dim: u32,
                tiled: u32,
                eps: f32,
                qscale: f32,
                hdk: u32,
                hdv: u32,
            }
            // (The kernel on `hdk / 32 * hdv` threads a threadgroup where the device takes
            // them, else the one on `max(hdk, hdv)`: `MetalBackend::gdn_rule_kernels`.)
            let wide = (p("dec_gdn_rule")?, r.hdk / 32 * r.hdv);
            let (pipe, threads) = if max_threads(wide.0) >= wide.1 {
                wide
            } else {
                let narrow = (p("dec_gdn_rule_s")?, r.hdk.max(r.hdv));
                if max_threads(narrow.0) < narrow.1 {
                    return None;
                }
                narrow
            };
            ops.push(LOp::D {
                pipe,
                bufs: vec![
                    (a(r.c), 0),
                    (a(r.z), 1),
                    (a(r.b), 2),
                    (a(r.a), 3),
                    (a(r.out), 4),
                    (B::St(r.state), 5),
                    (B::C(c), 6),
                    (B::St(r.state), 8),
                ],
                words: vec![(
                    words(&Gr {
                        nk: r.nk as u32,
                        nv: r.nv as u32,
                        key_dim: (r.nk * r.hdk) as u32,
                        tiled: r.tiled as u32 | (r.sigmoid_gate as u32) << 1,
                        eps: r.eps,
                        qscale: (r.hdk as f32).powf(-0.5),
                        hdk: r.hdk as u32,
                        hdv: r.hdv as u32,
                    }),
                    7,
                )],
                grid: (r.nv, 1),
                threads,
            });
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
            if g.kv.get(*kv) != Some(&(*nkv, *hd)) || *hd > 512 || g.rope_halves.get(*rope) != Some(half_rot) {
                return None;
            }
            let qn = q_norm.map_or(B::C(0), |w| B::C(bd.cst(w)));
            let kn = k_norm.map_or(B::C(0), |w| B::C(bd.cst(w)));
            let pr = [
                *nh as u32,
                *nkv as u32,
                *hd as u32,
                *half_rot as u32,
                *q_stride as u32,
                *k_off as u32,
                *v_off as u32,
                0,
                *interleaved as u32,
                q_norm.is_some() as u32,
                k_norm.is_some() as u32,
                eps.to_bits(),
                *v_norm as u32,
                *v_from_k as u32,
                0,
                0,
            ];
            ops.push(LOp::QkRope {
                pipe: p("dec_qk_rope")?,
                qkv: byte(*qkv),
                qo: byte(*q_out),
                kv: *kv,
                qn,
                kn,
                p: pr,
                cs: rope_cs[*rope],
                threads: *hd,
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
            if *d > 512
                || norm.len() != *d
                || *ratio == 0
                || 2 * half_rot > *d
                || g.rope_halves.get(*rope) != Some(half_rot)
                || g.kv.get(*kv) != Some(&(1, *d))
            {
                return None;
            }
            let w = B::C(bd.cst(norm));
            let pr = [
                *d as u32,
                *ratio as u32,
                *half_rot as u32,
                0,
                1,
                eps.to_bits(),
                (1.0 / *ratio as f32).to_bits(),
                *d as u32,
                2 * *half_rot as u32,
                0,
                0,
                0,
            ];
            ops.push(LOp::QsaKey {
                pipe: p("dec_qsa_key")?,
                k: byte(*k),
                kv: *kv,
                w,
                p: pr,
                cs: rope_cs[*rope],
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
            cap: _,
            sel,
        } => {
            if *nh > 8 || nh * d > 1024 || norm.len() != *d || *ratio == 0 || *top == 0 || !d.is_multiple_of(8) {
                return None;
            }
            if 2 * half_rot > *d || g.rope_halves.get(*rope) != Some(half_rot) || g.kv.get(*kv) != Some(&(1, *d)) {
                return None;
            }
            let w = B::C(bd.cst(norm));
            let pr = [
                *nh as u32,
                *d as u32,
                *half_rot as u32,
                0,
                *ratio as u32,
                eps.to_bits(),
                scale.to_bits(),
                0,
            ];
            ops.push(LOp::QsaSel {
                score: p("dec_qsa_score")?,
                topk: p("dec_qsa_topk")?,
                q: byte(*q),
                kv: *kv,
                w,
                p: pr,
                cs: rope_cs[*rope],
                scores: byte(*scores),
                sel: byte(*sel),
                top: *top,
                r: *ratio,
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
            if !hd.is_multiple_of(32) || !matches!(d, 2 | 4 | 8 | 16) || *nkv == 0 || !nh.is_multiple_of(*nkv) || *ratio == 0 {
                return None;
            }
            if g.kv.get(*kv) != Some(&(*nkv, *hd)) {
                return None;
            }
            let rep = nh / nkv;
            // The kernels' instantiations (ATTN / ATTN_SEL in metal_decode.metal, metal_qsa.metal).
            let gs: &[usize] = match d {
                2 => &[8, 4, 2, 1],
                4 => &[4, 2, 1],
                8 => &[2, 1],
                _ => &[1],
            };
            let grp = *gs.iter().find(|&&g| rep.is_multiple_of(g))?;
            ops.push(LOp::Attn {
                plain: p(&format!("dec_attn_{d}_{grp}"))?,
                sel_pipe: p(&format!("dec_attn_sel_{d}_{grp}"))?,
                combine: p("dec_attn_combine")?,
                q: byte(*q),
                out: byte(*out),
                kv: *kv,
                gate: gate.map(|(v, s)| (byte(v), s)),
                nh: *nh,
                nkv: *nkv,
                hd: *hd,
                grp,
                scale: *scale,
                sel: byte(*sel),
                r: *ratio,
                top: *top,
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
            expert_scale: None,
            sigmoid: None,
            renorm: true,
        } => {
            if *n_exp > 1024 || *k > 32 || router.len() != n_exp * h {
                return None;
            }
            let rw = crate::ggml::GgufMatrix {
                kind: GgmlType::F32,
                // SAFETY: the router lives as long as the model, which keeps the plan.
                data: unsafe { crate::quant::QBuf::borrowed(std::slice::from_raw_parts(router.as_ptr() as *const u8, router.len() * 4)) },
                n_out: *n_exp,
                n_in: *h,
                block_scales: None,
                x4: false,
            };
            mv_op(
                bd,
                ops,
                pipes,
                &WeightRef::Gguf(&rw),
                *n_exp,
                *h,
                byte(*x),
                byte(*logits),
                0,
                None,
                None,
            )?;
            if let Some(gw) = gate {
                if gw.len() != *h {
                    return None;
                }
                // (A one-row f32 matrix copied into the constants: the data is read through a
                // wrapped span, which a short slice may not have.)
                let gm = crate::ggml::GgufMatrix {
                    kind: GgmlType::F32,
                    data: unsafe { crate::quant::QBuf::borrowed(std::slice::from_raw_parts(gw.as_ptr() as *const u8, gw.len() * 4)) },
                    n_out: 1,
                    n_in: *h,
                    block_scales: None,
                    x4: false,
                };
                mv_op(
                    bd,
                    ops,
                    pipes,
                    &WeightRef::Gguf(&gm),
                    1,
                    *h,
                    byte(*x),
                    byte(logits.at(*n_exp)),
                    0,
                    None,
                    None,
                )?;
            }
            // (A logit a thread, or up to 8 where the device takes fewer threads of it:
            // `MetalBackend::topk_kernel`.)
            let want = n_exp.next_multiple_of(32);
            let (topk, threads) = match p("dec_topk")? {
                wide if max_threads(wide) >= want => (wide, want),
                _ => {
                    let small = p("dec_topk_s")?;
                    let t = super::guard::fit(want, 32, max_threads(small));
                    if max_threads(small) < t || *n_exp > 8 * t {
                        return None;
                    }
                    (small, t)
                }
            };
            ops.push(LOp::D {
                pipe: topk,
                bufs: vec![(a(*logits), 0), (a(*sel), 1), (a(*logits), 3)],
                words: vec![(vec![*n_exp as u32, *k as u32, 0, 0], 2)],
                grid: (1, 1),
                threads,
            });
            ops.push(LOp::RouteDone);
        }
        Op::Experts(_) => {}
        Op::LoraDown { a: fa, x, u, r, n_in } => {
            let nch = crate::gpu::decode::lora_chunks(*n_in);
            let ab = match fa {
                std::borrow::Cow::Borrowed(s) => bd.floats(s)?,
                std::borrow::Cow::Owned(v) => B::C(bd.cst_owned(v)),
            };
            let aligned = byte(*x).is_multiple_of(16) && n_in.is_multiple_of(4);
            ops.push(LOp::D {
                pipe: p("lora_down")?,
                bufs: vec![(ab, 0), (a(*x), 1), (a(*u), 2)],
                words: vec![(
                    vec![
                        *n_in as u32,
                        *r as u32,
                        nch as u32,
                        *n_in as u32,
                        (r * nch) as u32,
                        0,
                        0,
                        aligned as u32,
                    ],
                    3,
                )],
                grid: (nch * r, 1),
                threads: 256,
            });
        }
        Op::LoraUp {
            bt,
            scale,
            u,
            y,
            gate,
            r,
            n_in,
            n_out,
        } => {
            let nch = crate::gpu::decode::lora_chunks(*n_in);
            let bb = match bt {
                std::borrow::Cow::Borrowed(s) => bd.floats(s)?,
                std::borrow::Cow::Owned(v) => B::C(bd.cst_owned(v)),
            };
            let sc = B::C(bd.cst_u32(scale));
            ops.push(LOp::D {
                pipe: p("lora_up")?,
                bufs: vec![
                    (bb, 0),
                    (sc, 1),
                    (B::A(usize::MAX), 2),
                    (a(*u), 3),
                    (a(*y), 4),
                    (a(gate.unwrap_or(*y)), 5),
                ],
                words: vec![(
                    vec![
                        nch as u32,
                        *r as u32,
                        *n_out as u32,
                        0,
                        (r * nch) as u32,
                        *n_out as u32,
                        0,
                        gate.is_some() as u32,
                    ],
                    6,
                )],
                grid: (n_out.div_ceil(256), 1),
                threads: 256,
            });
        }
        _ => return None,
    }
    Some(())
}

impl LamqPlan {
    /// The plan's state in `slot` (made empty when the slot held another plan's).
    fn slot_of<'s>(&self, slot: &'s mut Slot) -> &'s mut LamqSlot {
        let fresh = !matches!(slot.0.as_ref().and_then(|b| b.downcast_ref::<LamqSlot>()), Some(m) if m.plan == self.id);
        if fresh {
            slot.0 = Some(Box::new(LamqSlot {
                plan: self.id,
                kv: (0..self.kv.len())
                    .map(|_| KvMirror {
                        k: std::ptr::null_mut(),
                        v: std::ptr::null_mut(),
                        cap: 0,
                        synced: 0,
                    })
                    .collect(),
                states: Vec::new(),
                release: (self.f.void, self.f.s_release),
                failed: false,
            }));
        }
        slot.0.as_mut().unwrap().downcast_mut::<LamqSlot>().unwrap()
    }

    /// Brings the device KV copies in line with the host caches (`pos` positions each), with room
    /// for one more.
    fn sync_kv(&self, st: &mut LamqSlot, kv: &mut [&mut crate::model::LayerCache], pos: usize) -> bool {
        if kv.len() != self.kv.len() {
            return false;
        }
        for (i, (m, c)) in st.kv.iter_mut().zip(kv.iter_mut()).enumerate() {
            let row = self.kv[i].0 * self.kv[i].1;
            if c.len != pos || c.n_kv * c.hd != row {
                return false;
            }
            m.synced = m.synced.min(c.len).min(c.kept);
            if m.cap < pos + 1 {
                let cap = (pos + 2 + pos / 8).next_multiple_of(256);
                let (Some(k), Some(v)) = (new_buffer(self.be, cap * row * 4), new_buffer(self.be, cap * row * 4)) else {
                    return false;
                };
                if !m.k.is_null() {
                    unsafe {
                        std::ptr::copy_nonoverlapping(self.f.contents(m.k), self.f.contents(k), m.synced * row * 4);
                        std::ptr::copy_nonoverlapping(self.f.contents(m.v), self.f.contents(v), m.synced * row * 4);
                        (self.f.void)(m.k, self.f.s_release);
                        (self.f.void)(m.v, self.f.s_release);
                    }
                }
                (m.k, m.v, m.cap) = (k, v, cap);
            }
            if m.synced < c.len {
                // (A half cache's rows widened: the copy holds f32 ones.)
                let (hk, hv) = c.rows_f32(m.synced, c.len);
                let at = m.synced * row;
                unsafe {
                    std::ptr::copy_nonoverlapping(hk.as_ptr(), (self.f.contents(m.k) as *mut f32).add(at), hk.len());
                    std::ptr::copy_nonoverlapping(hv.as_ptr(), (self.f.contents(m.v) as *mut f32).add(at), hv.len());
                }
                m.synced = c.len;
            }
            c.kept = c.len;
        }
        true
    }

    /// The recurrent states as device buffers: wrapped in place (re-wrapped when one moved), or
    /// copies (filled from the host here, copied back after the step).
    fn sync_states(&self, st: &mut LamqSlot, states: &[&mut [f32]]) -> bool {
        if states.len() != self.states.len() {
            return false;
        }
        st.states.resize_with(states.len(), || (0, 0, None));
        for (i, ((addr, len, buf), s)) in st.states.iter_mut().zip(states).enumerate() {
            if s.len() != self.states[i] {
                return false;
            }
            let (a, l) = (s.as_ptr() as usize, s.len() * 4);
            if *addr != a || *len != l || buf.is_none() {
                if let Some((b, _, _)) = buf.take() {
                    unsafe { (self.f.void)(b, self.f.s_release) };
                }
                let Some((b, off)) = self.be.wrap_raw(s.as_ptr() as *const u8, l) else {
                    return false;
                };
                let inplace = self.f.contents(b) as usize + off == a;
                let (b, off) = if inplace {
                    (b, off)
                } else {
                    unsafe { (self.f.void)(b, self.f.s_release) };
                    match new_buffer(self.be, l) {
                        Some(b) => (b, 0),
                        None => return false,
                    }
                };
                (*addr, *len, *buf) = (a, l, Some((b, off, inplace)));
            }
            if let Some((b, off, false)) = *buf {
                unsafe { std::ptr::copy_nonoverlapping(s.as_ptr() as *const u8, self.f.contents(b).add(off), l) };
            }
        }
        true
    }

    fn resolve(&self, b: B, st: &LamqSlot) -> (Id, usize) {
        match b {
            B::A(usize::MAX) => (self.arena, self.strengths_off),
            B::A(o) => (self.arena, o),
            B::C(o) => (self.consts, o),
            B::W(id, o) => (id, o),
            B::Kv(i, v) => (if v { st.kv[i].v } else { st.kv[i].k }, 0),
            B::St(i) => {
                let (id, off, _) = st.states[i].2.unwrap();
                (id, off)
            }
        }
    }

    /// Encodes `op` (not the experts or the routing marks) at position `pos`.
    fn encode(&self, e: &FastEnc, op: &LOp, st: &LamqSlot, pos: usize, cs: &[f32]) {
        let bind = |b: B, i: usize| {
            let (id, o) = self.resolve(b, st);
            e.buf(id, o, i);
        };
        let wv = |w: &[u32], i: usize| {
            // SAFETY: u32 words as f32 bit patterns (the kernel reads its struct).
            let f = unsafe { std::slice::from_raw_parts(w.as_ptr() as *const f32, w.len()) };
            e.bytes_slice(f, i);
        };
        match op {
            LOp::D {
                pipe,
                bufs,
                words,
                grid,
                threads,
            } => {
                e.pipe(*pipe);
                for &(b, i) in bufs {
                    bind(b, i);
                }
                for (w, i) in words {
                    wv(w, *i);
                }
                e.dispatch(*grid, *threads);
            }
            LOp::QkRope {
                pipe,
                qkv,
                qo,
                kv,
                qn,
                kn,
                p,
                cs: c0,
                threads,
            } => {
                let mut p = *p;
                p[7] = pos as u32;
                e.pipe(*pipe);
                e.buf(self.arena, *qkv, 0);
                e.buf(self.arena, *qo, 1);
                bind(B::Kv(*kv, false), 2);
                bind(B::Kv(*kv, true), 3);
                bind(*qn, 4);
                bind(*kn, 5);
                wv(&p, 6);
                e.bytes_slice(&cs[*c0..*c0 + 2 * p[3] as usize], 7);
                e.dispatch(((p[0] + 2 * p[1]) as usize, 1), *threads);
            }
            LOp::QsaKey { pipe, k, kv, w, p, cs: c0 } => {
                let mut p = *p;
                p[3] = pos as u32;
                e.pipe(*pipe);
                e.buf(self.arena, *k, 0);
                bind(B::Kv(*kv, false), 1);
                bind(B::Kv(*kv, true), 2);
                bind(*w, 3);
                wv(&p, 4);
                e.bytes_slice(&cs[*c0..*c0 + 2 * p[2] as usize], 5);
                e.dispatch((1, 1), p[0] as usize);
            }
            LOp::QsaSel {
                score,
                topk,
                q,
                kv,
                w,
                p,
                cs: c0,
                scores,
                sel,
                top,
                r,
            } => {
                let nb = (pos + 1) / r;
                if nb <= *top {
                    return;
                }
                let mut p = *p;
                p[3] = pos as u32;
                e.pipe(*score);
                e.buf(self.arena, *q, 0);
                bind(B::Kv(*kv, true), 1);
                bind(*w, 2);
                e.buf(self.arena, *scores, 3);
                wv(&p, 4);
                e.bytes_slice(&cs[*c0..*c0 + 2 * p[2] as usize], 5);
                e.dispatch_flat(nb, 1, 256);
                e.barrier();
                e.pipe(*topk);
                e.buf(self.arena, *scores, 0);
                e.buf(self.arena, *sel, 1);
                wv(&[0, *top as u32, *r as u32, pos as u32], 2);
                e.dispatch((1, 1), e.fit(1024, 32));
            }
            LOp::Attn {
                plain,
                sel_pipe,
                combine,
                q,
                out,
                kv,
                gate,
                nh,
                nkv,
                hd,
                grp,
                scale,
                sel,
                r,
                top,
            } => {
                let nb = (pos + 1) / r;
                let (pipe, n) = if nb > *top {
                    e.buf(self.arena, *sel, 7);
                    (*sel_pipe, top * r + pos + 1 - nb * r)
                } else {
                    (*plain, pos + 1)
                };
                let chunk = n.div_ceil(64).next_multiple_of(256).max(256);
                let nsplit = n.div_ceil(chunk);
                let (gb, gs) = gate.unwrap_or((*out, 0));
                let ap = [
                    *nh as u32,
                    *nkv as u32,
                    n as u32,
                    0,
                    scale.to_bits(),
                    gate.is_some() as u32,
                    gs as u32,
                    0,
                    nsplit as u32,
                    chunk as u32,
                    0,
                    0,
                ];
                e.pipe(pipe);
                e.buf(self.arena, *q, 0);
                bind(B::Kv(*kv, false), 1);
                bind(B::Kv(*kv, true), 2);
                e.buf(self.arena, *out, 3);
                e.buf(self.arena, gb, 4);
                wv(&ap, 5);
                e.buf(self.arena, self.part, 6);
                e.dispatch((nh / grp, nsplit), 256);
                if nsplit > 1 {
                    e.barrier();
                    e.pipe(*combine);
                    e.buf(self.arena, self.part, 0);
                    e.buf(self.arena, *out, 1);
                    e.buf(self.arena, gb, 2);
                    wv(&ap, 3);
                    wv(&[*hd as u32], 4);
                    e.dispatch((*nh, 1), e.fit(256, 32));
                }
            }
            LOp::Barrier => e.barrier(),
            LOp::RouteDone | LOp::Experts { .. } => unreachable!(),
        }
    }

    /// Encodes layer `lx`'s experts (their descriptors written at `lx.xtab`).
    fn encode_experts(&self, e: &FastEnc, lx: &LayerX, x: usize, y: usize, add: bool) {
        let xb = XBufs {
            arena: self.arena,
            consts: self.consts,
            tables: self.tables,
            xs: self.xs,
        };
        let signs = if lx.prefolded { None } else { Some(lx.signs) };
        encode_experts(e, self.pipes, &xb, (lx.h, lx.inter, lx.k), signs, lx.nv, lx.xtab, x, y, add);
    }

    /// [`read_slots_with`] of the plan's cold store.
    fn read_slots(&self, l: usize, need: &[(usize, usize, usize)], cache: &mut Option<ColdCache>) -> bool {
        match self.cold.as_ref() {
            Some(store) => read_slots_with(store, l, need, cache),
            None => false,
        }
    }

    /// Reads the cold experts the device predicted for layer `lx` (`psel`: the top experts of
    /// its router over the previous layer's MoE input) into the cache while the device runs the
    /// previous layer's experts (whose slots, and those of the previous pass, stay).
    fn prefetch_experts(&self, lx: &LayerX, psel: usize, cache: &mut Option<ColdCache>) {
        let Some(c) = cache.as_mut() else { return };
        let base = self.f.contents(self.arena);
        c.slots.advance();
        c.prefetched = true;
        // SAFETY: the prediction contains k expert ids in the arena.
        let predicted = unsafe { std::slice::from_raw_parts(base.add(psel).cast::<u32>(), lx.k) };
        c.slots.protect(lx.layer, predicted.iter().map(|&x| x as usize));
        let mut need = Vec::new();
        for &id in predicted {
            let x = id as usize;
            if x >= lx.n || lx.hot[x].is_some() {
                continue;
            }
            let Some(cd) = lx.cold[x] else { continue };
            let Some((s, read)) = c.slots.claim_bytes(lx.layer, x, cd.nbytes, true) else {
                break;
            };
            if read {
                c.pf[s] = true;
                c.pf_reads += 1;
                need.push((s, x, cd.nbytes));
            }
        }
        if !need.is_empty() {
            let bytes: usize = need.iter().map(|n| n.2).sum();
            if self.read_slots(lx.layer, &need, cache)
                && let Some(store) = &self.cold
            {
                store.prefetch.note(0, need.len() as u64, bytes as u64);
            }
        }
    }

    /// The chosen experts of layer `lx` (read from `sel` in the arena) as descriptors at its
    /// `xtab`: the resident ones in place, the cold ones from the cache (read from the cold file
    /// first if missing). False if a read failed.
    fn prepare_experts(&self, lx: &LayerX, sel: usize, cache: &mut Option<ColdCache>) -> bool {
        let k = lx.k;
        let base = self.f.contents(self.arena);
        let mut chosen: Vec<(u32, f32)> = (0..k)
            .map(|j| unsafe {
                let p = base.add(sel) as *const f32;
                ((*p.add(j)).to_bits(), *p.add(k + j))
            })
            .collect();
        // (The CPU path's order: ascending experts.)
        chosen.sort_by_key(|c| c.0);
        if chosen.iter().any(|c| c.0 as usize >= lx.n) {
            return false;
        }
        let mut addrs = vec![[0u64; 8]; k];
        let mut need: Vec<(usize, usize, usize)> = Vec::new();
        let (mut hits, mut misses, mut bytes) = (0u64, 0u64, 0u64);
        if let Some(c) = cache.as_mut() {
            // (A prefetch for this layer started its pass already.)
            if !std::mem::take(&mut c.prefetched) {
                c.slots.advance();
            }
            c.slots
                .protect(lx.layer, chosen.iter().map(|&(x, _)| x as usize).filter(|&x| lx.hot[x].is_none()));
        }
        for (j, &(x, _)) in chosen.iter().enumerate() {
            let x = x as usize;
            if let Some(a) = lx.hot[x] {
                addrs[j] = a;
                continue;
            }
            let (Some(c), Some(cd)) = (cache.as_mut(), lx.cold[x]) else {
                return false;
            };
            let Some((s, read)) = c.slots.claim_bytes(lx.layer, x, cd.nbytes, false) else {
                return false;
            };
            if read {
                c.pf[s] = false;
                misses += 1;
                bytes += cd.nbytes as u64;
                need.push((s, x, cd.nbytes));
            } else {
                hits += 1;
                if std::mem::take(&mut c.pf[s]) {
                    c.pf_used += 1;
                }
            }
            addrs[j] = cold_addrs(c, s, &cd);
        }
        if !need.is_empty() && !self.read_slots(lx.layer, &need, cache) {
            return false;
        }
        if let Some(c) = cache.as_mut() {
            c.slots.decoded(lx.layer, self.layers.len(), &chosen);
        }
        if let Some(store) = &self.cold {
            store.decode.note(hits, misses, bytes);
        }
        for (j, &(x, w)) in chosen.iter().enumerate() {
            let x = x as usize;
            // SAFETY: the layer's descriptor slots in the arena (k of them).
            unsafe {
                base.add(lx.xtab + j * XD_BYTES)
                    .cast::<Descriptor>()
                    .write(lx.descriptor(x, addrs[j], w));
            }
        }
        true
    }
}

impl DecodePlan for LamqPlan {
    fn step(&self, slot: &mut Slot, s: Step) -> bool {
        if s.t != 1 || s.scratch {
            return false;
        }
        let _one = self.busy.lock().unwrap_or_else(|e| e.into_inner());
        let st = self.slot_of(slot);
        if !self.sync_kv(st, s.kv, s.pos) || !self.sync_states(st, s.states) {
            return false;
        }
        let f = &self.f;
        let base = f.contents(self.arena);
        unsafe {
            let (o, n) = self.input;
            if s.x.len() < n {
                return false;
            }
            std::ptr::copy_nonoverlapping(s.x.as_ptr(), base.add(o) as *mut f32, n);
            if let Some((o, n)) = self.input2 {
                if s.x2.len() < n {
                    return false;
                }
                std::ptr::copy_nonoverlapping(s.x2.as_ptr(), base.add(o) as *mut f32, n);
            }
            for (i, sg) in self.strengths.iter().enumerate() {
                *(base.add(self.strengths_off) as *mut f32).add(i) = sg.get();
            }
        }
        // The CPU path's cold cache gives its memory back while the device decodes.
        if let Some(c) = &self.cold
            && c.cached().0 > 0
        {
            c.trim();
        }
        let mut cache = self.cache.lock().unwrap_or_else(|e| e.into_inner());
        let be = self.be;
        if let Some(at) = self.route_error {
            // SAFETY: a private, aligned word in the step's locked arena.
            unsafe { base.add(at).cast::<u32>().write(0) };
        }
        let trace = trace();
        let profile = std::env::var_os("OXINFER_LAMQ_PROFILE").is_some();
        let mut prof: HashMap<String, (f64, usize)> = HashMap::new();
        let mut stage: Vec<String> = Vec::new();
        let t0 = std::time::Instant::now();
        let (mut t_wait, mut t_prep) = (0f64, 0f64);
        // The step's event values: routing j done (`ev_route`), experts j ready (`ev_ready`).
        let nx = self.xorder.len() as u64;
        let ev0 = self.ev_next.fetch_add(nx + 2, Ordering::Relaxed);
        let ok = unsafe {
            let pool = (be.sels.pool_push)();
            let get_ev: MsgU = be.o.msg_send();
            let set_ev: unsafe extern "C" fn(Id, super::Sel, u64) = be.o.msg_send();
            let enc_ev: unsafe extern "C" fn(Id, super::Sel, Id, u64) = be.o.msg_send();
            let (s_get, s_set) = (be.o.sel(c"signaledValue"), be.o.sel(c"setSignaledValue:"));
            let (s_sig, s_wait_ev) = (be.o.sel(c"encodeSignalEvent:value:"), be.o.sel(c"encodeWaitForEvent:value:"));
            let mut cbs: Vec<Id> = Vec::new();
            let new_enc = |cb: Id| {
                let enc = (f.enc_type)(cb, f.s_enc_type, 1); // MTLDispatchTypeConcurrent
                if self.route_error.is_some() {
                    // Declare indirect resources once for the whole step.
                    FastEnc::new(enc, f).use_resources(&self.res);
                }
                enc
            };
            let mut cb = (f.msg0)(be.queue, f.s_cb);
            let mut enc = new_enc(cb);
            let mut ok = true;
            // Routing marks committed, layers whose experts are prepared.
            let (mut routed, mut ready) = (0u64, 0u64);
            // Prepares layer `ready`'s experts (its routing done) and lets the device go on.
            let mut prepare = |ready: &mut u64, ok: &mut bool| {
                let tp = std::time::Instant::now();
                let (xi, sel, pred) = self.xorder[*ready as usize];
                if !self.prepare_experts(&self.layers[xi], sel, &mut cache) {
                    *ok = false;
                }
                *ready += 1;
                set_ev(self.ev_ready, s_set, ev0 + *ready);
                // The next layer's predicted cold experts, while the device runs these.
                if *ok && let (Some(ps), Some(nx)) = (pred, self.layers.get(xi + 1)) {
                    self.prefetch_experts(nx, ps, &mut cache);
                }
                t_prep += tp.elapsed().as_secs_f64();
            };
            // Waits for routing `j` (false on a device failure or after 10 s).
            let mut wait_route = |j: u64, cbs: &[Id]| -> bool {
                let tw = std::time::Instant::now();
                let mut spins = 0u32;
                while get_ev(self.ev_route, s_get) < ev0 + j + 1 {
                    std::hint::spin_loop();
                    spins += 1;
                    if spins.is_multiple_of(1 << 12) {
                        let failed = cbs.iter().any(|&c| (f.status)(c, f.s_status) == 5);
                        if failed || tw.elapsed().as_secs() >= 10 {
                            return false;
                        }
                        if spins >= 1 << 16 {
                            std::thread::yield_now();
                        }
                    }
                }
                t_wait += tw.elapsed().as_secs_f64();
                true
            };
            let mut routes = self.xorder.iter();
            for op in &self.ops {
                match op {
                    LOp::RouteDone if self.route_error.is_some() => {
                        // The selected descriptors can be gathered beside
                        // the shared expert, after the preceding top-k op.
                        let &(xi, sel, _) = routes.next().unwrap();
                        let lx = &self.layers[xi];
                        let e = FastEnc::new(enc, f);
                        e.barrier();
                        e.pipe(self.pipes.route);
                        e.buf(self.consts, lx.all, 0);
                        e.buf(self.arena, sel, 1);
                        e.buf(self.arena, lx.xtab, 2);
                        e.bytes(&[lx.n as u32, lx.k as u32], 3);
                        e.buf(self.arena, self.route_error.unwrap(), 4);
                        e.dispatch((1, 1), 32);
                    }
                    LOp::RouteDone => {
                        (f.void)(enc, f.s_end);
                        routed += 1;
                        enc_ev(cb, s_sig, self.ev_route, ev0 + routed);
                        (f.void)(cb, f.s_commit);
                        cbs.push(cb);
                        cb = (f.msg0)(be.queue, f.s_cb);
                        enc = new_enc(cb);
                    }
                    LOp::Experts { i, x, y, add, .. } => {
                        if self.route_error.is_some() {
                            FastEnc::new(enc, f).barrier();
                        } else {
                            (f.void)(enc, f.s_end);
                            // Normally we can prepare late routes after encoding the
                            // rest of the step. Profiling waits for this buffer now, so
                            // the host must satisfy its shared event before that wait.
                            while ok && ready < routed {
                                if get_ev(self.ev_route, s_get) <= ev0 + ready {
                                    if !profile {
                                        break;
                                    }
                                    if !wait_route(ready, &cbs) {
                                        ok = false;
                                        break;
                                    }
                                }
                                prepare(&mut ready, &mut ok);
                            }
                            if !ok {
                                enc = new_enc(cb);
                                break;
                            }
                            enc_ev(cb, s_wait_ev, self.ev_ready, ev0 + routed);
                            enc = new_enc(cb);
                            FastEnc::new(enc, f).use_resources(&self.res);
                        }
                        let e = FastEnc::new(enc, f);
                        self.encode_experts(&e, &self.layers[*i], *x, *y, *add);
                        if profile {
                            (f.void)(enc, f.s_end);
                            (f.void)(cb, f.s_commit);
                            (f.void)(cb, f.s_wait);
                            let time: unsafe extern "C" fn(Id, super::Sel) -> f64 = be.o.msg_send();
                            let gt = time(cb, be.o.sel(c"GPUEndTime")) - time(cb, be.o.sel(c"GPUStartTime"));
                            let name = if self.route_error.is_some() {
                                "experts (resident)"
                            } else {
                                "experts (with the wait for the host)"
                            };
                            let e = prof.entry(name.into()).or_insert((0.0, 0));
                            e.0 += gt;
                            e.1 += 1;
                            cbs.push(cb);
                            cb = (f.msg0)(be.queue, f.s_cb);
                            enc = new_enc(cb);
                        }
                    }
                    LOp::Barrier if profile => {
                        // Each stage in a command buffer of its own, timed by its ops' kernels.
                        (f.void)(enc, f.s_end);
                        (f.void)(cb, f.s_commit);
                        (f.void)(cb, f.s_wait);
                        let time: unsafe extern "C" fn(Id, super::Sel) -> f64 = be.o.msg_send();
                        let gt = time(cb, be.o.sel(c"GPUEndTime")) - time(cb, be.o.sel(c"GPUStartTime"));
                        stage.sort_unstable();
                        stage.dedup();
                        let e = prof.entry(stage.join("+")).or_insert((0.0, 0));
                        e.0 += gt;
                        e.1 += 1;
                        stage.clear();
                        cbs.push(cb);
                        cb = (f.msg0)(be.queue, f.s_cb);
                        enc = new_enc(cb);
                    }
                    op => {
                        if profile {
                            stage.push(match op {
                                LOp::D { pipe, words, .. } => {
                                    let n = self.names.get(&(*pipe as usize)).map(String::as_str).unwrap_or("?");
                                    if n.starts_with("lq_mv") {
                                        format!("{n}({}x{})", words[0].0[0], words[0].0[1])
                                    } else {
                                        n.to_string()
                                    }
                                }
                                LOp::QkRope { .. } => "qk_rope".into(),
                                LOp::QsaKey { .. } => "qsa_key".into(),
                                LOp::QsaSel { .. } => "qsa_sel".into(),
                                LOp::Attn { .. } => "attn".into(),
                                _ => "?".into(),
                            });
                        }
                        self.encode(&FastEnc::new(enc, f), op, st, s.pos, s.rope_cs)
                    }
                }
            }
            if ok && s.logits.is_some() {
                FastEnc::new(enc, f).barrier();
                for op in &self.head {
                    self.encode(&FastEnc::new(enc, f), op, st, s.pos, s.rope_cs);
                }
            }
            (f.void)(enc, f.s_end);
            (f.void)(cb, f.s_commit);
            cbs.push(cb);
            // The layers left: each one's experts once its routing is in.
            while ok && ready < routed {
                if !wait_route(ready, &cbs) {
                    ok = false;
                    break;
                }
                prepare(&mut ready, &mut ok);
            }
            if !ok {
                // (Let the device run through whatever it waits for.)
                set_ev(self.ev_ready, s_set, ev0 + nx + 1);
            }
            let tf = std::time::Instant::now();
            for &c in &cbs {
                (f.void)(c, f.s_wait);
                ok &= super::decode::waited(be, c, (f.status)(c, f.s_status));
            }
            if let Some(at) = self.route_error {
                ok &= base.add(at).cast::<u32>().read() == 0;
            }
            if trace {
                let time: unsafe extern "C" fn(Id, super::Sel) -> f64 = be.o.msg_send();
                let busy: f64 = cbs
                    .iter()
                    .map(|&c| time(c, be.o.sel(c"GPUEndTime")) - time(c, be.o.sel(c"GPUStartTime")))
                    .sum();
                let span = time(*cbs.last().unwrap(), be.o.sel(c"GPUEndTime")) - time(cbs[0], be.o.sel(c"GPUStartTime"));
                eprintln!(
                    "[lamq step {}: {:.2} ms, routing waits {:.2}, expert reads {:.2}, last wait {:.2}; gpu {:.2} (command buffers' spans {:.2}); {} command buffers; prefetched {} used {}]",
                    s.pos,
                    t0.elapsed().as_secs_f64() * 1e3,
                    t_wait * 1e3,
                    t_prep * 1e3,
                    tf.elapsed().as_secs_f64() * 1e3,
                    span * 1e3,
                    busy * 1e3,
                    cbs.len(),
                    cache.as_ref().map_or(0, |c| c.pf_reads),
                    cache.as_ref().map_or(0, |c| c.pf_used),
                );
            }
            if profile {
                let mut v: Vec<_> = prof.iter().collect();
                v.sort_by(|a, b| b.1.0.total_cmp(&a.1.0));
                let tot: f64 = v.iter().map(|x| x.1.0).sum();
                eprintln!("[lamq profile, step {}: {:.2} ms in stages]", s.pos, tot * 1e3);
                for (n, (t, c)) in v.iter().take(25) {
                    eprintln!("  {:8.3} ms {c:5} {:6.1} us  {n}", t * 1e3, t * 1e6 / *c as f64);
                }
            }
            (be.sels.pool_pop)(pool);
            ok
        };
        drop(cache);
        if !ok {
            if std::env::var_os("OXINFER_GPU_PLAN_DEBUG").is_some() {
                eprintln!("[LookAtMyQuant metal step failed at {}]", s.pos);
            }
            // The device had started: the host caches get a step's row only once it has
            // completed, the device copies' row of this position is written again by the
            // step that follows, and the caller is told that the recurrent states, updated
            // in place, may hold a part of the step.
            st.failed = true;
            return false;
        }
        // Outputs.
        unsafe {
            let (o, n) = self.hidden;
            let n = n.min(s.hidden.len());
            std::ptr::copy_nonoverlapping(base.add(o) as *const f32, s.hidden.as_mut_ptr(), n);
            if let (Some((o, n)), Some(c)) = (self.capture, s.capture) {
                let n = n.min(c.len());
                std::ptr::copy_nonoverlapping(base.add(o) as *const f32, c.as_mut_ptr(), n);
            }
            super::decode::pass_ran(&mut s.hidden[..n]);
            if let Some(l) = s.logits {
                let (o, n) = self.logits;
                let n = n.min(l.len());
                std::ptr::copy_nonoverlapping(base.add(o) as *const f32, l.as_mut_ptr(), n);
                super::decode::make_wrong(&mut l[..n]);
            }
        }
        // The states copied back (where they are copies), the new keys and values appended.
        for ((_, _, b), h) in st.states.iter().zip(s.states.iter_mut()) {
            if let Some((id, off, false)) = *b {
                unsafe { std::ptr::copy_nonoverlapping(f.contents(id).add(off), h.as_mut_ptr() as *mut u8, h.len() * 4) };
            }
        }
        for (i, (m, c)) in st.kv.iter_mut().zip(s.kv.iter_mut()).enumerate() {
            let row = self.kv[i].0 * self.kv[i].1;
            unsafe {
                let k = std::slice::from_raw_parts((f.contents(m.k) as *const f32).add(s.pos * row), row);
                let v = std::slice::from_raw_parts((f.contents(m.v) as *const f32).add(s.pos * row), row);
                c.push(k, v, 1);
            }
            c.kept = c.len;
            m.synced = c.len;
        }
        true
    }
}

// ----------------------------------------------------------------------------- prompt experts

/// What a prompt pass's routed experts take from a pack's decode plan (its buffers, the layers'
/// experts, the cold-expert cache), and an arena of their own.
struct PromptCore {
    be: &'static MetalBackend,
    pipes: &'static Pipes,
    consts: Id,
    tables: Id,
    /// Buffers the expert kernels reach through addresses.
    res: Vec<Id>,
    layers: Vec<LayerX>,
    cold: Option<Arc<crate::lamq::ColdStore>>,
    cache: Arc<Mutex<Option<ColdCache>>>,
    /// The prompt passes' arena and its size.
    arena: Mutex<(Id, usize)>,
}
unsafe impl Send for PromptCore {}
unsafe impl Sync for PromptCore {}

impl Drop for PromptCore {
    fn drop(&mut self) {
        let a = self.arena.get_mut().unwrap_or_else(|e| e.into_inner()).0;
        if !a.is_null() {
            let f = Fns::new(self.be);
            unsafe { (f.void)(a, f.s_release) };
        }
    }
}

/// A layer's experts (`crate::lamq::Experts`, by address) in a live plan.
struct PromptEntry {
    experts: usize,
    layer: usize,
    plan: usize,
    core: Arc<PromptCore>,
}

/// The pack layers whose prompt passes can run their routed experts on the device (the decode
/// plans register theirs; a plan's drop takes them out before its buffers go).
static PROMPTS: Mutex<Vec<PromptEntry>> = Mutex::new(Vec::new());

/// The routed experts of a prompt pass of `t` tokens (`x` `[t, h]`, `routes` per token) added to
/// `y`, on the device of the decode plan of the model `ex` belongs to: the pairs of (expert,
/// token) grouped by expert, the experts' codes decoded once for up to 8 of their tokens, in
/// batches of experts the cold-expert cache holds (the cold ones read into it first). False
/// (nothing changed) where the plan cannot (no plan yet, a device failure).
pub(crate) fn experts_prompt(ex: usize, x: &[f32], t: usize, routes: &[Vec<(usize, f32)>], y: &mut [f32]) -> bool {
    let reg = PROMPTS.lock().unwrap_or_else(|e| e.into_inner());
    let Some(ent) = reg.iter().find(|e| e.experts == ex) else {
        return false;
    };
    let core = &ent.core;
    let lx = &core.layers[ent.layer];
    let (h, mi, k, ne) = (lx.h, lx.inter, lx.k, lx.n);
    if routes.len() < t || x.len() < t * h || y.len() < t * h || routes.iter().any(|r| r.len() > k) {
        return false;
    }
    // The tokens of each expert, in token order.
    let mut by: Vec<Vec<(u32, f32)>> = vec![Vec::new(); ne];
    for (tk, r) in routes[..t].iter().enumerate() {
        for &(e, w) in r {
            if e >= ne {
                return false;
            }
            by[e].push((tk as u32, w));
        }
    }
    let used: Vec<usize> = (0..ne).filter(|&e| !by[e].is_empty()).collect();
    let mut cache = core.cache.lock().unwrap_or_else(|e| e.into_inner());
    let Some(batches) = crate::lamq::slots::ExpertSlots::prompt_batches(cache.as_ref().map(|c| &c.slots), &used, |e| {
        lx.cold[e].filter(|_| lx.hot[e].is_none()).map(|cd| cd.nbytes)
    }) else {
        return false;
    };
    let pmax = batches
        .iter()
        .map(|b| b.iter().map(|&e| by[e].len()).sum::<usize>())
        .max()
        .unwrap_or(0);
    // The arena: x, its rotation, the per-token sums, then per pair: descriptor, token,
    // gate/up outputs, activations, down outputs; the tiles and the tokens' pair lists.
    let mut lay = 0usize;
    let mut take = |b: usize| {
        let o = lay;
        lay += b.next_multiple_of(256);
        o
    };
    let (xo, xro, yo) = (take(4 * t * h), take(4 * t * h), take(4 * t * h));
    let (xdo, pto, go, ao, dout) = (
        take(XD_BYTES * pmax),
        take(4 * pmax),
        take(4 * pmax * 2 * mi),
        take(4 * pmax * mi),
        take(4 * pmax * h),
    );
    let (tlo, tpo) = (take(8 * pmax), take(8 * t * k));
    let be = core.be;
    let f = Fns::new(be);
    let mut ar = core.arena.lock().unwrap_or_else(|e| e.into_inner());
    if ar.1 < lay {
        if !ar.0.is_null() {
            unsafe { (f.void)(ar.0, f.s_release) };
        }
        let Some(b) = new_buffer(be, lay) else {
            *ar = (std::ptr::null_mut(), 0);
            return false;
        };
        *ar = (b, lay);
    }
    let arena = ar.0;
    let base = f.contents(arena);
    unsafe {
        std::ptr::copy_nonoverlapping(x.as_ptr(), base.add(xo) as *mut f32, t * h);
        std::ptr::write_bytes(base.add(yo), 0, 4 * t * h);
    }
    let pipes = core.pipes;
    let wv = |e: &FastEnc, w: &[u32], i: usize| {
        let fl = unsafe { std::slice::from_raw_parts(w.as_ptr() as *const f32, w.len()) };
        e.bytes_slice(fl, i);
    };
    let mut ok = true;
    for (bi, &batch) in batches.iter().enumerate() {
        // The batch's experts: in place, or read into the cache.
        let mut addrs: Vec<[u64; 8]> = Vec::with_capacity(batch.len());
        let mut need = Vec::new();
        let mut hits = 0;
        if let Some(c) = cache.as_mut() {
            c.slots.advance();
            c.prefetched = false;
            c.slots.protect(lx.layer, batch.iter().copied().filter(|&x| lx.hot[x].is_none()));
        }
        for &e in batch {
            if let Some(a) = lx.hot[e] {
                addrs.push(a);
                continue;
            }
            let (Some(c), Some(cd)) = (cache.as_mut(), lx.cold[e]) else {
                return false;
            };
            let Some((sl, read)) = c.slots.claim_bytes(lx.layer, e, cd.nbytes, false) else {
                return false;
            };
            if read {
                c.pf[sl] = false;
                need.push((sl, e, cd.nbytes));
            } else {
                hits += 1;
            }
            addrs.push(cold_addrs(c, sl, &cd));
        }
        if !need.is_empty() {
            let Some(store) = core.cold.as_ref() else { return false };
            if !read_slots_with(store, lx.layer, &need, &mut cache) {
                return false;
            }
        }
        // A warm prompt can hit every slot without scheduling a read.
        if let Some(store) = &core.cold {
            store.prompt.note(hits, need.len() as u64, need.iter().map(|n| n.2 as u64).sum());
        }
        // Pairs, tiles and the tokens' lists.
        let mut tiles: Vec<u32> = Vec::new();
        let mut np = 0usize;
        let mut tp: Vec<u32> = vec![u32::MAX; t * 2 * k];
        let mut fill = vec![0usize; t];
        unsafe {
            for (j, &e) in batch.iter().enumerate() {
                let p0 = np;
                for &(tk, w) in &by[e] {
                    base.add(xdo + np * XD_BYTES)
                        .cast::<Descriptor>()
                        .write(lx.descriptor(e, addrs[j], w));
                    *(base.add(pto) as *mut u32).add(np) = tk;
                    let (tk, q) = (tk as usize, &mut fill[tk as usize]);
                    tp[tk * 2 * k + *q] = np as u32;
                    tp[tk * 2 * k + k + *q] = w.to_bits();
                    *q += 1;
                    np += 1;
                }
                let mut q = p0;
                while q < np {
                    let c = (np - q).min(8);
                    tiles.extend([q as u32, c as u32]);
                    q += c;
                }
            }
            std::ptr::copy_nonoverlapping(tiles.as_ptr(), base.add(tlo) as *mut u32, tiles.len());
            std::ptr::copy_nonoverlapping(tp.as_ptr(), base.add(tpo) as *mut u32, tp.len());
        }
        let nt = tiles.len() / 2;
        let pr = |n_out: usize, n_in: usize| -> [u32; 8] {
            [
                n_out as u32,
                n_in as u32,
                np as u32,
                0,
                (1.0 / ((2 * mi) as f32).sqrt()).to_bits(),
                (1.0 / (mi as f32).sqrt()).to_bits(),
                (1.0 / (h as f32).sqrt()).to_bits(),
                0,
            ]
        };
        unsafe {
            let pool = (be.sels.pool_push)();
            let cb = (f.msg0)(be.queue, f.s_cb);
            let enc = (f.enc_type)(cb, f.s_enc_type, 1);
            let e = FastEnc::new(enc, &f);
            e.use_resources(&core.res);
            if bi == 0 {
                // The gate/up input transform of every token.
                e.pipe(pipes.fold);
                e.buf(arena, xo, 0);
                e.buf(arena, xro, 1);
                e.buf(core.consts, lx.signs, 2);
                wv(&e, &[(t * h) as u32, h as u32, 2, (1.0 / (h as f32).sqrt()).to_bits()], 3);
                e.dispatch((t, 1), e.fit((h / 2).min(1024), 32));
                e.barrier();
            }
            // The two formats use disjoint output rows and the same
            // tiles. The gate/up's per-pair rotation for nvfp4r can use
            // the down-output area until the next projection starts.
            let project = |side: usize, n_out: usize, n_in: usize, input: usize, output: usize| {
                let params = [n_out as u32, n_in as u32, side as u32, side as u32];
                let grid = (n_out.div_ceil(32), nt);
                if batch.iter().any(|&id| lx.kinds[id][side] != 300) {
                    e.pipe(pipes.pgemm);
                    e.buf(arena, xdo, 0);
                    e.buf(core.tables, 0, 1);
                    e.buf(arena, input, 2);
                    e.buf(arena, output, 3);
                    wv(&e, &params, 4);
                    e.buf(arena, tlo, 5);
                    e.buf(arena, pto, 6);
                    e.dispatch(grid, 256);
                }
                if batch.iter().any(|&id| lx.kinds[id][side] == 300) {
                    let rotated = if side == 0 {
                        e.pipe(pipes.pnv_fold);
                        e.buf(arena, xdo, 0);
                        e.buf(arena, xo, 1);
                        e.buf(arena, dout, 2);
                        wv(&e, &pr(n_out, n_in), 3);
                        e.buf(arena, pto, 4);
                        e.dispatch(((h / 16).div_ceil(64), np), 64);
                        e.barrier();
                        dout
                    } else {
                        input
                    };
                    e.pipe(pipes.pnv);
                    e.buf(arena, xdo, 0);
                    e.buf(arena, rotated, 1);
                    e.buf(arena, output, 2);
                    wv(&e, &params, 3);
                    e.buf(arena, tlo, 4);
                    e.dispatch(grid, 256);
                }
                e.barrier();
            };
            project(0, 2 * mi, h, xro, go);
            e.pipe(pipes.xmid);
            e.buf(arena, xdo, 0);
            e.buf(arena, go, 1);
            e.buf(arena, ao, 2);
            wv(&e, &pr(mi, 2 * mi), 3);
            e.dispatch((np, 1), e.fit(mi.min(1024), 32));
            e.barrier();
            project(1, h, mi, ao, dout);
            e.pipe(pipes.xunf);
            e.buf(arena, xdo, 0);
            e.buf(arena, dout, 1);
            wv(&e, &pr(h, mi), 2);
            e.dispatch((np, 1), e.fit((h / 2).min(1024), 32));
            e.barrier();
            e.pipe(pipes.pcomb);
            e.buf(arena, dout, 0);
            e.buf(arena, yo, 1);
            e.buf(arena, tpo, 2);
            wv(&e, &[h as u32, k as u32, 0, 0], 3);
            e.dispatch_flat(h, t, 256);
            (f.void)(enc, f.s_end);
            (f.void)(cb, f.s_commit);
            (f.void)(cb, f.s_wait);
            ok &= super::decode::waited(be, cb, (f.status)(cb, f.s_status));
            (be.sels.pool_pop)(pool);
        }
        if !ok {
            return false;
        }
    }
    // The sums added to y (the shared expert's output already there).
    let ys = unsafe { std::slice::from_raw_parts(base.add(yo) as *const f32, t * h) };
    if let Some(c) = cache.as_mut() {
        c.slots.finish_prompt(lx.layer, core.layers.len(), &by);
    }
    for (o, v) in y[..t * h].iter_mut().zip(ys) {
        *o += *v;
    }
    super::decode::pass_ran(&mut y[..t * h]);
    #[cfg(test)]
    for side in 0..2 {
        if used.iter().any(|&id| lx.kinds[id][side] == 300) {
            NV_PROMPT_SIDES.fetch_or(1 << side, Ordering::Relaxed);
        }
    }
    true
}

#[cfg(test)]
pub(crate) static NV_PROMPT_SIDES: AtomicUsize = AtomicUsize::new(0);

/// The device addresses of a cold expert's parts in cache slot `sl`.
fn cold_addrs(c: &ColdCache, sl: usize, cd: &crate::lamq::ColdDesc) -> [u64; 8] {
    expert_addrs(c.gpu + c.slots.offset(sl) as u64, cd)
}

fn expert_addrs(at: u64, cd: &crate::lamq::ColdDesc) -> [u64; 8] {
    let d = cd.x;
    // (Part offsets: 0 is the entry's first part, the gate/up codes, never a sign part.)
    let off = |o: usize| if o == 0 { 0 } else { at + o as u64 };
    [
        at + d.gu.codes as u64,
        at + d.gu.scales as u64,
        off(d.gu.s_in),
        off(d.gu.s_out),
        at + d.dn.codes as u64,
        at + d.dn.scales as u64,
        off(d.dn.s_in),
        off(d.dn.s_out),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(target_os = "macos")]
    #[test]
    fn cold_file_limits_keep_the_smaller_budget() {
        use crate::lamq::GpuCache::*;
        let room = (17 << 20) + 2;
        assert_eq!(mapping_limit(MiB(0), room), 0);
        assert_eq!(mapping_limit(MiB(8), room), 8 << 20);
        for policy in [All, Auto, MiB(9), MiB(usize::MAX)] {
            assert_eq!(mapping_limit(policy, room), room / 2);
            assert_eq!(mapping_limit(policy, 0), 0);
        }
    }

    /// Runs the compiled `ops` (dispatches over the arena `ab`, the constants of `bd` and the
    /// buffers they name) in one command buffer.
    fn run_ops(be: &'static MetalBackend, f: &Fns, bd: &Build, ops: &[LOp], ab: Id) {
        let cst = new_buffer(be, bd.consts.len().max(16)).unwrap();
        unsafe {
            std::ptr::copy_nonoverlapping(bd.consts.as_ptr(), f.contents(cst), bd.consts.len());
            let cb = (f.msg0)(be.queue, f.s_cb);
            let enc = (f.enc_type)(cb, f.s_enc_type, 1);
            let e = FastEnc::new(enc, f);
            for op in ops {
                match op {
                    LOp::D {
                        pipe,
                        bufs,
                        words,
                        grid,
                        threads,
                    } => {
                        e.pipe(*pipe);
                        for &(b, i) in bufs {
                            match b {
                                B::W(id, o) => e.buf(id, o, i),
                                B::C(o) => e.buf(cst, o, i),
                                B::A(o) => e.buf(ab, o, i),
                                _ => unreachable!(),
                            }
                        }
                        for (w, i) in words {
                            e.bytes_slice(std::slice::from_raw_parts(w.as_ptr() as *const f32, w.len()), *i);
                        }
                        e.dispatch(*grid, *threads);
                    }
                    LOp::Barrier => {}
                    _ => unreachable!(),
                }
                e.barrier();
            }
            (f.void)(enc, f.s_end);
            (f.void)(cb, f.s_commit);
            (f.void)(cb, f.s_wait);
            assert_eq!((f.status)(cb, f.s_status), 4, "command buffer failed");
            (f.void)(cst, f.s_release);
        }
    }

    #[test]
    fn resident_routes_keep_ties_and_flag_bad_ids() {
        let Ok(be) = MetalBackend::new() else { return };
        let be = Box::leak(Box::new(be));
        let mut bd = Build::new(be);
        let f = Fns::new(be);
        let arena = bd.owned.buffer(1024).unwrap();
        let base = f.contents(arena);
        let op = LOp::D {
            pipe: pipes(be).unwrap().route,
            bufs: vec![(B::A(0), 0), (B::A(256), 1), (B::A(512), 2), (B::A(960), 4)],
            words: vec![(vec![2, 4], 3)],
            grid: (1, 1),
            threads: 32,
        };
        // SAFETY: non-overlapping, aligned ranges of the test buffer.
        // The kernel copies the descriptors and never follows their pointers.
        unsafe {
            std::ptr::write_bytes(base, 0, 1024);
            (*base.cast::<Descriptor>().add(1)).kinds = [3, 4];
            let sel = std::slice::from_raw_parts_mut(base.add(256).cast::<u32>(), 8);
            sel[..4].copy_from_slice(&[1, u32::MAX, 0, 1]);
            sel[4..].copy_from_slice(&[1f32, 2., 3., 4.].map(f32::to_bits));
            run_ops(be, &f, &bd, &[op], arena);
            let rows = std::slice::from_raw_parts(base.add(512).cast::<Descriptor>(), 4);
            assert_eq!(rows.iter().map(|d| d.weight).collect::<Vec<_>>(), [3., 1., 4., 2.]);
            assert_eq!(rows.iter().map(|d| d.kinds[0]).collect::<Vec<_>>(), [0, 3, 3, 0]);
            assert_eq!(*base.add(960).cast::<u32>(), 1);
        }
    }

    /// A narrow stream can end partway through a group of 1,024. Cover the
    /// single-group fallback and both block sizes of the two-pass kernel.
    #[test]
    fn hc_read_matches_cpu() {
        let Ok(be) = MetalBackend::new() else { return };
        let be = Box::leak(Box::new(be));
        let f = Fns::new(be);
        let mut seed = 42u32;
        let mut sample = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 8) as f32 / 8388608.0 - 1.0
        };
        let hc = 4;
        let eps = 1e-5;
        for (h, block, passes) in [(512, 2048, 1), (1536, 1024, 1), (2048, 2048, 2), (2048, 8192, 2)] {
            let n = hc * h;
            let fold = crate::hadamard::Fold {
                block,
                signs: (0..n).map(|_| sample().signum()).collect(),
                perm: None,
                regular: false,
            };
            let weights: Vec<_> = (0..n).map(|_| sample()).collect();
            let x = View { buf: 0, off: 0 };
            let xn = x.at(n);
            let xf = xn.at(n);
            let y = xf.at(n);
            let inj = y.at(h);
            let inputs: Vec<_> = (0..inj.off + hc).map(|_| sample()).collect();
            for post in [false, true] {
                let mut bd = Build::new(be);
                let mut ops = Vec::new();
                if post {
                    ops.push(Op::HcPost { x, y, inj, n: h, hc });
                }
                for (s, w) in weights.chunks_exact(h).enumerate() {
                    ops.push(Op::norm(x.at(s * h), xn.at(s * h), w, h, eps));
                }
                ops.push(Op::Fold {
                    x: xn,
                    out: xf,
                    n,
                    fold: &fold,
                });
                let (used, plan) = hc_a(&mut bd, pipes(be).unwrap(), &ops, &|v| v.off * 4).unwrap();
                assert_eq!((used, plan.len()), (ops.len(), passes));
                let dispatches: Vec<_> = plan.into_iter().map(|(op, _)| op).collect();
                let arena = bd.owned.buffer(inputs.len() * 4).unwrap();
                let ptr = f.contents(arena).cast::<f32>();
                // SAFETY: the arena holds all five disjoint slices, initialized
                // before the command buffer runs and read after it completes.
                unsafe { std::ptr::copy_nonoverlapping(inputs.as_ptr(), ptr, inputs.len()) };
                run_ops(be, &f, &bd, &dispatches, arena);
                let got = unsafe { std::slice::from_raw_parts(ptr, 3 * n) };

                let mut want = inputs[..3 * n].to_vec();
                let (streams, rest) = want.split_at_mut(n);
                let (normed, folded) = rest.split_at_mut(n);
                if post {
                    let gates: Vec<_> = inputs[inj.off..].iter().map(|v| 2.0 / (1.0 + (-v / hc as f32).exp())).collect();
                    crate::qwen4exp::combine(streams, &inputs[y.off..inj.off], &gates, 1, h, hc);
                }
                crate::qwen4exp::grouped_norm(streams, &weights, h, eps, normed);
                fold.apply(normed, n, folded);
                for (i, (&a, b)) in got.iter().zip(want).enumerate() {
                    assert!(
                        (a - b).abs() <= 2e-5 * (1. + b.abs()),
                        "h={h}, block={block}, post={post}, i={i}: got {a}, want {b}"
                    );
                }
            }
        }
    }

    /// `lq_mv` / `lq_mvt` against the CPU's decoding (`crate::lamq::decode_row`, a dot product in
    /// f64) for every table-code kind and the float kinds, on shapes taking each variant (split
    /// rows, rows a SIMD-group, the table in threadgroup memory), codes at an address that is not
    /// a multiple of 4, the head's scattered rows, the fused input transform, and the modes.
    #[test]
    fn lq_mv_matches_cpu() {
        let Ok(be) = MetalBackend::new() else { return };
        let be: &'static MetalBackend = Box::leak(Box::new(be));
        let pipes = pipes(be).expect("kernels");
        let f = Fns::new(be);
        let mut seed = 11u64;
        let mut rnd = move || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) as u32
        };
        let kinds = [
            GgmlType::RTR1,
            GgmlType::RTR2,
            GgmlType::RTR3,
            GgmlType::RTR4,
            GgmlType::LM4,
            GgmlType::LM5,
            GgmlType::LM6,
            GgmlType::LM8,
            GgmlType::BF16,
            GgmlType::F16,
            GgmlType::F32,
        ];
        let mut worst = 0f64;
        for kind in kinds {
            for &(n_out, n_in, fold, idx, mode) in &[
                (300usize, 512usize, false, false, 0u32),
                // Three or six stripes per row. The block must use two or
                // four SIMD groups so an additive row is never written twice.
                (509, 768, false, false, 1),
                (512, 1536, false, false, 1),
                (4100, 256, false, false, 1),
                (2048, 1024, false, true, 0),
                (9000, 1024, false, false, 2),
                (64, 2048, true, false, 0),
                (5000, 128, true, false, 1),
                // Four groups cover even RTR1's shortest tail, where
                // only one, two or three bytes remain before the row ends.
                (64, 32, false, false, 0),
                // An odd number of row scales precedes the head bucket's
                // table, which starts three floats into a 16-byte word.
                (67, 32, false, true, 0),
            ] {
                let fl = kind.is_lamq();
                let exact = fl && n_in == 32;
                let rb = match kind {
                    GgmlType::BF16 | GgmlType::F16 => 2 * n_in,
                    GgmlType::F32 => 4 * n_in,
                    k => k.row_bytes(n_in),
                };
                // (One byte in: the codes at an odd address; float rows at their alignment.)
                let lead = if fl { 1 } else { 4 };
                let mut raw = crate::quant::PageVec::<u8>::zeroed(lead + n_out * rb);
                let tl = if fl { crate::lamq::table_len(kind) } else { 0 };
                // Integer table entries and small integer inputs make every
                // product and sum exact, so even a single bad bit is visible.
                let (table, scales): (Vec<f32>, Vec<f32>) = if exact {
                    ((0..tl).map(|i| i as f32).collect(), vec![1.0; n_out])
                } else {
                    (
                        (0..tl).map(|_| (rnd() % 2001) as f32 / 1000.0 - 1.0).collect(),
                        (0..n_out).map(|_| 0.5 + (rnd() % 1000) as f32 / 1000.0).collect(),
                    )
                };
                for (i, b) in raw[lead..].iter_mut().enumerate() {
                    *b = match kind {
                        GgmlType::BF16 => {
                            if i % 2 == 0 {
                                rnd() as u8
                            } else {
                                0x3c + (rnd() % 3) as u8
                            }
                        }
                        GgmlType::F16 => {
                            if i % 2 == 0 {
                                rnd() as u8
                            } else {
                                0x30 + (rnd() % 8) as u8
                            }
                        }
                        GgmlType::F32 => {
                            if i % 4 == 3 {
                                0x3e + (rnd() % 2) as u8
                            } else {
                                rnd() as u8
                            }
                        }
                        _ => rnd() as u8,
                    };
                }
                let codes = &raw[lead..];
                let x: Vec<f32> = if exact {
                    (1..=n_in).map(|i| i as f32).collect()
                } else {
                    (0..n_in).map(|_| (rnd() % 2001) as f32 / 1000.0 - 1.0).collect()
                };
                let y0: Vec<f32> = (0..n_out).map(|_| (rnd() % 100) as f32 / 100.0).collect();
                let gate = 0.3f32;
                let rows: Vec<u32> = if idx {
                    let mut r: Vec<u32> = (0..n_out as u32).collect();
                    r.reverse();
                    r
                } else {
                    (0..n_out as u32).collect()
                };
                let fo = fold.then(|| crate::hadamard::Fold {
                    block: n_in.min(64),
                    signs: (0..n_in).map(|_| if rnd() % 2 == 0 { 1.0 } else { -1.0 }).collect(),
                    perm: None,
                    regular: false,
                });
                // The CPU reference.
                let mut xin = x.clone();
                if let Some(fo) = &fo {
                    fo.apply(&x, n_in, &mut xin);
                }
                let mut want = y0.clone();
                let mut row = vec![0f32; n_in];
                for r in 0..n_out {
                    let src = &codes[r * rb..(r + 1) * rb];
                    match kind {
                        GgmlType::BF16 => {
                            for (o, c) in row.iter_mut().zip(src.as_chunks::<2>().0) {
                                *o = crate::kernels::bf16_to_f32(u16::from_le_bytes(*c));
                            }
                        }
                        GgmlType::F16 => {
                            for (o, c) in row.iter_mut().zip(src.as_chunks::<2>().0) {
                                *o = crate::quant::f16_to_f32(u16::from_le_bytes(*c));
                            }
                        }
                        GgmlType::F32 => {
                            for (o, c) in row.iter_mut().zip(src.as_chunks::<4>().0) {
                                *o = f32::from_le_bytes(*c);
                            }
                        }
                        k => crate::lamq::decode_row(k, src, scales[r], &table, &mut row),
                    }
                    let d: f64 = row.iter().zip(&xin).map(|(a, b)| *a as f64 * *b as f64).sum();
                    let o = rows[r] as usize;
                    want[o] = match mode {
                        0 => d as f32,
                        1 => want[o] + d as f32,
                        _ => want[o] + (d as f32) / (1.0 + (-gate).exp()),
                    };
                }
                // The device.
                let m = if fl {
                    crate::lamq::matrix(kind, unsafe { crate::quant::QBuf::borrowed(codes) }, &scales, &table, n_out, n_in).unwrap()
                } else {
                    unsafe { crate::ggml::GgufMatrix::borrowed(kind, codes, n_out, n_in).unwrap() }
                };
                let mut bd = Build::new(be);
                // Each vector is padded independently. The 32-input,
                // 67-output case needs 93 padding floats before the gate.
                let xo = 0;
                let yo = 4 * n_in.next_multiple_of(64);
                let go = yo + 4 * n_out.next_multiple_of(64);
                let ab = new_buffer(be, go + size_of::<f32>()).unwrap();
                unsafe {
                    let a = f.contents(ab);
                    std::ptr::copy_nonoverlapping(x.as_ptr(), a.add(xo) as *mut f32, n_in);
                    std::ptr::copy_nonoverlapping(y0.as_ptr(), a.add(yo) as *mut f32, n_out);
                    *(a.add(go) as *mut f32) = gate;
                }
                let idx_at = idx.then(|| bd.cst_u32(&rows));
                let mut ops = Vec::new();
                let gate_at = (mode == 2).then_some(go);
                match &fo {
                    Some(fo) if n_in <= 4096 => mv_op_f(
                        &mut bd,
                        &mut ops,
                        pipes,
                        &WeightRef::Gguf(&m),
                        n_out,
                        n_in,
                        xo,
                        yo,
                        mode,
                        gate_at,
                        idx_at,
                        Some(fo),
                        None,
                    )
                    .unwrap(),
                    _ => mv_op(
                        &mut bd,
                        &mut ops,
                        pipes,
                        &WeightRef::Gguf(&m),
                        n_out,
                        n_in,
                        xo,
                        yo,
                        mode,
                        gate_at,
                        idx_at,
                    )
                    .unwrap(),
                }
                run_ops(be, &f, &bd, &ops, ab);
                let got = unsafe { std::slice::from_raw_parts(f.contents(ab).add(yo) as *const f32, n_out) };
                if exact {
                    assert_eq!(got, want, "{kind} group tails");
                }
                let scale = want.iter().fold(1e-3f64, |a, v| a.max(v.abs() as f64));
                for (g, w) in got.iter().zip(&want) {
                    let e = (*g as f64 - *w as f64).abs() / scale;
                    worst = worst.max(e);
                    assert!(e < 2e-5, "{kind} {n_out}x{n_in} fold {fold} idx {idx} mode {mode}: {g} vs {w}");
                }
                unsafe { (f.void)(ab, f.s_release) };
            }
        }
        eprintln!("lq_mv: largest relative difference {worst:.2e}");
    }

    /// The expert kernels (`encode_experts`) against the CPU path's arithmetic written out in f64:
    /// two slots, one with trellis gate/up codes (output signs) and an nvfp4r down side, one with an
    /// nvfp4r gate/up side and Lloyd-Max down codes (input and output signs).
    #[test]
    fn experts_match_cpu() {
        let Ok(be) = MetalBackend::new() else { return };
        let be: &'static MetalBackend = Box::leak(Box::new(be));
        let pipes = pipes(be).expect("kernels");
        let f = Fns::new(be);
        let mut seed = 23u64;
        let mut rnd = move || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) as u32
        };
        let (h, mi, k) = (256usize, 128usize, 2usize);
        let mut fl = |n: usize, s: f32| -> Vec<f32> { (0..n).map(|_| ((rnd() % 2001) as f32 / 1000.0 - 1.0) * s).collect() };
        let x = fl(h, 1.0);
        let w = [0.7f32, 0.3f32];
        let e4m3 = |b: u8| -> f32 {
            let sg = if b & 0x80 != 0 { -1.0 } else { 1.0 };
            let (e, m) = ((b >> 3) & 15, b & 7);
            if e == 15 && m == 7 {
                0.0
            } else if e == 0 {
                sg * (m as f32 / 8.0) * 2f32.powi(-6)
            } else {
                sg * (1.0 + m as f32 / 8.0) * 2f32.powi(e as i32 - 7)
            }
        };
        const E2M1: [f32; 16] = [
            0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
        ];
        // The parts in one buffer: (offset, bytes) of each.
        let mut blob: Vec<u8> = Vec::new();
        let mut put = |b: &[u8]| -> usize {
            let o = blob.len().next_multiple_of(16) + 1; // (odd addresses for the codes too)
            blob.resize(o, 0);
            blob.extend_from_slice(b);
            o
        };
        let bits = |n: usize, r: &mut dyn FnMut() -> u32| -> (Vec<u8>, Vec<f32>) {
            let b: Vec<u8> = (0..n / 8).map(|_| r() as u8).collect();
            let s = (0..n).map(|i| if (b[i / 8] >> (i % 8)) & 1 == 1 { 1.0 } else { -1.0 }).collect();
            (b, s)
        };
        let mut r2 = {
            let mut sd = 99u64;
            move || {
                sd = sd.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                (sd >> 33) as u32
            }
        };
        let t3: Vec<f32> = (0..4096).map(|i| (i as f32 / 4096.0 - 0.5) * 0.3).collect();
        let t8: Vec<f32> = (0..256).map(|i| (i as f32 / 256.0 - 0.5) * 0.4).collect();
        // Slot 0: rtr3 gate/up with output signs; nvfp4r down.
        let g0_codes: Vec<u8> = (0..2 * mi * GgmlType::RTR3.row_bytes(h)).map(|_| r2() as u8).collect();
        let g0_sc: Vec<f32> = (0..2 * mi).map(|_| 0.5 + (r2() % 100) as f32 / 100.0).collect();
        let g0_sch: Vec<u8> = g0_sc.iter().flat_map(|v| half::f16::from_f32(*v).to_bits().to_le_bytes()).collect();
        let g0_sc: Vec<f32> = g0_sc.iter().map(|v| half::f16::from_f32(*v).to_f32()).collect();
        let (g0_so_b, g0_so) = bits(2 * mi, &mut r2);
        let d0_codes: Vec<u8> = (0..h * mi / 2).map(|_| r2() as u8).collect();
        let d0_bs: Vec<u8> = (0..h * mi / 16).map(|_| 0x30 + (r2() % 16) as u8).collect();
        let d0_outer = 0.37f32;
        let d0_sb: Vec<u8> = (0..16).map(|_| if r2() % 2 == 0 { 0xff } else { 1 }).collect();
        // Slot 1: nvfp4r gate/up; lm8 down with input and output signs.
        let g1_codes: Vec<u8> = (0..2 * mi * h / 2).map(|_| r2() as u8).collect();
        let g1_bs: Vec<u8> = (0..2 * mi * h / 16).map(|_| 0x30 + (r2() % 16) as u8).collect();
        let g1_outer = 0.21f32;
        let g1_sb: Vec<u8> = (0..16).map(|_| if r2() % 2 == 0 { 0xff } else { 1 }).collect();
        let d1_codes: Vec<u8> = (0..h * mi).map(|_| r2() as u8).collect();
        let d1_sc: Vec<f32> = (0..h).map(|_| 0.5 + (r2() % 100) as f32 / 100.0).collect();
        let d1_sch: Vec<u8> = d1_sc.iter().flat_map(|v| half::f16::from_f32(*v).to_bits().to_le_bytes()).collect();
        let d1_sc: Vec<f32> = d1_sc.iter().map(|v| half::f16::from_f32(*v).to_f32()).collect();
        let (d1_si_b, d1_si) = bits(mi, &mut r2);
        let (d1_so_b, d1_so) = bits(h, &mut r2);
        let o = [
            put(&g0_codes),
            put(&g0_sch),
            put(&g0_so_b),
            put(&d0_codes),
            put(&d0_bs),
            put(&d0_outer.to_le_bytes()),
            put(&d0_sb),
            put(&g1_codes),
            put(&g1_bs),
            put(&g1_outer.to_le_bytes()),
            put(&g1_sb),
            put(&d1_codes),
            put(&d1_sch),
            put(&d1_si_b),
            put(&d1_so_b),
        ];
        let gu_in: Vec<f32> = (0..h).map(|_| if rnd() % 2 == 0 { 1.0 } else { -1.0 }).collect();
        // The CPU reference.
        let fold = |v: &[f32], signs: Vec<f32>, block: usize| -> Vec<f32> {
            let fo = crate::hadamard::Fold {
                block,
                signs,
                perm: None,
                regular: false,
            };
            let mut out = vec![0f32; v.len()];
            fo.apply(v, v.len(), &mut out);
            out
        };
        let unfold = |v: &mut [f32], signs: &[f32]| {
            let fo = crate::hadamard::Fold {
                block: v.len(),
                signs: signs.to_vec(),
                perm: None,
                regular: false,
            };
            fo.unfold(v);
        };
        let nv_mv = |codes: &[u8], bs: &[u8], outer: f32, m: usize, n: usize, x: &[f32]| -> Vec<f32> {
            (0..m)
                .map(|r| {
                    (0..n)
                        .map(|c| {
                            let b = codes[r * n / 2 + c / 2];
                            let q = if c % 2 == 0 { b & 15 } else { b >> 4 };
                            (E2M1[q as usize] * e4m3(bs[r * n / 16 + c / 16]) * outer) as f64 * x[c] as f64
                        })
                        .sum::<f64>() as f32
                })
                .collect()
        };
        let code_mv = |kind: GgmlType, codes: &[u8], sc: &[f32], tab: &[f32], m: usize, n: usize, x: &[f32]| -> Vec<f32> {
            let rb = kind.row_bytes(n);
            let mut row = vec![0f32; n];
            (0..m)
                .map(|r| {
                    crate::lamq::decode_row(kind, &codes[r * rb..(r + 1) * rb], sc[r], tab, &mut row);
                    row.iter().zip(x).map(|(a, b)| *a as f64 * *b as f64).sum::<f64>() as f32
                })
                .collect()
        };
        let i8s = |b: &[u8], n: usize| -> Vec<f32> { (0..n).map(|i| if (b[i % 16] as i8) < 0 { -1.0 } else { 1.0 }).collect() };
        let act = |g: &[f32]| -> Vec<f32> { (0..mi).map(|i| g[i] / (1.0 + (-g[i]).exp()) * g[mi + i]).collect() };
        let xr = fold(&x, gu_in.clone(), h);
        let mut g0 = code_mv(GgmlType::RTR3, &g0_codes, &g0_sc, &t3, 2 * mi, h, &xr);
        unfold(&mut g0, &g0_so);
        let a0 = act(&g0);
        let d0 = nv_mv(&d0_codes, &d0_bs, d0_outer, h, mi, &fold(&a0, i8s(&d0_sb, mi), 16));
        let g1 = nv_mv(&g1_codes, &g1_bs, g1_outer, 2 * mi, h, &fold(&x, i8s(&g1_sb, h), 16));
        let a1 = act(&g1);
        let mut d1 = code_mv(GgmlType::LM8, &d1_codes, &d1_sc, &t8, h, mi, &fold(&a1, d1_si.clone(), mi));
        unfold(&mut d1, &d1_so);
        let want: Vec<f32> = (0..h).map(|i| w[0] * d0[i] + w[1] * d1[i]).collect();
        // The device: the parts, the tables, the descriptors, the arena.
        let wb = new_buffer(be, blob.len()).unwrap();
        unsafe { std::ptr::copy_nonoverlapping(blob.as_ptr(), f.contents(wb), blob.len()) };
        let wa = be.buffer_gpu_address(wb);
        let tables = new_buffer(be, (4096 + 256) * 4).unwrap();
        unsafe {
            std::ptr::copy_nonoverlapping(t3.as_ptr(), f.contents(tables) as *mut f32, 4096);
            std::ptr::copy_nonoverlapping(t8.as_ptr(), (f.contents(tables) as *mut f32).add(4096), 256);
        }
        let consts = new_buffer(be, h * 4).unwrap();
        unsafe { std::ptr::copy_nonoverlapping(gu_in.as_ptr(), f.contents(consts) as *mut f32, h) };
        let at = |i: usize| wa + o[i] as u64;
        let xd: [([u64; 8], [u32; 6]); 2] = [
            (
                [at(0), at(1), 0, at(2), at(3), at(4), at(6), at(5)],
                [3, 300, 0, 0, w[0].to_bits(), 0],
            ),
            (
                [at(7), at(8), at(10), at(9), at(11), at(12), at(13), at(14)],
                [300, 108, 0, 4096, w[1].to_bits(), 0],
            ),
        ];
        let mut lay = 0usize;
        let mut take = |n: usize| {
            let v = lay;
            lay += n.next_multiple_of(256);
            v
        };
        let xtab = take(k * XD_BYTES);
        let xo = take(4 * h);
        let yo = take(4 * h);
        let xs = [
            take(4 * h),
            take(4 * k * 2 * mi),
            take(4 * k * mi),
            take(4 * k * h),
            take(4 * k * h),
        ];
        let arena = new_buffer(be, lay).unwrap();
        unsafe {
            let a = f.contents(arena);
            for (j, (ad, tw)) in xd.iter().enumerate() {
                std::ptr::copy_nonoverlapping(ad.as_ptr() as *const u8, a.add(xtab + j * XD_BYTES), 64);
                std::ptr::copy_nonoverlapping(tw.as_ptr() as *const u8, a.add(xtab + j * XD_BYTES + 64), 24);
            }
            std::ptr::copy_nonoverlapping(x.as_ptr(), a.add(xo) as *mut f32, h);
        }
        let xb = XBufs { arena, consts, tables, xs };
        unsafe {
            let cb = (f.msg0)(be.queue, f.s_cb);
            let enc = (f.enc_type)(cb, f.s_enc_type, 1);
            let e = FastEnc::new(enc, &f);
            e.use_resources(&[wb]);
            encode_experts(&e, pipes, &xb, (h, mi, k), Some(0), true, xtab, xo, yo, false);
            (f.void)(enc, f.s_end);
            (f.void)(cb, f.s_commit);
            (f.void)(cb, f.s_wait);
            assert_eq!((f.status)(cb, f.s_status), 4, "command buffer failed");
        }
        let got = unsafe { std::slice::from_raw_parts(f.contents(arena).add(yo) as *const f32, h) };
        let scale = want.iter().fold(1e-3f32, |a, v| a.max(v.abs()));
        let worst = got.iter().zip(&want).fold(0f32, |a, (g, w)| a.max((g - w).abs())) / scale;
        eprintln!("experts: largest relative difference {worst:.2e}");
        assert!(worst < 1e-5, "experts differ by {worst} (relative)");
        for b in [wb, tables, consts, arena] {
            unsafe { (f.void)(b, f.s_release) };
        }
    }

    /// `OXINFER_LAMQ_BENCH=1`: GPU time of `lq_mv` on the pack's matrix shapes, back to back with
    /// barriers between them (`cargo test --lib lq_mv_bench -- --nocapture`).
    #[test]
    fn lq_mv_bench() {
        if std::env::var_os("OXINFER_LAMQ_BENCH").is_none() {
            return;
        }
        let be: &'static MetalBackend = Box::leak(Box::new(MetalBackend::new().unwrap()));
        let pipes = pipes(be).expect("kernels");
        let f = Fns::new(be);
        let mut seed = 7u64;
        let mut rnd = move || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) as u32
        };
        let time: unsafe extern "C" fn(Id, super::super::Sel) -> f64 = be.o.msg_send();
        // A chain of small dispatches (folds of 2048 values, one threadgroup each): with a barrier
        // between them, and without.
        {
            for (barrier, tgs) in [(true, 1usize), (false, 1), (true, 64), (false, 64)] {
                // One shared input, one complete output per dispatch. Concurrent
                // dispatches without barriers must have disjoint writes.
                let stride = tgs * 2048 * size_of::<f32>();
                let reps = if tgs == 1 { 500 } else { 64 };
                let mut owned = Owned::new(be);
                let ab = owned.buffer((reps + 1) * stride).unwrap();
                let t = unsafe {
                    let cb = (f.msg0)(be.queue, f.s_cb);
                    let enc = (f.enc_type)(cb, f.s_enc_type, 1);
                    let e = FastEnc::new(enc, &f);
                    for i in 0..reps {
                        e.pipe(pipes.fold);
                        e.buf(ab, 0, 0);
                        e.buf(ab, (i + 1) * stride, 1);
                        e.buf(ab, 0, 2); // signs unused
                        e.bytes_slice(
                            std::slice::from_raw_parts([2048u32 * tgs as u32, 2048, 0, 0x3d000000].as_ptr() as *const f32, 4),
                            3,
                        );
                        e.dispatch((tgs, 1), e.fit(1024, 32));
                        if barrier {
                            e.barrier();
                        }
                    }
                    (f.void)(enc, f.s_end);
                    (f.void)(cb, f.s_commit);
                    (f.void)(cb, f.s_wait);
                    assert_eq!((f.status)(cb, f.s_status), 4, "command buffer failed");
                    time(cb, be.o.sel(c"GPUEndTime")) - time(cb, be.o.sel(c"GPUStartTime"))
                };
                eprintln!(
                    "chain of folds ({tgs} threadgroups), barriers {barrier}: {:.2} us each",
                    t / reps as f64 * 1e6
                );
            }
        }
        for (kind, n_out, n_in) in [
            (GgmlType::RTR4, 8192, 2048),
            (GgmlType::LM5, 8192, 2048),
            (GgmlType::LM6, 2048, 4096),
            (GgmlType::LM8, 512, 2048),
            (GgmlType::LM5, 256, 8192),
            (GgmlType::LM8, 8192, 256),
            (GgmlType::RTR2, 117215, 2048),
            (GgmlType::RTR3, 65536, 2048),
        ] {
            let rb = kind.row_bytes(n_in);
            let mut codes = crate::quant::PageVec::<u8>::zeroed(n_out * rb);
            codes.iter_mut().for_each(|c| *c = rnd() as u8);
            let tl = crate::lamq::table_len(kind);
            let mut sc: Vec<f32> = (0..n_out).map(|_| 1.0).collect();
            sc.extend((0..tl).map(|i| i as f32 / tl as f32 - 0.5));
            let x: Vec<f32> = (0..n_in).map(|i| (i % 7) as f32 * 0.1).collect();
            let m = crate::lamq::matrix(kind, codes.into(), &sc[..n_out], &sc[n_out..], n_out, n_in).unwrap();
            let mut owned = Owned::new(be);
            let wb = owned.buffer(m.data.len()).unwrap();
            let ab = owned.buffer((n_in + n_out) * 4 + 4096).unwrap();
            unsafe {
                std::ptr::copy_nonoverlapping(m.data.as_ptr(), f.contents(wb), m.data.len());
                std::ptr::copy_nonoverlapping(x.as_ptr(), f.contents(ab) as *mut f32, n_in);
            }
            let mut bd = Build {
                consts: Vec::new(),
                spans: vec![(m.data.as_ptr() as usize, m.data.as_ptr() as usize + m.data.len(), wb, 0)],
                ..Build::new(be)
            };
            let mut ops = Vec::new();
            mv_op(
                &mut bd,
                &mut ops,
                pipes,
                &WeightRef::Gguf(&m),
                n_out,
                n_in,
                0,
                n_in * 4,
                0,
                None,
                None,
            )
            .unwrap();
            let cst = owned.buffer(bd.consts.len()).unwrap();
            unsafe { std::ptr::copy_nonoverlapping(bd.consts.as_ptr(), f.contents(cst), bd.consts.len()) };
            let LOp::D {
                pipe,
                bufs,
                words,
                grid,
                threads,
            } = &ops[0]
            else {
                panic!()
            };
            let reps = 50;
            for v in 0..5usize {
                let (pipe, grid) = if v == 0 {
                    (*pipe, *grid)
                } else {
                    (pipes.mvt[v - 1], (n_out.div_ceil(8 << (v - 1)), 1))
                };
                let t = unsafe {
                    let cb = (f.msg0)(be.queue, f.s_cb);
                    let enc = (f.enc_type)(cb, f.s_enc_type, 1);
                    let e = FastEnc::new(enc, &f);
                    for _ in 0..reps {
                        e.pipe(pipe);
                        for &(b, i) in bufs {
                            match b {
                                B::W(id, o) => e.buf(id, o, i),
                                B::C(o) => e.buf(cst, o, i),
                                B::A(o) => e.buf(ab, o, i),
                                _ => unreachable!(),
                            }
                        }
                        for (w, i) in words {
                            e.bytes_slice(std::slice::from_raw_parts(w.as_ptr() as *const f32, w.len()), *i);
                        }
                        e.dispatch(grid, *threads);
                        e.barrier();
                    }
                    (f.void)(enc, f.s_end);
                    (f.void)(cb, f.s_commit);
                    (f.void)(cb, f.s_wait);
                    assert_eq!((f.status)(cb, f.s_status), 4, "command buffer failed");
                    time(cb, be.o.sel(c"GPUEndTime")) - time(cb, be.o.sel(c"GPUStartTime"))
                };
                let us = t / reps as f64 * 1e6;
                let bytes = m.data.len() as f64;
                eprintln!("{kind} {n_out}x{n_in} variant {v}: {us:.1} us, {:.0} GB/s", bytes / us / 1e3);
            }
        }
    }
}
