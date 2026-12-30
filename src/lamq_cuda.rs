//! LookAtMyQuant packs decoding on CUDA ([`crate::lamq::gpu_plan`]): the pack model's one-token
//! graph (as `crate::metal::lamq` takes it: `QwenModel::exp_gpu_graph` built for a pack) run with
//! the kernels of `lamq_cuda.cu`, one launch after the other on the default stream.
//!
//! - The resident weights (the pack's files, the constants: row scales and tables, the routers,
//!   the LoRA factors) are copied to device memory once, when the plan is built.
//! - The routed experts: at each layer the host copies the routing back (a synchronous copy:
//!   it waits for the layer so far), takes the resident experts from the device copy of the layer
//!   file and the cold ones from a device cache of the pack's cache size (read from the cold file
//!   into page-locked memory, then copied up), writes their descriptors and launches the
//!   layer's expert kernels.
//! - The KV caches stay authoritative on the host: device copies synced before a step, the new
//!   rows copied back after it. The host also receives the new recurrent states. A consecutive
//!   step with unmodified host states can reuse the device copy.

use super::CudaBackend;
use crate::ggml::GgmlType;
use crate::gpu::WeightRef;
use crate::gpu::decode::{DecodePlan, Ew, Graph, LinMode, Op, Slot, Step, View};
use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::{Arc, Mutex};

const SRC: &str = include_str!("lamq_cuda.cu");

/// The module's kernels.
struct Funcs {
    mv: *mut c_void,
    fold: *mut c_void,
    xnv: *mut c_void,
    xgu: *mut c_void,
    xdn: *mut c_void,
    xmid: *mut c_void,
    xunf: *mut c_void,
    xsum: *mut c_void,
    hca1: *mut c_void,
    hca2: *mut c_void,
    hcb: *mut c_void,
    norm: *mut c_void,
    ew: *mut c_void,
    glu: *mut c_void,
    topk: *mut c_void,
    route: *mut c_void,
    lora_down: *mut c_void,
    ple_gate: *mut c_void,
    gdn_conv: *mut c_void,
    gdn_rule: *mut c_void,
    qk_rope: *mut c_void,
    qsa_key: *mut c_void,
    qsa_score: *mut c_void,
    qsa_topk: *mut c_void,
    attn: *mut c_void,
    pgemm: *mut c_void,
    dense: *mut c_void,
    pdown: *mut c_void,
    pup: *mut c_void,
    pnv: *mut c_void,
    pcomb: *mut c_void,
}
unsafe impl Send for Funcs {}
unsafe impl Sync for Funcs {}

fn funcs(be: &CudaBackend) -> Option<&'static Funcs> {
    static F: std::sync::OnceLock<Option<Funcs>> = std::sync::OnceLock::new();
    F.get_or_init(|| {
        let m = match be.cached_module(SRC, "lamq-{sm}", "lamq.cu") {
            Ok(m) => m,
            Err(e) => {
                eprintln!("[LookAtMyQuant cuda kernels: {e:#}]");
                return None;
            }
        };
        let get = |n: &std::ffi::CStr| -> Option<*mut c_void> {
            let mut f = std::ptr::null_mut();
            (unsafe { be.cu.cuModuleGetFunction(&mut f, m, n.as_ptr()) } == 0).then_some(f)
        };
        Some(Funcs {
            mv: get(c"lq_mv")?,
            fold: get(c"lq_fold")?,
            xnv: get(c"lq_xnv")?,
            xgu: get(c"lq_xgu")?,
            xdn: get(c"lq_xdn")?,
            xmid: get(c"lq_xmid")?,
            xunf: get(c"lq_xunf")?,
            xsum: get(c"lq_xsum")?,
            hca1: get(c"lq_hca1")?,
            hca2: get(c"lq_hca2")?,
            hcb: get(c"lq_hcb")?,
            norm: get(c"k_norm")?,
            ew: get(c"k_ew")?,
            glu: get(c"k_glu")?,
            topk: get(c"k_topk")?,
            route: get(c"lq_route")?,
            lora_down: get(c"k_lora_down")?,
            ple_gate: get(c"k_ple_gate")?,
            gdn_conv: get(c"k_gdn_conv")?,
            gdn_rule: get(c"k_gdn_rule")?,
            qk_rope: get(c"k_qk_rope")?,
            qsa_key: get(c"k_qsa_key")?,
            qsa_score: get(c"k_qsa_score")?,
            qsa_topk: get(c"k_qsa_topk")?,
            attn: get(c"k_attn")?,
            pgemm: get(c"lq_pgemm")?,
            dense: get(c"lq_dense")?,
            pdown: get(c"lq_pdown")?,
            pup: get(c"lq_pup")?,
            pnv: get(c"lq_pnv")?,
            pcomb: get(c"lq_pcomb")?,
        })
    })
    .as_ref()
}

/// A kernel argument.
#[derive(Clone, Copy, Debug)]
enum A {
    /// A device address or a 64-bit value.
    P(u64),
    U(u32),
    F(f32),
    /// The step's device KV copy `i`: its keys (false) or values (true).
    Kv(usize, bool),
    /// The step's device copy of recurrent state `i`.
    St(usize),
    /// The step's position.
    Pos,
}

/// A launch.
struct K {
    f: *mut c_void,
    grid: (u32, u32, u32),
    block: u32,
    shmem: u32,
    args: Vec<A>,
}

enum LOp {
    K(K),
    /// The routed experts of [`LamqPlan::layers`]`[i]`: their routing at arena `sel`.
    Experts {
        i: usize,
        x: u64,
        sel: u64,
        y: u64,
        add: bool,
    },
}

/// One MoE layer's experts as the plan reads them.
struct LayerX {
    layer: usize,
    n: usize,
    k: usize,
    h: usize,
    inter: usize,
    signs: u64,
    hot: Vec<Option<[u64; 8]>>,
    kinds: Vec<[u32; 2]>,
    tabs: Vec<[u32; 2]>,
    cold: Vec<Option<crate::lamq::ColdDesc>>,
    nv: bool,
    /// The descriptors' place in the arena.
    xtab: u64,
    /// Persistent descriptors for the entire layer when all experts are resident.
    all: u64,
}

const XD_BYTES: usize = 88;

/// The descriptor layout is shared by the resident table, the cache and prompt batches.
fn descriptor(dst: &mut [u8], lx: &LayerX, e: usize, addrs: &[u64; 8], weight: f32) {
    for (q, a) in addrs.iter().enumerate() {
        dst[8 * q..8 * q + 8].copy_from_slice(&a.to_le_bytes());
    }
    for (q, v) in [lx.kinds[e][0], lx.kinds[e][1], lx.tabs[e][0], lx.tabs[e][1], weight.to_bits(), 0]
        .iter()
        .enumerate()
    {
        dst[64 + 4 * q..68 + 4 * q].copy_from_slice(&v.to_le_bytes());
    }
}

/// Where a pack mixes expert sizes, reserve enough slots of each size to hold any one
/// layer. The prompt can then keep its existing batches, and a miss cannot strand an
/// expert whose peers are already using the cache. Divide the remaining bytes in
/// proportion to the footprint of the remaining experts. None keeps uniform slots,
/// including small caches that need to split a layer into batches.
fn cold_slot_sizes(layers: impl Iterator<Item = impl Iterator<Item = usize>>, budget: usize) -> Option<Vec<usize>> {
    let mut counts = std::collections::BTreeMap::<usize, (usize, usize)>::new();
    for layer in layers {
        let mut here = std::collections::BTreeMap::<usize, usize>::new();
        for bytes in layer {
            *here.entry(bytes.checked_next_multiple_of(4096)?).or_default() += 1;
        }
        for (size, n) in here {
            let (peak, total) = counts.entry(size).or_default();
            *peak = (*peak).max(n);
            *total += n;
        }
    }
    if counts.len() < 2 {
        return None;
    }
    let (mut reserve, mut all) = (0usize, 0usize);
    for (&size, &(peak, total)) in &counts {
        reserve = reserve.checked_add(size.checked_mul(peak)?)?;
        all = all.checked_add(size.checked_mul(total)?)?;
    }
    let extra = budget.min(all).checked_sub(reserve)?;
    let mut sizes = Vec::new();
    for (size, (peak, total)) in counts {
        let more = (extra as u128 * (total - peak) as u128 / (all - reserve).max(1) as u128) as usize;
        sizes.extend(std::iter::repeat_n(size, peak + more));
    }
    Some(sizes)
}

/// The device cache of cold experts. The host staging area always uses the largest
/// expert's slot size. A mixed device layout records the offset of each slot.
struct ColdCache {
    base: u64,
    slot: usize,
    offsets: Vec<usize>,
    slots: crate::lamq::slots::ExpertSlots,
    stage: *mut u8,
    /// Bytes in one group of host staging slots. A second group allows us to
    /// read ahead while the device copies the first one.
    stage_bytes: usize,
    double: bool,
}
unsafe impl Send for ColdCache {}

impl ColdCache {
    fn claim(&mut self, layer: usize, e: usize, bytes: usize) -> Option<(usize, bool)> {
        let key = (layer as u32, e as u32);
        if self.offsets.is_empty() {
            self.slots.claim(key, false)
        } else {
            self.slots.claim_group(key, bytes.next_multiple_of(4096), false)
        }
    }

    fn address(&self, s: usize) -> u64 {
        let offset = if self.offsets.is_empty() { s * self.slot } else { self.offsets[s] };
        self.base + offset as u64
    }
}

/// A step's device KV copy and recurrent states.
struct CudaLamqSlot {
    plan: usize,
    kv: Vec<(u64, u64, usize, usize)>,
    states: Vec<(u64, usize)>,
    /// Position after the last completed step whose recurrent states are still on the device.
    state_pos: Option<usize>,
    /// A failed download may have changed part of the host's recurrent states.
    failed: bool,
    cu: Arc<super::Cu>,
    ctx: *mut c_void,
}

/// Tell the pack's caller to restore the last checkpoint and replay on the host.
pub(crate) fn slot_take_failed(s: &mut (dyn std::any::Any + Send + Sync)) -> bool {
    s.downcast_mut::<CudaLamqSlot>().is_some_and(|m| std::mem::take(&mut m.failed))
}

#[cfg(test)]
pub(crate) static FORCE_RESIDENT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
#[cfg(test)]
pub(crate) static RESIDENT_STEPS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
#[cfg(test)]
pub(crate) static DENSE_ADAPTERS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
#[cfg(test)]
pub(crate) static DENSE_OPS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
#[cfg(test)]
pub(crate) static FAIL_STATE_DOWNLOAD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

unsafe impl Send for CudaLamqSlot {}
unsafe impl Sync for CudaLamqSlot {}
impl Drop for CudaLamqSlot {
    fn drop(&mut self) {
        if self.kv.iter().all(|m| m.0 == 0) && self.states.is_empty() {
            return;
        }
        unsafe { self.cu.cuCtxSetCurrent(self.ctx) };
        for &(k, v, _, _) in &self.kv {
            for b in [k, v] {
                if b != 0 {
                    unsafe { self.cu.cuMemFree_v2(b) };
                }
            }
        }
        for &(s, _) in &self.states {
            if s != 0 {
                unsafe { self.cu.cuMemFree_v2(s) };
            }
        }
    }
}

static COPY_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static XL_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static MISS_B: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static READ_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static PLAN_IDS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(1);

/// The last kernel touching each state can start its download while the next
/// layers run. One non-blocking stream per plan, serialized by the plan's lock.
struct StateDownloads {
    cu: Arc<super::Cu>,
    stream: *mut c_void,
    event: *mut c_void,
    after: Vec<Option<usize>>,
}

impl StateDownloads {
    fn new(be: &CudaBackend, ops: &[LOp], states: usize) -> Option<Self> {
        if states == 0 || super::integrated() {
            return None;
        }
        let mut last = vec![None; states];
        for (i, op) in ops.iter().enumerate() {
            if let LOp::K(k) = op {
                for a in &k.args {
                    if let A::St(j) = *a {
                        *last.get_mut(j)? = Some(i);
                    }
                }
            }
        }
        // Keep the synchronous path if a future graph has unused states or a
        // single launch writing several states.
        let mut after = vec![None; ops.len()];
        for (s, op) in last.into_iter().enumerate() {
            if after[op?].replace(s).is_some() {
                return None;
            }
        }
        let (mut stream, mut event) = (std::ptr::null_mut(), std::ptr::null_mut());
        unsafe {
            if be.cu.cuStreamCreate(&mut stream, 1) != 0 {
                return None;
            }
            if be.cu.cuEventCreate(&mut event, 2) != 0 {
                be.cu.cuStreamDestroy_v2(stream);
                return None;
            }
        }
        Some(Self {
            cu: be.cu.clone(),
            stream,
            event,
            after,
        })
    }

    fn start<'a, 'b>(&'a self, states: &'a mut [&'b mut [f32]]) -> Option<PendingStates<'a, 'b>> {
        if !states.iter().all(|h| super::is_pinned(&self.cu, h.as_ptr() as *const c_void)) {
            return None;
        }
        Some(PendingStates { copies: self, states })
    }
}

impl Drop for StateDownloads {
    fn drop(&mut self) {
        unsafe {
            self.cu.cuEventDestroy_v2(self.event);
            self.cu.cuStreamDestroy_v2(self.stream);
        }
    }
}

/// Keep the page-locked destinations borrowed until all downloads have finished,
/// even on an early return.
struct PendingStates<'a, 'b> {
    copies: &'a StateDownloads,
    states: &'a mut [&'b mut [f32]],
}

impl PendingStates<'_, '_> {
    fn queue(&mut self, i: usize, src: u64) -> bool {
        let c = self.copies;
        let h = &mut self.states[i];
        // SAFETY: states and allocations were checked before launch. A stream
        // wait uses the event's latest record at the time the wait was queued.
        unsafe {
            c.cu.cuEventRecord(c.event, std::ptr::null_mut()) == 0
                && c.cu.cuStreamWaitEvent(c.stream, c.event, 0) == 0
                && c.cu.cuMemcpyDtoHAsync_v2(h.as_mut_ptr() as *mut c_void, src, h.len() * 4, c.stream) == 0
        }
    }
}

impl Drop for PendingStates<'_, '_> {
    fn drop(&mut self) {
        unsafe {
            self.copies.cu.cuStreamSynchronize(self.copies.stream);
        }
    }
}

/// A pack model's CUDA decode plan (see the module's documentation).
pub(crate) struct LamqPlan {
    be: &'static CudaBackend,
    id: usize,
    /// Device memory the plan owns.
    owned: Vec<u64>,

    csb: u64,
    cs_len: usize,
    ops: Vec<LOp>,
    head: Vec<LOp>,
    kv: Vec<(usize, usize)>,
    states: Vec<usize>,
    downloads: Option<StateDownloads>,
    input: (u64, usize),
    input2: Option<(u64, usize)>,
    hidden: (u64, usize),
    capture: Option<(u64, usize)>,
    logits: (u64, usize),
    strengths: Vec<crate::lora::Strength>,
    strengths_at: u64,
    layers: Arc<Vec<LayerX>>,
    /// A single status word for the device-side descriptor gathers.
    route_error: u64,
    xs: [u64; 5],
    tables: u64,
    cold: Option<Arc<crate::lamq::ColdStore>>,
    _allocation: Option<crate::lamq::slots::Allocation>,
    cache: Arc<Mutex<Option<ColdCache>>>,
    busy: Mutex<()>,
    fns: &'static Funcs,
}
unsafe impl Send for LamqPlan {}
unsafe impl Sync for LamqPlan {}

impl Drop for LamqPlan {
    fn drop(&mut self) {
        PROMPTS.lock().unwrap_or_else(|e| e.into_inner()).retain(|e| e.plan != self.id);
        let cu = &self.be.cu;
        self.be.bind();
        for &d in &self.owned {
            super::mem_free(cu, d);
        }
        if let Some(c) = self.cache.lock().unwrap_or_else(|e| e.into_inner()).take() {
            unsafe {
                cu.cuMemFree_v2(c.base);
                if !c.stage.is_null() {
                    cu.cuMemFreeHost(c.stage as *mut c_void);
                }
            }
        }
    }
}

/// What the build accumulates: host bytes copied up (once per address), the constants.
struct Build {
    be: &'static CudaBackend,
    /// Device allocations awaiting transfer to the plan.
    owned: Vec<u64>,
    /// (host start, host end, device address).
    spans: Vec<(usize, usize, u64)>,
    consts: Vec<u8>,
    seen: HashMap<(usize, usize), usize>,
    tables: Vec<f32>,
    table_at: HashMap<usize, u32>,
    dense: HashMap<DenseKey, (u64, u64)>,
}

impl Drop for Build {
    fn drop(&mut self) {
        // A partially uploaded pack may fall back to the CPU or another device.
        // Keep its allocations here until *all* the plan's buffers are ready.
        for &d in &self.owned {
            super::mem_free(&self.be.cu, d);
        }
    }
}

impl Build {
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
    fn cst(&mut self, v: &[f32]) -> usize {
        // SAFETY: f32s as bytes.
        self.cst_bytes(unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) })
    }
    fn cst_u32(&mut self, v: &[u32]) -> usize {
        self.cst_bytes(unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) })
    }
    fn cst_owned(&mut self, v: &[f32]) -> usize {
        let o = self.consts.len().next_multiple_of(16);
        self.consts.resize(o, 0);
        for x in v {
            self.consts.extend_from_slice(&x.to_le_bytes());
        }
        o
    }
    /// The device address of `len` host bytes at `ptr` (inside a copied span, else copied now).
    fn dev(&mut self, ptr: usize, len: usize) -> Option<u64> {
        if let Some(s) = self.spans.iter().find(|s| ptr >= s.0 && ptr + len <= s.1) {
            return Some(s.2 + (ptr - s.0) as u64);
        }
        let d = self.be.upload_bytes(ptr as *const u8, len)?;
        self.owned.push(d);
        self.spans.push((ptr, ptr + len, d));
        Some(d)
    }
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

/// A constants offset as a device address, resolved once the constants are uploaded.
const CBIT: u64 = 1 << 63;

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

/// A weight as `lq_mv` reads it: kind code, device data, row scales then table (a constants
/// offset), row bytes.
fn weight(bd: &mut Build, w: &WeightRef, n_out: usize, n_in: usize) -> Option<(u32, u64, Option<u64>, usize)> {
    let (kind, data, sc) = match w {
        WeightRef::Bf16(v) => {
            if v.len() != n_out * n_in {
                return None;
            }
            (GgmlType::BF16, bd.dev(v.as_ptr() as usize, v.len() * 2)?, None)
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
                Some(CBIT | bd.cst(&bs.s) as u64)
            } else if matches!(m.kind, GgmlType::F32 | GgmlType::F16 | GgmlType::BF16) && m.block_scales.is_none() {
                None
            } else {
                return None;
            };
            let align = match m.kind {
                GgmlType::F16 | GgmlType::BF16 => 2,
                GgmlType::F32 => 4,
                _ => 1,
            };
            if !(m.data.as_ptr() as usize).is_multiple_of(align) {
                return None;
            }
            (m.kind, bd.dev(m.data.as_ptr() as usize, m.data.len())?, sc)
        }
        _ => return None,
    };
    let code = kind_code(kind)?;
    if let (WeightRef::Gguf(m), Some(scale)) = (w, sc) {
        bd.dense.insert(DenseKey::of(m)?, (data, scale));
    }
    let rb = match kind {
        GgmlType::BF16 | GgmlType::F16 => 2 * n_in,
        GgmlType::F32 => 4 * n_in,
        k => k.row_bytes(n_in),
    };
    Some((code, data, sc, rb))
}

/// A LoRA update the matvec adds (the graph's `LoraUp` after the linear).
#[derive(Clone, Copy)]
struct MvLora {
    u: u64,
    bt: u64,
    sc: u64,
    /// The strengths (arena).
    st: u64,
    r: u32,
    nch: u32,
}

/// `lq_mv` of `w` over arena address `x` into `y` (mode 0 store, 1 add, 2 gated add, 3 gated
/// store; `idx`: scattered rows, a constants address).
#[allow(clippy::too_many_arguments)]
fn mv_op(
    bd: &mut Build,
    ops: &mut Vec<LOp>,
    fns: &Funcs,
    w: &WeightRef,
    n_out: usize,
    n_in: usize,
    x: u64,
    y: u64,
    mode: u32,
    gate: Option<u64>,
    idx: Option<u64>,
    lora: Option<MvLora>,
) -> Option<()> {
    if !n_in.is_multiple_of(32) {
        return None;
    }
    let (code, data, sc, rb) = weight(bd, w, n_out, n_in)?;
    let ks = match n_out {
        0..=512 => 8,
        513..=2048 => 4,
        2049..=4096 => 2,
        _ => 1,
    }
    .min((n_in / 256).max(1));
    let l = lora.unwrap_or(MvLora {
        u: 0,
        bt: 0,
        sc: 0,
        st: 0,
        r: 0,
        nch: 0,
    });
    ops.push(LOp::K(K {
        f: fns.mv,
        grid: (n_out.div_ceil(8 / ks) as u32, 1, 1),
        block: 256,
        shmem: 0,
        args: vec![
            A::P(data),
            A::P(sc.unwrap_or(CBIT)),
            A::P(x),
            A::P(y),
            A::U(n_out as u32),
            A::U(n_in as u32),
            A::U(code),
            A::U(mode),
            A::U(rb as u32),
            A::U(sc.is_some() as u32),
            A::U(ks as u32),
            A::P(gate.unwrap_or(0)),
            A::P(idx.unwrap_or(0)),
            A::P(l.u),
            A::P(l.bt),
            A::P(l.sc),
            A::P(l.st),
            A::U(l.r),
            A::U(l.nch),
        ],
    }));
    Some(())
}

/// `lq_fold` of `n` values at `x` into `out` with `f`'s blocks and signs (`per_block`: one block's
/// signs for every block).
fn fold_op(bd: &mut Build, ops: &mut Vec<LOp>, fns: &Funcs, f: &crate::hadamard::Fold, x: u64, out: u64, n: usize) -> Option<()> {
    if f.perm.is_some() || f.regular || f.block > 8192 || !f.block.is_power_of_two() || !n.is_multiple_of(f.block) {
        return None;
    }
    let has = !f.signs.is_empty();
    if has && f.signs.len() != n {
        return None;
    }
    let signs = if has { CBIT | bd.cst(&f.signs) as u64 } else { CBIT };
    ops.push(LOp::K(K {
        f: fns.fold,
        grid: ((n / f.block) as u32, 1, 1),
        block: (f.block / 2).clamp(32, 1024) as u32,
        shmem: (4 * f.block) as u32,
        args: vec![
            A::P(x),
            A::P(out),
            A::P(signs),
            A::U(f.block as u32),
            A::U(has as u32),
            A::F(1.0 / (f.block as f32).sqrt()),
        ],
    }));
    Some(())
}

/// The plan of `m`'s graph `g` on `be` (see [`crate::lamq::gpu_plan`]).
pub(crate) fn plan(be: &'static CudaBackend, m: &crate::qwen::QwenModel<'_>, g: &Graph<'_>) -> Option<Box<dyn DecodePlan>> {
    if !be.bind() {
        return None;
    }
    match build(be, m, g) {
        Ok(p) => Some(Box::new(p)),
        Err(why) => {
            if std::env::var_os("OXINFER_GPU_PLAN_DEBUG").is_some() {
                eprintln!("[LookAtMyQuant cuda plan: {why}]");
            }
            None
        }
    }
}

fn build(be: &'static CudaBackend, m: &crate::qwen::QwenModel<'_>, g: &Graph<'_>) -> Result<LamqPlan, String> {
    let fns = funcs(be).ok_or("its kernels did not build")?;
    let head = m.lamq_head.as_ref().ok_or("not a pack")?;
    let mut bd = Build {
        be,
        owned: Vec::new(),
        spans: Vec::new(),
        consts: vec![0u8; 16],
        seen: HashMap::new(),
        tables: Vec::new(),
        table_at: HashMap::new(),
        dense: HashMap::new(),
    };
    // The pack's files, copied up once.
    for &(a, l) in head.spans() {
        let d = be
            .upload_bytes(a as *const u8, l)
            .ok_or("the pack's files do not fit in device memory")?;
        bd.owned.push(d);
        bd.spans.push((a, a + l, d));
    }
    // The arena layout (offsets), its address once allocated.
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
    let (vocab, cols) = head.shape();
    let logits_o = take(vocab * 4);
    let head_x_o = take(head.buckets().len() * cols * 4);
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
    let xs_o = [
        take(hx * 4),
        take(kx * 2 * ix * 4),
        take(kx * ix * 4),
        take(kx * hx * 4),
        take(kx * hx * 4),
    ];
    let str_o = take(g.strengths.len().max(1) * 4);
    let xtab_o = take(moe.len() * kx * XD_BYTES);
    // Attention scores: a row per head of the most positions an attention takes.
    let mut att_rows = 1;
    let mut att_cap = 1;
    for op in &g.ops {
        if let Op::AttendSel { nh, ratio, top, .. } = *op {
            att_rows = att_rows.max(nh);
            att_cap = att_cap.max((top + 2) * ratio);
        }
    }
    let att_o = take(att_rows * att_cap * 4);
    let cs_len: usize = g.rope_halves.iter().map(|h| 2 * h).sum();
    let mut arena = 0u64;
    if unsafe { be.cu.cuMemAlloc_v2(&mut arena, at.max(256)) } != 0 {
        return Err("no arena".into());
    }
    bd.owned.push(arena);
    let mut csb = 0u64;
    if unsafe { be.cu.cuMemAlloc_v2(&mut csb, (cs_len * 4).max(256)) } != 0 {
        return Err("no rope buffer".into());
    }
    bd.owned.push(csb);
    let byte = |v: View| arena + (off[v.buf] + v.off * 4) as u64;
    let a_at = |o: usize| arena + o as u64;
    let xs = xs_o.map(a_at);
    // The layers' experts.
    let mut layers = Vec::with_capacity(moe.len());
    let mut cold_store = None;
    for (i, e) in moe.iter().enumerate() {
        let (h, mi) = (e.hidden(), e.inter);
        if 2 * mi > 2048 || h > 4096 || !h.is_power_of_two() || !mi.is_power_of_two() || e.top_k > 32 {
            return Err(format!("experts of {h} x {mi}"));
        }
        let signs = CBIT | bd.cst(e.gu_in_signs()) as u64;
        let (mut hot, mut kinds, mut tabs, mut cold) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for x in 0..e.n {
            let desc = if e.is_hot(x) {
                let d = e
                    .gpu_hot(x)
                    .ok_or_else(|| format!("layer {}: expert {x} in a format the plan does not take", e.layer()))?;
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
                let mut a = [0u64; 8];
                for (j, &(p, len)) in parts.iter().enumerate() {
                    if p != 0 {
                        a[j] = bd.dev(p, len).ok_or("an expert's memory")?;
                    }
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
                    bd.table(s.table, crate::lamq::table_len(s.kind))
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
            cold,
            nv,
            xtab: a_at(xtab_o + i * kx * XD_BYTES),
            all: 0,
        });
    }
    // The ops.
    let unit_of = |i: usize| g.units.iter().rev().find(|u| u.0 <= i).map(|u| u.1);
    let mut cs_off = Vec::with_capacity(g.rope_halves.len());
    let mut acc = 0;
    for &h in &g.rope_halves {
        cs_off.push(acc);
        acc += 2 * h;
    }
    let cs_at = |rope: usize| csb + 4 * cs_off[rope] as u64;
    let mut ops: Vec<LOp> = Vec::with_capacity(g.ops.len());
    let mut skip = 0usize;
    let mut i = 0;
    while i < g.ops.len() {
        if skip > 0 {
            skip -= 1;
            i += 1;
            continue;
        }
        let op = &g.ops[i];
        // The hyper-connection read's halves.
        if let Some((used, lops)) = hc_a(&mut bd, fns, &g.ops[i..], &byte) {
            ops.extend(lops);
            skip = used - 1;
            i += 1;
            continue;
        }
        if let Some((used, lop)) = hc_b(&mut bd, fns, &g.ops[i..], &byte) {
            ops.push(lop);
            skip = used - 1;
            i += 1;
            continue;
        }
        // A linear and the LoRA update after it.
        if let Op::Linear {
            w,
            w2: None,
            n_out,
            n_in,
            x,
            y,
            mode,
            ..
        } = op
        {
            let lora = match (g.ops.get(i + 1), g.ops.get(i + 2)) {
                (
                    Some(Op::LoraDown { a, x: dx, u, r, n_in: dn }),
                    Some(Op::LoraUp {
                        bt,
                        scale,
                        u: u2,
                        y: y2,
                        r: r2,
                        n_out: no2,
                        ..
                    }),
                ) if u == u2 && y == y2 && r == r2 && no2 == n_out && dn == n_in => Some((a, *dx, *u, *r, bt, scale)),
                _ => None,
            };
            let (md, gate) = match mode {
                LinMode::Store => (0, None),
                LinMode::Add => (1, None),
                LinMode::AddGated(v) => (2, Some(byte(*v))),
                _ => return Err("a linear's mode".into()),
            };
            let mut ml = None;
            if let Some((a, dx, u, r, bt, scale)) = lora {
                let nch = crate::gpu::decode::lora_chunks(*n_in);
                let ad = match a {
                    std::borrow::Cow::Borrowed(v) => bd.dev(v.as_ptr() as usize, v.len() * 4).ok_or("a LoRA factor")?,
                    std::borrow::Cow::Owned(v) => CBIT | bd.cst_owned(v) as u64,
                };
                ops.push(LOp::K(K {
                    f: fns.lora_down,
                    grid: ((nch * r) as u32, 1, 1),
                    block: 256,
                    shmem: 0,
                    args: vec![A::P(ad), A::P(byte(dx)), A::P(byte(u)), A::U(*n_in as u32), A::U(r as u32)],
                }));
                let btd = match bt {
                    std::borrow::Cow::Borrowed(v) => bd.dev(v.as_ptr() as usize, v.len() * 4).ok_or("a LoRA factor")?,
                    std::borrow::Cow::Owned(v) => CBIT | bd.cst_owned(v) as u64,
                };
                ml = Some(MvLora {
                    u: byte(u),
                    bt: btd,
                    sc: CBIT | bd.cst_u32(scale) as u64,
                    st: a_at(str_o),
                    r: r as u32,
                    nch: nch as u32,
                });
                skip = 2;
            }
            mv_op(&mut bd, &mut ops, fns, w, *n_out, *n_in, byte(*x), byte(*y), md, gate, None, ml)
                .ok_or_else(|| format!("op {i} (linear) is not supported"))?;
            i += 1;
            continue;
        }
        lower(&mut bd, &mut ops, op, &byte, fns, g, &cs_at, a_at(att_o), att_cap).ok_or_else(|| format!("op {i} is not supported"))?;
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
        }
        i += 1;
    }
    // The head.
    let mut hops = Vec::new();
    for (bi, (lin, rows)) in head.buckets().iter().enumerate() {
        let mut x = byte(g.hidden);
        if let Some(f) = lin.fold.as_deref() {
            let hx = a_at(head_x_o + bi * cols * 4);
            fold_op(&mut bd, &mut hops, fns, f, x, hx, cols).ok_or("a head bucket's transform")?;
            x = hx;
        }
        let idx = CBIT | bd.cst_u32(rows) as u64;
        mv_op(
            &mut bd,
            &mut hops,
            fns,
            &lin.as_ref(),
            rows.len(),
            cols,
            x,
            a_at(logits_o),
            0,
            None,
            Some(idx),
            None,
        )
        .ok_or_else(|| format!("a head bucket of {} rows", rows.len()))?;
    }
    // The constants and tables, uploaded; their offsets resolved.
    let consts = be.upload_bytes(bd.consts.as_ptr(), bd.consts.len()).ok_or("no constants")?;
    bd.owned.push(consts);
    // A pack with only NVFP4 experts has no lookup tables. Give the kernels
    // a valid address without reading from the dangling pointer of an empty Vec.
    if bd.tables.is_empty() {
        bd.tables.push(0.0);
    }
    let tables = be
        .upload_bytes(bd.tables.as_ptr() as *const u8, bd.tables.len() * 4)
        .ok_or("no tables")?;
    bd.owned.push(tables);
    let fix = |v: u64| {
        if v & CBIT != 0 { consts + (v & !CBIT) } else { v }
    };
    for op in ops.iter_mut().chain(hops.iter_mut()) {
        if let LOp::K(k) = op {
            for a in k.args.iter_mut() {
                if let A::P(v) = a {
                    *v = fix(*v);
                }
            }
        }
    }
    for l in layers.iter_mut() {
        l.signs = fix(l.signs);
    }
    let mut allocation = None;
    // The device cold-expert cache.
    let cache = match &cold_store {
        Some(store) => {
            let slot = layers
                .iter()
                .flat_map(|l| l.cold.iter().flatten().map(|c| c.nbytes))
                .max()
                .unwrap_or(0)
                .next_multiple_of(4096);
            // On a discrete card: half the free device memory past 1 GB, at most every cold
            // expert (`OXINFER_LAMQ_GPU_CACHE_MB` sets it); on one sharing the host's memory,
            // the pack's cache size.
            let all: usize = layers.iter().map(|l| l.cold.iter().flatten().count()).sum();
            use crate::lamq::GpuCache;
            let request = store.gpu_cache();
            #[cfg(test)]
            let request = if FORCE_RESIDENT.load(std::sync::atomic::Ordering::Relaxed) {
                GpuCache::All
            } else {
                request
            };
            let (mut free, mut total) = (0usize, 0usize);
            unsafe { be.cu.cuMemGetInfo_v2(&mut free, &mut total) };
            let full: usize = layers
                .iter()
                .flat_map(|l| l.cold.iter().flatten().map(|cd| cd.nbytes.next_multiple_of(4096)))
                .sum();
            // "all" opts into preloading. Preserve a GiB for session buffers. If
            // the pack cannot fit, retain normal demand loading and its budget.
            let preload = request == GpuCache::All && full <= super::usable_free(free, total).saturating_sub(1 << 30);
            let budget = if preload {
                full
            } else {
                match request {
                    GpuCache::MiB(mb) => mb.saturating_mul(1 << 20),
                    _ if super::integrated() => store.cached().1,
                    _ => (free.saturating_sub(1 << 30) / 2).min(all * slot).max(store.cached().1),
                }
            };
            let n = (budget / slot.max(1)).max(3 * kx).min(all);
            let sizes = cold_slot_sizes(layers.iter().map(|l| l.cold.iter().flatten().map(|cd| cd.nbytes)), budget);
            let mut offsets = Vec::new();
            let (slots, bytes) = if let Some(sizes) = sizes.filter(|v| v.len() >= n || v.len() == all) {
                let mut bytes = 0;
                for &s in &sizes {
                    offsets.push(bytes);
                    bytes += s;
                }
                (crate::lamq::slots::ExpertSlots::grouped(sizes.into_iter()), bytes)
            } else {
                (crate::lamq::slots::ExpertSlots::new(n), n * slot)
            };
            let mut base = 0u64;
            if unsafe { be.cu.cuMemAlloc_v2(&mut base, bytes) } != 0 {
                return Err("no cold-expert cache".into());
            }
            let stage_bytes = kx * slot;
            let mut stage = std::ptr::null_mut();
            let double = all > kx && unsafe { be.cu.cuMemAllocHost_v2(&mut stage, 2 * stage_bytes) } == 0;
            if !double && unsafe { be.cu.cuMemAllocHost_v2(&mut stage, stage_bytes) } != 0 {
                unsafe { be.cu.cuMemFree_v2(base) };
                return Err("no page-locked staging".into());
            }
            allocation = Some(crate::lamq::slots::Allocation::new(store, bytes, slots.len(), preload));
            let mut cache = ColdCache {
                base,
                slot,
                offsets,
                slots,
                stage: stage as *mut u8,
                stage_bytes,
                double,
            };
            if preload {
                // Only the device allocation survives the preload. Build owns
                // it even if a later read or descriptor upload fails.
                bd.owned.push(base);
                let ready = preload_experts(&be.cu, store, &mut layers, &mut cache);
                unsafe { be.cu.cuMemFreeHost(stage) };
                ready?;
                store.trim();
                None
            } else {
                Some(cache)
            }
        }
        None => None,
    };
    let route_error = if cache.is_none() && !layers.is_empty() {
        let mut tab = vec![0u8; 16]; // status, then aligned XD records
        for lx in &mut layers {
            let at = tab.len();
            tab.resize(at + lx.n * XD_BYTES, 0);
            for (e, d) in tab[at..].as_chunks_mut::<XD_BYTES>().0.iter_mut().enumerate() {
                descriptor(d, lx, e, lx.hot[e].as_ref().ok_or("missing resident expert")?, 0.0);
            }
            lx.all = at as u64;
        }
        let base = be.upload_bytes(tab.as_ptr(), tab.len()).ok_or("no resident expert table")?;
        bd.owned.push(base);
        for lx in &mut layers {
            lx.all += base;
        }
        cold_store = None;
        base
    } else {
        0
    };
    if std::env::var_os("OXINFER_GPU_PLAN_DEBUG").is_some() {
        eprintln!(
            "[LookAtMyQuant cuda plan: {} launches, arena {:.1} MB, constants {:.1} MB, {} copied spans, cold cache {}]",
            ops.len(),
            at as f64 / 1e6,
            bd.consts.len() as f64 / 1e6,
            bd.spans.len(),
            cache.as_ref().map_or_else(
                || if route_error != 0 { "all resident".into() } else { "none".into() },
                |c| {
                    let size = if c.offsets.is_empty() { "of" } else { "up to" };
                    format!("{} slots {size} {} KB", c.slots.len(), c.slot >> 10)
                }
            )
        );
    }
    let id = PLAN_IDS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let layers = Arc::new(layers);
    let cache = Arc::new(Mutex::new(cache));
    for (_, scale) in bd.dense.values_mut() {
        *scale = fix(*scale);
    }
    if std::env::var_os("OXINFER_GPU_PLAN_DEBUG").is_some() {
        eprintln!("[LookAtMyQuant cuda dense: {} matrices]", bd.dense.len());
    }
    let arrays = bd
        .seen
        .iter()
        .map(|(&key, &off)| (key, consts + off as u64))
        .chain(bd.spans.iter().map(|&(start, end, ptr)| ((start, end - start), ptr)))
        .collect();
    let core = Arc::new(PromptCore {
        arrays,
        dense: std::mem::take(&mut bd.dense),
        be,
        fns,
        tables,
        layers: layers.clone(),
        cold: cold_store.clone(),
        cache: cache.clone(),
        arena: Mutex::new((0, 0)),
    });
    {
        let mut reg = PROMPTS.lock().unwrap_or_else(|e| e.into_inner());
        for (li, e) in moe.iter().enumerate() {
            reg.push(PromptEntry {
                experts: *e as *const crate::lamq::Experts as usize,
                layer: li,
                plan: id,
                core: core.clone(),
            });
        }
    }
    Ok(LamqPlan {
        _allocation: allocation,
        be,
        id,
        owned: std::mem::take(&mut bd.owned),

        csb,
        cs_len,
        downloads: StateDownloads::new(be, &ops, g.states.len()),
        ops,
        head: hops,
        kv: g.kv.clone(),
        states: g.states.clone(),
        input: (byte(g.input), if g.n_input == 0 { g.n_hidden } else { g.n_input }),
        input2: g.input2.map(|(v, n)| (byte(v), n)),
        hidden: (byte(g.hidden), g.n_hidden),
        capture: g.capture.map(|(v, n)| (byte(v), n)),
        logits: (a_at(logits_o), vocab),
        strengths: g.strengths.clone(),
        strengths_at: a_at(str_o),
        layers,
        route_error,
        xs,
        tables,
        cold: cold_store,
        cache,
        busy: Mutex::new(()),
        fns,
    })
}

/// `[HcPost]`, the norms of a hyper-connection read and its down projection's transform as
/// `lq_hca1` / `lq_hca2` (more than 1024 values; else the graph's ops).
fn hc_a(bd: &mut Build, fns: &Funcs, ops: &[Op], byte: &dyn Fn(View) -> u64) -> Option<(usize, Vec<LOp>)> {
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
    let mut hc = 1;
    while let Some(Op::Norm {
        x,
        out,
        n,
        rows: 1,
        add: false,
        eps: e2,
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
    if *fx != *o0 || *fnn != n || n > 8192 || n <= 1024 || !n.is_multiple_of(1024) || fold.perm.is_some() || fold.regular {
        return None;
    }
    if fold.signs.len() != n
        || !(fold.block <= 1024 && 1024usize.is_multiple_of(fold.block) || fold.block.is_multiple_of(1024) && fold.block <= n)
    {
        return None;
    }
    if let Some((px, _, _, pn, phc)) = post
        && (px != *x0 || pn != *h || phc != hc)
    {
        return None;
    }
    // SAFETY: the norms' weights are one slice of the model's (consecutive rows, checked).
    let wall = unsafe { std::slice::from_raw_parts(w0.as_ptr(), n) };
    let (wo, so) = (CBIT | bd.cst(wall) as u64, CBIT | bd.cst(&fold.signs) as u64);
    let (xo, no, fo) = (byte(*x0), byte(*o0), byte(*xf));
    let (yo, io) = post.map_or((xo, xo), |(_, y, inj, _, _)| (byte(y), byte(inj)));
    let p = post.is_some() as u32;
    let o1 = LOp::K(K {
        f: fns.hca1,
        grid: ((n / 1024) as u32, 1, 1),
        block: 1024,
        shmem: 0,
        args: vec![
            A::P(xo),
            A::P(yo),
            A::P(io),
            A::P(wo),
            A::P(so),
            A::P(no),
            A::P(fo),
            A::U(*h as u32),
            A::U(hc as u32),
            A::U(p),
            A::F(*eps),
            A::U(fold.block as u32),
        ],
    });
    let o2 = LOp::K(K {
        f: fns.hca2,
        grid: (4, 1, 1),
        block: 256,
        shmem: 0,
        args: vec![
            A::P(xo),
            A::P(yo),
            A::P(io),
            A::P(fo),
            A::U(*h as u32),
            A::U(hc as u32),
            A::U(p),
            A::U(fold.block as u32),
            A::F(1.0 / (fold.block as f32).sqrt()),
        ],
    });
    Some((at + hc + 1, vec![o1, o2]))
}

/// The rest of a hyper-connection read as `lq_hcb` (see the Metal plan's `hc_b`).
fn hc_b(bd: &mut Build, fns: &Funcs, ops: &[Op], byte: &dyn Fn(View) -> u64) -> Option<(usize, LOp)> {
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
    let so = CBIT | bd.cst(&fold.signs) as u64;
    Some((
        4,
        LOp::K(K {
            f: fns.hcb,
            grid: (h.div_ceil(8) as u32, 1, 1),
            block: 256,
            shmem: 0,
            args: vec![
                A::P(data),
                A::P(sc.unwrap_or(CBIT)),
                A::P(byte(*lo)),
                A::P(byte(*xn)),
                A::P(byte(*out)),
                A::P(so),
                A::U(*h as u32),
                A::U(*hc as u32),
                A::U(*lr as u32),
                A::U(code),
                A::U(rb as u32),
                A::U(sc.is_some() as u32),
                A::U(fold.block as u32),
                A::F(1.0 / (fold.block as f32).sqrt()),
                A::F(*act),
            ],
        }),
    ))
}

/// Translates one graph op (the placeholder experts: nothing; the linears: see `build`).
#[allow(clippy::too_many_arguments)]
fn lower(
    bd: &mut Build,
    ops: &mut Vec<LOp>,
    op: &Op,
    byte: &dyn Fn(View) -> u64,
    fns: &Funcs,
    g: &Graph,
    cs_at: &dyn Fn(usize) -> u64,
    att: u64,
    att_cap: usize,
) -> Option<()> {
    let k = |f: *mut c_void, grid: (u32, u32, u32), block: u32, args: Vec<A>| {
        LOp::K(K {
            f,
            grid,
            block,
            shmem: 0,
            args,
        })
    };
    let ew = |ops: &mut Vec<LOp>, a: View, b: View, out: View, n: usize, kind: u32, p: [f32; 3]| {
        ops.push(k(
            fns.ew,
            (n.div_ceil(256) as u32, 1, 1),
            256,
            vec![
                A::P(byte(a)),
                A::P(byte(b)),
                A::P(byte(out)),
                A::U(n as u32),
                A::U(kind),
                A::F(p[0]),
                A::F(p[1]),
                A::F(p[2]),
            ],
        ));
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
                Some(w) if w.len() == *n => (CBIT | bd.cst(w) as u64, 0),
                Some(w) if w.len() == n * rows => (CBIT | bd.cst(w) as u64, *n),
                Some(_) => return None,
                None => (CBIT, 0),
            };
            ops.push(k(
                fns.norm,
                (*rows as u32, 1, 1),
                256,
                vec![
                    A::P(byte(*x)),
                    A::P(byte(*out)),
                    A::P(wb),
                    A::U(*n as u32),
                    A::F(*eps),
                    A::U(w.is_some() as u32),
                    A::U(*add as u32),
                    A::U(*x_stride as u32),
                    A::U(*out_stride as u32),
                    A::F(*pre),
                    A::U(per as u32),
                ],
            ));
        }
        Op::Fold { x, out, n, fold } => fold_op(bd, ops, fns, fold, byte(*x), byte(*out), *n)?,
        Op::Ew { kind, a, b, out, n } => {
            let (kd, p) = match *kind {
                Ew::Scale(s) => (0, [s, 0.0, 0.0]),
                Ew::Combine { sa, sb, s } => (2, [sa, sb, s]),
                Ew::SiluScale(s) => (3, [s, 0.0, 0.0]),
                _ => return None,
            };
            ew(ops, *a, b.unwrap_or(*a), *out, *n, kd, p);
        }
        Op::HcPre { gate, xn, out, n, hc } => ew(ops, *gate, *xn, *out, *n, 4, [*hc as f32, 0.0, 1.0 / *hc as f32]),
        Op::HcPost { x, y, inj, n, hc } => ew(ops, *y, *inj, *x, hc * n, 5, [*n as f32, 1.0 / *hc as f32, 0.0]),
        Op::Glu {
            g: gg,
            u,
            out,
            n,
            gelu: false,
        } => ops.push(k(
            fns.glu,
            (n.div_ceil(256) as u32, 1, 1),
            256,
            vec![A::P(byte(*gg)), A::P(byte(*u)), A::P(byte(*out)), A::U(*n as u32)],
        )),
        Op::PleGate { k: kk, q, v, out, n, hc } => ops.push(k(
            fns.ple_gate,
            (*hc as u32, 1, 1),
            1024,
            vec![A::P(byte(*kk)), A::P(byte(*q)), A::P(byte(*v)), A::P(byte(*out)), A::U(*n as u32)],
        )),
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
            let wd = if w.len() * 4 < 1 << 16 {
                CBIT | bd.cst(w) as u64
            } else {
                bd.dev(w.as_ptr() as usize, w.len() * 4)?
            };
            ops.push(k(
                fns.gdn_conv,
                (dim.div_ceil(256) as u32, 1, 1),
                256,
                vec![
                    A::P(byte(*x)),
                    A::P(byte(*out)),
                    A::St(*state),
                    A::P(wd),
                    A::U(*dim as u32),
                    A::U(*kc as u32),
                ],
            ));
        }
        Op::GdnRule(r) => {
            let ok = r.hdk.is_multiple_of(32)
                && r.hdk <= 256
                && r.hdv.is_multiple_of(32)
                && r.hdk / 32 * r.hdv <= 1024
                && r.nk > 0
                && r.nv.is_multiple_of(r.nk);
            if !ok || g.states.get(r.state) != Some(&(r.nv * r.hdk * r.hdv)) || r.norm_w.len() != r.hdv {
                return None;
            }
            let mut v = r.decay_coef.to_vec();
            v.extend_from_slice(r.dt_bias);
            v.extend_from_slice(r.norm_w);
            let c = CBIT | bd.cst_owned(&v) as u64;
            ops.push(k(
                fns.gdn_rule,
                (r.nv as u32, 1, 1),
                (r.hdk / 32 * r.hdv) as u32,
                vec![
                    A::P(byte(r.c)),
                    A::P(byte(r.z)),
                    A::P(byte(r.b)),
                    A::P(byte(r.a)),
                    A::P(byte(r.out)),
                    A::St(r.state),
                    A::P(c),
                    A::U(r.nk as u32),
                    A::U(r.nv as u32),
                    A::U((r.nk * r.hdk) as u32),
                    A::U(r.tiled as u32 | (r.sigmoid_gate as u32) << 1),
                    A::F(r.eps),
                    A::F((r.hdk as f32).powf(-0.5)),
                    A::U(r.hdk as u32),
                    A::U(r.hdv as u32),
                ],
            ));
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
            interleaved: false,
            q_norm,
            k_norm,
            eps,
            rope,
            v_norm: false,
            v_from_k: false,
        } => {
            if g.kv.get(*kv) != Some(&(*nkv, *hd)) || *hd > 512 || g.rope_halves.get(*rope) != Some(half_rot) {
                return None;
            }
            let qn = q_norm.map_or(CBIT, |w| CBIT | bd.cst(w) as u64);
            let kn = k_norm.map_or(CBIT, |w| CBIT | bd.cst(w) as u64);
            ops.push(k(
                fns.qk_rope,
                ((nh + 2 * nkv) as u32, 1, 1),
                *hd as u32,
                vec![
                    A::P(byte(*qkv)),
                    A::P(byte(*q_out)),
                    A::Kv(*kv, false),
                    A::Kv(*kv, true),
                    A::P(qn),
                    A::P(kn),
                    A::U(*nh as u32),
                    A::U(*nkv as u32),
                    A::U(*hd as u32),
                    A::U(*half_rot as u32),
                    A::U(*q_stride as u32),
                    A::U(*k_off as u32),
                    A::U(*v_off as u32),
                    A::Pos,
                    A::U(q_norm.is_some() as u32),
                    A::U(k_norm.is_some() as u32),
                    A::F(*eps),
                    A::P(cs_at(*rope)),
                ],
            ));
        }
        Op::QsaKey {
            k: kk,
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
                || 2 * half_rot > *d
                || g.rope_halves.get(*rope) != Some(half_rot)
                || g.kv.get(*kv) != Some(&(1, *d))
            {
                return None;
            }
            ops.push(k(
                fns.qsa_key,
                (1, 1, 1),
                *d as u32,
                vec![
                    A::P(byte(*kk)),
                    A::Kv(*kv, false),
                    A::Kv(*kv, true),
                    A::P(CBIT | bd.cst(norm) as u64),
                    A::U(*d as u32),
                    A::U(*ratio as u32),
                    A::U(*half_rot as u32),
                    A::Pos,
                    A::F(*eps),
                    A::P(cs_at(*rope)),
                ],
            ));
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
            if *nh > 8 || nh * d > 1024 || norm.len() != *d || 2 * half_rot > *d || g.rope_halves.get(*rope) != Some(half_rot) {
                return None;
            }
            ops.push(k(
                fns.qsa_score,
                (cap.div_ceil(256) as u32, 1, 1),
                256,
                vec![
                    A::P(byte(*q)),
                    A::Kv(*kv, true),
                    A::P(CBIT | bd.cst(norm) as u64),
                    A::P(byte(*scores)),
                    A::U(*nh as u32),
                    A::U(*d as u32),
                    A::U(*half_rot as u32),
                    A::U(*ratio as u32),
                    A::U(*top as u32),
                    A::Pos,
                    A::F(*eps),
                    A::F(*scale),
                    A::P(cs_at(*rope)),
                ],
            ));
            ops.push(k(
                fns.qsa_topk,
                (1, 1, 1),
                1024,
                vec![
                    A::P(byte(*scores)),
                    A::P(byte(*sel)),
                    A::U(*top as u32),
                    A::U(*ratio as u32),
                    A::Pos,
                ],
            ));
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
            if g.kv.get(*kv) != Some(&(*nkv, *hd)) || *hd > 512 || *nkv == 0 || !nh.is_multiple_of(*nkv) {
                return None;
            }
            let (gb, gs) = gate.map_or((byte(*out), 0), |(v, s)| (byte(v), s));
            ops.push(k(
                fns.attn,
                (*nh as u32, 1, 1),
                256,
                vec![
                    A::P(byte(*q)),
                    A::Kv(*kv, false),
                    A::Kv(*kv, true),
                    A::P(byte(*out)),
                    A::P(gb),
                    A::U(gs as u32),
                    A::U(gate.is_some() as u32),
                    A::P(byte(*sel)),
                    A::U(*nh as u32),
                    A::U(*nkv as u32),
                    A::U(*hd as u32),
                    A::F(*scale),
                    A::Pos,
                    A::U(*ratio as u32),
                    A::U(*top as u32),
                    A::P(att),
                    A::U(att_cap as u32),
                ],
            ));
        }
        Op::Route {
            x,
            router,
            gate,
            n_exp,
            h,
            k: kk,
            logits,
            sel,
            expert_scale: None,
            sigmoid: None,
            renorm: true,
        } => {
            if *n_exp > 1024 || *kk > 32 || router.len() != n_exp * h {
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
                fns,
                &WeightRef::Gguf(&rw),
                *n_exp,
                *h,
                byte(*x),
                byte(*logits),
                0,
                None,
                None,
                None,
            )?;
            if let Some(gw) = gate {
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
                    fns,
                    &WeightRef::Gguf(&gm),
                    1,
                    *h,
                    byte(*x),
                    byte(logits.at(*n_exp)),
                    0,
                    None,
                    None,
                    None,
                )?;
            }
            ops.push(k(
                fns.topk,
                (1, 1, 1),
                n_exp.next_multiple_of(32) as u32,
                vec![A::P(byte(*logits)), A::P(byte(*sel)), A::U(*n_exp as u32), A::U(*kk as u32)],
            ));
        }
        Op::Experts(_) => {}
        _ => return None,
    }
    Some(())
}

/// An upload from a pinned staging area. Do not let a read error or a failed
/// copy return the area to the cache while a previous copy still uses it.
struct Upload<'a> {
    cu: &'a super::Cu,
    active: bool,
}

impl Upload<'_> {
    fn wait(&mut self) -> bool {
        !std::mem::take(&mut self.active) || unsafe { self.cu.cuStreamSynchronize(std::ptr::null_mut()) == 0 }
    }
}

impl Drop for Upload<'_> {
    fn drop(&mut self) {
        self.wait();
    }
}

/// Reads cold experts `need` (cache slot, expert, bytes) of layer `layer` into their slots: in
/// rounds of what the page-locked staging holds, each read in pieces over all threads, then
/// copied up. On failure the caller releases all reserved slots.
fn fill_slots(cu: &super::Cu, store: &crate::lamq::ColdStore, layer: usize, need: &[(usize, usize, usize)], c: &mut ColdCache) -> bool {
    let (stage, slot) = (c.stage as usize, c.slot);
    let per = c.stage_bytes / slot.max(1);
    if per == 0 {
        return false;
    }
    const PIECE: usize = 128 << 10;
    let mut upload = Upload { cu, active: false };
    let rounds = need.len().div_ceil(per);
    for (i, round) in need.chunks(per).enumerate() {
        let stage = if c.double && i % 2 != 0 { stage + c.stage_bytes } else { stage };
        let pieces: Vec<(usize, usize, usize, usize)> = round
            .iter()
            .enumerate()
            .flat_map(|(j, &(_, x, n))| (0..n.div_ceil(PIECE)).map(move |p| (j, x, p * PIECE, PIECE.min(n - p * PIECE))))
            .collect();
        let ok = std::sync::atomic::AtomicUsize::new(0);
        let run = |i: usize| {
            let (j, x, at, n) = pieces[i];
            // SAFETY: each read fills its own part of the staging (a slot's worth per entry).
            let buf = unsafe { std::slice::from_raw_parts_mut((stage + j * slot + at) as *mut u8, n) };
            if store.read_entry_at(layer, x, at, buf).is_ok() {
                ok.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
        };
        let tr = std::time::Instant::now();
        crate::pool::run(pieces.len(), &run);
        READ_NS.fetch_add(tr.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        if ok.load(std::sync::atomic::Ordering::Relaxed) != pieces.len() {
            return false;
        }
        let tc = std::time::Instant::now();
        // On the default stream an upload follows the previous layer's kernels.
        // Only wait for it after the next group of reads has finished. The last
        // round (including single-token decode) keeps synchronous uploads.
        if !upload.wait() {
            return false;
        }
        upload.active = c.double && i + 1 < rounds;
        for (j, &(s, _, n)) in round.iter().enumerate() {
            let dst = c.address(s);
            let src = (stage + j * slot) as *const c_void;
            let rc = unsafe {
                if upload.active {
                    cu.cuMemcpyHtoDAsync_v2(dst, src, n, std::ptr::null_mut())
                        .unwrap_or_else(|| cu.cuMemcpyHtoD_v2(dst, src, n))
                } else {
                    cu.cuMemcpyHtoD_v2(dst, src, n)
                }
            };
            if rc != 0 {
                return false;
            }
        }
        COPY_NS.fetch_add(tc.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
    }
    true
}

/// Fill a cache large enough for every cold expert, one layer at a time.
fn preload_experts(cu: &super::Cu, store: &crate::lamq::ColdStore, layers: &mut [LayerX], cache: &mut ColdCache) -> Result<(), String> {
    for lx in layers {
        cache.slots.advance();
        let mut need = Vec::new();
        for (e, cd) in lx.cold.iter().enumerate() {
            if let Some(cd) = cd {
                let (sl, _) = cache.claim(lx.layer, e, cd.nbytes).ok_or("resident expert layout")?;
                need.push((sl, e, cd.nbytes));
                lx.hot[e] = Some(cold_addrs(cache, sl, cd));
            }
        }
        if !fill_slots(cu, store, lx.layer, &need, cache) {
            return Err(format!("preloading experts of layer {}", lx.layer));
        }
        store.note_device(0, need.len() as u64, need.iter().map(|t| t.2 as u64).sum());
    }
    Ok(())
}

/// The device addresses of a cold expert's parts in cache slot `sl`.
fn cold_addrs(c: &ColdCache, sl: usize, cd: &crate::lamq::ColdDesc) -> [u64; 8] {
    let at = c.address(sl);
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

impl LamqPlan {
    fn slot_of<'s>(&self, slot: &'s mut Slot) -> &'s mut CudaLamqSlot {
        let fresh = !matches!(slot.0.as_ref().and_then(|b| b.downcast_ref::<CudaLamqSlot>()), Some(m) if m.plan == self.id);
        if fresh {
            slot.0 = Some(Box::new(CudaLamqSlot {
                plan: self.id,
                kv: vec![(0, 0, 0, 0); self.kv.len()],
                states: Vec::new(),
                state_pos: None,
                failed: false,
                cu: self.be.cu.clone(),
                ctx: self.be.ctx,
            }));
        }
        slot.0.as_mut().unwrap().downcast_mut::<CudaLamqSlot>().unwrap()
    }

    fn launch(&self, k: &K, st: &CudaLamqSlot, pos: usize) -> bool {
        let mut vals: Vec<u64> = Vec::with_capacity(k.args.len());
        for a in &k.args {
            vals.push(match *a {
                A::P(v) => v,
                A::U(v) => v as u64,
                A::F(v) => v.to_bits() as u64,
                A::Kv(i, v) => {
                    if v {
                        st.kv[i].1
                    } else {
                        st.kv[i].0
                    }
                }
                A::St(i) => st.states[i].0,
                A::Pos => pos as u64,
            });
        }
        let mut ptrs: Vec<*mut c_void> = vals.iter_mut().map(|v| v as *mut u64 as *mut c_void).collect();
        self.be.launch_shm(k.f, k.grid, k.block, k.shmem, &mut ptrs)
    }

    /// Prepares layer `lx`'s chosen experts (routing at arena `sel`): descriptors at its `xtab`,
    /// the cold ones read and copied into the cache first.
    fn prepare(&self, lx: &LayerX, sel: u64, cache: &mut Option<ColdCache>, wait: &mut f64) -> bool {
        if lx.all != 0 {
            // k_topk and the expert kernels share the default stream with this
            // gather. No per-layer wait or routing round-trip is needed.
            let mut args = [lx.all, sel, lx.xtab, lx.n as u64, lx.k as u64, self.route_error];
            let mut ptrs = args.each_mut().map(|v| v as *mut u64 as *mut c_void);
            return self.be.launch(self.fns.route, (1, 1), 32, &mut ptrs);
        }
        let cu = &self.be.cu;
        let k = lx.k;
        let mut s = vec![0f32; 2 * k];
        let tw = std::time::Instant::now();
        if unsafe { cu.cuMemcpyDtoH_v2(s.as_mut_ptr() as *mut c_void, sel, 8 * k) } != 0 {
            return false;
        }
        *wait += tw.elapsed().as_secs_f64();
        let mut chosen: Vec<(u32, f32)> = (0..k).map(|j| (s[j].to_bits(), s[k + j])).collect();
        chosen.sort_by_key(|c| c.0);
        if chosen.iter().any(|c| c.0 as usize >= lx.n) {
            return false;
        }
        let mut addrs = vec![[0u64; 8]; k];
        let mut need: Vec<(usize, usize, usize)> = Vec::new();
        let (mut hits, mut misses, mut bytes) = (0u64, 0u64, 0u64);
        if let Some(c) = cache.as_mut() {
            c.slots.advance();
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
            let Some((sl, read)) = c.claim(lx.layer, x, cd.nbytes) else {
                return false;
            };
            if read {
                misses += 1;
                bytes += cd.nbytes as u64;
                need.push((sl, x, cd.nbytes));
            } else {
                hits += 1;
            }
            addrs[j] = cold_addrs(c, sl, &cd);
        }
        if !need.is_empty() {
            let (Some(c), Some(store)) = (cache.as_mut(), self.cold.as_ref()) else {
                return false;
            };
            if !fill_slots(cu, store, lx.layer, &need, c) {
                c.slots.discard(&need);
                return false;
            }
            MISS_B.fetch_add(bytes, std::sync::atomic::Ordering::Relaxed);
        }
        if let Some(c) = cache.as_mut() {
            c.slots.decoded(lx.layer, self.layers.len(), &chosen);
        }
        if let Some(store) = &self.cold {
            store.note_device(hits, misses, bytes);
        }
        let mut tab = vec![0u8; k * XD_BYTES];
        for (j, &(x, w)) in chosen.iter().enumerate() {
            let x = x as usize;
            let p = &mut tab[j * XD_BYTES..(j + 1) * XD_BYTES];
            descriptor(p, lx, x, &addrs[j], w);
        }
        unsafe { cu.cuMemcpyHtoD_v2(lx.xtab, tab.as_ptr() as *const c_void, tab.len()) == 0 }
    }

    /// Launches layer `lx`'s expert kernels.
    fn experts(&self, lx: &LayerX, x: u64, y: u64, add: bool) -> bool {
        let (h, mi, k) = (lx.h as u32, lx.inter as u32, lx.k as u32);
        let [xr, gb, ab, db, xn] = self.xs;
        let fns = self.fns;
        let st = CudaLamqSlot {
            plan: 0,
            kv: Vec::new(),
            states: Vec::new(),
            state_pos: None,
            failed: false,
            cu: self.be.cu.clone(),
            ctx: self.be.ctx,
        };
        let mut ok = true;
        let mut l = |f, grid, block, shmem, args: Vec<A>| {
            ok &= self.launch(
                &K {
                    f,
                    grid,
                    block,
                    shmem,
                    args,
                },
                &st,
                0,
            );
        };
        l(
            fns.fold,
            (1, 1, 1),
            (h / 2).min(1024),
            4 * h,
            vec![A::P(x), A::P(xr), A::P(lx.signs), A::U(h), A::U(1), A::F(1.0 / (h as f32).sqrt())],
        );
        if lx.nv {
            l(
                fns.xnv,
                ((h / 16).div_ceil(64), k, 1),
                64,
                0,
                vec![A::P(lx.xtab), A::P(x), A::P(xn), A::U(h), A::P(0)],
            );
        }
        l(
            fns.xgu,
            ((2 * mi).div_ceil(32), k, 1),
            256,
            0,
            vec![
                A::P(lx.xtab),
                A::P(self.tables),
                A::P(xr),
                A::P(gb),
                A::U(2 * mi),
                A::U(h),
                A::P(xn),
            ],
        );
        l(
            fns.xmid,
            (k, 1, 1),
            mi.min(1024),
            0,
            vec![
                A::P(lx.xtab),
                A::P(gb),
                A::P(ab),
                A::U(mi),
                A::F(1.0 / ((2 * mi) as f32).sqrt()),
                A::F(1.0 / (mi as f32).sqrt()),
            ],
        );
        l(
            fns.xdn,
            (h.div_ceil(32), k, 1),
            256,
            0,
            vec![A::P(lx.xtab), A::P(self.tables), A::P(ab), A::P(db), A::U(h), A::U(mi)],
        );
        l(
            fns.xunf,
            (k, 1, 1),
            (h / 2).min(1024),
            0,
            vec![A::P(lx.xtab), A::P(db), A::U(h), A::F(1.0 / (h as f32).sqrt())],
        );
        l(
            fns.xsum,
            (h.div_ceil(256), 1, 1),
            256,
            0,
            vec![A::P(lx.xtab), A::P(db), A::P(y), A::U(h), A::U(k), A::U(add as u32)],
        );
        ok
    }
}

impl DecodePlan for LamqPlan {
    fn step(&self, slot: &mut Slot, s: Step) -> bool {
        if s.t != 1 || s.scratch || !self.be.bind() {
            return false;
        }
        let _one = self.busy.lock().unwrap_or_else(|e| e.into_inner());
        let cu = self.be.cu.clone();
        let st = self.slot_of(slot);
        // Invalidate before any fallible work. A failed step may have updated only some
        // layers on the device. A new slot or a rewind also needs a fresh upload.
        let kept = st.state_pos.take() == Some(s.pos) && s.states_kept;
        // KV copies in line with the host caches, room for one more position.
        if s.kv.len() != self.kv.len() || s.states.len() != self.states.len() {
            return false;
        }
        for (i, (m, c)) in st.kv.iter_mut().zip(s.kv.iter_mut()).enumerate() {
            let row = self.kv[i].0 * self.kv[i].1;
            if c.len != s.pos || c.n_kv * c.hd != row {
                return false;
            }
            m.3 = m.3.min(c.len).min(c.kept);
            if m.2 < s.pos + 1 {
                let cap = (s.pos + 2 + s.pos / 8).next_multiple_of(256);
                let (mut k, mut v) = (0u64, 0u64);
                unsafe {
                    if cu.cuMemAlloc_v2(&mut k, cap * row * 4) != 0 {
                        return false;
                    }
                    if cu.cuMemAlloc_v2(&mut v, cap * row * 4) != 0 {
                        cu.cuMemFree_v2(k);
                        return false;
                    }
                    if m.0 != 0 {
                        if cu.cuMemcpyDtoD_v2(k, m.0, m.3 * row * 4) != 0 || cu.cuMemcpyDtoD_v2(v, m.1, m.3 * row * 4) != 0 {
                            cu.cuMemFree_v2(k);
                            cu.cuMemFree_v2(v);
                            return false;
                        }
                        cu.cuMemFree_v2(m.0);
                        cu.cuMemFree_v2(m.1);
                    }
                }
                (m.0, m.1, m.2) = (k, v, cap);
            }
            if m.3 < c.len {
                // (A half cache's rows widened: the copy holds f32 ones.)
                let (hk, hv) = c.rows_f32(m.3, c.len);
                let at = 4 * (m.3 * row) as u64;
                unsafe {
                    if cu.cuMemcpyHtoD_v2(m.0 + at, hk.as_ptr() as *const c_void, 4 * hk.len()) != 0
                        || cu.cuMemcpyHtoD_v2(m.1 + at, hv.as_ptr() as *const c_void, 4 * hv.len()) != 0
                    {
                        return false;
                    }
                }
                m.3 = c.len;
            }
            c.kept = c.len;
        }
        // The recurrent states up when the host has written them since this slot's step.
        let trace = std::env::var_os("OXINFER_LAMQ_TRACE").is_some();
        let state_start = trace.then(std::time::Instant::now);
        st.states.resize(s.states.len(), (0, 0));
        for (i, (d, h)) in st.states.iter_mut().zip(s.states.iter()).enumerate() {
            if h.len() != self.states[i] {
                return false;
            }
            if d.0 == 0 {
                if unsafe { cu.cuMemAlloc_v2(&mut d.0, h.len() * 4) } != 0 {
                    return false;
                }
                d.1 = h.len();
            }
            if !kept && unsafe { cu.cuMemcpyHtoD_v2(d.0, h.as_ptr() as *const c_void, h.len() * 4) } != 0 {
                return false;
            }
        }
        let state_up = state_start.map(|t| t.elapsed());
        // Inputs.
        unsafe {
            if self.route_error != 0 && cu.cuMemsetD8_v2(self.route_error, 0, 4) != 0 {
                return false;
            }
            let (o, n) = self.input;
            if s.x.len() < n || cu.cuMemcpyHtoD_v2(o, s.x.as_ptr() as *const c_void, 4 * n) != 0 {
                return false;
            }
            if let Some((o, n)) = self.input2
                && (s.x2.len() < n || cu.cuMemcpyHtoD_v2(o, s.x2.as_ptr() as *const c_void, 4 * n) != 0)
            {
                return false;
            }
            if self.cs_len > 0
                && (s.rope_cs.len() < self.cs_len
                    || cu.cuMemcpyHtoD_v2(self.csb, s.rope_cs.as_ptr() as *const c_void, 4 * self.cs_len) != 0)
            {
                return false;
            }
            let sv: Vec<f32> = self.strengths.iter().map(|x| x.get()).collect();
            if !sv.is_empty() && cu.cuMemcpyHtoD_v2(self.strengths_at, sv.as_ptr() as *const c_void, 4 * sv.len()) != 0 {
                return false;
            }
        }
        if let Some(c) = &self.cold
            && c.cached().0 > 0
        {
            c.trim();
        }
        let mut cache = self.cache.lock().unwrap_or_else(|e| e.into_inner());
        let t0 = std::time::Instant::now();
        let (mut t_prep, mut t_wait) = (0f64, 0f64);
        let mut ok = true;
        let mut pending = self.downloads.as_ref().and_then(|d| d.start(s.states));
        let queued = pending.is_some();
        for (idx, op) in self.ops.iter().enumerate() {
            ok &= match op {
                LOp::K(k) => self.launch(k, st, s.pos),
                LOp::Experts { i, x, sel, y, add } => {
                    let tp = std::time::Instant::now();
                    let lx = &self.layers[*i];
                    let r = self.prepare(lx, *sel, &mut cache, &mut t_wait) && {
                        let tl = std::time::Instant::now();
                        let r = self.experts(lx, *x, *y, *add);
                        XL_NS.fetch_add(tl.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                        r
                    };
                    t_prep += tp.elapsed().as_secs_f64();
                    r
                }
            };
            if !ok {
                break;
            }
            if let Some(p) = &mut pending
                && let Some(i) = p.copies.after[idx]
            {
                st.failed = true;
                if !p.queue(i, st.states[i].0) {
                    ok = false;
                    break;
                }
            }
        }
        if ok && s.logits.is_some() {
            for op in &self.head {
                if let LOp::K(k) = op {
                    ok &= self.launch(k, st, s.pos);
                }
            }
        }
        drop(cache);
        ok &= unsafe { cu.cuCtxSynchronize() } == 0;
        drop(pending);
        if trace {
            eprintln!(
                "[lamq cuda step {}: {:.2} ms, layers' expert preparation {:.2} ms (waiting for the routing {:.2} ms, cold reads {:.2} ms, copies up {:.2} ms, expert launches {:.2} ms, {:.1} MB read)]",
                s.pos,
                t0.elapsed().as_secs_f64() * 1e3,
                t_prep * 1e3,
                t_wait * 1e3,
                READ_NS.swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / 1e6,
                COPY_NS.swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / 1e6,
                XL_NS.swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / 1e6,
                MISS_B.swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / 1e6
            );
        }
        if !ok {
            return false;
        }
        if self.route_error != 0 {
            let mut bad = 0u32;
            if unsafe { cu.cuMemcpyDtoH_v2(&mut bad as *mut u32 as *mut c_void, self.route_error, 4) } != 0 || bad != 0 {
                return false;
            }
        }
        let down = |(addr, n): (u64, usize), dst: &mut [f32]| {
            // SAFETY: the plan owns the device buffer and the copy fits in both slices.
            unsafe { cu.cuMemcpyDtoH_v2(dst.as_mut_ptr() as *mut c_void, addr, 4 * n.min(dst.len())) == 0 }
        };
        if !down(self.hidden, s.hidden)
            || self.capture.zip(s.capture).is_some_and(|(p, h)| !down(p, h))
            || s.logits.is_some_and(|l| !down(self.logits, l))
        {
            return false;
        }
        // Do not append to a single host cache until *all* the rows and states have
        // arrived. The caller can then retry at the original position.
        let mut rows = Vec::with_capacity(self.kv.len());
        for (i, m) in st.kv.iter().enumerate() {
            let row = self.kv[i].0 * self.kv[i].1;
            let at = 4 * (s.pos * row) as u64;
            let (mut k, mut v) = (vec![0f32; row], vec![0f32; row]);
            if !down((m.0 + at, row), &mut k) || !down((m.1 + at, row), &mut v) {
                return false;
            }
            rows.push((k, v));
        }
        let state_start = trace.then(std::time::Instant::now);
        // From here on a copy failure may leave a mix of old and new states. The
        // caller must recover the session rather than reuse those host buffers.
        st.failed = !s.states.is_empty();
        for (&d, h) in st.states.iter().zip(s.states.iter_mut()) {
            if !queued && !down(d, h) {
                return false;
            }
            #[cfg(test)]
            if FAIL_STATE_DOWNLOAD.swap(false, std::sync::atomic::Ordering::Relaxed) {
                h.fill(f32::NAN);
                return false;
            }
        }
        if let (Some(up), Some(start)) = (state_up, state_start) {
            eprintln!(
                "[lamq cuda recurrent states at {}: {:.1} MB, kept {}, {:.2} ms up, {:.2} ms down after kernels, overlapped {queued}]",
                s.pos,
                self.states.iter().sum::<usize>() as f64 * 4e-6,
                kept,
                up.as_secs_f64() * 1e3,
                start.elapsed().as_secs_f64() * 1e3
            );
        }
        st.failed = false;
        for ((m, c), (k, v)) in st.kv.iter_mut().zip(s.kv.iter_mut()).zip(rows) {
            c.push(&k, &v, 1);
            c.kept = c.len;
            m.3 = c.len;
        }
        st.state_pos = Some(s.pos + 1);
        #[cfg(test)]
        if self.route_error != 0 {
            RESIDENT_STEPS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        super::decode::PASSES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        true
    }
}

// ----------------------------------------------------------------------------- prompt experts

/// What a prompt pass's routed experts take from a pack's decode plan (the layers' experts, the
/// tables, the cold-expert cache), and an arena of their own.
struct PromptCore {
    be: &'static CudaBackend,
    /// Uploaded float arrays keyed by their host pointer and byte length.
    arrays: HashMap<(usize, usize), u64>,
    /// Packed data and row scale addresses in the decode plan's uploads.
    dense: HashMap<DenseKey, (u64, u64)>,
    fns: &'static Funcs,
    tables: u64,
    layers: Arc<Vec<LayerX>>,
    cold: Option<Arc<crate::lamq::ColdStore>>,
    cache: Arc<Mutex<Option<ColdCache>>>,
    /// The prompt passes' arena and its size.
    arena: Mutex<(u64, usize)>,
}
unsafe impl Send for PromptCore {}
unsafe impl Sync for PromptCore {}

struct PromptAdapter {
    a: u64,
    bt: u64,
    rank: usize,
    scale: f32,
}

impl PromptCore {
    /// Prompt kernels have no session-dependent arguments.
    fn launch<const N: usize>(&self, f: *mut c_void, grid: (u32, u32, u32), block: u32, shmem: u32, args: [A; N]) -> bool {
        let mut vals = args.map(|a| match a {
            A::P(v) => v,
            A::U(v) => v as u64,
            A::F(v) => v.to_bits() as u64,
            _ => unreachable!("session argument in prompt kernel"),
        });
        let mut ptrs = vals.each_mut().map(|v| v as *mut u64 as *mut c_void);
        self.be.launch_shm(f, grid, block, shmem, &mut ptrs)
    }

    fn uploaded(&self, v: &[f32]) -> Option<u64> {
        self.arrays.get(&(v.as_ptr() as usize, std::mem::size_of_val(v))).copied()
    }

    /// A single adapter with both original factors already on the device.
    /// Chained updates can have a different layout in the decode graph.
    fn adapter(&self, d: &crate::lora::LoraDelta, n_in: usize, n_out: usize) -> Option<PromptAdapter> {
        let (a, bt, rank) = d.factors();
        if rank == 0 || d.shape() != (n_out, n_in) || d.links().nth(1).is_some() {
            return None;
        }
        let (a, bt) = (self.uploaded(a)?, self.uploaded(bt)?);
        // The down projection reads four floats per lane.
        a.is_multiple_of(16).then_some(PromptAdapter {
            a,
            bt,
            rank,
            scale: d.strength(),
        })
    }

    fn buffer(&self, bytes: usize) -> Option<std::sync::MutexGuard<'_, (u64, usize)>> {
        let mut ar = self.arena.lock().unwrap_or_else(|e| e.into_inner());
        if ar.1 < bytes {
            if ar.0 != 0 {
                unsafe { self.be.cu.cuMemFree_v2(ar.0) };
                *ar = (0, 0);
            }
            let mut d = 0;
            if unsafe { self.be.cu.cuMemAlloc_v2(&mut d, bytes) } != 0 {
                return None;
            }
            *ar = (d, bytes);
        }
        Some(ar)
    }
}

impl Drop for PromptCore {
    fn drop(&mut self) {
        let a = self.arena.get_mut().unwrap_or_else(|e| e.into_inner()).0;
        if a != 0 {
            self.be.bind();
            unsafe { self.be.cu.cuMemFree_v2(a) };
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

/// The pack layers whose prompt passes can run their routed experts on the device (the plans
/// register theirs; a plan's drop takes them out before its memory goes).
static PROMPTS: Mutex<Vec<PromptEntry>> = Mutex::new(Vec::new());

/// Host identity and shape of a packed matrix in a live plan. A scale table
/// can change independently of the code bytes, so both pointers matter.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct DenseKey {
    bytes: usize,
    scale: usize,
    kind: u32,
    n_in: usize,
    n_out: usize,
}

impl DenseKey {
    fn of(m: &crate::ggml::GgufMatrix) -> Option<Self> {
        if m.x4 || !m.kind.is_lamq() {
            return None;
        }
        Some(Self {
            bytes: m.data.as_ptr() as usize,
            scale: m.block_scales.as_ref()?.s.as_ptr() as usize,
            kind: kind_code(m.kind)?,
            n_in: m.n_in,
            n_out: m.n_out,
        })
    }
}

/// Dense prompt jobs sharing a fold. Apply each adapter to the original input.
/// A decline reruns the entire group with the host transform and adapters.
pub(crate) fn dense_prompt(
    jobs: &mut [(&crate::model::Lin, usize, &mut [f32])],
    n_in: usize,
    x: &[f32],
    t: usize,
    fold: &crate::hadamard::Fold,
) -> bool {
    if t <= crate::lamq::DECODE_MAX_T
        || t > 65535
        || fold.perm.is_some()
        || fold.regular
        || !fold.block.is_power_of_two()
        || fold.block > 8192
        || !n_in.is_multiple_of(fold.block)
        || fold.signs.len() != n_in
        || n_in == 0
        || !n_in.is_multiple_of(32)
        || x.len() < t * n_in
        || std::env::var("OXINFER_LAMQ_GPU_PROMPT").is_ok_and(|v| v == "0")
        || std::env::var("OXINFER_LAMQ_GPU_DENSE").is_ok_and(|v| v == "0")
    {
        return false;
    }
    // Hold the registry while using device addresses. Plan destruction removes
    // its entries under this lock before releasing their allocations.
    let reg = PROMPTS.lock().unwrap_or_else(|e| e.into_inner());
    let mut core: Option<&PromptCore> = None;
    let mut projections = Vec::with_capacity(jobs.len());
    let mut widest = 0;
    for (l, n_out, y) in jobs.iter() {
        let crate::model::Weight::Gguf(m) = &l.w else {
            return false;
        };
        let Some(key) = DenseKey::of(m) else {
            return false;
        };
        if key.n_in != n_in || *n_out != key.n_out || *n_out == 0 || y.len() < t * n_out {
            return false;
        }
        if core.is_none() {
            core = reg.iter().find(|e| e.core.dense.contains_key(&key)).map(|e| e.core.as_ref());
        }
        let Some(&(codes, scales)) = core.and_then(|c| c.dense.get(&key)) else {
            return false;
        };
        widest = widest.max(*n_out);
        projections.push((codes, scales, key.kind));
    }
    let Some(core) = core else {
        return false;
    };
    let Some(signs) = core.uploaded(&fold.signs) else {
        return false;
    };
    let updates: Vec<_> = jobs
        .iter()
        .map(|(l, n, _)| l.active_lora().and_then(|d| core.adapter(d, n_in, *n)))
        .collect();
    let rank = updates.iter().flatten().map(|v| v.rank).max().unwrap_or(0);
    let _timer = crate::prof::start(crate::prof::Cat::Matmul);
    let be = core.be;
    if !be.bind() {
        return false;
    }
    let Some(ar) = core.buffer(t * (2 * n_in + widest + rank) * 4) else {
        return false;
    };
    let (raw, input, out) = (ar.0, ar.0 + 4 * (n_in * t) as u64, ar.0 + 8 * (n_in * t) as u64);
    let u = out + 4 * (widest * t) as u64;
    // SAFETY: the sizes above cover the inputs, adapter scratch and every output.
    // Each readback on the default stream completes before its buffer is reused.
    if unsafe { be.cu.cuMemcpyHtoD_v2(raw, x.as_ptr() as *const c_void, 4 * n_in * t) } != 0 {
        return false;
    }
    let block = fold.block as u32;
    let fns = core.fns;
    let (nin, tokens) = (n_in as u32, t as u32);
    if !core.launch(
        fns.fold,
        (nin / block, tokens, 1),
        (block / 2).clamp(32, 1024),
        block * 4,
        [
            A::P(raw),
            A::P(input),
            A::P(signs),
            A::U(block),
            A::U(1),
            A::F(1.0 / (block as f32).sqrt()),
        ],
    ) {
        return false;
    }
    for (((_, n_out, y), (codes, scales, kind)), update) in jobs.iter_mut().zip(projections).zip(&updates) {
        let nout = *n_out as u32;
        if !core.launch(
            fns.dense,
            (nout.div_ceil(32), tokens.div_ceil(8), 1),
            256,
            0,
            [
                A::P(codes),
                A::P(scales),
                A::P(input),
                A::P(out),
                A::U(nout),
                A::U(nin),
                A::U(kind),
                A::U(tokens),
            ],
        ) {
            return false;
        }
        if let Some(d) = update {
            let rank = d.rank as u32;
            if !core.launch(
                fns.pdown,
                (rank.div_ceil(8), tokens, 1),
                256,
                0,
                [A::P(d.a), A::P(raw), A::P(u), A::U(nin), A::U(rank), A::F(d.scale)],
            ) || !core.launch(
                fns.pup,
                (nout.div_ceil(256), tokens, 1),
                256,
                0,
                [A::P(d.bt), A::P(u), A::P(out), A::U(nout), A::U(rank)],
            ) {
                return false;
            }
        }
        if unsafe { be.cu.cuMemcpyDtoH_v2(y.as_mut_ptr() as *mut c_void, out, 4 * *n_out * t) } != 0 {
            return false;
        }
    }
    drop(ar);
    drop(reg);
    drop(_timer);
    #[cfg(test)]
    DENSE_ADAPTERS.fetch_add(updates.iter().flatten().count(), std::sync::atomic::Ordering::Relaxed);
    // Chained or packed factors may have a different representation on the
    // device. In that case apply their original host update just once.
    for ((l, _, y), update) in jobs.iter_mut().zip(updates) {
        if update.is_none()
            && let Some(d) = l.active_lora()
        {
            d.apply(x, t, y);
        }
    }
    #[cfg(test)]
    DENSE_OPS.fetch_add(jobs.len(), std::sync::atomic::Ordering::Relaxed);
    true
}

/// The routed experts of a prompt pass of `t` tokens added to `y` on the device of the decode
/// plan of the model `ex` belongs to (as the Metal plan's `experts_prompt`: pairs of (expert,
/// token) grouped by expert, each expert's codes decoded once for up to 8 of its tokens, in
/// batches of experts the cold-expert cache holds). False (nothing changed) where the plan
/// cannot (no plan yet or a device failure).
pub(crate) fn experts_prompt(ex: usize, x: &[f32], t: usize, routes: &[Vec<(usize, f32)>], y: &mut [f32]) -> bool {
    let reg = PROMPTS.lock().unwrap_or_else(|e| e.into_inner());
    let Some(ent) = reg.iter().find(|e| e.experts == ex) else {
        return false;
    };
    let core = &ent.core;
    let be = core.be;
    if !be.bind() {
        return false;
    }
    let cu = &be.cu;
    let lx = &core.layers[ent.layer];
    let (h, mi, k, ne) = (lx.h, lx.inter, lx.k, lx.n);
    if routes.len() < t || x.len() < t * h || y.len() < t * h || routes.iter().any(|r| r.len() > k) {
        return false;
    }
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
    let slots = cache.as_ref().map_or(0, |c| c.slots.len());
    let mut batches: Vec<Vec<usize>> = Vec::new();
    let mut cur: Vec<usize> = Vec::new();
    let mut cold_in = 0;
    for &e in &used {
        let cold = lx.hot[e].is_none();
        if cold && slots == 0 {
            return false;
        }
        if cold && cold_in == slots {
            batches.push(std::mem::take(&mut cur));
            cold_in = 0;
        }
        cold_in += cold as usize;
        cur.push(e);
    }
    if !cur.is_empty() {
        batches.push(cur);
    }
    let pmax = batches
        .iter()
        .map(|b| b.iter().map(|&e| by[e].len()).sum::<usize>())
        .max()
        .unwrap_or(0);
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
    let Some(ar) = core.buffer(lay) else {
        return false;
    };
    let base = ar.0;
    let at = |o: usize| base + o as u64;
    unsafe {
        if cu.cuMemcpyHtoD_v2(at(xo), x.as_ptr() as *const c_void, 4 * t * h) != 0 || cu.cuMemsetD8_v2(at(yo), 0, 4 * t * h) != 0 {
            return false;
        }
    }
    let fns = core.fns;
    let (h32, mi32, k32) = (h as u32, mi as u32, k as u32);
    let mut ok = core.launch(
        fns.fold,
        (t as u32, 1, 1),
        (h32 / 2).min(1024),
        4 * h32,
        [
            A::P(at(xo)),
            A::P(at(xro)),
            A::P(lx.signs),
            A::U(h32),
            A::U(2),
            A::F(1.0 / (h as f32).sqrt()),
        ],
    );
    for batch in &batches {
        let mut addrs: Vec<[u64; 8]> = Vec::with_capacity(batch.len());
        let mut need = Vec::new();
        if let Some(c) = cache.as_mut() {
            c.slots.advance();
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
            let Some((sl, read)) = c.claim(lx.layer, e, cd.nbytes) else {
                return false;
            };
            if read {
                need.push((sl, e, cd.nbytes));
            }
            addrs.push(cold_addrs(c, sl, &cd));
        }
        if !need.is_empty() {
            let (Some(store), Some(c)) = (core.cold.as_ref(), cache.as_mut()) else {
                return false;
            };
            // (The previous batch's kernels read slots this one may take.)
            if unsafe { cu.cuCtxSynchronize() } != 0 || !fill_slots(cu, store, lx.layer, &need, c) {
                c.slots.discard(&need);
                return false;
            }
            let bytes: usize = need.iter().map(|n| n.2).sum();
            store.note_device(0, need.len() as u64, bytes as u64);
        }
        // Pairs, tiles and the tokens' lists.
        let mut xd = vec![0u8; XD_BYTES * pmax.max(1)];
        let mut ptok: Vec<u32> = Vec::new();
        let mut tiles: Vec<u32> = Vec::new();
        let mut tp: Vec<u32> = vec![u32::MAX; t * 2 * k];
        let mut fill = vec![0usize; t];
        let mut np = 0usize;
        for (j, &e) in batch.iter().enumerate() {
            let p0 = np;
            for &(tk, w) in &by[e] {
                let d = &mut xd[np * XD_BYTES..(np + 1) * XD_BYTES];
                descriptor(d, lx, e, &addrs[j], w);
                ptok.push(tk);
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
        let nt = (tiles.len() / 2) as u32;
        unsafe {
            // (Synchronous copies from pageable memory: after the previous batch's kernels.)
            ok &= cu.cuMemcpyHtoD_v2(at(xdo), xd.as_ptr() as *const c_void, np * XD_BYTES) == 0;
            ok &= cu.cuMemcpyHtoD_v2(at(pto), ptok.as_ptr() as *const c_void, 4 * np) == 0;
            ok &= cu.cuMemcpyHtoD_v2(at(tlo), tiles.as_ptr() as *const c_void, 4 * tiles.len()) == 0;
            ok &= cu.cuMemcpyHtoD_v2(at(tpo), tp.as_ptr() as *const c_void, 4 * tp.len()) == 0;
        }
        let np32 = np as u32;
        // A batch can mix table codes and nvfp4r on either projection. Each
        // kernel writes only its own tiles. The gate/up rotation uses the down
        // output buffer until the intermediate activation has consumed it.
        let project = |side: usize, nout: u32, nin: u32, input: usize, output: usize| {
            let grid = (nout.div_ceil(32), nt, 1);
            let mut ok = true;
            if batch.iter().any(|&e| lx.kinds[e][side] != 300) {
                ok &= core.launch(
                    fns.pgemm,
                    grid,
                    256,
                    0,
                    [
                        A::P(at(xdo)),
                        A::P(core.tables),
                        A::P(at(input)),
                        A::P(at(output)),
                        A::U(nout),
                        A::U(nin),
                        A::U(side as u32),
                        A::U(side as u32),
                        A::P(at(tlo)),
                        A::P(at(pto)),
                    ],
                );
            }
            if batch.iter().any(|&e| lx.kinds[e][side] == 300) {
                let rotated = if side == 0 {
                    ok &= core.launch(
                        fns.xnv,
                        ((h32 / 16).div_ceil(64), np32, 1),
                        64,
                        0,
                        [A::P(at(xdo)), A::P(at(xo)), A::P(at(dout)), A::U(h32), A::P(at(pto))],
                    );
                    dout
                } else {
                    input
                };
                ok &= core.launch(
                    fns.pnv,
                    grid,
                    256,
                    0,
                    [
                        A::P(at(xdo)),
                        A::P(at(rotated)),
                        A::P(at(output)),
                        A::U(nout),
                        A::U(nin),
                        A::U(side as u32),
                        A::P(at(tlo)),
                    ],
                );
            }
            ok
        };
        ok &= project(0, 2 * mi32, h32, xro, go);
        ok &= core.launch(
            fns.xmid,
            (np32, 1, 1),
            mi32.min(1024),
            0,
            [
                A::P(at(xdo)),
                A::P(at(go)),
                A::P(at(ao)),
                A::U(mi32),
                A::F(1.0 / ((2 * mi) as f32).sqrt()),
                A::F(1.0 / (mi as f32).sqrt()),
            ],
        );
        ok &= project(1, h32, mi32, ao, dout);
        ok &= core.launch(
            fns.xunf,
            (np32, 1, 1),
            (h32 / 2).min(1024),
            0,
            [A::P(at(xdo)), A::P(at(dout)), A::U(h32), A::F(1.0 / (h as f32).sqrt())],
        );
        ok &= core.launch(
            fns.pcomb,
            (h32.div_ceil(256), t as u32, 1),
            256,
            0,
            [A::P(at(dout)), A::P(at(yo)), A::P(at(tpo)), A::U(h32), A::U(k32)],
        );
        if !ok {
            return false;
        }
    }
    let mut ys = vec![0f32; t * h];
    if unsafe { cu.cuMemcpyDtoH_v2(ys.as_mut_ptr() as *mut c_void, at(yo), 4 * t * h) } != 0 {
        return false;
    }
    if let Some(c) = cache.as_mut() {
        c.slots.finish_prompt(lx.layer, core.layers.len(), &by);
    }
    for (o, v) in y[..t * h].iter_mut().zip(&ys) {
        *o += *v;
    }
    #[cfg(test)]
    for side in 0..2 {
        if used.iter().any(|&e| lx.kinds[e][side] == 300) {
            NV_PROMPT_SIDES.fetch_or(1 << side, std::sync::atomic::Ordering::Relaxed);
        }
    }
    true
}

#[cfg(test)]
pub(crate) static NV_PROMPT_SIDES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

#[cfg(test)]
mod cache_tests {
    use super::cold_slot_sizes;

    #[test]
    fn mixed_slots_fit_the_budget_and_any_layer() {
        let sizes = |pages| {
            cold_slot_sizes(
                [[4095, 4095, 4097], [4095, 4097, 4097]].into_iter().map(|l| l.into_iter()),
                pages * 4096,
            )
        };
        assert_eq!(sizes(5), None);
        assert_eq!(sizes(6), Some(vec![4096, 4096, 8192, 8192]));
        assert_eq!(sizes(9), Some(vec![4096, 4096, 4096, 8192, 8192, 8192]));
        assert_eq!(sizes(20), sizes(9));
        for pages in 6..=9 {
            let sizes = sizes(pages).unwrap();
            assert!(sizes.iter().sum::<usize>() <= pages * 4096);
            for n in [4096, 8192] {
                assert!(sizes.iter().filter(|&&s| s == n).count() >= 2);
            }
        }
        assert_eq!(cold_slot_sizes(std::iter::once([4000, 4001].into_iter()), 8192), None);
    }
}
