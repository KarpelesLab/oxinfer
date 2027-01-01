//! Int8 block quantization (Q8: blocks of 32 weights sharing one f32 scale).

use crate::kernels::bf16_to_f32;
use crate::pool;
use std::ops::{Deref, DerefMut};

pub const QBLOCK: usize = 32;

/// Match SIMD rounding at the two sides of each half-integer. Some MinGW
/// roundf implementations compare ceilf(x) - x with 0.5f, which loses the
/// last bit immediately below 0.5. Subtract the truncated part first,
/// mirroring our SIMD kernels. LLVM can narrow a round through f64 back to roundf.
#[inline]
pub(crate) fn round_quant(x: f32) -> f32 {
    #[cfg(all(windows, target_env = "gnu"))]
    {
        let base = x.trunc();
        if (x - base).abs() >= 0.5 {
            base + 1.0f32.copysign(x)
        } else {
            base
        }
    }
    #[cfg(not(all(windows, target_env = "gnu")))]
    x.round()
}

#[test]
fn quantization_rounds_both_sides_of_a_tie() {
    for sign in [1.0f32, -1.0] {
        for i in 0..128 {
            let half = i as f32 + 0.5;
            for (value, expected) in [(half.next_down(), i), (half, i + 1), (half.next_up(), i + 1)] {
                assert_eq!(
                    round_quant(std::hint::black_box(value * sign)).to_bits(),
                    (expected as f32 * sign).to_bits()
                );
            }
        }
    }
}

/// Page size assumed for GPU zero-copy wrapping (16 KiB covers Apple Silicon; a multiple of 4 KiB).
pub const PAGE: usize = 16384;

/// A zero-initialised, page-aligned buffer whose allocation is a whole number of pages, so GPU
/// APIs can map it without copying.
pub struct PageVec<T: Copy> {
    ptr: *mut T,
    len: usize,
    bytes: usize,
    owner: PageOwner,
}

enum PageOwner {
    Heap,
    /// Allocated by the [`PinnedAlloc`] hook ([`PageVec::zeroed_pinned`]), freed by it.
    Pinned,
    /// The page-aligned buffer sits inside this mapping. Keep the mapping
    /// behind a pointer so ordinary weight buffers stay small.
    #[cfg(not(target_arch = "wasm32"))]
    Mapped {
        _map: Box<memmap2::MmapMut>,
    },
    #[cfg(all(feature = "gpu", target_pointer_width = "64", not(target_arch = "wasm32")))]
    Vulkan(std::sync::Arc<crate::vulkan::decode::Readback>),
}

/// Page-locked host memory from an accelerator backend: `alloc(bytes)` (null when it cannot)
/// and `free(ptr)`. A discrete CUDA card's copy engine reads and writes such memory directly,
/// where pageable memory goes through a staging copy on the CPU.
#[derive(Clone, Copy)]
pub struct PinnedAlloc {
    pub alloc: fn(usize) -> *mut u8,
    pub free: fn(*mut u8),
}

static PINNED: std::sync::OnceLock<PinnedAlloc> = std::sync::OnceLock::new();

/// Set while a device copy may still be writing page-locked buffers ([`PageVec::zeroed_pinned`]:
/// recurrent states the backend sends down behind the host's back after a rewind); reading or
/// writing one first waits for it through [`PINNED_SETTLE`].
pub(crate) static PINNED_PENDING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// What waits for the copies of [`PINNED_PENDING`] (registered by the backend that queues them),
/// and brings down what the device kept of the buffer at the given address: recurrent states a
/// step left on the device ([`PageVec::device_mut`]). With `true` the buffer is going away:
/// what the device kept of it is dropped instead.
pub(crate) static PINNED_SETTLE: std::sync::OnceLock<fn(*const u8, bool)> = std::sync::OnceLock::new();

/// Registers the page-locked allocator [`PageVec::zeroed_pinned`] uses (the first one stays).
pub fn set_pinned_alloc(a: PinnedAlloc) {
    let _ = PINNED.set(a);
}
unsafe impl<T: Copy + Send> Send for PageVec<T> {}
unsafe impl<T: Copy + Sync> Sync for PageVec<T> {}

impl<T: Copy> PageVec<T> {
    fn allocation_size(len: usize) -> usize {
        assert!(std::mem::align_of::<T>() <= PAGE);
        std::alloc::Layout::array::<T>(len)
            .expect("layout")
            .size()
            .max(1)
            .next_multiple_of(PAGE)
    }

    pub fn zeroed(len: usize) -> Self {
        let bytes = Self::allocation_size(len);
        let layout = std::alloc::Layout::from_size_align(bytes, PAGE).expect("layout");
        let ptr = unsafe { std::alloc::alloc_zeroed(layout) } as *mut T;
        assert!(!ptr.is_null(), "allocation of {bytes} bytes failed");
        Self {
            ptr,
            len,
            bytes,
            owner: PageOwner::Heap,
        }
    }
    /// A recurrent state starts at zero and may never be used (idle slots in
    /// a pool). Large states use demand-zero pages where available. The heap
    /// allocator can touch every page when asked for 16 KiB alignment.
    pub(crate) fn zeroed_state(len: usize) -> Self {
        #[cfg(not(target_arch = "wasm32"))]
        {
            let bytes = Self::allocation_size(len);
            if bytes >= 512 << 10
                && let Ok(mut map) = memmap2::MmapMut::map_anon(bytes + PAGE - 1)
            {
                let offset = map.as_ptr().align_offset(PAGE);
                let ptr = map[offset..offset + bytes].as_mut_ptr().cast();
                return Self {
                    ptr,
                    len,
                    bytes,
                    owner: PageOwner::Mapped { _map: Box::new(map) },
                };
            }
        }
        Self::zeroed(len)
    }
    /// Large buffers filled by parallel reads or quantization tasks.
    /// On Linux let each worker fault in its pages instead of clearing
    /// the whole buffer on the loader thread. Mappings bypass HugeAlloc.
    pub(crate) fn zeroed_weight(len: usize) -> Self {
        if !cfg!(target_os = "linux") {
            return Self::zeroed(len);
        }
        let v = Self::zeroed_state(len);
        if crate::huge_alloc::hinted(v.bytes) {
            crate::huge_alloc::advise(v.ptr.cast(), v.bytes);
        }
        v
    }
    /// [`Self::zeroed`] in page-locked memory when a backend registered an allocator for it
    /// ([`set_pinned_alloc`]) and it has the memory; else as [`Self::zeroed`]. For buffers a
    /// device reads and writes every step (recurrent states). A clone is ordinary memory.
    pub fn zeroed_pinned(len: usize) -> Self {
        let bytes = Self::allocation_size(len);
        if let Some(a) = PINNED.get() {
            let ptr = (a.alloc)(bytes);
            if !ptr.is_null() {
                // SAFETY: `bytes` bytes just allocated.
                unsafe { std::ptr::write_bytes(ptr, 0, bytes) };
                return Self {
                    ptr: ptr as *mut T,
                    len,
                    bytes,
                    owner: PageOwner::Pinned,
                };
            }
        }
        Self::zeroed_state(len)
    }
    /// Size of the underlying page-aligned allocation in bytes.
    pub fn alloc_bytes(&self) -> usize {
        self.bytes
    }
    /// Rebuilds a `PageVec` from a pointer obtained by forgetting one created with `zeroed(len)`.
    ///
    /// # Safety
    /// `ptr` must come from `PageVec::<T>::zeroed(len)` with the same `len`, forgotten with
    /// `std::mem::forget`, and must not be rebuilt twice.
    pub unsafe fn from_raw(ptr: *mut T, len: usize) -> Self {
        let bytes = Self::allocation_size(len);
        Self {
            ptr,
            len,
            bytes,
            owner: PageOwner::Heap,
        }
    }
}
#[cfg(all(feature = "gpu", target_pointer_width = "64", not(target_arch = "wasm32")))]
impl PageVec<f32> {
    /// # Safety
    /// The whole page-aligned range, including padding, must lie in `owner`,
    /// be initialized, and be exclusively assigned to the new buffer.
    pub(crate) unsafe fn vulkan(ptr: *mut f32, len: usize, owner: std::sync::Arc<crate::vulkan::decode::Readback>) -> Self {
        Self {
            ptr,
            len,
            bytes: Self::allocation_size(len),
            owner: PageOwner::Vulkan(owner),
        }
    }

    pub(crate) fn readback(&self) -> Option<&std::sync::Arc<crate::vulkan::decode::Readback>> {
        match &self.owner {
            PageOwner::Vulkan(a) => Some(a),
            _ => None,
        }
    }
}
impl<T: Copy> Clone for PageVec<T> {
    fn clone(&self) -> Self {
        let mut v = Self::zeroed(self.len);
        v.copy_from_slice(self);
        v
    }
}
impl<T: Copy> Drop for PageVec<T> {
    fn drop(&mut self) {
        match self.owner {
            PageOwner::Heap => {
                let layout = std::alloc::Layout::from_size_align(self.bytes, PAGE).expect("layout");
                unsafe { std::alloc::dealloc(self.ptr as *mut u8, layout) };
            }
            PageOwner::Pinned => {
                self.settle(true);
                if let Some(a) = PINNED.get() {
                    (a.free)(self.ptr as *mut u8);
                }
            }
            #[cfg(not(target_arch = "wasm32"))]
            PageOwner::Mapped { .. } => {} // MmapMut owns the bytes.
            #[cfg(all(feature = "gpu", target_pointer_width = "64", not(target_arch = "wasm32")))]
            PageOwner::Vulkan(_) => {} // Shared allocation owns disjoint states.
        }
    }
}
impl<T: Copy> PageVec<T> {
    /// A page-locked buffer waits for the device copies that may still be landing in it, and
    /// takes back what a device kept of it ([`PINNED_PENDING`]); `gone`: it is being freed.
    #[inline]
    fn settle(&self, gone: bool) {
        if matches!(self.owner, PageOwner::Pinned)
            && PINNED_PENDING.load(std::sync::atomic::Ordering::Acquire)
            && let Some(f) = PINNED_SETTLE.get()
        {
            f(self.ptr as *const u8, gone);
        }
    }
    /// The buffer as a device step takes it, without bringing it up to date first: a backend
    /// that keeps a session's recurrent states on the device between steps
    /// (`crate::gpu::decode::Row::states_lazy`) leaves this memory stale and registers what it
    /// kept, and every other access (the `Deref`s, a clone) takes it back first. Only for the
    /// slices handed to such a step: the values read through them may be old.
    pub(crate) fn device_mut(&mut self) -> &mut [T] {
        // SAFETY: as `deref_mut`.
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
}
impl<T: Copy> Deref for PageVec<T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        self.settle(false);
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
}
impl<T: Copy> DerefMut for PageVec<T> {
    fn deref_mut(&mut self) -> &mut [T] {
        self.settle(false);
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
}

/// Storage for quantized data: either owned (quantized at load time) or borrowed from a
/// pre-quantized checkpoint that outlives the matrix (the model borrows its `ModelFiles`).
pub struct QBuf<T: Copy> {
    ptr: *const T,
    len: usize,
    _own: Option<PageVec<T>>,
}
unsafe impl<T: Copy + Send> Send for QBuf<T> {}
unsafe impl<T: Copy + Sync> Sync for QBuf<T> {}

impl<T: Copy> QBuf<T> {
    /// Borrows `s` without copying.
    ///
    /// # Safety
    /// `s` must stay valid and unmodified for as long as the returned buffer is used.
    pub unsafe fn borrowed(s: &[T]) -> Self {
        Self {
            ptr: s.as_ptr(),
            len: s.len(),
            _own: None,
        }
    }
    pub fn is_borrowed(&self) -> bool {
        self._own.is_none()
    }
}
impl<T: Copy> From<PageVec<T>> for QBuf<T> {
    fn from(v: PageVec<T>) -> Self {
        Self {
            ptr: v.as_ptr(),
            len: v.len(),
            _own: Some(v),
        }
    }
}
impl<T: Copy> Deref for QBuf<T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
}

/// Quantized storage formats, as recorded in and read from pre-quantized checkpoints.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[non_exhaustive]
pub enum QKind {
    Q8,
    Q4,
}

impl QKind {
    pub fn suffix(self) -> &'static str {
        match self {
            QKind::Q8 => "q8",
            QKind::Q4 => "q4",
        }
    }
}

/// A quantized `[n_out, n_in]` matrix: int8 values plus one scale per 32-element block.
pub struct QMatrix {
    pub q: QBuf<i8>,
    pub scales: QBuf<f32>,
    pub n_out: usize,
    pub n_in: usize,
}

impl QMatrix {
    pub fn blocks_per_row(&self) -> usize {
        self.n_in / QBLOCK
    }
    pub fn bytes(&self) -> usize {
        self.q.len() + self.scales.len() * 4
    }
}

#[derive(Clone, Copy)]
struct SendPtr<T>(*mut T);
unsafe impl<T> Send for SendPtr<T> {}
unsafe impl<T> Sync for SendPtr<T> {}
impl<T> SendPtr<T> {
    #[inline(always)]
    fn get(self) -> *mut T {
        self.0
    }
}

/// A weight element the quantizers read: bf16 bits or f32.
pub trait QSrc: Copy + Sync {
    fn f32(self) -> f32;
}
impl QSrc for u16 {
    #[inline(always)]
    fn f32(self) -> f32 {
        bf16_to_f32(self)
    }
}
impl QSrc for f32 {
    #[inline(always)]
    fn f32(self) -> f32 {
        self
    }
}

#[cfg(target_arch = "aarch64")]
#[path = "quant_neon.rs"]
pub(crate) mod neon;
#[cfg(target_arch = "x86_64")]
#[path = "quant_x86.rs"]
mod x86;
#[cfg(target_arch = "x86_64")]
pub(crate) use x86::mlx_lookup;

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
trait WeightInput: QSrc + crate::kernels::simd::Load8 {}
#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
trait WeightInput: QSrc {}
impl WeightInput for u16 {}
impl WeightInput for f32 {}

/// Quantizes a bf16 row-major matrix. Symmetric round-to-nearest, scale = absmax / 127 per block.
pub fn quantize_bf16(w: &[u16], n_out: usize, n_in: usize) -> QMatrix {
    quantize_q8_from(w, n_out, n_in)
}

/// [`quantize_bf16`] for f32 weights (e.g. a LoRA merged in f32, which rounding to bf16 first
/// would mostly erase: a step-distillation update is often below half a bf16 ulp of the weight).
pub fn quantize_f32(w: &[f32], n_out: usize, n_in: usize) -> QMatrix {
    quantize_q8_from(w, n_out, n_in)
}

fn quantize_q8_row<T: QSrc>(row: &[T], qrow: &mut [i8], srow: &mut [f32]) {
    let bpr = srow.len();
    for b in 0..bpr {
        let blk = &row[b * QBLOCK..(b + 1) * QBLOCK];
        let mut amax = 0f32;
        for &v in blk {
            amax = amax.max(v.f32().abs());
        }
        let scale = amax / 127.0;
        let inv = if amax > 0.0 { 127.0 / amax } else { 0.0 };
        srow[b] = scale;
        for (i, &v) in blk.iter().enumerate() {
            qrow[b * QBLOCK + i] = round_quant(v.f32() * inv).clamp(-127.0, 127.0) as i8;
        }
    }
}

fn quantize_q8_from<T: WeightInput>(w: &[T], n_out: usize, n_in: usize) -> QMatrix {
    assert_eq!(w.len(), n_out * n_in);
    assert!(n_in.is_multiple_of(QBLOCK), "n_in must be a multiple of {QBLOCK}");
    let bpr = n_in / QBLOCK;
    let mut q = PageVec::<i8>::zeroed_weight(n_out * n_in);
    let mut scales = PageVec::<f32>::zeroed_weight(n_out * bpr);
    let qp = SendPtr(q.as_mut_ptr());
    let sp = SendPtr(scales.as_mut_ptr());
    // Rows in chunks so each task is a few hundred KiB.
    let rows_per_task = (256 * 1024 / (n_in * 2)).max(1);
    #[cfg(target_arch = "x86_64")]
    let wide = crate::kernels::simd::avx2();
    let ntasks = n_out.div_ceil(rows_per_task);
    pool::run(ntasks, &|task| {
        let r0 = task * rows_per_task;
        let r1 = (r0 + rows_per_task).min(n_out);
        for r in r0..r1 {
            let row = &w[r * n_in..(r + 1) * n_in];
            // SAFETY: rows are disjoint between tasks.
            let qrow = unsafe { std::slice::from_raw_parts_mut(qp.get().add(r * n_in), n_in) };
            let srow = unsafe { std::slice::from_raw_parts_mut(sp.get().add(r * bpr), bpr) };
            #[cfg(target_arch = "x86_64")]
            if wide {
                // SAFETY: feature check above, one whole row.
                unsafe { x86::q8(row, qrow, srow) };
                continue;
            }
            #[cfg(target_arch = "aarch64")]
            neon::q8(row, qrow, srow);
            #[cfg(not(target_arch = "aarch64"))]
            quantize_q8_row(row, qrow, srow);
        }
    });
    QMatrix {
        q: q.into(),
        scales: scales.into(),
        n_out,
        n_in,
    }
}

/// How many int8 planes the activations of each kind of product of a decode pass are rounded
/// to (1 to [`MAX_PLANES`]): a plane holds the values to 7 bits and a sign per block of 32, each
/// further one the rounding residuals of the planes before it, quantized the same way (two
/// planes: about 16 bits, three: float32's).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ActPlanes {
    /// Matmuls over a shared input ([`crate::kernels::matmul_quant_multi`]: attention
    /// projections, a dense MLP's gate and up, an output head).
    pub dense: usize,
    /// A mixture of experts' gate and up projections.
    pub expert_in: usize,
    /// A mixture of experts' down projections (their input is the gated activation).
    pub expert_down: usize,
    /// A dense MLP's down projection after its fused gate / up.
    pub mlp_down: usize,
}

/// Most planes of [`ActPlanes`].
pub const MAX_PLANES: usize = 3;

/// A product of [`ActPlanes`].
#[derive(Clone, Copy)]
pub(crate) enum ActUse {
    Dense,
    ExpertIn,
    ExpertDown,
    MlpDown,
}

impl ActPlanes {
    /// One plane everywhere (the decode kernels' own rounding).
    pub const ONE: ActPlanes = ActPlanes::all(1);

    /// `n` planes for every product.
    pub const fn all(n: usize) -> Self {
        ActPlanes {
            dense: n,
            expert_in: n,
            expert_down: n,
            mlp_down: n,
        }
    }

    /// `"N"` (every product) or one digit per product in the fields' order (`"1221"`); further
    /// digits are the caller's (returned as they are, 0 where missing).
    pub fn parse(v: &str) -> Option<(Self, Vec<usize>)> {
        let d: Vec<usize> = v
            .trim()
            .chars()
            .map(|c| c.to_digit(10).map(|d| d as usize))
            .collect::<Option<_>>()?;
        if d.is_empty() || d.iter().any(|n| !(1..=MAX_PLANES).contains(n)) {
            return None;
        }
        Some(match d[..] {
            [n] => (Self::all(n), Vec::new()),
            [a, b, c, e, ..] => (
                ActPlanes {
                    dense: a,
                    expert_in: b,
                    expert_down: c,
                    mlp_down: e,
                },
                d[4..].to_vec(),
            ),
            _ => return None,
        })
    }

    /// Two bits a product, and [`ACT_PLANES_SET`].
    fn code(self) -> u16 {
        let f = |n: usize, at: u32| (n.clamp(1, MAX_PLANES) as u16 - 1) << at;
        ACT_PLANES_SET | f(self.dense, 0) | f(self.expert_in, 2) | f(self.expert_down, 4) | f(self.mlp_down, 6)
    }
}

/// Set in a thread's own [`ActPlanes::code`] ([`act_planes_scope`]).
const ACT_PLANES_SET: u16 = 0x8000;

thread_local! {
    /// This thread's [`ActPlanes`] over the process-wide ones (0: none set), see
    /// [`act_planes_scope`].
    // Already const; clippy (1.100) still flags it on Android's thread-local implementation.
    #[allow(clippy::missing_const_for_thread_local)]
    static ACT_PLANES_HERE: std::cell::Cell<u16> = const { std::cell::Cell::new(0) };
}

/// Restores the calling thread's previous planes when dropped ([`act_planes_scope`]).
#[must_use]
pub(crate) struct ActPlanesScope(u16);

impl Drop for ActPlanesScope {
    fn drop(&mut self) {
        ACT_PLANES_HERE.with(|c| c.set(self.0));
    }
}

/// Until the guard drops, the decode passes this thread runs (and the pool jobs it runs) round
/// their activations to these planes.
pub(crate) fn act_planes_scope(p: ActPlanes) -> ActPlanesScope {
    ActPlanesScope(ACT_PLANES_HERE.with(|c| c.replace(p.code())))
}

/// [`act_planes_scope`] of `p`, or of the planes the thread already has where those are more
/// (product by product): a model's own planes inside a caller's that asked for more, which
/// the model's must not take back (the device check's exact reference,
/// `crate::devcheck`, runs a model inside three planes).
pub(crate) fn act_planes_scope_at_least(p: ActPlanes) -> ActPlanesScope {
    let here = ACT_PLANES_HERE.with(|c| c.get());
    if here & ACT_PLANES_SET == 0 {
        return act_planes_scope(p);
    }
    let at = |shift: u32| 1 + ((here >> shift) & 3) as usize;
    act_planes_scope(ActPlanes {
        dense: p.dense.max(at(0)),
        expert_in: p.expert_in.max(at(2)),
        expert_down: p.expert_down.max(at(4)),
        mlp_down: p.mlp_down.max(at(6)),
    })
}

/// The calling thread's raw setting (for [`crate::kernels::ThreadSettings`]).
pub(crate) fn act_planes_here() -> u16 {
    ACT_PLANES_HERE.with(|c| c.get())
}

/// Sets what [`act_planes_here`] returned on another thread.
pub(crate) fn set_act_planes_here(v: u16) {
    ACT_PLANES_HERE.with(|c| c.set(v));
}

/// The process's planes over the environment's (0: none set), see [`set_act_planes`].
static ACT_PLANES_ALL: std::sync::atomic::AtomicU16 = std::sync::atomic::AtomicU16::new(0);

/// For benchmarks: the planes of every model that has none of its own, over
/// `OXINFER_ACT_PLANES` (`None`: the environment's again).
#[doc(hidden)]
pub fn set_act_planes(p: Option<ActPlanes>) {
    ACT_PLANES_ALL.store(p.map_or(0, ActPlanes::code), std::sync::atomic::Ordering::Relaxed);
}

/// The planes of the activations of a product `what` now: the thread's ([`act_planes_scope`]),
/// else `OXINFER_ACT_PLANES` ([`ActPlanes::parse`]; one plane by default).
pub(crate) fn act_planes(what: ActUse) -> usize {
    let here = ACT_PLANES_HERE.with(|c| c.get());
    let all = ACT_PLANES_ALL.load(std::sync::atomic::Ordering::Relaxed);
    let code = if here & ACT_PLANES_SET != 0 {
        here
    } else if all & ACT_PLANES_SET != 0 {
        all
    } else {
        static ENV: std::sync::OnceLock<u16> = std::sync::OnceLock::new();
        *ENV.get_or_init(|| {
            let p = std::env::var("OXINFER_ACT_PLANES").ok().and_then(|v| ActPlanes::parse(&v));
            p.map_or(ActPlanes::ONE, |p| p.0).code()
        })
    };
    1 + ((code >> (2 * what as u32)) & 3) as usize
}

/// Quantized activations `[t, n_in]`: int8 values and one scale per block.
#[allow(dead_code)]
#[non_exhaustive]
pub struct QAct {
    pub q: Vec<i8>,
    pub scales: Vec<f32>,
    /// Sum of the int8 values of each block (used by the Q4 kernel to fold the nibble offset).
    pub sums: Vec<i32>,
    /// Exact f32 sum of each block (for the per-group offsets of affine Q4 matrices).
    pub fsums: Vec<f32>,
    /// Exact f32 sum of each half block of 16 (for the per-16 mins of GGUF Q2_K weights).
    pub hsums: Vec<f32>,
    /// `-8` times each block's integer sum (the offset of centered nibbles, ready to start an
    /// integer dot product from: the interleaved Q4_0 and Q4_K kernels).
    pub neg8: Vec<i32>,
    /// `-32` times the integer sum of each half block of 16 (Q6_K's offset, likewise).
    pub neg32h: Vec<i32>,
    pub t: usize,
    pub n_in: usize,
    /// Whether the per-32 fields above hold these activations (else their contents are stale,
    /// and every consumer of these activations reads [`QAct::k`] instead).
    pub per32: bool,
    /// The same activations quantized per 256 for the K-quant decode kernels (see [`Q8K`]),
    /// when [`act_q8k`] is on and `n_in` is a multiple of 256.
    pub k: Option<Q8K>,
    /// The activations in `p` planes ([`ActPlanes`], `p` from 2), in the same forms: `p t`
    /// rows, row `p c` being row `c` here and each row after it the rounding residuals of the
    /// rows before, quantized as a row of their own. The decode drivers then run a token's rows
    /// as `p` tokens of the kernels (each weight block unpacked once) and add their products.
    pub(crate) planes: Option<Box<QAct>>,
    /// These rows in runs the multi-token kernels take ([`QAct::row_groups`]), made on first
    /// use.
    pub(crate) groups: std::sync::OnceLock<Vec<RowGroup>>,
    /// The per-32 form with the tokens side by side ([`LaneAct`]), made on first use.
    #[cfg(target_arch = "x86_64")]
    pub(crate) lanes: std::sync::OnceLock<LaneAct>,
}

/// Tokens a register of [`LaneAct`] holds.
#[cfg(target_arch = "x86_64")]
pub(crate) const LANES: usize = 8;

/// Quantized activations with up to [`LANES`] tokens side by side, for the x86-64 decode kernels
/// that compute a weight row's dot products with several tokens in the lanes of one register
/// (AVX-512 VNNI: `vpdpbusd` of four weights, broadcast, with those inputs of every token). The
/// tokens are cut in groups of at most [`LANES`], as even as possible.
#[cfg(target_arch = "x86_64")]
pub(crate) struct LaneAct {
    /// The tokens `c0..c1` of each group.
    pub groups: Vec<(usize, usize)>,
    /// Per group and 4 inputs, 32 bytes: lane `j` holds those inputs of token `c0 + j` plus 128
    /// (unsigned; lanes past the group hold 0).
    pub q: Vec<u8>,
    /// Per group and block of 32, lane `j` the scale of token `c0 + j`.
    pub s: Vec<f32>,
    /// Per group and half block of 16, lane `j` the f32 sum of token `c0 + j` ([`QAct::hsums`]).
    pub h: Vec<f32>,
}

#[cfg(target_arch = "x86_64")]
impl LaneAct {
    fn new(xa: &QAct) -> Self {
        assert!(xa.per32, "lane-interleaved activations of activations without the per-32 form");
        let (t, n) = (xa.t, xa.n_in);
        let bpr = n / QBLOCK;
        let ng = t.div_ceil(LANES).max(1);
        let groups: Vec<(usize, usize)> = (0..ng).map(|g| (g * t / ng, (g + 1) * t / ng)).collect();
        let mut q = vec![0u8; ng * n * LANES];
        let mut s = vec![0f32; ng * bpr * LANES];
        let mut h = vec![0f32; ng * 2 * bpr * LANES];
        for (gi, &(c0, c1)) in groups.iter().enumerate() {
            let qg = &mut q[gi * n * LANES..(gi + 1) * n * LANES];
            let sg = &mut s[gi * bpr * LANES..(gi + 1) * bpr * LANES];
            let hg = &mut h[gi * 2 * bpr * LANES..(gi + 1) * 2 * bpr * LANES];
            for (j, c) in (c0..c1).enumerate() {
                let src = &xa.q[c * n..(c + 1) * n];
                for (d, v) in qg.as_chunks_mut::<{ 4 * LANES }>().0.iter_mut().zip(src.as_chunks::<4>().0) {
                    let u = u32::from_ne_bytes([v[0] as u8, v[1] as u8, v[2] as u8, v[3] as u8]) ^ 0x8080_8080;
                    d[4 * j..4 * j + 4].copy_from_slice(&u.to_ne_bytes());
                }
                for (d, v) in sg.as_chunks_mut::<LANES>().0.iter_mut().zip(&xa.scales[c * bpr..(c + 1) * bpr]) {
                    d[j] = *v;
                }
                for (d, v) in hg
                    .as_chunks_mut::<LANES>()
                    .0
                    .iter_mut()
                    .zip(&xa.hsums[c * 2 * bpr..(c + 1) * 2 * bpr])
                {
                    d[j] = *v;
                }
            }
        }
        Self { groups, q, s, h }
    }
}

#[cfg(target_arch = "x86_64")]
impl QAct {
    /// These activations with the tokens side by side (made once; the matmul drivers make them
    /// before their parallel region, so that its jobs do not wait on each other for them).
    pub(crate) fn lanes(&self) -> &LaneAct {
        self.lanes.get_or_init(|| LaneAct::new(self))
    }
}

/// Values per block of [`Q8K`] activations (a K-quant super-block).
pub const QK8K: usize = 256;

/// Activations quantized per 256 values for the Q2_K, Q4_K and Q5_K decode kernels: llama.cpp's
/// Q8_K with integer scales per 32. One f32 scale `d = amax / (127 * 31)` per block of 256 and,
/// per 32 values, an integer `s` in 1..=31, `ceil(31 * amax32 / amax)`; the values are int8,
/// `v / (d * s)` rounded half away from zero. So a block of 32 has nearly the step its own scale
/// would give it (at most twice as coarse where `amax32` is near `amax / 31`), where llama.cpp's
/// one scale per 256 gives small values next to a large one coarse steps (in decoding, 4x the
/// KL divergence from float activations of scales per 32, against the same here); and the kernels
/// still add a whole super-block's products, scales, sub-scales and mins in integers (bounded:
/// Q5_K's worst case is 1.97e9) and convert to f32 once per super-block and row, where scales
/// per 32 in f32 take float work per 32 values.
pub struct Q8K {
    pub q: Vec<i8>,
    /// One scale per block of 256.
    pub d: Vec<f32>,
    /// The integer scale of each 32 values (1..=31).
    pub s: Vec<i32>,
    /// The sum of each 16 int8 values times their integer scale (the mins' term).
    pub bs: Vec<i32>,
}

/// The integer scales' largest value: 31 keeps a super-block's integer sum in i32 for every
/// format (see [`Q8K`]).
const Q8K_SUB: f32 = 31.0;

/// Rows of [`Q8K`] arrays to fill (whole blocks of 256).
pub(crate) struct KOut<'a> {
    pub q: &'a mut [i8],
    pub d: &'a mut [f32],
    pub s: &'a mut [i32],
    pub bs: &'a mut [i32],
}

impl Q8K {
    /// Empty arrays.
    fn new() -> Self {
        Self {
            q: Vec::new(),
            d: Vec::new(),
            s: Vec::new(),
            bs: Vec::new(),
        }
    }

    /// Sized for `n` values (their contents unspecified).
    fn resize(&mut self, n: usize) {
        self.q.resize(n, 0);
        self.d.resize(n / QK8K, 0.0);
        self.s.resize(n / 32, 0);
        self.bs.resize(n / 16, 0);
    }

    /// Values `e0..e0 + n` (whole blocks of 256) of the arrays at `p` (as `QActPtrs` keeps them).
    ///
    /// # Safety
    /// In bounds, and no other live `KOut` covers these blocks.
    unsafe fn out<'a>(p: (*mut i8, *mut f32, *mut i32, *mut i32), e0: usize, n: usize) -> KOut<'a> {
        use std::slice::from_raw_parts_mut as sl;
        unsafe {
            KOut {
                q: sl(p.0.add(e0), n),
                d: sl(p.1.add(e0 / QK8K), n / QK8K),
                s: sl(p.2.add(e0 / 32), n / 32),
                bs: sl(p.3.add(e0 / 16), n / 16),
            }
        }
    }
}

/// The explicit [`act_q8k`] setting: 0 none, 1 off, 2 on.
static Q8K_MODE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Sets whether the CPU decode kernels of Q2_K, Q4_K and Q5_K GGUF matrices (aarch64; Q4_K and
/// Q5_K on x86-64 with AVX2, the same integers and f32 operations) take their
/// activations in super-blocks of 256 ([`Q8K`]: integer sums over a super-block, faster) or with
/// an f32 scale per 32 (the earlier kernels). The results differ by the activations' rounding.
/// Process-wide, read as each matmul quantizes its input; None: the default (per 256, or per 32
/// with `OXINFER_Q8K=0`).
pub fn set_act_q8k(on: Option<bool>) {
    Q8K_MODE.store(
        match on {
            None => 0,
            Some(false) => 1,
            Some(true) => 2,
        },
        std::sync::atomic::Ordering::Relaxed,
    );
}

/// The setting in effect (see [`set_act_q8k`]).
pub fn act_q8k() -> bool {
    match Q8K_MODE.load(std::sync::atomic::Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => {
            static ENV: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            *ENV.get_or_init(|| !std::env::var("OXINFER_Q8K").is_ok_and(|v| matches!(v.trim(), "0" | "off" | "false" | "no")))
        }
    }
}

/// Whether activations of `n_in` values get their [`Q8K`] form now.
pub(crate) fn want_q8k(n_in: usize) -> bool {
    n_in.is_multiple_of(QK8K) && act_q8k()
}

/// The integer scale of a block of 32 with largest magnitude `a32` in a block of 256 with `amax`.
#[inline(always)]
fn q8k_sub(a32: f32, amax: f32) -> i32 {
    if amax > 0.0 {
        ((Q8K_SUB * a32 / amax).ceil() as i32).clamp(1, Q8K_SUB as i32)
    } else {
        1
    }
}

/// Quantizes one row (whole blocks of 256) to its [`Q8K`] form.
fn quantize_row_k(row: &[f32], o: KOut) {
    for (b, blk) in row.as_chunks::<QK8K>().0.iter().enumerate() {
        let qb = &mut o.q[b * QK8K..(b + 1) * QK8K];
        #[cfg(target_arch = "aarch64")]
        let amax = unsafe {
            use std::arch::aarch64::*;
            let p = blk.as_ptr();
            let mut a32 = [0f32; 8];
            for (j, a) in a32.iter_mut().enumerate() {
                let v: [float32x4_t; 8] = std::array::from_fn(|i| vabsq_f32(vld1q_f32(p.add(32 * j + 4 * i))));
                let m = vmaxnmq_f32(
                    vmaxnmq_f32(vmaxnmq_f32(v[0], v[1]), vmaxnmq_f32(v[2], v[3])),
                    vmaxnmq_f32(vmaxnmq_f32(v[4], v[5]), vmaxnmq_f32(v[6], v[7])),
                );
                *a = vmaxnmvq_f32(m);
            }
            let amax = a32.iter().fold(0f32, |m, &v| m.max(v));
            let base = if amax > 0.0 { 127.0 * Q8K_SUB / amax } else { 0.0 };
            for (j, &a) in a32.iter().enumerate() {
                let s = q8k_sub(a, amax);
                let inv = base / s as f32;
                o.s[8 * b + j] = s;
                for h in 0..2 {
                    let i = 2 * j + h;
                    let v: [int32x4_t; 4] = std::array::from_fn(|k| vcvtaq_s32_f32(vmulq_n_f32(vld1q_f32(p.add(16 * i + 4 * k)), inv)));
                    let sum = vaddvq_s32(vaddq_s32(vaddq_s32(v[0], v[1]), vaddq_s32(v[2], v[3])));
                    o.bs[16 * b + i] = sum * s;
                    let lo = vcombine_s16(vqmovn_s32(v[0]), vqmovn_s32(v[1]));
                    let hi = vcombine_s16(vqmovn_s32(v[2]), vqmovn_s32(v[3]));
                    vst1q_s8(qb.as_mut_ptr().add(16 * i), vcombine_s8(vqmovn_s16(lo), vqmovn_s16(hi)));
                }
            }
            amax
        };
        #[cfg(target_arch = "aarch64")]
        {
            o.d[b] = amax / (127.0 * Q8K_SUB);
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            let (s, bs) = (&mut o.s[8 * b..8 * b + 8], &mut o.bs[16 * b..16 * b + 16]);
            #[cfg(target_arch = "x86_64")]
            if crate::kernels::simd::avx2() {
                // SAFETY: AVX2 was detected; the slices hold one block.
                o.d[b] = unsafe {
                    if crate::kernels::simd::avx512() {
                        x86::block_k_avx512(blk, qb, s, bs)
                    } else {
                        x86::block_k_avx2(blk, qb, s, bs)
                    }
                };
                continue;
            }
            o.d[b] = quantize_block_k(blk, qb, s, bs);
        }
    }
}

/// One block of 256 of [`quantize_row_k`] (its values `q`, integer scales `s` and scaled sums
/// `bs`); returns the block's scale `d`.
#[cfg(not(target_arch = "aarch64"))]
fn quantize_block_k(blk: &[f32], q: &mut [i8], s: &mut [i32], bs: &mut [i32]) -> f32 {
    let mut a32 = [0f32; 8];
    for (a, c) in a32.iter_mut().zip(blk.as_chunks::<32>().0) {
        *a = c.iter().fold(0f32, |m, v| m.max(v.abs()));
    }
    let amax = a32.iter().fold(0f32, |m, &v| m.max(v));
    let base = if amax > 0.0 { 127.0 * Q8K_SUB / amax } else { 0.0 };
    for (i, (o16, v16)) in q.as_chunks_mut::<16>().0.iter_mut().zip(blk.as_chunks::<16>().0).enumerate() {
        let sj = q8k_sub(a32[i / 2], amax);
        let inv = base / sj as f32;
        s[i / 2] = sj;
        let mut sum = 0i32;
        for (q, &v) in o16.iter_mut().zip(v16) {
            *q = round_quant(v * inv) as i8;
            sum += *q as i32;
        }
        bs[i] = sum * sj;
    }
    amax / (127.0 * Q8K_SUB)
}

/// One block of 32: int8 values (`v * 127 / amax`, rounded half away from zero), returning
/// `amax` and the integer sums of the two halves of 16.
#[inline(always)]
fn quantize_block(blk: &[f32], q: &mut [i8]) -> (f32, [i32; 2]) {
    #[cfg(target_arch = "x86_64")]
    if crate::kernels::simd::avx2() {
        // SAFETY: feature check above, one block of 32 entries.
        return unsafe { x86::activation(blk, q) };
    }
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        let p = blk.as_ptr();
        let v: [float32x4_t; 8] = std::array::from_fn(|i| vld1q_f32(p.add(4 * i)));
        let mut m = vdupq_n_f32(0.0);
        for x in v {
            m = vmaxnmq_f32(m, vabsq_f32(x));
        }
        let amax = vmaxnmvq_f32(m);
        let inv = if amax > 0.0 { 127.0 / amax } else { 0.0 };
        let mut s = [vdupq_n_s32(0); 2];
        for h in 0..4 {
            let (a, b) = (
                vcvtaq_s32_f32(vmulq_n_f32(v[2 * h], inv)),
                vcvtaq_s32_f32(vmulq_n_f32(v[2 * h + 1], inv)),
            );
            s[h / 2] = vaddq_s32(s[h / 2], vaddq_s32(a, b));
            let n = vqmovn_s16(vcombine_s16(vqmovn_s32(a), vqmovn_s32(b)));
            vst1_s8(q.as_mut_ptr().add(8 * h), n);
        }
        (amax, [vaddvq_s32(s[0]), vaddvq_s32(s[1])])
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let amax = blk.iter().fold(0f32, |m, v| m.max(v.abs()));
        let inv = if amax > 0.0 { 127.0 / amax } else { 0.0 };
        let mut s = [0i32; 2];
        for (i, (o, &v)) in q.iter_mut().zip(blk).enumerate() {
            *o = round_quant(v * inv) as i8;
            s[i / 16] += *o as i32;
        }
        (amax, s)
    }
}

/// A row's slices of a `QAct`.
struct RowOut<'a> {
    q: &'a mut [i8],
    scales: &'a mut [f32],
    sums: &'a mut [i32],
    fsums: &'a mut [f32],
    hsums: &'a mut [f32],
    neg8: &'a mut [i32],
    neg32h: &'a mut [i32],
}

/// Quantizes one row of `x` (`n_in = q.len()` values) into its slices of a `QAct`.
fn quantize_row(row: &[f32], o: RowOut) {
    #[cfg(target_arch = "x86_64")]
    if crate::kernels::simd::avx2() {
        // SAFETY: feature check above and one row of whole blocks.
        return unsafe { x86::quantize_row(row, o) };
    }
    let RowOut {
        q,
        scales,
        sums,
        fsums,
        hsums,
        neg8,
        neg32h,
    } = o;
    let nb = row.len() / QBLOCK;
    for b in 0..nb {
        let (amax, [s0, s1]) = quantize_block(&row[b * QBLOCK..(b + 1) * QBLOCK], &mut q[b * QBLOCK..(b + 1) * QBLOCK]);
        scales[b] = amax / 127.0;
        sums[b] = s0 + s1;
        neg8[b] = -8 * (s0 + s1);
        neg32h[2 * b] = -32 * s0;
        neg32h[2 * b + 1] = -32 * s1;
    }
    // The exact sums, each a sequential left-to-right sum (`Iterator::sum`'s order, from -0.0):
    // on NEON four blocks at a time, one per lane (the sums of a block are serial chains, the
    // blocks independent).
    #[allow(unused_mut)]
    let mut b0 = 0;
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        while b0 + 4 <= nb {
            let p = row.as_ptr().add(b0 * QBLOCK);
            let (mut h0, mut h1) = (vdupq_n_f32(-0.0), vdupq_n_f32(-0.0));
            let mut second = [vdupq_n_f32(0.0); 16];
            for i in (0..16).step_by(4) {
                // Elements i..i+4 of the four blocks, transposed: lane k of `c[j]` is element
                // i + j of block k (and `d` the same 16 further on).
                let ld = |o: usize| -> [float32x4_t; 4] {
                    let r: [float32x4_t; 4] = std::array::from_fn(|k| vld1q_f32(p.add(k * QBLOCK + o)));
                    let (t0, t1) = (vtrn1q_f32(r[0], r[1]), vtrn2q_f32(r[0], r[1]));
                    let (t2, t3) = (vtrn1q_f32(r[2], r[3]), vtrn2q_f32(r[2], r[3]));
                    let (a0, a1) = (vreinterpretq_f64_f32(t0), vreinterpretq_f64_f32(t1));
                    let (a2, a3) = (vreinterpretq_f64_f32(t2), vreinterpretq_f64_f32(t3));
                    [
                        vreinterpretq_f32_f64(vtrn1q_f64(a0, a2)),
                        vreinterpretq_f32_f64(vtrn1q_f64(a1, a3)),
                        vreinterpretq_f32_f64(vtrn2q_f64(a0, a2)),
                        vreinterpretq_f32_f64(vtrn2q_f64(a1, a3)),
                    ]
                };
                let (c, d) = (ld(i), ld(16 + i));
                for j in 0..4 {
                    h0 = vaddq_f32(h0, c[j]);
                    h1 = vaddq_f32(h1, d[j]);
                    second[i + j] = d[j];
                }
            }
            // The whole block's sum continues the first half's chain.
            let mut f = h0;
            for v in second {
                f = vaddq_f32(f, v);
            }
            let (mut a0, mut a1, mut af) = ([0f32; 4], [0f32; 4], [0f32; 4]);
            vst1q_f32(a0.as_mut_ptr(), h0);
            vst1q_f32(a1.as_mut_ptr(), h1);
            vst1q_f32(af.as_mut_ptr(), f);
            for k in 0..4 {
                hsums[2 * (b0 + k)] = a0[k];
                hsums[2 * (b0 + k) + 1] = a1[k];
                fsums[b0 + k] = af[k];
            }
            b0 += 4;
        }
    }
    for b in b0..nb {
        let blk = &row[b * QBLOCK..(b + 1) * QBLOCK];
        let (h0, h1): (f32, f32) = (blk[..16].iter().sum(), blk[16..].iter().sum());
        hsums[2 * b] = h0;
        hsums[2 * b + 1] = h1;
        fsums[b] = blk.iter().sum();
    }
}

/// Raw pointers to every array of a [`QAct`], for filling disjoint blocks from several threads.
struct QActPtrs {
    q: SendPtr<i8>,
    scales: SendPtr<f32>,
    sums: SendPtr<i32>,
    fsums: SendPtr<f32>,
    hsums: SendPtr<f32>,
    neg8: SendPtr<i32>,
    neg32h: SendPtr<i32>,
    /// The [`Q8K`] arrays (null without them).
    k: SendPtr<i8>,
    kd: SendPtr<f32>,
    ks: SendPtr<i32>,
    kbs: SendPtr<i32>,
}

impl QActPtrs {
    fn new(xa: &mut QAct) -> Self {
        let null = std::ptr::null_mut();
        let (k, kd, ks, kbs) = match xa.k.as_mut() {
            Some(k) => (k.q.as_mut_ptr(), k.d.as_mut_ptr(), k.s.as_mut_ptr(), k.bs.as_mut_ptr()),
            None => (std::ptr::null_mut(), std::ptr::null_mut(), null, null),
        };
        Self {
            q: SendPtr(xa.q.as_mut_ptr()),
            scales: SendPtr(xa.scales.as_mut_ptr()),
            sums: SendPtr(xa.sums.as_mut_ptr()),
            fsums: SendPtr(xa.fsums.as_mut_ptr()),
            hsums: SendPtr(xa.hsums.as_mut_ptr()),
            neg8: SendPtr(xa.neg8.as_mut_ptr()),
            neg32h: SendPtr(xa.neg32h.as_mut_ptr()),
            k: SendPtr(k),
            kd: SendPtr(kd),
            ks: SendPtr(ks),
            kbs: SendPtr(kbs),
        }
    }

    /// The slices of blocks `b0..b0 + nb` (counted over all rows).
    ///
    /// # Safety
    /// In bounds, and no other live `RowOut` covers these blocks.
    #[allow(clippy::mut_from_ref)]
    unsafe fn out(&self, b0: usize, nb: usize) -> RowOut<'_> {
        use std::slice::from_raw_parts_mut as sl;
        unsafe {
            RowOut {
                q: sl(self.q.get().add(b0 * QBLOCK), nb * QBLOCK),
                scales: sl(self.scales.get().add(b0), nb),
                sums: sl(self.sums.get().add(b0), nb),
                fsums: sl(self.fsums.get().add(b0), nb),
                hsums: sl(self.hsums.get().add(2 * b0), 2 * nb),
                neg8: sl(self.neg8.get().add(b0), nb),
                neg32h: sl(self.neg32h.get().add(2 * b0), 2 * nb),
            }
        }
    }

    /// The per-32 form of the `np` planes in `w` of the blocks `b0..` here (counted over all
    /// rows), whose values `src` were quantized: plane `p`'s blocks are `bw + p * step..`
    /// there. The first is a copy of these blocks; each further one the residuals
    /// `src - scale * q` of the planes before it, quantized as blocks of their own. The
    /// residuals' float sums are zero: the first plane's already are the exact sums of the
    /// values.
    ///
    /// # Safety
    /// All in bounds, these blocks written, and no other call covers them.
    unsafe fn planes(&self, w: &QActPtrs, np: usize, b0: usize, bw: usize, step: usize, src: &[f32]) {
        let nb = src.len() / QBLOCK;
        // SAFETY: the caller's contract.
        unsafe {
            let (h, o) = (self.out(b0, nb), w.out(bw, nb));
            o.q.copy_from_slice(h.q);
            o.scales.copy_from_slice(h.scales);
            o.sums.copy_from_slice(h.sums);
            o.fsums.copy_from_slice(h.fsums);
            o.hsums.copy_from_slice(h.hsums);
            o.neg8.copy_from_slice(h.neg8);
            o.neg32h.copy_from_slice(h.neg32h);
            for (i, blk) in src.as_chunks::<QBLOCK>().0.iter().enumerate() {
                let mut r = *blk;
                let (mut s, mut q) = (h.scales[i], &h.q[i * QBLOCK..(i + 1) * QBLOCK]);
                for p in 1..np {
                    for (r, &q) in r.iter_mut().zip(q) {
                        *r -= s * q as f32;
                    }
                    let o = w.out(bw + p * step + i, 1);
                    let (amax, [s0, s1]) = quantize_block(&r, o.q);
                    o.scales[0] = amax / 127.0;
                    o.sums[0] = s0 + s1;
                    o.neg8[0] = -8 * (s0 + s1);
                    o.neg32h[0] = -32 * s0;
                    o.neg32h[1] = -32 * s1;
                    o.fsums[0] = 0.0;
                    o.hsums[0] = 0.0;
                    o.hsums[1] = 0.0;
                    (s, q) = (o.scales[0], std::slice::from_raw_parts(o.q.as_ptr(), QBLOCK));
                }
            }
        }
    }

    /// The [`Q8K`] form of the `np` planes in `w` of the values `e0..e0 + src.len()` here (whole
    /// blocks of 256): plane `p`'s values are `ew + p * step..` there. A copy, then the
    /// residuals of the per-256 values, plane after plane.
    ///
    /// # Safety
    /// As [`QActPtrs::fill_k`] for each, with these blocks written.
    unsafe fn planes_k(&self, w: &QActPtrs, np: usize, e0: usize, ew: usize, step: usize, src: &[f32]) {
        let n = src.len();
        // SAFETY: the caller's contract.
        unsafe {
            let wp = (w.k.get(), w.kd.get(), w.ks.get(), w.kbs.get());
            let h = Q8K::out((self.k.get(), self.kd.get(), self.ks.get(), self.kbs.get()), e0, n);
            let o = Q8K::out(wp, ew, n);
            o.q.copy_from_slice(h.q);
            o.d.copy_from_slice(h.d);
            o.s.copy_from_slice(h.s);
            o.bs.copy_from_slice(h.bs);
            for (i, blk) in src.as_chunks::<QK8K>().0.iter().enumerate() {
                let mut r = *blk;
                let (mut d, mut ss, mut q) = (h.d[i], &h.s[8 * i..8 * i + 8], &h.q[i * QK8K..(i + 1) * QK8K]);
                for p in 1..np {
                    // A sub-block shares its scale. Keep that multiply
                    // outside the vectorizable residual loop.
                    for ((r, q), &s) in r.as_chunks_mut::<QBLOCK>().0.iter_mut().zip(q.as_chunks::<QBLOCK>().0).zip(ss) {
                        let scale = d * s as f32;
                        for (v, &a) in r.iter_mut().zip(q) {
                            *v -= scale * a as f32;
                        }
                    }
                    let at = ew + p * step + i * QK8K;
                    w.fill_k(at, &r);
                    let o = Q8K::out(wp, at, QK8K);
                    (d, ss, q) = (
                        o.d[0],
                        std::slice::from_raw_parts(o.s.as_ptr(), 8),
                        std::slice::from_raw_parts(o.q.as_ptr(), QK8K),
                    );
                }
            }
        }
    }

    /// The [`Q8K`] form of `src`, values `e0..e0 + src.len()` counted over all rows (whole blocks
    /// of 256).
    ///
    /// # Safety
    /// The activations have that form, in bounds, and no other call at the same time covers
    /// these blocks.
    unsafe fn fill_k(&self, e0: usize, src: &[f32]) {
        debug_assert!(!self.k.get().is_null() && e0.is_multiple_of(QK8K) && src.len().is_multiple_of(QK8K));
        let p = (self.k.get(), self.kd.get(), self.ks.get(), self.kbs.get());
        unsafe { quantize_row_k(src, Q8K::out(p, e0, src.len())) }
    }
}

impl QAct {
    /// Take the backing arrays for a decode input. Their lengths and contents
    /// are unspecified until the caller resizes them or gathers rows into them.
    fn buffers(t: usize, n_in: usize, k: bool) -> Self {
        assert!(n_in.is_multiple_of(QBLOCK));
        assert!(!k || n_in.is_multiple_of(QK8K));
        let reused = act_bucket(t * n_in).and_then(|b| QACT_FREE.with(|f| f.borrow_mut().take(b)));
        let mut v = reused.unwrap_or_else(|| QAct {
            q: Vec::new(),
            scales: Vec::new(),
            sums: Vec::new(),
            fsums: Vec::new(),
            hsums: Vec::new(),
            neg8: Vec::new(),
            neg32h: Vec::new(),
            t,
            n_in,
            per32: true,
            k: None,
            planes: None,
            groups: std::sync::OnceLock::new(),
            #[cfg(target_arch = "x86_64")]
            lanes: std::sync::OnceLock::new(),
        });
        v.t = t;
        v.n_in = n_in;
        if k {
            v.k.get_or_insert_with(Q8K::new);
        } else {
            v.k = None;
        }
        v
    }

    /// `t` rows of `n_in` for a caller that writes every block. Recycled
    /// arrays keep their earlier contents. New elements start at zero.
    pub(crate) fn zeroed(t: usize, n_in: usize, k: bool) -> Self {
        let mut v = Self::buffers(t, n_in, k);
        let n = t * n_in;
        let nb = n / QBLOCK;
        v.q.resize(n, 0);
        v.scales.resize(nb, 0.0);
        v.sums.resize(nb, 0);
        v.fsums.resize(nb, 0.0);
        v.hsums.resize(2 * nb, 0.0);
        v.neg8.resize(nb, 0);
        v.neg32h.resize(2 * nb, 0);
        if let Some(k) = &mut v.k {
            k.resize(n);
        }
        v
    }
}

/// A decode layer can need dozens of narrow expert rows at once.
/// Size classes keep those rows from consuming the wider inputs' buffers.
/// Limit the cache to the same 512k values per thread as eight sets of 64k.
const QACT_MAX: usize = 1 << 16;
const QACT_MIN: usize = 512;
const QACT_CLASSES: usize = (QACT_MAX / QACT_MIN).ilog2() as usize + 1;

fn act_bucket(n: usize) -> Option<usize> {
    (1..=QACT_MAX)
        .contains(&n)
        .then(|| (n.div_ceil(QACT_MIN).next_power_of_two()).ilog2() as usize)
}

struct ActCache {
    free: [Vec<QAct>; QACT_CLASSES],
    used: usize,
}

impl ActCache {
    fn take(&mut self, b: usize) -> Option<QAct> {
        let q = self.free[b].pop()?;
        self.used -= QACT_MIN << b;
        Some(q)
    }

    /// Each class has room for 64k values. The wider classes can borrow
    /// spare space for up to eight sets, keeping a burst of large gathers
    /// from repeatedly releasing the allocator's pages.
    fn reserve(&mut self, b: usize) -> Option<&mut Vec<QAct>> {
        let n = QACT_MIN << b;
        let len = self.free[b].len();
        if len >= (QACT_MAX / n).max(8) {
            return None;
        }
        while self.used + n > QACT_MAX * QACT_CLASSES {
            if len >= QACT_MAX / n {
                return None;
            }
            let i = (0..QACT_CLASSES).rfind(|&i| self.free[i].len() > QACT_MAX / (QACT_MIN << i))?;
            // The cache is borrowed, so this set's drop cannot put it back.
            drop(self.take(i));
        }
        self.used += n;
        Some(&mut self.free[b])
    }
}

thread_local! {
    // Already const; clippy (1.100) still flags it on Android's thread-local implementation.
    #[allow(clippy::missing_const_for_thread_local)]
    static QACT_FREE: std::cell::RefCell<ActCache> = const { std::cell::RefCell::new(ActCache {
        free: [const { Vec::new() }; QACT_CLASSES],
        used: 0,
    }) };
}

impl Drop for QAct {
    fn drop(&mut self) {
        let Some(b) = act_bucket(self.q.capacity()) else { return };
        if self.q.is_empty() {
            return;
        }
        // Nothing is kept while the thread's storage is being torn down.
        let _ = QACT_FREE.try_with(|f| {
            let Ok(mut f) = f.try_borrow_mut() else { return };
            let Some(free) = f.reserve(b) else { return };
            free.push(QAct {
                q: std::mem::take(&mut self.q),
                scales: std::mem::take(&mut self.scales),
                sums: std::mem::take(&mut self.sums),
                fsums: std::mem::take(&mut self.fsums),
                hsums: std::mem::take(&mut self.hsums),
                neg8: std::mem::take(&mut self.neg8),
                neg32h: std::mem::take(&mut self.neg32h),
                t: 0,
                n_in: 0,
                per32: true,
                k: self.k.take(),
                planes: None,
                groups: std::sync::OnceLock::new(),
                #[cfg(target_arch = "x86_64")]
                lanes: std::sync::OnceLock::new(),
            });
        });
    }
}

/// A [`QAct`] of `t` rows of `n_in` filled block by block from several threads at once
/// ([`QActFill::fill`], and [`QActFill::fill_k`] for the [`Q8K`] form when it is on): each block
/// gets exactly what [`quantize_act`] gives it, so filling every block of every row makes the
/// same activations.
pub(crate) struct QActFill {
    xa: QAct,
    p: QActPtrs,
    /// The arrays of the planes (`xa.planes`) and their number, when the activations have
    /// several.
    planes: Option<(QActPtrs, usize)>,
}

impl QActFill {
    /// For `t` rows of `n_in`, in `np` planes ([`QAct::planes`] from 2).
    pub(crate) fn new(t: usize, n_in: usize, np: usize) -> Self {
        Self::with_forms(t, n_in, np, true, want_q8k(n_in))
    }

    /// Fill only the form a single decode matrix reads, as in `decode_act`.
    pub(crate) fn for_matrix(t: usize, n_in: usize, np: usize, q8k: bool) -> Self {
        let k = q8k && want_q8k(n_in);
        Self::with_forms(t, n_in, np, !k, k)
    }

    fn with_forms(t: usize, n_in: usize, np: usize, per32: bool, k: bool) -> Self {
        let mut xa = QAct::zeroed(t, n_in, k);
        xa.per32 = per32;
        let planes = (np > 1).then(|| {
            let mut w = Box::new(QAct::zeroed(np * t, n_in, k));
            w.per32 = per32;
            let p = QActPtrs::new(&mut w);
            xa.planes = Some(w);
            (p, np)
        });
        Self {
            p: QActPtrs::new(&mut xa),
            xa,
            planes,
        }
    }

    /// Whether the activations get their [`Q8K`] form too ([`QActFill::fill_k`]).
    pub(crate) fn has_k(&self) -> bool {
        self.xa.k.is_some()
    }

    /// The [`Q8K`] form of `src`, elements `e0..e0 + src.len()` of row `ti` (whole blocks of 256;
    /// see [`QActFill::has_k`]).
    ///
    /// # Safety
    /// Calls running at the same time cover disjoint blocks.
    pub(crate) unsafe fn fill_k(&self, ti: usize, e0: usize, src: &[f32]) {
        let n_in = self.xa.n_in;
        assert!(self.has_k() && ti < self.xa.t && e0.is_multiple_of(QK8K) && src.len().is_multiple_of(QK8K) && e0 + src.len() <= n_in);
        // SAFETY: in bounds (checked above); disjoint from other calls' blocks (the caller's
        // contract).
        unsafe {
            self.p.fill_k(ti * n_in + e0, src);
            if let Some((w, np)) = &self.planes {
                self.p.planes_k(w, *np, ti * n_in + e0, np * ti * n_in + e0, n_in, src);
            }
        }
    }

    /// Quantizes `src`, elements `e0..e0 + src.len()` of row `ti` (whole blocks of 32), in the
    /// per-32 form if requested ([`QActFill::fill_k`] makes the other).
    ///
    /// # Safety
    /// Calls running at the same time cover disjoint blocks.
    pub(crate) unsafe fn fill(&self, ti: usize, e0: usize, src: &[f32]) {
        let n_in = self.xa.n_in;
        if !self.xa.per32 {
            return;
        }
        assert!(ti < self.xa.t && e0.is_multiple_of(QBLOCK) && src.len().is_multiple_of(QBLOCK) && e0 + src.len() <= n_in);
        let (b0, nb) = ((ti * n_in + e0) / QBLOCK, src.len() / QBLOCK);
        // SAFETY: in bounds (checked above); disjoint from other calls' blocks (the caller's
        // contract).
        unsafe {
            quantize_row(src, self.p.out(b0, nb));
            if let Some((w, np)) = &self.planes {
                let bpr = n_in / QBLOCK;
                self.p.planes(w, *np, b0, b0 + (np - 1) * ti * bpr, bpr, src);
            }
        }
    }

    /// The activations (every block filled).
    pub(crate) fn finish(self) -> QAct {
        self.xa
    }
}

/// Quantizes `t` rows of `n_in` activations for the decode kernels: per 32, and per 256 as well
/// ([`QAct::k`]) when [`act_q8k`] is on and `n_in` is a multiple of 256.
pub fn quantize_act(x: &[f32], t: usize, n_in: usize) -> QAct {
    quantize_act_with(x, t, n_in, true, want_q8k(n_in))
}

/// [`quantize_act`] in `np` planes ([`QAct::planes`] from 2).
pub(crate) fn quantize_act_n(x: &[f32], t: usize, n_in: usize, np: usize) -> QAct {
    quantize_act_planes(x, t, n_in, true, want_q8k(n_in), np)
}

/// [`quantize_act`] with the per-32 form only if `per32` (else its arrays are left as they were:
/// [`QAct::per32`] off) and the [`Q8K`] form only if `k` (`n_in` a multiple of 256). Each row's
/// values in a form are the same whichever forms are made.
pub(crate) fn quantize_act_with(x: &[f32], t: usize, n_in: usize, per32: bool, k: bool) -> QAct {
    quantize_act_planes(x, t, n_in, per32, k, 1)
}

/// Quantize just the forms read by a batch of projections sharing this
/// input. A mixed batch needs both. The caller supplies each matrix's
/// Q8_K capability, the same choice as a single decode projection.
pub(crate) fn quantize_for(x: &[f32], t: usize, n_in: usize, np: usize, q8k: impl Iterator<Item = bool>) -> QAct {
    let (mut k, mut per32) = (false, false);
    if want_q8k(n_in) {
        for reads_k in q8k {
            k |= reads_k;
            per32 |= !reads_k;
            if k && per32 {
                break;
            }
        }
    }
    quantize_act_planes(x, t, n_in, !k || per32, k, np)
}

/// [`quantize_act_with`] in `np` planes ([`QAct::planes`] from 2, in the same forms).
pub(crate) fn quantize_act_planes(x: &[f32], t: usize, n_in: usize, per32: bool, k: bool, np: usize) -> QAct {
    assert_eq!(x.len(), t * n_in);
    assert!(per32 || k, "activations quantized in no form");
    let mut xa = QAct::zeroed(t, n_in, k);
    xa.per32 = per32;
    let mut planes = (np > 1).then(|| {
        let mut w = Box::new(QAct::zeroed(np * t, n_in, k));
        w.per32 = per32;
        w
    });
    let wp = planes.as_mut().map(|w| QActPtrs::new(w));
    let bpr = n_in / QBLOCK;
    let p = QActPtrs::new(&mut xa);
    // SAFETY: each call takes its own row.
    let row = |ti: usize| unsafe {
        let xr = &x[ti * n_in..(ti + 1) * n_in];
        if per32 {
            quantize_row(xr, p.out(ti * bpr, bpr));
            if let Some(wp) = &wp {
                p.planes(wp, np, ti * bpr, np * ti * bpr, bpr, xr);
            }
        }
        if k {
            p.fill_k(ti * n_in, xr);
            if let Some(wp) = &wp {
                p.planes_k(wp, np, ti * n_in, np * ti * n_in, n_in, xr);
            }
        }
    };
    if t == 1 {
        row(0);
    } else {
        // Rows in parallel (several tokens: speculative verification, prefill).
        crate::pool::run(t, &row);
    }
    xa.planes = planes;
    xa
}

/// Activation rows gathered for a matmul. Down projections and column tiles
/// take consecutive rows. Up projections can select arbitrary input tokens.
enum ActRows<'a> {
    Range(std::ops::Range<usize>),
    Indices(&'a [usize]),
}

impl ActRows<'_> {
    fn len(&self) -> usize {
        match self {
            Self::Range(r) => r.len(),
            Self::Indices(ids) => ids.len(),
        }
    }

    fn copy<T: Copy>(&self, v: &[T], per: usize, out: &mut Vec<T>) {
        out.clear();
        match self {
            Self::Range(r) => out.extend_from_slice(&v[r.start * per..r.end * per]),
            Self::Indices(ids) => {
                out.reserve(ids.len() * per);
                for &i in *ids {
                    out.extend_from_slice(&v[i * per..(i + 1) * per]);
                }
            }
        }
    }
}

impl QAct {
    /// What the decode kernels read: the planes when the activations have several
    /// ([`QAct::planes`]: as many times the rows), else these.
    pub(crate) fn kern(&self) -> &QAct {
        self.planes.as_deref().unwrap_or(self)
    }

    /// Rows `rows` (in that order) as their own `QAct`: the same values as quantizing those rows
    /// of the input alone, since every row is quantized on its own.
    pub fn gather(&self, rows: &[usize]) -> QAct {
        if let Some(&start) = rows.first()
            && rows.iter().enumerate().all(|(i, &r)| r == start + i)
        {
            return self.gather_range(start..start + rows.len());
        }
        self.gather_rows(&ActRows::Indices(rows), 1)
    }

    /// A contiguous range of rows, without building a list of row numbers.
    pub(crate) fn gather_range(&self, rows: std::ops::Range<usize>) -> QAct {
        self.gather_rows(&ActRows::Range(rows), 1)
    }

    /// One selection copies `stride` physical rows per token, so a token's
    /// activation planes can also be copied as a single range.
    fn gather_rows(&self, rows: &ActRows, stride: usize) -> QAct {
        let n = self.n_in * stride;
        let bpr = n / QBLOCK;
        // Keep the unused per-32 arrays sized for callers that take
        // their pointers. On the common path all arrays are filled below.
        let make = if self.per32 { Self::buffers } else { Self::zeroed };
        let mut out = make(rows.len() * stride, self.n_in, self.k.is_some());
        out.per32 = self.per32;
        if self.per32 {
            rows.copy(&self.q, n, &mut out.q);
            rows.copy(&self.scales, bpr, &mut out.scales);
            rows.copy(&self.sums, bpr, &mut out.sums);
            rows.copy(&self.fsums, bpr, &mut out.fsums);
            rows.copy(&self.hsums, 2 * bpr, &mut out.hsums);
            rows.copy(&self.neg8, bpr, &mut out.neg8);
            rows.copy(&self.neg32h, 2 * bpr, &mut out.neg32h);
        }
        if let (Some(k), Some(o)) = (&self.k, &mut out.k) {
            rows.copy(&k.q, n, &mut o.q);
            rows.copy(&k.d, n / QK8K, &mut o.d);
            rows.copy(&k.s, n / 32, &mut o.s);
            rows.copy(&k.bs, n / 16, &mut o.bs);
        }
        out.planes = self.planes.as_ref().map(|w| {
            let p = w.t / self.t.max(1);
            Box::new(w.gather_rows(rows, stride * p))
        });
        out
    }
}

/// Rows `c0..c0 + xa.t` of a [`QAct`] as activations of their own ([`QAct::row_groups`]).
pub(crate) struct RowGroup {
    pub c0: usize,
    pub xa: QAct,
    /// The group's pairs (the SMMLA kernels'), made on first use.
    pub pairs: std::sync::OnceLock<PairAct>,
}

impl QAct {
    /// These rows, `per` of them a token (its planes), in as few and as even runs of whole
    /// tokens as have `max` rows at most each: more rows than the multi-token kernels take at
    /// once go through them a run at a time. Made once (every call must pass the same `per`
    /// and `max`).
    pub(crate) fn row_groups(&self, per: usize, max: usize) -> &[RowGroup] {
        self.groups.get_or_init(|| {
            let tokens = self.t / per;
            let n = tokens.div_ceil((max / per).max(1));
            (0..n)
                .map(|g| {
                    let (a, b) = (per * (g * tokens / n), per * ((g + 1) * tokens / n));
                    RowGroup {
                        c0: a,
                        xa: self.gather_range(a..b),
                        pairs: std::sync::OnceLock::new(),
                    }
                })
                .collect()
        })
    }
}

/// Quantized activations interleaved per token pair for 2x2 int8 matrix-multiply instructions
/// (SMMLA): pair `p` holds tokens `2p` and `2p + 1` (an odd count repeats the last token).
/// `q`: per 8 values, 8 of the first token then 8 of the second (`2 * n_in` bytes per pair);
/// `s` (per block of 32) and `h` (per half block) as `[first, second, first, second]`.
pub struct PairAct {
    pub q: Vec<i8>,
    pub s: Vec<f32>,
    pub h: Vec<f32>,
}

impl PairAct {
    pub fn new(xa: &QAct) -> Self {
        assert!(xa.per32, "pair-interleaved activations of activations without the per-32 form");
        let (t, n) = (xa.t, xa.n_in);
        let bpr = n / QBLOCK;
        let np = t.div_ceil(2);
        let mut q = vec![0i8; np * 2 * n];
        let mut s = vec![0f32; np * bpr * 4];
        let mut h = vec![0f32; np * bpr * 8];
        for p in 0..np {
            let (t0, t1) = (2 * p, (2 * p + 1).min(t - 1));
            let qp = &mut q[p * 2 * n..(p + 1) * 2 * n];
            for (k, d) in qp.as_chunks_mut::<16>().0.iter_mut().enumerate() {
                d[..8].copy_from_slice(&xa.q[t0 * n + 8 * k..t0 * n + 8 * k + 8]);
                d[8..].copy_from_slice(&xa.q[t1 * n + 8 * k..t1 * n + 8 * k + 8]);
            }
            fn quad<T: Copy>(dst: &mut [T], src: &[T], per: usize, t0: usize, t1: usize) {
                for (b, d) in dst.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                    let (a, c) = (src[t0 * per + b], src[t1 * per + b]);
                    *d = [a, c, a, c];
                }
            }
            quad(&mut s[p * bpr * 4..(p + 1) * bpr * 4], &xa.scales, bpr, t0, t1);
            quad(&mut h[p * bpr * 8..(p + 1) * bpr * 8], &xa.hsums, 2 * bpr, t0, t1);
        }
        Self { q, s, h }
    }
}

/// Dequantizes rows `r0..r1` of `m` into `out` (f32, row-major, `(r1-r0) * n_in`).
pub fn dequantize_rows(m: &QMatrix, r0: usize, r1: usize, out: &mut [f32]) {
    dequantize_block(m, r0, r1, 0, m.n_in, out)
}

/// Columns `k0..k1` (multiples of [`QBLOCK`]) of rows `r0..r1` of `m` into `out` (f32,
/// row-major, `(r1-r0) * (k1-k0)`): the values [`dequantize_rows`] gives there.
pub fn dequantize_block(m: &QMatrix, r0: usize, r1: usize, k0: usize, k1: usize, out: &mut [f32]) {
    debug_assert!(k0.is_multiple_of(QBLOCK) && k1.is_multiple_of(QBLOCK) && k1 <= m.n_in);
    #[cfg(target_arch = "x86_64")]
    if crate::kernels::simd::avx2() {
        // SAFETY: AVX2 checked. All rows are sliced in q8_rows.
        return unsafe { x86::dequant_q8(m, r0, r1, k0, k1, out) };
    }
    q8_rows(m, r0, r1, k0, k1, out);
}

// Give the compiler full blocks for widening, including on non-x86 hosts.
#[inline(always)]
fn q8_rows(m: &QMatrix, r0: usize, r1: usize, k0: usize, k1: usize, out: &mut [f32]) {
    let n_in = m.n_in;
    let bpr = m.blocks_per_row();
    let (b0, b1, n) = (k0 / QBLOCK, k1 / QBLOCK, k1 - k0);
    for (i, r) in (r0..r1).enumerate() {
        let qrow = &m.q[r * n_in + k0..r * n_in + k1];
        let srow = &m.scales[r * bpr + b0..r * bpr + b1];
        let orow = &mut out[i * n..(i + 1) * n];
        for ((q, &d), y) in qrow.as_chunks::<QBLOCK>().0.iter().zip(srow).zip(orow.as_chunks_mut::<QBLOCK>().0) {
            for j in 0..QBLOCK {
                y[j] = q[j] as f32 * d;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Q4: GGUF Q4_0 layout: 4-bit symmetric blocks of 32 (two nibbles per byte, f16 scale) = 4.5 bits/weight.
// Byte j of a block holds element j in its low nibble and element j+16 in its high nibble;
// stored value = clamp(round(v / d), -8, 7) + 8 with d = (signed absmax) / -8.
// ---------------------------------------------------------------------------

pub struct Q4Matrix {
    pub q: QBuf<u8>,       // [n_out, n_in/2]
    pub scales: QBuf<u16>, // f16, [n_out, n_in/32]
    pub n_out: usize,
    pub n_in: usize,
    /// Affine form (MLX checkpoints): a bf16 term added to every element of a group,
    /// `[n_out, n_in/group]`, with `group` a multiple of 32.
    pub offsets: Option<Offsets>,
}

pub struct Offsets {
    pub v: QBuf<u16>,
    pub group: usize,
}

impl Q4Matrix {
    pub fn bytes(&self) -> usize {
        self.q.len() + self.scales.len() * 2 + self.offsets.as_ref().map_or(0, |o| o.v.len() * 2)
    }
}

#[inline]
pub fn f16_to_f32(h: u16) -> f32 {
    half::f16::from_bits(h).to_f32()
}
#[inline]
fn f32_to_f16(x: f32) -> u16 {
    half::f16::from_f32(x).to_bits()
}

pub fn quantize_q4(w: &[u16], n_out: usize, n_in: usize) -> Q4Matrix {
    quantize_q4_from(w, n_out, n_in)
}

/// [`quantize_q4`] for f32 weights.
pub fn quantize_q4_f32(w: &[f32], n_out: usize, n_in: usize) -> Q4Matrix {
    quantize_q4_from(w, n_out, n_in)
}

fn quantize_q4_row<T: QSrc>(row: &[T], qrow: &mut [u8], srow: &mut [u16]) {
    let bpr = srow.len();
    let mut blk = [0f32; QBLOCK];
    for b in 0..bpr {
        let mut vmax = 0f32;
        for (j, &v) in row[b * QBLOCK..(b + 1) * QBLOCK].iter().enumerate() {
            let f = v.f32();
            blk[j] = f;
            if f.abs() > vmax.abs() {
                vmax = f;
            }
        }
        let d = f16_to_f32(f32_to_f16(vmax / -8.0));
        srow[b] = f32_to_f16(d);
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        let out = &mut qrow[b * 16..(b + 1) * 16];
        for j in 0..16 {
            let lo = (round_quant(blk[j] * id).clamp(-8.0, 7.0) as i32 + 8) as u8;
            let hi = (round_quant(blk[j + 16] * id).clamp(-8.0, 7.0) as i32 + 8) as u8;
            out[j] = lo | (hi << 4);
        }
    }
}

fn quantize_q4_from<T: WeightInput>(w: &[T], n_out: usize, n_in: usize) -> Q4Matrix {
    assert_eq!(w.len(), n_out * n_in);
    assert!(n_in.is_multiple_of(QBLOCK));
    let bpr = n_in / QBLOCK;
    let mut q = PageVec::<u8>::zeroed_weight(n_out * n_in / 2);
    let mut scales = PageVec::<u16>::zeroed_weight(n_out * bpr);
    let qp = SendPtr(q.as_mut_ptr());
    let sp = SendPtr(scales.as_mut_ptr());
    let rows_per_task = (256 * 1024 / (n_in * 2)).max(1);
    #[cfg(target_arch = "x86_64")]
    let wide = crate::kernels::simd::avx2();
    let ntasks = n_out.div_ceil(rows_per_task);
    pool::run(ntasks, &|task| {
        let r0 = task * rows_per_task;
        let r1 = (r0 + rows_per_task).min(n_out);
        for r in r0..r1 {
            let row = &w[r * n_in..(r + 1) * n_in];
            // SAFETY: rows are disjoint between tasks.
            let qrow = unsafe { std::slice::from_raw_parts_mut(qp.get().add(r * n_in / 2), n_in / 2) };
            let srow = unsafe { std::slice::from_raw_parts_mut(sp.get().add(r * bpr), bpr) };
            #[cfg(target_arch = "x86_64")]
            if wide {
                // SAFETY: feature check above, one whole row.
                unsafe { x86::q4(row, qrow, srow) };
                continue;
            }
            #[cfg(target_arch = "aarch64")]
            neon::q4(row, qrow, srow);
            #[cfg(not(target_arch = "aarch64"))]
            quantize_q4_row(row, qrow, srow);
        }
    });
    Q4Matrix {
        q: q.into(),
        scales: scales.into(),
        n_out,
        n_in,
        offsets: None,
    }
}

/// A matrix of 4-bit codes with a fractional zero point (the packed layout of Muse Glimmer's
/// INT4 release: `packed` `[n_out, n_in / 2]`, the even column in the low nibble; `scales` and
/// `offsets` float16 `[n_out, n_in / group]`; a weight is `(code + offset) * scale`) as Q4 with
/// offsets: the block scale is the group's, the group's term `(8 + offset) * scale` in bf16.
pub fn from_packed_q4(packed: &[u8], scales: &[u16], offsets: &[u16], n_out: usize, n_in: usize, group: usize) -> Q4Matrix {
    affine_q4::<false>(1, |_| (packed, scales, offsets, [true; 2]), n_out, n_in, group)
}

/// Repacks an MLX affine 4-bit matrix (`w = scale * q + bias` per group of `group` elements, eight
/// nibbles per little-endian u32, low nibble first) into Q4_0 layout plus per-group offsets:
/// `scale * q + bias = scale * (q - 8) + (bias + 8 * scale)`. The nibbles carry over unchanged.
pub fn from_mlx_q4(w: &[u32], scales: &[u16], biases: &[u16], n_out: usize, n_in: usize, group: usize) -> Q4Matrix {
    from_mlx_q4_parts(&[(w, scales, biases, [false; 2])], n_out, n_in, group)
}

// Packed codes, scales, biases, and whether each affine parameter is F16.
type AffinePart<'a, W> = (&'a [W], &'a [u16], &'a [u16], [bool; 2]);

/// Write the parts in row order to a single Q4 matrix, each part
/// shaped `[rows, n_in]`. In particular the expert gate and up rows
/// share the destination without concatenating their checkpoint data.
pub(crate) fn from_mlx_q4_parts(parts: &[AffinePart<'_, u32>], rows: usize, n_in: usize, group: usize) -> Q4Matrix {
    #[cfg(target_endian = "big")]
    let bytes: Vec<Vec<u8>> = parts
        .iter()
        .map(|(w, _, _, _)| w.iter().flat_map(|x| x.to_le_bytes()).collect())
        .collect();
    affine_q4::<true>(
        parts.len(),
        |i| {
            let (w, s, b, half) = parts[i];
            #[cfg(target_endian = "little")]
            // SAFETY: u32 has no padding, all its bytes are initialized
            // and the byte slice shares its lifetime and needs no alignment.
            let codes = unsafe { std::slice::from_raw_parts(w.as_ptr().cast::<u8>(), std::mem::size_of_val(w)) };
            #[cfg(target_endian = "big")]
            let codes = {
                let _ = w;
                bytes[i].as_slice()
            };
            (codes, s, b, half)
        },
        rows,
        n_in,
        group,
    )
}

/// Both formats store adjacent codes in one byte. MLX stores F16
/// or BF16 scales and biases, Glimmer stores F16 scales and code offsets.
fn affine_q4<'a, const MLX: bool>(
    count: usize,
    part: impl Fn(usize) -> AffinePart<'a, u8> + Sync,
    rows: usize,
    n_in: usize,
    group: usize,
) -> Q4Matrix {
    assert!(group != 0 && n_in != 0 && group.is_multiple_of(QBLOCK) && n_in.is_multiple_of(group));
    let (bpr, gpr) = (n_in / QBLOCK, n_in / group);
    let n_out = count.checked_mul(rows).expect("too many Q4 rows");
    let n_weights = n_out.checked_mul(n_in).expect("Q4 dimensions overflow");
    for i in 0..count {
        let (p, s, b, _) = part(i);
        assert_eq!(p.len(), rows * n_in / 2);
        assert_eq!(s.len(), rows * gpr);
        assert_eq!(b.len(), rows * gpr);
    }
    let mut q = PageVec::<u8>::zeroed_weight(n_weights / 2);
    let mut sc = PageVec::<u16>::zeroed_weight(n_out * bpr);
    let mut off = PageVec::<u16>::zeroed_weight(n_out * gpr);
    let (qp, sp, op) = (SendPtr(q.as_mut_ptr()), SendPtr(sc.as_mut_ptr()), SendPtr(off.as_mut_ptr()));
    let per = (256 * 1024 / n_in).max(1);
    let tasks = rows.div_ceil(per);
    pool::run(count * tasks, &|task| {
        let i = task / tasks;
        let (p, s, b, half) = part(i);
        let r = task % tasks * per;
        let n = (rows - r).min(per);
        let start = i * rows + r;
        // SAFETY: each task writes disjoint whole rows in its part.
        let (codes, scales, offsets) = unsafe {
            (
                std::slice::from_raw_parts_mut(qp.get().add(start * n_in / 2), n * n_in / 2),
                std::slice::from_raw_parts_mut(sp.get().add(start * bpr), n * bpr),
                std::slice::from_raw_parts_mut(op.get().add(start * gpr), n * gpr),
            )
        };
        let src = &p[r * n_in / 2..][..codes.len()];
        let s = &s[r * gpr..][..offsets.len()];
        let b = &b[r * gpr..][..offsets.len()];
        let repeat = group / QBLOCK;
        #[cfg(target_arch = "x86_64")]
        if crate::kernels::simd::avx2() {
            // SAFETY: features checked and equal numbers of groups
            // for codes, scales and offsets as constructed above.
            unsafe {
                x86::repack(src, codes);
                x86::affine_scales::<MLX>(s, b, half, scales, offsets, repeat);
            }
            return;
        }
        repack(src, codes);
        affine_scales::<MLX>(s, b, half, scales, offsets, repeat);
    });
    Q4Matrix {
        q: q.into(),
        scales: sc.into(),
        n_out,
        n_in,
        offsets: Some(Offsets { v: off.into(), group }),
    }
}

/// Symmetric compressed-tensors INT4 already uses Q4_0's offset of eight.
/// Rearrange the nibbles and repeat each group's scale for its 32-value blocks.
/// Read F16 or BF16 scales directly alongside the codes. On error, return
/// one offending scale that cannot be represented exactly.
pub(crate) fn from_symmetric_q4(
    packed: &[u8],
    scales: &[u8],
    half: bool,
    n_out: usize,
    n_in: usize,
    group: usize,
) -> Result<Q4Matrix, f32> {
    let n = n_out.checked_mul(n_in).expect("Q4 dimensions overflow");
    assert!(group != 0 && group.is_multiple_of(QBLOCK) && n_in.is_multiple_of(group));
    assert_eq!(packed.len(), n / 2);
    assert_eq!(scales.len(), n / group * 2);
    let scales = scales.as_chunks::<2>().0;
    let invalid = std::sync::OnceLock::new();
    let mut q = PageVec::<u8>::zeroed_weight(n / 2);
    let mut sc = PageVec::<u16>::zeroed_weight(n / QBLOCK);
    let (qp, sp) = (SendPtr(q.as_mut_ptr()), SendPtr(sc.as_mut_ptr()));
    let per = (256 * 1024 / group).max(1);
    let repeat = group / QBLOCK;
    pool::run(scales.len().div_ceil(per), &|task| {
        let start = task * per;
        let size = (scales.len() - start).min(per);
        let src = &packed[start * group / 2..][..size * group / 2];
        // SAFETY: disjoint ranges of complete groups in each destination.
        let (dst, out) = unsafe {
            (
                std::slice::from_raw_parts_mut(qp.get().add(start * group / 2), src.len()),
                std::slice::from_raw_parts_mut(sp.get().add(start * repeat), size * repeat),
            )
        };
        for (block, &scale) in out.chunks_exact_mut(repeat).zip(&scales[start..]) {
            let v = mlx_f32(u16::from_le_bytes(scale), half);
            let d = f32_to_f16(v);
            if !v.is_finite() || v < 0. || f16_to_f32(d) != v {
                let _ = invalid.set(v);
                return;
            }
            block.fill(d);
        }
        #[cfg(target_arch = "x86_64")]
        if crate::kernels::simd::avx2() {
            // SAFETY: feature checked, equal lengths in whole blocks.
            return unsafe { x86::repack(src, dst) };
        }
        repack(src, dst);
    });
    if let Some(v) = invalid.into_inner() {
        return Err(v);
    }
    Ok(Q4Matrix {
        q: q.into(),
        scales: sc.into(),
        n_out,
        n_in,
        offsets: None,
    })
}

fn repack(src: &[u8], dst: &mut [u8]) {
    for (p, q) in src.as_chunks::<16>().0.iter().zip(dst.as_chunks_mut::<16>().0) {
        for j in 0..8 {
            q[2 * j] = (p[j] & 15) | (p[j + 8] << 4);
            q[2 * j + 1] = (p[j] >> 4) | (p[j + 8] & 0xf0);
        }
    }
}

#[inline]
pub(crate) fn mlx_f32(x: u16, half: bool) -> f32 {
    if half { f16_to_f32(x) } else { bf16_to_f32(x) }
}

fn affine_scales<const MLX: bool>(s: &[u16], b: &[u16], half: [bool; 2], scales: &mut [u16], offsets: &mut [u16], repeat: usize) {
    for (i, slot) in scales.chunks_exact_mut(repeat).enumerate() {
        let (d, o) = if MLX {
            let scale = mlx_f32(s[i], half[0]);
            let d = if half[0] { s[i] } else { f32_to_f16(scale) };
            (d, mlx_f32(b[i], half[1]) + 8.0 * scale)
        } else {
            (s[i], (8.0 + f16_to_f32(b[i])) * f16_to_f32(s[i]))
        };
        slot.fill(d);
        offsets[i] = f32_to_bf16(o);
    }
}

/// Read an affine group from bytes without alignment or padding.
/// Eight adjacent codes always fit in exactly BITS bytes. A chunk can
/// cross a 32-bit checkpoint word without needing a second word lookup.
#[inline(always)]
pub(crate) fn mlx_group<T>(codes: &[u8], bits: usize, s: f32, b: f32, out: &mut [T], cv: impl Fn(f32) -> T) {
    #[inline(always)]
    fn unpack<const BITS: usize, T>(codes: &[u8], s: f32, b: f32, out: &mut [T], cv: impl Fn(f32) -> T) {
        let mask = (1u32 << BITS) - 1;
        for (chunk, dst) in codes.as_chunks::<BITS>().0.iter().zip(out.as_chunks_mut::<8>().0) {
            let mut bytes = [0u8; 8];
            bytes[..BITS].copy_from_slice(chunk);
            let q = u64::from_le_bytes(bytes);
            for (j, o) in dst.iter_mut().enumerate() {
                *o = cv(s * ((q >> (BITS * j)) as u32 & mask) as f32 + b);
            }
        }
    }
    debug_assert_eq!(codes.len() * 8, out.len() * bits);
    match bits {
        8 => {
            for (o, &c) in out.iter_mut().zip(codes) {
                *o = cv(s * c as f32 + b);
            }
        }
        4 => {
            for (pair, &c) in out.as_chunks_mut::<2>().0.iter_mut().zip(codes) {
                pair[0] = cv(s * (c & 15) as f32 + b);
                pair[1] = cv(s * (c >> 4) as f32 + b);
            }
        }
        1 => unpack::<1, _>(codes, s, b, out, cv),
        2 => unpack::<2, _>(codes, s, b, out, cv),
        3 => unpack::<3, _>(codes, s, b, out, cv),
        5 => unpack::<5, _>(codes, s, b, out, cv),
        6 => unpack::<6, _>(codes, s, b, out, cv),
        7 => unpack::<7, _>(codes, s, b, out, cv),
        _ => unreachable!(),
    }
}

/// Dequantizes one row of an MLX affine matrix. Codes occupy consecutive
/// bits, including 3-, 5- and 6-bit codes that straddle two packed words.
pub fn mlx_dequant_row(w: &[u32], scales: &[u16], biases: &[u16], bits: usize, group: usize, out: &mut [f32]) {
    mlx_dequant_row_typed(w, scales, biases, bits, group, [false; 2], out)
}

pub(crate) fn mlx_dequant_row_typed(
    w: &[u32],
    scales: &[u16],
    biases: &[u16],
    bits: usize,
    group: usize,
    half: [bool; 2],
    out: &mut [f32],
) {
    let mask = (1u32 << bits) - 1;
    for (g, chunk) in out.chunks_mut(group).enumerate() {
        let s = mlx_f32(scales[g], half[0]);
        let b = mlx_f32(biases[g], half[1]);
        for (i, o) in chunk.iter_mut().enumerate() {
            let bit = (g * group + i) * bits;
            let (word, shift) = (bit / 32, bit % 32);
            let mut q = w[word] >> shift;
            if shift + bits > 32 {
                q |= w[word + 1] << (32 - shift);
            }
            *o = s * (q & mask) as f32 + b;
        }
    }
}

#[inline]
fn f32_to_bf16(x: f32) -> u16 {
    half::bf16::from_f32(x).to_bits()
}

/// Dequantizes rows `r0..r1` of `m` into `out` (f32 row-major).
pub fn dequantize_rows_q4(m: &Q4Matrix, r0: usize, r1: usize, out: &mut [f32]) {
    dequantize_block_q4(m, r0, r1, 0, m.n_in, out)
}

/// Columns `k0..k1` (multiples of [`QBLOCK`]) of rows `r0..r1` of `m` into `out` (f32,
/// row-major, `(r1-r0) * (k1-k0)`): the values [`dequantize_rows_q4`] gives there.
pub fn dequantize_block_q4(m: &Q4Matrix, r0: usize, r1: usize, k0: usize, k1: usize, out: &mut [f32]) {
    debug_assert!(k0.is_multiple_of(QBLOCK) && k1.is_multiple_of(QBLOCK) && k1 <= m.n_in);
    #[cfg(target_arch = "x86_64")]
    if crate::kernels::simd::avx2() {
        // SAFETY: AVX2 and F16C checked, q4_rows supplies full blocks.
        return unsafe { x86::dequant_q4(m, r0, r1, k0, k1, out) };
    }
    #[cfg(target_arch = "aarch64")]
    q4_rows::<0>(m, r0, r1, k0, k1, out, neon::expand_q4);
    #[cfg(not(target_arch = "aarch64"))]
    q4_rows::<0>(m, r0, r1, k0, k1, out, |q, d, bias, y| {
        let scale = f16_to_f32(d);
        for j in 0..16 {
            y[j] = ((q[j] & 15) as i32 - 8) as f32 * scale + bias;
            y[j + 16] = ((q[j] >> 4) as i32 - 8) as f32 * scale + bias;
        }
    });
}

// A column tile can start within a group. Select the offset by its
// block index in the original matrix, including the skipped columns.
// GROUP = 0 handles arbitrary offset groups.
#[inline(always)]
fn q4_rows<const GROUP: usize>(
    m: &Q4Matrix,
    r0: usize,
    r1: usize,
    k0: usize,
    k1: usize,
    out: &mut [f32],
    mut expand: impl FnMut(&[u8; 16], u16, f32, &mut [f32; QBLOCK]),
) {
    let n_in = m.n_in;
    let bpr = n_in / QBLOCK;
    let (b0, b1, n) = (k0 / QBLOCK, k1 / QBLOCK, k1 - k0);
    for (i, r) in (r0..r1).enumerate() {
        let qrow = &m.q[(r * n_in + k0) / 2..(r * n_in + k1) / 2];
        let srow = &m.scales[r * bpr + b0..r * bpr + b1];
        let orow = &mut out[i * n..(i + 1) * n];
        let ofs = m.offsets.as_ref().map(|o| {
            debug_assert!(GROUP == 0 || o.group == GROUP);
            let group = if GROUP == 0 { o.group } else { GROUP };
            let gpr = n_in / group;
            (&o.v[r * gpr..(r + 1) * gpr], group)
        });
        for (b, ((q, &d), y)) in qrow
            .as_chunks::<16>()
            .0
            .iter()
            .zip(srow)
            .zip(orow.as_chunks_mut::<QBLOCK>().0)
            .enumerate()
        {
            let bias = ofs.map_or(0., |(v, group)| bf16_to_f32(v[(b + b0) * QBLOCK / group]));
            expand(q, d, bias, y);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_scratch_separates_expert_widths_and_bounds_retention() {
        QACT_FREE.with(|f| {
            let mut f = f.borrow_mut();
            f.free.iter_mut().for_each(Vec::clear);
            f.used = 0;
        });
        // With spare space a wide class can keep a whole batch.
        drop((0..8).map(|_| QAct::zeroed(1, QACT_MAX, true)).collect::<Vec<_>>());
        QACT_FREE.with(|f| assert_eq!(f.borrow().free[QACT_CLASSES - 1].len(), 8));
        assert_eq!(act_bucket(0), None);
        assert_eq!(act_bucket(QACT_MAX + 1), None);
        let mut live = Vec::new();
        for b in 0..QACT_CLASSES {
            let n = QACT_MIN << b;
            for _ in 0..=QACT_MAX / n {
                live.push(QAct::zeroed(1, n, true));
            }
        }
        drop(live);
        QACT_FREE.with(|f| {
            assert_eq!(f.borrow().used, QACT_MAX * QACT_CLASSES);
            for (b, sets) in f.borrow().free.iter().enumerate() {
                let n = QACT_MIN << b;
                assert_eq!(sets.len(), QACT_MAX / n);
                assert!(sets.iter().all(|v| v.q.capacity() <= n));
            }
        });
        // Shrink and regrow a set within a bucket. All SIMD forms need
        // their complete number of blocks when next handed to a writer.
        for n in [1536, 2048] {
            let q = QAct::zeroed(1, n, true);
            assert_eq!(q.q.len(), n);
            assert_eq!(q.scales.len(), n / QBLOCK);
            assert_eq!(q.hsums.len(), n / 16);
            assert_eq!(q.k.as_ref().unwrap().d.len(), n / QK8K);
        }
    }

    #[test]
    fn mlx_codes_can_cross_packed_word_boundaries() {
        let bf = |v| half::bf16::from_f32(v).to_bits();
        for bits in 1..=8 {
            let mut packed = vec![0u32; 4 * bits];
            let mut want = [0.0; 128];
            for (i, value) in want.iter_mut().enumerate() {
                let code = (i * 17 + i / 11 + 3) % (1 << bits);
                for j in 0..bits {
                    let bit = i * bits + j;
                    packed[bit / 32] |= (((code >> j) & 1) as u32) << (bit % 32);
                }
                *value = if i < 64 {
                    code as f32 * 0.25 - 2.0
                } else {
                    code as f32 * -0.5 + 6.0
                };
            }
            let mut got = [0.0; 128];
            mlx_dequant_row(&packed, &[bf(0.25), bf(-0.5)], &[bf(-2.0), bf(6.0)], bits, 64, &mut got);
            assert_eq!(got, want, "{bits} bits");
        }
    }

    #[test]
    fn native_dequantization_reads_partial_rows_and_groups() {
        let (rows, n) = (5, 1536);
        let data: Vec<_> = (0..rows * n).map(|i| ((i * 7919 % 1021) as f32 - 510.0) / 43.).collect();
        let q8 = quantize_f32(&data, rows, n);
        let mut q4 = quantize_q4_f32(&data, rows, n);
        for (k0, k1) in [(0, n), (32, 64), (32, 1056), (512, 1024), (992, n)] {
            let len = (k1 - k0) * 4;
            let mut y = vec![0f32; len + 1];
            y[len] = 42.0;
            dequantize_block(&q8, 1, rows, k0, k1, &mut y);
            for r in 1..rows {
                for k in k0..k1 {
                    let at = r * n + k;
                    let d = q8.scales[at / QBLOCK];
                    let want = q8.q[at] as f32 * d;
                    assert_eq!(y[(r - 1) * (k1 - k0) + k - k0].to_bits(), want.to_bits());
                }
            }
            assert_eq!(y[len], 42.0);
            for group in [None, Some(32), Some(64), Some(96), Some(128)] {
                q4.offsets = group.map(|group| {
                    let mut v = PageVec::<u16>::zeroed(rows * n / group);
                    for (i, x) in v.iter_mut().enumerate() {
                        *x = f32_to_bf16(data[i]);
                    }
                    Offsets { v: v.into(), group }
                });
                dequantize_block_q4(&q4, 1, rows, k0, k1, &mut y);
                for r in 1..rows {
                    for k in k0..k1 {
                        let at = r * n + k;
                        let d = f16_to_f32(q4.scales[at / QBLOCK]);
                        let v = q4.q[(at / QBLOCK) * 16 + at % 16];
                        let code = if at % 32 < 16 { v & 15 } else { v >> 4 };
                        let bias = q4.offsets.as_ref().map_or(0., |o| bf16_to_f32(o.v[at / o.group]));
                        let want = (code as i32 - 8) as f32 * d + bias;
                        assert_eq!(y[(r - 1) * (k1 - k0) + k - k0].to_bits(), want.to_bits());
                    }
                }
                assert_eq!(y[len], 42.0);
            }
        }
    }

    #[test]
    fn recurrent_state_buffers_are_aligned_zeroed_and_independent() {
        for len in [0, 1, 131071, 131072, 131073, 786432] {
            let mut state = PageVec::<f32>::zeroed_state(len);
            assert_eq!(state.as_ptr().align_offset(PAGE), 0);
            assert_eq!(state.len(), len);
            assert_eq!(state.alloc_bytes(), (4 * len).max(1).next_multiple_of(PAGE));
            assert!(state.iter().all(|x| x.to_bits() == 0));
            state.device_mut().fill(3.5);
            let copy = state.clone();
            state.fill(7.);
            assert!(copy.iter().all(|&x| x == 3.5));
            drop(copy);
            assert!(state.iter().all(|&x| x == 7.));
        }
    }

    /// The f32 quantizers give the bf16 ones' bytes on bf16-representable weights.
    #[test]
    fn f32_quantizers_match_bf16() {
        let (n_out, n_in) = (3usize, 2 * QBLOCK);
        let mut seed = 11u64;
        let bf: Vec<u16> = (0..n_out * n_in)
            .map(|_| {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                crate::sd::ops::f32_to_bf16(((seed >> 33) % 2001) as f32 / 1000.0 - 1.0)
            })
            .collect();
        let f: Vec<f32> = bf.iter().map(|&v| bf16_to_f32(v)).collect();
        let (a, b) = (quantize_bf16(&bf, n_out, n_in), quantize_f32(&f, n_out, n_in));
        assert_eq!(&a.q[..], &b.q[..]);
        assert_eq!(&a.scales[..], &b.scales[..]);
        let (a, b) = (quantize_q4(&bf, n_out, n_in), quantize_q4_f32(&f, n_out, n_in));
        assert_eq!(&a.q[..], &b.q[..]);
        assert_eq!(&a.scales[..], &b.scales[..]);
    }

    /// The vector / parallel activation quantization equals the plain scalar definition.
    #[test]
    fn activation_quantization_matches_scalar() {
        let (t, n) = (5usize, 4 * QBLOCK);
        let mut seed = 7u64;
        let mut x: Vec<f32> = (0..t * n)
            .map(|_| {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                ((seed >> 33) % 20001) as f32 / 1000.0 - 10.0
            })
            .collect();
        x[QBLOCK..2 * QBLOCK].fill(0.0); // an all-zero block
        x[2 * QBLOCK + 3] = 1e-30;
        // (The later passes take the earlier ones' recycled buffers, stale contents included.)
        for tt in [1, t, 1, 2, t] {
            let xa = quantize_act(&x[..tt * n], tt, n);
            assert_eq!((xa.q.len(), xa.neg32h.len(), xa.t), (tt * n, tt * n / 16, tt));
            for (bi, blk) in x[..tt * n].chunks(QBLOCK).enumerate() {
                let amax = blk.iter().fold(0f32, |m, v| m.max(v.abs()));
                let inv = if amax > 0.0 { 127.0 / amax } else { 0.0 };
                let q: Vec<i8> = blk.iter().map(|&v| round_quant(v * inv) as i8).collect();
                assert_eq!(&xa.q[bi * QBLOCK..(bi + 1) * QBLOCK], &q[..], "block {bi}");
                assert_eq!(xa.scales[bi].to_bits(), (amax / 127.0).to_bits());
                assert_eq!(xa.sums[bi], q.iter().map(|&v| v as i32).sum::<i32>());
                assert_eq!(xa.fsums[bi].to_bits(), blk.iter().sum::<f32>().to_bits());
                assert_eq!(xa.hsums[2 * bi + 1].to_bits(), blk[16..].iter().sum::<f32>().to_bits());
                assert_eq!(xa.neg8[bi], -8 * xa.sums[bi]);
                for h in 0..2 {
                    let s16: i32 = q[16 * h..16 * h + 16].iter().map(|&v| v as i32).sum();
                    assert_eq!(xa.neg32h[2 * bi + h], -32 * s16);
                }
            }
        }
    }
}

#[cfg(test)]
mod q8k_tests {
    use super::*;

    #[test]
    fn projection_batch_quantizes_the_forms_it_reads() {
        let x = vec![0.5; QK8K * 2];
        for caps in [&[][..], &[true], &[false], &[true, false], &[false, true]] {
            let q = quantize_for(&x, 2, QK8K, 3, caps.iter().copied());
            let k = want_q8k(QK8K) && caps.contains(&true);
            let per32 = !k || caps.contains(&false);
            let gathered = q.gather(&[1, 0]);
            for v in [&q, q.kern(), &gathered, gathered.kern()] {
                assert_eq!(v.k.is_some(), k);
                assert_eq!(v.per32, per32);
            }
        }
        let short = quantize_for(&x[..QBLOCK], 1, QBLOCK, 1, std::iter::once(true));
        assert!(short.per32 && short.k.is_none());
    }

    /// The AVX2 per-256 quantizer gives the portable one's values, ties (exact halves, rounded
    /// away from zero) included.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn q8k_x86_matches_portable() {
        if !crate::kernels::simd::cpu_has_avx2() {
            return;
        }
        let mut seed = 9u64;
        for case in 0..8 {
            let mut blk: Vec<f32> = (0..QK8K)
                .map(|_| {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    ((seed >> 33) % 25401) as f32 / 100.0 - 127.0
                })
                .collect();
            if case < 3 {
                // Every 32 reaches 127: the step is 1, and values on halves are ties.
                for (i, v) in blk.iter_mut().enumerate() {
                    *v = if i % 32 == 0 { 127.0 } else { (*v * 2.0).round() / 2.0 };
                }
            } else if case < 6 {
                for v in &mut blk {
                    *v *= [1e-4, 1.0, 3e3][case - 3];
                }
            } else if case == 6 {
                blk.fill(0.0);
            } else {
                // Both signs just below a half, including the value where
                // adding 0.5 would incorrectly round up.
                for (i, v) in blk.iter_mut().enumerate() {
                    let x = (i % 127) as f32 + 0.5;
                    *v = if i % 32 == 0 { 127.0 } else { x.next_down().copysign(*v) };
                }
            }
            let (mut q1, mut s1, mut b1) = ([0i8; QK8K], [0i32; 8], [0i32; 16]);
            let (mut q2, mut s2, mut b2) = ([0i8; QK8K], [0i32; 8], [0i32; 16]);
            let d1 = quantize_block_k(&blk, &mut q1, &mut s1, &mut b1);
            type Kernel = unsafe fn(&[f32], &mut [i8], &mut [i32], &mut [i32]) -> f32;
            let mut check = |f: Kernel| {
                // SAFETY: the CPU feature for this kernel was detected.
                let d2 = unsafe { f(&blk, &mut q2, &mut s2, &mut b2) };
                assert_eq!((d1.to_bits(), &q1, &s1, &b1), (d2.to_bits(), &q2, &s2, &b2), "case {case}");
            };
            check(x86::block_k_avx2);
            if crate::kernels::simd::cpu_has_avx512() {
                check(x86::block_k_avx512);
            }
        }
    }

    /// The per-256 form ([`Q8K`]) against the scalar definition, made alone or beside the per-32
    /// form, by rows in parallel or block by block ([`QActFill`]), and kept through `gather`.
    #[test]
    fn q8k_activations_match_scalar() {
        let (t, n) = (3usize, 3 * QK8K);
        let mut seed = 5u64;
        let mut x: Vec<f32> = (0..t * n)
            .map(|i| {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                (((seed >> 33) % 20001) as f32 / 1000.0 - 10.0) * [1e-3, 1.0, 50.0][(i / 48) % 3]
            })
            .collect();
        x[QK8K..2 * QK8K].fill(0.0);
        x[2 * QK8K + 5] = -1e-30;
        let check = |xa: &QAct| {
            let k = xa.k.as_ref().unwrap();
            for (bi, blk) in x.chunks(QK8K).enumerate() {
                let amax = blk.iter().fold(0f32, |m, v| m.max(v.abs()));
                let d = amax / (127.0 * 31.0);
                assert_eq!(k.d[bi].to_bits(), d.to_bits());
                for (j, b32) in blk.chunks(32).enumerate() {
                    let a32 = b32.iter().fold(0f32, |m, v| m.max(v.abs()));
                    let s = if amax > 0.0 {
                        ((31.0 * a32 / amax).ceil() as i32).clamp(1, 31)
                    } else {
                        1
                    };
                    assert_eq!(k.s[bi * 8 + j], s, "block {bi} sub-block {j}");
                    let inv = if amax > 0.0 { 127.0 * 31.0 / amax / s as f32 } else { 0.0 };
                    let q: Vec<i8> = b32.iter().map(|&v| round_quant(v * inv) as i8).collect();
                    let e = bi * QK8K + 32 * j;
                    assert_eq!(&k.q[e..e + 32], &q[..], "block {bi} sub-block {j}");
                    for h in 0..2 {
                        let sum: i32 = q[16 * h..16 * h + 16].iter().map(|&v| v as i32).sum();
                        assert_eq!(k.bs[e / 16 + h], s * sum);
                    }
                    // Each value within half a step of its own (the step at most twice what a
                    // scale per 32 would give, beyond a 31st of the block's largest).
                    let step = d * s as f32;
                    for (&v, &qv) in b32.iter().zip(&q) {
                        assert!((v - step * qv as f32).abs() <= 0.5001 * step + 1e-30);
                    }
                    if a32 >= amax / 31.0 && amax > 0.0 {
                        assert!(step <= 2.0001 * a32 / 127.0, "block {bi} sub-block {j}: step {step}, amax32 {a32}");
                    }
                }
            }
        };
        for per32 in [false, true] {
            let xa = quantize_act_with(&x, t, n, per32, true);
            assert_eq!(xa.per32, per32);
            check(&xa);
            // The values of each row alone.
            check(&xa.gather(&[0, 1, 2]));
        }
        if want_q8k(n) {
            let fill = QActFill::new(t, n, 1);
            assert!(fill.has_k());
            for ti in 0..t {
                for e in (0..n).step_by(QK8K) {
                    unsafe {
                        fill.fill(ti, e, &x[ti * n + e..ti * n + e + QK8K]);
                        fill.fill_k(ti, e, &x[ti * n + e..ti * n + e + QK8K]);
                    }
                }
            }
            check(&fill.finish());
        }
    }
}

#[cfg(test)]
mod plane_tests {
    use super::*;

    /// Activations in two and three planes: plane 0 is the one-plane rounding, the planes'
    /// values add up to the input 127 times closer with each plane, the float sums of the later
    /// planes are zero, and a block-by-block fill ([`QActFill`]) and a gather of rows make the
    /// arrays that quantizing does.
    #[test]
    fn planes_add_up_to_the_input() {
        // (Rows with and without the per-256 form.)
        for n in [2 * QK8K + 64, 2 * QK8K] {
            planes_of(3, n);
        }
    }

    fn planes_of(t: usize, n: usize) {
        let mut seed = 11u64;
        let x: Vec<f32> = (0..t * n)
            .map(|i| {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let v = ((seed >> 33) % 2001) as f32 / 1000.0 - 1.0;
                if i % 17 == 0 { 30.0 * v } else { v }
            })
            .collect();
        let same = |a: &QAct, b: &QAct, what: &str| {
            assert_eq!((a.t, a.n_in), (b.t, b.n_in), "{what}");
            assert_eq!(a.q, b.q, "{what}");
            let bits = |v: &[f32]| v.iter().map(|f| f.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&a.scales), bits(&b.scales), "{what}");
            assert_eq!(bits(&a.fsums), bits(&b.fsums), "{what}");
            assert_eq!(bits(&a.hsums), bits(&b.hsums), "{what}");
            assert_eq!((&a.sums, &a.neg8, &a.neg32h), (&b.sums, &b.neg8, &b.neg32h), "{what}");
        };
        let one = quantize_act(&x, t, n);
        assert!(one.planes.is_none());
        for np in 2..=MAX_PLANES {
            let xa = quantize_act_n(&x, t, n, np);
            same(&xa, &one, "the rows beside the planes");
            let w = xa.planes.as_deref().unwrap();
            assert_eq!((w.t, w.n_in), (np * t, n));
            same(&w.gather(&(0..t).map(|c| np * c).collect::<Vec<_>>()), &one, "plane 0");
            let bpr = n / QBLOCK;
            for c in 0..t {
                for b in 0..bpr {
                    let amax = x[c * n + b * QBLOCK..][..QBLOCK].iter().fold(0f32, |m, v| m.max(v.abs()));
                    for i in 0..QBLOCK {
                        let e = b * QBLOCK + i;
                        let got: f32 = (0..np)
                            .map(|p| w.scales[(np * c + p) * bpr + b] * w.q[(np * c + p) * n + e] as f32)
                            .sum();
                        let step = amax / 127f32.powi(np as i32);
                        assert!(
                            (got - x[c * n + e]).abs() <= 0.51 * step + 1e-6 * amax,
                            "{np} planes: {got} for {}",
                            x[c * n + e]
                        );
                    }
                    for p in 1..np {
                        assert_eq!(w.fsums[(np * c + p) * bpr + b], 0.0);
                        assert_eq!(w.hsums[2 * ((np * c + p) * bpr + b)], 0.0);
                    }
                }
            }
            // Rows gathered: the planes of those rows.
            for ids in [&[2, 0][..], &[1, 2], &[2], &[0, 2, 0, 1]] {
                let g = xa.gather(ids);
                let alone: Vec<f32> = ids.iter().flat_map(|&i| x[i * n..(i + 1) * n].iter().copied()).collect();
                let ga = quantize_act_n(&alone, ids.len(), n, np);
                same(&g, &ga, "gathered rows");
                same(g.planes.as_deref().unwrap(), ga.planes.as_deref().unwrap(), "gathered planes");
            }
            // Filled block by block.
            let fill = QActFill::new(t, n, np);
            for ti in 0..t {
                for e in (0..n).step_by(QBLOCK) {
                    unsafe { fill.fill(ti, e, &x[ti * n + e..ti * n + e + QBLOCK]) };
                }
                if fill.has_k() {
                    for e in (0..n / QK8K * QK8K).step_by(QK8K) {
                        unsafe { fill.fill_k(ti, e, &x[ti * n + e..ti * n + e + QK8K]) };
                    }
                }
            }
            let f = fill.finish();
            same(&f, &xa, "filled rows");
            same(f.planes.as_deref().unwrap(), w, "filled planes");
            if let (Some(a), Some(b)) = (&f.planes.as_deref().unwrap().k, &w.k) {
                assert_eq!((&a.q, &a.s, &a.bs), (&b.q, &b.s, &b.bs), "filled per-256 planes");
            }
        }
    }
}

#[cfg(test)]
mod act_sum_tests {
    /// The activation sums against `Iterator::sum` of each block and half block, bit for bit
    /// over several lengths, including the four-block NEON and eight-block x86 loops,
    /// their remainders and signed zeros.
    #[test]
    fn act_sums_match_sequential_sums() {
        let mut seed = 3u64;
        for n in [32usize, 96, 128, 224, 256, 288, 480, 2048, 8192 + 96] {
            let x: Vec<f32> = (0..n)
                .map(|i| {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    let v = ((seed >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * [1e-3, 1.0, 300.0, 7e4][(i / 32) % 4];
                    if i % 61 == 0 { -0.0 } else { v }
                })
                .collect();
            let a = super::quantize_act(&x, 1, n);
            for (b, blk) in x.chunks(32).enumerate() {
                let f: f32 = blk.iter().sum();
                let (h0, h1): (f32, f32) = (blk[..16].iter().sum(), blk[16..].iter().sum());
                assert_eq!(a.fsums[b].to_bits(), f.to_bits(), "n {n} block {b}");
                assert_eq!(a.hsums[2 * b].to_bits(), h0.to_bits(), "n {n} block {b}");
                assert_eq!(a.hsums[2 * b + 1].to_bits(), h1.to_bits(), "n {n} block {b}");
            }
        }
        // A block of negative zeros sums to -0.0 (as `Iterator::sum` does).
        let a = super::quantize_act(&[-0.0f32; 128], 1, 128);
        assert!(a.fsums.iter().chain(&a.hsums).all(|v| v.to_bits() == (-0.0f32).to_bits()));
    }
}

#[cfg(test)]
mod affine_tests {
    use super::*;

    #[test]
    fn fused_rows_and_adjacent_nibbles() {
        let mut seed = 891u64;
        let mut next = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 32) as u32
        };
        for (rows, group, groups) in [(3, 32, 1), (1, 64, 17), (5, 96, 3), (3, 128, 3), (7, 256, 2), (129, 64, 32)] {
            let cols = group * groups;
            let count = rows * cols;
            let words: Vec<_> = (0..2 * count / 8).map(|_| next()).collect();
            let packed: Vec<_> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            let mut values = || -> Vec<_> { (0..2 * rows * groups).map(|_| 0x3000 + (next() % 0x0bff) as u16).collect() };
            let s = values();
            let b = values();
            let parts: Vec<_> = (0..2)
                .map(|i| {
                    (
                        &words[i * count / 8..][..count / 8],
                        &s[i * rows * groups..][..rows * groups],
                        &b[i * rows * groups..][..rows * groups],
                        [false; 2],
                    )
                })
                .collect();
            let fused = from_mlx_q4_parts(&parts, rows, cols, group);
            let single = from_mlx_q4(&words, &s, &b, 2 * rows, cols, group);
            let glimmer = from_packed_q4(&packed, &s, &b, 2 * rows, cols, group);
            for (m, mlx) in [(&fused, true), (&single, true), (&glimmer, false)] {
                assert_eq!((m.n_out, m.n_in), (2 * rows, cols));
                for (i, q) in m.q.as_chunks::<16>().0.iter().enumerate() {
                    let nib = |j: usize| ((words[4 * i + j / 8] >> (4 * (j % 8))) & 15) as u8;
                    for (j, v) in q.iter().enumerate() {
                        assert_eq!(*v, nib(j) | (nib(j + 16) << 4));
                    }
                }
                let offsets = m.offsets.as_ref().unwrap();
                assert_eq!(offsets.group, group);
                for (i, scale) in s.iter().enumerate() {
                    let (d, o) = if mlx {
                        let d = bf16_to_f32(*scale);
                        (f32_to_f16(d), bf16_to_f32(b[i]) + 8.0 * d)
                    } else {
                        (*scale, (8.0 + f16_to_f32(b[i])) * f16_to_f32(*scale))
                    };
                    let repeat = group / QBLOCK;
                    assert!(m.scales[i * repeat..][..repeat].iter().all(|v| *v == d));
                    assert_eq!(offsets.v[i], f32_to_bf16(o));
                }
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn affine_scales_match_scalar_across_all_input_bits() {
        if !crate::kernels::simd::avx2() {
            return;
        }
        fn compare<const MLX: bool>(s: &[u16], b: &[u16], half: [bool; 2]) {
            let mut sc = vec![0; s.len() * 2];
            let mut off = vec![0; s.len()];
            let mut vs = sc.clone();
            let mut vo = off.clone();
            affine_scales::<MLX>(s, b, half, &mut sc, &mut off, 2);
            // SAFETY: AVX2 and F16C checked. Two scales per group.
            unsafe {
                x86::affine_scales::<MLX>(s, b, half, &mut vs, &mut vo, 2);
            }
            for i in 0..s.len() {
                assert_eq!(sc[2 * i], vs[2 * i], "scale {i} (MLX {MLX})");
                assert_eq!(off[i], vo[i], "offset {i} (MLX {MLX})");
            }
        }
        let all: Vec<_> = (0u16..=u16::MAX).collect();
        let one = vec![0x3c00; all.len()];
        for half in [[false, false], [false, true], [true, false], [true, true]] {
            compare::<true>(&all, &one, half);
            compare::<true>(&one, &all, half);
        }
        compare::<false>(&all, &one, [true; 2]);
        compare::<false>(&one, &all, [true; 2]);
    }
}
