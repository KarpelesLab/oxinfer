//! CPU compute kernels: bf16 weights, f32 activations, multi-threaded via the spin pool.
//!
//! # Safety
//! The `unsafe fn` kernels here and in the `simd` modules share one contract: every pointer
//! argument must be valid for the extent implied by the dimensions passed alongside it (rows times
//! `n_in` weights, `t` or `tc` activation rows of `n_in`, outputs indexed as documented on each
//! function), and output ranges written concurrently by different threads must not overlap. They
//! are documented once here rather than on every tile variant.
#![allow(unsafe_op_in_unsafe_fn, clippy::missing_safety_doc)]

use crate::pool;
use crate::prof::{self, Cat};
use crate::quant::{PairAct, Q4Matrix, QAct, QBLOCK, QMatrix, dequantize_rows, dequantize_rows_q4};

#[inline(always)]
pub fn bf16_to_f32(x: u16) -> f32 {
    f32::from_bits((x as u32) << 16)
}

#[inline(always)]
pub fn bf16_to_f32_slice(src: &[u16], dst: &mut [f32]) {
    for (d, &s) in dst.iter_mut().zip(src) {
        *d = bf16_to_f32(s);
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

#[derive(Clone, Copy)]
struct JobRef<'a> {
    w: &'a [u16],
    n_out: usize,
    y: SendPtr,
}

// Already `const`; clippy misreads the emulated-TLS expansion on Android.
#[allow(clippy::missing_const_for_thread_local)]
mod scratch {
    use std::cell::RefCell;
    thread_local! {
        pub(super) static SCRATCH: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
    }
}
use scratch::SCRATCH;

/// Elements from which [`zeros`] fills across the pool (1 MiB: below it the parallel region costs
/// more than it saves) and [`scratch`] reuses buffers.
const ZEROS_PAR_MIN: usize = 1 << 18;

/// A zeroed `Vec<f32>` of `n` elements, filled across the pool when large. A prompt's per-layer
/// temporaries are megabytes each and fully written by the matmuls that follow: zeroing them on
/// the calling thread alone (what `vec![0f32; n]` does once the allocator reuses freed blocks)
/// was most of the prefill time outside the kernels.
pub fn zeros(n: usize) -> Vec<f32> {
    zeros_from(n, ZEROS_PAR_MIN)
}

/// [`zeros`] filled across the pool from `min` elements: for a buffer the caller writes right
/// after on every thread anyway (a decode step's logits: 512 KB over a 128k vocabulary took
/// 14 us on one thread, under 3 across the pool).
pub fn zeros_from(n: usize, min: usize) -> Vec<f32> {
    const MIN: usize = ZEROS_PAR_MIN;
    let min = min.min(MIN);
    if n < min || pool::threads() == 1 {
        return vec![0f32; n];
    }
    let mut v: Vec<f32> = Vec::with_capacity(n);
    let p = SendPtr(v.as_mut_ptr());
    let chunk = (n / (pool::threads() * 2)).max(min / 4);
    pool::run(n.div_ceil(chunk), &|i| {
        let (a, b) = (i * chunk, ((i + 1) * chunk).min(n));
        // SAFETY: the chunks are disjoint and inside the allocation.
        unsafe { std::ptr::write_bytes(p.get().add(a), 0, b - a) };
    });
    // SAFETY: all `n` elements were written above (zero bytes are 0.0).
    unsafe { v.set_len(n) };
    v
}

/// Freed prompt temporaries kept for [`scratch`] while a [`ScratchScope`] is open.
static SCRATCH_POOL: std::sync::Mutex<Vec<Vec<f32>>> = std::sync::Mutex::new(Vec::new());
static SCRATCH_SCOPES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// While one is alive, [`recycle`] keeps large temporaries for [`scratch`] to hand out again; the
/// last one to drop frees them. A forward pass over a prompt opens one, so that each layer
/// reuses the megabytes of the previous one instead of taking (and zero-filling) new memory.
pub struct ScratchScope(());

impl ScratchScope {
    pub fn open() -> Self {
        SCRATCH_SCOPES.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        Self(())
    }
}

/// Whether a [`ScratchScope`] is open.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
pub(crate) fn scratch_open() -> bool {
    SCRATCH_SCOPES.load(std::sync::atomic::Ordering::Relaxed) > 0
}

impl Drop for ScratchScope {
    fn drop(&mut self) {
        if SCRATCH_SCOPES.fetch_sub(1, std::sync::atomic::Ordering::SeqCst) == 1 {
            SCRATCH_POOL.lock().unwrap_or_else(|e| e.into_inner()).clear();
            #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
            i8gemm::drop_kept();
        }
    }
}

/// Buffers a [`ScratchScope`] keeps at most (a layer of the Qwen family frees about ten, a layer
/// application of Inkling-2 about forty, of six sizes).
const SCRATCH_KEEP: usize = 64;

/// [`scratch`] zero-filled, across the pool when large: for a temporary that is added to. A
/// reused buffer is already mapped, which a fresh `vec![0f32; n]` of megabytes is not: every
/// page of it is then faulted in by whichever threads write it first.
pub fn scratch_zeroed(n: usize) -> Vec<f32> {
    let mut v = scratch(n);
    if n >= ZEROS_PAR_MIN {
        let chunk = (n / (pool::threads() * 2)).max(ZEROS_PAR_MIN / 4);
        for_chunks(&mut v, chunk, true, |_, c| c.fill(0.0));
    } else {
        v.fill(0.0);
    }
    v
}

/// A `Vec<f32>` of `n` elements for a temporary that is fully written before it is read: its
/// contents are unspecified (zeros, or what a buffer given to [`recycle`] held). Zero-filling a
/// prompt's per-layer temporaries, megabytes each, cost as much as a tenth of the pass.
pub fn scratch(n: usize) -> Vec<f32> {
    if n >= ZEROS_PAR_MIN && SCRATCH_SCOPES.load(std::sync::atomic::Ordering::Relaxed) > 0 {
        let mut pool = SCRATCH_POOL.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(i) = pool.iter().position(|v| v.len() == n) {
            return pool.swap_remove(i);
        }
    }
    zeros(n)
}

/// Elements from which [`scratch_local`] keeps a buffer (smaller ones cost nothing to make).
const LOCAL_MIN: usize = 1 << 10;

/// Buffers a thread keeps for [`scratch_local`] (a batched decode step of a layer takes five
/// sizes, which change with the number of rows).
const LOCAL_KEEP: usize = 16;

thread_local! {
    // Already const; clippy (1.100) still flags it on Android's thread-local implementation.
    #[allow(clippy::missing_const_for_thread_local)]
    static LOCAL_SCRATCH: std::cell::RefCell<Vec<Vec<f32>>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// [`scratch`] for the temporaries of a decode step, which are under [`ZEROS_PAR_MIN`] elements
/// and so never reused by it: one this thread gave back with [`recycle_local`] when it has one
/// of `n` elements (its contents: unspecified), else zeros. A step's temporaries are written by
/// the pool's threads, so zero-filling them on the calling thread first takes every cache line
/// back from another core: 48 us per 256 KiB, twice per layer of an 8-row step.
pub(crate) fn scratch_local(n: usize) -> Vec<f32> {
    if !(LOCAL_MIN..ZEROS_PAR_MIN).contains(&n) {
        return scratch(n);
    }
    let kept = LOCAL_SCRATCH
        .try_with(|l| {
            let mut l = l.try_borrow_mut().ok()?;
            let i = l.iter().position(|v| v.len() == n)?;
            Some(l.swap_remove(i))
        })
        .ok()
        .flatten();
    kept.unwrap_or_else(|| vec![0f32; n])
}

/// Gives a temporary back for [`scratch_local`] ([`recycle`] for a large one).
pub(crate) fn recycle_local(v: Vec<f32>) {
    if v.len() >= ZEROS_PAR_MIN {
        return recycle(v);
    }
    if v.len() < LOCAL_MIN {
        return;
    }
    let _ = LOCAL_SCRATCH.try_with(|l| {
        if let Ok(mut l) = l.try_borrow_mut() {
            if l.len() >= LOCAL_KEEP {
                l.remove(0);
            }
            l.push(v);
        }
    });
}

/// A [`scratch`] buffer that goes back through [`recycle`] when dropped.
pub struct Scratch(Vec<f32>);

impl Scratch {
    /// `n` elements of unspecified contents: for a temporary written whole before it is read.
    pub fn new(n: usize) -> Self {
        Self(scratch(n))
    }
    /// `n` zeros ([`scratch_zeroed`]).
    pub fn zeroed(n: usize) -> Self {
        Self(scratch_zeroed(n))
    }
    /// A buffer made elsewhere, to be recycled when dropped.
    pub fn from_vec(v: Vec<f32>) -> Self {
        Self(v)
    }
    /// The buffer, kept by the caller.
    pub fn into_vec(mut self) -> Vec<f32> {
        std::mem::take(&mut self.0)
    }
}

impl std::ops::Deref for Scratch {
    type Target = Vec<f32>;
    fn deref(&self) -> &Vec<f32> {
        &self.0
    }
}

impl std::ops::DerefMut for Scratch {
    fn deref_mut(&mut self) -> &mut Vec<f32> {
        &mut self.0
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        recycle(std::mem::take(&mut self.0));
    }
}

/// Gives a temporary back for [`scratch`] (dropped when no [`ScratchScope`] is open, or small).
pub fn recycle(v: Vec<f32>) {
    if v.len() >= ZEROS_PAR_MIN && SCRATCH_SCOPES.load(std::sync::atomic::Ordering::Relaxed) > 0 {
        let mut pool = SCRATCH_POOL.lock().unwrap_or_else(|e| e.into_inner());
        if pool.len() >= SCRATCH_KEEP {
            pool.remove(0);
        }
        pool.push(v);
    }
}

/// Runs `f` compiled for AVX-512F or AVX2 where the CPU has them (x86-64; as is elsewhere). For
/// element-wise loops: the compiler then takes 16 or 8 values per step instead of the 4 of
/// baseline SSE2, and rounds (`fast_exp`) in line instead of through a libm call per value. No
/// operation is fused or reordered, so the results are the same bits.
#[inline(always)]
pub(crate) fn wide<R>(f: impl FnOnce() -> R) -> R {
    #[cfg(target_arch = "x86_64")]
    {
        #[target_feature(enable = "avx512f")]
        unsafe fn avx512<R>(f: impl FnOnce() -> R) -> R {
            f()
        }
        #[target_feature(enable = "avx2")]
        unsafe fn avx2<R>(f: impl FnOnce() -> R) -> R {
            f()
        }
        if simd::avx512() {
            // SAFETY: AVX-512F was detected.
            return unsafe { avx512(f) };
        }
        if simd::avx2() {
            // SAFETY: AVX2 was detected.
            return unsafe { avx2(f) };
        }
    }
    f()
}

/// [`wide`] for a loop too large for the compiler to inline as a closure: `wide_fn!(fn name(args)
/// -> R = body)` defines `name`, which runs `body` (an `#[inline(always)]` function of the same
/// arguments) compiled for AVX-512F or AVX2 where the CPU has them (x86-64; as is elsewhere).
///
/// `wide` takes a closure and calls it from three places (the AVX-512 copy, the AVX2 one, the
/// plain one); the compiler inlines a small closure into each, and leaves a larger one as a
/// single function compiled for the baseline (SSE2: four values a step, and a libm call per
/// value where `fast_exp` rounds), which the copies then only call. A named function marked
/// `#[inline(always)]` is compiled into each copy whatever its size.
macro_rules! wide_fn {
    ($(#[$m:meta])* $vis:vis fn $name:ident($($arg:ident: $ty:ty),* $(,)?) $(-> $ret:ty)? = $body:path) => {
        $(#[$m])*
        #[allow(clippy::too_many_arguments)]
        $vis fn $name($($arg: $ty),*) $(-> $ret)? {
            #[cfg(target_arch = "x86_64")]
            {
                #[target_feature(enable = "avx512f")]
                #[allow(clippy::too_many_arguments)]
                unsafe fn avx512($($arg: $ty),*) $(-> $ret)? {
                    $body($($arg),*)
                }
                #[target_feature(enable = "avx2")]
                #[allow(clippy::too_many_arguments)]
                unsafe fn avx2($($arg: $ty),*) $(-> $ret)? {
                    $body($($arg),*)
                }
                if $crate::kernels::simd::avx512() {
                    // SAFETY: AVX-512F was detected.
                    return unsafe { avx512($($arg),*) };
                }
                if $crate::kernels::simd::avx2() {
                    // SAFETY: AVX2 was detected.
                    return unsafe { avx2($($arg),*) };
                }
            }
            $body($($arg),*)
        }
    };
}
pub(crate) use wide_fn;

/// `y[t][o] = sum_i w[o][i] * x[t][i]`
///
/// `w` is `[n_out, n_in]` bf16 row-major (PyTorch Linear layout),
/// `x` is `[t, n_in]` f32, `y` is `[t, n_out]` f32.
#[allow(dead_code)]
pub fn matmul(w: &[u16], n_out: usize, n_in: usize, x: &[f32], t: usize, y: &mut [f32]) {
    matmul_multi(&mut [(w, n_out, y)], n_in, x, t);
}

/// Several matmuls sharing the same input `x`, executed as one parallel region.
/// Each job is `(w [n_out, n_in], n_out, y [t, n_out])`.
pub fn matmul_multi(jobs: &mut [(&[u16], usize, &mut [f32])], n_in: usize, x: &[f32], t: usize) {
    matmul_multi_post(jobs, n_in, x, t, None);
}

/// What a matmul does with its finished outputs, in its own parallel region (an epilogue):
/// `post(job, token, r0, y)` with `y` the outputs `r0 .. r0 + y.len()` of that token. Each
/// output goes through it once, in place; what it does to one output must not depend on the
/// others (rows arrive in blocks of any size).
pub type Post<'a> = &'a (dyn Fn(usize, usize, usize, &mut [f32]) + Sync);

/// Runs `post` over all of the outputs of `jobs` (`(n_out, y [t, n_out])`), in parallel when
/// there are many.
pub(crate) fn post_all(ys: &mut [(usize, &mut [f32])], t: usize, post: Post) {
    let total: usize = ys.iter().map(|(n, _)| n * t).sum();
    if total < 1 << 15 {
        for (j, (n, y)) in ys.iter_mut().enumerate() {
            for c in 0..t {
                post(j, c, 0, &mut y[c * *n..(c + 1) * *n]);
            }
        }
        return;
    }
    // Blocks of 4096 outputs.
    let mut items: Vec<(u32, u32, u32, u32, SendPtr)> = Vec::new();
    for (j, (n, y)) in ys.iter_mut().enumerate() {
        for c in 0..t {
            for r in (0..*n).step_by(4096) {
                let r1 = (r + 4096).min(*n);
                items.push((j as u32, c as u32, r as u32, r1 as u32, SendPtr(y[c * *n..].as_mut_ptr())));
            }
        }
    }
    pool::run(items.len(), &|i| {
        let (j, c, r0, r1, p) = items[i];
        // SAFETY: the items cover disjoint ranges of the outputs.
        let y = unsafe { std::slice::from_raw_parts_mut(p.get().add(r0 as usize), (r1 - r0) as usize) };
        post(j as usize, c as usize, r0 as usize, y);
    });
}

/// [`matmul_multi`] followed by `post` over the outputs (see [`Post`]), run inside the matmul's
/// pool jobs on each block of outputs as it is done.
pub fn matmul_multi_post(jobs: &mut [(&[u16], usize, &mut [f32])], n_in: usize, x: &[f32], t: usize, post: Option<Post>) {
    assert_eq!(x.len(), t * n_in, "input shape mismatch");
    if t == 0 {
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if t > decode_max_tokens() && prefill_kernel() == PrefillGemm::Sme && sme::fits(n_in) {
        // Prefill on the SME tiles, through the quantized driver (bf16 rows widen exactly).
        let mats: Vec<Bf16Mat> = jobs.iter().map(|(w, n_out, _)| Bf16Mat { w, n_out: *n_out, n_in }).collect();
        let mut qj: Vec<(&Bf16Mat, &mut [f32])> = mats.iter().zip(jobs.iter_mut()).map(|(m, (_, _, y))| (m, &mut **y)).collect();
        matmul_quant_multi_post_at(&mut qj, x, t, decode_max_tokens(), post);
        return;
    }
    // A quantized model can also contain bf16 projections. When decoding
    // 8 to 15 independent rows together, keep these on the one-token dot
    // products too. The prompt GEMM sums in a different order.
    let prefill = t > decode_max_tokens();
    #[cfg(target_arch = "x86_64")]
    if prefill && n_in.is_multiple_of(32) && simd::avx2() && (t > 4 * TN || (t >= 3 * TN && !simd::avx512())) {
        // Keep bf16 packed until there are enough panels to reuse the expanded
        // weights. AVX-512 reads two columns together and handles up to 32 tokens
        // in a single pass. Longer spans use the blocked GEMM (the same bits).
        let mats: Vec<Bf16Mat> = jobs.iter().map(|(w, n_out, _)| Bf16Mat { w, n_out: *n_out, n_in }).collect();
        let mut qj: Vec<(&Bf16Mat, &mut [f32])> = mats.iter().zip(jobs.iter_mut()).map(|(m, (_, _, y))| (m, &mut **y)).collect();
        matmul_quant_multi_post_at(&mut qj, x, t, TN - 1, post);
        return;
    }
    #[cfg(target_arch = "aarch64")]
    // With at most two panels, keep bf16 packed and widen in the 8x8
    // kernel. Expanding each block into f32 scratch pays off only when
    // more panels reuse it. The fused products have the same order.
    if prefill && t > 2 * TN && n_in.is_multiple_of(32) && gemm_tuning().is_some() {
        // Prefill on the cache-blocked NEON GEMM, through the quantized driver, as on x86-64
        // (the same bits).
        let mats: Vec<Bf16Mat> = jobs.iter().map(|(w, n_out, _)| Bf16Mat { w, n_out: *n_out, n_in }).collect();
        let mut qj: Vec<(&Bf16Mat, &mut [f32])> = mats.iter().zip(jobs.iter_mut()).map(|(m, (_, _, y))| (m, &mut **y)).collect();
        matmul_quant_multi_post_at(&mut qj, x, t, TN - 1, post);
        return;
    }
    let mut total_bytes = 0usize;
    let refs: Vec<JobRef> = jobs
        .iter_mut()
        .map(|(w, n_out, y)| {
            assert_eq!(w.len(), *n_out * n_in, "weight shape mismatch");
            assert_eq!(y.len(), t * *n_out, "output shape mismatch");
            total_bytes += w.len() * 2;
            JobRef {
                w,
                n_out: *n_out,
                y: SendPtr(y.as_mut_ptr()),
            }
        })
        .collect();
    let _timer = prof::start(Cat::Matmul);
    prof::add_bytes(total_bytes);

    let nthreads = pool::threads();
    let mut blocks: Vec<(u32, u32, u32)> = Vec::new();
    if one_pass(t) {
        // The kernels stream the weights once (one pass over the rows for every token): blocks
        // that shrink as the work runs out, each a share of what is left (from 1/threads of it)
        // down to 16 KiB, claimed in order. The threads start on long runs and end within a few
        // microseconds of each other; equal blocks of at least 128 KiB (below) left the last ones
        // running alone at the end of each region. On an M5 Max (16 threads) this streamed a
        // one-token 1280x1280 bf16 matrix at 239 GB/s instead of 216, 5120x1280 at 281 instead of
        // 275, and took a Whisper large-v3 CPU decoder step ~2.5% faster.
        let row_bytes = n_in * 2;
        let mut left = total_bytes;
        for (j, job) in refs.iter().enumerate() {
            let mut r = 0;
            while r < job.n_out {
                let size = (left / nthreads).max(16 << 10);
                let r1 = (r + (size / row_bytes).div_ceil(16).max(1) * 16).min(job.n_out);
                blocks.push((j as u32, r as u32, r1 as u32));
                left -= (r1 - r) * row_bytes;
                r = r1;
            }
        }
    } else {
        // Block size: ~total/(8*threads) bytes of weights, but at least 128 KiB, in multiples of
        // 16 rows: small enough that the passes over the tokens after the first read the block
        // from the L2 cache.
        let target = (total_bytes / (nthreads * 8)).max(128 * 1024);
        let rows_per_block = (target / (n_in * 2)).max(16) / 16 * 16;
        for (j, job) in refs.iter().enumerate() {
            let mut r = 0;
            while r < job.n_out {
                let r1 = (r + rows_per_block).min(job.n_out);
                blocks.push((j as u32, r as u32, r1 as u32));
                r = r1;
            }
        }
    }
    // Prefill: pack activations as [tile][k][8 tokens] so the GEMM kernel can broadcast weights by lane.
    let xt = prefill.then(|| pack_xt(x, t, n_in));
    let (tchunks, tc) = token_split(blocks.len(), t, nthreads);
    pool::run(blocks.len() * tchunks, &|b| {
        let (j, r0, r1) = blocks[b / tchunks];
        let c0 = (b % tchunks) * tc;
        if c0 >= t {
            return;
        }
        let c1 = (c0 + tc).min(t);
        let job = refs[j as usize];
        // A token range is a contiguous slice of x, whole tiles of xt, and an offset into y.
        let xs = &x[c0 * n_in..c1 * n_in];
        let xts = xt.as_deref().map(|xt| &xt[c0 / TN * n_in * TN..]);
        unsafe {
            matmul_block(
                job.w,
                job.n_out,
                n_in,
                xs,
                xts,
                c1 - c0,
                r0 as usize,
                r1 as usize,
                job.y.get().add(c0 * job.n_out),
            )
        }
        if let Some(p) = post {
            for c in c0..c1 {
                // SAFETY: this job owns rows r0..r1 of these tokens.
                let y = unsafe { std::slice::from_raw_parts_mut(job.y.get().add(c * job.n_out + r0 as usize), (r1 - r0) as usize) };
                p(j as usize, c, r0 as usize, y);
            }
        }
    });
}

/// Whether the decode kernels ([`simd::block_tc`]) read each weight row once for all `t` tokens
/// (up to 4 on aarch64), and the matmul takes the shrinking blocks of [`matmul_multi_post`]
/// (only on aarch64, where they were measured).
fn one_pass(t: usize) -> bool {
    cfg!(target_arch = "aarch64") && t <= 4
}

/// The thread count the row blocks of a product are laid out for when two kernels that round
/// differently share them by the blocks' numbers (`Hybrid` / `Fast` on a CPU with SME): a
/// fixed one, so that which rows take which kernel does not go by the pool's threads. (Until
/// December 2026 it was the pool's, and a prompt pass's last bits on such a Mac went by
/// `--threads`. Not measured on such a machine since: the blocks are a quarter smaller than
/// with 12 threads and a ninth larger than with 18, and are claimed one at a time as before.)
#[cfg(target_arch = "aarch64")]
const HYBRID_LAYOUT_THREADS: usize = 16;

/// Work items of a grouped matmul: `(job, row0, row1, token0, token1)`, row blocks of about
/// `total_bytes / (8 * threads)` bytes up to `max_bytes` (rounded to whole row groups)
/// and token chunks of at most 64 (a multiple of TN except the last in each segment).
fn grouped_blocks(
    segs: &[(usize, usize)],
    n_out: usize,
    row_bytes: usize,
    rq: usize,
    threads: usize,
    max_bytes: usize,
) -> Vec<(u32, u32, u32, u32, u32)> {
    let total = segs.iter().filter(|s| s.1 > 0).count() * n_out * row_bytes;
    let target = (total / (threads * 8)).clamp(64 * 1024, max_bytes);
    let rows_per_block = (target / row_bytes).max(rq) / rq * rq;
    let mut blocks = Vec::new();
    for (j, &(s, len)) in segs.iter().enumerate() {
        let mut c = s;
        while c < s + len {
            let c1 = (c + 64).min(s + len);
            let mut r = 0;
            while r < n_out {
                let r1 = (r + rows_per_block).min(n_out);
                blocks.push((j as u32, r as u32, r1 as u32, c as u32, c1 as u32));
                r = r1;
            }
            c = c1;
        }
    }
    blocks
}

/// Row ranges of about `rows` rows for the pool jobs of a matmul into `y` (`[_, n_out]`), as
/// their boundaries (`0 ..= n_out`), placed where every token's outputs cross a cache line: two
/// jobs then never write the same line. With boundaries at multiples of `rows` from 0, a buffer
/// that does not start on a line (a large `Vec` starts 16 bytes into one) has every job share a
/// line per token with each neighbour, and the jobs of a matmul store their outputs at the same
/// time: on 32 cores those stores took most of a grouped matmul of 32 tokens per expert.
#[cfg(target_arch = "x86_64")]
fn line_aligned_rows(y: *const f32, n_out: usize, rows: usize) -> Vec<usize> {
    let a = y as usize;
    // Rows from the start of a token's outputs to its first line boundary (the same for every
    // token when a token's outputs are whole lines).
    let off = if n_out.is_multiple_of(16) && a.is_multiple_of(4) {
        (64 - a % 64) % 64 / 4
    } else {
        0
    };
    let mut v = vec![0];
    let mut r = if off == 0 { rows } else { off };
    while r < n_out {
        v.push(r);
        r += rows;
    }
    v.push(n_out);
    v
}

/// Experts can share a token. Keep the original rows and the routing
/// map until a kernel or adapter actually needs the expanded f32 input.
pub(crate) enum GroupedInput<'a> {
    Contiguous(&'a [f32]),
    Routed {
        tokens: &'a [f32],
        width: usize,
        map: &'a [usize],
        expanded: std::cell::OnceCell<Scratch>,
    },
}

impl<'a> GroupedInput<'a> {
    pub(crate) fn routed(tokens: &'a [f32], width: usize, map: &'a [usize]) -> Self {
        assert!(width > 0 && tokens.len().is_multiple_of(width), "invalid routed shape");
        Self::Routed {
            tokens,
            width,
            map,
            expanded: Default::default(),
        }
    }

    fn rows(&self, n_in: usize) -> usize {
        match self {
            Self::Contiguous(x) => {
                assert!(n_in > 0 && x.len().is_multiple_of(n_in), "invalid grouped shape");
                x.len() / n_in
            }
            Self::Routed { width, map, .. } => {
                assert_eq!(*width, n_in, "routed width mismatch");
                map.len()
            }
        }
    }

    pub(crate) fn gathered(&self) -> &[f32] {
        match self {
            Self::Contiguous(x) => x,
            Self::Routed {
                tokens,
                width,
                map,
                expanded,
            } => expanded.get_or_init(|| {
                let width = *width;
                let mut xs = Scratch::new(map.len().checked_mul(width).expect("grouped input too large"));
                for_chunks(&mut xs, width, true, |i, row| {
                    row.copy_from_slice(&tokens[map[i] * width..(map[i] + 1) * width]);
                });
                xs
            }),
        }
    }
}

/// Every grouped kernel writes its segment through a shared raw output pointer.
/// Check disjointness before dispatch. Routed experts are already in row order,
/// so only a caller passing out-of-order segments needs a temporary and a sort.
fn check_groups(segs: &[(usize, usize)], n_out: usize, n_in: usize, x: &GroupedInput, y: &[f32]) -> usize {
    assert!(n_out > 0, "invalid grouped shape");
    let rows = x.rows(n_in);
    assert_eq!(rows.checked_mul(n_out), Some(y.len()), "grouped output shape mismatch");
    // The task list stores job indices and row and token endpoints as u32.
    assert!(
        segs.len().max(n_out).max(rows) <= u32::MAX as usize,
        "grouped shape exceeds task index range"
    );
    let mut end = 0;
    let mut ordered = true;
    for &(s, len) in segs {
        assert!(s <= rows && len <= rows - s, "grouped segment out of bounds");
        if len != 0 {
            ordered &= s >= end;
            end = s + len;
        }
    }
    if !ordered {
        let mut ranges: Vec<_> = segs.iter().copied().filter(|&(_, len)| len != 0).collect();
        ranges.sort_unstable();
        for pair in ranges.windows(2) {
            assert!(pair[0].0 + pair[0].1 <= pair[1].0, "overlapping grouped segments");
        }
    }
    n_out.checked_mul(n_in).expect("grouped weight dimensions overflow")
}

/// Grouped matmuls over row segments of one input (MoE experts, each with the tokens routed to
/// it): job `j` multiplies rows `segs[j].0 .. + segs[j].1` of `x` (`[_, n_in]`) by `ws[j]`
/// (`[n_out, n_in]`) into the same rows of `y` (`[_, n_out]`), all in one parallel region.
/// Segments are disjoint and may start and end on any row. Only the packed GEMM
/// panels are padded, so an expert with one token does not need eight input or output rows.
pub fn matmul_grouped(ws: &[&[u16]], segs: &[(usize, usize)], n_out: usize, n_in: usize, x: &[f32], y: &mut [f32]) {
    assert_eq!(ws.len(), segs.len());
    let size = check_groups(segs, n_out, n_in, &GroupedInput::Contiguous(x), y);
    assert!(ws.iter().all(|w| w.len() >= size), "short grouped weight matrix");
    let _timer = prof::start(Cat::Matmul);
    prof::add_bytes(ws.iter().zip(segs).filter(|(_, s)| s.1 > 0).map(|(w, _)| w.len() * 2).sum());
    let blocks = grouped_blocks(segs, n_out, n_in * 2, 16, pool::threads(), usize::MAX);
    let (xt, base) = pack_xt_grouped(x, segs, n_in);
    let yp = SendPtr(y.as_mut_ptr());
    pool::run(blocks.len(), &|b| {
        let (j, r0, r1, c0, c1) = blocks[b];
        let (c0, c1) = (c0 as usize, c1 as usize);
        unsafe {
            matmul_block(
                ws[j as usize],
                n_out,
                n_in,
                &x[c0 * n_in..c1 * n_in],
                Some(&xt[(base[j as usize] + c0 - segs[j as usize].0) * n_in..]),
                c1 - c0,
                r0 as usize,
                r1 as usize,
                yp.get().add(c0 * n_out),
            )
        }
    });
}

/// [`matmul_grouped`] with quantized weights.
pub fn matmul_quant_grouped<M: QMat>(ms: &[&M], segs: &[(usize, usize)], x: &[f32], y: &mut [f32]) {
    grouped_projections([ms], segs, &GroupedInput::Contiguous(x), [y])
}

/// One projection, or an expert's gate and up projections sharing the
/// same input. Pack the activations only once and let one pool region
/// distribute both projections over the same disjoint row blocks.
pub(crate) fn grouped_projections<M: QMat, const N: usize>(
    weights: [&[&M]; N],
    segs: &[(usize, usize)],
    x: &GroupedInput,
    mut ys: [&mut [f32]; N],
) {
    let ms = weights[0];
    let first = ms.first().expect("grouped matmul requires at least one matrix");
    let (n_out, n_in) = (first.n_out(), first.n_in());
    check_groups(segs, n_out, n_in, x, ys[0]);
    for (bank, y) in weights.iter().zip(&ys) {
        assert_eq!(bank.len(), segs.len());
        assert_eq!(y.len(), ys[0].len(), "grouped output shape mismatch");
        assert!(
            bank.iter().all(|m| m.n_in() == n_in && m.n_out() == n_out),
            "mismatched grouped matrix dimensions"
        );
    }
    // On SME the assignment of mixed kernels to blocks affects rounding.
    // Also retain independent choices for banks with unlike int8 support.
    if N > 1 {
        let has_i8 = |bank: &[&M]| bank.iter().all(|m| m.i8_layout().is_some());
        if prefill_kernel() == PrefillGemm::Sme || (i8_planes().is_some() && weights.iter().any(|w| has_i8(w) != has_i8(ms))) {
            for (bank, y) in weights.into_iter().zip(ys) {
                matmul_quant_grouped(bank, segs, x.gathered(), y);
            }
            return;
        }
    }
    let _timer = prof::start(Cat::Matmul);
    for bank in weights {
        prof::add_bytes(bank.iter().zip(segs).filter(|(_, s)| s.1 > 0).map(|(m, _)| m.bytes()).sum());
    }
    #[cfg(target_arch = "aarch64")]
    let rows = x.rows(n_in);
    #[cfg(target_arch = "aarch64")]
    if N == 1 && prefill_kernel() == PrefillGemm::Sme && sme::fits(n_in) {
        let x = x.gathered();
        let y = &mut *ys[0];
        // `Hybrid` / `Fast`: the int8 GEMM on the NEON units takes a share of the blocks (all
        // of them with `grouped_sme_share` 0), as in `matmul_quant_multi`.
        let selected = prefill_effective();
        let int8 = matches!(selected, PrefillGemm::Hybrid | PrefillGemm::Fast) && ms.iter().all(|m| m.i8_layout().is_some());
        let share = if int8 {
            grouped_sme_share(selected == PrefillGemm::Fast)
        } else {
            16
        };
        // (A share that is neither all nor nothing: the layout of a fixed thread count, as
        // in `matmul_quant_multi`.)
        let layout = if share == 0 || share == 16 {
            pool::threads()
        } else {
            HYBRID_LAYOUT_THREADS
        };
        let blocks = grouped_blocks(segs, n_out, (ms[0].bytes() / n_out).max(1), 32, layout, usize::MAX);
        let on_sme = |b: usize| share == 16 || b * share / 16 != (b + 1) * share / 16;
        // Each segment's tokens as their own 32-token panels (chunks of 64 tokens from the
        // segment start, so whole panels).
        let mut base = Vec::with_capacity(segs.len() + 1);
        let mut tiles = 0;
        for &(_, len) in segs {
            base.push(tiles);
            tiles += len.div_ceil(32);
        }
        base.push(tiles);
        let xt = if share > 0 {
            let mut xt = vec![0f32; tiles * 32 * n_in];
            let xp = SendPtr(xt.as_mut_ptr());
            pool::run(tiles, &|i| {
                let j = base.partition_point(|&b| b <= i) - 1;
                let (s, len) = segs[j];
                let k = i - base[j];
                // SAFETY: each panel is written by one task; rows past the segment are not read.
                unsafe {
                    sme::pack32(
                        x.as_ptr().add((s + 32 * k) * n_in),
                        n_in,
                        (len - 32 * k).min(32),
                        n_in,
                        xp.get().add(i * 32 * n_in),
                    )
                }
            });
            xt
        } else {
            Vec::new()
        };
        let xa = int8.then(|| i8gemm::I8Act::new(x, rows, n_in, if selected == PrefillGemm::Hybrid { 2 } else { 1 }));
        // The int8 blocks skip a segment's trailing zero rows (its padding: their outputs are
        // zero whatever the weights) and store zeros there.
        let ends: Vec<usize> = segs
            .iter()
            .map(|&(s, len)| {
                let mut e = s + len;
                while e > s && x[(e - 1) * n_in..e * n_in].iter().all(|&v| v == 0.0) {
                    e -= 1;
                }
                e
            })
            .collect();
        let yp = SendPtr(y.as_mut_ptr());
        let run = |b: usize| {
            let (j, r0, r1, c0, c1) = blocks[b];
            let (s, _) = segs[j as usize];
            let m = ms[j as usize];
            let (r0, r1, c0, c1) = (r0 as usize, r1 as usize, c0 as usize, c1 as usize);
            if on_sme(b) {
                let xs = &xt[base[j as usize] * 32 * n_in..base[j as usize + 1] * 32 * n_in];
                unsafe { sme::gemm_rows(m, xs, c0 - s, c1 - s, r0, r1, yp.get().add(s * n_out)) }
            } else {
                let e = ends[j as usize].clamp(c0, c1);
                unsafe { i8gemm::gemm_rows(m, xa.as_ref().unwrap(), c0, e, r0, r1, yp.get()) }
                for c in e..c1 {
                    // SAFETY: this block owns rows r0..r1 of these tokens.
                    unsafe { std::ptr::write_bytes(yp.get().add(c * n_out + r0), 0, r1 - r0) }
                }
            }
        };
        if share == 16 || share == 0 {
            pool::run(blocks.len(), &run);
        } else {
            let (sq, nq): (Vec<usize>, Vec<usize>) = (0..blocks.len()).partition(|&b| on_sme(b));
            two_queues(&sq, &nq, &run);
        }
        return;
    }
    // SAFETY: check_groups verified disjoint segments and all shapes
    // match. Each job owns one projection and one block of that output.
    let outputs = ys.each_mut().map(|y| SendPtr(y.as_mut_ptr()));
    // x86-64 with AVX-512 VNNI or AVX-VNNI, the int8 GEMMs: each segment's tokens in int8 groups of 16 of their own
    // (segments start on any row), jobs of the int8 GEMM's rows and tokens within a
    // segment; a segment's trailing zero rows (its padding) are skipped and get zeros.
    #[cfg(target_arch = "x86_64")]
    if let Some(np) = i8_planes().filter(|_| n_in.is_multiple_of(crate::quant::QBLOCK) && ms.iter().all(|m| m.i8_layout().is_some())) {
        let x = x.gathered();
        let live: Vec<(usize, usize)> = segs
            .iter()
            .map(|&(s, len)| {
                let mut e = s + len;
                while e > s && x[(e - 1) * n_in..e * n_in].iter().all(|&v| v == 0.0) {
                    e -= 1;
                }
                (s, e - s)
            })
            .collect();
        let sums = i8gemm::Sums::for_layouts(weights.iter().flat_map(|w| w.iter()).filter_map(|m| m.i8_layout()));
        let (xa, base) = i8gemm::I8Act::segments(x, n_in, &live, np, sums);
        let (jr, jt, _, _) = i8gemm::tuning();
        // Each allocation may start at a different cache line offset.
        let starts = outputs.map(|y| line_aligned_rows(y.get(), n_out, jr));
        let mut jobs = Vec::new();
        for (j, &(_, len)) in live.iter().enumerate() {
            for c in (0..len).step_by(jt) {
                for (p, bounds) in starts.iter().enumerate() {
                    for r in bounds.windows(2) {
                        jobs.push((p, j as u32, r[0] as u32, r[1] as u32, c as u32));
                    }
                }
            }
        }
        pool::run(jobs.len(), &|b| {
            let (p, j, r0, r1, c) = jobs[b];
            let (j, r0, r1, c) = (j as usize, r0 as usize, r1 as usize, c as usize);
            let (s, len) = live[j];
            let c1 = (c + jt).min(len);
            // SAFETY: `i8_planes` checked the CPU; each job owns rows r0..r1 of its tokens.
            unsafe { i8gemm::gemm_rows_at(weights[p][j], &xa, base[j] + c, base[j] + c1, r0, r1, outputs[p].get(), s + c) }
        });
        for (&(s, len), &(_, n)) in segs.iter().zip(&live) {
            for y in &mut ys {
                y[(s + n) * n_out..(s + len) * n_out].fill(0.0);
            }
        }
        return;
    }
    // The blocked NEON GEMM visits each row once per column block and
    // keeps partial sums for every row of the job. Limit how far it
    // strides through an expert before revisiting its earliest rows.
    // Shorter jobs also share experts with many tokens across cores.
    #[cfg(target_arch = "aarch64")]
    let planes = i8_planes().filter(|_| ms.iter().all(|m| m.i8_layout().is_some()));
    let max_bytes = usize::MAX;
    #[cfg(target_arch = "aarch64")]
    let max_bytes = if planes.is_none() && gemm_tuning().is_some() {
        192 * 1024
    } else {
        max_bytes
    };
    let blocks = grouped_blocks(segs, n_out, (ms[0].bytes() / n_out).max(1), 16, pool::threads(), max_bytes);
    #[cfg(target_arch = "aarch64")]
    if let Some(np) = planes {
        let xa = i8gemm::I8Act::grouped(x, rows, n_in, np, segs);
        pool::run(blocks.len() * N, &|b| {
            let p = b % N;
            let (j, r0, r1, c0, c1) = blocks[b / N];
            let m = weights[p][j as usize];
            unsafe { i8gemm::gemm_rows(m, &xa, c0 as usize, c1 as usize, r0 as usize, r1 as usize, outputs[p].get()) }
        });
        return;
    }
    let x = x.gathered();
    let (xt, base) = pack_xt_grouped(x, segs, n_in);
    pool::run(blocks.len() * N, &|b| {
        let p = b % N;
        let (j, r0, r1, c0, c1) = blocks[b / N];
        let (c0, c1) = (c0 as usize, c1 as usize);
        unsafe {
            matmul_quant_block_prefill(
                weights[p][j as usize],
                &x[c0 * n_in..c1 * n_in],
                &xt[(base[j as usize] + c0 - segs[j as usize].0) * n_in..],
                c1 - c0,
                r0 as usize,
                r1 as usize,
                outputs[p].get().add(c0 * n_out),
            )
        }
    });
}

/// When the weights split into too few row blocks to occupy the pool (small matrices over many
/// tokens: convolutions, attention products), also split the tokens, in whole TN-token tiles.
/// Returns the number of token chunks and their length.
fn token_split(row_blocks: usize, t: usize, nthreads: usize) -> (usize, usize) {
    if t < 64 || row_blocks >= nthreads * 2 {
        return (1, t);
    }
    let chunks = (nthreads * 3).div_ceil(row_blocks).min(t / 32).max(1);
    let len = t.div_ceil(chunks).next_multiple_of(TN);
    (t.div_ceil(len), len)
}

/// Tokens per prefill GEMM tile (8 rows x 8 tokens = 16 accumulators; 12 tokens measured slower, register pressure).
pub const TN: usize = 8;

/// Packs `x` ([t, n_in]) into token tiles of TN: `xt[tile][k][c] = x[tile*TN + c][k]`, zero padded.
fn pack_xt(x: &[f32], t: usize, n_in: usize) -> Scratch {
    pack_panels(x, t.div_ceil(TN), n_in, |tile| (tile * TN, (t - tile * TN).min(TN)))
}

/// Each segment needs its own last panel. Return its starting row in the packed
/// array; jobs start a multiple of TN rows from the beginning of their segment.
fn pack_xt_grouped(x: &[f32], segs: &[(usize, usize)], n_in: usize) -> (Scratch, Vec<usize>) {
    let mut panels = Vec::new();
    let mut base = Vec::with_capacity(segs.len());
    for &(s, len) in segs {
        base.push(panels.len() * TN);
        panels.extend((0..len).step_by(TN).map(|c| (s + c, (len - c).min(TN))));
    }
    let xt = pack_panels(x, panels.len(), n_in, |i| panels[i]);
    (xt, base)
}

fn pack_panels(x: &[f32], tiles: usize, n_in: usize, panel: impl Fn(usize) -> (usize, usize) + Sync) -> Scratch {
    // A reused buffer: every tile is written whole, its padding as zeros.
    let mut xt = Scratch::new(tiles * n_in * TN);
    for_chunks(&mut xt, n_in * TN, true, |tile, dst| {
        let (start, len) = panel(tile);
        let src = &x[start * n_in..(start + len) * n_in];
        #[cfg(target_arch = "x86_64")]
        if n_in.is_multiple_of(8) && simd::avx2() {
            // SAFETY: AVX2 detected. The source has len <= TN whole rows,
            // and the destination is a complete panel, including its padding.
            return unsafe { simd::pack_panel(src, dst, n_in) };
        }
        #[cfg(target_arch = "aarch64")]
        if len > 1 && n_in.is_multiple_of(4) {
            // SAFETY: whole vectors, and the same panel bounds as above.
            return unsafe { simd::pack_panel(src, dst, n_in) };
        }
        if len < TN {
            dst.fill(0.0);
        }
        for (c, row) in src.chunks_exact(n_in).enumerate() {
            for k in 0..n_in {
                dst[k * TN + c] = row[k];
            }
        }
    });
    xt
}

#[cfg(target_arch = "x86_64")]
#[path = "kernels_x86.rs"]
pub mod simd;

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[path = "kernels_wasm.rs"]
pub mod simd;

#[cfg(target_arch = "aarch64")]
pub mod simd {
    use std::arch::aarch64::*;

    /// Pack up to eight input rows, transposing four columns per step.
    pub(super) unsafe fn pack_panel(src: &[f32], dst: &mut [f32], n_in: usize) {
        debug_assert!(n_in.is_multiple_of(4) && src.len() <= 8 * n_in && dst.len() == 8 * n_in);
        for k in (0..n_in).step_by(4) {
            let rows: [_; 8] = std::array::from_fn(|c| {
                if c * n_in < src.len() {
                    vld1q_f32(src.as_ptr().add(c * n_in + k))
                } else {
                    vdupq_n_f32(0.0)
                }
            });
            // Store columns by interleaving four pairs, rows (0, 4) through (3, 7).
            let p = dst.as_mut_ptr().add(8 * k);
            vst4q_f32(
                p,
                float32x4x4_t(
                    vzip1q_f32(rows[0], rows[4]),
                    vzip1q_f32(rows[1], rows[5]),
                    vzip1q_f32(rows[2], rows[6]),
                    vzip1q_f32(rows[3], rows[7]),
                ),
            );
            vst4q_f32(
                p.add(16),
                float32x4x4_t(
                    vzip2q_f32(rows[0], rows[4]),
                    vzip2q_f32(rows[1], rows[5]),
                    vzip2q_f32(rows[2], rows[6]),
                    vzip2q_f32(rows[3], rows[7]),
                ),
            );
        }
    }

    pub trait Load8: Copy {
        unsafe fn load8(p: *const Self) -> (float32x4_t, float32x4_t);
    }
    impl Load8 for u16 {
        #[inline(always)]
        unsafe fn load8(p: *const u16) -> (float32x4_t, float32x4_t) {
            let w = vld1q_u16(p);
            let z = vdupq_n_u16(0);
            (vreinterpretq_f32_u16(vzip1q_u16(z, w)), vreinterpretq_f32_u16(vzip2q_u16(z, w)))
        }
    }
    impl Load8 for f32 {
        #[inline(always)]
        unsafe fn load8(p: *const f32) -> (float32x4_t, float32x4_t) {
            (vld1q_f32(p), vld1q_f32(p.add(4)))
        }
    }

    /// Dot products of R weight rows against TC activation rows.
    /// Each iteration consumes 8*G elements per row; A independent accumulators per output
    /// hide FMA latency. `n` must be a multiple of 8*G.
    #[inline(always)]
    pub unsafe fn kernel<W: Load8, const R: usize, const TC: usize, const G: usize, const A: usize>(
        w: *const W,
        ws: usize,
        x: *const f32,
        xs: usize,
        n: usize,
    ) -> [[f32; TC]; R] {
        let zero = vdupq_n_f32(0.0);
        let mut acc = [[[zero; A]; TC]; R];
        let mut i = 0;
        while i < n {
            let mut wv = [[(zero, zero); G]; R];
            for r in 0..R {
                for g in 0..G {
                    wv[r][g] = W::load8(w.add(r * ws + i + 8 * g));
                }
            }
            for c in 0..TC {
                for g in 0..G {
                    let xl = vld1q_f32(x.add(c * xs + i + 8 * g));
                    let xh = vld1q_f32(x.add(c * xs + i + 8 * g + 4));
                    for r in 0..R {
                        acc[r][c][(2 * g) % A] = vfmaq_f32(acc[r][c][(2 * g) % A], wv[r][g].0, xl);
                        acc[r][c][(2 * g + 1) % A] = vfmaq_f32(acc[r][c][(2 * g + 1) % A], wv[r][g].1, xh);
                    }
                }
            }
            i += 8 * G;
        }
        let mut out = [[0f32; TC]; R];
        for r in 0..R {
            for c in 0..TC {
                let mut s = acc[r][c][0];
                for a in 1..A {
                    s = vaddq_f32(s, acc[r][c][a]);
                }
                out[r][c] = vaddvq_f32(s);
            }
        }
        out
    }

    /// Runs the kernel over every R-row group in `r0..r1` (the count must be a multiple of R)
    /// for tokens `c0..c0+TC`, storing to `y[(c0+c)*n_out + r]`. Kept out of line so each tile
    /// shape gets its own register allocation.
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn run_tiles<W: Load8, const R: usize, const TC: usize, const G: usize, const A: usize>(
        w: *const W,
        n_in: usize,
        x: *const f32,
        y: *mut f32,
        n_out: usize,
        r0: usize,
        r1: usize,
        c0: usize,
    ) {
        let mut r = r0;
        while r + R <= r1 {
            let o = kernel::<W, R, TC, G, A>(w.add(r * n_in), n_in, x.add(c0 * n_in), n_in, n_in);
            for rr in 0..R {
                for c in 0..TC {
                    *y.add((c0 + c) * n_out + r + rr) = o[rr][c];
                }
            }
            r += R;
        }
    }

    /// [`kernel`]`::<W, R, TC, 4, 8>` (the one-token layout: accumulator `a` of a row and
    /// token takes the products of elements `32 k + 4 a .. + 4`, in the order of `k`, and the
    /// eight are summed from 0 to 7), bit for bit, with fewer registers: each segment of the
    /// rows is walked `4 / GP` times, each walk feeding only `2 GP` of the accumulators (kept in
    /// memory between walks and segments, every one in the order of `k`). The walks after the
    /// first read the segment from the L1 cache, so the weights still stream once, and the
    /// accumulators of more rows and tokens fit in the registers at once.
    #[inline(always)]
    pub unsafe fn kernel_split<W: Load8, const R: usize, const TC: usize, const GP: usize>(
        w: *const W,
        ws: usize,
        x: *const f32,
        xs: usize,
        n: usize,
    ) -> [[f32; TC]; R] {
        let zero = vdupq_n_f32(0.0);
        // The eight accumulators of each row and token, between column segments.
        let mut st = [[[zero; 8]; TC]; R];
        // Rows of up to 2048 in one segment, longer ones in segments of 512: the tokens' inputs
        // of a segment then stay in the L1 cache over the walks (measured: one segment for 1280,
        // 512 for 5120 to 14336 wide rows).
        let seg = if n <= 2048 { n } else { 512 };
        let mut k0 = 0;
        while k0 < n {
            let k1 = (k0 + seg).min(n);
            for p in 0..4 / GP {
                let off = 8 * GP * p;
                let mut acc = [[[(zero, zero); GP]; TC]; R];
                for r in 0..R {
                    for c in 0..TC {
                        for g in 0..GP {
                            acc[r][c][g] = (st[r][c][2 * GP * p + 2 * g], st[r][c][2 * GP * p + 2 * g + 1]);
                        }
                    }
                }
                let mut i = k0;
                while i < k1 {
                    let mut wv = [[(zero, zero); GP]; R];
                    for r in 0..R {
                        for g in 0..GP {
                            wv[r][g] = W::load8(w.add(r * ws + i + off + 8 * g));
                        }
                    }
                    for c in 0..TC {
                        for g in 0..GP {
                            let xl = vld1q_f32(x.add(c * xs + i + off + 8 * g));
                            let xh = vld1q_f32(x.add(c * xs + i + off + 8 * g + 4));
                            for r in 0..R {
                                acc[r][c][g].0 = vfmaq_f32(acc[r][c][g].0, wv[r][g].0, xl);
                                acc[r][c][g].1 = vfmaq_f32(acc[r][c][g].1, wv[r][g].1, xh);
                            }
                        }
                    }
                    i += 32;
                }
                for r in 0..R {
                    for c in 0..TC {
                        for g in 0..GP {
                            st[r][c][2 * GP * p + 2 * g] = acc[r][c][g].0;
                            st[r][c][2 * GP * p + 2 * g + 1] = acc[r][c][g].1;
                        }
                    }
                }
            }
            k0 = k1;
        }
        let mut out = [[0f32; TC]; R];
        for r in 0..R {
            for c in 0..TC {
                let mut s = st[r][c][0];
                for a in 1..8 {
                    s = vaddq_f32(s, st[r][c][a]);
                }
                out[r][c] = vaddvq_f32(s);
            }
        }
        out
    }

    /// [`run_tiles`] on [`kernel_split`].
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn run_tiles_split<W: Load8, const R: usize, const TC: usize, const GP: usize>(
        w: *const W,
        n_in: usize,
        x: *const f32,
        y: *mut f32,
        n_out: usize,
        r0: usize,
        r1: usize,
        c0: usize,
    ) {
        let mut r = r0;
        while r + R <= r1 {
            let o = kernel_split::<W, R, TC, GP>(w.add(r * n_in), n_in, x.add(c0 * n_in), n_in, n_in);
            for rr in 0..R {
                for c in 0..TC {
                    *y.add((c0 + c) * n_out + r + rr) = o[rr][c];
                }
            }
            r += R;
        }
    }

    /// Loads 4 consecutive weights (or one) as f32.
    pub trait LoadW4: Copy {
        unsafe fn load4(p: *const Self) -> float32x4_t;
        unsafe fn load1(p: *const Self) -> f32;
    }
    impl LoadW4 for u16 {
        #[inline(always)]
        unsafe fn load4(p: *const u16) -> float32x4_t {
            vreinterpretq_f32_u32(vshll_n_u16::<16>(vld1_u16(p)))
        }
        #[inline(always)]
        unsafe fn load1(p: *const u16) -> f32 {
            super::bf16_to_f32(*p)
        }
    }
    impl LoadW4 for f32 {
        #[inline(always)]
        unsafe fn load4(p: *const f32) -> float32x4_t {
            vld1q_f32(p)
        }
        #[inline(always)]
        unsafe fn load1(p: *const f32) -> f32 {
            *p
        }
    }

    /// Prefill GEMM micro-kernel: 8 weight rows (row-major, starting at `w`) times TN=8 tokens
    /// from a packed panel `xt` (`[n_in][8]`). Weights are loaded 4 at a time and broadcast by lane
    /// (the last `n_in % 4` one at a time); accumulators are vectors over tokens. Stores rows
    /// `rb..rb+8` for tokens `c0..c0+c_valid`.
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gemm_8x8<W: LoadW4>(
        w: *const W,
        n_in: usize,
        xt: *const f32,
        y: *mut f32,
        n_out: usize,
        rb: usize,
        c0: usize,
        c_valid: usize,
    ) {
        let zero = vdupq_n_f32(0.0);
        let mut acc = [[zero; 2]; 8];
        let mut k = 0;
        let n4 = n_in / 4 * 4;
        while k < n4 {
            let xp = xt.add(k * 8);
            let x0a = vld1q_f32(xp);
            let x0b = vld1q_f32(xp.add(4));
            let x1a = vld1q_f32(xp.add(8));
            let x1b = vld1q_f32(xp.add(12));
            let x2a = vld1q_f32(xp.add(16));
            let x2b = vld1q_f32(xp.add(20));
            let x3a = vld1q_f32(xp.add(24));
            let x3b = vld1q_f32(xp.add(28));
            for r in 0..8 {
                let wq = W::load4(w.add(r * n_in + k));
                acc[r][0] = vfmaq_laneq_f32::<0>(acc[r][0], x0a, wq);
                acc[r][1] = vfmaq_laneq_f32::<0>(acc[r][1], x0b, wq);
                acc[r][0] = vfmaq_laneq_f32::<1>(acc[r][0], x1a, wq);
                acc[r][1] = vfmaq_laneq_f32::<1>(acc[r][1], x1b, wq);
                acc[r][0] = vfmaq_laneq_f32::<2>(acc[r][0], x2a, wq);
                acc[r][1] = vfmaq_laneq_f32::<2>(acc[r][1], x2b, wq);
                acc[r][0] = vfmaq_laneq_f32::<3>(acc[r][0], x3a, wq);
                acc[r][1] = vfmaq_laneq_f32::<3>(acc[r][1], x3b, wq);
            }
            k += 4;
        }
        // A width that is not a multiple of 4 (small float-stored matrices): a 4-wide step would
        // read the next row's weights and the next tile's activations.
        while k < n_in {
            let xa = vld1q_f32(xt.add(k * 8));
            let xb = vld1q_f32(xt.add(k * 8 + 4));
            for r in 0..8 {
                let wv = W::load1(w.add(r * n_in + k));
                acc[r][0] = vfmaq_n_f32(acc[r][0], xa, wv);
                acc[r][1] = vfmaq_n_f32(acc[r][1], xb, wv);
            }
            k += 1;
        }
        let mut tmp = [0f32; 8];
        for r in 0..8 {
            vst1q_f32(tmp.as_mut_ptr(), acc[r][0]);
            vst1q_f32(tmp.as_mut_ptr().add(4), acc[r][1]);
            for c in 0..c_valid {
                *y.add((c0 + c) * n_out + rb + r) = tmp[c];
            }
        }
    }

    /// Q8 dot products of R quantized rows (int8 + per-32 scales) with one quantized activation row.
    /// Four blocks (128 weights) per step: SDOT into int32, pairwise-add into one vector of block
    /// sums, convert, and FMA with the product of weight and activation scales.
    #[inline(never)]
    pub unsafe fn q8_dot_rows<const R: usize>(q: *const i8, s: *const f32, n_in: usize, xq: *const i8, xs: *const f32) -> [f32; R] {
        let bpr = n_in / 32;
        let zero = vdupq_n_s32(0);
        let mut accf = [vdupq_n_f32(0.0); R];
        let mut b = 0;
        while b + 4 <= bpr {
            let k = b * 32;
            let x0 = vld1q_s8(xq.add(k));
            let x1 = vld1q_s8(xq.add(k + 16));
            let x2 = vld1q_s8(xq.add(k + 32));
            let x3 = vld1q_s8(xq.add(k + 48));
            let x4 = vld1q_s8(xq.add(k + 64));
            let x5 = vld1q_s8(xq.add(k + 80));
            let x6 = vld1q_s8(xq.add(k + 96));
            let x7 = vld1q_s8(xq.add(k + 112));
            let sxv = vld1q_f32(xs.add(b));
            for r in 0..R {
                let wp = q.add(r * n_in + k);
                let a0 = sdot(sdot(zero, vld1q_s8(wp), x0), vld1q_s8(wp.add(16)), x1);
                let a1 = sdot(sdot(zero, vld1q_s8(wp.add(32)), x2), vld1q_s8(wp.add(48)), x3);
                let a2 = sdot(sdot(zero, vld1q_s8(wp.add(64)), x4), vld1q_s8(wp.add(80)), x5);
                let a3 = sdot(sdot(zero, vld1q_s8(wp.add(96)), x6), vld1q_s8(wp.add(112)), x7);
                let sums = vpaddq_s32(vpaddq_s32(a0, a1), vpaddq_s32(a2, a3));
                let swv = vld1q_f32(s.add(r * bpr + b));
                accf[r] = vfmaq_f32(accf[r], vcvtq_f32_s32(sums), vmulq_f32(swv, sxv));
            }
            b += 4;
        }
        let mut out = [0f32; R];
        for r in 0..R {
            out[r] = vaddvq_f32(accf[r]);
        }
        while b < bpr {
            let k = b * 32;
            let x0 = vld1q_s8(xq.add(k));
            let x1 = vld1q_s8(xq.add(k + 16));
            let sx = *xs.add(b);
            for r in 0..R {
                let wp = q.add(r * n_in + k);
                let a = sdot(sdot(zero, vld1q_s8(wp), x0), vld1q_s8(wp.add(16)), x1);
                out[r] += vaddvq_s32(a) as f32 * *s.add(r * bpr + b) * sx;
            }
            b += 1;
        }
        out
    }

    /// Q8 decode for one token: rows `r0..r1` of `m` against activation row (`xq`, `xs`), into `y[r]`.
    pub unsafe fn q8_rows_t1(m: &super::QMatrix, xq: *const i8, xs: *const f32, y: *mut f32, r0: usize, r1: usize) {
        let n_in = m.n_in;
        let bpr = n_in / 32;
        let mut r = r0;
        while r + 2 <= r1 {
            let o = q8_dot_rows::<2>(m.q.as_ptr().add(r * n_in), m.scales.as_ptr().add(r * bpr), n_in, xq, xs);
            *y.add(r) = o[0];
            *y.add(r + 1) = o[1];
            r += 2;
        }
        if r < r1 {
            let o = q8_dot_rows::<1>(m.q.as_ptr().add(r * n_in), m.scales.as_ptr().add(r * bpr), n_in, xq, xs);
            *y.add(r) = o[0];
        }
    }

    /// SDOT: each 32-bit lane of `acc` gains the dot product of four int8 pairs from `a` and `b`.
    /// Inline asm rather than `vdotq_s32`: the intrinsic is stable only from Rust 1.98 (MSRV is
    /// 1.95), and it is not inlined into code built without the `dotprod` target feature (the
    /// default for the iOS and Android targets), where every call would go out of line.
    #[inline(always)]
    pub unsafe fn sdot(acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
        let mut r = acc;
        std::arch::asm!(
            ".arch_extension dotprod",
            "sdot {r:v}.4s, {a:v}.16b, {b:v}.16b",
            r = inout(vreg) r,
            a = in(vreg) a,
            b = in(vreg) b,
            options(pure, nomem, nostack)
        );
        r
    }

    /// Four f16 values -> f32 (FCVTL; the intrinsic is not stable yet).
    #[inline(always)]
    pub unsafe fn f16x4_to_f32(p: *const u16) -> float32x4_t {
        let h = vld1_u16(p);
        let r: float32x4_t;
        std::arch::asm!("fcvtl {r:v}.4s, {h:v}.4h", r = out(vreg) r, h = in(vreg) h, options(pure, nomem, nostack));
        r
    }

    /// Q4_0 dot products of R rows with one quantized activation row. Nibbles are used
    /// unsigned (0..15) in SDOT and the +8 offset is folded in via the block sums of x.
    #[inline(never)]
    pub unsafe fn q4_dot_rows<const R: usize>(
        q: *const u8,
        s: *const u16,
        n_in: usize,
        xq: *const i8,
        xs: *const f32,
        xsums: *const i32,
    ) -> [f32; R] {
        let bpr = n_in / 32;
        let half_row = n_in / 2;
        let zero = vdupq_n_s32(0);
        let m0f = vdupq_n_u8(0x0F);
        let mut accf = [vdupq_n_f32(0.0); R];
        let mut b = 0;
        while b + 4 <= bpr {
            let k = b * 32;
            let x0 = vld1q_s8(xq.add(k));
            let x1 = vld1q_s8(xq.add(k + 16));
            let x2 = vld1q_s8(xq.add(k + 32));
            let x3 = vld1q_s8(xq.add(k + 48));
            let x4 = vld1q_s8(xq.add(k + 64));
            let x5 = vld1q_s8(xq.add(k + 80));
            let x6 = vld1q_s8(xq.add(k + 96));
            let x7 = vld1q_s8(xq.add(k + 112));
            let sxv = vld1q_f32(xs.add(b));
            let xoff = vshlq_n_s32::<3>(vld1q_s32(xsums.add(b)));
            for r in 0..R {
                let wp = q.add(r * half_row + b * 16);
                macro_rules! blk {
                    ($i:expr, $xa:expr, $xb:expr) => {{
                        let v = vld1q_u8(wp.add(16 * $i));
                        let lo = vreinterpretq_s8_u8(vandq_u8(v, m0f));
                        let hi = vreinterpretq_s8_u8(vshrq_n_u8::<4>(v));
                        sdot(sdot(zero, lo, $xa), hi, $xb)
                    }};
                }
                let a0 = blk!(0, x0, x1);
                let a1 = blk!(1, x2, x3);
                let a2 = blk!(2, x4, x5);
                let a3 = blk!(3, x6, x7);
                let sums = vsubq_s32(vpaddq_s32(vpaddq_s32(a0, a1), vpaddq_s32(a2, a3)), xoff);
                let swv = f16x4_to_f32(s.add(r * bpr + b));
                accf[r] = vfmaq_f32(accf[r], vcvtq_f32_s32(sums), vmulq_f32(swv, sxv));
            }
            b += 4;
        }
        let mut out = [0f32; R];
        for r in 0..R {
            out[r] = vaddvq_f32(accf[r]);
        }
        while b < bpr {
            let k = b * 32;
            let x0 = vld1q_s8(xq.add(k));
            let x1 = vld1q_s8(xq.add(k + 16));
            let sx = *xs.add(b);
            let xoff = 8 * *xsums.add(b);
            for r in 0..R {
                let v = vld1q_u8(q.add(r * half_row + b * 16));
                let lo = vreinterpretq_s8_u8(vandq_u8(v, m0f));
                let hi = vreinterpretq_s8_u8(vshrq_n_u8::<4>(v));
                let a = sdot(sdot(zero, lo, x0), hi, x1);
                let sum = vaddvq_s32(a) - xoff;
                out[r] += sum as f32 * crate::quant::f16_to_f32(*s.add(r * bpr + b)) * sx;
            }
            b += 1;
        }
        out
    }

    /// Q4 decode for one token: rows `r0..r1` of `m` against activation row, into `y[r]`.
    pub unsafe fn q4_rows_t1(m: &super::Q4Matrix, xq: *const i8, xs: *const f32, xsums: *const i32, y: *mut f32, r0: usize, r1: usize) {
        let n_in = m.n_in;
        let bpr = n_in / 32;
        let mut r = r0;
        while r + 2 <= r1 {
            let o = q4_dot_rows::<2>(m.q.as_ptr().add(r * n_in / 2), m.scales.as_ptr().add(r * bpr), n_in, xq, xs, xsums);
            *y.add(r) = o[0];
            *y.add(r + 1) = o[1];
            r += 2;
        }
        if r < r1 {
            let o = q4_dot_rows::<1>(m.q.as_ptr().add(r * n_in / 2), m.scales.as_ptr().add(r * bpr), n_in, xq, xs, xsums);
            *y.add(r) = o[0];
        }
    }

    /// Q8: R weight rows against TC quantized activation rows (token stride `n_in`), reading each
    /// weight block once and each activation vector once per R rows. Used for short multi-token
    /// passes (speculative verification).
    #[inline(never)]
    pub unsafe fn q8_dot_rows_tc<const R: usize, const TC: usize>(
        q: *const i8,
        s: *const f32,
        n_in: usize,
        xq: *const i8,
        xs: *const f32,
    ) -> [[f32; TC]; R] {
        let bpr = n_in / 32;
        let zero = vdupq_n_s32(0);
        let mut accf = [[vdupq_n_f32(0.0); TC]; R];
        let mut b = 0;
        while b + 4 <= bpr {
            let k = b * 32;
            let mut xv = [[vdupq_n_s8(0); 8]; TC];
            for c in 0..TC {
                let xp = xq.add(c * n_in + k);
                for i in 0..8 {
                    xv[c][i] = vld1q_s8(xp.add(16 * i));
                }
            }
            for r in 0..R {
                let wp = q.add(r * n_in + k);
                let w0 = vld1q_s8(wp);
                let w1 = vld1q_s8(wp.add(16));
                let w2 = vld1q_s8(wp.add(32));
                let w3 = vld1q_s8(wp.add(48));
                let w4 = vld1q_s8(wp.add(64));
                let w5 = vld1q_s8(wp.add(80));
                let w6 = vld1q_s8(wp.add(96));
                let w7 = vld1q_s8(wp.add(112));
                let swv = vld1q_f32(s.add(r * bpr + b));
                for c in 0..TC {
                    let x = &xv[c];
                    let a0 = sdot(sdot(zero, w0, x[0]), w1, x[1]);
                    let a1 = sdot(sdot(zero, w2, x[2]), w3, x[3]);
                    let a2 = sdot(sdot(zero, w4, x[4]), w5, x[5]);
                    let a3 = sdot(sdot(zero, w6, x[6]), w7, x[7]);
                    let sums = vpaddq_s32(vpaddq_s32(a0, a1), vpaddq_s32(a2, a3));
                    let sxv = vld1q_f32(xs.add(c * bpr + b));
                    accf[r][c] = vfmaq_f32(accf[r][c], vcvtq_f32_s32(sums), vmulq_f32(swv, sxv));
                }
            }
            b += 4;
        }
        let mut out = [[0f32; TC]; R];
        for r in 0..R {
            for c in 0..TC {
                out[r][c] = vaddvq_f32(accf[r][c]);
            }
        }
        while b < bpr {
            let k = b * 32;
            for r in 0..R {
                let w0 = vld1q_s8(q.add(r * n_in + k));
                let w1 = vld1q_s8(q.add(r * n_in + k + 16));
                let sw = *s.add(r * bpr + b);
                for c in 0..TC {
                    let xp = xq.add(c * n_in + k);
                    let a = sdot(sdot(zero, w0, vld1q_s8(xp)), w1, vld1q_s8(xp.add(16)));
                    out[r][c] += vaddvq_s32(a) as f32 * sw * *xs.add(c * bpr + b);
                }
            }
            b += 1;
        }
        out
    }

    /// Q4_0: one weight row against TC quantized activation rows (token stride `n_in`) with the
    /// row's four blocks per step unpacked once into registers and each token's activations
    /// streamed from L1 (`q4_dot_rows_tc` holds all tokens' activations instead and spills past
    /// two tokens). Every token's operations are `q4_dot_rows`'s, so results are bit-identical
    /// to it. (The int8 format gains nothing from this: its blocks need no unpacking.)
    #[inline(always)]
    pub unsafe fn q4_dot_cols<const TC: usize>(
        q: *const u8,
        s: *const u16,
        n_in: usize,
        xq: *const i8,
        xs: *const f32,
        xsums: *const i32,
    ) -> [f32; TC] {
        let bpr = n_in / 32;
        let zero = vdupq_n_s32(0);
        let m0f = vdupq_n_u8(0x0F);
        let mut accf = [vdupq_n_f32(0.0); TC];
        let mut b = 0;
        while b + 4 <= bpr {
            let k = b * 32;
            let mut w = [vdupq_n_s8(0); 8];
            for i in 0..4 {
                let v = vld1q_u8(q.add(b * 16 + 16 * i));
                w[2 * i] = vreinterpretq_s8_u8(vandq_u8(v, m0f));
                w[2 * i + 1] = vreinterpretq_s8_u8(vshrq_n_u8::<4>(v));
            }
            let swv = f16x4_to_f32(s.add(b));
            for (c, acc) in accf.iter_mut().enumerate() {
                let xp = xq.add(c * n_in + k);
                let a0 = sdot(sdot(zero, w[0], vld1q_s8(xp)), w[1], vld1q_s8(xp.add(16)));
                let a1 = sdot(sdot(zero, w[2], vld1q_s8(xp.add(32))), w[3], vld1q_s8(xp.add(48)));
                let a2 = sdot(sdot(zero, w[4], vld1q_s8(xp.add(64))), w[5], vld1q_s8(xp.add(80)));
                let a3 = sdot(sdot(zero, w[6], vld1q_s8(xp.add(96))), w[7], vld1q_s8(xp.add(112)));
                let xoff = vshlq_n_s32::<3>(vld1q_s32(xsums.add(c * bpr + b)));
                let sums = vsubq_s32(vpaddq_s32(vpaddq_s32(a0, a1), vpaddq_s32(a2, a3)), xoff);
                *acc = vfmaq_f32(*acc, vcvtq_f32_s32(sums), vmulq_f32(swv, vld1q_f32(xs.add(c * bpr + b))));
            }
            b += 4;
        }
        let mut out = [0f32; TC];
        for c in 0..TC {
            out[c] = vaddvq_f32(accf[c]);
        }
        while b < bpr {
            let k = b * 32;
            let v = vld1q_u8(q.add(b * 16));
            let lo = vreinterpretq_s8_u8(vandq_u8(v, m0f));
            let hi = vreinterpretq_s8_u8(vshrq_n_u8::<4>(v));
            let sw = crate::quant::f16_to_f32(*s.add(b));
            for (c, o) in out.iter_mut().enumerate() {
                let xp = xq.add(c * n_in + k);
                let a = sdot(sdot(zero, lo, vld1q_s8(xp)), hi, vld1q_s8(xp.add(16)));
                let sum = vaddvq_s32(a) - 8 * *xsums.add(c * bpr + b);
                *o += sum as f32 * sw * *xs.add(c * bpr + b);
            }
            b += 1;
        }
        out
    }

    /// Q4_0: R weight rows against TC quantized activation rows, reading each block once.
    #[inline(never)]
    pub unsafe fn q4_dot_rows_tc<const R: usize, const TC: usize>(
        q: *const u8,
        s: *const u16,
        n_in: usize,
        xq: *const i8,
        xs: *const f32,
        xsums: *const i32,
    ) -> [[f32; TC]; R] {
        let bpr = n_in / 32;
        let half_row = n_in / 2;
        let zero = vdupq_n_s32(0);
        let m0f = vdupq_n_u8(0x0F);
        let mut accf = [[vdupq_n_f32(0.0); TC]; R];
        let mut b = 0;
        while b + 4 <= bpr {
            let k = b * 32;
            let mut xv = [[vdupq_n_s8(0); 8]; TC];
            let mut xoff = [vdupq_n_s32(0); TC];
            for c in 0..TC {
                let xp = xq.add(c * n_in + k);
                for i in 0..8 {
                    xv[c][i] = vld1q_s8(xp.add(16 * i));
                }
                xoff[c] = vshlq_n_s32::<3>(vld1q_s32(xsums.add(c * bpr + b)));
            }
            for r in 0..R {
                let wp = q.add(r * half_row + b * 16);
                macro_rules! unpack {
                    ($i:expr) => {{
                        let v = vld1q_u8(wp.add(16 * $i));
                        (
                            vreinterpretq_s8_u8(vandq_u8(v, m0f)),
                            vreinterpretq_s8_u8(vshrq_n_u8::<4>(v)),
                        )
                    }};
                }
                let (l0, h0) = unpack!(0);
                let (l1, h1) = unpack!(1);
                let (l2, h2) = unpack!(2);
                let (l3, h3) = unpack!(3);
                let swv = f16x4_to_f32(s.add(r * bpr + b));
                for c in 0..TC {
                    let x = &xv[c];
                    let a0 = sdot(sdot(zero, l0, x[0]), h0, x[1]);
                    let a1 = sdot(sdot(zero, l1, x[2]), h1, x[3]);
                    let a2 = sdot(sdot(zero, l2, x[4]), h2, x[5]);
                    let a3 = sdot(sdot(zero, l3, x[6]), h3, x[7]);
                    let sums = vsubq_s32(vpaddq_s32(vpaddq_s32(a0, a1), vpaddq_s32(a2, a3)), xoff[c]);
                    let sxv = vld1q_f32(xs.add(c * bpr + b));
                    accf[r][c] = vfmaq_f32(accf[r][c], vcvtq_f32_s32(sums), vmulq_f32(swv, sxv));
                }
            }
            b += 4;
        }
        let mut out = [[0f32; TC]; R];
        for r in 0..R {
            for c in 0..TC {
                out[r][c] = vaddvq_f32(accf[r][c]);
            }
        }
        while b < bpr {
            let k = b * 32;
            for r in 0..R {
                let v = vld1q_u8(q.add(r * half_row + b * 16));
                let lo = vreinterpretq_s8_u8(vandq_u8(v, m0f));
                let hi = vreinterpretq_s8_u8(vshrq_n_u8::<4>(v));
                let sw = crate::quant::f16_to_f32(*s.add(r * bpr + b));
                for c in 0..TC {
                    let xp = xq.add(c * n_in + k);
                    let a = sdot(sdot(zero, lo, vld1q_s8(xp)), hi, vld1q_s8(xp.add(16)));
                    let sum = vaddvq_s32(a) - 8 * *xsums.add(c * bpr + b);
                    out[r][c] += sum as f32 * sw * *xs.add(c * bpr + b);
                }
            }
            b += 1;
        }
        out
    }

    /// Rows `r0..r1` (any count) for `tc` tokens (1..=4) starting at `c0`. Requires `n_in % 32 == 0`.
    ///
    /// Decode is memory-bound, and the prefetcher likes few long streams per core, so tiles
    /// use at most 2 weight rows with many accumulators (measured ~2x faster than 4+ rows).
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn block_tc<W: Load8>(
        w: *const W,
        n_in: usize,
        x: *const f32,
        y: *mut f32,
        n_out: usize,
        r0: usize,
        r1: usize,
        c0: usize,
        tc: usize,
    ) {
        macro_rules! go {
            ($TC:expr, $G:expr, $A:expr) => {{
                let m = r0 + (r1 - r0) / 2 * 2;
                run_tiles::<W, 2, $TC, $G, $A>(w, n_in, x, y, n_out, r0, m, c0);
                run_tiles::<W, 1, $TC, $G, $A>(w, n_in, x, y, n_out, m, r1, c0);
            }};
        }
        // Token pairs use the single-token accumulator layout (G=4, A=8; one row at a time to fit
        // the registers), so each output is bit-identical whatever the token count: speculative
        // verification over a few tokens then reproduces plain decoding exactly.
        let pair = |c: usize| run_tiles::<W, 1, 2, 4, 8>(w, n_in, x, y, n_out, r0, r1, c);
        macro_rules! split {
            ($R:expr, $TC:expr, $GP:expr) => {{
                let m = r0 + (r1 - r0) / $R * $R;
                run_tiles_split::<W, $R, $TC, $GP>(w, n_in, x, y, n_out, r0, m, c0);
                run_tiles_split::<W, 1, $TC, $GP>(w, n_in, x, y, n_out, m, r1, c0);
            }};
        }
        // Three and four tokens take the same layout walked in four passes ([`kernel_split`]):
        // two rows for all the tokens at once, each row read once (as two token pairs read it
        // twice). On an M5 Max (16 threads) four tokens over 5120x1280 bf16 went from 166 to
        // 209 GB/s, over 14336x4096 from 171 to 200; three over 1280x1280 from 149 to 181.
        // (Two tokens gained nothing.)
        match tc {
            1 => go!(1, 4, 8),
            2 => pair(c0),
            3 => split!(2, 3, 1),
            4 => split!(2, 4, 1),
            _ => unreachable!("bad tc {tc}"),
        }
    }

    /// [`gemm_8x8`] over `kn` columns, added to `acc[r * 8 + c]`.
    /// Each weight row has `kn` elements. The products accumulate in
    /// column order, preserving the bits across successive blocks.
    #[inline(always)]
    pub unsafe fn gemm_8x8_acc(w: *const f32, kn: usize, xt: *const f32, acc: *mut f32) {
        gemm_acc::<2>(w, kn, xt, acc)
    }

    /// One vector per row for a short expert segment or tail, two for
    /// a full panel. Inputs and partial sums keep their 8-token stride.
    #[inline(always)]
    pub(super) unsafe fn gemm_acc<const V: usize>(w: *const f32, kn: usize, xt: *const f32, acc: *mut f32) {
        let mut a: [[float32x4_t; V]; 8] = std::array::from_fn(|r| std::array::from_fn(|v| vld1q_f32(acc.add(8 * r + 4 * v))));
        let mut k = 0;
        let n4 = kn / 4 * 4;
        while k < n4 {
            let x: [[float32x4_t; 4]; V] = std::array::from_fn(|v| std::array::from_fn(|i| vld1q_f32(xt.add((k + i) * 8 + 4 * v))));
            for (r, ar) in a.iter_mut().enumerate() {
                let wq = vld1q_f32(w.add(r * kn + k));
                for v in 0..V {
                    ar[v] = vfmaq_laneq_f32::<0>(ar[v], x[v][0], wq);
                    ar[v] = vfmaq_laneq_f32::<1>(ar[v], x[v][1], wq);
                    ar[v] = vfmaq_laneq_f32::<2>(ar[v], x[v][2], wq);
                    ar[v] = vfmaq_laneq_f32::<3>(ar[v], x[v][3], wq);
                }
            }
            k += 4;
        }
        while k < kn {
            let x: [float32x4_t; V] = std::array::from_fn(|v| vld1q_f32(xt.add(k * 8 + v * 4)));
            for (r, ar) in a.iter_mut().enumerate() {
                let wv = *w.add(r * kn + k);
                for v in 0..V {
                    ar[v] = vfmaq_n_f32(ar[v], x[v], wv);
                }
            }
            k += 1;
        }
        for (r, ar) in a.iter().enumerate() {
            for (v, &x) in ar.iter().enumerate() {
                vst1q_f32(acc.add(8 * r + 4 * v), x);
            }
        }
    }

    /// `out[j] = dot(q, keys[j * stride..])` for `n` keys of `hd` values, with the bits of
    /// [`super::dot`]: 8 partial sums per product (a multiply then an add, no FMA) added up in
    /// order, then the leftover elements. Eight keys go at a time, so eight independent sums
    /// are in flight instead of one that waits for each of its additions.
    ///
    /// # Safety
    /// `q` covers `hd` values, `keys` `(n - 1) * stride + hd`, `out` `n`.
    pub unsafe fn dots_neon<T: super::KvElem>(q: *const f32, hd: usize, keys: *const T, stride: usize, n: usize, out: *mut f32) {
        #[inline(always)]
        unsafe fn pass<T: super::KvElem, const K: usize>(q: *const f32, hd: usize, keys: *const T, stride: usize, out: *mut f32) {
            unsafe {
                let chunks = hd / 8;
                let z = vdupq_n_f32(0.0);
                let mut acc = [[z; 2]; K];
                for i in 0..chunks {
                    let (q0, q1) = (vld1q_f32(q.add(8 * i)), vld1q_f32(q.add(8 * i + 4)));
                    for (k, a) in acc.iter_mut().enumerate() {
                        let p = keys.add(k * stride + 8 * i);
                        a[0] = vaddq_f32(a[0], vmulq_f32(q0, T::ld4(p)));
                        a[1] = vaddq_f32(a[1], vmulq_f32(q1, T::ld4(p.add(4))));
                    }
                }
                for (k, acc) in acc.iter().enumerate() {
                    let mut a = [0f32; 8];
                    vst1q_f32(a.as_mut_ptr(), acc[0]);
                    vst1q_f32(a.as_mut_ptr().add(4), acc[1]);
                    let mut s = a.iter().sum::<f32>();
                    for i in chunks * 8..hd {
                        s += *q.add(i) * (*keys.add(k * stride + i)).f32();
                    }
                    *out.add(k) = s;
                }
            }
        }
        unsafe {
            let mut j = 0;
            while j + 8 <= n {
                pass::<T, 8>(q, hd, keys.add(j * stride), stride, out.add(j));
                j += 8;
            }
            if j + 4 <= n {
                pass::<T, 4>(q, hd, keys.add(j * stride), stride, out.add(j));
                j += 4;
            }
            while j < n {
                pass::<T, 1>(q, hd, keys.add(j * stride), stride, out.add(j));
                j += 1;
            }
        }
    }

    /// `out[r][c] (+)= sum_j w[r * ws + j] * values[j * stride + c]` for the first columns `c` of
    /// `hd` (whole groups of 4), in order of `j`, a multiply then an add (the bits of an `axpy`
    /// per key); from zero, or with `add` from what `out` holds (so that the keys can go in
    /// chunks: the chain of each sum is the same). Returns the number of columns done (the rest
    /// is the caller's). The sums of up to four rows over 16 columns stay in registers while
    /// the keys pass, so each value is loaded once for the rows that share it and nothing is
    /// stored per key.
    ///
    /// # Safety
    /// `w` holds `rows` rows of `n` weights `ws` apart, `values` covers `(n - 1) * stride + hd`,
    /// `out` is `rows * hd`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn weighted_values_neon<T: super::KvElem>(
        w: *const f32,
        ws: usize,
        rows: usize,
        n: usize,
        values: *const T,
        stride: usize,
        hd: usize,
        out: *mut f32,
        add: bool,
    ) -> usize {
        #[inline(always)]
        #[allow(clippy::too_many_arguments)]
        unsafe fn pass<T: super::KvElem, const R: usize, const Q: usize>(
            w: *const f32,
            ws: usize,
            n: usize,
            values: *const T,
            stride: usize,
            hd: usize,
            out: *mut f32,
            add: bool,
        ) {
            unsafe {
                let z = vdupq_n_f32(0.0);
                let mut acc = [[z; Q]; R];
                if add {
                    for (r, a) in acc.iter_mut().enumerate() {
                        for (q, s) in a.iter_mut().enumerate() {
                            *s = vld1q_f32(out.add(r * hd + 4 * q));
                        }
                    }
                }
                for j in 0..n {
                    let p = values.add(j * stride);
                    let v: [float32x4_t; Q] = std::array::from_fn(|q| T::ld4(p.add(4 * q)));
                    for (r, a) in acc.iter_mut().enumerate() {
                        let x = vld1q_dup_f32(w.add(r * ws + j));
                        for q in 0..Q {
                            a[q] = vaddq_f32(a[q], vmulq_f32(x, v[q]));
                        }
                    }
                }
                for (r, a) in acc.iter().enumerate() {
                    for (q, s) in a.iter().enumerate() {
                        vst1q_f32(out.add(r * hd + 4 * q), *s);
                    }
                }
            }
        }
        unsafe {
            let mut r = 0;
            let mut done = 0;
            while r < rows {
                let g = if rows - r >= 4 {
                    4
                } else if rows - r >= 2 {
                    2
                } else {
                    1
                };
                let (wr, or) = (w.add(r * ws), out.add(r * hd));
                let mut c = 0;
                while c + 16 <= hd {
                    match g {
                        4 => pass::<T, 4, 4>(wr, ws, n, values.add(c), stride, hd, or.add(c), add),
                        2 => pass::<T, 2, 4>(wr, ws, n, values.add(c), stride, hd, or.add(c), add),
                        _ => pass::<T, 1, 4>(wr, ws, n, values.add(c), stride, hd, or.add(c), add),
                    }
                    c += 16;
                }
                while c + 4 <= hd {
                    match g {
                        4 => pass::<T, 4, 1>(wr, ws, n, values.add(c), stride, hd, or.add(c), add),
                        2 => pass::<T, 2, 1>(wr, ws, n, values.add(c), stride, hd, or.add(c), add),
                        _ => pass::<T, 1, 1>(wr, ws, n, values.add(c), stride, hd, or.add(c), add),
                    }
                    c += 4;
                }
                done = c;
                r += g;
            }
            done
        }
    }
}

/// The kernels a language model's prompt takes on this CPU, for `--devices` (aarch64 Linux,
/// where the choice follows the CPU's features).
#[cfg(all(target_arch = "aarch64", any(target_os = "linux", target_os = "fullrust")))]
pub fn kernels_summary() -> String {
    let int8 = if i8gemm::mmla() {
        "int8 GEMM on SMMLA (i8mm), column-blocked"
    } else if i8gemm::tuning().0 > 0 {
        "int8 GEMM on SDOT, column-blocked"
    } else {
        "int8 GEMM on SDOT"
    };
    let sme = if sme_available() { "SME f32 GEMM beside the " } else { "" };
    let attn = if attn_neon() {
        "per-head NEON loop"
    } else {
        "score and value GEMMs"
    };
    format!("prompt matmuls: {sme}{int8}; prompt attention: {attn}")
}

/// For measurements: `OXINFER_ATTN_UNBLOCKED=1` runs a prompt chunk's attention loop one
/// (token, KV head) at a time instead of `model::attention_blocked` (the same bits).
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
pub(crate) fn attn_unblocked() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var_os("OXINFER_ATTN_UNBLOCKED").is_some())
}

/// Whether attention takes the NEON kernels of [`dots`] and [`weighted_values`] (the same bits
/// as the scalar loops) and, for a prompt chunk, the blocked per-head loop built on them in
/// place of the score and value GEMMs (`model::prefill_attention_gemm`): aarch64 Linux,
/// where this was measured (Cortex-X925 / A725). `OXINFER_ATTN_NEON=0` keeps the
/// scalar loops and the GEMMs, `1` selects the kernels anywhere on aarch64.
#[cfg(target_arch = "aarch64")]
pub(crate) fn attn_neon() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| match std::env::var("OXINFER_ATTN_NEON").as_deref() {
        Ok("0") => false,
        Ok("1") => true,
        _ => cfg!(any(target_os = "linux", target_os = "fullrust")),
    })
}

/// Computes rows r0..r1 of the output for all t tokens.
#[cfg(has_simd)]
#[allow(clippy::too_many_arguments)]
unsafe fn matmul_block(w: &[u16], n_out: usize, n_in: usize, x: &[f32], xt: Option<&[f32]>, t: usize, r0: usize, r1: usize, y: *mut f32) {
    use simd::{block_tc, gemm_8x8};
    if !n_in.is_multiple_of(32) {
        return matmul_block_scalar(w, n_out, n_in, x, t, r0, r1, y);
    }
    let wp = w.as_ptr();
    let xp = x.as_ptr();
    let mut r = r0;
    if let Some(xt) = xt {
        // Prefill: 8x8 outer-product tiles; weights stay in L2 across token tiles. When the packed
        // activations are larger than L2 (convolutions over thousands of pixels), walk the tokens
        // in groups of tiles instead, so each group stays cached while every row passes over it.
        let tiles = t.div_ceil(TN);
        let group = if t * n_in * 4 > 8 << 20 {
            (256 << 10) / (n_in * TN * 4)
        } else {
            tiles
        }
        .max(1);
        let full = r0 + (r1 - r0) / 8 * 8;
        let mut g0 = 0;
        while g0 < tiles {
            let g1 = (g0 + group).min(tiles);
            let mut rr = r0;
            #[cfg(target_arch = "x86_64")]
            if simd::avx512() {
                // Two or four panels per step, the same bits.
                while rr < full {
                    let rows = (full - rr).min(16);
                    simd::gemm_tiles_avx512::<u16>(wp.add(rr * n_in), rows, n_in, xt.as_ptr(), g0, g1, t, y, n_out, rr);
                    rr += rows;
                }
            }
            while rr < full {
                for tile in g0..g1 {
                    let c0 = tile * TN;
                    gemm_8x8::<u16>(
                        wp.add(rr * n_in),
                        n_in,
                        xt.as_ptr().add(tile * n_in * TN),
                        y,
                        n_out,
                        rr,
                        c0,
                        (t - c0).min(TN),
                    );
                }
                rr += 8;
            }
            g0 = g1;
        }
        r = full;
    }
    // Decode (and leftover rows): streaming dot-product tiles over up to 4 tokens at a time.
    if r < r1 {
        let mut c = 0;
        while c < t {
            let tc = (t - c).min(4);
            block_tc::<u16>(wp, n_in, xp, y, n_out, r, r1, c, tc);
            c += tc;
        }
    }
}

#[cfg(not(has_simd))]
#[allow(clippy::too_many_arguments)]
unsafe fn matmul_block(w: &[u16], n_out: usize, n_in: usize, x: &[f32], _xt: Option<&[f32]>, t: usize, r0: usize, r1: usize, y: *mut f32) {
    matmul_block_scalar(w, n_out, n_in, x, t, r0, r1, y)
}

#[allow(clippy::too_many_arguments)]
unsafe fn matmul_block_scalar(w: &[u16], n_out: usize, n_in: usize, x: &[f32], t: usize, r0: usize, r1: usize, y: *mut f32) {
    SCRATCH.with(|s| {
        let mut s = s.borrow_mut();
        if s.len() < n_in {
            s.resize(n_in, 0.0);
        }
        for r in r0..r1 {
            bf16_to_f32_slice(&w[r * n_in..(r + 1) * n_in], &mut s[..n_in]);
            for c in 0..t {
                let v = dot(&s[..n_in], &x[c * n_in..(c + 1) * n_in]);
                *y.add(c * n_out + r) = v;
            }
        }
    });
}

// Select the vector width once for the whole tile. This loop widens
// a 256- or 512-column row on the usual x86 prefill path.
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
wide_fn!(fn bf16_block(w: &[u16], n_in: usize, r0: usize, r1: usize, k0: usize, k1: usize, out: &mut [f32]) = bf16_block_inner);

#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
#[inline(always)]
fn bf16_block_inner(w: &[u16], n_in: usize, r0: usize, r1: usize, k0: usize, k1: usize, out: &mut [f32]) {
    let n = k1 - k0;
    for (i, r) in (r0..r1).enumerate() {
        bf16_to_f32_slice(&w[r * n_in + k0..r * n_in + k1], &mut out[i * n..(i + 1) * n]);
    }
}

/// bf16 weights as a float-stored matrix of the quantized driver (its SME prefill path).
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
struct Bf16Mat<'a> {
    w: &'a [u16],
    n_out: usize,
    n_in: usize,
}

#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
impl QMat for Bf16Mat<'_> {
    fn n_out(&self) -> usize {
        self.n_out
    }
    fn n_in(&self) -> usize {
        self.n_in
    }
    fn bytes(&self) -> usize {
        self.w.len() * 2
    }
    fn dense(&self) -> bool {
        true
    }
    fn dequantize_rows(&self, r0: usize, r1: usize, out: &mut [f32]) {
        bf16_to_f32_slice(&self.w[r0 * self.n_in..r1 * self.n_in], &mut out[..(r1 - r0) * self.n_in]);
    }
    fn dequantize_block(&self, r0: usize, r1: usize, k0: usize, k1: usize, out: &mut [f32]) -> bool {
        bf16_block(self.w, self.n_in, r0, r1, k0, k1, out);
        true
    }
    unsafe fn rows_t1(&self, _: &QAct, _: usize, _: *mut f32, _: usize, _: usize) {
        unreachable!("bf16 rows run on the GEMM (dense)")
    }
    unsafe fn rows_tc(&self, _: &QAct, _: usize, _: usize, _: *mut f32, _: usize, _: usize) {
        unreachable!("bf16 rows run on the GEMM (dense)")
    }
}

/// A quantized weight matrix usable by the shared quantized-matmul driver.
pub trait QMat: Sync {
    fn n_out(&self) -> usize;
    fn n_in(&self) -> usize;
    fn bytes(&self) -> usize;
    fn dequantize_rows(&self, r0: usize, r1: usize, out: &mut [f32]);
    /// Columns `k0..k1` of rows `r0..r1` into `out` (`[r1 - r0][k1 - k0]`, row-major): the
    /// values `dequantize_rows` gives there. False (nothing written) when the format cannot be
    /// cut at these columns; the cache-blocked prefill GEMM then leaves the matrix to the
    /// whole-row path.
    fn dequantize_block(&self, _r0: usize, _r1: usize, _k0: usize, _k1: usize, _out: &mut [f32]) -> bool {
        false
    }
    /// Float storage (GGUF F32/F16/BF16): decode also takes the dequantize + f32 GEMM path, so
    /// the activations are not rounded to int8.
    fn dense(&self) -> bool {
        false
    }
    /// A packed equivalent of BF16 weights. During decode, use BF16's
    /// dot-product order on the expanded rows for identical rounding.
    fn bf16_dots(&self) -> bool {
        false
    }
    /// Decode: rows `r0..r1` against quantized activation row `c` of `xa`, into `y[r]`.
    unsafe fn rows_t1(&self, xa: &QAct, c: usize, y: *mut f32, r0: usize, r1: usize);
    /// Decode: rows `r0..r1` against activation rows `c0..c0+tc` (tc in 2..=4), into `y[(c0+c)*n_out + r]`.
    unsafe fn rows_tc(&self, xa: &QAct, c0: usize, tc: usize, y: *mut f32, r0: usize, r1: usize);
    /// [`QMat::rows_tc`] with its output starting at row zero: `y[c*n_out + r]`.
    /// Wide projections reuse the same temporary for each token's planes.
    ///
    /// # Safety
    /// The caller owns rows `r0..r1` of `tc` output vectors, with `tc` in 2..=4,
    /// and the input has at least `c0 + tc` rows.
    unsafe fn rows_tc_into(&self, xa: &QAct, c0: usize, tc: usize, y: *mut f32, r0: usize, r1: usize) {
        unsafe { self.rows_tc(&xa.gather_range(c0..c0 + tc), 0, tc, y, r0, r1) }
    }
    /// Whether the decode kernels read the activations' per-256 form ([`crate::quant::Q8K`])
    /// when they have it (and so need no per-32 form).
    fn q8k(&self) -> bool {
        false
    }
    /// Whether `rows_multi` handles this matrix for `t` tokens (`Some`), and if so whether it
    /// wants the pair-interleaved activations for SMMLA (`Some(true)`).
    fn multi(&self, _t: usize) -> Option<bool> {
        None
    }
    /// Decode over all `t` (2..=16) activation rows at once (each weight block unpacked once),
    /// rows `r0..r1` into `y[c*n_out + r]`, with SMMLA when `pairs` is given; false if not
    /// supported (the driver then runs token pairs). Rows must equal `rows_t1` bit for bit.
    unsafe fn rows_multi(&self, _xa: &QAct, _pairs: Option<&PairAct>, _t: usize, _y: *mut f32, _r0: usize, _r1: usize) -> bool {
        false
    }
    /// Whether `rows_multi` of `t` tokens reads the activations with the tokens side by side
    /// (`crate::quant::LaneAct`: x86-64 with AVX-512 VNNI), which the driver then makes before
    /// its parallel region. For two tokens too where that beats the pair kernels (`rows_tc`).
    fn lanes(&self, _t: usize) -> bool {
        false
    }
    /// How rows unpack for the int8 prefill GEMM, if they do (aarch64, and x86-64 with AVX-512
    /// VNNI or AVX-VNNI).
    fn i8_layout(&self) -> Option<I8Layout> {
        None
    }
    /// x86-64: columns `k0..k1` (whole blocks of the format, multiples of 32) of row `r` for the
    /// int8 prefill GEMM: `q` gets the `k1 - k0` int8 values, `s` one f32 scale per 16 inputs
    /// (equal within a block of 32 unless `sc16`) and, with `min32`, `m` one offset per 16
    /// inputs (equal within a block of 32 unless `sc16` too): input `i` is
    /// `s[i / 16] * q[i] + m[i / 16]`.
    unsafe fn unpack_cols_i8(&self, _r: usize, _k0: usize, _k1: usize, _q: *mut i8, _s: *mut f32, _m: *mut f32) {
        unreachable!("no int8 GEMM layout")
    }
    /// x86-64: a factor of row `r` that [`QMat::unpack_cols_i8`] leaves out (a scale as wide as
    /// the row beside the format's own: NVFP4's tensor-wide scale, the per-expert scales of
    /// unsloth's Inkling-2 files), which the int8 GEMM multiplies into the row's sums as the
    /// decode kernels do. None when no row has one.
    #[cfg(target_arch = "x86_64")]
    fn i8_row_factor(&self, _r: usize) -> Option<f32> {
        None
    }
    /// Unpacks row `r` for the int8 prefill GEMM (see [`I8Layout`]): `q` gets `n_in` values,
    /// `ds` and (`min32`) `mn` `n_in / 32`, (`sc16`) `sc` `n_in / 16`.
    unsafe fn unpack_row_i8(&self, _r: usize, _q: *mut i8, _ds: *mut f32, _mn: *mut f32, _sc: *mut i32) {
        unreachable!("no int8 GEMM layout")
    }
    /// AArch64 K-quant GEMM tiles with additional mins per 32 (`mn`) or
    /// integer scales per 16 (`sc`). `None` requests the layout of [`Self::fill_tile4`],
    /// `Some((p0, mrp))` that of [`Self::fill_pairs4`]. Metadata uses the layout of
    /// `ds` at its own block size. False leaves all outputs untouched.
    ///
    /// # Safety
    /// The output buffers must be writable and disjoint for the full tile
    /// of this matrix's layout. For pairs, `p0 + 2 <= mrp`.
    #[cfg(target_arch = "aarch64")]
    unsafe fn fill_k_tile4(
        &self,
        _r: usize,
        _q: *mut i8,
        _ds: *mut f32,
        _mn: *mut f32,
        _sc: *mut i32,
        _pairs: Option<(usize, usize)>,
    ) -> bool {
        false
    }
    /// aarch64: rows `r..r + 4` unpacked as [`QMat::unpack_row_i8`] unpacks them, straight into
    /// the int8 GEMM's four-row tile (`q[b * 128 + 16 * g + 4 * i + e]` is value `32 b + 4 g + e`
    /// of row `r + i`, `ds[4 b + i]` its block scale), for a format without `min32` or `sc16`;
    /// false (nothing written) unless the matrix stores its rows that way already (interleaved,
    /// see [`crate::ggml::repack`]).
    unsafe fn fill_tile4(&self, _r: usize, _q: *mut i8, _ds: *mut f32) -> bool {
        false
    }
    /// aarch64: rows `r..r + 4` as pairs `p0`, `p0 + 1` of the SMMLA GEMM's tile of `mrp`
    /// pairs (`q[(i * mrp + p) * 16 + 8 k + e]` is value `8 i + e` of row `2 p + k`,
    /// `ds[(b * mrp + p) * 4..]` the pair's block scales `[s0, s0, s1, s1]`), the values
    /// [`QMat::unpack_row_i8`] gives, for a format without `min32` or `sc16`; false (nothing
    /// written) if the format has no direct packer.
    unsafe fn fill_pairs4(&self, _r: usize, _q: *mut i8, _ds: *mut f32, _p0: usize, _mrp: usize) -> bool {
        false
    }
}

/// How a matrix's rows unpack for the int8 prefill GEMM. Row element `i` (in block `b = i / 32`)
/// is `ds[b] * sc[i / 16] * q[i]` (`sc = 1` unless `sc16`), and with `min32` the dot product
/// also subtracts `mn[b]` times the exact f32 sum of the activations of block `b`
/// ([`QMat::unpack_row_i8`], aarch64). On x86-64 ([`QMat::unpack_cols_i8`]) `sc16` says that the
/// f32 scales differ within a block of 32 and `min32` that the rows have offsets (which differ
/// within a block too when both are set).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct I8Layout {
    pub sc16: bool,
    pub min32: bool,
}

#[cfg(target_arch = "aarch64")]
#[path = "kernels_i8gemm.rs"]
pub(crate) mod i8gemm;

#[cfg(target_arch = "x86_64")]
#[path = "kernels_i8gemm_x86.rs"]
pub(crate) mod i8gemm;

#[cfg(target_arch = "aarch64")]
#[path = "kernels_sme.rs"]
pub(crate) mod sme;

impl QMat for QMatrix {
    fn n_out(&self) -> usize {
        self.n_out
    }
    #[cfg(target_arch = "aarch64")]
    fn i8_layout(&self) -> Option<I8Layout> {
        Some(I8Layout { sc16: false, min32: false })
    }
    #[cfg(target_arch = "aarch64")]
    unsafe fn unpack_row_i8(&self, r: usize, q: *mut i8, ds: *mut f32, _mn: *mut f32, _sc: *mut i32) {
        let (n, bpr) = (self.n_in, self.n_in / QBLOCK);
        std::ptr::copy_nonoverlapping(self.q.as_ptr().add(r * n), q, n);
        std::ptr::copy_nonoverlapping(self.scales.as_ptr().add(r * bpr), ds, bpr);
    }
    #[cfg(target_arch = "x86_64")]
    fn i8_layout(&self) -> Option<I8Layout> {
        Some(I8Layout { sc16: false, min32: false })
    }
    #[cfg(target_arch = "x86_64")]
    unsafe fn unpack_cols_i8(&self, r: usize, k0: usize, k1: usize, q: *mut i8, s: *mut f32, _m: *mut f32) {
        let (n, bpr) = (self.n_in, self.n_in / QBLOCK);
        std::ptr::copy_nonoverlapping(self.q.as_ptr().add(r * n + k0), q, k1 - k0);
        for b in k0 / QBLOCK..k1 / QBLOCK {
            let d = self.scales[r * bpr + b];
            *s.add(2 * (b - k0 / QBLOCK)) = d;
            *s.add(2 * (b - k0 / QBLOCK) + 1) = d;
        }
    }
    fn n_in(&self) -> usize {
        self.n_in
    }
    fn bytes(&self) -> usize {
        QMatrix::bytes(self)
    }
    fn dequantize_rows(&self, r0: usize, r1: usize, out: &mut [f32]) {
        dequantize_rows(self, r0, r1, out)
    }
    fn dequantize_block(&self, r0: usize, r1: usize, k0: usize, k1: usize, out: &mut [f32]) -> bool {
        if !k0.is_multiple_of(QBLOCK) || !k1.is_multiple_of(QBLOCK) || k0 >= k1 || k1 > self.n_in {
            return false;
        }
        crate::quant::dequantize_block(self, r0, r1, k0, k1, out);
        true
    }
    unsafe fn rows_t1(&self, xa: &QAct, c: usize, y: *mut f32, r0: usize, r1: usize) {
        let bpr = self.n_in / QBLOCK;
        let xq = xa.q.as_ptr().add(c * self.n_in);
        let xs = xa.scales.as_ptr().add(c * bpr);
        #[cfg(has_simd)]
        {
            simd::q8_rows_t1(self, xq, xs, y, r0, r1);
        }
        #[cfg(not(has_simd))]
        {
            for r in r0..r1 {
                let mut acc = 0f32;
                for b in 0..bpr {
                    let mut s = 0i32;
                    for j in 0..QBLOCK {
                        s += self.q[r * self.n_in + b * QBLOCK + j] as i32 * *xq.add(b * QBLOCK + j) as i32;
                    }
                    acc += s as f32 * self.scales[r * bpr + b] * *xs.add(b);
                }
                *y.add(r) = acc;
            }
        }
    }
    unsafe fn rows_tc(&self, xa: &QAct, c0: usize, tc: usize, y: *mut f32, r0: usize, r1: usize) {
        self.rows_tc_impl(xa, c0, tc, y.add(c0 * self.n_out), r0, r1)
    }
    unsafe fn rows_tc_into(&self, xa: &QAct, c0: usize, tc: usize, y: *mut f32, r0: usize, r1: usize) {
        self.rows_tc_impl(xa, c0, tc, y, r0, r1)
    }
}

impl QMatrix {
    unsafe fn rows_tc_impl(&self, xa: &QAct, c0: usize, tc: usize, y: *mut f32, r0: usize, r1: usize) {
        let n_in = self.n_in;
        let bpr = n_in / QBLOCK;
        let xq = xa.q.as_ptr().add(c0 * n_in);
        let xs = xa.scales.as_ptr().add(c0 * bpr);
        #[cfg(has_simd)]
        {
            macro_rules! go {
                ($TC:expr) => {{
                    let mut r = r0;
                    #[cfg(target_arch = "x86_64")]
                    {
                        r = simd::native_rows::<$TC, _>(self, xq, xs, std::ptr::null(), y, r, r1);
                    }
                    while r + 2 <= r1 {
                        let o =
                            simd::q8_dot_rows_tc::<2, $TC>(self.q.as_ptr().add(r * n_in), self.scales.as_ptr().add(r * bpr), n_in, xq, xs);
                        for rr in 0..2 {
                            for c in 0..$TC {
                                *y.add(c * self.n_out + r + rr) = o[rr][c];
                            }
                        }
                        r += 2;
                    }
                    if r < r1 {
                        let o =
                            simd::q8_dot_rows_tc::<1, $TC>(self.q.as_ptr().add(r * n_in), self.scales.as_ptr().add(r * bpr), n_in, xq, xs);
                        for c in 0..$TC {
                            *y.add(c * self.n_out + r) = o[0][c];
                        }
                    }
                }};
            }
            match tc {
                2 => go!(2),
                3 => go!(3),
                4 => go!(4),
                _ => unreachable!("bad tc {tc}"),
            }
        }
        #[cfg(not(has_simd))]
        {
            let _ = (xq, xs);
            for c in 0..tc {
                self.rows_t1(xa, c0 + c, y.add(c * self.n_out), r0, r1);
            }
        }
    }
}

impl Q4Matrix {
    unsafe fn rows_tc_impl(&self, xa: &QAct, c0: usize, tc: usize, y: *mut f32, r0: usize, r1: usize) {
        let n_in = self.n_in;
        let bpr = n_in / QBLOCK;
        let xq = xa.q.as_ptr().add(c0 * n_in);
        let xs = xa.scales.as_ptr().add(c0 * bpr);
        let xsums = xa.sums.as_ptr().add(c0 * bpr);
        #[cfg(has_simd)]
        {
            macro_rules! go {
                ($TC:expr) => {{
                    let mut r = r0;
                    #[cfg(target_arch = "x86_64")]
                    {
                        r = simd::native_rows::<$TC, _>(self, xq, xs, xsums, y, r, r1);
                    }
                    while r + 2 <= r1 {
                        let o = simd::q4_dot_rows_tc::<2, $TC>(
                            self.q.as_ptr().add(r * n_in / 2),
                            self.scales.as_ptr().add(r * bpr),
                            n_in,
                            xq,
                            xs,
                            xsums,
                        );
                        for rr in 0..2 {
                            for c in 0..$TC {
                                *y.add(c * self.n_out + r + rr) = o[rr][c];
                            }
                        }
                        r += 2;
                    }
                    if r < r1 {
                        let o = simd::q4_dot_rows_tc::<1, $TC>(
                            self.q.as_ptr().add(r * n_in / 2),
                            self.scales.as_ptr().add(r * bpr),
                            n_in,
                            xq,
                            xs,
                            xsums,
                        );
                        for c in 0..$TC {
                            *y.add(c * self.n_out + r) = o[0][c];
                        }
                    }
                }};
            }
            match tc {
                2 => go!(2),
                3 => go!(3),
                4 => go!(4),
                _ => unreachable!("bad tc {tc}"),
            }
        }
        #[cfg(has_simd)]
        for c in 0..tc {
            self.add_offsets(xa, c0 + c, y.add(c * self.n_out), r0, r1);
        }
        #[cfg(not(has_simd))]
        {
            let _ = (xq, xs, xsums);
            for c in 0..tc {
                self.rows_t1(xa, c0 + c, y.add(c * self.n_out), r0, r1);
            }
        }
    }

    /// Adds the per-group offsets of an affine matrix: `y[r] += sum_g offset[r][g] * sum(x in g)`
    /// for activation row `c` (the SIMD dot products cover only the `d * (q - 8)` part).
    #[cfg(has_simd)]
    unsafe fn add_offsets(&self, xa: &QAct, c: usize, y: *mut f32, r0: usize, r1: usize) {
        let Some(o) = &self.offsets else { return };
        let bpr = self.n_in / QBLOCK;
        let k = o.group / QBLOCK;
        let gpr = self.n_in / o.group;
        let fs = &xa.fsums[c * bpr..(c + 1) * bpr];
        // The common groups of 32 or 64 use the existing sums
        // directly or one adjacent pair per group. Keep scratch
        // for up to 128 groups on the stack across all rows.
        let mut scratch = [0f32; 128];
        let mut spill;
        let gs = if k == 1 {
            fs
        } else {
            let dst = if gpr <= scratch.len() {
                &mut scratch[..gpr]
            } else {
                spill = vec![0f32; gpr];
                &mut spill
            };
            if k == 2 {
                for (a, b) in dst.iter_mut().zip(fs.as_chunks::<2>().0) {
                    *a = b[0] + b[1];
                }
            } else {
                for (a, b) in dst.iter_mut().zip(fs.chunks_exact(k)) {
                    *a = b.iter().sum();
                }
            }
            dst
        };
        let offsets = &o.v[r0 * gpr..r1 * gpr];
        let out = std::slice::from_raw_parts_mut(y.add(r0), r1 - r0);
        #[cfg(target_arch = "x86_64")]
        if gpr.is_multiple_of(8) && simd::avx2() {
            simd::add_offsets(offsets, gs, out);
            return;
        }
        for (v, row) in out.iter_mut().zip(offsets.chunks_exact(gpr)) {
            *v += dot_bf16(row, gs);
        }
    }
}

impl QMat for Q4Matrix {
    fn n_out(&self) -> usize {
        self.n_out
    }
    #[cfg(target_arch = "aarch64")]
    fn i8_layout(&self) -> Option<I8Layout> {
        Some(I8Layout {
            sc16: false,
            min32: self.offsets.is_some(),
        })
    }
    #[cfg(target_arch = "aarch64")]
    unsafe fn unpack_row_i8(&self, r: usize, q: *mut i8, ds: *mut f32, mn: *mut f32, _sc: *mut i32) {
        use std::arch::aarch64::*;
        let (n, bpr) = (self.n_in, self.n_in / QBLOCK);
        let src = self.q.as_ptr().add(r * n / 2);
        let (m4, eight) = (vdupq_n_u8(0x0F), vdupq_n_s8(8));
        for b in 0..bpr {
            let v = vld1q_u8(src.add(16 * b));
            vst1q_s8(q.add(32 * b), vsubq_s8(vreinterpretq_s8_u8(vandq_u8(v, m4)), eight));
            vst1q_s8(q.add(32 * b + 16), vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<4>(v)), eight));
            *ds.add(b) = crate::quant::f16_to_f32(self.scales[r * bpr + b]);
        }
        if let Some(o) = &self.offsets {
            let gpr = n / o.group;
            for b in 0..bpr {
                *mn.add(b) = -bf16_to_f32(o.v[r * gpr + b * QBLOCK / o.group]);
            }
        }
    }
    #[cfg(target_arch = "x86_64")]
    fn i8_layout(&self) -> Option<I8Layout> {
        // Offsets per group of whole blocks only.
        if self.offsets.as_ref().is_some_and(|o| !o.group.is_multiple_of(QBLOCK)) {
            return None;
        }
        Some(I8Layout {
            sc16: false,
            min32: self.offsets.is_some(),
        })
    }
    #[cfg(target_arch = "x86_64")]
    unsafe fn unpack_cols_i8(&self, r: usize, k0: usize, k1: usize, q: *mut i8, s: *mut f32, m: *mut f32) {
        simd::q4_unpack_cols(self, r, k0, k1, q, s, m)
    }
    fn n_in(&self) -> usize {
        self.n_in
    }
    fn bytes(&self) -> usize {
        Q4Matrix::bytes(self)
    }
    fn dequantize_rows(&self, r0: usize, r1: usize, out: &mut [f32]) {
        dequantize_rows_q4(self, r0, r1, out)
    }
    fn dequantize_block(&self, r0: usize, r1: usize, k0: usize, k1: usize, out: &mut [f32]) -> bool {
        if !k0.is_multiple_of(QBLOCK) || !k1.is_multiple_of(QBLOCK) || k0 >= k1 || k1 > self.n_in {
            return false;
        }
        crate::quant::dequantize_block_q4(self, r0, r1, k0, k1, out);
        true
    }
    unsafe fn rows_t1(&self, xa: &QAct, c: usize, y: *mut f32, r0: usize, r1: usize) {
        let bpr = self.n_in / QBLOCK;
        let xq = xa.q.as_ptr().add(c * self.n_in);
        let xs = xa.scales.as_ptr().add(c * bpr);
        let xsums = xa.sums.as_ptr().add(c * bpr);
        #[cfg(has_simd)]
        {
            simd::q4_rows_t1(self, xq, xs, xsums, y, r0, r1);
            self.add_offsets(xa, c, y, r0, r1);
        }
        #[cfg(not(has_simd))]
        {
            let _ = xsums;
            let mut row = vec![0f32; self.n_in];
            for r in r0..r1 {
                dequantize_rows_q4(self, r, r + 1, &mut row);
                let mut acc = 0f32;
                for b in 0..bpr {
                    let mut s = 0f32;
                    for j in 0..QBLOCK {
                        s += row[b * QBLOCK + j] * *xq.add(b * QBLOCK + j) as f32;
                    }
                    acc += s * *xs.add(b);
                }
                *y.add(r) = acc;
            }
        }
    }
    unsafe fn rows_tc(&self, xa: &QAct, c0: usize, tc: usize, y: *mut f32, r0: usize, r1: usize) {
        self.rows_tc_impl(xa, c0, tc, y.add(c0 * self.n_out), r0, r1)
    }
    unsafe fn rows_tc_into(&self, xa: &QAct, c0: usize, tc: usize, y: *mut f32, r0: usize, r1: usize) {
        self.rows_tc_impl(xa, c0, tc, y, r0, r1)
    }
    #[cfg(target_arch = "aarch64")]
    fn multi(&self, _t: usize) -> Option<bool> {
        Some(false)
    }
    #[cfg(target_arch = "aarch64")]
    unsafe fn rows_multi(&self, xa: &QAct, _pairs: Option<&PairAct>, t: usize, y: *mut f32, r0: usize, r1: usize) -> bool {
        let (n_in, n_out) = (self.n_in, self.n_out);
        let bpr = n_in / QBLOCK;
        col_tiles(t, n_in, r0, r1, n_in / 2, |c0, c1, ta, tb| {
            let xq = xa.q.as_ptr().add(c0 * n_in);
            let xs = xa.scales.as_ptr().add(c0 * bpr);
            let xsums = xa.sums.as_ptr().add(c0 * bpr);
            let yg = y.add(c0 * n_out);
            macro_rules! go {
                ($TC:literal) => {
                    for r in ta..tb {
                        let o = simd::q4_dot_cols::<$TC>(
                            self.q.as_ptr().add(r * n_in / 2),
                            self.scales.as_ptr().add(r * bpr),
                            n_in,
                            xq,
                            xs,
                            xsums,
                        );
                        for (c, v) in o.iter().enumerate() {
                            *yg.add(c * n_out + r) = *v;
                        }
                    }
                };
            }
            with_cols!(c1 - c0, go)
        });
        for c in 0..t {
            self.add_offsets(xa, c, y.add(c * n_out), r0, r1);
        }
        true
    }
}

struct QJobRef<'a, M: QMat> {
    m: &'a M,
    y: SendPtr,
}
impl<M: QMat> Clone for QJobRef<'_, M> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<M: QMat> Copy for QJobRef<'_, M> {}

/// Most tokens a quantized matmul runs with the decode kernels (int8 dot products, token pairs),
/// whose rows are bit-identical whatever the token count; more use the prefill GEMM.
static DECODE_MAX_TOKENS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(7);

thread_local! {
    /// This thread's [`decode_max_tokens`] over the process-wide one (0: none), set by
    /// [`decode_max_scope`] and carried into the pool jobs the thread runs ([`ThreadSettings`]).
    // Already const; clippy (1.100) still flags it on Android's thread-local implementation.
    #[allow(clippy::missing_const_for_thread_local)]
    static DECODE_MAX_HERE: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// This thread's [`moe_batched`] over the process-wide one (0: none, 1 batched, 2 not); only
    /// lib tests set it (see [`set_moe_batched`]).
    #[allow(clippy::missing_const_for_thread_local)]
    static MOE_BATCHED_HERE: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
    /// This thread's [`prefill_gemm`] over the process-wide one, as [`gemm_code`] numbers it (0:
    /// none), set by [`PassKernels::run`] and carried into the pool jobs the thread runs.
    #[allow(clippy::missing_const_for_thread_local)]
    static PREFILL_GEMM_HERE: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
}

/// See [`set_decode_max_tokens`] (and `decode_max_scope`, which overrides it on one thread).
pub fn decode_max_tokens() -> usize {
    match DECODE_MAX_HERE.with(|c| c.get()) {
        0 => DECODE_MAX_TOKENS.load(std::sync::atomic::Ordering::Relaxed),
        n => n,
    }
}

/// Runs quantized and bf16 matmuls of up to `n` tokens (clamped to 7..=15) with the batch-invariant
/// decode kernels instead of the prefill GEMM (default 7). Speculative verification of `n`
/// tokens then reproduces one-token decoding bit for bit; the decode kernels are slower than the
/// GEMM when compute-bound, which matters little when the weights stream from storage.
///
/// Process-wide, except in this crate's lib tests, where it is the calling thread's (as
/// `decode_max_scope` without the restore): tests run in parallel, and one raising the limit
/// would move another's passes of 8 to 15 tokens between the decode kernels and the GEMM, whose
/// rounding differs, while it compares them bit for bit.
pub fn set_decode_max_tokens(n: usize) {
    #[cfg(test)]
    DECODE_MAX_HERE.with(|c| c.set(n.clamp(7, 15)));
    #[cfg(not(test))]
    DECODE_MAX_TOKENS.store(n.clamp(7, 15), std::sync::atomic::Ordering::Relaxed);
}

/// Restores the calling thread's previous [`decode_max_tokens`] when dropped (see
/// [`decode_max_scope`]).
#[must_use]
pub(crate) struct DecodeMaxScope(usize);

impl Drop for DecodeMaxScope {
    fn drop(&mut self) {
        DECODE_MAX_HERE.with(|c| c.set(self.0));
    }
}

/// [`set_decode_max_tokens`] for the calling thread only (and the pool jobs it runs) until the
/// returned guard drops: for one call's batched passes, without touching the passes other
/// threads run meanwhile or the limit a speculative decoder raised process-wide.
pub(crate) fn decode_max_scope(n: usize) -> DecodeMaxScope {
    DecodeMaxScope(DECODE_MAX_HERE.with(|c| c.replace(n.clamp(7, 15))))
}

/// The per-thread settings a pool job takes from the thread that runs the region: the
/// prompt-processing flag ([`lm_prefill`]), [`decode_max_scope`]'s limit, the prefill GEMM of a
/// pass run for another machine ([`PassKernels::run`]) and (lib tests) the MoE batching switch.
#[derive(Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct ThreadSettings {
    lm_prefill: bool,
    decode_max: usize,
    moe_batched: u8,
    prefill_gemm: u8,
    act_planes: u16,
}

impl ThreadSettings {
    /// The calling thread's.
    pub(crate) fn current() -> Self {
        ThreadSettings {
            lm_prefill: in_lm_prefill(),
            decode_max: DECODE_MAX_HERE.with(|c| c.get()),
            moe_batched: MOE_BATCHED_HERE.with(|c| c.get()),
            prefill_gemm: PREFILL_GEMM_HERE.with(|c| c.get()),
            act_planes: crate::quant::act_planes_here(),
        }
    }

    /// Runs `f` with these settings on the calling thread (a pool worker), restoring its own
    /// afterwards.
    pub(crate) fn run<R>(self, f: impl FnOnce() -> R) -> R {
        struct Restore(ThreadSettings);
        impl Drop for Restore {
            fn drop(&mut self) {
                self.0.install();
            }
        }
        let own = ThreadSettings::current();
        if self == own {
            return f();
        }
        let _restore = Restore(own);
        self.install();
        f()
    }

    fn install(self) {
        LM_PREFILL.with(|c| c.set(self.lm_prefill));
        DECODE_MAX_HERE.with(|c| c.set(self.decode_max));
        MOE_BATCHED_HERE.with(|c| c.set(self.moe_batched));
        PREFILL_GEMM_HERE.with(|c| c.set(self.prefill_gemm));
        crate::quant::set_act_planes_here(self.act_planes);
    }
}

/// What decides, beside a pass's own tokens, which kernels its quantized matmuls take: read on
/// the thread that runs the pass, none of it a property of the model. The two halves of a split
/// model ([`crate::split`]) are two threads of two processes: the front's goes with each pass,
/// and the worker runs its half under it ([`PassKernels::run`]), so that a matmul of the last
/// layers is chosen as one machine would choose it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PassKernels {
    /// Inside [`lm_prefill`].
    lm_prefill: bool,
    /// The prefill GEMM selected, `Auto` and `Exact` resolved ([`prefill_effective`]): which
    /// kernel that is on a machine is [`prefill_kernel`]'s matter, by what its CPU has.
    prefill: PrefillGemm,
    /// [`decode_max_tokens`].
    decode_max: usize,
}

impl PassKernels {
    /// The calling thread's.
    pub(crate) fn current() -> Self {
        PassKernels {
            lm_prefill: in_lm_prefill(),
            prefill: prefill_effective(),
            decode_max: decode_max_tokens(),
        }
    }

    /// These with the prefill GEMM `g` (`Auto` and `Exact` resolved as [`prefill_effective`]
    /// resolves them here): a model that takes its prompt passes on other kernels than the
    /// process's default runs them under it ([`PassKernels::run`]).
    pub(crate) fn with_prefill(self, g: PrefillGemm) -> Self {
        let prefill = match g {
            PrefillGemm::Auto if self.lm_prefill => PrefillGemm::Fast,
            PrefillGemm::Auto | PrefillGemm::Exact => PrefillGemm::Sme,
            g => g,
        };
        PassKernels { prefill, ..self }
    }

    /// As nine bits: the flag, the GEMM ([`gemm_code`]) and the limit.
    pub(crate) fn bits(self) -> u32 {
        self.lm_prefill as u32 | (gemm_code(self.prefill) as u32) << 1 | (self.decode_max as u32) << 5
    }

    /// From [`PassKernels::bits`]; None for what no thread has (a limit outside 7..=15, a GEMM
    /// left to choose).
    pub(crate) fn from_bits(b: u32) -> Option<Self> {
        let (code, decode_max) = ((b >> 1 & 15) as u8, (b >> 5 & 15) as usize);
        if b >> 9 != 0 || !(2..=7).contains(&code) || !(7..=15).contains(&decode_max) {
            return None;
        }
        Some(PassKernels {
            lm_prefill: b & 1 != 0,
            prefill: gemm_of(code),
            decode_max,
        })
    }

    /// Runs `f` with these on the calling thread and in the pool jobs it runs, whatever the
    /// process-wide settings are meanwhile; the thread's own come back afterwards.
    pub(crate) fn run<R>(self, f: impl FnOnce() -> R) -> R {
        ThreadSettings {
            lm_prefill: self.lm_prefill,
            decode_max: self.decode_max,
            prefill_gemm: gemm_code(self.prefill),
            ..ThreadSettings::current()
        }
        .run(f)
    }
}

/// Whether decode passes run a gated MLP's projections, activation and quantization in one
/// region ([`matmul_quant_glu`]): 0 off, 1 on, 2 not read yet (`OXINFER_DECODE_GLU=0` turns it
/// off).
static GLU_FUSED: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(2);

/// See [`set_glu_fused`].
pub(crate) fn glu_fused() -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    match GLU_FUSED.load(Relaxed) {
        2 => {
            let on = std::env::var("OXINFER_DECODE_GLU").map_or(true, |v| v != "0");
            GLU_FUSED.store(on as u8, Relaxed);
            on
        }
        v => v == 1,
    }
}

/// For benchmarks: `false` runs a decode pass's gated MLP as separate steps (a region for the
/// gate and up projections, one for the activation, the down projection's quantization on the
/// calling thread), as before [`matmul_quant_glu`]. Results are identical.
#[doc(hidden)]
pub fn set_glu_fused(on: bool) {
    GLU_FUSED.store(on as u8, std::sync::atomic::Ordering::Relaxed);
}

/// Kernels for quantized decode passes of 2 or more tokens (speculative verification). All three
/// give bit-identical rows whatever the token count; they differ in speed only.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum MultiTokenKernels {
    /// SMMLA (i8mm) when the CPU has it (Apple A15 / M2 and later, Armv8.6 cores), else SDOT.
    Auto,
    /// One weight row at a time against all tokens with SDOT (no i8mm).
    Dot,
    /// The older token-pair loop (each weight block unpacked once per pair of tokens).
    Pairs,
}

static MULTI_KERNELS: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Selects the multi-token decode kernels (default `Auto`; also `OXINFER_MULTI=auto|dot|pairs`).
pub fn set_multi_token_kernels(k: MultiTokenKernels) {
    let v = match k {
        MultiTokenKernels::Auto => 1,
        MultiTokenKernels::Dot => 2,
        MultiTokenKernels::Pairs => 3,
    };
    MULTI_KERNELS.store(v, std::sync::atomic::Ordering::Relaxed);
}

/// The multi-token decode kernels in use.
pub fn multi_token_kernels() -> MultiTokenKernels {
    let mut v = MULTI_KERNELS.load(std::sync::atomic::Ordering::Relaxed);
    if v == 0 {
        set_multi_token_kernels(match std::env::var("OXINFER_MULTI").as_deref() {
            Ok("dot") => MultiTokenKernels::Dot,
            Ok("pairs") => MultiTokenKernels::Pairs,
            _ => MultiTokenKernels::Auto,
        });
        v = MULTI_KERNELS.load(std::sync::atomic::Ordering::Relaxed);
    }
    match v {
        2 => MultiTokenKernels::Dot,
        3 => MultiTokenKernels::Pairs,
        _ => MultiTokenKernels::Auto,
    }
}

/// Kernels for quantized (and, with SME, float-stored) prefill matmuls on the CPU (more than
/// [`decode_max_tokens`] tokens).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum PrefillGemm {
    /// The default: `Fast` (llama.cpp's int8 activation rounding on most rows, SME beside it
    /// where present; `F32` on x86-64 without AVX-512 VNNI or AVX-VNNI and elsewhere) in a language model's
    /// prompt processing (inside
    /// [`lm_prefill`]), `Exact` everywhere else (vision and audio towers, diffusion models,
    /// embeddings, text encoders). [`PrefillGemm::Exact`] opts out everywhere.
    Auto,
    /// The exact products: `Sme` where the CPU has SME (Apple M4 and later), else `F32`. Logits
    /// as with the f32 GEMM (bit-identical on Llama 3.2 and Qwen3).
    Exact,
    /// The f32 GEMM on the Scalable Matrix Extension's outer-product tiles (Apple M4 and later):
    /// f32 activations, each product accumulated in input order like the NEON FMA GEMM (logits
    /// bit-identical to `F32` on Llama 3.2 and Qwen3, KL 4e-7 on Gemma 4 12B); `F32` without SME.
    Sme,
    /// The SME GEMM on part of the row blocks (7/16, `OXINFER_SME_SHARE`) and `Int8x2` on the
    /// cores' NEON units for the rest, at the same time (~10-20% faster than `Sme` alone); which
    /// kernel computes a block does not depend on timing. `Int8x2` without SME (`F32` where
    /// there is no int8 GEMM either).
    Hybrid,
    /// `Hybrid` with `Int8` on the NEON units (5/16 of the blocks on SME): the fastest, with
    /// llama.cpp's activation rounding on most rows (KL ~1e-4..1e-3 against `F32`). `Int8`
    /// without SME, also on x86-64 with AVX-512 VNNI or AVX-VNNI.
    Fast,
    /// The int8 GEMM (aarch64 `SDOT` or `SMMLA`, x86-64 with AVX-512 VNNI or AVX-VNNI) with the activations as two
    /// int8 planes per block of 32 (a value and its rounding residual: about 16-bit precision);
    /// `F32` elsewhere.
    Int8x2,
    /// `Int8x2` with a third plane, the residual of the first two: an activation to a float32's
    /// own precision, at three times `Int8`'s integer products; `F32` elsewhere.
    Int8x3,
    /// The int8 GEMM with one int8 plane, the decode kernels' rounding: faster than `Int8x2`,
    /// less precise (KL ~1e-3 against `F32` after a 2.5k-token prompt). aarch64 (`SDOT` or `SMMLA`) and
    /// x86-64 with AVX-512 VNNI or AVX-VNNI (`vpdpbusd`); `F32` elsewhere.
    Int8,
    /// Dequantized weights times f32 activations on the NEON / AVX2 FMA GEMM.
    F32,
}

impl std::str::FromStr for PrefillGemm {
    type Err = anyhow::Error;
    fn from_str(s: &str) -> anyhow::Result<Self> {
        Ok(match s {
            "auto" | "default" | "" => Self::Auto,
            "exact" | "precise" => Self::Exact,
            "sme" => Self::Sme,
            "hybrid" => Self::Hybrid,
            "fast" => Self::Fast,
            "int8x2" => Self::Int8x2,
            "int8x3" => Self::Int8x3,
            "int8" => Self::Int8,
            "f32" | "float" | "fma" | "off" | "0" => Self::F32,
            _ => anyhow::bail!("prefill GEMM must be auto, exact, sme, hybrid, fast, int8x2, int8x3, int8 or f32, not {s:?}"),
        })
    }
}

static PREFILL_GEMM: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Selects the CPU prefill GEMM (default `Auto`, i.e. `Fast`; also
/// `OXINFER_PREFILL_GEMM=auto|exact|sme|hybrid|fast|int8x2|int8x3|int8|f32`). Decoding (up to [`decode_max_tokens`]
/// tokens) is not affected.
pub fn set_prefill_gemm(g: PrefillGemm) {
    PREFILL_GEMM.store(gemm_code(g), std::sync::atomic::Ordering::Relaxed);
}

/// A [`PrefillGemm`] as a number from 1 (0 stands for "not set").
fn gemm_code(g: PrefillGemm) -> u8 {
    match g {
        PrefillGemm::Auto => 1,
        PrefillGemm::Sme => 2,
        PrefillGemm::Hybrid => 3,
        PrefillGemm::Fast => 4,
        PrefillGemm::Int8x2 => 5,
        PrefillGemm::Int8 => 6,
        PrefillGemm::F32 => 7,
        PrefillGemm::Exact => 8,
        PrefillGemm::Int8x3 => 9,
    }
}

/// The [`PrefillGemm`] of a [`gemm_code`].
fn gemm_of(v: u8) -> PrefillGemm {
    match v {
        1 => PrefillGemm::Auto,
        2 => PrefillGemm::Sme,
        3 => PrefillGemm::Hybrid,
        4 => PrefillGemm::Fast,
        5 => PrefillGemm::Int8x2,
        6 => PrefillGemm::Int8,
        8 => PrefillGemm::Exact,
        9 => PrefillGemm::Int8x3,
        _ => PrefillGemm::F32,
    }
}

/// The CPU prefill GEMM selected (see [`prefill_kernel`] for the one that runs).
pub fn prefill_gemm() -> PrefillGemm {
    // A pass run for another machine: that machine's choice.
    let here = PREFILL_GEMM_HERE.with(|c| c.get());
    if here != 0 {
        return gemm_of(here);
    }
    process_prefill_gemm()
}

/// The process's choice, independent of the CPU prompt or split pass running on this thread.
/// A CUDA plan keeps this choice when shared with other threads.
pub(crate) fn process_prefill_gemm() -> PrefillGemm {
    let mut v = PREFILL_GEMM.load(std::sync::atomic::Ordering::Relaxed);
    if v == 0 {
        let g = std::env::var("OXINFER_PREFILL_GEMM")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(PrefillGemm::Auto);
        set_prefill_gemm(g);
        v = PREFILL_GEMM.load(std::sync::atomic::Ordering::Relaxed);
    }
    gemm_of(v)
}

thread_local! {
    /// Set while this thread (or the pool job it runs for such a thread) processes a language
    /// model's prompt: `PrefillGemm::Auto` means `Fast` there.
    // Already const; clippy (1.100) still flags it on Android's thread-local implementation.
    #[allow(clippy::missing_const_for_thread_local)]
    static LM_PREFILL: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Runs `f` as a language model's prompt processing: the default prefill GEMM ([`PrefillGemm::Auto`])
/// takes llama.cpp's int8 activation rounding ([`PrefillGemm::Fast`]) for the matmuls it runs,
/// also those the thread pool runs for it.
pub fn lm_prefill<R>(f: impl FnOnce() -> R) -> R {
    let prev = LM_PREFILL.with(|c| c.replace(true));
    let r = f();
    LM_PREFILL.with(|c| c.set(prev));
    r
}

/// Puts the calling thread's previous setting back when dropped ([`prompt_gemm_scope`]).
#[must_use]
pub(crate) struct PromptGemmScope(bool);

impl Drop for PromptGemmScope {
    fn drop(&mut self) {
        if self.0 {
            PREFILL_GEMM_HERE.with(|c| c.set(0));
        }
    }
}

/// A model's own prompt GEMM: until the guard drops, the passes this thread runs as a language
/// model's prompt ([`lm_prefill`]) take `g` where the selection is left to the default
/// ([`PrefillGemm::Auto`]: nothing set by [`set_prefill_gemm`], `OXINFER_PREFILL_GEMM` or a
/// pass run for another machine). Passes outside a prompt keep `Exact`.
pub(crate) fn prompt_gemm_scope(g: Option<PrefillGemm>) -> PromptGemmScope {
    let Some(g) = g else { return PromptGemmScope(false) };
    let own = in_lm_prefill() && PREFILL_GEMM_HERE.with(|c| c.get()) == 0 && prefill_gemm() == PrefillGemm::Auto;
    if own {
        PREFILL_GEMM_HERE.with(|c| c.set(gemm_code(g)));
    }
    PromptGemmScope(own)
}

/// Runs `f` with the exact prefill GEMM ([`PrefillGemm::Exact`]) for the prompt passes of
/// this thread, whatever is selected and whatever a model would choose for its own prompts:
/// the CPU's half of a comparison with a device whose products take float32 activations
/// ([`crate::devcheck`]), where the default's int8 rounding of the activations would be
/// the larger part of the distance.
pub(crate) fn exact_prefill_here<R>(f: impl FnOnce() -> R) -> R {
    struct Reset(u8);
    impl Drop for Reset {
        fn drop(&mut self) {
            PREFILL_GEMM_HERE.with(|c| c.set(self.0));
        }
    }
    let _reset = Reset(PREFILL_GEMM_HERE.with(|c| c.replace(gemm_code(PrefillGemm::Exact))));
    f()
}

/// Whether this thread is inside [`lm_prefill`].
pub(crate) fn in_lm_prefill() -> bool {
    LM_PREFILL.with(|c| c.get())
}

/// The selected prefill GEMM with `Auto` and `Exact` resolved (`Fast` and `Sme`).
fn prefill_effective() -> PrefillGemm {
    match prefill_gemm() {
        PrefillGemm::Auto if in_lm_prefill() => PrefillGemm::Fast,
        PrefillGemm::Auto => PrefillGemm::Sme,
        PrefillGemm::Exact => PrefillGemm::Sme,
        g => g,
    }
}

/// The CPU prefill GEMM that runs on this machine for the selected [`prefill_gemm`]: `Sme`
/// (also for `Hybrid` and `Fast` with SME), `Int8x3`, `Int8x2` or `Int8` (aarch64, x86-64 with
/// AVX-512 VNNI or AVX-VNNI) or `F32`.
pub fn prefill_kernel() -> PrefillGemm {
    let sme = sme_available();
    // The int8 GEMMs (one to three planes): aarch64, and x86-64 with AVX-512 VNNI or AVX-VNNI.
    #[cfg(target_arch = "x86_64")]
    let int8 = i8gemm::enabled();
    #[cfg(not(target_arch = "x86_64"))]
    let int8 = cfg!(target_arch = "aarch64");
    match prefill_effective() {
        PrefillGemm::Sme | PrefillGemm::Hybrid | PrefillGemm::Fast if sme => PrefillGemm::Sme,
        PrefillGemm::Hybrid | PrefillGemm::Int8x2 if int8 => PrefillGemm::Int8x2,
        PrefillGemm::Int8x3 if int8 => PrefillGemm::Int8x3,
        PrefillGemm::Fast | PrefillGemm::Int8 if int8 => PrefillGemm::Int8,
        _ => PrefillGemm::F32,
    }
}

/// The prompt GEMM of the models whose routers turn the int8 rounding of a prompt into other
/// experts (Inkling-2, Qwen4's routed models, Gemma 4 26B-A4B) where none is selected: the
/// three-plane int8 GEMM on an aarch64 CPU without SME that is not Apple's, the exact kernels
/// elsewhere. On a DGX Spark the three planes leave a prompt's positions 1e-11 to 9e-7 in mean
/// KL from the float GEMM's on Inkling-2 Mini and Qwen4-35B-A3B (2e-9 to 7e-4 on Gemma 4
/// 26B-A4B), the greedy texts decoded after them part from the float pass's where those after
/// a float prompt do (none of seven on Inkling-2 Mini and on Gemma, the same two of seven on
/// Qwen4; one, four and three after two planes; five, six and six after one), and a prompt of
/// 16 to 86 tokens is read 1.04 to 1.34 times as fast as on the float GEMM (1.4 to 2.2 times
/// on Gemma), one of 456 to 471 tokens 1.00 to 1.07 times. On x86-64 the three-plane GEMM
/// alone is slower than the float one (0.43 to 0.86 of it on a Threadripper 9970X, no real
/// file read), and with SME the exact kernels are the SME ones, where it was not measured.
/// On an Apple CPU (M3 Ultra, no SME, Inkling-2 Mini AD-Q4_K) the float GEMM is as fast: the
/// three planes read six prompts of 21 to 48 tokens 1.00 to 1.08 times as fast and one of 542
/// tokens 0.98 times, and of the seven texts decoded after them two part from the float
/// pass's where one does after a float prompt. So Apple CPUs keep the exact kernels
/// (docs/performance.md).
pub fn routed_prompt_gemm() -> PrefillGemm {
    if cfg!(all(target_arch = "aarch64", not(target_vendor = "apple"))) && !sme_available() {
        PrefillGemm::Int8x3
    } else {
        PrefillGemm::Exact
    }
}

/// Whether the CPU has SME in the shape the SME GEMM uses (512-bit streaming vectors).
pub fn sme_available() -> bool {
    #[cfg(target_arch = "aarch64")]
    {
        sme::available()
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        false
    }
}

/// The activation planes of this pass's int8 GEMM (None: not the int8 GEMM).
fn i8_planes() -> Option<usize> {
    match prefill_kernel() {
        PrefillGemm::Int8x3 => Some(3),
        PrefillGemm::Int8x2 => Some(2),
        PrefillGemm::Int8 => Some(1),
        _ => None,
    }
}

/// Most activation planes of the int8 prefill GEMMs.
#[cfg_attr(not(any(target_arch = "aarch64", target_arch = "x86_64")), allow(dead_code))]
pub(crate) const I8_MAX_PLANES: usize = 3;

/// The step of plane `p` (from 0) of a block of activations in the int8 prefill GEMMs, where
/// the first plane's is `s1 = amax / 127`, and what the plane's residuals are multiplied by
/// before rounding (`inv = 127 / amax`): each plane's step is the 254th of the one before (a
/// residual is within half a step, so within 127 of the next plane's).
#[cfg_attr(not(any(target_arch = "aarch64", target_arch = "x86_64")), allow(dead_code))]
#[inline(always)]
pub(crate) fn i8_plane_step(s1: f32, inv: f32, p: usize) -> (f32, f32) {
    match p {
        0 => (s1, inv),
        1 => (s1 / 254.0, inv * 254.0),
        _ => (s1 / 254.0 * (1.0 / 254.0), inv * 64516.0),
    }
}

/// The planes of one block of 32 activations as the int8 prefill GEMMs of every CPU round them
/// (their scalar form, for the tests): each plane's step and int8 values.
#[cfg(test)]
pub(crate) fn i8_planes_ref(x: &[f32; 32], np: usize) -> Vec<(f32, [i8; 32])> {
    let amax = x.iter().fold(0f32, |m, v| m.max(v.abs()));
    let (s1, inv) = (amax / 127.0, if amax > 0.0 { 127.0 / amax } else { 0.0 });
    let mut e = *x;
    (0..np)
        .map(|p| {
            let (sp, ip) = i8_plane_step(s1, inv, p);
            let q: [i8; 32] = std::array::from_fn(|i| crate::quant::round_quant(e[i] * ip).clamp(-128.0, 127.0) as i8);
            for (e, &q) in e.iter_mut().zip(&q) {
                *e = reference_fma(-(q as f32), sp, *e);
            }
            (sp, q)
        })
        .collect()
}

/// Use a single rounding in the scalar reference even on MinGW systems
/// whose fmaf in the C runtime rounds the product first. The x86 tests
/// comparing fused kernels already require an FMA-capable CPU.
#[cfg_attr(not(test), allow(dead_code))]
#[inline]
pub(crate) fn reference_fma(a: f32, b: f32, c: f32) -> f32 {
    #[cfg(all(target_arch = "x86_64", windows, target_env = "gnu"))]
    if std::is_x86_feature_detected!("fma") {
        #[target_feature(enable = "fma")]
        unsafe fn fused(a: f32, b: f32, c: f32) -> f32 {
            a.mul_add(b, c)
        }
        // SAFETY: checked above.
        return unsafe { fused(a, b, c) };
    }
    a.mul_add(b, c)
}

static MOE_UNBATCHED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// For benchmarks: `false` runs the routed experts of MoE decode and verification passes one
/// matmul at a time (the older path) instead of one batch per stage. Results are identical.
///
/// In this crate's lib tests it is the calling thread's (see [`set_decode_max_tokens`]), so that
/// tests comparing both paths in parallel each run the path they ask for.
#[doc(hidden)]
pub fn set_moe_batched(on: bool) {
    #[cfg(test)]
    MOE_BATCHED_HERE.with(|c| c.set(if on { 1 } else { 2 }));
    #[cfg(not(test))]
    MOE_UNBATCHED.store(!on, std::sync::atomic::Ordering::Relaxed);
}

/// See [`set_moe_batched`].
pub(crate) fn moe_batched() -> bool {
    match MOE_BATCHED_HERE.with(|c| c.get()) {
        0 => !MOE_UNBATCHED.load(std::sync::atomic::Ordering::Relaxed),
        v => v == 1,
    }
}

/// Whether this CPU has the int8 matrix-multiply instructions (Arm i8mm: SMMLA).
pub fn cpu_has_i8mm() -> bool {
    #[cfg(target_arch = "aarch64")]
    {
        std::arch::is_aarch64_feature_detected!("i8mm")
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        false
    }
}

/// Most tokens the multi-token decode kernels take in one pass.
const MULTI_MAX: usize = 16;

/// The widest column (token) group of the multi-token kernels that instantiate a one-row kernel
/// per token count (the blocks-of-32 formats: GGUF Q8_0, Q4_0, ..., and Q4).
pub(crate) const COLS_MAX: usize = 8;

/// Weight bytes per row tile of those kernels: each tile is re-read (from cache) once per column
/// group while the group's activations stay in L1.
const COLS_TILE_BYTES: usize = 64 * 1024;

/// Int8 activation bytes a column group may span (`n_in` per token), so that they stay in L1
/// while a row tile streams past.
const COLS_ACT_BYTES: usize = 64 * 1024;

/// Runs `f(c0, c1, ta, tb)` over row tiles `ta..tb` of `r0..r1` (rows of `row_bytes`) and, within
/// each tile, over column groups `c0..c1` of `t` tokens of `n_in` int8 activations: groups of at
/// most `COLS_MAX` tokens, and of at most `COLS_ACT_BYTES` of activations (but 2 tokens at
/// least), as few and as even as possible (9 = 5 + 4, 16 = 8 + 8).
pub(crate) fn col_tiles(t: usize, n_in: usize, r0: usize, r1: usize, row_bytes: usize, mut f: impl FnMut(usize, usize, usize, usize)) {
    let wmax = (COLS_ACT_BYTES / n_in.max(1)).clamp(2, COLS_MAX);
    let n = t.div_ceil(wmax);
    let tile = (COLS_TILE_BYTES / row_bytes.max(1)).max(4);
    let mut ta = r0;
    while ta < r1 {
        let tb = (ta + tile).min(r1);
        for g in 0..n {
            f(g * t / n, (g + 1) * t / n, ta, tb);
        }
        ta = tb;
    }
}

/// `$go!(W)` with the literal `W` equal to the column-group width `$w` (1..=`COLS_MAX`).
macro_rules! with_cols {
    ($w:expr, $go:ident) => {
        match $w {
            1 => $go!(1),
            2 => $go!(2),
            3 => $go!(3),
            4 => $go!(4),
            5 => $go!(5),
            6 => $go!(6),
            7 => $go!(7),
            8 => $go!(8),
            w => unreachable!("column group of {w}"),
        }
    };
}
pub(crate) use with_cols;

/// Several quantized matmuls sharing the same f32 input `x` ([t, n_in]); each job is `(matrix, y [t, n_out])`.
pub fn matmul_quant_multi<M: QMat>(jobs: &mut [(&M, &mut [f32])], x: &[f32], t: usize) {
    matmul_quant_multi_at(jobs, x, t, decode_max_tokens())
}

/// [`matmul_quant_multi`] with the decode kernels up to `decode_max` tokens.
pub(crate) fn matmul_quant_multi_at<M: QMat>(jobs: &mut [(&M, &mut [f32])], x: &[f32], t: usize, decode_max: usize) {
    matmul_quant_multi_post_at(jobs, x, t, decode_max, None)
}

/// [`matmul_quant_multi_at`] with `post` (see [`Post`]) run by the pool job of each block of
/// outputs as soon as it is computed.
pub(crate) fn matmul_quant_multi_post_at<M: QMat>(
    jobs: &mut [(&M, &mut [f32])],
    x: &[f32],
    t: usize,
    decode_max: usize,
    post: Option<Post>,
) {
    if t == 0 || jobs.is_empty() {
        return;
    }
    let n_in = jobs[0].0.n_in();
    assert_eq!(x.len(), t * n_in, "input shape mismatch");
    let mut total_bytes = 0usize;
    let refs: Vec<QJobRef<M>> = jobs
        .iter_mut()
        .map(|(m, y)| {
            assert_eq!(m.n_in(), n_in, "all jobs must share n_in");
            assert_eq!(y.len(), t * m.n_out(), "output shape mismatch");
            total_bytes += m.bytes();
            QJobRef {
                m: *m,
                y: SendPtr(y.as_mut_ptr()),
            }
        })
        .collect();
    let _timer = prof::start(Cat::Matmul);
    prof::add_bytes(total_bytes);

    let nthreads = pool::threads();
    // `Hybrid` / `Fast` with SME give the row blocks to two kernels that round differently
    // (see `path` below), by the blocks' numbers: the blocks are then laid out as for
    // `HYBRID_LAYOUT_THREADS` threads whatever the pool has, so that the rounding of a row
    // is the matrix's and the prompt's alone and not the thread count's.
    #[cfg(target_arch = "aarch64")]
    let nthreads = if t > decode_max
        && prefill_kernel() == PrefillGemm::Sme
        && sme::fits(n_in)
        && matches!(prefill_effective(), PrefillGemm::Hybrid | PrefillGemm::Fast)
    {
        HYBRID_LAYOUT_THREADS
    } else {
        nthreads
    };
    let bytes_per_row = (total_bytes / refs.iter().map(|j| j.m.n_out()).sum::<usize>()).max(1);
    let target = (total_bytes / (nthreads * 8)).max(128 * 1024);
    // Multiples of 32 rows (whole SME panels), 16 is enough elsewhere.
    let rq = if t > decode_max && prefill_kernel() == PrefillGemm::Sme {
        32
    } else {
        16
    };
    let rows_per_block = (target / bytes_per_row).max(rq) / rq * rq;
    // Decode: int8 dot products (float-stored weights: dequantize + f32 GEMM). Prefill: the
    // selected `PrefillGemm` (see `Path`).
    let gemm = t > decode_max;
    // The cache-blocked x86 GEMM: enough rows per job to reuse each block of activations,
    // few enough tokens for a block to stay in L2 (see `gemm_tuning`).
    #[cfg(target_arch = "x86_64")]
    let blocked = (gemm && blocked_prefill(t)).then(gemm_tuning);
    // The cache-blocked NEON GEMM of aarch64 Linux: the same.
    #[cfg(target_arch = "aarch64")]
    let blocked = if gemm && prefill_kernel() != PrefillGemm::Sme {
        gemm_tuning()
    } else {
        None
    };
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let blocked: Option<(usize, usize, usize)> = None;
    let rows_per_block = blocked.map_or(rows_per_block, |(_, rows, _)| rows_per_block.clamp(rows, 2 * rows));
    // The int8 GEMM of x86-64 (when any matrix takes it): its own rows and tokens per job (each
    // row is unpacked once per job, so a job takes as many tokens as its cache blocks allow).
    #[cfg(target_arch = "x86_64")]
    let i8_job = (gemm && i8_planes().is_some() && refs.iter().any(|j| j.m.i8_layout().is_some())).then(i8gemm::tuning);
    #[cfg(not(target_arch = "x86_64"))]
    let i8_job: Option<(usize, usize, usize, usize)> = None;
    let rows_per_block = i8_job.map_or(rows_per_block, |(rows, ..)| rows);
    #[cfg(not(target_arch = "aarch64"))]
    let split_tail = i8_job.is_some();
    // The int8 GEMM of aarch64 Linux: jobs of its own size (see `i8gemm::job_rows`).
    #[cfg(target_arch = "aarch64")]
    let (rows_per_block, split_tail) = match i8gemm::job_rows(t, nthreads) {
        Some(job) if gemm && i8_planes().is_some() && refs.iter().any(|j| j.m.i8_layout().is_some()) => job,
        _ => (rows_per_block, false),
    };
    let mut blocks: Vec<(u32, u32, u32)> = Vec::new();
    for (j, job) in refs.iter().enumerate() {
        let mut r = 0;
        while r < job.m.n_out() {
            let r1 = (r + rows_per_block).min(job.m.n_out());
            blocks.push((j as u32, r as u32, r1 as u32));
            r = r1;
        }
    }
    // The int8 GEMM's last wave of row blocks in halves: equal jobs end when their slowest
    // thread does (a job that started late, or shares its core), and the halves let the others
    // take the rest. (Which job computes a row does not change its result.)
    if split_tail && blocks.len() > nthreads {
        for (j, r0, r1) in blocks.split_off(blocks.len() - nthreads) {
            let mid = (r0 + (r1 - r0) / 2).next_multiple_of(8).min(r1);
            blocks.push((j, r0, mid));
            if mid < r1 {
                blocks.push((j, mid, r1));
            }
        }
    }
    #[cfg(target_arch = "aarch64")]
    let sme_on = gemm && prefill_kernel() == PrefillGemm::Sme && sme::fits(n_in);
    #[cfg(not(target_arch = "aarch64"))]
    let sme_on = false;
    // `Hybrid` / `Fast` with SME: the SME units take a share of the row blocks and the cores'
    // NEON the rest (int8x2 / int8), at the same time.
    let selected = prefill_effective();
    let hybrid = sme_on && matches!(selected, PrefillGemm::Hybrid | PrefillGemm::Fast);
    let planes = if !gemm {
        None
    } else if hybrid {
        Some(if selected == PrefillGemm::Hybrid { 2 } else { 1 })
    } else {
        i8_planes()
    };
    let (tchunks, tc) = if gemm { token_split(blocks.len(), t, nthreads) } else { (1, t) };
    let (tchunks, tc) = match blocked {
        Some((_, _, tokens)) if tc > tokens => (t.div_ceil(tokens), tokens),
        _ => (tchunks, tc),
    };
    let (tchunks, tc) = match i8_job {
        Some((_, tokens, ..)) => (t.div_ceil(tokens), tokens),
        None => (tchunks, tc),
    };
    // SME: whole 32-token tiles per chunk.
    let (tchunks, tc) = if sme_on {
        (t.div_ceil(tc.next_multiple_of(32)), tc.next_multiple_of(32))
    } else {
        (tchunks, tc)
    };
    let (share, _) = hybrid_tuning(selected == PrefillGemm::Fast);
    let path = |b: usize| -> Path {
        let m = refs[blocks[b / tchunks].0 as usize].m;
        let int8 = planes.is_some() && m.i8_layout().is_some();
        if !gemm {
            if !m.dense() {
                Path::Decode
            } else if m.bf16_dots() && n_in.is_multiple_of(32) {
                Path::Bf16Dots
            } else {
                Path::F32
            }
        } else if sme_on && !(int8 && hybrid && (b * share / 16 == (b + 1) * share / 16)) {
            Path::Sme
        } else if int8 {
            Path::I8
        } else {
            Path::F32
        }
    };
    let n_jobs = blocks.len() * tchunks;
    let mut uses = [false; 5];
    for b in 0..n_jobs {
        uses[path(b) as usize] = true;
    }
    let xt = uses[Path::F32 as usize].then(|| pack_xt(x, t, n_in));
    #[cfg(target_arch = "aarch64")]
    let xs32 = uses[Path::Sme as usize].then(|| sme::pack_x(x, t, n_in));
    let xa = uses[Path::Decode as usize].then(|| decode_act(refs.iter().map(|j| j.m), x, t, n_in));
    #[cfg(target_arch = "aarch64")]
    let xg = uses[Path::I8 as usize].then(|| i8gemm::I8Act::new(x, t, n_in, planes.unwrap()));
    #[cfg(target_arch = "x86_64")]
    let xg = uses[Path::I8 as usize].then(|| {
        let sums = i8gemm::Sums::for_layouts(refs.iter().filter_map(|j| j.m.i8_layout()));
        i8gemm::I8Act::new(x, t, n_in, planes.unwrap(), sums)
    });
    let mode = multi_token_kernels();
    // Two tokens: the pair kernels already unpack each block once, and keep both accumulators in
    // registers.
    // (The rows the kernels read: as many times the tokens as the activations have planes.)
    let ka = xa.as_ref().map(|xa| xa.kern());
    let kt = ka.map_or(t, |ka| ka.t);
    let multi = !gemm && (3..=MULTI_MAX).contains(&kt) && mode != MultiTokenKernels::Pairs;
    let pairs =
        (multi && mode == MultiTokenKernels::Auto && cpu_has_i8mm() && refs.iter().any(|j| !j.m.dense() && j.m.multi(kt) == Some(true)))
            .then(|| PairAct::new(ka.unwrap()));
    #[cfg(target_arch = "x86_64")]
    if let Some(ka) = ka.filter(|ka| lanes_wanted(ka, mode) && refs.iter().any(|j| j.m.lanes(kt))) {
        ka.lanes();
    }
    let run = |b: usize| {
        let (j, r0, r1) = blocks[b / tchunks];
        let job = refs[j as usize];
        let (r0, r1) = (r0 as usize, r1 as usize);
        let c0 = (b % tchunks) * tc;
        if c0 >= t {
            return;
        }
        let c1 = (c0 + tc).min(t);
        match path(b) {
            #[cfg(target_arch = "aarch64")]
            Path::Sme => unsafe { sme::gemm_rows(job.m, xs32.as_ref().unwrap(), c0, c1, r0, r1, job.y.get()) },
            #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
            Path::I8 => unsafe { i8gemm::gemm_rows(job.m, xg.as_ref().unwrap(), c0, c1, r0, r1, job.y.get()) },
            path @ (Path::F32 | Path::Bf16Dots) => {
                let xs = &x[c0 * n_in..c1 * n_in];
                let xts = (path == Path::F32).then(|| &xt.as_deref().unwrap()[c0 / TN * n_in * TN..]);
                unsafe { matmul_quant_block(job.m, xs, xts, c1 - c0, r0, r1, job.y.get().add(c0 * job.m.n_out())) }
            }
            Path::Decode => unsafe { decode_rows(job.m, xa.as_ref().unwrap(), pairs.as_ref(), multi, job.y.get(), r0, r1) },
            #[allow(unreachable_patterns)]
            _ => unreachable!(),
        }
        if let Some(p) = post {
            let n_out = job.m.n_out();
            for c in c0..c1 {
                // SAFETY: this job owns rows r0..r1 of these tokens.
                let y = unsafe { std::slice::from_raw_parts_mut(job.y.get().add(c * n_out + r0), r1 - r0) };
                p(j as usize, c, r0, y);
            }
        }
    };
    if !hybrid {
        pool::run(n_jobs, &run);
        return;
    }
    let (sq, nq): (Vec<usize>, Vec<usize>) = (0..n_jobs).partition(|&b| path(b) == Path::Sme);
    two_queues(&sq, &nq, &run);
}

/// Runs the blocks of two queues (`sq` on the SME units, `nq` on the NEON units) at the same
/// time: the first `sme_threads` tasks start on `sq`, the others on `nq`; each moves to the
/// other queue when its own is empty. Which kernel computes a block depends on the block only,
/// so results do not depend on the timing.
fn two_queues(sq: &[usize], nq: &[usize], run: &(dyn Fn(usize) + Sync)) {
    let (si, ni) = (std::sync::atomic::AtomicUsize::new(0), std::sync::atomic::AtomicUsize::new(0));
    let (_, sme_threads) = hybrid_tuning(false);
    pool::run(pool::threads(), &|w| {
        let order = if w < sme_threads {
            [(sq, &si), (nq, &ni)]
        } else {
            [(nq, &ni), (sq, &si)]
        };
        for (q, i) in order {
            loop {
                let k = i.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if k >= q.len() {
                    break;
                }
                run(q[k]);
            }
        }
    });
}

/// How the driver computes one block of a quantized matmul.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Path {
    Sme,
    I8,
    F32,
    Decode,
    Bf16Dots,
}

/// The hybrid prefill's SME share of the row blocks (in sixteenths; `fast`: against int8 rows)
/// and the number of tasks that start on the SME blocks (`OXINFER_SME_SHARE`,
/// `OXINFER_SME_THREADS`). M5 Max, Qwen3-8B Q8_0 pp512: int8x2 rows do best at 6-8 of 16 on
/// SME, int8 rows at 3-6.
fn hybrid_tuning(fast: bool) -> (usize, usize) {
    static T: std::sync::OnceLock<(Option<usize>, usize)> = std::sync::OnceLock::new();
    let (share, threads) = *T.get_or_init(|| {
        let e = |k: &str| std::env::var(k).ok().and_then(|v| v.parse().ok());
        (
            e("OXINFER_SME_SHARE").map(|s: usize| s.min(16)),
            e("OXINFER_SME_THREADS").unwrap_or(4),
        )
    });
    (share.unwrap_or(if fast { 5 } else { 7 }), threads)
}

/// The SME share (in sixteenths) of the grouped matmuls' blocks (mixture-of-experts prefill) in
/// `hybrid` / `fast` (`OXINFER_GROUPED_SME_SHARE`).
#[cfg(target_arch = "aarch64")]
fn grouped_sme_share(fast: bool) -> usize {
    static S: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    let s = *S.get_or_init(|| {
        std::env::var("OXINFER_GROUPED_SME_SHARE")
            .ok()
            .and_then(|v| v.parse().ok())
            .map(|s: usize| s.min(16))
    });
    s.unwrap_or(if fast { 0 } else { 7 })
}

/// The decode kernels' activations of `x` (`t` rows of `n_in`) for the matrices `ms`: the
/// per-256 form ([`crate::quant::Q8K`]) when it is on and a matrix reads it, the per-32 form
/// unless every quantized matrix reads the per-256 one.
fn decode_act<'a, M: QMat + 'a>(ms: impl Iterator<Item = &'a M>, x: &[f32], t: usize, n_in: usize) -> QAct {
    let np = crate::quant::act_planes(crate::quant::ActUse::Dense);
    crate::quant::quantize_for(x, t, n_in, np, ms.filter(|m| !m.dense()).map(QMat::q8k))
}

/// Whether a decode pass over `xa` may read it with the tokens side by side ([`QMat::lanes`]).
#[cfg(target_arch = "x86_64")]
fn lanes_wanted(xa: &QAct, mode: MultiTokenKernels) -> bool {
    xa.per32 && (2..=MULTI_MAX).contains(&xa.t) && mode != MultiTokenKernels::Pairs
}

/// Decode kernels: rows `r0..r1` of `m` against all `xa.t` activation rows into `y[c*n_out + r]`,
/// with the multi-token kernels when `multi` (and the matrix has them), else token pairs.
unsafe fn decode_rows<M: QMat>(m: &M, xa: &QAct, pairs: Option<&PairAct>, multi: bool, y: *mut f32, r0: usize, r1: usize) {
    let Some(w) = xa.planes.as_deref() else {
        return unsafe { decode_rows_plane(m, xa, pairs, multi, y, r0, r1) };
    };
    // Several planes ([`QAct::planes`]): each token's rows as so many tokens of the kernels
    // (which unpack a weight block once for all of them), into this thread's buffer, and their
    // sum in the planes' order.
    let (t, n_out, n) = (xa.t, m.n_out(), r1 - r0);
    let np = w.t / t;
    // All the rows at once on the multi-token kernels (several tokens whose rows they take),
    // else a token's rows at a time. Where the outputs are too wide for a buffer of every row
    // (a vocabulary's, several tokens): a token's rows at a time, or a row at a time.
    let cap = PLANES_TMP_MAX.load(std::sync::atomic::Ordering::Relaxed);
    let fits = w.t * n_out <= cap;
    // A pass's rows ([`plane_runs`]): all at once on the multi-token kernels, in runs of whole
    // tokens that fit them ([`QAct::row_groups`], each over a tile of weight rows while it is
    // in the cache), or a token's rows at a time on the kernels of a few activation rows. A
    // row's sums are those of its one-token kernel whichever it is.
    let mode = multi_token_kernels();
    let runs = if t == 1 || !multi_wanted(mode) || m.dense() {
        None
    } else {
        plane_runs(w.t)
    };
    let most = runs.unwrap_or(MULTI_MAX);
    let grouped = fits && runs.is_some() && w.t > most;
    // A single multi-plane token can fill an SMMLA tile too. Use the pairs
    // prepared for its planes when this matrix takes them. Other jobs sharing
    // these inputs keep their fixed-width kernel.
    let paired = t == 1 && pairs.is_some() && multi && m.multi(np) == Some(true);
    let per_token = !grouped && !paired && (t == 1 || !multi || runs.is_none()) && (2..=4).contains(&np);
    // One token's planes can go into a compact result buffer at any input offset.
    // Keep them in place: gathering here would copy every plane for every row tile.
    let whole = fits && !per_token;
    let one_token = !whole && (2..=4).contains(&np) && np * n_out <= cap;
    PLANES_TMP.with(|tmp| {
        let mut tmp = tmp.borrow_mut();
        let need = if whole {
            w.t * n_out
        } else {
            n_out * if one_token { np } else { 1 }
        };
        if tmp.len() < need {
            tmp.resize(need, 0.0);
        }
        let p = tmp.as_mut_ptr();
        // SAFETY: this call owns rows `r0..r1` of every token's outputs; the kernels write
        // `p[c * n_out + r]` for the rows `c` of `w` (`p[r]` for one row at a time).
        unsafe {
            if grouped {
                let groups = w.row_groups(np, most);
                let row_bytes = (m.bytes() / n_out.max(1)).max(1);
                let tile = (COLS_TILE_BYTES / row_bytes).max(16) / 16 * 16;
                let i8mm = mode == MultiTokenKernels::Auto && cpu_has_i8mm();
                let mut ta = r0;
                while ta < r1 {
                    let tb = (ta + tile).min(r1);
                    for g in groups {
                        let gp = (i8mm && m.multi(g.xa.t) == Some(true)).then(|| g.pairs.get_or_init(|| PairAct::new(&g.xa)));
                        decode_rows_plane(m, &g.xa, gp, true, p.add(g.c0 * n_out), ta, tb);
                    }
                    ta = tb;
                }
            } else if whole {
                decode_rows_plane(m, w, pairs, multi, p, r0, r1);
            }
            for c in 0..t {
                let yr = std::slice::from_raw_parts_mut(y.add(c * n_out + r0), n);
                let row = |k: usize| std::slice::from_raw_parts(p.add(k * n_out + r0), n);
                if whole {
                    yr.copy_from_slice(row(np * c));
                } else if one_token {
                    m.rows_tc_into(w, np * c, np, p, r0, r1);
                    yr.copy_from_slice(row(0));
                } else {
                    m.rows_t1(w, np * c, y.add(c * n_out), r0, r1);
                }
                for k in 1..np {
                    if !whole && !one_token {
                        m.rows_t1(w, np * c + k, p, r0, r1);
                    }
                    let at = if whole {
                        np * c + k
                    } else if one_token {
                        k
                    } else {
                        0
                    };
                    for (o, l) in yr.iter_mut().zip(row(at)) {
                        *o += *l;
                    }
                }
            }
        }
    });
}

/// Whether passes of several tokens take the multi-token kernels at all.
fn multi_wanted(mode: MultiTokenKernels) -> bool {
    mode != MultiTokenKernels::Pairs
}

/// How [`decode_rows`] runs the `rows` rows of a pass of several tokens in planes: `None` a
/// token's rows at a time, else the most rows of a run on the multi-token kernels (all the rows
/// at once when they are no more). By default all at once up to [`MULTI_MAX`] rows and a token
/// at a time beyond, the fastest of what was measured on Inkling-2-Mini's passes of 4 and 7
/// tokens: on a DGX Spark (AD-Q4_K, three planes, 7 tokens, 21 rows) a token at a time 222 ms,
/// runs of 12 + 9 rows 259 to 262, of 6 or 3 rows 274 to 294; two planes (14 rows) at once 176
/// to 181, runs of 8 + 6 214 to 217, a token at a time 187 to 190; on a Threadripper 9970X the
/// 21 rows a token at a time 7 to 10 tok/s of prompt, in runs 4 to 7.
/// `OXINFER_PLANE_GROUP_ROWS` sets it for a measurement (0: a token at a time, else the rows of
/// a run, 2 to [`MULTI_MAX`]); the results are the same bits.
fn plane_runs(rows: usize) -> Option<usize> {
    static N: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    let env = *N.get_or_init(|| std::env::var("OXINFER_PLANE_GROUP_ROWS").ok().and_then(|v| v.parse::<usize>().ok()));
    let set = match PLANE_RUNS.load(std::sync::atomic::Ordering::Relaxed) {
        0 => env,
        n => Some(n - 1),
    };
    match set {
        Some(0) => None,
        Some(n) => Some(n.clamp(2, MULTI_MAX)),
        None => (rows <= MULTI_MAX).then_some(MULTI_MAX),
    }
}

/// [`plane_runs`]' setting plus one, over the environment's (0: none). Set by tests, which run
/// the other arrangements: the results are the same bits.
pub(crate) static PLANE_RUNS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Most elements of [`PLANES_TMP`] (the outputs of every row of a product with several planes
/// run whole). Lowered by tests, which run the narrower buffers' paths: the results are the same
/// bits.
pub(crate) static PLANES_TMP_MAX: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(1 << 20);

thread_local! {
    /// The outputs of the planes' rows in [`decode_rows`], before they are added.
    // Already const; clippy (1.100) still flags it on Android's thread-local implementation.
    #[allow(clippy::missing_const_for_thread_local)]
    static PLANES_TMP: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// [`decode_rows`] of one plane of the activations.
unsafe fn decode_rows_plane<M: QMat>(m: &M, xa: &QAct, pairs: Option<&PairAct>, multi: bool, y: *mut f32, r0: usize, r1: usize) {
    let t = xa.t;
    // (Two tokens: on the multi-token kernels only where the matrix has them side by side.)
    #[cfg(target_arch = "x86_64")]
    let multi = multi || (t == 2 && m.lanes(2) && multi_token_kernels() != MultiTokenKernels::Pairs);
    if multi && unsafe { m.rows_multi(xa, pairs, t, y, r0, r1) } {
        return;
    }
    let mut c = 0;
    while c < t {
        // Token pairs: the 3- and 4-token tiles keep 24-32 activation vectors live and
        // spill; re-reading a row block from cache per pair is cheaper (27B Q4, 4 tokens:
        // 1.7x faster). The row block stays in L2 between pairs.
        let tc = (t - c).min(2);
        unsafe {
            if tc == 1 {
                m.rows_t1(xa, c, y.add(c * m.n_out()), r0, r1)
            } else {
                m.rows_tc(xa, c, tc, y, r0, r1)
            }
        }
        c += tc;
    }
}

/// Quantized matmuls with their own (already quantized) inputs, in one parallel region: job
/// `(m, i, y)` is `y [xs[i].t, n_out] = xs[i] m^T` on the decode kernels, so each row is
/// bit-identical to [`matmul_quant_multi`] of that job alone on the f32 rows `xs[i]` was
/// quantized from (activations are quantized per row). For many small matmuls that would each
/// pay a parallel region (a mixture-of-experts layer's experts). Every input must have at most
/// [`decode_max_tokens`] rows (beyond that `matmul_quant_multi` takes the f32 GEMM), and no
/// matrix may be float-stored.
pub fn matmul_quant_batch<M: QMat>(xs: &[QAct], jobs: &mut [(&M, usize, &mut [f32])]) {
    if jobs.is_empty() {
        return;
    }
    let decode_max = decode_max_tokens();
    let mut total_bytes = 0usize;
    let refs: Vec<(QJobRef<M>, usize)> = jobs
        .iter_mut()
        .map(|(m, i, y)| {
            let xa = &xs[*i];
            assert_eq!(m.n_in(), xa.n_in, "input shape mismatch");
            assert_eq!(y.len(), xa.t * m.n_out(), "output shape mismatch");
            assert!(!m.dense() && xa.t <= decode_max, "batched matmuls run on the decode kernels only");
            total_bytes += m.bytes();
            (
                QJobRef {
                    m: *m,
                    y: SendPtr(y.as_mut_ptr()),
                },
                *i,
            )
        })
        .collect();
    let _timer = prof::start(Cat::Matmul);
    prof::add_bytes(total_bytes);
    let nthreads = pool::threads();
    let bytes_per_row = (total_bytes / refs.iter().map(|j| j.0.m.n_out()).sum::<usize>()).max(1);
    let target = (total_bytes / (nthreads * 8)).max(128 * 1024);
    let rows_per_block = (target / bytes_per_row).max(16) / 16 * 16;
    let mut blocks: Vec<(u32, u32, u32)> = Vec::new();
    for (j, (job, i)) in refs.iter().enumerate() {
        if xs[*i].t == 0 {
            continue;
        }
        let mut r = 0;
        while r < job.m.n_out() {
            let r1 = (r + rows_per_block).min(job.m.n_out());
            blocks.push((j as u32, r as u32, r1 as u32));
            r = r1;
        }
    }
    let mode = multi_token_kernels();
    let multi = |t: usize| (3..=MULTI_MAX).contains(&t) && mode != MultiTokenKernels::Pairs;
    let i8mm = mode == MultiTokenKernels::Auto && cpu_has_i8mm();
    let pairs: Vec<Option<PairAct>> = xs
        .iter()
        .enumerate()
        .map(|(i, xa)| {
            let ka = xa.kern();
            (i8mm && multi(ka.t) && refs.iter().any(|(j, ji)| *ji == i && j.m.multi(ka.t) == Some(true))).then(|| PairAct::new(ka))
        })
        .collect();
    #[cfg(target_arch = "x86_64")]
    for (i, xa) in xs.iter().enumerate() {
        let ka = xa.kern();
        if lanes_wanted(ka, mode) && refs.iter().any(|(j, ji)| *ji == i && j.m.lanes(ka.t)) {
            ka.lanes();
        }
    }
    pool::run(blocks.len(), &|b| {
        let (j, r0, r1) = blocks[b];
        let (job, i) = refs[j as usize];
        let xa = &xs[i];
        unsafe {
            decode_rows(
                job.m,
                xa,
                pairs[i].as_ref(),
                multi(xa.kern().t),
                job.y.get(),
                r0 as usize,
                r1 as usize,
            )
        }
    });
}

/// The gated projection of an MLP on the decode kernels, `t` tokens (at most
/// [`decode_max_tokens`]) of `x` ([t, n_in]): `act(gate x, up x)` (`act(g, u)` writes into `g`,
/// elementwise), returned quantized as the input of the down projection, in one parallel region.
/// Each task takes the same rows of `gate` and `up` (whole blocks of 32), applies the activation
/// to them and quantizes them, instead of a region for both matmuls, one for the activation and
/// the quantization of the whole row on the calling thread. Bit-identical to those steps: the
/// rows are the same kernels' and the activation and quantization work element by element and
/// block by block. Neither matrix may be float-stored, both have the same shape, and `n_out` is a
/// multiple of 32.
pub(crate) fn matmul_quant_glu<M: QMat>(gate: &M, up: &M, x: &[f32], t: usize, act: &(dyn Fn(&mut [f32], &mut [f32]) + Sync)) -> QAct {
    let (n_in, inter) = (gate.n_in(), gate.n_out());
    assert!(up.n_in() == n_in && up.n_out() == inter && inter.is_multiple_of(QBLOCK));
    assert!(!gate.dense() && !up.dense() && t <= decode_max_tokens());
    assert_eq!(x.len(), t * n_in, "input shape mismatch");
    let _timer = prof::start(Cat::Matmul);
    let total = gate.bytes() + up.bytes();
    prof::add_bytes(total);
    let xa = decode_act([gate, up].into_iter(), x, t, n_in);
    let mode = multi_token_kernels();
    let ka = xa.kern();
    let kt = ka.t;
    let multi = (3..=MULTI_MAX).contains(&kt) && mode != MultiTokenKernels::Pairs;
    let pairs =
        (multi && mode == MultiTokenKernels::Auto && cpu_has_i8mm() && (gate.multi(kt) == Some(true) || up.multi(kt) == Some(true)))
            .then(|| PairAct::new(ka));
    #[cfg(target_arch = "x86_64")]
    if lanes_wanted(ka, mode) && (gate.lanes(kt) || up.lanes(kt)) {
        ka.lanes();
    }
    // Blocks as `matmul_quant_multi` sizes them for the two matrices together, in whole blocks
    // of 32 rows of each.
    let target = (total / (pool::threads() * 8)).max(128 * 1024);
    let rows = ((target * inter / total.max(1) + QBLOCK / 2) / QBLOCK * QBLOCK).max(QBLOCK);
    let mut g = scratch_local(t * inter);
    let mut u = scratch_local(t * inter);
    let (gp, up_) = (SendPtr(g.as_mut_ptr()), SendPtr(u.as_mut_ptr()));
    let fill = crate::quant::QActFill::new(t, inter, crate::quant::act_planes(crate::quant::ActUse::MlpDown));
    // The per-256 form: the task that completes a block of 256 activations (counted in rows done)
    // quantizes it.
    use crate::quant::QK8K;
    use std::sync::atomic::{AtomicUsize, Ordering};
    let done: Vec<AtomicUsize> = (0..if fill.has_k() { t * inter / QK8K } else { 0 })
        .map(|_| AtomicUsize::new(0))
        .collect();
    pool::run(inter.div_ceil(rows), &|b| {
        let (r0, r1) = (b * rows, ((b + 1) * rows).min(inter));
        // SAFETY: tasks write disjoint rows `r0..r1` of every token's `g` and `u` (and the
        // matching blocks of `fill`), which outlive the region. A block of 256 is read whole by
        // the one task that counts its last rows, after every other task's writes to it (their
        // release, its acquire).
        unsafe {
            decode_rows(gate, &xa, pairs.as_ref(), multi, gp.get(), r0, r1);
            decode_rows(up, &xa, pairs.as_ref(), multi, up_.get(), r0, r1);
            for c in 0..t {
                let gs = std::slice::from_raw_parts_mut(gp.get().add(c * inter + r0), r1 - r0);
                let us = std::slice::from_raw_parts_mut(up_.get().add(c * inter + r0), r1 - r0);
                act(gs, us);
                fill.fill(c, r0, gs);
                if fill.has_k() {
                    for kb in r0 / QK8K..r1.div_ceil(QK8K) {
                        let n = r1.min((kb + 1) * QK8K) - r0.max(kb * QK8K);
                        if done[c * inter / QK8K + kb].fetch_add(n, Ordering::AcqRel) + n == QK8K {
                            let blk = std::slice::from_raw_parts(gp.get().add(c * inter + kb * QK8K), QK8K);
                            fill.fill_k(c, kb * QK8K, blk);
                        }
                    }
                }
            }
        }
    });
    recycle_local(g);
    recycle_local(u);
    fill.finish()
}

/// One gated projection of [`matmul_quant_glu_batch`]: `act(gate rows g0..g0 + inter, up rows
/// u0..u0 + inter)` of the input `xs[x]` (gate and up may be one matrix, as a mixture of experts'
/// fused gate / up projection).
pub(crate) struct GluJob<'m, M> {
    pub gate: &'m M,
    pub g0: usize,
    pub up: &'m M,
    pub u0: usize,
    pub x: usize,
    /// Whether this job's down projection reads Q8K activations when enabled.
    pub down_q8k: bool,
}

/// [`matmul_quant_glu`] for several gated projections with their own (quantized) inputs, and the
/// plain matmuls `plain` (as [`matmul_quant_batch`] runs them), all in one parallel region: a
/// mixture of experts' gate / up projections, activation and quantization for its down
/// projections (and, beside them, a matmul that does not depend on them). Return one input
/// per gated job in order (`xs[job.x].t` rows each), each the same as quantizing the
/// activation of [`matmul_quant_batch`]'s gate and up rows: the same kernels' rows, elementwise
/// activation, per-block quantization. `inter` is a multiple of 32; no matrix is float-stored and
/// no input has more than [`decode_max_tokens`] rows. `side`: `(n, f)`, `f(i)` for `i < n` run in
/// the region too (first: short tasks the step waits for, as a router).
pub(crate) fn matmul_quant_glu_batch<M: QMat>(
    xs: &[QAct],
    glu: &[GluJob<M>],
    inter: usize,
    act: &(dyn Fn(&mut [f32], &mut [f32]) + Sync),
    plain: &mut [(&M, usize, &mut [f32])],
    side: Option<(usize, &(dyn Fn(usize) + Sync))>,
) -> Vec<QAct> {
    assert!(inter.is_multiple_of(QBLOCK));
    let decode_max = decode_max_tokens();
    let _timer = prof::start(Cat::Matmul);
    let mut total = 0usize;
    for j in glu {
        let xa = &xs[j.x];
        assert!(j.gate.n_in() == xa.n_in && j.up.n_in() == xa.n_in && j.g0 + inter <= j.gate.n_out() && j.u0 + inter <= j.up.n_out());
        assert!(!j.gate.dense() && !j.up.dense() && xa.t <= decode_max);
        total += (j.gate.bytes() / j.gate.n_out() + j.up.bytes() / j.up.n_out()) * inter;
    }
    let mut plain_bytes = 0usize;
    let prefs: Vec<(QJobRef<M>, usize)> = plain
        .iter_mut()
        .map(|(m, i, y)| {
            let xa = &xs[*i];
            assert_eq!(m.n_in(), xa.n_in, "input shape mismatch");
            assert_eq!(y.len(), xa.t * m.n_out(), "output shape mismatch");
            assert!(!m.dense() && xa.t <= decode_max);
            plain_bytes += m.bytes();
            (
                QJobRef {
                    m: *m,
                    y: SendPtr(y.as_mut_ptr()),
                },
                *i,
            )
        })
        .collect();
    prof::add_bytes(total + plain_bytes);
    let all = total + plain_bytes;
    let target = (all / (pool::threads() * 8)).max(128 * 1024);
    // Output rows: job `j`'s start, and the gate / up outputs of each job (`[t, n_out]` of the
    // whole matrix, as the decode kernels write them; one buffer when gate and up are one).
    // All jobs use disjoint slices of one scratch buffer. Reuse it across
    // layers even as the distribution of tokens over the experts changes.
    let sizes = |j: &GluJob<M>| {
        let t = xs[j.x].t;
        let g = t * j.gate.n_out();
        let u = if std::ptr::eq(j.gate, j.up) { 0 } else { t * j.up.n_out() };
        (g, u)
    };
    let mut row0 = Vec::with_capacity(glu.len());
    let (mut rows, mut values) = (0, 0);
    for j in glu {
        row0.push(rows);
        rows += xs[j.x].t;
        let (g, u) = sizes(j);
        values += g + u;
    }
    let mut buf = scratch_local(values);
    let mut rest = &mut buf[..];
    let mut take = |n| {
        let (head, tail) = std::mem::take(&mut rest).split_at_mut(n);
        rest = tail;
        SendPtr(head.as_mut_ptr())
    };
    let ptrs: Vec<_> = glu
        .iter()
        .map(|j| {
            let (g, u) = sizes(j);
            let gp = take(g);
            (gp, if u == 0 { gp } else { take(u) })
        })
        .collect();
    // Write directly into the activations for each down projection. This avoids a
    // second allocation and copy of all rows, their scales, sums and residual planes.
    let np = crate::quant::act_planes(crate::quant::ActUse::ExpertDown);
    let fills: Vec<_> = glu
        .iter()
        .map(|j| crate::quant::QActFill::for_matrix(xs[j.x].t, inter, np, j.down_q8k))
        .collect();
    use crate::quant::QK8K;
    use std::sync::atomic::{AtomicUsize, Ordering};
    let done: Vec<AtomicUsize> = (0..if fills.iter().any(crate::quant::QActFill::has_k) {
        rows * inter / QK8K
    } else {
        0
    })
        .map(|_| AtomicUsize::new(0))
        .collect();
    // Tasks: (job, r0, r1), gated jobs first (job < glu.len()), then the plain ones.
    let mut blocks: Vec<(u32, u32, u32)> = Vec::new();
    for (ji, j) in glu.iter().enumerate() {
        if xs[j.x].t == 0 {
            continue;
        }
        // Whole blocks of 32 rows of gate and up, as `matmul_quant_glu` sizes them.
        let per_row = j.gate.bytes() / j.gate.n_out() + j.up.bytes() / j.up.n_out();
        let rb = ((target / per_row.max(1) + QBLOCK / 2) / QBLOCK * QBLOCK).max(QBLOCK);
        let mut r = 0;
        while r < inter {
            let r1 = (r + rb).min(inter);
            blocks.push((ji as u32, r as u32, r1 as u32));
            r = r1;
        }
    }
    let ng = glu.len();
    if plain_bytes > 0 {
        let bytes_per_row = (plain_bytes / prefs.iter().map(|j| j.0.m.n_out()).sum::<usize>().max(1)).max(1);
        let rpb = (target / bytes_per_row).max(16) / 16 * 16;
        for (j, (job, i)) in prefs.iter().enumerate() {
            if xs[*i].t == 0 {
                continue;
            }
            let mut r = 0;
            while r < job.m.n_out() {
                let r1 = (r + rpb).min(job.m.n_out());
                blocks.push(((ng + j) as u32, r as u32, r1 as u32));
                r = r1;
            }
        }
    }
    let mode = multi_token_kernels();
    let multi = |t: usize| (3..=MULTI_MAX).contains(&t) && mode != MultiTokenKernels::Pairs;
    let i8mm = mode == MultiTokenKernels::Auto && cpu_has_i8mm();
    let pairs: Vec<Option<PairAct>> = xs
        .iter()
        .enumerate()
        .map(|(i, xa)| {
            let ka = xa.kern();
            let wants = glu
                .iter()
                .filter(|j| j.x == i)
                .any(|j| j.gate.multi(ka.t) == Some(true) || j.up.multi(ka.t) == Some(true))
                || prefs.iter().any(|(j, ji)| *ji == i && j.m.multi(ka.t) == Some(true));
            (i8mm && multi(ka.t) && wants).then(|| PairAct::new(ka))
        })
        .collect();
    #[cfg(target_arch = "x86_64")]
    for (i, xa) in xs.iter().enumerate() {
        let ka = xa.kern();
        let wants = glu.iter().filter(|j| j.x == i).any(|j| j.gate.lanes(ka.t) || j.up.lanes(ka.t))
            || prefs.iter().any(|(j, ji)| *ji == i && j.m.lanes(ka.t));
        if lanes_wanted(ka, mode) && wants {
            ka.lanes();
        }
    }
    let ns = side.map_or(0, |s| s.0);
    pool::run(ns + blocks.len(), &|b| {
        if b < ns {
            return (side.unwrap().1)(b);
        }
        let (j, r0, r1) = blocks[b - ns];
        let (j, r0, r1) = (j as usize, r0 as usize, r1 as usize);
        if j >= ng {
            let (job, i) = prefs[j - ng];
            let xa = &xs[i];
            unsafe { decode_rows(job.m, xa, pairs[i].as_ref(), multi(xa.kern().t), job.y.get(), r0, r1) };
            return;
        }
        let job = &glu[j];
        let fill = &fills[j];
        let xa = &xs[job.x];
        let (gp, up_) = ptrs[j];
        let (gn, un) = (job.gate.n_out(), job.up.n_out());
        // SAFETY: tasks write disjoint rows of every token's gate and up outputs (and the
        // matching blocks of `fill`), which outlive the region; a block of 256 is read whole by
        // the one task that counts its last rows, after the other tasks' writes (as in
        // `matmul_quant_glu`).
        unsafe {
            let p = pairs[job.x].as_ref();
            let multi = multi(xa.kern().t);
            decode_rows(job.gate, xa, p, multi, gp.get(), job.g0 + r0, job.g0 + r1);
            decode_rows(job.up, xa, p, multi, up_.get(), job.u0 + r0, job.u0 + r1);
            for c in 0..xa.t {
                let gs = std::slice::from_raw_parts_mut(gp.get().add(c * gn + job.g0 + r0), r1 - r0);
                let us = std::slice::from_raw_parts_mut(up_.get().add(c * un + job.u0 + r0), r1 - r0);
                act(gs, us);
                fill.fill(c, r0, gs);
                if fill.has_k() {
                    let row = row0[j] + c;
                    for kb in r0 / QK8K..r1.div_ceil(QK8K) {
                        let n = r1.min((kb + 1) * QK8K) - r0.max(kb * QK8K);
                        if done[row * inter / QK8K + kb].fetch_add(n, Ordering::AcqRel) + n == QK8K {
                            let blk = std::slice::from_raw_parts(gp.get().add(c * gn + job.g0 + kb * QK8K), QK8K);
                            fill.fill_k(c, kb * QK8K, blk);
                        }
                    }
                }
            }
        }
    });
    recycle_local(buf);
    fills.into_iter().map(crate::quant::QActFill::finish).collect()
}

#[cfg(target_arch = "x86_64")]
fn blocked_prefill(t: usize) -> bool {
    simd::avx512() || (t >= 16 && simd::avx2())
}

/// Tuning of the cache-blocked x86 prefill GEMM ([`gemm_blocked`]): columns per block
/// (`OXINFER_GEMM_KB`, a multiple of 256), rows per pool job (`OXINFER_GEMM_ROWS`, a multiple of
/// 16) and tokens per pool job (`OXINFER_GEMM_TOKENS`, a multiple of 16). None of them changes a
/// result. Defaults for 1 MiB of L2 per core: a job's activations for one column block
/// (`tokens * kb` floats, 512 KiB) and its partial sums (`rows * tokens` floats) stay in L2
/// while the job's rows pass over them, and 16 dequantized rows of a column block (32 KiB) in L1.
/// AVX2 caps the default panel at 128 tokens (256 KiB of activations) for smaller L2 caches.
#[cfg(target_arch = "x86_64")]
fn gemm_tuning() -> (usize, usize, usize) {
    static T: std::sync::OnceLock<(usize, usize, usize)> = std::sync::OnceLock::new();
    *T.get_or_init(|| {
        let e = |k: &str, d: usize, q: usize| {
            let v: usize = std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
            (v / q * q).max(q)
        };
        let wide = simd::avx512();
        (
            e("OXINFER_GEMM_KB", 512, 256),
            e("OXINFER_GEMM_ROWS", 64, 16),
            e("OXINFER_GEMM_TOKENS", if wide { 256 } else { 128 }, 16),
        )
    })
}

/// Tuning of the cache-blocked NEON prefill GEMM (aarch64 [`gemm_blocked`]): columns per block
/// (`OXINFER_GEMM_KB`, a multiple of 256; 0: whole rows, no blocking), rows per pool job
/// (`OXINFER_GEMM_ROWS`, a multiple of 16) and tokens per pool job (`OXINFER_GEMM_TOKENS`, a
/// multiple of 8). None of them changes a result. None (whole rows) is the default outside
/// Linux: the blocking was measured on a DGX Spark only (Cortex-X925 / A725, 2 MiB / 512 KiB of
/// L2 per core), where every 8 rows otherwise stream the whole packed prompt from memory (18 MB
/// at 256 tokens x 17408 inputs). Defaults for 512 KiB of L2: a job's activations of one column
/// block (256 tokens x 256 columns of f32: 256 KiB) and its partial sums (32 rows x 256 tokens:
/// 32 KiB) stay in L2 while its rows pass, 8 dequantized rows of the block (8 KiB) in L1.
#[cfg(target_arch = "aarch64")]
fn gemm_tuning() -> Option<(usize, usize, usize)> {
    static T: std::sync::OnceLock<Option<(usize, usize, usize)>> = std::sync::OnceLock::new();
    *T.get_or_init(|| {
        let e = |k: &str, d: usize, q: usize| {
            let v: usize = std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
            v / q * q
        };
        let kb = e(
            "OXINFER_GEMM_KB",
            if cfg!(any(target_os = "linux", target_os = "fullrust")) {
                256
            } else {
                0
            },
            256,
        );
        (kb > 0).then(|| (kb, e("OXINFER_GEMM_ROWS", 32, 16).max(16), e("OXINFER_GEMM_TOKENS", 256, 8).max(8)))
    })
}

/// The prefill GEMM on NEON, cache-blocked (see [`gemm_tuning`]): rows `r0..` of `m` (whole
/// groups of 8) times the `t` tokens of `xt` (8-token panels from the first token on), into
/// `y[c * n_out + r]`. The columns go in blocks of `kb`: each group of 8 rows is dequantized
/// for those columns only and multiplied with every token panel before the next block, the
/// partial sums kept between blocks. Every output is still one fused multiply-add chain over
/// the columns in order from zero, so the results are bit-identical to the 8x8 GEMM over whole
/// rows.
///
/// Returns the first row it did not compute: `r0` when the format cannot be dequantized by
/// column blocks ([`QMat::dequantize_block`]), else the end of the last whole group of 8 rows.
#[cfg(target_arch = "aarch64")]
unsafe fn gemm_blocked<M: QMat>(m: &M, xt: &[f32], t: usize, kb: usize, r0: usize, r1: usize, y: *mut f32) -> usize {
    let (n_in, n_out) = (m.n_in(), m.n_out());
    let full = r0 + (r1 - r0) / 8 * 8;
    if full == r0 || t == 0 || n_in == 0 {
        return r0;
    }
    let (np, ng) = (t.div_ceil(TN), (full - r0) / 8);
    SCRATCH.with(|s| {
        let mut s = s.borrow_mut();
        let need = 8 * kb + ng * np * 64;
        if s.len() < need {
            s.resize(need, 0.0);
        }
        let (w, acc) = s.split_at_mut(8 * kb);
        let acc = &mut acc[..ng * np * 64];
        acc.fill(0.0);
        let mut k0 = 0;
        while k0 < n_in {
            let kn = (n_in - k0).min(kb);
            for g in 0..ng {
                let rg = r0 + 8 * g;
                if !m.dequantize_block(rg, rg + 8, k0, k0 + kn, &mut w[..8 * kn]) {
                    // The columns are the same for every row: only the first call can decline.
                    assert!(k0 == 0 && g == 0, "column blocks declined after the first");
                    return r0;
                }
                for p in 0..np {
                    let panel = xt.as_ptr().add((p * n_in + k0) * TN);
                    let sums = acc.as_mut_ptr().add((g * np + p) * 64);
                    if t - p * TN <= 4 {
                        simd::gemm_acc::<1>(w.as_ptr(), kn, panel, sums);
                    } else {
                        simd::gemm_8x8_acc(w.as_ptr(), kn, panel, sums);
                    }
                }
            }
            k0 += kn;
        }
        for p in 0..np {
            for c in 0..(t - TN * p).min(TN) {
                let yc = y.add((TN * p + c) * n_out + r0);
                for g in 0..ng {
                    let a = &acc[(g * np + p) * 64..(g * np + p + 1) * 64];
                    for r in 0..8 {
                        *yc.add(8 * g + r) = a[8 * r + c];
                    }
                }
            }
        }
        full
    })
}

/// The prefill GEMM on AVX-512 and AVX2, cache-blocked: rows `r0..` of `m` (whole groups of 8) times the
/// `t` tokens of `xt` (8-token panels from the first token on), into `y[c * n_out + r]`. The
/// columns go in blocks of `kb`: each block of 16 rows is dequantized for those columns only and
/// multiplied with every token before the next one, the partial sums kept between blocks. Every
/// output is still one fused multiply-add chain over the columns in order from zero, so the
/// results are bit-identical to the 8x8 GEMM's; what changes is that a row block no longer
/// streams the whole of `xt` (megabytes) from L3 or memory once per 8 rows.
///
/// Returns the first row it did not compute: `r0` when the format cannot be dequantized by
/// column blocks ([`QMat::dequantize_block`]), else the end of the last whole group of 8 rows.
#[cfg(target_arch = "x86_64")]
unsafe fn gemm_blocked<M: QMat>(m: &M, xt: &[f32], t: usize, kb: usize, r0: usize, r1: usize, y: *mut f32) -> usize {
    let (n_in, n_out) = (m.n_in(), m.n_out());
    let full = r0 + (r1 - r0) / 8 * 8;
    if full == r0 || t == 0 || n_in == 0 {
        return r0;
    }
    let wide = simd::avx512();
    // For one panel of up to eight tokens, complete 16-row groups
    // accumulate in token order. An eight-row tail keeps the usual layout.
    let short = wide && t <= TN && n_in.is_multiple_of(16) && kb.is_multiple_of(16);
    // Panels of 16 tokens (two of `xt`'s), groups of 16 rows (the last one may have 8).
    let (tiles, np, ng) = (t.div_ceil(TN), t.div_ceil(2 * TN), (full - r0).div_ceil(16));
    SCRATCH.with(|s| {
        let mut s = s.borrow_mut();
        let need = 16 * kb + ng * np * 256;
        if s.len() < need {
            s.resize(need, 0.0);
        }
        let (w, acc) = s.split_at_mut(16 * kb);
        let acc = &mut acc[..ng * np * 256];
        acc.fill(0.0);
        let mut k0 = 0;
        while k0 < n_in {
            let kn = (n_in - k0).min(kb);
            for g in 0..ng {
                let rg = r0 + 16 * g;
                let rows = (full - rg).min(16);
                if !m.dequantize_block(rg, rg + rows, k0, k0 + kn, &mut w[..rows * kn]) {
                    // The columns are the same for every row: only the first call can decline.
                    assert!(k0 == 0 && g == 0, "column blocks declined after the first");
                    return r0;
                }
                let panels = xt.as_ptr().add(k0 * TN);
                let sums = acc.as_mut_ptr().add(g * np * 256);
                if short && rows == 16 {
                    simd::gemm_short::<f32, true>(w.as_ptr(), kn, panels, t, sums, 16);
                } else if wide {
                    simd::gemm_acc_avx512(w.as_ptr(), rows, kn, panels, n_in * TN, tiles, sums);
                } else {
                    simd::gemm_acc_avx2(w.as_ptr(), rows, kn, panels, n_in * TN, tiles, sums);
                }
            }
            k0 += kn;
        }
        simd::gemm_store(acc, full - r0, t, y.add(r0), n_out, short);
        full
    })
}

/// Prefill with quantized weights: dequantize 8 rows at a time into a thread-local f32 scratch
/// and run the f32 GEMM tiles over all tokens (x86-64 with AVX2 or AVX-512 and aarch64 Linux:
/// [`gemm_blocked`]).
unsafe fn matmul_quant_block_prefill<M: QMat>(m: &M, x: &[f32], xt: &[f32], t: usize, r0: usize, r1: usize, y: *mut f32) {
    matmul_quant_block(m, x, Some(xt), t, r0, r1, y)
}

/// Without a packed activation tile use the BF16 decode kernels'
/// dot-product order on each group of expanded rows.
unsafe fn matmul_quant_block<M: QMat>(m: &M, x: &[f32], xt: Option<&[f32]>, t: usize, r0: usize, r1: usize, y: *mut f32) {
    let n_in = m.n_in();
    let n_out = m.n_out();
    let dots = xt.is_none();
    let xt = xt.unwrap_or_default();
    #[cfg(target_arch = "x86_64")]
    let wide = simd::avx512() && !dots;
    #[cfg(target_arch = "x86_64")]
    let r0 = if !dots && blocked_prefill(t) {
        gemm_blocked(m, xt, t, gemm_tuning().0, r0, r1, y)
    } else {
        r0
    };
    #[cfg(target_arch = "aarch64")]
    let r0 = match gemm_tuning().filter(|_| !dots) {
        Some((kb, ..)) => gemm_blocked(m, xt, t, kb, r0, r1, y),
        None => r0,
    };
    // If the blocked kernel covered every row, avoid growing each
    // worker's scratch to eight full rows just for the empty fallback.
    if r0 == r1 {
        return;
    }
    SCRATCH.with(|s| {
        let mut s = s.borrow_mut();
        if s.len() < 8 * n_in {
            s.resize(8 * n_in, 0.0);
        }
        let mut r = r0;
        while r < r1 {
            let rows = (r1 - r).min(8);
            m.dequantize_rows(r, r + rows, &mut s[..rows * n_in]);
            #[cfg(has_simd)]
            {
                let sp = s.as_ptr();
                #[cfg(target_arch = "x86_64")]
                if wide && rows == 8 {
                    // A format without column blocks: whole rows, two panels per step.
                    simd::gemm_tiles_avx512::<f32>(sp, rows, n_in, xt.as_ptr(), 0, t.div_ceil(TN), t, y, n_out, r);
                    r += rows;
                    continue;
                }
                if rows == 8 && !dots {
                    let tiles = t.div_ceil(TN);
                    for tile in 0..tiles {
                        let c0 = tile * TN;
                        simd::gemm_8x8::<f32>(sp, n_in, xt.as_ptr().add(tile * n_in * TN), y, n_out, r, c0, (t - c0).min(TN));
                    }
                } else if n_in.is_multiple_of(32) {
                    let mut c = 0;
                    while c < t {
                        let tc = (t - c).min(4);
                        simd::block_tc::<f32>(sp, n_in, x.as_ptr(), y.add(r), n_out, 0, rows, c, tc);
                        c += tc;
                    }
                } else {
                    scalar_rows_f32(&s[..rows * n_in], n_in, x, t, y.add(r), n_out, rows);
                }
            }
            #[cfg(not(has_simd))]
            {
                let _ = (xt, dots);
                scalar_rows_f32(&s[..rows * n_in], n_in, x, t, y.add(r), n_out, rows);
            }
            r += rows;
        }
    });
}

/// Reference path: f32 rows `w` ([rows, n_in]) times all tokens, stored at `y[c*n_out + i]`.
unsafe fn scalar_rows_f32(w: &[f32], n_in: usize, x: &[f32], t: usize, y: *mut f32, n_out: usize, rows: usize) {
    for i in 0..rows {
        for c in 0..t {
            *y.add(c * n_out + i) = dot(&w[i * n_in..(i + 1) * n_in], &x[c * n_in..(c + 1) * n_in]);
        }
    }
}

/// Dot product of a bf16 row with an f32 vector (NEON path requires `len % 32 == 0`).
#[inline]
pub fn dot_bf16(w: &[u16], x: &[f32]) -> f32 {
    debug_assert_eq!(w.len(), x.len());
    #[cfg(has_simd)]
    {
        if w.len().is_multiple_of(32) {
            let o = unsafe { simd::kernel::<u16, 1, 1, 4, 8>(w.as_ptr(), 0, x.as_ptr(), 0, w.len()) };
            return o[0][0];
        }
    }
    // 8 independent lanes so it vectorizes.
    let mut acc = [0f32; 8];
    let (wc, wr) = w.as_chunks::<8>();
    let (xc, xr) = x.as_chunks::<8>();
    for (a, b) in wc.iter().zip(xc) {
        for i in 0..8 {
            acc[i] += bf16_to_f32(a[i]) * b[i];
        }
    }
    let mut s: f32 = acc.iter().sum();
    for (&a, &b) in wr.iter().zip(xr) {
        s += bf16_to_f32(a) * b;
    }
    s
}

/// f32 dot product with 8 independent accumulators (auto-vectorizes).
#[inline]
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let n = a.len();
    let mut acc = [0f32; 8];
    let chunks = n / 8;
    for i in 0..chunks {
        let a8 = &a[i * 8..i * 8 + 8];
        let b8 = &b[i * 8..i * 8 + 8];
        for j in 0..8 {
            acc[j] += a8[j] * b8[j];
        }
    }
    let mut s = acc.iter().sum::<f32>();
    for i in chunks * 8..n {
        s += a[i] * b[i];
    }
    s
}

/// [`dot`] of a bf16 row (widened exactly to f32) with `b`: the same eight lanes and the same
/// order of operations, so the result is bit for bit `dot` of the row's f32 copy, from half the
/// bytes.
#[inline]
pub fn dot_bf16_exact(a: &[u16], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let n = a.len();
    let mut acc = [0f32; 8];
    let (ac, ar) = a.as_chunks::<8>();
    let (bc, _) = b.as_chunks::<8>();
    for (a8, b8) in ac.iter().zip(bc) {
        for j in 0..8 {
            acc[j] += bf16_to_f32(a8[j]) * b8[j];
        }
    }
    let mut s = acc.iter().sum::<f32>();
    for (i, &w) in ar.iter().enumerate() {
        s += bf16_to_f32(w) * b[n - ar.len() + i];
    }
    s
}

/// An element of a KV cache row: f32, or IEEE half (`kv_cache=f16`), which the attention
/// kernels widen exactly to f32 as they load it. Every kernel generic over it does the f32
/// arithmetic of its f32 form on the widened values, so a half cache gives the bits of an f32
/// cache holding the same (half-rounded) values.
pub trait KvElem: Copy + Send + Sync + 'static {
    /// Whether the type is f32 itself (the kernels without a half form then take their own).
    const F32: bool;
    /// The value as f32 (exact).
    fn f32(self) -> f32;
    /// 8 values from `p`, widened.
    ///
    /// # Safety
    /// AVX2 and F16C (inlined into such functions only); `p` covers 8 values.
    #[cfg(target_arch = "x86_64")]
    unsafe fn ld8(p: *const Self) -> std::arch::x86_64::__m256;
    /// 16 values from `p`, widened.
    ///
    /// # Safety
    /// AVX-512F (inlined into such functions only); `p` covers 16 values.
    #[cfg(target_arch = "x86_64")]
    unsafe fn ld16(p: *const Self) -> std::arch::x86_64::__m512;
    /// 4 values from `p`, widened.
    ///
    /// # Safety
    /// `p` covers 4 values.
    #[cfg(target_arch = "aarch64")]
    unsafe fn ld4(p: *const Self) -> std::arch::aarch64::float32x4_t;
}

impl KvElem for f32 {
    const F32: bool = true;
    #[inline(always)]
    fn f32(self) -> f32 {
        self
    }
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn ld8(p: *const f32) -> std::arch::x86_64::__m256 {
        // SAFETY: per the contract.
        unsafe { std::arch::x86_64::_mm256_loadu_ps(p) }
    }
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn ld16(p: *const f32) -> std::arch::x86_64::__m512 {
        // SAFETY: per the contract.
        unsafe { std::arch::x86_64::_mm512_loadu_ps(p) }
    }
    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    unsafe fn ld4(p: *const f32) -> std::arch::aarch64::float32x4_t {
        // SAFETY: per the contract.
        unsafe { std::arch::aarch64::vld1q_f32(p) }
    }
}

impl KvElem for half::f16 {
    const F32: bool = false;
    #[inline(always)]
    fn f32(self) -> f32 {
        self.to_f32()
    }
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn ld8(p: *const half::f16) -> std::arch::x86_64::__m256 {
        use std::arch::x86_64::*;
        // SAFETY: per the contract.
        unsafe { _mm256_cvtph_ps(_mm_loadu_si128(p as *const __m128i)) }
    }
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn ld16(p: *const half::f16) -> std::arch::x86_64::__m512 {
        use std::arch::x86_64::*;
        // SAFETY: per the contract.
        unsafe { _mm512_cvtph_ps(_mm256_loadu_si256(p as *const __m256i)) }
    }
    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    unsafe fn ld4(p: *const half::f16) -> std::arch::aarch64::float32x4_t {
        // SAFETY: per the contract (FCVTL widens each half exactly, as `to_f32`).
        unsafe { simd::f16x4_to_f32(p as *const u16) }
    }
}

/// [`dot`] of `a` with a KV row `b` (widened), the same lanes and order.
#[inline]
pub(crate) fn dot_kv<T: KvElem>(a: &[f32], b: &[T]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let n = a.len();
    let mut acc = [0f32; 8];
    let chunks = n / 8;
    for i in 0..chunks {
        for j in 0..8 {
            acc[j] += a[i * 8 + j] * b[i * 8 + j].f32();
        }
    }
    let mut s = acc.iter().sum::<f32>();
    for i in chunks * 8..n {
        s += a[i] * b[i].f32();
    }
    s
}

/// `out[j] = dot(q, &keys[j * stride..][..q.len()])` for every `j`: the bits of [`dot`], with
/// several keys in flight at a time on x86-64 (each sum keeps its own order). Half keys are
/// widened as they load.
pub fn dots<T: KvElem>(q: &[f32], keys: &[T], stride: usize, out: &mut [f32]) {
    let (hd, n) = (q.len(), out.len());
    if n == 0 {
        return;
    }
    assert!(keys.len() >= (n - 1) * stride + hd, "keys too short");
    #[cfg(target_arch = "x86_64")]
    if simd::avx2() {
        // SAFETY: AVX2 (and so F16C) was detected; the lengths were checked above.
        unsafe { simd::dots_avx2(q.as_ptr(), hd, keys.as_ptr(), stride, n, out.as_mut_ptr()) };
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if attn_neon() {
        // SAFETY: the lengths were checked above.
        unsafe { simd::dots_neon(q.as_ptr(), hd, keys.as_ptr(), stride, n, out.as_mut_ptr()) };
        return;
    }
    for (j, o) in out.iter_mut().enumerate() {
        *o = dot_kv(q, &keys[j * stride..j * stride + hd]);
    }
}

/// `out[r * hd + c] = sum_j w[r * n + j] * values[j * stride + c]` for `out.len() / hd` rows of
/// `n = w.len() / rows` weights: each row is what [`axpy`] of every value row in order into a
/// zeroed row gives, bit for bit (attention outputs of the query heads that share a value
/// sequence). On x86-64 the sums stay in registers while the keys pass.
pub fn weighted_values<T: KvElem>(w: &[f32], values: &[T], stride: usize, hd: usize, out: &mut [f32]) {
    let rows = out.len() / hd.max(1);
    if rows == 0 || hd == 0 {
        return;
    }
    let n = w.len() / rows;
    assert!(out.len() == rows * hd && w.len() == rows * n);
    if n == 0 {
        out.fill(0.0);
        return;
    }
    assert!(values.len() >= (n - 1) * stride + hd, "values too short");
    #[allow(unused_mut)]
    let mut done = 0;
    #[cfg(target_arch = "x86_64")]
    if simd::avx2() {
        // SAFETY: AVX2 was detected; the lengths were checked above.
        done = unsafe { simd::weighted_values(w.as_ptr(), n, rows, n, values.as_ptr(), stride, hd, out.as_mut_ptr(), false) };
    }
    #[cfg(target_arch = "aarch64")]
    if attn_neon() {
        // SAFETY: the lengths were checked above.
        done = unsafe { simd::weighted_values_neon(w.as_ptr(), n, rows, n, values.as_ptr(), stride, hd, out.as_mut_ptr(), false) };
    }
    if done == hd {
        return;
    }
    // The columns left: one sum per element, in key order.
    for r in 0..rows {
        let o = &mut out[r * hd + done..(r + 1) * hd];
        o.fill(0.0);
        weighted_tail(&w[r * n..(r + 1) * n], &values[done..], stride, o);
    }
}

/// `out[r * hd + c] += sum_j w[r * ws + j] * values[j * stride + c]` for `j` in `0..n`, in order:
/// [`weighted_values`] continued from what `out` holds, with the rows of `w` `ws` apart. Keys
/// taken in consecutive chunks into rows that start at zero give [`weighted_values`]'s bits.
pub fn weighted_values_add<T: KvElem>(w: &[f32], ws: usize, n: usize, values: &[T], stride: usize, hd: usize, out: &mut [f32]) {
    let rows = out.len() / hd.max(1);
    if rows == 0 || hd == 0 || n == 0 {
        return;
    }
    assert!(out.len() == rows * hd && ws >= n && w.len() >= (rows - 1) * ws + n);
    assert!(values.len() >= (n - 1) * stride + hd, "values too short");
    #[allow(unused_mut)]
    let mut done = 0;
    #[cfg(target_arch = "x86_64")]
    if simd::avx2() {
        // SAFETY: AVX2 was detected; the lengths were checked above.
        done = unsafe { simd::weighted_values(w.as_ptr(), ws, rows, n, values.as_ptr(), stride, hd, out.as_mut_ptr(), true) };
    }
    #[cfg(target_arch = "aarch64")]
    if attn_neon() {
        // SAFETY: the lengths were checked above.
        done = unsafe { simd::weighted_values_neon(w.as_ptr(), ws, rows, n, values.as_ptr(), stride, hd, out.as_mut_ptr(), true) };
    }
    if done == hd {
        return;
    }
    for r in 0..rows {
        let o = &mut out[r * hd + done..(r + 1) * hd];
        weighted_tail(&w[r * ws..r * ws + n], &values[done..], stride, o);
    }
}

/// One output row's remaining columns (all columns without a SIMD kernel). Walk four
/// values together to load and store the accumulator once per four keys, preserving
/// the multiply and add order of the original per-key loop.
fn weighted_tail<T: KvElem>(w: &[f32], values: &[T], stride: usize, out: &mut [f32]) {
    let width = out.len();
    let (groups, tail) = w.as_chunks::<4>();
    for (j, &[a, b, c, d]) in groups.iter().enumerate() {
        let v = &values[4 * j * stride..];
        let x = &v[..width];
        let y = &v[stride..][..width];
        let z = &v[2 * stride..][..width];
        let t = &v[3 * stride..][..width];
        for i in 0..width {
            out[i] += a * x[i].f32();
            out[i] += b * y[i].f32();
            out[i] += c * z[i].f32();
            out[i] += d * t[i].f32();
        }
    }
    for (i, &x) in tail.iter().enumerate() {
        let v = &values[(4 * groups.len() + i) * stride..][..width];
        for (a, &y) in out.iter_mut().zip(v) {
            *a += x * y.f32();
        }
    }
}

/// y += alpha * x
#[inline]
pub fn axpy(y: &mut [f32], alpha: f32, x: &[f32]) {
    debug_assert_eq!(y.len(), x.len());
    #[cfg(target_arch = "x86_64")]
    if y.len() >= 16 && simd::avx2() {
        // SAFETY: AVX2 was detected; both slices cover the length given.
        unsafe { simd::axpy(y.as_mut_ptr(), alpha, x.as_ptr(), y.len().min(x.len())) };
        return;
    }
    for (yi, &xi) in y.iter_mut().zip(x) {
        *yi += alpha * xi;
    }
}

/// The sum of squares of an RMSNorm: 16 running sums, lane `i` taking the elements `i mod 16`,
/// added in lane order at the end, then the tail of fewer than 16 elements in order. Separate
/// multiplies and adds (Rust does not contract them), so every target gets the same bits. The
/// running sums vectorize (4 NEON / 2 AVX registers) where one sum in element order was a
/// serial chain of adds: ~2.7 us for a row of 3840 on the calling thread between parallel
/// regions, 4-7 of them per layer (Gemma 4 12B: 0.8 ms of a 46 ms CPU decode step).
#[inline]
pub fn sum_squares(x: &[f32]) -> f32 {
    let mut acc = [0f32; 16];
    let (chunks, tail) = x.as_chunks::<16>();
    for c in chunks {
        for (a, &v) in acc.iter_mut().zip(c) {
            *a += v * v;
        }
    }
    let mut s = 0f32;
    for a in acc {
        s += a;
    }
    for &v in tail {
        s += v * v;
    }
    s
}

/// RMSNorm: out = x * rsqrt(mean(x^2) + eps) * w   (w optional, bf16).
pub fn rmsnorm(x: &[f32], w: Option<&[u16]>, eps: f32, out: &mut [f32]) {
    let n = x.len();
    let ss: f32 = sum_squares(x) / n as f32 + eps;
    let r = ss.powf(-0.5);
    match w {
        Some(w) => {
            for i in 0..n {
                out[i] = x[i] * r * bf16_to_f32(w[i]);
            }
        }
        None => {
            for i in 0..n {
                out[i] = x[i] * r;
            }
        }
    }
}

pub fn rmsnorm_inplace(x: &mut [f32], w: Option<&[u16]>, eps: f32) {
    let n = x.len();
    let ss: f32 = sum_squares(x) / n as f32 + eps;
    let r = ss.powf(-0.5);
    match w {
        Some(w) => {
            for i in 0..n {
                x[i] *= r * bf16_to_f32(w[i]);
            }
        }
        None => {
            for v in x.iter_mut() {
                *v *= r;
            }
        }
    }
}

/// Row-wise RMSNorm over a `[t, n]` matrix, in parallel when there are many rows.
pub fn rmsnorm_rows(x: &[f32], n: usize, w: Option<&[u16]>, eps: f32, out: &mut [f32]) {
    let _timer = prof::start(Cat::Norm);
    let par = x.len() > 4 * n;
    for_chunks(out, n, par, |i, o| rmsnorm(&x[i * n..(i + 1) * n], w, eps, o));
}

pub fn rmsnorm_rows_inplace(x: &mut [f32], n: usize, w: Option<&[u16]>, eps: f32) {
    let _timer = prof::start(Cat::Norm);
    let par = x.len() > 4 * n;
    for_chunks(x, n, par, |_, xi| rmsnorm_inplace(xi, w, eps));
}

/// RMSNorm with precomputed f32 weights (e.g. zero-centered `1 + w`): out = x * rsqrt(mean(x^2)+eps) * w.
pub fn rmsnorm_f32w(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
    let n = x.len();
    let ss: f32 = sum_squares(x) / n as f32 + eps;
    let r = ss.powf(-0.5);
    for i in 0..n {
        out[i] = x[i] * r * w[i];
    }
}

pub fn rmsnorm_f32w_rows(x: &[f32], n: usize, w: &[f32], eps: f32, out: &mut [f32]) {
    let _timer = prof::start(Cat::Norm);
    let par = x.len() > 4 * n;
    for_chunks(out, n, par, |i, o| rmsnorm_f32w(&x[i * n..(i + 1) * n], w, eps, o));
}

pub fn rmsnorm_f32w_inplace(x: &mut [f32], w: &[f32], eps: f32) {
    let n = x.len();
    let ss: f32 = sum_squares(x) / n as f32 + eps;
    let r = ss.powf(-0.5);
    for i in 0..n {
        x[i] *= r * w[i];
    }
}

pub fn rmsnorm_f32w_rows_inplace(x: &mut [f32], n: usize, w: &[f32], eps: f32) {
    let _timer = prof::start(Cat::Norm);
    let par = x.len() > 4 * n;
    for_chunks(x, n, par, |_, xi| rmsnorm_f32w_inplace(xi, w, eps));
}

/// `a[i] = silu(a[i]) * b[i]`
pub fn silu_mul(a: &mut [f32], b: &[f32]) {
    let _timer = prof::start(Cat::Elementwise);
    let par = a.len() >= PAR_MIN;
    let chunk = if par { par_chunk(a.len()) } else { a.len() };
    for_chunks(a, chunk, par, |i, c| silu_mul_serial(c, &b[i * chunk..]));
}

/// [`silu_mul`] on the calling thread, untimed (inside parallel regions).
pub(crate) fn silu_mul_serial(a: &mut [f32], b: &[f32]) {
    wide(
        #[inline(always)]
        || {
            for (ai, &bi) in a.iter_mut().zip(b) {
                let x = *ai;
                *ai = x / (1.0 + fast_exp(-x)) * bi;
            }
        },
    )
}

/// Runs `f(index, chunk)` over fixed-size chunks, in parallel only when asked.
pub fn for_chunks<F>(x: &mut [f32], size: usize, par: bool, f: F)
where
    F: Fn(usize, &mut [f32]) + Sync,
{
    let n = x.len();
    let nchunks = n.div_ceil(size.max(1));
    if !par || nchunks <= 1 {
        for (i, c) in x.chunks_mut(size).enumerate() {
            f(i, c);
        }
        return;
    }
    let p = SendPtr(x.as_mut_ptr());
    pool::run(nchunks, &|i| {
        let start = i * size;
        let len = size.min(n - start);
        // SAFETY: chunks are disjoint and `x` outlives the call.
        let c = unsafe { std::slice::from_raw_parts_mut(p.get().add(start), len) };
        f(i, c);
    });
}

/// Fast vectorizable exp (relative error ~1e-7).
#[inline(always)]
pub fn fast_exp(x: f32) -> f32 {
    let x = x.clamp(-87.0, 88.0);
    let fx = (x * std::f32::consts::LOG2_E).round();
    let r = (x - fx * 0.693_359_4) - fx * -2.121_944_4e-4;
    let p = 1.0 + r * (1.0 + r * (0.5 + r * (0.166_666_67 + r * (0.041_666_668 + r * (0.008_333_334 + r * 0.001_388_888_9)))));
    // `fx as i32` for the integer `fx` (-126 to 127 here) without Rust's saturating conversion,
    // which the vectorizer leaves as a scalar conversion and two compares per lane: added to
    // 1.5 * 2^23 it is exact, and its bits less those of 1.5 * 2^23 are the integer.
    let fi = (fx + 12_582_912.0).to_bits() as i32 - 0x4B40_0000;
    f32::from_bits(((fi + 127) << 23) as u32) * p
}

/// GELU with tanh approximation (`gelu_pytorch_tanh`): x * sigmoid(2 * sqrt(2/pi) * (x + 0.044715 x^3)).
#[inline(always)]
pub fn gelu_tanh(x: f32) -> f32 {
    const K2: f32 = 2.0 * 0.797_884_6;
    let u = K2 * (x + 0.044_715 * x * x * x);
    x / (1.0 + fast_exp(-u))
}

const PAR_MIN: usize = 8192;

fn par_chunk(len: usize) -> usize {
    (len.div_ceil(pool::threads())).max(1024).next_multiple_of(16)
}

/// `a[i] = gelu(a[i]) * b[i]`
pub fn gelu_mul(a: &mut [f32], b: &[f32]) {
    let _timer = prof::start(Cat::Elementwise);
    let par = a.len() >= PAR_MIN;
    let chunk = if par { par_chunk(a.len()) } else { a.len() };
    for_chunks(a, chunk, par, |i, c| gelu_mul_serial(c, &b[i * chunk..]));
}

/// [`gelu_mul`] on the calling thread, untimed (inside parallel regions).
pub(crate) fn gelu_mul_serial(a: &mut [f32], b: &[f32]) {
    for (ai, &bi) in a.iter_mut().zip(b) {
        *ai = gelu_tanh(*ai) * bi;
    }
}

pub fn add_inplace(a: &mut [f32], b: &[f32]) {
    let _timer = prof::start(Cat::Elementwise);
    let par = a.len() >= PAR_MIN;
    let chunk = if par { par_chunk(a.len()) } else { a.len() };
    for_chunks(a, chunk, par, |i, c| {
        for (ai, &bi) in c.iter_mut().zip(&b[i * chunk..]) {
            *ai += bi;
        }
    });
}

pub fn scale_inplace(a: &mut [f32], s: f32) {
    for v in a.iter_mut() {
        *v *= s;
    }
}

/// Inverse frequencies for RoPE on a head of `dim`, rotating `proportion` of it
/// (zeros for the un-rotated part, matching HF "proportional" RoPE).
pub fn rope_inv_freq(dim: usize, theta: f64, proportion: f64) -> Vec<f32> {
    let half = dim / 2;
    let rot = ((proportion * dim as f64) as usize) / 2;
    (0..half)
        .map(|i| {
            if i < rot {
                (1.0 / theta.powf((2 * i) as f64 / dim as f64)) as f32
            } else {
                0.0
            }
        })
        .collect()
}

/// cos/sin tables `[positions.len(), dim/2]` for the given inverse frequencies.
pub fn rope_tables(positions: &[usize], inv_freq: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let half = inv_freq.len();
    let mut cos = vec![0f32; positions.len() * half];
    let mut sin = vec![0f32; positions.len() * half];
    for (pi, &p) in positions.iter().enumerate() {
        for (i, &f) in inv_freq.iter().enumerate() {
            // Match the reference: angle computed in f32.
            let a = p as f32 * f;
            cos[pi * half + i] = a.cos();
            sin[pi * half + i] = a.sin();
        }
    }
    (cos, sin)
}

/// Applies rotate-half RoPE to one head vector `v` of length `2*cos.len()`.
#[inline]
pub fn apply_rope(v: &mut [f32], cos: &[f32], sin: &[f32]) {
    let half = cos.len();
    debug_assert_eq!(v.len(), 2 * half);
    let (a, b) = v.split_at_mut(half);
    for i in 0..half {
        let x1 = a[i];
        let x2 = b[i];
        a[i] = x1 * cos[i] - x2 * sin[i];
        b[i] = x2 * cos[i] + x1 * sin[i];
    }
}

/// GPT-J style RoPE: rotates pairs of adjacent dimensions of `v` (length `2*cos.len()`).
#[inline]
pub fn apply_rope_interleaved(v: &mut [f32], cos: &[f32], sin: &[f32]) {
    debug_assert_eq!(v.len(), 2 * cos.len());
    for (i, p) in v.as_chunks_mut::<2>().0.iter_mut().enumerate() {
        let (x1, x2) = (p[0], p[1]);
        p[0] = x1 * cos[i] - x2 * sin[i];
        p[1] = x2 * cos[i] + x1 * sin[i];
    }
}

/// [`softmax_inplace`] on each of `rows` (disjoint rows of `len` values at `ptr`), in the same
/// bits: the sums, the one serial chain of a row, run up to eight rows side by side (each row's
/// values still added in its own order), so that the latency of one add is not paid per value.
///
/// # Safety
/// Every row is valid for reads and writes of its length, and no two overlap.
#[cfg_attr(not(any(target_arch = "aarch64", target_arch = "x86_64")), allow(dead_code))]
pub(crate) unsafe fn softmax_rows(rows: &[(*mut f32, usize)]) {
    const G: usize = 8;
    for rs in rows.chunks(G) {
        let mut sums = [0f32; G];
        // SAFETY: per the contract.
        let xs: [&mut [f32]; G] = std::array::from_fn(|r| match rs.get(r) {
            Some(&(p, n)) => unsafe { std::slice::from_raw_parts_mut(p, n) },
            None => &mut [],
        });
        let mut xs = xs;
        for x in xs.iter_mut() {
            softmax_exp(x);
        }
        let common = xs[..rs.len()].iter().map(|x| x.len()).min().unwrap_or(0);
        if rs.len() == G {
            for j in 0..common {
                for (s, x) in sums.iter_mut().zip(&xs) {
                    *s += x[j];
                }
            }
        } else {
            for j in 0..common {
                for (s, x) in sums.iter_mut().zip(&xs[..rs.len()]) {
                    *s += x[j];
                }
            }
        }
        for (s, x) in sums.iter_mut().zip(xs[..rs.len()].iter_mut()) {
            for v in &x[common..] {
                *s += *v;
            }
            softmax_scale(x, *s);
        }
    }
}

/// The first half of [`softmax_inplace`]: `x[i] = exp(x[i] - max)`.
fn softmax_exp(x: &mut [f32]) {
    // The maximum over 8 lanes (any order gives the same maximum).
    let (c8, tail) = x.as_chunks::<8>();
    let mut m8 = [f32::NEG_INFINITY; 8];
    for c in c8 {
        for (m, &v) in m8.iter_mut().zip(c) {
            *m = m.max(v);
        }
    }
    let max = m8.iter().chain(tail).copied().fold(f32::NEG_INFINITY, f32::max);
    // The exponentials at the CPU's vector width.
    wide(
        #[inline(always)]
        || {
            for v in x.iter_mut() {
                *v = fast_exp(*v - max);
            }
        },
    );
}

/// The last step of [`softmax_inplace`]: `x` times `1 / sum`.
fn softmax_scale(x: &mut [f32], sum: f32) {
    let inv = 1.0 / sum;
    wide(
        #[inline(always)]
        || {
            for v in x.iter_mut() {
                *v *= inv;
            }
        },
    );
}

pub fn softmax_inplace(x: &mut [f32]) {
    softmax_exp(x);
    // The exponentials' sum in order.
    let mut sum = 0f32;
    for v in x.iter() {
        sum += *v;
    }
    softmax_scale(x, sum);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn process_prefill_gemm_ignores_pass_overrides() {
        let process = process_prefill_gemm();
        let local = if process == PrefillGemm::Int8 {
            PrefillGemm::F32
        } else {
            PrefillGemm::Int8
        };
        PassKernels::current().with_prefill(local).run(|| {
            assert_eq!(prefill_gemm(), local);
            assert_eq!(process_prefill_gemm(), process);
        });
        assert_eq!(prefill_gemm(), process);
    }

    /// `softmax_rows` gives every row `softmax_inplace`'s bits: rows of different lengths (empty,
    /// shorter than the others, past a group of eight) and groups that are not full.
    #[test]
    fn softmax_rows_match_softmax_inplace() {
        let mut seed = 5u64;
        let mut r = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((seed >> 40) % 20001) as f32 / 1000.0 - 10.0
        };
        for lens in [
            vec![300usize; 8],
            vec![5, 0, 17, 300, 299, 1, 64, 65, 66, 2, 300],
            vec![9, 3],
            vec![],
        ] {
            let mut rows: Vec<Vec<f32>> = lens.iter().map(|&n| (0..n).map(|_| r()).collect()).collect();
            let want: Vec<Vec<f32>> = rows
                .iter()
                .map(|x| {
                    let mut x = x.clone();
                    softmax_inplace(&mut x);
                    x
                })
                .collect();
            let ptrs: Vec<(*mut f32, usize)> = rows.iter_mut().map(|x| (x.as_mut_ptr(), x.len())).collect();
            // SAFETY: the rows are separate vectors.
            unsafe { softmax_rows(&ptrs) };
            let bits = |v: &[Vec<f32>]| v.iter().flatten().map(|x| x.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&rows), bits(&want), "lengths {lens:?}");
        }
    }

    /// `fast_exp`'s integer step gives the bits of the saturating conversion it replaced, over
    /// the clamped range and past it (and NaN stays NaN).
    #[test]
    fn fast_exp_keeps_its_bits() {
        let old = |x: f32| {
            let x = x.clamp(-87.0, 88.0);
            let fx = (x * std::f32::consts::LOG2_E).round();
            let r = (x - fx * 0.693_359_4) - fx * -2.121_944_4e-4;
            let p = 1.0 + r * (1.0 + r * (0.5 + r * (0.166_666_67 + r * (0.041_666_668 + r * (0.008_333_334 + r * 0.001_388_888_9)))));
            f32::from_bits(((fx as i32 + 127) << 23) as u32) * p
        };
        let mut xs: Vec<f32> = (-2_000_000..=2_000_000).map(|i| i as f32 * 5e-5).collect();
        xs.extend([
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::MAX,
            f32::MIN,
            -87.0,
            88.0,
            -86.6,
            87.9,
            0.0,
            -0.0,
        ]);
        for &x in &xs {
            assert_eq!(fast_exp(x).to_bits(), old(x).to_bits(), "exp({x})");
        }
        assert!(fast_exp(f32::NAN).is_nan());
        let mut v = xs.clone();
        wide(|| v.iter_mut().for_each(|x| *x = fast_exp(*x)));
        assert!(v.iter().zip(&xs).all(|(a, &x)| a.to_bits() == old(x).to_bits()));
    }
    use crate::quant::{dequantize_rows, dequantize_rows_q4, quantize_act, quantize_bf16, quantize_q4};

    /// `sum_squares` is the 16-lane sum it documents (lanes in order, then the tail), and close
    /// to the exact sum, at lengths with and without a tail.
    #[test]
    fn sum_squares_is_sixteen_lanes_then_the_tail() {
        for n in [0usize, 1, 5, 16, 37, 256, 2048, 3840, 8191] {
            let x: Vec<f32> = (0..n).map(|i| ((i * 7919 % 1013) as f32 - 506.0) * 1e-3).collect();
            let mut lanes = [0f32; 16];
            let whole = n / 16 * 16;
            for (i, &v) in x[..whole].iter().enumerate() {
                lanes[i % 16] += v * v;
            }
            let mut want = 0f32;
            for l in lanes {
                want += l;
            }
            for &v in &x[whole..] {
                want += v * v;
            }
            let got = sum_squares(&x);
            assert_eq!(got.to_bits(), want.to_bits(), "n = {n}");
            let exact: f64 = x.iter().map(|&v| v as f64 * v as f64).sum();
            assert!(
                (got as f64 - exact).abs() <= 1e-5 * exact.max(1e-30),
                "n = {n}: {got} against {exact}"
            );
        }
    }

    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
    #[test]
    fn bf16_block_preserves_bits_at_row_and_column_offsets() {
        let (n_in, n_out) = (1024, 67);
        let w: Vec<_> = (0..n_in * n_out).map(|v| v as u16).collect();
        let m = Bf16Mat { w: &w, n_in, n_out };
        for (k0, k1) in [(0, 512), (512, 1024), (5, 262), (29, 32)] {
            let n = k1 - k0;
            let mut dst = vec![1.0; 64 * n + 2];
            assert!(m.dequantize_block(1, 65, k0, k1, &mut dst[1..1 + 64 * n]));
            assert_eq!((dst[0], dst[1 + 64 * n]), (1.0, 1.0));
            for (i, v) in dst[1..1 + 64 * n].iter().enumerate() {
                let at = (1 + i / n) * n_in + k0 + i % n;
                assert_eq!(v.to_bits(), u32::from(w[at]) << 16);
            }
        }
    }

    /// `dot_bf16_exact` gives `dot`'s bits over the bf16 values widened to f32 (whole groups of
    /// eight and tails).
    #[test]
    fn bf16_dot_matches_f32_dot_bitwise() {
        let mut s = 11u64;
        for n in [0usize, 5, 8, 64, 5120, 5123] {
            let w: Vec<u16> = (0..n).map(|_| (lcg(&mut s).to_bits() >> 16) as u16).collect();
            let x: Vec<f32> = (0..n).map(|_| lcg(&mut s)).collect();
            let wf: Vec<f32> = w.iter().map(|&v| bf16_to_f32(v)).collect();
            assert_eq!(dot_bf16_exact(&w, &x).to_bits(), dot(&wf, &x).to_bits(), "n={n}");
        }
    }

    /// The SME GEMM gives the NEON f32 GEMM's bits on whole 8-row groups (each output is the
    /// same fused-multiply-add chain over the inputs in order).
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn sme_gemm_matches_neon_f32_bitwise() {
        if !sme::available() {
            eprintln!("no SME: skipped");
            return;
        }
        use crate::ggml::{GgmlType, GgufMatrix, random_blocks};
        for (kind, n_out, n_in, t) in [
            (GgmlType::Q8_0, 64, 256, 40),
            (GgmlType::Q4_K, 40, 512, 9),
            (GgmlType::BF16, 16, 48, 70),
        ] {
            let mut seed = 9u64;
            let bytes = random_blocks(kind, n_out * n_in / kind.block_size(), &mut seed);
            let m = GgufMatrix::from_bytes(kind, &bytes, n_out, n_in).unwrap();
            let mut s = 3u64;
            let x: Vec<f32> = (0..t * n_in).map(|_| lcg(&mut s)).collect();
            let xt = pack_xt(&x, t, n_in);
            let mut neon = vec![0f32; t * n_out];
            unsafe { matmul_quant_block_prefill(&m, &x, &xt, t, 0, n_out, neon.as_mut_ptr()) };
            let xs = sme::pack_x(&x, t, n_in);
            let mut smey = vec![0f32; t * n_out];
            unsafe { sme::gemm_rows(&m, &xs, 0, t, 0, n_out, smey.as_mut_ptr()) };
            for (i, (a, b)) in neon.iter().zip(&smey).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "{kind} [{}, {}]: {a} vs {b}", i / n_out, i % n_out);
            }
        }
    }

    // A blocked product that consumed every row has no whole-row
    // fallback. Its thread should only need a tile and partial sums.
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    #[test]
    fn blocked_gemm_skips_whole_row_scratch() {
        #[cfg(target_arch = "x86_64")]
        if !simd::avx2() || gemm_tuning().0 > 2048 {
            return;
        }
        #[cfg(target_arch = "aarch64")]
        if gemm_tuning().is_none_or(|(kb, ..)| kb > 2048) {
            return;
        }
        let (n_in, n_out, t) = (8192, 16, 32);
        let w = vec![0x3f80; n_out * n_in];
        let m = Bf16Mat { w: &w, n_out, n_in };
        let x = vec![1.0; t * n_in];
        let xt = pack_xt(&x, t, n_in);
        let mut y = vec![0.0; t * n_out];
        SCRATCH.with(|s| s.borrow_mut().clear());
        // SAFETY: y holds every output and xt is the complete packed input.
        unsafe { matmul_quant_block_prefill(&m, &x, &xt, t, 0, n_out, y.as_mut_ptr()) };
        assert!(y.iter().all(|&v| v == n_in as f32));
        SCRATCH.with(|s| assert!(s.borrow().len() < 8 * n_in));
    }

    /// The cache-blocked x86 GEMM gives the bits of the 8x8 AVX2 GEMM over whole rows:
    /// several column blocks with a short last one, 16-row groups with an 8-row group and
    /// leftover rows, token counts around the 8- and 16-token panels, and the column slices of
    /// every kind of dequantizer. Rows it does not compute stay untouched. The same for the
    /// cache-blocked NEON GEMM (groups of 8 rows, 8-token panels).
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    #[test]
    fn blocked_gemm_matches_8x8_bitwise() {
        #[cfg(target_arch = "x86_64")]
        if !simd::avx2() {
            eprintln!("skipped: no AVX2");
            return;
        }
        use crate::ggml::{GgmlType, GgufMatrix, random_blocks};
        fn go<M: QMat>(name: &str, m: &M) {
            let (n_out, n_in) = (m.n_out(), m.n_in());
            let mut s = 3u64;
            for (t, kb, r0) in [
                (1usize, 512usize, 0usize),
                (2, 256, 3),
                (3, 512, 8),
                (4, 256, 0),
                (5, 256, 0),
                (6, 512, 3),
                (7, 256, 8),
                (8, 512, 0),
                (9, 256, 0),
                (12, 512, 8),
                (16, 512, 8),
                (17, 512, 0),
                (23, 256, 16),
                (24, 512, 8),
                (25, 256, 0),
                (32, 512, 8),
                (40, 512, 0),
                (48, 512, 16),
                (55, 256, 3),
                (71, 512, 0),
                (83, 512, 8),
                (96, 512, 0),
                (127, 256, 3),
                (40, 4096, 3),
            ] {
                let x: Vec<f32> = (0..t * n_in).map(|_| lcg(&mut s)).collect();
                let xt = pack_xt(&x, t, n_in);
                let full = r0 + (n_out - r0) / 8 * 8;
                let mut want = vec![f32::NAN; t * n_out];
                let mut w = vec![0f32; 8 * n_in];
                for r in (r0..full).step_by(8) {
                    m.dequantize_rows(r, r + 8, &mut w);
                    for tile in 0..t.div_ceil(TN) {
                        let c0 = tile * TN;
                        unsafe {
                            simd::gemm_8x8::<f32>(
                                w.as_ptr(),
                                n_in,
                                xt.as_ptr().add(tile * n_in * TN),
                                want.as_mut_ptr(),
                                n_out,
                                r,
                                c0,
                                (t - c0).min(TN),
                            )
                        };
                    }
                }
                let mut got = vec![f32::NAN; t * n_out];
                let done = unsafe { gemm_blocked(m, &xt, t, kb, r0, n_out, got.as_mut_ptr()) };
                assert_eq!(done, full, "{name} t={t} kb={kb} r0={r0}");
                for (i, (a, b)) in got.iter().zip(&want).enumerate() {
                    assert_eq!(
                        a.to_bits(),
                        b.to_bits(),
                        "{name} t={t} kb={kb} r0={r0} [{}, {}]: {a} vs {b}",
                        i / n_out,
                        i % n_out
                    );
                }
                assert!(want[(t - 1) * n_out + full - 1].is_finite() && (full == n_out || want[full].is_nan()));
            }
        }
        let (n_out, n_in) = (16 + 16 + 8 + 3, 1280 + 256);
        let mut seed = 21u64;
        let wf: Vec<f32> = (0..n_out * n_in).map(|_| lcg(&mut seed)).collect();
        go("Q8", &crate::quant::quantize_f32(&wf, n_out, n_in));
        go("Q4", &crate::quant::quantize_q4_f32(&wf, n_out, n_in));
        for kind in [
            GgmlType::Q8_0,
            GgmlType::Q4_K,
            GgmlType::Q6_K,
            GgmlType::IQ3_S,
            GgmlType::IQ2_XS,
            GgmlType::BF16,
        ] {
            let mut bs = 9u64;
            let bytes = random_blocks(kind, n_out * n_in / kind.block_size(), &mut bs);
            go(kind.name(), &GgufMatrix::from_bytes(kind, &bytes, n_out, n_in).unwrap());
        }
    }

    /// `zeros` gives `n` zeros whatever path fills them (the pool's chunks cover every element).
    #[test]
    fn parallel_zeros_are_all_zero() {
        crate::pool::init(4);
        for n in [0usize, 1, (1 << 18) - 1, 1 << 18, (1 << 18) + 1, 3 * (1 << 18) + 12345, 1 << 22] {
            // Dirty the allocator's free blocks first, so that a missed element would show.
            drop(vec![1.5f32; n]);
            let v = zeros(n);
            assert_eq!(v.len(), n);
            assert!(v.iter().all(|x| x.to_bits() == 0), "n={n}");
        }
    }

    fn lcg(seed: &mut u64) -> f32 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((*seed >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
    }

    /// The fused gated projection ([`matmul_quant_glu`]) gives the separate steps' activations
    /// bit for bit: the two matmuls, the activation over the whole rows, then their quantization.
    #[test]
    fn glu_matches_separate_steps_bitwise() {
        use crate::ggml::{GgmlType, GgufMatrix, random_blocks};
        for (kind, inter, n_in, t) in [
            (GgmlType::Q8_0, 352, 256, 1),
            (GgmlType::Q8_0, 4096, 256, 3),
            (GgmlType::Q4_K, 1056, 512, 1),
            (GgmlType::Q4_K, 512, 512, 5),
        ] {
            let mut seed = 5u64;
            let mut mat = || {
                let bytes = random_blocks(kind, inter * n_in / kind.block_size(), &mut seed);
                GgufMatrix::from_bytes(kind, &bytes, inter, n_in).unwrap()
            };
            let (gate, up) = (mat(), mat());
            let mut s = 7u64;
            let x: Vec<f32> = (0..t * n_in).map(|_| lcg(&mut s)).collect();
            for act in [crate::moe::Act::Silu, crate::moe::Act::GeluTanh] {
                let (mut g, mut u) = (vec![0f32; t * inter], vec![0f32; t * inter]);
                matmul_quant_multi(&mut [(&gate, &mut g[..]), (&up, &mut u[..])], &x, t);
                act.apply(&mut g, &mut u);
                let want = quantize_act(&g, t, inter);
                let got = matmul_quant_glu(&gate, &up, &x, t, &|g: &mut [f32], u: &mut [f32]| act.apply_serial(g, u));
                assert_eq!((got.t, got.n_in), (t, inter));
                assert_eq!(got.q, want.q, "{kind:?} {t} tokens");
                let bits = |v: &[f32]| v.iter().map(|f| f.to_bits()).collect::<Vec<_>>();
                assert_eq!(bits(&got.scales), bits(&want.scales));
                assert_eq!(got.sums, want.sums);
                assert_eq!(bits(&got.fsums), bits(&want.fsums));
                assert_eq!(bits(&got.hsums), bits(&want.hsums));
                // The per-256 form (when it is on and `inter` has whole blocks of 256).
                assert_eq!(got.k.is_some(), want.k.is_some());
                if let (Some(a), Some(b)) = (&got.k, &want.k) {
                    assert_eq!(
                        (&a.q, bits(&a.d), (&a.s, &a.bs)),
                        (&b.q, bits(&b.d), (&b.s, &b.bs)),
                        "{kind:?} {t} tokens, per 256"
                    );
                }
            }
        }
    }

    fn reference(wf: &[f32], n_out: usize, n_in: usize, xa_f: &[f32], t: usize) -> Vec<f32> {
        // Reference uses the *quantized* activations dequantized, so only weight-side rounding differs.
        let mut y = vec![0f32; t * n_out];
        for c in 0..t {
            for r in 0..n_out {
                y[c * n_out + r] = dot(&wf[r * n_in..(r + 1) * n_in], &xa_f[c * n_in..(c + 1) * n_in]);
            }
        }
        y
    }

    fn dequant_act(xa: &crate::quant::QAct) -> Vec<f32> {
        let bpr = xa.n_in / QBLOCK;
        let mut out = vec![0f32; xa.t * xa.n_in];
        for ti in 0..xa.t {
            for i in 0..xa.n_in {
                out[ti * xa.n_in + i] = xa.q[ti * xa.n_in + i] as f32 * xa.scales[ti * bpr + i / QBLOCK];
            }
        }
        out
    }

    fn check(name: &str, y: &[f32], yr: &[f32]) {
        let mut max = 0f32;
        let mut scale = 0f32;
        for (a, b) in y.iter().zip(yr) {
            max = max.max((a - b).abs());
            scale = scale.max(b.abs());
        }
        assert!(max <= 1e-4 * scale.max(1.0), "{name}: max abs diff {max} (scale {scale})");
    }

    #[test]
    fn grouped_matmuls_match_per_segment() {
        crate::pool::init(4);
        let (n_out, n_in) = (48usize, 128usize);
        let mut seed = 3u64;
        // Segments of 8, 0, 16 and 72 rows (the last split into token chunks of 64).
        let segs = [(0usize, 8usize), (8, 0), (8, 16), (24, 72)];
        let rows = 96;
        let x: Vec<f32> = (0..rows * n_in).map(|_| lcg(&mut seed)).collect();
        let wb: Vec<Vec<u16>> = (0..segs.len())
            .map(|_| (0..n_out * n_in).map(|_| half::bf16::from_f32(lcg(&mut seed)).to_bits()).collect())
            .collect();
        let wf: Vec<Vec<f32>> = wb.iter().map(|w| w.iter().map(|&v| bf16_to_f32(v)).collect()).collect();
        let want = |wf: &[Vec<f32>]| {
            let mut y = vec![0f32; rows * n_out];
            for (j, &(s, len)) in segs.iter().enumerate() {
                let r = reference(&wf[j], n_out, n_in, &x[s * n_in..(s + len) * n_in], len);
                y[s * n_out..(s + len) * n_out].copy_from_slice(&r);
            }
            y
        };
        let mut y = vec![0f32; rows * n_out];
        matmul_grouped(&wb.iter().map(|w| &w[..]).collect::<Vec<_>>(), &segs, n_out, n_in, &x, &mut y);
        check("grouped bf16", &y, &want(&wf));
        let q: Vec<_> = wb.iter().map(|w| quantize_q4(w, n_out, n_in)).collect();
        let qf: Vec<Vec<f32>> = q
            .iter()
            .map(|m| {
                let mut f = vec![0f32; n_out * n_in];
                dequantize_rows_q4(m, 0, n_out, &mut f);
                f
            })
            .collect();
        let mut y = vec![0f32; rows * n_out];
        matmul_quant_grouped(&q.iter().collect::<Vec<_>>(), &segs, &x, &mut y);
        check("grouped q4", &y, &want(&qf));
    }

    #[test]
    fn packed_panels_preserve_bits_and_clear_padding() {
        for n in [1, 4, 7, 8, 68, 512, 4096] {
            for t in 1..=2 * TN {
                let x: Vec<_> = (0..t * n).map(|i| f32::from_bits((i as u32).wrapping_mul(123456789))).collect();
                let xt = pack_xt(&x, t, n);
                for c in 0..t.next_multiple_of(TN) {
                    for k in 0..n {
                        let want = x.get(c * n + k).map_or(0, |v| v.to_bits());
                        assert_eq!(xt[(c / TN * n + k) * TN + c % TN].to_bits(), want);
                    }
                }
            }
        }
    }

    #[test]
    fn grouped_matmuls_check_shapes_and_disjoint_outputs() {
        let (n_in, n_out) = (32, 8);
        let x = vec![1f32; 4 * n_in];
        let w = vec![half::bf16::from_f32(1.0).to_bits(); n_out * n_in];
        let q = quantize_q4(&w, n_out, n_in);
        let wrong = quantize_q4(&w, n_out / 2, n_in * 2);
        let run = |segs: &[(usize, usize)], quant: bool| {
            let mut y = vec![f32::NAN; 4 * n_out];
            if quant {
                matmul_quant_grouped(&vec![&q; segs.len()], segs, &x, &mut y);
            } else {
                matmul_grouped(&vec![w.as_slice(); segs.len()], segs, n_out, n_in, &x, &mut y);
            }
            y
        };
        for quant in [false, true] {
            assert_eq!(run(&[(2, 2), (3, 0), (0, 2)], quant), run(&[(0, 2), (2, 2)], quant));
            for segs in [[(0, 3), (2, 2)], [(3, 2), (0, 1)], [(1, usize::MAX), (0, 0)]] {
                assert!(std::panic::catch_unwind(|| run(&segs, quant)).is_err());
            }
        }
        let segs = [(0, 2), (2, 2)];
        assert!(std::panic::catch_unwind(|| matmul_quant_grouped(&[&q, &wrong], &segs, &x, &mut [0.; 32])).is_err());
        assert!(std::panic::catch_unwind(|| matmul_grouped(&[&w, &w[..n_in]], &segs, n_out, n_in, &x, &mut [0.; 32])).is_err());
    }

    /// A segment starting or ending mid-panel must produce exactly the same real
    /// rows as a full tile with explicit zero padding, including split jobs.
    #[test]
    fn compact_groups_match_padded_tiles() {
        crate::pool::init(4);
        let (n_in, n_out) = (256, 72);
        let mut seed = 123u64;
        let lengths: [usize; 9] = [1, 0, 2, 7, 8, 9, 16, 65, 3];
        let mut x = Vec::new();
        let mut xp = Vec::new();
        let mut segs = Vec::new();
        let mut padded = Vec::new();
        for &len in &lengths {
            let pad = len.next_multiple_of(TN);
            segs.push((x.len() / n_in, len));
            padded.push((xp.len() / n_in, pad));
            let a: Vec<_> = (0..len * n_in).map(|_| lcg(&mut seed)).collect();
            x.extend_from_slice(&a);
            xp.extend_from_slice(&a);
            xp.resize(xp.len() + (pad - len) * n_in, 0.0);
        }
        type Grouped<'a> = dyn Fn(&[(usize, usize)], &[f32], &mut [f32]) + 'a;
        let compare = |f: &Grouped<'_>| {
            let mut y = vec![f32::NAN; x.len() / n_in * n_out];
            let mut yp = vec![f32::NAN; xp.len() / n_in * n_out];
            f(&segs, &x, &mut y);
            f(&padded, &xp, &mut yp);
            for (&(s, len), &(sp, _)) in segs.iter().zip(&padded) {
                assert_eq!(&y[s * n_out..(s + len) * n_out], &yp[sp * n_out..(sp + len) * n_out]);
            }
        };
        let ws: Vec<Vec<u16>> = lengths
            .iter()
            .map(|_| (0..n_in * n_out).map(|_| half::bf16::from_f32(lcg(&mut seed)).to_bits()).collect())
            .collect();
        let w: Vec<_> = ws.iter().map(Vec::as_slice).collect();
        compare(&|s, x, y| matmul_grouped(&w, s, n_out, n_in, x, y));
        let q: Vec<_> = w.iter().map(|w| quantize_q4(w, n_out, n_in)).collect();
        let ms: Vec<_> = q.iter().collect();
        for g in [
            PrefillGemm::F32,
            PrefillGemm::Int8,
            PrefillGemm::Int8x2,
            PrefillGemm::Int8x3,
            PrefillGemm::Sme,
        ] {
            ThreadSettings {
                prefill_gemm: gemm_code(g),
                ..ThreadSettings::current()
            }
            .run(|| {
                compare(&|s, x, y| matmul_quant_grouped(&ms, s, x, y));
            });
        }
    }

    /// Gate and up projections may have different layouts. Cover both
    /// offset sums, zero tails, noncontiguous segments and untouched gaps.
    #[test]
    fn grouped_projections_match_separate_calls() {
        use crate::ggml::{GgmlType, GgufMatrix, random_blocks};
        crate::pool::init(4);
        let (n_out, n_in, rows) = (39, 512, 95);
        let segs = [(8, 17), (0, 3), (25, 0), (3, 4), (26, 67)];
        let mut seed = 335u64;
        let mut tokens = (0..47 * n_in).map(|_| lcg(&mut seed)).collect::<Vec<_>>();
        tokens[24 * n_in..25 * n_in].fill(0.);
        let mut map: Vec<_> = (0..rows).map(|i| i % 47).collect();
        map[91..93].fill(24);
        let x = map
            .iter()
            .flat_map(|&i| &tokens[i * n_in..(i + 1) * n_in])
            .copied()
            .collect::<Vec<_>>();
        let mut bank = |kind: GgmlType| {
            (0..segs.len())
                .map(|_| {
                    let bytes = random_blocks(kind, n_out * n_in / kind.block_size(), &mut seed);
                    GgufMatrix::from_bytes(kind, &bytes, n_out, n_in).unwrap()
                })
                .collect::<Vec<_>>()
        };
        let gates = bank(GgmlType::Q4_K);
        let gs = gates.iter().collect::<Vec<_>>();
        for kind in [GgmlType::Q8_0, GgmlType::Q2_K, GgmlType::Q6_K] {
            let ups = bank(kind);
            let us = ups.iter().collect::<Vec<_>>();
            for mode in [
                PrefillGemm::F32,
                PrefillGemm::Int8,
                PrefillGemm::Int8x2,
                PrefillGemm::Int8x3,
                PrefillGemm::Fast,
            ] {
                ThreadSettings {
                    prefill_gemm: gemm_code(mode),
                    ..ThreadSettings::current()
                }
                .run(|| {
                    let [mut gate, mut up, mut a, mut b] = std::array::from_fn(|_| vec![-123.5; rows * n_out]);
                    matmul_quant_grouped(&gs, &segs, &x, &mut gate);
                    matmul_quant_grouped(&us, &segs, &x, &mut up);
                    let input = GroupedInput::routed(&tokens, n_in, &map);
                    grouped_projections([&gs, &us], &segs, &input, [&mut a, &mut b]);
                    for (i, (want, got)) in gate.iter().chain(&up).zip(a.iter().chain(&b)).enumerate() {
                        assert_eq!(want.to_bits(), got.to_bits(), "{kind} {mode:?} output {i}");
                    }
                });
            }
        }
    }

    /// Grouped matmuls in a language model's prompt (`fast`: the int8 GEMM, beside SME where
    /// present) against the dequantized weights, with zero padding rows at segment ends (skipped
    /// by the int8 blocks, which must still store zeros there).
    #[test]
    fn grouped_fast_matches_reference() {
        use crate::ggml::{GgmlType, GgufMatrix, random_blocks};
        crate::pool::init(4);
        let (n_out, n_in) = (72usize, 256usize);
        let mut seed = 9u64;
        let segs = [(0usize, 8usize), (8, 0), (8, 16), (24, 72), (96, 40)];
        let real = [5usize, 0, 16, 70, 33];
        let rows = 136;
        let mut x: Vec<f32> = (0..rows * n_in).map(|_| lcg(&mut seed)).collect();
        for (&(s, len), &r) in segs.iter().zip(&real) {
            x[(s + r) * n_in..(s + len) * n_in].fill(0.0);
        }
        for kind in [GgmlType::Q8_0, GgmlType::Q4_0, GgmlType::Q4_K] {
            let ms: Vec<GgufMatrix> = (0..segs.len())
                .map(|_| {
                    GgufMatrix::from_bytes(kind, &random_blocks(kind, n_out * n_in / kind.block_size(), &mut seed), n_out, n_in).unwrap()
                })
                .collect();
            let wf: Vec<Vec<f32>> = ms
                .iter()
                .map(|m| {
                    let mut f = vec![0f32; n_out * n_in];
                    m.dequantize_rows(0, n_out, &mut f);
                    f
                })
                .collect();
            let mut want = vec![0f32; rows * n_out];
            for (j, &(s, len)) in segs.iter().enumerate() {
                let r = reference(&wf[j], n_out, n_in, &x[s * n_in..(s + len) * n_in], len);
                want[s * n_out..(s + len) * n_out].copy_from_slice(&r);
            }
            let mut y = vec![f32::NAN; rows * n_out];
            lm_prefill(|| matmul_quant_grouped(&ms.iter().collect::<Vec<_>>(), &segs, &x, &mut y));
            let scale = want.iter().fold(0f32, |a, v| a.max(v.abs()));
            for (i, (a, b)) in y.iter().zip(&want).enumerate() {
                assert!((a - b).abs() <= 2e-2 * scale, "{kind} grouped fast [{i}]: {a} vs {b}");
            }
            for (&(s, len), &r) in segs.iter().zip(&real) {
                assert!(
                    y[(s + r) * n_out..(s + len) * n_out].iter().all(|&v| v == 0.0),
                    "{kind}: padding rows"
                );
            }
            // No live rows in any segment. Still overwrite the output.
            y.fill(f32::NAN);
            lm_prefill(|| matmul_quant_grouped(&ms.iter().collect::<Vec<_>>(), &segs, &vec![0.; x.len()], &mut y));
            assert!(y.iter().all(|&v| v == 0.), "{kind}: all zero input");
        }
    }

    /// x86-64: matrices with a factor as wide as their rows (unsloth's per-expert scales, NVFP4's
    /// tensor-wide one) take the int8 grouped GEMM, the factor multiplied into each row's sums,
    /// whatever buffer the outputs go to (the jobs' row ranges follow its cache lines).
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn grouped_fast_applies_row_factors() {
        use crate::ggml::{GgmlType, GgufMatrix, random_blocks};
        if !i8gemm::enabled() {
            return;
        }
        crate::pool::init(4);
        let (n_out, n_in) = (80usize, 256usize);
        let mut seed = 21u64;
        let segs = [(0usize, 24usize), (24, 8), (32, 40)];
        let rows = 72;
        let x: Vec<f32> = (0..rows * n_in).map(|_| lcg(&mut seed)).collect();
        for kind in [GgmlType::Q8_0, GgmlType::IQ3_XXS, GgmlType::NVFP4] {
            let ms: Vec<GgufMatrix> = (0..segs.len())
                .map(|j| {
                    let mut m =
                        GgufMatrix::from_bytes(kind, &random_blocks(kind, n_out * n_in / kind.block_size(), &mut seed), n_out, n_in)
                            .unwrap();
                    m.set_factor(0.25 + j as f32).unwrap();
                    assert!(m.i8_layout().is_some(), "{kind}");
                    m
                })
                .collect();
            let mut want = vec![0f32; rows * n_out];
            for (j, &(s, len)) in segs.iter().enumerate() {
                let mut f = vec![0f32; n_out * n_in];
                ms[j].dequantize_rows(0, n_out, &mut f);
                let r = reference(&f, n_out, n_in, &x[s * n_in..(s + len) * n_in], len);
                want[s * n_out..(s + len) * n_out].copy_from_slice(&r);
            }
            let scale = want.iter().fold(0f32, |a, v| a.max(v.abs()));
            // Outputs at every offset from a cache line.
            for shift in 0..16 {
                let mut buf = vec![f32::NAN; rows * n_out + 16];
                let y = &mut buf[shift..shift + rows * n_out];
                lm_prefill(|| matmul_quant_grouped(&ms.iter().collect::<Vec<_>>(), &segs, &x, y));
                for (i, (a, b)) in y.iter().zip(&want).enumerate() {
                    assert!((a - b).abs() <= 2e-2 * scale, "{kind} shift {shift} [{i}]: {a} vs {b}");
                }
            }
        }
    }

    #[cfg(has_simd)]
    #[test]
    fn affine_offsets_match_dot_bf16() {
        // Two sentinel rows at either end, with 16 + 8 + 3 active
        // rows for the paired and narrower kernels and a scalar tail.
        let (rows, t) = (31, 3);
        let mut seed = 0x123456;
        for group in [32, 64, 96, 128] {
            for gpr in [1, 7, 8, 16, 24, 32, 40, 48, 64, 80, 96, 128, 129, 160] {
                let n = group * gpr;
                let mut m = quantize_q4(&vec![0; rows * n], rows, n);
                let mut offsets = crate::quant::PageVec::<u16>::zeroed(rows * gpr);
                for o in offsets.iter_mut() {
                    *o = (lcg(&mut seed).to_bits() >> 16) as u16;
                }
                m.offsets = Some(crate::quant::Offsets { v: offsets.into(), group });
                let x: Vec<_> = (0..t * n).map(|_| lcg(&mut seed)).collect();
                let xa = crate::quant::quantize_act(&x, t, n);
                let mut got: Vec<_> = (0..rows).map(|_| lcg(&mut seed)).collect();
                let mut want = got.clone();
                for c in 0..t {
                    let fs = &xa.fsums[c * n / QBLOCK..(c + 1) * n / QBLOCK];
                    let gs: Vec<f32> = fs.chunks(group / QBLOCK).map(|ch| ch.iter().sum()).collect();
                    for r in 2..rows - 2 {
                        want[r] += dot_bf16(&m.offsets.as_ref().unwrap().v[r * gpr..][..gpr], &gs);
                    }
                    unsafe {
                        m.add_offsets(&xa, c, got.as_mut_ptr(), 2, rows - 2);
                    }
                    for i in 0..rows {
                        assert_eq!(got[i].to_bits(), want[i].to_bits(), "group {group}, gpr {gpr}, row {i}, token {c}");
                    }
                }
            }
        }
    }

    #[test]
    fn mlx_affine_q4_matches_reference() {
        crate::pool::init(2);
        let (n_out, n_in, group) = (37usize, 4096 + 64, 64usize);
        let gpr = n_in / group;
        let mut seed = 7u64;
        let words: Vec<u32> = (0..n_out * n_in / 8)
            .map(|_| lcg(&mut seed).to_bits() ^ (lcg(&mut seed).to_bits() << 7))
            .collect();
        let bf = |v: f32| half::bf16::from_f32(v).to_bits();
        let scales: Vec<u16> = (0..n_out * gpr).map(|_| bf(0.002 + 0.01 * lcg(&mut seed).abs())).collect();
        let biases: Vec<u16> = (0..n_out * gpr)
            .map(|i| bf(-8.0 * crate::kernels::bf16_to_f32(scales[i]) + 0.01 * lcg(&mut seed)))
            .collect();
        // Exact MLX values.
        let mut exact = vec![0f32; n_out * n_in];
        for r in 0..n_out {
            crate::quant::mlx_dequant_row(
                &words[r * n_in / 8..(r + 1) * n_in / 8],
                &scales[r * gpr..(r + 1) * gpr],
                &biases[r * gpr..(r + 1) * gpr],
                4,
                group,
                &mut exact[r * n_in..(r + 1) * n_in],
            );
        }
        let m = crate::quant::from_mlx_q4(&words, &scales, &biases, n_out, n_in, group);
        let mut conv = vec![0f32; n_out * n_in];
        dequantize_rows_q4(&m, 0, n_out, &mut conv);
        let err = exact.iter().zip(&conv).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        assert!(err < 2e-4, "repacked values differ by {err}");
        for t in [1usize, 2, 3, 5, 9] {
            let x: Vec<f32> = (0..t * n_in).map(|_| lcg(&mut seed)).collect();
            let yr = reference(&exact, n_out, n_in, &x, t);
            let mut y = vec![0f32; t * n_out];
            matmul_quant_multi(&mut [(&m, &mut y[..])], &x, t);
            let (mut max, mut scale) = (0f32, 0f32);
            for (a, b) in y.iter().zip(&yr) {
                max = max.max((a - b).abs());
                scale = scale.max(b.abs());
            }
            // int8 activations: ~1% of the output range.
            assert!(max <= 1e-2 * scale.max(1.0), "t={t}: max abs diff {max} (scale {scale})");
        }
    }

    /// Multi-token decode passes (2..=16 tokens: column-group kernels, token pairs) give every
    /// token bit-identical rows to a one-token pass, for the int8, Q4 and affine (MLX) Q4 formats.
    #[test]
    fn native_multi_token_passes_are_batch_invariant() {
        crate::pool::init(3);
        let (n_out, n_in, group) = (45usize, 4096 + 96, 32usize);
        let mut seed = 11u64;
        let w: Vec<u16> = (0..n_out * n_in).map(|_| (lcg(&mut seed).to_bits() >> 16) as u16).collect();
        let gpr = n_in / group;
        let words: Vec<u32> = (0..n_out * n_in / 8)
            .map(|_| lcg(&mut seed).to_bits() ^ (lcg(&mut seed).to_bits() << 7))
            .collect();
        let bf = |v: f32| half::bf16::from_f32(v).to_bits();
        let scales: Vec<u16> = (0..n_out * gpr).map(|_| bf(0.002 + 0.01 * lcg(&mut seed).abs())).collect();
        let biases: Vec<u16> = (0..n_out * gpr).map(|_| bf(0.05 * lcg(&mut seed))).collect();
        let q8 = quantize_bf16(&w, n_out, n_in);
        let q4 = quantize_q4(&w, n_out, n_in);
        let mlx = crate::quant::from_mlx_q4(&words, &scales, &biases, n_out, n_in, group);
        fn run<M: QMat>(m: &M, x: &[f32], t: usize) -> Vec<u32> {
            let mut y = vec![0f32; t * m.n_out()];
            matmul_quant_multi_at(&mut [(m, &mut y[..])], x, t, MULTI_MAX - 1);
            y.iter().map(|v| v.to_bits()).collect()
        }
        fn check<M: QMat>(name: &str, m: &M, x: &[f32], t: usize, n_in: usize) {
            let alone: Vec<u32> = (0..t).flat_map(|c| run(m, &x[c * n_in..(c + 1) * n_in], 1)).collect();
            assert_eq!(run(m, x, t), alone, "{name} t={t}");
        }
        for t in 2..MULTI_MAX {
            let x: Vec<f32> = (0..t * n_in).map(|_| lcg(&mut seed) * 3.0).collect();
            check("q8", &q8, &x, t, n_in);
            check("q4", &q4, &x, t, n_in);
            check("mlx q4", &mlx, &x, t, n_in);
        }
    }

    #[test]
    fn quantized_kernels_match_reference() {
        // (The kernels' own rounding, whatever `OXINFER_ACT_PLANES` says.)
        let _one = crate::quant::act_planes_scope(crate::quant::ActPlanes::ONE);
        crate::pool::init(2);
        let (n_out, n_in) = (37usize, 4096 + 32); // odd rows, blocks not a multiple of 4
        let mut seed = 42u64;
        let w: Vec<u16> = (0..n_out * n_in).map(|_| (lcg(&mut seed).to_bits() >> 16) as u16).collect();
        for t in [1usize, 2, 3, 4, 5, 7] {
            let x: Vec<f32> = (0..t * n_in).map(|_| lcg(&mut seed) * 3.0).collect();
            let xa = quantize_act(&x, t, n_in);
            let xf = dequant_act(&xa);
            // Q8
            let q8 = quantize_bf16(&w, n_out, n_in);
            let mut w8 = vec![0f32; n_out * n_in];
            dequantize_rows(&q8, 0, n_out, &mut w8);
            let yr = reference(&w8, n_out, n_in, &xf, t);
            let mut y = vec![0f32; t * n_out];
            matmul_quant_multi(&mut [(&q8, &mut y[..])], &x, t);
            check(&format!("q8 t={t}"), &y, &yr);
            // Q4
            let q4 = quantize_q4(&w, n_out, n_in);
            let mut w4 = vec![0f32; n_out * n_in];
            dequantize_rows_q4(&q4, 0, n_out, &mut w4);
            let yr = reference(&w4, n_out, n_in, &xf, t);
            let mut y = vec![0f32; t * n_out];
            matmul_quant_multi(&mut [(&q4, &mut y[..])], &x, t);
            check(&format!("q4 t={t}"), &y, &yr);
        }
    }

    #[test]
    fn compact_plane_outputs_match_nonzero_input_rows() {
        let (n_out, n_in, t) = (37, 544, 9);
        let mut seed = 17u64;
        let w: Vec<f32> = (0..n_out * n_in).map(|_| lcg(&mut seed)).collect();
        let x: Vec<f32> = (0..t * n_in).map(|_| lcg(&mut seed)).collect();
        let xa = quantize_act(&x, t, n_in);
        let q8 = crate::quant::quantize_f32(&w, n_out, n_in);
        let q4 = crate::quant::quantize_q4_f32(&w, n_out, n_in);
        let mut affine = crate::quant::quantize_q4_f32(&w, n_out, n_in);
        let mut offsets = crate::quant::PageVec::<u16>::zeroed(n_out * n_in / 32);
        offsets.fill(half::bf16::from_f32(0.25).to_bits());
        affine.offsets = Some(crate::quant::Offsets {
            v: offsets.into(),
            group: 32,
        });
        for m in [&q8 as &dyn QMat, &q4, &affine] {
            for tc in 2..=4 {
                let c0 = t - tc;
                // Keep a sentinel tail after the compact output, and before and
                // after the same rows in a full output with nonzero start.
                let mut got = vec![1.0f32; t * n_out];
                let mut want = got.clone();
                let mut full = vec![1.0f32; 2 * t * n_out];
                // SAFETY: the last tc input vectors and their complete output buffers.
                unsafe {
                    m.rows_tc_into(&xa, c0, tc, got.as_mut_ptr(), 1, n_out);
                    m.rows_tc(&xa.gather_range(c0..t), 0, tc, want.as_mut_ptr(), 1, n_out);
                    m.rows_tc(&xa, c0, tc, full.as_mut_ptr(), 1, n_out);
                }
                assert_eq!(got, want);
                assert_eq!(&full[c0 * n_out..(c0 + t) * n_out], &want);
                assert!(full[..c0 * n_out].iter().all(|&v| v == 1.0));
            }
        }
    }

    /// Float-stored matrices of any width through the prefill GEMM: the 8-row tiles of a width
    /// that is not a multiple of 4 (NEON takes 4 inputs per step), with the leftover rows and a
    /// last token tile that is not whole.
    #[test]
    fn float_prefill_gemm_takes_any_width() {
        use crate::ggml::{GgmlType, GgufMatrix};
        for (n_out, n_in) in [(24usize, 6usize), (19, 5), (16, 7), (8, 1), (27, 34), (16, 64)] {
            let mut seed = 11u64;
            let wf: Vec<f32> = (0..n_out * n_in).map(|_| lcg(&mut seed)).collect();
            let bytes: Vec<u8> = wf.iter().flat_map(|v| v.to_le_bytes()).collect();
            let m = GgufMatrix::from_bytes(GgmlType::F32, &bytes, n_out, n_in).unwrap();
            for t in [8usize, 17, 40] {
                let x: Vec<f32> = (0..t * n_in).map(|_| lcg(&mut seed)).collect();
                let yr = reference(&wf, n_out, n_in, &x, t);
                // The f32 tiles themselves (the driver takes the SME ones where there are any).
                let xt = pack_xt(&x, t, n_in);
                let mut y = vec![f32::NAN; t * n_out];
                unsafe { matmul_quant_block_prefill(&m, &x, &xt, t, 0, n_out, y.as_mut_ptr()) };
                check(&format!("f32 tiles {n_out}x{n_in} t={t}"), &y, &yr);
                let mut y = vec![f32::NAN; t * n_out];
                matmul_quant_multi(&mut [(&m, &mut y[..])], &x, t);
                check(&format!("f32 {n_out}x{n_in} t={t}"), &y, &yr);
            }
        }
    }

    /// The int8 prefill GEMM through the driver (x86-64 with AVX-512 VNNI or AVX-VNNI): several pool jobs
    /// and two token chunks, against the one-token decode kernels on the same int8 activations
    /// (only the order of the f32 sums differs).
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn int8_prefill_driver_matches_decode_kernels() {
        if !i8gemm::enabled() {
            eprintln!("skipped: no VNNI prompt kernel");
            return;
        }
        use crate::ggml::{GgmlType, GgufMatrix, random_blocks};
        crate::pool::init(4);
        fn go<M: QMat>(name: &str, m: &M) {
            let (n_out, n_in, t) = (m.n_out(), m.n_in(), 600usize);
            let mut s = 5u64;
            // Blocks of very different sizes, as activations have.
            let x: Vec<f32> = (0..t * n_in)
                .map(|i| lcg(&mut s) * if (i / 32) % 7 == 0 { 30.0 } else { 0.3 })
                .collect();
            // (Per 32 only: the decode kernels of Q4_K and Q5_K read activations per 256 when they have them.)
            let xa = crate::quant::quantize_act_with(&x, t, n_in, true, false);
            let mut want = vec![0f32; t * n_out];
            for c in 0..t {
                unsafe { m.rows_t1(&xa, c, want.as_mut_ptr().add(c * n_out), 0, n_out) };
            }
            let mut got = vec![f32::NAN; t * n_out];
            lm_prefill(|| matmul_quant_multi(&mut [(m, &mut got[..])], &x, t));
            for c in 0..t {
                let (g, w) = (&got[c * n_out..(c + 1) * n_out], &want[c * n_out..(c + 1) * n_out]);
                let scale = w.iter().fold(0f32, |a, v| a.max(v.abs()));
                for (r, (a, b)) in g.iter().zip(w).enumerate() {
                    assert!((a - b).abs() <= 2e-5 * scale, "{name} [{c}, {r}]: {a} vs {b} (scale {scale})");
                }
            }
        }
        let (n_out, n_in) = (100usize, 4096usize);
        let mut seed = 21u64;
        let w: Vec<f32> = (0..n_out * n_in).map(|_| lcg(&mut seed)).collect();
        go("Q8", &crate::quant::quantize_f32(&w, n_out, n_in));
        go("Q4", &crate::quant::quantize_q4_f32(&w, n_out, n_in));
        for kind in [
            GgmlType::Q8_0,
            GgmlType::Q4_K,
            GgmlType::Q3_K,
            GgmlType::Q6_K,
            GgmlType::IQ3_XXS,
            GgmlType::IQ4_XS,
        ] {
            let mut bs = 3u64;
            let bytes = random_blocks(kind, n_out * n_in / kind.block_size(), &mut bs);
            go(kind.name(), &GgufMatrix::from_bytes(kind, &bytes, n_out, n_in).unwrap());
        }
    }

    /// The attention kernels against the loops they replace, bit for bit: scores of several keys
    /// at a time, and value rows added into the heads that share them.
    #[test]
    fn attention_kernels_match_dot_and_axpy_bitwise() {
        let mut seed = 31u64;
        for hd in [1usize, 7, 8, 16, 24, 48, 64, 96, 100, 127, 128, 129, 192, 200, 256] {
            for n in [0usize, 1, 3, 4, 5, 8, 13, 16, 21, 32] {
                let stride = 3 * hd + 5;
                let keys: Vec<f32> = (0..n.max(1) * stride).map(|_| lcg(&mut seed)).collect();
                let q: Vec<f32> = (0..hd).map(|_| lcg(&mut seed)).collect();
                let mut got = vec![f32::NAN; n];
                dots(&q, &keys, stride, &mut got);
                for (j, g) in got.iter().enumerate() {
                    let want = dot(&q, &keys[j * stride..j * stride + hd]);
                    assert_eq!(g.to_bits(), want.to_bits(), "dots hd {hd} key {j} of {n}");
                }
                let half: Vec<half::f16> = keys.iter().copied().map(half::f16::from_f32).collect();
                got.fill(f32::NAN);
                dots(&q, &half, stride, &mut got);
                for (j, g) in got.iter().enumerate() {
                    let want = dot_kv(&q, &half[j * stride..j * stride + hd]);
                    assert_eq!(g.to_bits(), want.to_bits(), "half dots hd {hd} key {j} of {n}");
                }
                for rows in (1..=9).chain([12, 16, 32]) {
                    let w: Vec<f32> = (0..rows * n).map(|_| lcg(&mut seed)).collect();
                    let mut want = vec![0f32; rows * hd];
                    for j in 0..n {
                        for r in 0..rows {
                            for c in 0..hd {
                                want[r * hd + c] += w[r * n + j] * keys[j * stride + c];
                            }
                        }
                    }
                    let mut got = vec![f32::NAN; rows * hd];
                    weighted_values(&w, &keys, stride, hd, &mut got);
                    for (i, (a, b)) in got.iter().zip(&want).enumerate() {
                        assert_eq!(a.to_bits(), b.to_bits(), "values hd {hd} n {n} rows {rows} at {i}");
                    }
                    let mut want_half = vec![0f32; rows * hd];
                    for j in 0..n {
                        for r in 0..rows {
                            for c in 0..hd {
                                want_half[r * hd + c] += w[r * n + j] * half[j * stride + c].to_f32();
                            }
                        }
                    }
                    got.fill(f32::NAN);
                    weighted_values(&w, &half, stride, hd, &mut got);
                    for (i, (a, b)) in got.iter().zip(&want_half).enumerate() {
                        assert_eq!(a.to_bits(), b.to_bits(), "half values hd {hd} n {n} rows {rows} at {i}");
                    }
                    // Chunks of 7 exercise a full group of 4 keys and up to 3 more in scalar tails.
                    // Space the weights' rows apart and accumulate into zeroed rows.
                    let ws = n + 2;
                    let mut wide = vec![f32::NAN; rows * ws];
                    for r in 0..rows {
                        wide[r * ws..r * ws + n].copy_from_slice(&w[r * n..(r + 1) * n]);
                    }
                    for chunk in [3, 7] {
                        let mut got = vec![0f32; rows * hd];
                        let mut got_half = vec![0f32; rows * hd];
                        for j0 in (0..n).step_by(chunk) {
                            let m = (n - j0).min(chunk);
                            weighted_values_add(&wide[j0..], ws, m, &keys[j0 * stride..], stride, hd, &mut got);
                            weighted_values_add(&wide[j0..], ws, m, &half[j0 * stride..], stride, hd, &mut got_half);
                        }
                        for (i, (a, b)) in got.iter().zip(&want).enumerate() {
                            assert_eq!(a.to_bits(), b.to_bits(), "chunked values hd {hd} n {n} rows {rows} at {i}");
                        }
                        for (i, (a, b)) in got_half.iter().zip(&want_half).enumerate() {
                            assert_eq!(a.to_bits(), b.to_bits(), "chunked half values hd {hd} n {n} rows {rows} at {i}");
                        }
                    }
                }
            }
        }
    }

    /// `softmax_inplace` (exponentials at the vector width) against the one-loop form.
    #[test]
    fn softmax_matches_scalar_bitwise() {
        let mut seed = 77u64;
        for n in [1usize, 2, 7, 16, 33, 100, 1000] {
            let x: Vec<f32> = (0..n).map(|_| lcg(&mut seed) * 12.0).collect();
            let max = x.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let mut want = x.clone();
            let mut sum = 0f32;
            for v in want.iter_mut() {
                *v = fast_exp(*v - max);
                sum += *v;
            }
            let inv = 1.0 / sum;
            want.iter_mut().for_each(|v| *v *= inv);
            let mut got = x.clone();
            softmax_inplace(&mut got);
            for (a, b) in got.iter().zip(&want) {
                assert_eq!(a.to_bits(), b.to_bits(), "n {n}");
            }
        }
    }

    /// bf16 decode passes over 2..=15 tokens (token pairs, the walked three- and four-token
    /// tiles) give every token the bits of a one-token pass: rows of one segment and of several
    /// with a short last one, an odd row count, f32 weights too.
    #[test]
    fn bf16_multi_token_passes_are_batch_invariant() {
        crate::pool::init(3);
        let _wide = decode_max_scope(15);
        let mut seed = 5u64;
        for (n_out, n_in) in [(37usize, 1280usize), (21, 4096 + 96)] {
            let w: Vec<u16> = (0..n_out * n_in).map(|_| (lcg(&mut seed).to_bits() >> 16) as u16).collect();
            let run = |x: &[f32], t: usize| {
                let mut y = vec![0f32; t * n_out];
                matmul(&w, n_out, n_in, x, t, &mut y);
                y.iter().map(|v| v.to_bits()).collect::<Vec<u32>>()
            };
            for t in 2..=decode_max_tokens() {
                let x: Vec<f32> = (0..t * n_in).map(|_| lcg(&mut seed) * 3.0).collect();
                let alone: Vec<u32> = (0..t).flat_map(|c| run(&x[c * n_in..(c + 1) * n_in], 1)).collect();
                assert_eq!(run(&x, t), alone, "{n_out}x{n_in} t={t}");
            }
        }
        #[cfg(has_simd)]
        {
            // f32 weights through the same tiles (`scalar_rows_f32`'s kernels).
            let (n_out, n_in) = (9usize, 4096 + 32);
            let w: Vec<f32> = (0..n_out * n_in).map(|_| lcg(&mut seed)).collect();
            let x: Vec<f32> = (0..4 * n_in).map(|_| lcg(&mut seed)).collect();
            let run = |x: &[f32], t: usize| {
                let mut y = vec![0f32; t * n_out];
                unsafe { simd::block_tc::<f32>(w.as_ptr(), n_in, x.as_ptr(), y.as_mut_ptr(), n_out, 0, n_out, 0, t) };
                y.iter().map(|v| v.to_bits()).collect::<Vec<u32>>()
            };
            for t in 2..=4 {
                let alone: Vec<u32> = (0..t).flat_map(|c| run(&x[c * n_in..(c + 1) * n_in], 1)).collect();
                assert_eq!(run(&x[..t * n_in], t), alone, "f32 t={t}");
            }
        }
    }

    /// An epilogue run inside the matmul's jobs gives the bits of running it after.
    #[test]
    fn matmul_epilogue_matches_a_pass_after() {
        crate::pool::init(4);
        let (n_in, outs) = (512usize, [300usize, 77]);
        let mut seed = 3u64;
        let ws: Vec<Vec<u16>> = outs
            .iter()
            .map(|&n| (0..n * n_in).map(|_| (lcg(&mut seed).to_bits() >> 16) as u16).collect())
            .collect();
        let bias: Vec<Vec<f32>> = outs.iter().map(|&n| (0..n).map(|_| lcg(&mut seed)).collect()).collect();
        let post = |j: usize, _c: usize, r0: usize, y: &mut [f32]| {
            for (v, &b) in y.iter_mut().zip(&bias[j][r0..]) {
                *v = (*v + b) * 0.5 + (*v * 3.0).exp().min(9.0);
            }
        };
        for t in [1usize, 3, 5, 9] {
            let x: Vec<f32> = (0..t * n_in).map(|_| lcg(&mut seed)).collect();
            let mut a: Vec<Vec<f32>> = outs.iter().map(|&n| vec![0f32; t * n]).collect();
            let mut b = a.clone();
            {
                let mut jobs: Vec<(&[u16], usize, &mut [f32])> = ws
                    .iter()
                    .zip(&outs)
                    .zip(a.iter_mut())
                    .map(|((w, &n), y)| (&w[..], n, &mut y[..]))
                    .collect();
                matmul_multi_post(&mut jobs, n_in, &x, t, Some(&post));
            }
            {
                let mut jobs: Vec<(&[u16], usize, &mut [f32])> = ws
                    .iter()
                    .zip(&outs)
                    .zip(b.iter_mut())
                    .map(|((w, &n), y)| (&w[..], n, &mut y[..]))
                    .collect();
                matmul_multi(&mut jobs, n_in, &x, t);
            }
            for (j, (y, &n)) in b.iter_mut().zip(&outs).enumerate() {
                for c in 0..t {
                    post(j, c, 0, &mut y[c * n..(c + 1) * n]);
                }
            }
            for (ya, yb) in a.iter().zip(&b) {
                assert!(ya.iter().zip(yb).all(|(p, q)| p.to_bits() == q.to_bits()), "t={t}");
            }
        }
    }

    #[test]
    fn bf16_matmul_matches_reference() {
        crate::pool::init(2);
        let (n_out, n_in) = (37usize, 4096 + 32);
        let mut seed = 7u64;
        let w: Vec<u16> = (0..n_out * n_in).map(|_| (lcg(&mut seed).to_bits() >> 16) as u16).collect();
        let wf: Vec<f32> = w.iter().map(|&v| bf16_to_f32(v)).collect();
        for t in [1usize, 2, 3, 4, 7, 8, 9, 16, 17, 20, 24, 33, 64] {
            let x: Vec<f32> = (0..t * n_in).map(|_| lcg(&mut seed)).collect();
            let yr = reference(&wf, n_out, n_in, &x, t);
            let mut y = vec![0f32; t * n_out];
            matmul(&w, n_out, n_in, &x, t, &mut y);
            check(&format!("bf16 t={t}"), &y, &yr);
            // Whatever GEMM the driver took (the cache-blocked x86 one through the quantized
            // driver, where there is one), the bits are those of the row-block kernel. Not the
            // SME GEMM's on a partial group of 8 rows (see `sme_gemm_matches_neon_f32_bitwise`).
            #[cfg(has_simd)]
            if !(t > decode_max_tokens() && sme_available()) {
                let xt = (t >= TN).then(|| pack_xt(&x, t, n_in));
                let mut yb = vec![0f32; t * n_out];
                unsafe { matmul_block(&w, n_out, n_in, &x, xt.as_ref().map(|v| &v[..]), t, 0, n_out, yb.as_mut_ptr()) };
                for (i, (a, b)) in y.iter().zip(&yb).enumerate() {
                    assert_eq!(a.to_bits(), b.to_bits(), "bf16 t={t} [{}, {}]: {a} vs {b}", i / n_out, i % n_out);
                }
            }
        }
    }
}
