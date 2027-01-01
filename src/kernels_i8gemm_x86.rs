//! Int8 prefill GEMM (x86-64, AVX-512 VNNI and AVX-VNNI).
//!
//! The activations are rounded to int8 per block of 32 exactly as the decode kernels round them
//! (`quant::quantize_act`: `amax / 127` steps, halves away from zero), then stored as unsigned
//! bytes (`x + 128`) interleaved by groups of 16 tokens: `[group][block of 32][8][16 tokens][4]`,
//! so one 512-bit load holds four consecutive inputs of 16 tokens. Weight rows are unpacked, 8 at
//! a time and one block of columns at a time, to their int8 values in row order with an f32 scale
//! (and, for the formats that have them, an f32 offset) per 16 or 32 inputs. A `vpdpbusd` then
//! multiplies four weight bytes of one row, broadcast, with those of 16 tokens: 64 products per
//! instruction against 16 for an FMA. The `+ 128` is taken out again by starting each integer
//! sum at `-128 * sum(w)`.
//!
//! For experts with at most four tokens (two with AVX-VNNI), [`kern_short`] broadcasts 16 or 32
//! weights at a time. It adds the unsigned bias to weights and leaves activations
//! signed, so each activation vector needs only one shared correction.
//!
//! Columns go in blocks (`kb`), as in the f32 GEMM (`kernels::gemm_blocked`): a pool job's
//! activations for one column block stay in L2 while its rows pass over them, 8 unpacked rows of
//! a column block in L1, and the partial f32 sums are kept between blocks.
//!
//! Rounding the activations to int8 is the decode kernels' approximation (and llama.cpp's for
//! prefill); the f32 sums run in another order than the decode kernels', so rows are close to
//! but not bit-identical to them.
//!
//! With two or three planes ([`I8Act`]) the rounding's residual goes through the same kernel as
//! further int8 values of each block (the aarch64 GEMM's planes, to the same int8 values), each
//! plane with integer sums and a scale of its own, added in the planes' order: about 16 bits
//! of an activation with two, float32's with three, for two and three times the `vpdpbusd`s.
#![allow(unsafe_op_in_unsafe_fn)]

use crate::kernels::QMat;
use crate::kernels::simd::{bias_for_rounding, reduce4, transpose16};
use crate::quant::QBLOCK;
use std::arch::x86_64::*;

#[path = "kernels_i8gemm_avx256.rs"]
mod avx256;

/// Whether the CPU has what this GEMM needs (AVX-512 F / BW / VNNI next to AVX2, FMA and F16C),
/// whatever `OXINFER_SIMD` says.
pub fn cpu_has_vnni512() -> bool {
    crate::kernels::simd::cpu_has_avx512() && is_x86_feature_detected!("avx512bw") && is_x86_feature_detected!("avx512vnni")
}

/// Whether AVX-512 VNNI is enabled. This also gates unrelated AVX-512
/// kernels, so keep this separate from [`enabled`].
pub fn available() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    crate::kernels::simd::avx512() && *V.get_or_init(cpu_has_vnni512)
}

/// Prefer AVX-512 when it is enabled. AVX-VNNI has its own CPU feature bit.
fn narrow() -> bool {
    static USE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *USE.get_or_init(|| !available() && crate::kernels::simd::avx2() && is_x86_feature_detected!("avxvnni"))
}

/// Either VNNI prompt GEMM is enabled.
pub(super) fn enabled() -> bool {
    available() || narrow()
}

/// Rows per micro-kernel call (one int32 accumulator each: eight independent `vpdpbusd` chains).
const R: usize = 8;
/// Tokens per micro-kernel call (the lanes of a 512-bit register).
const T: usize = 16;

/// Exact sums needed by the offsets of all projections sharing
/// these activations. Symmetric formats read neither set.
#[derive(Clone, Copy, Default)]
pub(crate) struct Sums {
    full: bool,
    halves: bool,
}

impl Sums {
    pub(crate) fn for_layouts(layouts: impl Iterator<Item = crate::kernels::I8Layout>) -> Self {
        let mut sums = Self::default();
        for lay in layouts {
            sums.full |= lay.min32 && !lay.sc16;
            sums.halves |= lay.min32 && lay.sc16;
        }
        sums
    }
}

/// Activations `[t, n_in]` in groups of 16 tokens. Each 32-input
/// block and plane uses 8 vectors of `[16 tokens][4]` bytes `x + 128`.
/// Short segments instead use signed `x` in one or two vectors, each
/// lane holding 16 inputs of one token. `s` holds the token scales,
/// `f` the exact f32 sums per block and `h` the sums per half block.
///
/// The planes (`np`, 1 to [`MAX_PLANES`]) are those of the aarch64 GEMM: `q1` with the scale
/// `s1 = amax / 127` (the decode kernels' rounding), then the rounding residual
/// `x - s1 q1` in int8 at a step of `s1 / 254`, then what that leaves at `s1 / 254 / 254`:
/// `x ~ s1 q1 + s1 / 254 q2 + s1 / 254 / 254 q3`, errors below `amax / 254` with one plane,
/// `amax / 64516` with two (about 16 bits) and `amax / 1.6e7` with three (a float32's own).
pub(crate) struct I8Act {
    /// The bytes from `qo` on (a multiple of 64 bytes in memory: whole cache lines per load).
    q: Vec<u8>,
    qo: usize,
    /// Physical group starts, in token slots, with an end sentinel.
    /// Empty when every group occupies T slots.
    slots: Vec<usize>,
    s: Vec<f32>,
    f: Vec<f32>,
    /// The exact f32 sums per group, block and half block of 16 (`[group][block][2][16]`),
    /// for rows with offsets per 16 inputs (Q2_K).
    h: Vec<f32>,
    t: usize,
    n_in: usize,
    np: usize,
}

/// Most planes of an [`I8Act`].
pub(crate) use crate::kernels::I8_MAX_PLANES as MAX_PLANES;

struct P<X>(*mut X);
unsafe impl<X> Sync for P<X> {}

/// The buffers of dropped activations, kept while a `kernels::ScratchScope` is open.
type Bufs = (Vec<u8>, Vec<f32>, Vec<f32>, Vec<f32>);
static KEPT: std::sync::Mutex<Vec<Bufs>> = std::sync::Mutex::new(Vec::new());

/// Frees the kept buffers (the last `kernels::ScratchScope` closed).
pub(crate) fn drop_kept() {
    KEPT.lock().unwrap_or_else(|e| e.into_inner()).clear();
}

impl Drop for I8Act {
    fn drop(&mut self) {
        if self.q.capacity() >= 1 << 20 && crate::kernels::scratch_open() {
            let mut kept = KEPT.lock().unwrap_or_else(|e| e.into_inner());
            if kept.len() < 4 {
                kept.push((
                    std::mem::take(&mut self.q),
                    std::mem::take(&mut self.s),
                    std::mem::take(&mut self.f),
                    std::mem::take(&mut self.h),
                ));
            }
        }
    }
}

impl I8Act {
    fn slot(&self, g: usize) -> usize {
        if self.slots.is_empty() { g * T } else { self.slots[g] }
    }

    /// The activations in `np` planes (1 to [`MAX_PLANES`]).
    pub(crate) fn new(x: &[f32], t: usize, n_in: usize, np: usize, sums: Sums) -> Self {
        assert_eq!(x.len(), t * n_in);
        let groups: Vec<(usize, usize)> = (0..t.div_ceil(T)).map(|g| (T * g, (t - T * g).min(T))).collect();
        Self::groups(x, n_in, &groups, np, sums, Vec::new())
    }

    /// The row segments `(first row, rows)` of `x` (`[_, n_in]`), each in groups of 16 of its
    /// own (a grouped matmul's segments start anywhere). Return the logical
    /// token index of each segment's first row, a multiple of 16 even for short segments.
    pub(crate) fn segments(x: &[f32], n_in: usize, segs: &[(usize, usize)], np: usize, sums: Sums) -> (Self, Vec<usize>) {
        // Pack whole segments of one to four tokens (two for AVX-VNNI) into the short kernel's
        // layout. A short tail of a longer segment still belongs to a
        // full-panel job. The short kernel indexes row scales with i32.
        let short = if narrow() { 2 } else { 4 };
        let compact = n_in / 16 <= i32::MAX as usize / R && segs.iter().any(|&(_, n)| (1..=short).contains(&n));
        let mut slots = Vec::new();
        let mut next = 0;
        let mut groups = Vec::new();
        let mut base = Vec::with_capacity(segs.len());
        for &(s, len) in segs {
            assert!((s + len) * n_in <= x.len());
            base.push(groups.len() * T);
            for g in 0..len.div_ceil(T) {
                groups.push((s + T * g, (len - T * g).min(T)));
                if compact {
                    slots.push(next);
                    next += match len {
                        1 | 2 => 2,
                        3 | 4 if short == 4 => 4,
                        _ => T,
                    };
                }
            }
        }
        if compact {
            slots.push(next);
        }
        (Self::groups(x, n_in, &groups, np, sums, slots), base)
    }

    /// Groups of up to 16 consecutive rows of `x`, each `(first row, rows)`, in `np` planes.
    fn groups(x: &[f32], n_in: usize, rows: &[(usize, usize)], np: usize, sums: Sums, slots: Vec<usize>) -> Self {
        assert!(n_in.is_multiple_of(QBLOCK) && (1..=MAX_PLANES).contains(&np));
        let nb = n_in / QBLOCK;
        let groups = rows.len();
        let packed = slots.last().copied().unwrap_or(groups * T);
        // Every byte and scale is written below (padding tokens as zeros), so the megabytes are
        // not zero-filled first (that fill, on the calling thread, cost as much as the rounding
        // on all of them).
        // While a pass keeps its temporaries (`kernels::ScratchScope`), so are these: a prompt
        // chunk's are megabytes per matmul, and fresh ones are mapped a page at a time by the
        // threads that write them.
        let (mut q, mut s, mut f, mut h) =
            match crate::kernels::scratch_open().then(|| KEPT.lock().unwrap_or_else(|e| e.into_inner()).pop()) {
                Some(Some(b)) => b,
                _ => Default::default(),
            };
        q.clear();
        s.clear();
        f.clear();
        h.clear();
        q.reserve(packed * n_in * np + 63);
        let qo = q.as_ptr().align_offset(64);
        // The final length includes the prefix before the aligned data.
        q.resize(qo, 0);
        s.reserve(packed * nb * np);
        let nf = if sums.full { packed * nb } else { 0 };
        let nh = if sums.halves { packed * nb * 2 } else { 0 };
        f.reserve(nf);
        h.reserve(nh);
        let mut a = Self {
            q,
            qo,
            slots,
            s,
            f,
            h,
            t: groups * T,
            n_in,
            np,
        };
        let p = (
            P(a.q.as_mut_ptr().wrapping_add(qo)),
            P(a.s.as_mut_ptr()),
            P(a.f.as_mut_ptr()),
            P(a.h.as_mut_ptr()),
        );
        // Tasks of one group and a range of its blocks (two per thread, of 8 blocks or more): a
        // short prompt has fewer groups than the pool has threads.
        // Skipping the zero tails of grouped inputs can leave no live rows
        // (for example after ReLU). In that case there are no packing tasks.
        let chunks = (2 * crate::pool::threads()).div_ceil(groups.max(1)).min(nb / 8).max(1);
        let run = |task: usize| {
            let p = &p;
            let (g, c) = (task / chunks, task % chunks);
            let (b0, b1) = (nb * c / chunks, nb * (c + 1) / chunks);
            let (r, n) = rows[g];
            let slot = a.slot(g);
            let pack = if narrow() {
                match (np, a.slot(g + 1) - slot) {
                    (1, T) => avx256::quantize_group::<1, T>,
                    (2, T) => avx256::quantize_group::<2, T>,
                    (3, T) => avx256::quantize_group::<3, T>,
                    (1, 2) => avx256::quantize_group::<1, 2>,
                    (2, 2) => avx256::quantize_group::<2, 2>,
                    (3, 2) => avx256::quantize_group::<3, 2>,
                    _ => unreachable!(),
                }
            } else {
                match (np, a.slot(g + 1) - slot) {
                    (1, T) => quantize_group::<1, T>,
                    (2, T) => quantize_group::<2, T>,
                    (3, T) => quantize_group::<3, T>,
                    (1, 2) => quantize_group::<1, 2>,
                    (2, 2) => quantize_group::<2, 2>,
                    (3, 2) => quantize_group::<3, 2>,
                    (1, 4) => quantize_group::<1, 4>,
                    (2, 4) => quantize_group::<2, 4>,
                    (3, 4) => quantize_group::<3, 4>,
                    _ => unreachable!(),
                }
            };
            // SAFETY: the caller of the GEMM checked the CPU features; each group's blocks
            // `b0..b1` are written by one task, which reads rows inside `x`.
            unsafe {
                pack(
                    x.as_ptr().add(r * n_in),
                    n_in,
                    n,
                    b0..b1,
                    p.0.0.add(slot * n_in * np),
                    p.1.0.add(slot * nb * np),
                    if sums.full { p.2.0.add(slot * nb) } else { std::ptr::null_mut() },
                    if sums.halves {
                        p.3.0.add(slot * nb * 2)
                    } else {
                        std::ptr::null_mut()
                    },
                )
            }
        };
        if groups * chunks == 1 {
            run(0);
        } else {
            crate::pool::run(groups * chunks, &run);
        }

        // SAFETY: `quantize_group` wrote every physical lane of every block and
        // every requested sum. Omitted sum buffers stay at length zero.
        unsafe {
            a.q.set_len(qo + packed * n_in * np);
            a.s.set_len(packed * nb * np);
            a.f.set_len(nf);
            a.h.set_len(nh);
        }
        a
    }
}

/// Transpose sixteen tokens of eight packed words into eight
/// vectors, one word of each token per vector.
#[inline(always)]
unsafe fn store_quads(quads: &[[u32; 8]; T], o: *mut u32) {
    let mut v = [_mm512_setzero_si512(); 8];
    for (i, a) in v.iter_mut().enumerate() {
        *a = _mm512_loadu_si512(quads.as_ptr().add(2 * i).cast());
    }
    let columns = crate::kernels::simd::transpose16x8(v);
    for (j, column) in columns.into_iter().enumerate() {
        _mm512_storeu_si512(o.add(T * j).cast(), column);
    }
}

/// Blocks `blocks` of one group of `tokens` (up to 16) tokens of `n_in` values each at `x` into
/// its `q`, `s`, `f` and `h` (the lanes past `tokens` as zeros, null `f` or `h` skips that set
/// of sums), in `NP` planes. Plane `p` begins at `q + (b * NP + p) * W * 32`
/// and its scales at `s + (b * NP + p) * W`, with `W` of 2, 4 or 16. The first plane's
/// int8 values are `quant::quantize_act`'s: `(v * (127 / amax)).round()`; the others' are the
/// aarch64 GEMM's (see [`I8Act`]; `kernels::i8_planes_ref` is their scalar form).
#[target_feature(enable = "avx512f,avx512bw,avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn quantize_group<const NP: usize, const W: usize>(
    x: *const f32,
    n_in: usize,
    tokens: usize,
    blocks: std::ops::Range<usize>,
    q: *mut u8,
    s: *mut f32,
    f: *mut f32,
    h: *mut f32,
) {
    // `[plane][token][8]` quads of one block, then stored as `[plane][8][token]`.
    debug_assert!(tokens <= W && (W == 2 || W == 4 || W == T));
    let put = |p: *mut f32, v| {
        if W == 2 {
            _mm_storeu_si64(p.cast(), _mm_castps_si128(v));
        } else {
            _mm_storeu_ps(p, v);
        }
    };
    let mut quads = [[[0u32; 8]; T]; NP];
    let padded = tokens.next_multiple_of(4);
    for b in blocks {
        // Use zero inputs for missing rows in the last set of four.
        // Leave their packed bytes zero, like the remaining padding.
        for c0 in (0..tokens).step_by(4) {
            let mut lo = [_mm512_setzero_ps(); 4];
            let mut hi = lo;
            let mut abs = lo;
            for k in 0..4 {
                if c0 + k < tokens {
                    let xp = x.add((c0 + k) * n_in + 32 * b);
                    lo[k] = _mm512_loadu_ps(xp);
                    hi[k] = _mm512_loadu_ps(xp.add(16));
                }
                abs[k] = _mm512_max_ps(_mm512_abs_ps(lo[k]), _mm512_abs_ps(hi[k]));
            }
            let amax = reduce4::<true>(abs);
            if !f.is_null() {
                let both = std::array::from_fn(|i| _mm512_add_ps(lo[i], hi[i]));
                put(f.add(W * b + c0), reduce4::<false>(both));
            }
            if !h.is_null() {
                put(h.add(W * 2 * b + c0), reduce4::<false>(lo));
                put(h.add(W * (2 * b + 1) + c0), reduce4::<false>(hi));
            }
            let mut maxima = [0f32; 4];
            _mm_storeu_ps(maxima.as_mut_ptr(), amax);
            let mut scale = [[0f32; 4]; NP];
            let mut mult = [[0f32; 4]; NP];
            for (k, &peak) in maxima.iter().enumerate() {
                let inv = if peak > 0.0 { 127.0 / peak } else { 0.0 };
                for p in 0..NP {
                    (scale[p][k], mult[p][k]) = crate::kernels::i8_plane_step(peak / 127.0, inv, p);
                }
            }
            for (p, scales) in scale.iter().enumerate() {
                std::ptr::copy_nonoverlapping(scales.as_ptr(), s.add(W * (b * NP + p) + c0), W.min(4));
            }
            for k in 0..4 {
                let c = c0 + k;
                if c >= tokens {
                    break;
                }

                // Round the residual left by the preceding planes.
                let mut e = [lo[k], hi[k]];
                for p in 0..NP {
                    let (sp, ip) = (scale[p][k], mult[p][k]);
                    for (h, eh) in e.iter_mut().enumerate() {
                        // The last plane goes straight to integer bytes.
                        // Earlier planes also need the rounded float to
                        // subtract from the next residual.
                        let mut r = bias_for_rounding(_mm512_mul_ps(*eh, _mm512_set1_ps(ip)));
                        if p + 1 < NP {
                            r = _mm512_roundscale_ps::<{ _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC }>(r);
                        }
                        if p > 0 {
                            // Clamping to integer bounds commutes with truncation.
                            r = _mm512_max_ps(_mm512_min_ps(r, _mm512_set1_ps(127.0)), _mm512_set1_ps(-128.0));
                        }
                        let i = _mm512_cvtepi32_epi8(_mm512_cvttps_epi32(r));
                        _mm_storeu_si128(
                            (quads[p][c].as_mut_ptr() as *mut __m128i).add(h),
                            if W == T { _mm_xor_si128(i, _mm_set1_epi8(-128)) } else { i },
                        );
                        if p + 1 < NP {
                            *eh = _mm512_fnmadd_ps(r, _mm512_set1_ps(sp), *eh);
                        }
                    }
                }
            }
        }
        for c in padded..W {
            for p in 0..NP {
                *s.add(W * (b * NP + p) + c) = 0.0;
            }
            if !f.is_null() {
                *f.add(W * b + c) = 0.0;
            }
            if !h.is_null() {
                *h.add(W * 2 * b + c) = 0.0;
                *h.add(W * (2 * b + 1) + c) = 0.0;
            }
        }
        for (p, quads) in quads.iter().enumerate() {
            let dst = q.add((b * NP + p) * W * QBLOCK);
            if W == 2 {
                // Two rows of 32 bytes are already in the kernel's order.
                std::ptr::copy_nonoverlapping(quads.as_ptr().cast(), dst, 64);
            } else if W == 4 {
                // Group the four low halves in one vector and the four
                // high halves in the next, one token per 128-bit lane.
                let v0 = _mm512_loadu_si512(quads.as_ptr().cast());
                let v1 = _mm512_loadu_si512(quads.as_ptr().add(2).cast());
                _mm512_store_si512(dst.cast(), _mm512_shuffle_i32x4::<0x88>(v0, v1));
                _mm512_store_si512(dst.add(64).cast(), _mm512_shuffle_i32x4::<0xdd>(v0, v1));
            } else {
                store_quads(quads, dst.cast());
            }
        }
    }
}

/// `R` rows of one column block, unpacked: `q[r * kn + i]` int8, `s` and `m` per 16 inputs
/// (`[r * kn / 16 + g]`), `bias` the `-128 * sum(q)` per scale group of 16 or 32 inputs.
struct Tile {
    q: Vec<i8>,
    s: Vec<f32>,
    m: Vec<f32>,
    bias: Vec<i32>,
    /// Partial sums of a job: `[row group][token group][R][T]`.
    acc: Vec<f32>,
}

impl Tile {
    const fn new() -> Self {
        Self {
            q: Vec::new(),
            s: Vec::new(),
            m: Vec::new(),
            bias: Vec::new(),
            acc: Vec::new(),
        }
    }
    fn fit(&mut self, kb: usize) {
        if self.q.len() < R * kb {
            self.q.resize(R * kb, 0);
            self.s.resize(R * kb / 16, 0.0);
            self.m.resize(R * kb / 16, 0.0);
            self.bias.resize(R * kb / 16, 0);
        }
    }

    /// Columns `k0..k0 + kn` of rows `r..r + R` of `m` (rows from `r1` on as zeros).
    #[target_feature(enable = "avx2,fma")]
    unsafe fn fill<M: QMat + ?Sized, const WIDE: bool>(
        &mut self,
        m: &M,
        r: usize,
        r1: usize,
        k0: usize,
        kn: usize,
        bias_group: Option<usize>,
    ) {
        let g16 = kn / 16;
        let groups = bias_group.map_or(0, |g| kn / g);
        for i in 0..R {
            let (q, s, mn) = (
                self.q.as_mut_ptr().add(i * kn),
                self.s.as_mut_ptr().add(i * g16),
                self.m.as_mut_ptr().add(i * g16),
            );
            let bias = &mut self.bias[i * groups..(i + 1) * groups];
            if r + i >= r1 {
                std::ptr::write_bytes(q, 0, kn);
                std::ptr::write_bytes(s, 0, g16);
                std::ptr::write_bytes(mn, 0, g16);
                bias.fill(0);
                continue;
            }
            m.unpack_cols_i8(r + i, k0, k0 + kn, q, s, mn);
            let Some(width) = bias_group else { continue };
            let row = &self.q[i * kn..(i + 1) * kn];
            match (WIDE, width) {
                (true, 16) => weight_bias::<16>(row, bias),
                (true, _) => weight_bias::<32>(row, bias),
                (false, 16) => avx256::weight_bias::<16>(row, bias),
                (false, _) => avx256::weight_bias::<32>(row, bias),
            }
        }
    }
}

/// Compensate for the +128 in each activation byte by starting
/// each dot product at -128 times the sum of its signed weights.
/// Only the group size used by the kernel needs to be stored.
#[target_feature(enable = "avx512f,avx512bw,avx2")]
unsafe fn weight_bias<const GROUP: usize>(row: &[i8], bias: &mut [i32]) {
    debug_assert!(matches!(GROUP, 16 | 32));
    debug_assert_eq!(row.len(), GROUP * bias.len());
    let (blocks, tail) = row.as_chunks::<256>();
    let mut out = bias.chunks_exact_mut(256 / GROUP);
    for (block, dst) in blocks.iter().zip(out.by_ref()) {
        // Each 128-bit lane holds two sums of eight unsigned bytes,
        // each in the low word of a u64. Pack those words and add
        // adjacent sums so each lane covers one group per load.
        let sums = |i: usize| {
            let v = _mm512_loadu_si512(block.as_ptr().add(i * 64).cast());
            let u = _mm512_xor_si512(v, _mm512_set1_epi8(-128));
            _mm512_castsi512_ps(_mm512_sad_epu8(u, _mm512_setzero_si512()))
        };
        let ab = _mm512_shuffle_ps::<0x88>(sums(0), sums(1));
        let cd = _mm512_shuffle_ps::<0x88>(sums(2), sums(3));
        let lo = _mm512_castps_si512(_mm512_shuffle_ps::<0x88>(ab, cd));
        let hi = _mm512_castps_si512(_mm512_shuffle_ps::<0xdd>(ab, cd));
        let order = _mm512_setr_epi32(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
        let sum = _mm512_permutexvar_epi32(order, _mm512_add_epi32(lo, hi));
        // Negated sums of 16 signed bytes fit in i16 even for -128.
        let neg = _mm512_sub_epi32(_mm512_set1_epi32(16 * 128), sum);
        if GROUP == 16 {
            _mm512_storeu_si512(dst.as_mut_ptr().cast(), _mm512_slli_epi32::<7>(neg));
        } else {
            let pairs = _mm256_madd_epi16(_mm512_cvtepi32_epi16(neg), _mm256_set1_epi16(128));
            _mm256_storeu_si256(dst.as_mut_ptr().cast(), pairs);
        }
    }
    weight_bias_tail::<GROUP>(tail, out.into_remainder());
}

#[target_feature(enable = "avx2")]
unsafe fn weight_bias_tail<const GROUP: usize>(tail: &[i8], out: &mut [i32]) {
    // Narrow matrices and final partial tiles still have whole
    // 32-byte activation blocks. Sum each half as above with AVX2.
    for (block, dst) in tail.as_chunks::<32>().0.iter().zip(out.chunks_exact_mut(32 / GROUP)) {
        let v = _mm256_loadu_si256(block.as_ptr().cast());
        let u = _mm256_xor_si256(v, _mm256_set1_epi8(-128));
        let sums = _mm256_sad_epu8(u, _mm256_setzero_si256());
        let mut lanes = [0u64; 4];
        _mm256_storeu_si256(lanes.as_mut_ptr().cast(), sums);
        let lo = (lanes[0] + lanes[1]) as i32 - 128 * 16;
        let hi = (lanes[2] + lanes[3]) as i32 - 128 * 16;
        if GROUP == 16 {
            dst[0] = -128 * lo;
            dst[1] = -128 * hi;
        } else {
            dst[0] = -128 * (lo + hi);
        }
    }
}

#[inline(always)]
unsafe fn bcast4(p: *const i8) -> __m512i {
    _mm512_set1_epi32(std::ptr::read_unaligned(p as *const i32))
}

/// Padded to two or four tokens. Each 128-bit lane holds 16 activation
/// bytes and four partial sums. VNNI takes unsigned weights and signed
/// activations here, so subtract 128 times the sum of each activation
/// group before scaling. Keep the full kernel's f32 operation order.
#[target_feature(enable = "avx512f,avx512bw,avx512vnni,avx2,fma")]
unsafe fn kern_short<const W: usize, const S16: bool, const MIN: bool>(
    tile: &Tile,
    kn: usize,
    xq: *const u8,
    xs: *const f32,
    sums: *const f32,
    f: *mut f32,
    np: usize,
) {
    // Each accumulator holds [W tokens][16/W rows].
    let (pos, tok) = if W == 2 {
        (
            _mm512_setr_epi32(0, 16, 32, 48, 64, 80, 96, 112, 1, 17, 33, 49, 65, 81, 97, 113),
            _mm512_setr_epi32(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1),
        )
    } else {
        (
            _mm512_setr_epi32(0, 16, 32, 48, 1, 17, 33, 49, 2, 18, 34, 50, 3, 19, 35, 51),
            _mm512_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3),
        )
    };
    // Gather a scale (or two adjacent scales) for each of the eight rows.
    let ix = _mm256_mullo_epi32(_mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7), _mm256_set1_epi32((kn / 16) as i32));
    let mut acc = [_mm512_i32gather_ps::<4>(pos, f), _mm512_setzero_ps()];
    if W == 4 {
        acc[1] = _mm512_i32gather_ps::<4>(pos, f.add(4 * T));
    }
    // Add adjacent pairs twice to get one sum per row and 128-bit lane.
    let pair = |a, b| {
        let (a, b) = (_mm512_castsi512_ps(a), _mm512_castsi512_ps(b));
        _mm512_add_epi32(
            _mm512_castps_si512(_mm512_shuffle_ps::<0x88>(a, b)),
            _mm512_castps_si512(_mm512_shuffle_ps::<0xdd>(a, b)),
        )
    };
    let reduce = |v: [__m512i; 4]| pair(pair(v[0], v[1]), pair(v[2], v[3]));
    let tokens = |p: *const f32, i: usize| {
        let v = if W == 2 {
            _mm_castsi128_ps(_mm_loadu_si64(p.add(2 * i).cast()))
        } else {
            _mm_loadu_ps(p.add(4 * i))
        };
        _mm512_permutexvar_ps(tok, _mm512_castps128_ps512(v))
    };
    for b in 0..kn / QBLOCK {
        let scales = |ptr: *const f32| {
            let p = ptr.add(2 * b);
            let v = if S16 {
                _mm512_castsi512_ps(_mm512_i32gather_epi64::<4>(ix, p.cast()))
            } else {
                _mm512_castps256_ps512(_mm256_i32gather_ps::<4>(p, ix))
            };
            let splat = |j: usize, h: usize| {
                let rows = if W == 2 {
                    _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7)
                } else {
                    _mm512_setr_epi32(0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3)
                };
                let start = (4 * j * (1 + S16 as usize) + h) as i32;
                let indices = if S16 { _mm512_slli_epi32::<1>(rows) } else { rows };
                _mm512_permutexvar_ps(_mm512_add_epi32(indices, _mm512_set1_epi32(start)), v)
            };
            [[splat(0, 0), splat(0, 1)], [splat(1, 0), splat(1, 1)]]
        };
        let s = scales(tile.s.as_ptr());
        for plane in 0..np {
            let i = b * np + plane;
            // The activation base is aligned to 64 bytes, and the group
            // starts are even multiples of 32-byte blocks.
            let x = |h: usize| _mm512_load_si512(xq.add(i * W * QBLOCK + h * 64).cast());
            let dot = |r: usize, h: usize| {
                let addr = tile.q.as_ptr().add(r * kn + QBLOCK * b + h * 16);
                let w = if W == 2 {
                    _mm512_broadcast_i64x4(_mm256_loadu_si256(addr.cast()))
                } else {
                    _mm512_broadcast_i32x4(_mm_loadu_si128(addr.cast()))
                };
                let offset = _mm512_set1_epi8(-128);
                let bias = _mm512_dpbusd_epi32(_mm512_setzero_si512(), offset, x(h));
                _mm512_dpbusd_epi32(_mm512_sub_epi32(_mm512_setzero_si512(), bias), _mm512_xor_si512(w, offset), x(h))
            };
            for j in 0..W / 2 {
                let halves = if W == 2 {
                    // The two halves of a block alternate within the same register.
                    let four = |r: usize| reduce(std::array::from_fn(|k| dot(r + k, 0)));
                    let (lo, hi) = (four(0), four(4));
                    let rows = |v| _mm512_shuffle_i32x4::<0xd8>(v, v);
                    [
                        rows(_mm512_shuffle_i32x4::<0x88>(lo, hi)),
                        rows(_mm512_shuffle_i32x4::<0xdd>(lo, hi)),
                    ]
                } else {
                    // Each half fills a vector. With one scale per 32, add the
                    // halves before the reduction and skip a second set of shuffles.
                    let half = |h: usize| {
                        reduce(std::array::from_fn(|r| {
                            let row = 4 * j + r;
                            if S16 {
                                dot(row, h)
                            } else {
                                _mm512_add_epi32(dot(row, 0), dot(row, 1))
                            }
                        }))
                    };
                    [half(0), if S16 { half(1) } else { _mm512_setzero_si512() }]
                };
                let val = if S16 {
                    let a = _mm512_fmadd_ps(_mm512_cvtepi32_ps(halves[0]), s[j][0], _mm512_setzero_ps());
                    _mm512_fmadd_ps(_mm512_cvtepi32_ps(halves[1]), s[j][1], a)
                } else {
                    _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_add_epi32(halves[0], halves[1])), s[j][0])
                };
                acc[j] = _mm512_fmadd_ps(val, tokens(xs, i), acc[j]);
            }
        }
        if MIN {
            let m = scales(tile.m.as_ptr());
            for j in 0..W / 2 {
                if S16 {
                    acc[j] = _mm512_fmadd_ps(m[j][0], tokens(sums, 2 * b), acc[j]);
                    acc[j] = _mm512_fmadd_ps(m[j][1], tokens(sums, 2 * b + 1), acc[j]);
                } else {
                    acc[j] = _mm512_fmadd_ps(m[j][0], tokens(sums, b), acc[j]);
                }
            }
        }
    }
    _mm512_i32scatter_ps::<4>(f, pos, acc[0]);
    if W == 4 {
        _mm512_i32scatter_ps::<4>(f.add(4 * T), pos, acc[1]);
    }
}

/// `f[r][c] +=` the products of `R` rows with one group of 16 tokens over `nb` blocks of 32
/// columns: the tile's rows from its start (`kn` columns each), the activations at `xq` / `xs` /
/// `xf` / `xh` (the group's first block of these columns), in `NP` planes (each plane's integer
/// sums scaled and added in turn; one plane is the kernel as it was). `S16`: the rows' scales
/// change per 16 inputs; `MIN`: the rows have offsets (per 32, or per 16 with `S16`).
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni,avx2,fma")]
unsafe fn kern<const K: usize, const S16: bool, const MIN: bool, const NP: usize>(
    tile: &Tile,
    kn: usize,
    nb: usize,
    xq: *const u8,
    xs: *const f32,
    xf: *const f32,
    xh: *const f32,
    f: *mut f32,
) {
    debug_assert!(K == 0 || K == kn);
    // In the two-plane kernel with offsets per 32 inputs, the
    // unrolled loop is large enough that the shorter indexed loads
    // still win over fixed displacements.
    let kn = if K == 0 || (NP == 2 && !S16 && MIN) { kn } else { K };
    let (wq, ws, wm) = (tile.q.as_ptr(), tile.s.as_ptr(), tile.m.as_ptr());
    let bias = tile.bias.as_ptr();
    let (g16, g32) = (kn / 16, kn / 32);
    let mut fa: [__m512; R] = std::array::from_fn(|r| _mm512_loadu_ps(f.add(T * r)));
    // Keep one plane in registers at a time. The 32-input kernel
    // has room for a pair, but unrolling three planes (or two with
    // half-block scales) spills the dot products to the stack.
    let pair = if NP == 2 && !S16 { 2 } else { 1 };
    let steps = NP / pair;
    for step in 0..nb * steps {
        let b = step / steps;
        for p in 0..pair {
            let plane = step * pair + p;
            let xv: [__m512i; 8] = std::array::from_fn(|j| _mm512_loadu_si512(xq.add((8 * plane + j) * 64) as *const __m512i));
            let xsv = _mm512_loadu_ps(xs.add(T * plane));
            if S16 {
                let mut fl = [_mm512_setzero_ps(); R];
                for h in 0..2 {
                    let mut a: [__m512i; R] = std::array::from_fn(|r| _mm512_set1_epi32(*bias.add(r * g16 + 2 * b + h)));
                    for j in 0..4 {
                        for r in 0..R {
                            a[r] = _mm512_dpbusd_epi32(a[r], xv[4 * h + j], bcast4(wq.add(r * kn + 32 * b + 16 * h + 4 * j)));
                        }
                    }
                    for r in 0..R {
                        fl[r] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(a[r]), _mm512_set1_ps(*ws.add(r * g16 + 2 * b + h)), fl[r]);
                    }
                }
                for r in 0..R {
                    fa[r] = _mm512_fmadd_ps(fl[r], xsv, fa[r]);
                }
            } else {
                let mut a: [__m512i; R] = std::array::from_fn(|r| _mm512_set1_epi32(*bias.add(r * g32 + b)));
                for (j, x) in xv.iter().enumerate() {
                    for r in 0..R {
                        a[r] = _mm512_dpbusd_epi32(a[r], *x, bcast4(wq.add(r * kn + 32 * b + 4 * j)));
                    }
                }
                for r in 0..R {
                    let v = _mm512_mul_ps(_mm512_cvtepi32_ps(a[r]), _mm512_set1_ps(*ws.add(r * g16 + 2 * b)));
                    fa[r] = _mm512_fmadd_ps(v, xsv, fa[r]);
                }
            }
        }
        // Each offset weights the original input sum once, after all
        // the activation planes of this block.
        if MIN && step % steps != steps - 1 {
            continue;
        }
        if MIN && S16 {
            // Offsets per 16 inputs (Q2_K), with the halves' sums.
            let xh = [_mm512_loadu_ps(xh.add(T * 2 * b)), _mm512_loadu_ps(xh.add(T * (2 * b + 1)))];
            for r in 0..R {
                fa[r] = _mm512_fmadd_ps(_mm512_set1_ps(*wm.add(r * g16 + 2 * b)), xh[0], fa[r]);
                fa[r] = _mm512_fmadd_ps(_mm512_set1_ps(*wm.add(r * g16 + 2 * b + 1)), xh[1], fa[r]);
            }
        } else if MIN {
            let xfv = _mm512_loadu_ps(xf.add(T * b));
            for r in 0..R {
                fa[r] = _mm512_fmadd_ps(_mm512_set1_ps(*wm.add(r * g16 + 2 * b)), xfv, fa[r]);
            }
        }
    }
    for r in 0..R {
        _mm512_storeu_ps(f.add(T * r), fa[r]);
    }
}

// Already `const`; clippy misreads the emulated-TLS expansion on some targets.
#[allow(clippy::missing_const_for_thread_local)]
mod scratch {
    use std::cell::RefCell;
    thread_local! {
        pub(super) static TILE: RefCell<super::Tile> = const { RefCell::new(super::Tile::new()) };
    }
}

/// Tuning (none of it changes a result): rows per pool job (`OXINFER_I8_ROWS`, a multiple of 8),
/// tokens per pool job (`OXINFER_I8_TOKENS`, a multiple of 16) and the bytes of activations of
/// one column block of a job (`OXINFER_I8_L2`), from which the columns per block follow (a
/// multiple of 256, at most `OXINFER_I8_KB`). Defaults for 1 MiB of L2 and 48 KiB of L1 per core:
/// 8 rows (8 KiB) and 16 tokens (16 KiB) of a 1024-column block fit L1.
pub(crate) fn tuning() -> (usize, usize, usize, usize) {
    static V: std::sync::OnceLock<(usize, usize, usize, usize)> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        let e = |k: &str, d: usize, q: usize| {
            let v: usize = std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
            (v / q * q).max(q)
        };
        (
            e("OXINFER_I8_ROWS", 32, R),
            e("OXINFER_I8_TOKENS", 512, T),
            e("OXINFER_I8_L2", 512 * 1024, 4096),
            e("OXINFER_I8_KB", 1024, 256),
        )
    })
}

/// `y[c * n_out + r]` for tokens `c0..c1` (`c0` a multiple of 16) and rows `r0..r1` of `m`, which
/// must have an [`QMat::i8_layout`].
///
/// # Safety
/// [`enabled`] is true. `y` covers the outputs named.
pub(crate) unsafe fn gemm_rows<M: QMat + ?Sized>(m: &M, xa: &I8Act, c0: usize, c1: usize, r0: usize, r1: usize, y: *mut f32) {
    gemm_rows_at(m, xa, c0, c1, r0, r1, y, c0)
}

/// [`gemm_rows`] with the outputs of token `c0 + i` at row `yc0 + i` of `y` (a grouped matmul:
/// the tokens of [`I8Act::segments`] against the rows of its input).
///
/// # Safety
/// As [`gemm_rows`]. For segmented inputs, `c0..c1` must stay inside one segment.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn gemm_rows_at<M: QMat + ?Sized>(
    m: &M,
    xa: &I8Act,
    c0: usize,
    c1: usize,
    r0: usize,
    r1: usize,
    y: *mut f32,
    yc0: usize,
) {
    if narrow() {
        blocked::<M, false>(m, xa, c0, c1, r0, r1, y, yc0)
    } else {
        blocked::<M, true>(m, xa, c0, c1, r0, r1, y, yc0)
    }
}

#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2,fma")]
unsafe fn blocked<M: QMat + ?Sized, const WIDE: bool>(
    m: &M,
    xa: &I8Act,
    c0: usize,
    c1: usize,
    r0: usize,
    r1: usize,
    y: *mut f32,
    yc0: usize,
) {
    let lay = m.i8_layout().expect("no int8 GEMM layout");
    let (n_in, n_out) = (m.n_in(), m.n_out());
    debug_assert!(xa.n_in == n_in && c1 <= xa.t && c0.is_multiple_of(T));
    if c0 >= c1 || r0 >= r1 {
        return;
    }
    let nb = n_in / QBLOCK;
    // A shared activation buffer must include this matrix's offsets.
    if lay.min32 {
        let packed = xa.slot(xa.t / T);
        assert!(if lay.sc16 {
            xa.h.len() == 2 * packed * nb
        } else {
            xa.f.len() == packed * nb
        });
    }
    let (g0, ng) = (c0 / T, (c1 - c0).div_ceil(T));
    let nrg = (r1 - r0).div_ceil(R);
    let np = xa.np;
    let (_, _, l2, kb_max) = tuning();
    let kb = (l2 / (ng * T * np) / 256 * 256).clamp(256, kb_max);
    scratch::TILE.with(|tl| {
        let mut tl = tl.borrow_mut();
        tl.fit(kb.min(n_in));
        let mut acc = std::mem::take(&mut tl.acc);
        acc.clear();
        acc.resize(nrg * ng * R * T, 0.0);
        let start = xa.slot(g0);
        let width = xa.slot(g0 + 1) - start;
        debug_assert!(xa.slot(g0 + ng) == start + ng * width && (width == T || c1 - c0 <= width));
        let bias = (width == T).then_some(if lay.sc16 { 16 } else { 32 });
        let mut k0 = 0;
        while k0 < n_in {
            let kn = (n_in - k0).min(kb);
            for rg in 0..nrg {
                tl.fill::<M, WIDE>(m, r0 + R * rg, r1, k0, kn, bias);
                for g in 0..ng {
                    let pos = (start + g * width) * nb + k0 / QBLOCK * width;
                    let xq = xa.q.as_ptr().add(xa.qo + pos * QBLOCK * np);
                    let xs = xa.s.as_ptr().add(pos * np);
                    // Only kernels with offsets read the corresponding sums.
                    let xf = xa.f.as_ptr().wrapping_add(pos);
                    let xh = xa.h.as_ptr().wrapping_add(2 * pos);
                    let f = acc.as_mut_ptr().add((rg * ng + g) * R * T);
                    if !WIDE {
                        if width == 2 {
                            match (lay.sc16, lay.min32) {
                                (false, false) => avx256::kern_short::<false, false>(&tl, kn, xq, xs, xf, f, np),
                                (false, true) => avx256::kern_short::<false, true>(&tl, kn, xq, xs, xf, f, np),
                                (true, false) => avx256::kern_short::<true, false>(&tl, kn, xq, xs, xh, f, np),
                                (true, true) => avx256::kern_short::<true, true>(&tl, kn, xq, xs, xh, f, np),
                            }
                            continue;
                        }
                        debug_assert_eq!(width, T);
                        let nt = (c1 - c0 - T * g).min(T);
                        macro_rules! avx {
                            ($n:literal) => {
                                match (lay.sc16, lay.min32) {
                                    (false, false) => avx256::kern::<$n, false, false>(&tl, kn, xq, xs, xf, f, np, nt),
                                    (false, true) => avx256::kern::<$n, false, true>(&tl, kn, xq, xs, xf, f, np, nt),
                                    (true, false) => avx256::kern::<$n, true, false>(&tl, kn, xq, xs, xh, f, np, nt),
                                    (true, true) => avx256::kern::<$n, true, true>(&tl, kn, xq, xs, xh, f, np, nt),
                                }
                            };
                        }
                        if np == 1 {
                            avx!(1)
                        } else {
                            avx!(0)
                        }
                        continue;
                    }
                    if width != T {
                        macro_rules! short {
                            ($w:literal) => {
                                match (lay.sc16, lay.min32) {
                                    (false, false) => kern_short::<$w, false, false>(&tl, kn, xq, xs, xf, f, np),
                                    (false, true) => kern_short::<$w, false, true>(&tl, kn, xq, xs, xf, f, np),
                                    (true, false) => kern_short::<$w, true, false>(&tl, kn, xq, xs, xh, f, np),
                                    (true, true) => kern_short::<$w, true, true>(&tl, kn, xq, xs, xh, f, np),
                                }
                            };
                        }
                        match width {
                            2 => short!(2),
                            4 => short!(4),
                            _ => unreachable!(),
                        }
                        continue;
                    }
                    macro_rules! go {
                        ($K:literal, $NP:literal) => {
                            match (lay.sc16, lay.min32) {
                                (false, false) => kern::<$K, false, false, $NP>(&tl, kn, kn / QBLOCK, xq, xs, xf, xh, f),
                                (false, true) => kern::<$K, false, true, $NP>(&tl, kn, kn / QBLOCK, xq, xs, xf, xh, f),
                                (true, false) => kern::<$K, true, false, $NP>(&tl, kn, kn / QBLOCK, xq, xs, xf, xh, f),
                                (true, true) => kern::<$K, true, true, $NP>(&tl, kn, kn / QBLOCK, xq, xs, xf, xh, f),
                            }
                        };
                    }
                    // The common row strides fit in the instructions'
                    // displacement fields, avoiding per-row pointers.
                    macro_rules! planes {
                        ($K:literal) => {
                            match np {
                                1 => go!($K, 1),
                                2 => go!($K, 2),
                                _ => go!($K, 3),
                            }
                        };
                    }
                    match kn {
                        1024 => planes!(1024),
                        512 => planes!(512),
                        _ => planes!(0),
                    }
                }
            }
            k0 += kn;
        }
        if m.i8_row_factor(r0).is_some() {
            for r in r0..r1 {
                let fr = m.i8_row_factor(r).unwrap_or(1.0);
                let (rg, i) = ((r - r0) / R, (r - r0) % R);
                for g in 0..ng {
                    let a = acc.as_mut_ptr().add((rg * ng + g) * R * T + T * i);
                    for k in 0..T {
                        *a.add(k) *= fr;
                    }
                }
            }
        }
        let store = if WIDE { store_rows } else { avx256::store_rows };
        store(&acc, y.add(yc0 * n_out + r0), n_out, r1 - r0, c1 - c0);
        tl.acc = acc;
    });
}

/// Convert the micro-kernel's [row group][token group][8 rows][16 tokens]
/// to contiguous output rows. The scratch tiles include padding on both
/// axes. Only valid cells of the requested output region may be written.
#[target_feature(enable = "avx512f")]
unsafe fn store_rows(acc: &[f32], y: *mut f32, n_out: usize, rows: usize, tokens: usize) {
    let ng = tokens.div_ceil(T);
    let nrg = rows.div_ceil(R);
    debug_assert_eq!(acc.len(), nrg * ng * R * T);
    for g in 0..ng {
        let nt = (tokens - T * g).min(T);
        if nt == 1 {
            // A single token uses one lane per scratch vector.
            let dst = y.add(g * T * n_out);
            for rg in 0..nrg {
                let a = acc.as_ptr().add((rg * ng + g) * R * T);
                for i in 0..(rows - rg * R).min(R) {
                    *dst.add(rg * R + i) = *a.add(i * T);
                }
            }
            continue;
        }
        for rg in (0..nrg).step_by(2) {
            let a = acc.as_ptr().add((rg * ng + g) * R * T);
            // Transpose two groups together. For an unpaired final
            // group, reuse the first eight rows as masked-off padding.
            let b = if rg + 1 < nrg { a.add(ng * R * T) } else { a };
            let mut tile = [_mm512_setzero_ps(); 16];
            for i in 0..R {
                tile[i] = _mm512_loadu_ps(a.add(i * T));
                tile[i + R] = _mm512_loadu_ps(b.add(i * T));
            }
            let nr = (rows - rg * R).min(2 * R);
            let mask = u16::MAX >> (2 * R - nr);
            for (c, &v) in transpose16(tile).iter().take(nt).enumerate() {
                _mm512_mask_storeu_ps(y.add((g * T + c) * n_out + rg * R), mask, v);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ggml::{GgmlType, GgufMatrix, random_blocks};
    use crate::quant::quantize_act;

    const ALL_SUMS: Sums = Sums { full: true, halves: true };

    fn input(t: usize, n_in: usize) -> Vec<f32> {
        (0..t * n_in)
            .map(|i| (((i * 7919) % 2001) as f32 / 1000.0 - 1.0) * if i % 61 == 0 { 9.0 } else { 1.0 })
            .collect()
    }

    /// One to four tokens must have exactly the same bits as those
    /// lanes of a full panel. Cut both row tiles and column blocks.
    #[test]
    fn short_segments_match_full_panel() {
        if !enabled() {
            return;
        }
        let (n_out, t) = (19, 32);
        for (kind, n_in) in [
            (GgmlType::Q4_K, 1536),
            (GgmlType::Q5_K, 2048),
            (GgmlType::Q6_K, 1280),
            (GgmlType::IQ4_XS, 768),
            (GgmlType::IQ2_S, 512),
            (GgmlType::Q2_K, 1536),
            (GgmlType::Q4_1, 96),
            (GgmlType::Q8_0, 544),
        ] {
            let bytes = random_blocks(kind, n_out * n_in / kind.block_size(), &mut 71);
            let m = GgufMatrix::from_bytes(kind, &bytes, n_out, n_in).unwrap();
            let sums = Sums::for_layouts(m.i8_layout().into_iter());
            // A full segment's one-token tail must remain in its full
            // panel. Include an empty segment and a full group after short groups.
            let segs = [(0, 0), (0, 1), (1, 17), (18, 2), (20, 3), (23, 4), (27, 5)];
            let x = input(t, n_in);
            for np in 1..=MAX_PLANES {
                let xa = I8Act::new(&x, t, n_in, np, sums);
                let mut full = vec![0.0; t * n_out];
                unsafe { gemm_rows(&m, &xa, 0, t, 0, n_out, full.as_mut_ptr()) };
                let (packed, base) = I8Act::segments(&x, n_in, &segs, np, sums);
                assert_eq!(base, [0, 0, 16, 48, 64, 80, 96]);
                let slots = if narrow() {
                    assert_eq!(packed.slots, [0, 2, 18, 34, 36, 52, 68, 84]);
                    84
                } else {
                    assert_eq!(packed.slots, [0, 2, 18, 34, 36, 40, 44, 60]);
                    60
                };
                assert_eq!(packed.q.len() - packed.qo, slots * n_in * np);
                assert_eq!(packed.s.len(), slots * (n_in / QBLOCK) * np);
                let mut result = vec![f32::NAN; t * n_out];
                for ((start, count), c0) in segs.into_iter().zip(base) {
                    unsafe { gemm_rows_at(&m, &packed, c0, c0 + count, 3, 18, result.as_mut_ptr(), start) };
                }
                for (i, v) in result.iter().enumerate() {
                    let (c, r) = (i / n_out, i % n_out);
                    if (3..18).contains(&r) {
                        assert_eq!(v.to_bits(), full[i].to_bits(), "{kind} {np} planes ({r},{c})");
                    } else {
                        assert!(v.is_nan());
                    }
                }
            }
        }
    }

    #[test]
    fn stores_leave_other_rows_and_tokens_untouched() {
        let (n_out, r0, yc0) = (41, 3, 7);
        for rows in [1usize, 7, 8, 9, 15, 16, 17, 23, 24, 31, 32, 33] {
            for tokens in [1usize, 3, 7, 8, 9, 11, 16, 17, 24, 32, 35] {
                let ng = tokens.div_ceil(T);
                let mut acc = vec![-1.0; rows.div_ceil(R) * ng * R * T];
                let mut want = vec![-2.0; (yc0 + tokens + 1) * n_out];
                let mut got = want.clone();
                for c in 0..tokens {
                    for r in 0..rows {
                        let src = ((r / R * ng + c / T) * R + r % R) * T + c % T;
                        let dst = (yc0 + c) * n_out + r0 + r;
                        acc[src] = dst as f32;
                        want[dst] = dst as f32;
                    }
                }
                // SAFETY: check the instructions required by each store.
                // Scratch and the unaligned output window cover the job.
                if is_x86_feature_detected!("avx2") {
                    unsafe { avx256::store_rows(&acc, got.as_mut_ptr().add(yc0 * n_out + r0), n_out, rows, tokens) };
                    assert_eq!(got, want, "AVX2 rows={rows}, tokens={tokens}");
                    got.fill(-2.0);
                }
                if is_x86_feature_detected!("avx512f") {
                    unsafe { store_rows(&acc, got.as_mut_ptr().add(yc0 * n_out + r0), n_out, rows, tokens) };
                    assert_eq!(got, want, "AVX-512 rows={rows}, tokens={tokens}");
                }
            }
        }
    }

    #[test]
    fn weight_bias_matches_signed_sums() {
        if !enabled() {
            return;
        }
        fn check<const GROUP: usize>(row: &[i8]) {
            let mut got = vec![i32::MIN; row.len() / GROUP];
            // SAFETY: CPU checked above, each group has one output.
            unsafe {
                if narrow() {
                    avx256::weight_bias::<GROUP>(row, &mut got);
                } else {
                    weight_bias::<GROUP>(row, &mut got);
                }
            }
            for (i, weights) in row.as_chunks::<GROUP>().0.iter().enumerate() {
                let sum: i32 = weights.iter().map(|&q| i32::from(q)).sum();
                assert_eq!(got[i], -128 * sum, "group {GROUP}, row width {}, index {i}", row.len());
            }
        }
        let mut q: Vec<i8> = (0..1024).map(|i| (i * 71 + i / 11) as i8).collect();
        q[32..96].fill(i8::MIN);
        q[160..192].fill(i8::MAX);
        for n in (32..=q.len()).step_by(32) {
            check::<16>(&q[..n]);
            check::<32>(&q[..n]);
        }
    }

    /// The activations are the decode kernels' int8 values and scales.
    #[test]
    fn activations_match_quantize_act() {
        if !enabled() {
            return;
        }
        // (1024 inputs: a group's blocks in several tasks.)
        for (t, n_in) in [(19, 96), (21, 1024)] {
            let mut x = input(t, n_in);
            // Exact halves and a zero block.
            x[..32].copy_from_slice(&std::array::from_fn::<f32, 32, _>(|i| (i as f32 - 16.0) / 2.0));
            x[0] = 127.0;
            x[32..64].fill(0.0);
            let want = quantize_act(&x, t, n_in);
            let got = I8Act::new(&x, t, n_in, 1, ALL_SUMS);
            for c in 0..t {
                for i in 0..n_in {
                    let (b, j, e) = (i / 32, (i % 32) / 4, i % 4);
                    let v = got.q[got.qo + (c / T) * n_in * T + (8 * b + j) * 64 + 4 * (c % T) + e];
                    assert_eq!((v ^ 0x80) as i8, want.q[c * n_in + i], "token {c} input {i}");
                }
                for b in 0..n_in / 32 {
                    assert_eq!(got.s[((c / T) * (n_in / 32) + b) * T + c % T], want.scales[c * (n_in / 32) + b]);
                }
            }
        }
    }

    #[test]
    fn segmented_inputs_keep_only_requested_sums() {
        use crate::kernels::I8Layout;
        if !enabled() {
            return;
        }
        let x = input(31, 128);
        let segs = [(0, 0), (1, 3), (4, 17), (22, 9)];
        let sym = I8Layout { sc16: true, min32: false };
        let full = I8Layout { sc16: false, min32: true };
        let half = I8Layout { sc16: true, min32: true };
        for np in 1..=MAX_PLANES {
            let (want, base) = I8Act::segments(&x, 128, &segs, np, ALL_SUMS);
            for (layouts, f, h) in [
                ([sym, sym], false, false),
                ([full, sym], true, false),
                ([sym, half], false, true),
                ([half, full], true, true),
            ] {
                let sums = Sums::for_layouts(layouts.into_iter());
                let (a, offsets) = I8Act::segments(&x, 128, &segs, np, sums);
                assert_eq!(offsets, base);
                assert_eq!(&a.q[a.qo..], &want.q[want.qo..]);
                assert_eq!(a.s, want.s);
                assert_eq!(&a.f[..], if f { &want.f[..] } else { &[] });
                assert_eq!(&a.h[..], if h { &want.h[..] } else { &[] });
            }
        }
    }

    #[test]
    fn activation_sums_and_padding() {
        if !enabled() {
            return;
        }
        fn sum(mut v: [f32; 16]) -> f32 {
            for stride in [8, 4, 2, 1] {
                for i in 0..stride {
                    v[i] += v[i + stride];
                }
            }
            v[0]
        }
        let x = input(T, 32);
        for np in 1..=MAX_PLANES {
            for tokens in 1..=T {
                let a = I8Act::new(&x[..tokens * 32], tokens, 32, np, ALL_SUMS);
                for c in 0..tokens {
                    let block = &x[c * 32..][..32];
                    let lo = &block[..16];
                    let hi = &block[16..];
                    assert_eq!(a.h[c].to_bits(), sum(lo.try_into().unwrap()).to_bits());
                    assert_eq!(a.h[T + c].to_bits(), sum(hi.try_into().unwrap()).to_bits());
                    let both = std::array::from_fn(|i| lo[i] + hi[i]);
                    assert_eq!(a.f[c].to_bits(), sum(both).to_bits());
                }
                assert!(a.q[..a.qo].iter().all(|&v| v == 0));
                for words in a.q[a.qo..].as_chunks::<{ 4 * T }>().0 {
                    assert!(words[4 * tokens..].iter().all(|&v| v == 0));
                }
                for lane in
                    a.f.as_chunks::<T>()
                        .0
                        .iter()
                        .chain(a.h.as_chunks::<T>().0)
                        .chain(a.s.as_chunks::<T>().0)
                {
                    assert!(lane[tokens..].iter().all(|v| v.to_bits() == 0));
                }
            }
        }
    }

    /// The planes are those of every CPU's int8 GEMM (`kernels::i8_planes_ref`), each with its
    /// scale.
    #[test]
    fn planes_match_the_scalar_form() {
        if !enabled() {
            return;
        }
        let (t, n_in) = (19, 256);
        let mut x = input(t, n_in);
        x[..32].copy_from_slice(&std::array::from_fn::<f32, 32, _>(|i| (i as f32 - 16.0) / 2.0));
        x[32..64].fill(0.0);
        // Unit scale, every possible half-integer, and several
        // neighbors on each side. Include both signs in each block.
        for (k, block) in x[64..].as_chunks_mut::<32>().0.iter_mut().take(127).enumerate() {
            block[0] = 127.0;
            for (j, v) in block[1..].iter_mut().enumerate() {
                let mag = f32::from_bits((k as f32 + 0.5).to_bits() + j as u32 / 2 - 8);
                *v = if j % 2 == 0 { mag } else { -mag };
            }
        }
        let nb = n_in / 32;
        for np in 1..=MAX_PLANES {
            let got = I8Act::new(&x, t, n_in, np, ALL_SUMS);
            assert_eq!(
                (got.q.len() - got.qo, got.s.len(), got.f.len()),
                (32 * n_in * np, 32 * nb * np, 32 * nb)
            );
            for c in 0..t {
                for b in 0..nb {
                    let want = crate::kernels::i8_planes_ref(x[c * n_in + 32 * b..][..32].try_into().unwrap(), np);
                    for (p, (s, q)) in want.iter().enumerate() {
                        for (i, &q) in q.iter().enumerate() {
                            let v = got.q[got.qo + (c / T) * n_in * T * np + ((b * np + p) * 8 + i / 4) * 64 + 4 * (c % T) + i % 4];
                            assert_eq!((v ^ 0x80) as i8, q, "{np} planes: plane {p} token {c} input {}", 32 * b + i);
                        }
                        assert_eq!(got.s[((c / T) * nb + b) * T * np + p * T + c % T], *s, "{np} planes: scale {p}");
                    }
                }
            }
            // The padding tokens of the last group: zeros.
            for c in t..32 {
                for b in 0..nb * np {
                    assert_eq!(got.s[(nb * np + b) * T + c % T], 0.0);
                }
            }
        }
    }

    /// Rebuild a row from signed dot products, scaling each 16- or
    /// 32-column group before the next plane and adding offsets last.
    /// The order here is the prefill kernel's, unlike the decode oracle.
    fn ordered_dot<M: QMat>(m: &M, xa: &I8Act, c: usize, r: usize) -> f32 {
        let lay = m.i8_layout().unwrap();
        let n = m.n_in();
        let mut q = vec![0i8; n];
        let mut s = vec![0f32; n / 16];
        let mut off = vec![0f32; n / 16];
        // SAFETY: a complete row and one scale and offset per 16 inputs.
        unsafe { m.unpack_cols_i8(r, 0, n, q.as_mut_ptr(), s.as_mut_ptr(), off.as_mut_ptr()) }
        let mut sum = 0f32;
        let step = if lay.sc16 { 16 } else { 32 };
        for b in 0..n / 32 {
            let block = c / T * (n / 32) + b;
            for p in 0..xa.np {
                let plane = block * xa.np + p;
                let mut scaled = 0f32;
                for j in (0..32).step_by(step) {
                    let mut dot = 0i32;
                    for k in j..j + step {
                        let idx = xa.qo + ((8 * plane + k / 4) * T + c % T) * 4 + k % 4;
                        dot += i32::from(q[32 * b + k]) * (i32::from(xa.q[idx]) - 128);
                    }
                    scaled = crate::kernels::reference_fma(dot as f32, s[2 * b + j / 16], scaled);
                }
                sum = crate::kernels::reference_fma(scaled, xa.s[plane * T + c % T], sum);
            }
            if lay.min32 && lay.sc16 {
                for j in 0..2 {
                    sum = crate::kernels::reference_fma(off[2 * b + j], xa.h[(2 * block + j) * T + c % T], sum);
                }
            } else if lay.min32 {
                sum = crate::kernels::reference_fma(off[2 * b], xa.f[block * T + c % T], sum);
            }
        }
        sum * m.i8_row_factor(r).unwrap_or(1.0)
    }

    /// Run the 256-bit kernel even on a machine which prefers AVX-512.
    /// Exercise both kinds of scale and both kinds of offset with
    /// partial last tiles on each axis and a split column range.
    #[test]
    fn avx_vnni_matches_wide_panels() {
        if !available() || !is_x86_feature_detected!("avxvnni") {
            return;
        }
        let (n_out, n_in, t) = (13, 1280, 19);
        let x = input(t, n_in);
        for kind in [GgmlType::Q8_0, GgmlType::Q4_K, GgmlType::Q6_K, GgmlType::Q2_K] {
            let bytes = random_blocks(kind, n_out * n_in / kind.block_size(), &mut 37);
            let m = GgufMatrix::from_bytes(kind, &bytes, n_out, n_in).unwrap();
            let sums = Sums::for_layouts(m.i8_layout().into_iter());
            for np in 1..=MAX_PLANES {
                let xa = I8Act::new(&x, t, n_in, np, sums);
                let mut wide = vec![f32::NAN; n_out * t];
                let mut narrow = wide.clone();
                // SAFETY: both instruction sets were checked. Full input
                // panels share their layout and both outputs cover t rows.
                unsafe {
                    blocked::<_, true>(&m, &xa, 0, t, 0, n_out, wide.as_mut_ptr(), 0);
                    blocked::<_, false>(&m, &xa, 0, t, 0, n_out, narrow.as_mut_ptr(), 0);
                }
                for (i, (a, b)) in wide.iter().zip(narrow).enumerate() {
                    assert_eq!(a.to_bits(), b.to_bits(), "{kind} {np} planes output {i}");
                }
            }
        }
    }

    /// The GEMM over row and token counts that leave partial tiles and several column blocks:
    /// with one plane against the one-token decode kernels (same int8 activations; only the f32
    /// summation order differs), with two and three against the dequantized weights times the
    /// f32 activations.
    fn check<M: QMat>(m: &M, name: &str) {
        m.i8_layout().expect("layout");
        let (n_out, n_in, t) = (m.n_out(), m.n_in(), 37);
        let x = input(t, n_in);
        // (Per 32 only: the decode kernels of Q4_K and Q5_K read activations per 256 when they have them.)
        let xa = crate::quant::quantize_act_with(&x, t, n_in, true, false);
        let mut dec = vec![0f32; t * n_out];
        for c in 0..t {
            unsafe { m.rows_t1(&xa, c, dec.as_mut_ptr().add(c * n_out), 0, n_out) };
        }
        let mut w = vec![0f32; n_out * n_in];
        m.dequantize_rows(0, n_out, &mut w);
        let exact: Vec<f32> = (0..t * n_out)
            .map(|i| {
                let (c, r) = (i / n_out, i % n_out);
                (0..n_in).map(|k| w[r * n_in + k] as f64 * x[c * n_in + k] as f64).sum::<f64>() as f32
            })
            .collect();
        for (np, want, tol) in [(1, &dec, 2e-5), (2, &exact, 1e-4), (3, &exact, 3e-6)] {
            let ga = I8Act::new(&x, t, n_in, np, Sums::for_layouts(m.i8_layout().into_iter()));
            let mut got = vec![f32::NAN; t * n_out];
            // Rows 0..8 for tokens 0..16 then 16..37, the other rows in one call.
            unsafe {
                gemm_rows(m, &ga, 0, 16, 0, 8, got.as_mut_ptr());
                gemm_rows(m, &ga, 16, t, 0, 8, got.as_mut_ptr());
                gemm_rows(m, &ga, 0, t, 8, n_out, got.as_mut_ptr());
            }
            for (c, r) in [(0, 0), (16, 7), (t - 1, n_out - 1)] {
                let ordered = ordered_dot(m, &ga, c, r);
                assert_eq!(got[c * n_out + r].to_bits(), ordered.to_bits(), "{name}, {np} planes [{c}, {r}]");
            }
            let scale = want.iter().fold(0f32, |a, v| a.max(v.abs()));
            for (i, (a, b)) in got.iter().zip(want.iter()).enumerate() {
                assert!(
                    (a - b).abs() <= tol * scale,
                    "{name}, {np} planes [{}, {}]: {a} vs {b} (scale {scale})",
                    i / n_out,
                    i % n_out
                );
            }
        }
    }

    #[test]
    fn gguf_matches_decode_kernels() {
        if !enabled() {
            return;
        }
        let (n_out, n_in) = (21, 1536);
        let mut n = 0;
        for kind in GgmlType::ALL {
            let mut seed = 3u64;
            let bytes = random_blocks(kind, n_out * n_in / kind.block_size(), &mut seed);
            let m = GgufMatrix::from_bytes(kind, &bytes, n_out, n_in).unwrap();
            if m.i8_layout().is_some() {
                check(&m, kind.name());
                n += 1;
            }
        }
        assert_eq!(n, 26, "formats");
    }

    #[test]
    fn oxinfer_formats_match_decode_kernels() {
        if !enabled() {
            return;
        }
        let (n_out, n_in) = (13, 1280);
        let w: Vec<f32> = (0..n_out * n_in).map(|i| ((i * 104729) % 1999) as f32 / 999.0 - 1.0).collect();
        check(&crate::quant::quantize_f32(&w, n_out, n_in), "Q8");
        let mut q4 = crate::quant::quantize_q4_f32(&w, n_out, n_in);
        check(&q4, "Q4");
        let group = 64;
        let mut v = crate::quant::PageVec::<u16>::zeroed(n_out * n_in / group);
        for (i, o) in v.iter_mut().enumerate() {
            *o = ((((i * 37) % 11) as f32 * 0.01 - 0.05).to_bits() >> 16) as u16;
        }
        q4.offsets = Some(crate::quant::Offsets { v: v.into(), group });
        check(&q4, "Q4 affine");
    }
}
