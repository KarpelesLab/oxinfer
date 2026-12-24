//! 8-bit KV caches (`kv_cache=q8`, `gpu_kv=q8`): every head row of keys or values (a position's
//! `hd` values of one KV head) as int8 codes with a half-precision scale per block of 32 values,
//! as ggml's `Q8_0` (1.0625 bytes a value against half's 2).
//!
//! **Layout.** A head row is [`row_bytes`] bytes: its `hd` codes, then its `hd / 32` scales
//! (little-endian half bits), then zeros up to a multiple of 8 bytes; a position holds its KV
//! heads' rows one after the other. The host's caches ([`crate::model::LayerCache`]) and the
//! CUDA copies (`cuda_decode.cu`'s `kv_q8_put` and readers) share it, so rows go between them as
//! they are.
//!
//! **Rounding.** A block's scale is `amax / 127` (IEEE division) rounded to the nearest half
//! (clamped to half's finite range); each code is `x / d` (`d` the half scale widened; IEEE
//! division) rounded to nearest even, clamped to +-127; a scale that is not positive (all
//! zeros, a NaN block) gives zero codes. The CUDA kernels round alike (`__fdiv_rn`, `rintf`),
//! so a row quantized by the host from a step's f32 rows holds the device's bits: whichever
//! path writes a row, it is the same. A value reads back as `code * d`, exact in f32 (an 8-bit
//! integer times a half).
//!
//! **CPU attention** ([`attend`]): the f32 attention's arithmetic over the widened rows
//! (`code * d`, exact): every score `kernels::dot`'s bits (8 lanes summed in order), every
//! output the weighted sum of the values in key order from zero (an `axpy` per key's bits), the
//! softmax `kernels::softmax_inplace`'s. So a q8 cache gives the bits `model::attention_ext`
//! gives over an f32 cache holding the widened rows, and the work is split over groups of rows, key chunks and column blocks without
//! changing any of those sums: a row's bits do not depend on the batch it came in, and a
//! verification pass, batched rows and a prompt's tokens give the one-token steps' bits. Keys
//! and values are widened a chunk at a time into L1 and taken there by the f32 kernels (key
//! tiles on AVX-512 and NEON, `kernels::dots`, `kernels::weighted_values_add`); on aarch64 the
//! rows are widened in NEON registers, and the value phase of one-token steps (split over
//! column blocks) adds the codes it widens in registers, 16 columns of 4 rows at a time. (Integer dot
//! products over the codes, VNNI's or `sdot`, would need the queries rounded to 8 bits: other
//! scores than the f32 rows give.)

use crate::pool;

/// Values a scale covers.
pub(crate) const BLOCK: usize = 32;

/// Bytes of a head row of `hd` values: the codes, a half scale per [`BLOCK`], up to a multiple
/// of 8 (64: 72, 128: 136, 256: 272, 512: 544).
pub(crate) const fn row_bytes(hd: usize) -> usize {
    (hd + hd / 16).next_multiple_of(8)
}

/// Whether head rows of `hd` values can be held as q8 (whole blocks of 32).
pub(crate) fn fits(hd: usize) -> bool {
    hd > 0 && hd.is_multiple_of(BLOCK)
}

/// One block's scale (half bits) and codes into `q` (see the module docs).
#[inline(always)]
fn quant_block(x: &[f32], q: &mut [u8]) -> u16 {
    let mut a = x[0].abs();
    for &v in &x[1..] {
        // (`max` ignores a NaN, as the device's `fmaxf`.)
        a = a.max(v.abs());
    }
    // (Not `clamp`, which keeps a NaN: the device's `fminf(fmaxf(..))` takes it to -65504.)
    #[allow(clippy::manual_clamp)]
    let d = half::f16::from_f32((a / 127.0).max(-65504.0).min(65504.0));
    let df = d.to_f32();
    if df > 0.0 {
        for (o, &v) in q.iter_mut().zip(x) {
            #[allow(clippy::manual_clamp)]
            let c = (v / df).round_ties_even().max(-127.0).min(127.0);
            *o = c as i8 as u8;
        }
    } else {
        q.fill(0);
    }
    d.to_bits()
}

/// [`quant_rows`]' loop, with `block` rounding each block.
#[inline(always)]
fn quant_rows_with(dst: &mut [u8], src: &[f32], hd: usize, block: impl Fn(&[f32; BLOCK], &mut [u8; BLOCK]) -> u16) {
    let rb = row_bytes(hd);
    for (o, s) in dst.chunks_exact_mut(rb).zip(src.chunks_exact(hd)) {
        let (codes, rest) = o.split_at_mut(hd);
        for (b, (q, x)) in codes
            .as_chunks_mut::<BLOCK>()
            .0
            .iter_mut()
            .zip(s.as_chunks::<BLOCK>().0)
            .enumerate()
        {
            let d = block(x, q);
            rest[2 * b..2 * b + 2].copy_from_slice(&d.to_le_bytes());
        }
        rest[hd / 16..].fill(0);
    }
}

/// [`quant_block`] with AVX-512 (two registers a block): the same scale and codes, a block
/// with a NaN by [`quant_block`] itself.
///
/// # Safety
/// The CPU has AVX-512F.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx2,fma")]
unsafe fn quant_block_avx512(x: &[f32; BLOCK], q: &mut [u8; BLOCK]) -> u16 {
    use std::arch::x86_64::*;
    // SAFETY: 32 values in, 32 bytes out; AVX-512F per the contract.
    unsafe {
        let (a, b) = (_mm512_loadu_ps(x.as_ptr()), _mm512_loadu_ps(x.as_ptr().add(16)));
        if _mm512_cmp_ps_mask(a, a, _CMP_UNORD_Q) | _mm512_cmp_ps_mask(b, b, _CMP_UNORD_Q) != 0 {
            return quant_block(x, q);
        }
        let m = _mm512_max_ps(_mm512_abs_ps(a), _mm512_abs_ps(b));
        // (No NaN: the largest magnitude, as `quant_block`'s.)
        let amax = _mm512_reduce_max_ps(m);
        let d = half::f16::from_f32((amax / 127.0).min(65504.0));
        let df = d.to_f32();
        if df > 0.0 {
            let (dv, lo, hi) = (_mm512_set1_ps(df), _mm512_set1_ps(-127.0), _mm512_set1_ps(127.0));
            for (i, v) in [a, b].into_iter().enumerate() {
                let r = _mm512_roundscale_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(_mm512_div_ps(v, dv));
                let c = _mm512_cvtps_epi32(_mm512_min_ps(_mm512_max_ps(r, lo), hi));
                _mm_storeu_si128(q.as_mut_ptr().add(16 * i) as *mut __m128i, _mm512_cvtepi32_epi8(c));
            }
        } else {
            q.fill(0);
        }
        d.to_bits()
    }
}

/// [`quant_block`] with AVX2 (four registers a block): the same scale and codes, a block with a
/// NaN by [`quant_block`] itself.
///
/// # Safety
/// The CPU has AVX2.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn quant_block_avx2(x: &[f32; BLOCK], q: &mut [u8; BLOCK]) -> u16 {
    use std::arch::x86_64::*;
    // SAFETY: 32 values in, 32 bytes out; AVX2 per the contract.
    unsafe {
        let v: [__m256; 4] = std::array::from_fn(|i| _mm256_loadu_ps(x.as_ptr().add(8 * i)));
        let nan = v
            .iter()
            .fold(_mm256_setzero_ps(), |n, &v| _mm256_or_ps(n, _mm256_cmp_ps::<_CMP_UNORD_Q>(v, v)));
        if _mm256_movemask_ps(nan) != 0 {
            return quant_block(x, q);
        }
        let sign = _mm256_set1_ps(-0.0);
        let m = v
            .iter()
            .fold(_mm256_setzero_ps(), |m, &v| _mm256_max_ps(m, _mm256_andnot_ps(sign, v)));
        let mut l = [0f32; 8];
        _mm256_storeu_ps(l.as_mut_ptr(), m);
        let amax = l.iter().fold(0f32, |a, &b| if b > a { b } else { a });
        let d = half::f16::from_f32((amax / 127.0).min(65504.0));
        let df = d.to_f32();
        if df > 0.0 {
            let (dv, lo, hi) = (_mm256_set1_ps(df), _mm256_set1_ps(-127.0), _mm256_set1_ps(127.0));
            let c: [__m256i; 4] = std::array::from_fn(|i| {
                let r = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(_mm256_div_ps(v[i], dv));
                _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(r, lo), hi))
            });
            // (The packs interleave the 128-bit lanes: put back in order.)
            let p = _mm256_packs_epi16(_mm256_packs_epi32(c[0], c[1]), _mm256_packs_epi32(c[2], c[3]));
            let p = _mm256_permutevar8x32_epi32(p, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
            _mm256_storeu_si256(q.as_mut_ptr() as *mut __m256i, p);
        } else {
            q.fill(0);
        }
        d.to_bits()
    }
}

/// [`quant_block`] with NEON (eight registers a block): the same scale and codes, a block with a
/// NaN by [`quant_block`] itself.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn quant_block_neon(x: &[f32; BLOCK], q: &mut [u8; BLOCK]) -> u16 {
    use std::arch::aarch64::*;
    // SAFETY: NEON is baseline on aarch64; 32 values in, 32 bytes out.
    unsafe {
        let v: [float32x4_t; 8] = std::array::from_fn(|i| vld1q_f32(x.as_ptr().add(4 * i)));
        // (A NaN is not equal to itself.)
        let ok = v.iter().fold(vdupq_n_u32(!0), |m, &v| vandq_u32(m, vceqq_f32(v, v)));
        if vminvq_u32(ok) == 0 {
            return quant_block(x, q);
        }
        let m = v.iter().fold(vdupq_n_f32(0.0), |m, &v| vmaxq_f32(m, vabsq_f32(v)));
        let amax = vmaxvq_f32(m);
        let d = half::f16::from_f32((amax / 127.0).min(65504.0));
        let df = d.to_f32();
        if df > 0.0 {
            let (dv, lo, hi) = (vdupq_n_f32(df), vdupq_n_f32(-127.0), vdupq_n_f32(127.0));
            let c: [int32x4_t; 8] = std::array::from_fn(|i| vcvtq_s32_f32(vminq_f32(vmaxq_f32(vrndnq_f32(vdivq_f32(v[i], dv)), lo), hi)));
            for h in 0..2 {
                let a = vcombine_s16(vmovn_s32(c[4 * h]), vmovn_s32(c[4 * h + 1]));
                let b = vcombine_s16(vmovn_s32(c[4 * h + 2]), vmovn_s32(c[4 * h + 3]));
                vst1q_s8(q.as_mut_ptr().add(16 * h) as *mut i8, vcombine_s8(vmovn_s16(a), vmovn_s16(b)));
            }
        } else {
            q.fill(0);
        }
        d.to_bits()
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx2,fma")]
fn quant_rows_avx512(dst: &mut [u8], src: &[f32], hd: usize) {
    // SAFETY: AVX-512F (this function's features).
    quant_rows_with(dst, src, hd, |x, q| unsafe { quant_block_avx512(x, q) })
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn quant_rows_avx2(dst: &mut [u8], src: &[f32], hd: usize) {
    // SAFETY: AVX2 (this function's features).
    quant_rows_with(dst, src, hd, |x, q| unsafe { quant_block_avx2(x, q) })
}

/// Head rows of `hd` f32 values (`src`, whole rows) into q8 rows (`dst`, [`row_bytes`] each), in
/// vector code where the CPU has it (a decode step's rows of every layer, 36 x 2 x 1,024 values
/// for Qwen3-8B, took 0.45 ms of a 6.5 ms token on the RTX 5080's host in the scalar loop).
pub(crate) fn quant_rows(dst: &mut [u8], src: &[f32], hd: usize) {
    debug_assert!(fits(hd) && src.len().is_multiple_of(hd) && dst.len() == src.len() / hd * row_bytes(hd));
    #[cfg(target_arch = "x86_64")]
    if crate::kernels::simd::avx512() {
        // SAFETY: AVX-512F, AVX2 and FMA were detected (the kernel set's level 3).
        return unsafe { quant_rows_avx512(dst, src, hd) };
    } else if crate::kernels::simd::avx2() {
        // SAFETY: AVX2 and FMA were detected.
        return unsafe { quant_rows_avx2(dst, src, hd) };
    }
    #[cfg(target_arch = "aarch64")]
    return quant_rows_with(dst, src, hd, quant_block_neon);
    #[cfg(not(target_arch = "aarch64"))]
    quant_rows_with(dst, src, hd, |x, q| quant_block(x, q))
}

/// A q8 head row's scale of block `b`.
#[inline(always)]
fn scale(row: &[u8], hd: usize, b: usize) -> f32 {
    half::f16::from_bits(u16::from_le_bytes([row[hd + 2 * b], row[hd + 2 * b + 1]])).to_f32()
}

/// A q8 head row widened into `out` (`hd` values, exact).
#[inline(always)]
pub(crate) fn dequant_row(row: &[u8], hd: usize, out: &mut [f32]) {
    for (b, (o, q)) in out[..hd]
        .as_chunks_mut::<BLOCK>()
        .0
        .iter_mut()
        .zip(row[..hd].as_chunks::<BLOCK>().0)
        .enumerate()
    {
        let d = scale(row, hd, b);
        for (o, &q) in o.iter_mut().zip(q) {
            *o = (q as i8 as f32) * d;
        }
    }
}

/// Q8 rows widened to f32 (whole head rows of `hd`).
pub(crate) fn dequant_rows(src: &[u8], hd: usize) -> Vec<f32> {
    let rb = row_bytes(hd);
    let mut o = vec![0f32; src.len() / rb * hd];
    for (o, r) in o.chunks_exact_mut(hd).zip(src.chunks_exact(rb)) {
        dequant_row(r, hd, o);
    }
    o
}

/// Head rows of f32 `src` appended to `dst` as q8 rows ([`quant_rows`]), by all threads when
/// there are many.
pub(crate) fn extend(dst: &mut Vec<u8>, src: &[f32], hd: usize) {
    let rb = row_bytes(hd);
    // Head rows a job.
    let chunk = ((1usize << 15) / hd).max(1);
    let rows = src.len() / hd;
    dst.reserve(rows * rb);
    let old = dst.len();
    let d = dst.spare_capacity_mut().as_mut_ptr() as usize;
    let job = |i: usize| {
        let a = i * chunk;
        let n = chunk.min(rows - a);
        // SAFETY: rows `a .. a + n` of the reserved spare capacity, written by this job only.
        let out = unsafe { std::slice::from_raw_parts_mut((d as *mut u8).add(a * rb), n * rb) };
        quant_rows(out, &src[a * hd..(a + n) * hd], hd);
    };
    if rows <= chunk {
        if rows > 0 {
            job(0);
        }
    } else {
        pool::run(rows.div_ceil(chunk), &job);
    }
    // SAFETY: every byte of the extension was written above.
    unsafe { dst.set_len(old + rows * rb) };
}

/// The keys and values of a q8 cache, `[len, n_kv]` head rows of [`row_bytes`] each.
#[derive(Clone, Copy)]
pub(crate) struct View<'a> {
    pub(crate) k: &'a [u8],
    pub(crate) v: &'a [u8],
    pub(crate) n_kv: usize,
    pub(crate) hd: usize,
}

impl<'a> View<'a> {
    #[inline(always)]
    fn at(&self, pos: usize, kvh: usize) -> usize {
        (pos * self.n_kv + kvh) * row_bytes(self.hd)
    }
    #[inline(always)]
    pub(crate) fn k_row(&self, pos: usize, kvh: usize) -> &'a [u8] {
        let o = self.at(pos, kvh);
        &self.k[o..o + row_bytes(self.hd)]
    }
    #[inline(always)]
    pub(crate) fn v_row(&self, pos: usize, kvh: usize) -> &'a [u8] {
        let o = self.at(pos, kvh);
        &self.v[o..o + row_bytes(self.hd)]
    }
}

/// A query row of [`attend`]: its query at `q` (`hd` floats of the queries), its keys `lo ..
/// hi`, its output at `o` (`hd` floats of the outputs).
#[derive(Clone, Copy, Debug)]
pub(crate) struct QRow {
    pub(crate) q: usize,
    pub(crate) o: usize,
    pub(crate) lo: usize,
    pub(crate) hi: usize,
}

/// Rows of [`attend`] (`rows`, a range of its list) over KV head `kvh` of the cache `kv`.
#[derive(Clone)]
pub(crate) struct Group<'a> {
    pub(crate) kv: View<'a>,
    pub(crate) kvh: usize,
    pub(crate) rows: std::ops::Range<usize>,
}

/// Most head dimensions the attention takes.
const MAX_HD: usize = 1024;

#[derive(Clone, Copy)]
struct Ptr(*mut f32);
// SAFETY: tasks write disjoint parts (see each use).
unsafe impl Send for Ptr {}
unsafe impl Sync for Ptr {}
impl Ptr {
    #[inline(always)]
    fn get(self) -> *mut f32 {
        self.0
    }
}

/// Keys (or values) widened at a time: about 32 KiB of f32 rows, which stay in L1 while every
/// row of a task takes them.
fn chunk_keys(hd: usize) -> usize {
    (8192 / hd).max(16)
}

/// The keys (`keys`) or values of positions `j0 .. j1` of KV head `kvh` widened into `out`
/// (`hd` apart, exact).
#[inline(always)]
fn widen_body(kv: &View, keys: bool, kvh: usize, j0: usize, j1: usize, out: &mut [f32]) {
    let hd = kv.hd;
    for (j, o) in (j0..j1).zip(out.chunks_exact_mut(hd)) {
        let row = if keys { kv.k_row(j, kvh) } else { kv.v_row(j, kvh) };
        #[cfg(target_arch = "aarch64")]
        // SAFETY: the row holds `hd` codes and its scales, `o` `hd` values.
        unsafe {
            dequant_row_neon(row, hd, o)
        };
        #[cfg(not(target_arch = "aarch64"))]
        dequant_row(row, hd, o);
    }
}

/// [`dequant_row`] in NEON registers, 16 codes at a time (the same products, exact): the
/// compiler left [`dequant_row`]'s loop scalar on aarch64 (a convert and a multiply per value),
/// and vectorized it or not as the code around it changed.
///
/// # Safety
/// `row` holds a q8 head row of `hd` values, `out` at least `hd` values.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn dequant_row_neon(row: &[u8], hd: usize, out: &mut [f32]) {
    use std::arch::aarch64::*;
    assert!(row.len() >= hd + hd / 16 && out.len() >= hd && hd.is_multiple_of(BLOCK));
    // SAFETY: in bounds (checked).
    unsafe {
        for b in 0..hd / BLOCK {
            let d = scale(row, hd, b);
            for h in 0..2 {
                let c = b * BLOCK + 16 * h;
                let v = vld1q_s8(row.as_ptr().add(c) as *const i8);
                let (l, u) = (vmovl_s8(vget_low_s8(v)), vmovl_high_s8(v));
                let o = out.as_mut_ptr().add(c);
                vst1q_f32(o, vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(l))), d));
                vst1q_f32(o.add(4), vmulq_n_f32(vcvtq_f32_s32(vmovl_high_s16(l)), d));
                vst1q_f32(o.add(8), vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(u))), d));
                vst1q_f32(o.add(12), vmulq_n_f32(vcvtq_f32_s32(vmovl_high_s16(u)), d));
            }
        }
    }
}

/// The outputs of up to `R` rows over column block `cb` (32 columns): `sum_j w_j v_j` from
/// zero in key order, a multiply then an add per key and column (an `axpy` per key's bits).
///
/// # Safety
/// `sc` holds the rows' weights; `out` the rows' outputs, of which no other task writes these
/// columns.
#[inline(always)]
#[cfg_attr(target_arch = "aarch64", allow(dead_code))]
unsafe fn values_body<const R: usize>(g: &Group, rows: &[QRow], soff: &[usize], cb: usize, sc: Ptr, out: Ptr) {
    let hd = g.kv.hd;
    let c0 = cb * BLOCK;
    let lo = rows.iter().map(|r| r.lo).min().unwrap_or(0);
    let hi = rows.iter().map(|r| r.hi).max().unwrap_or(0);
    let mut acc = [[0f32; BLOCK]; R];
    let mut v = [0f32; BLOCK];
    for j in lo..hi {
        let row = g.kv.v_row(j, g.kvh);
        let d = scale(row, hd, cb);
        for (o, &c) in v.iter_mut().zip(&row[c0..c0 + BLOCK]) {
            *o = (c as i8 as f32) * d;
        }
        for i in 0..R {
            let r = rows[i];
            if r.lo <= j && j < r.hi {
                // SAFETY: the row's weights (per the contract).
                let w = unsafe { *sc.get().add(soff[i] + j - r.lo) };
                for (a, &x) in acc[i].iter_mut().zip(&v) {
                    *a += w * x;
                }
            }
        }
    }
    for i in 0..R {
        // SAFETY: per the contract.
        unsafe { std::ptr::copy_nonoverlapping(acc[i].as_ptr(), out.get().add(rows[i].o + c0), BLOCK) };
    }
}

/// [`values_body`] over columns `c0 .. c1` (multiples of 16) in NEON registers: 16 columns of up
/// to `R` rows at a time over a run of [`VALUE_KEYS`] keys, the sums kept in the outputs between
/// runs; each column's sum from zero in key order, a multiply then an add per key (the same bits).
///
/// # Safety
/// As [`values_body`], for these columns.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn values_neon<const R: usize>(g: &Group, rows: &[QRow], soff: &[usize], c0: usize, c1: usize, sc: Ptr, out: Ptr) {
    use std::arch::aarch64::*;
    let hd = g.kv.hd;
    let lo = rows.iter().map(|r| r.lo).min().unwrap_or(0);
    let hi = rows.iter().map(|r| r.hi).max().unwrap_or(0).max(lo);
    let rb = row_bytes(hd);
    let base = g.kv.v.as_ptr();
    assert!(hi * g.kv.n_kv * rb <= g.kv.v.len() && c1 <= hd && c0.is_multiple_of(16) && c1.is_multiple_of(16));
    // SAFETY: the rows' outputs' columns c0 .. c1 are this task's (per the contract); value rows
    // `lo .. hi` are in the cache (checked); weights per the contract.
    unsafe {
        for r in &rows[..R] {
            std::ptr::write_bytes(out.get().add(r.o + c0), 0, c1 - c0);
        }
        for k0 in (lo..hi).step_by(VALUE_KEYS) {
            let k1 = (k0 + VALUE_KEYS).min(hi);
            for c in (c0..c1).step_by(16) {
                let o: [*mut f32; R] = std::array::from_fn(|i| out.get().add(rows[i].o + c));
                let mut acc: [[float32x4_t; 4]; R] = std::array::from_fn(|i| std::array::from_fn(|q| vld1q_f32(o[i].add(4 * q))));
                let w: [*const f32; R] = std::array::from_fn(|i| sc.get().add(soff[i]) as *const f32);
                for j in k0..k1 {
                    let row = base.add((j * g.kv.n_kv + g.kvh) * rb);
                    let sb = row.add(hd + 2 * (c / BLOCK));
                    let d = half::f16::from_bits(u16::from_le_bytes([*sb, *sb.add(1)])).to_f32();
                    let b = vld1q_s8(row.add(c) as *const i8);
                    let (l, h) = (vmovl_s8(vget_low_s8(b)), vmovl_high_s8(b));
                    let v = [
                        vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(l))), d),
                        vmulq_n_f32(vcvtq_f32_s32(vmovl_high_s16(l)), d),
                        vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(h))), d),
                        vmulq_n_f32(vcvtq_f32_s32(vmovl_high_s16(h)), d),
                    ];
                    for i in 0..R {
                        let r = rows[i];
                        if r.lo <= j && j < r.hi {
                            let x = *w[i].add(j - r.lo);
                            for q in 0..4 {
                                acc[i][q] = vaddq_f32(acc[i][q], vmulq_n_f32(v[q], x));
                            }
                        }
                    }
                }
                for i in 0..R {
                    for q in 0..4 {
                        vst1q_f32(o[i].add(4 * q), acc[i][q]);
                    }
                }
            }
        }
    }
}

/// Keys a run of [`values_neon`] takes for each 16 columns before the next 16 (their rows' lines
/// stay in L1 for the next 16: 24 KiB at heads of 128 and 64 columns a task).
#[cfg(target_arch = "aarch64")]
const VALUE_KEYS: usize = 128;

/// [`values_body`] for any number of rows (in chunks of 4).
///
/// # Safety
/// As [`values_body`].
#[inline(always)]
#[cfg_attr(target_arch = "aarch64", allow(dead_code))]
unsafe fn values_rows(g: &Group, rows: &[QRow], soff: &[usize], cb: usize, sc: Ptr, out: Ptr) {
    let mut i = 0;
    while i < rows.len() {
        let n = (rows.len() - i).min(4);
        let (r, s) = (&rows[i..i + n], &soff[i..i + n]);
        // SAFETY: per the contract.
        unsafe {
            match n {
                4 => values_body::<4>(g, r, s, cb, sc, out),
                3 => values_body::<3>(g, r, s, cb, sc, out),
                2 => values_body::<2>(g, r, s, cb, sc, out),
                _ => values_body::<1>(g, r, s, cb, sc, out),
            }
        }
        i += n;
    }
}

/// The loops of the module compiled for each instruction set (the same Rust, so the same bits:
/// no contraction into fused multiply-adds, no reordering).
macro_rules! phases {
    ($values:ident, $widen:ident $(, $feat:literal)?) => {
        $(#[target_feature(enable = $feat)])?
        #[cfg_attr(target_arch = "aarch64", allow(dead_code))]
        unsafe fn $values(g: &Group, rows: &[QRow], soff: &[usize], cb: usize, sc: Ptr, out: Ptr) {
            // SAFETY: per `values_body`.
            unsafe { values_rows(g, rows, soff, cb, sc, out) }
        }
        $(#[target_feature(enable = $feat)])?
        unsafe fn $widen(kv: &View, keys: bool, kvh: usize, j0: usize, j1: usize, out: &mut [f32]) {
            widen_body(kv, keys, kvh, j0, j1, out)
        }
    };
}
phases!(values_plain, widen_plain);
#[cfg(target_arch = "x86_64")]
phases!(values_avx512, widen_avx512, "avx512f,avx512bw,avx2,fma");
#[cfg(target_arch = "x86_64")]
phases!(values_avx2, widen_avx2, "avx2,fma");

/// See [`values_body`]: column blocks `cb0 .. cb1`.
///
/// # Safety
/// As [`values_body`], for these column blocks.
unsafe fn values(g: &Group, rows: &[QRow], soff: &[usize], cb0: usize, cb1: usize, sc: Ptr, out: Ptr) {
    #[cfg(target_arch = "aarch64")]
    {
        let mut i = 0;
        while i < rows.len() {
            let n = (rows.len() - i).min(4);
            let (r, s) = (&rows[i..i + n], &soff[i..i + n]);
            let (c0, c1) = (cb0 * BLOCK, cb1 * BLOCK);
            // SAFETY: per the contract.
            unsafe {
                match n {
                    4 => values_neon::<4>(g, r, s, c0, c1, sc, out),
                    3 => values_neon::<3>(g, r, s, c0, c1, sc, out),
                    2 => values_neon::<2>(g, r, s, c0, c1, sc, out),
                    _ => values_neon::<1>(g, r, s, c0, c1, sc, out),
                }
            }
            i += n;
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    for cb in cb0..cb1 {
        // SAFETY: per the contract.
        unsafe { values_cb(g, rows, soff, cb, sc, out) };
    }
}

/// See [`values_body`].
///
/// # Safety
/// As [`values_body`].
#[cfg_attr(target_arch = "aarch64", allow(dead_code))]
unsafe fn values_cb(g: &Group, rows: &[QRow], soff: &[usize], cb: usize, sc: Ptr, out: Ptr) {
    // SAFETY: the instruction sets were detected; per the contract.
    unsafe {
        #[cfg(target_arch = "x86_64")]
        if crate::kernels::simd::avx512() {
            return values_avx512(g, rows, soff, cb, sc, out);
        } else if crate::kernels::simd::avx2() {
            return values_avx2(g, rows, soff, cb, sc, out);
        }
        values_plain(g, rows, soff, cb, sc, out)
    }
}

/// See [`widen_body`].
fn widen(kv: &View, keys: bool, kvh: usize, j0: usize, j1: usize, out: &mut [f32]) {
    assert!(out.len() >= (j1 - j0) * kv.hd);
    // SAFETY: the instruction sets were detected.
    unsafe {
        #[cfg(target_arch = "x86_64")]
        if crate::kernels::simd::avx512() {
            return widen_avx512(kv, keys, kvh, j0, j1, out);
        } else if crate::kernels::simd::avx2() {
            return widen_avx2(kv, keys, kvh, j0, j1, out);
        }
        widen_plain(kv, keys, kvh, j0, j1, out)
    }
}

/// Whether the scores take key tiles (`attn::score_key_tile`: AVX-512, NEON).
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
fn tiles() -> bool {
    crate::attn::key_tiles::<f32>()
}

/// Rows a call of `attn::score_key_tile` takes at most here.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
const TILE_ROWS: usize = 32;

/// The scores of the rows `rows` (of `q`) against the keys `c0 .. c1` widened in `kw` (`hd`
/// apart): row `i`'s score of key `j` goes to `sc[i] + j - rows[i].lo`, for the keys of the
/// chunk in its range. Every score is `kernels::dot`'s bits: rows that see a whole tile of keys
/// take it through `attn::score_key_tile` (keys transposed into `kt`), the others
/// `kernels::dots`.
///
/// # Safety
/// Each `sc[i]` holds row `i`'s scores of keys `lo .. hi`, no other task writes the entries of
/// these keys; `kt` holds `attn::TILE_KEYS * hd` values.
#[allow(clippy::too_many_arguments)]
unsafe fn score_chunk(q: &[f32], hd: usize, rows: &[QRow], sc: &[Ptr], kw: &[f32], c0: usize, c1: usize, kt: &mut [f32]) {
    let per_row = |r: &QRow, i: usize, a: usize, b: usize| {
        let (j0, j1) = (r.lo.max(a), r.hi.min(b));
        if j0 < j1 {
            // SAFETY: the row's scores of keys j0 .. j1 (per the contract).
            let o = unsafe { std::slice::from_raw_parts_mut(sc[i].get().add(j0 - r.lo), j1 - j0) };
            crate::kernels::dots(&q[r.q..r.q + hd], &kw[(j0 - c0) * hd..], hd, o);
        }
    };
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    if tiles() {
        use crate::attn::TILE_KEYS;
        let (mut qs, mut os) = ([std::ptr::null(); TILE_ROWS], [std::ptr::null_mut(); TILE_ROWS]);
        let mut j = c0;
        while j < c1 {
            let nk = (c1 - j).min(TILE_KEYS);
            if rows.iter().any(|r| r.lo <= j && j + nk <= r.hi) {
                // SAFETY: `key_tiles` holds; the keys are `hd` (a multiple of 32) long.
                unsafe { crate::attn::transpose_key_tile::<f32>(&|k| &kw[(j - c0 + k) * hd..][..hd], nk, hd, kt.as_mut_ptr()) };
            }
            let mut n = 0;
            for (i, r) in rows.iter().enumerate() {
                if r.lo <= j && j + nk <= r.hi {
                    qs[n] = q[r.q..r.q + hd].as_ptr();
                    // SAFETY: the row's scores of keys j .. j + nk.
                    os[n] = unsafe { sc[i].get().add(j - r.lo) };
                    n += 1;
                    if n == TILE_ROWS {
                        // SAFETY: as above.
                        unsafe { crate::attn::score_key_tile(&qs, hd, kt.as_ptr(), nk, &os) };
                        n = 0;
                    }
                } else {
                    per_row(r, i, j, j + nk);
                }
            }
            if n > 0 {
                // SAFETY: as above.
                unsafe { crate::attn::score_key_tile(&qs[..n], hd, kt.as_ptr(), nk, &os[..n]) };
            }
            j += nk;
        }
        return;
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let _ = kt;
    for (i, r) in rows.iter().enumerate() {
        per_row(r, i, c0, c1);
    }
}

thread_local! {
    /// Widened keys or values of a task.
    static WIDE: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
    /// A tile of transposed keys.
    static TILE: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
    /// A group's scores ([`group_blocked`]).
    static GROUP_SC: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
    /// The scores of the last call of the split phases, kept (megabytes at long contexts,
    /// mapped and unmapped at every layer otherwise).
    static SCORES: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// The rows of a group in one task: every key chunk widened once ([`chunk_keys`]) and scored
/// against every row that sees it ([`score_chunk`]), the rows' softmax, then every value chunk
/// widened once and added into every row that sees it in key order
/// (`kernels::weighted_values_add`, the heads of a token side by side): the scores and sums of
/// the f32 attention over the widened rows.
///
/// # Safety
/// The rows' outputs are this task's.
unsafe fn group_blocked(q: &[f32], g: &Group, rows: &[QRow], out: Ptr) {
    let hd = g.kv.hd;
    let blo = rows.iter().map(|r| r.lo).min().unwrap_or(0);
    let bhi = rows.iter().map(|r| r.hi).max().unwrap_or(0).max(blo);
    let width = bhi - blo;
    let kc = chunk_keys(hd);
    WIDE.with(|w| {
        TILE.with(|kt| {
            GROUP_SC.with(|sc| {
                let (mut w, mut kt, mut sc) = (w.borrow_mut(), kt.borrow_mut(), sc.borrow_mut());
                if w.len() < kc * hd {
                    w.resize(kc * hd, 0.0);
                }
                #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
                kt.resize(crate::attn::TILE_KEYS * hd, 0.0);
                if sc.len() < rows.len() * width {
                    sc.resize(rows.len() * width, 0.0);
                }
                let base = sc.as_mut_ptr();
                // Row i's scores at `i * width + lo - blo`.
                let sp: Vec<Ptr> = rows
                    .iter()
                    .enumerate()
                    // SAFETY: inside the row's `width`.
                    .map(|(i, r)| Ptr(unsafe { base.add(i * width + r.lo - blo) }))
                    .collect();
                for c0 in (blo..bhi).step_by(kc) {
                    let c1 = (c0 + kc).min(bhi);
                    widen(&g.kv, true, g.kvh, c0, c1, &mut w);
                    // SAFETY: the rows' scores are this task's.
                    unsafe { score_chunk(q, hd, rows, &sp, &w, c0, c1, &mut kt) };
                }
                let rs: Vec<(*mut f32, usize)> = rows.iter().zip(&sp).map(|(r, p)| (p.get(), r.hi - r.lo)).collect();
                for b in rs.chunks(32) {
                    // SAFETY: disjoint rows of `sc`.
                    unsafe { crate::kernels::softmax_rows(b) };
                }
                // SAFETY: the rows' outputs (per the contract).
                let o_of = |r: &QRow, n: usize| unsafe { std::slice::from_raw_parts_mut(out.get().add(r.o), n * hd) };
                for r in rows {
                    o_of(r, 1).fill(0.0);
                }
                // Runs of rows whose outputs are side by side over the same keys.
                let mut runs: Vec<(usize, usize)> = Vec::new();
                for (i, r) in rows.iter().enumerate() {
                    if let Some((s, n)) = runs.last_mut() {
                        let f = &rows[*s];
                        if f.lo == r.lo && f.hi == r.hi && f.o + *n * hd == r.o && *n < 8 {
                            *n += 1;
                            continue;
                        }
                    }
                    runs.push((i, 1));
                }
                for c0 in (blo..bhi).step_by(kc) {
                    let c1 = (c0 + kc).min(bhi);
                    widen(&g.kv, false, g.kvh, c0, c1, &mut w);
                    for &(s, n) in &runs {
                        let r = rows[s];
                        let (j0, j1) = (r.lo.max(c0), r.hi.min(c1));
                        if j0 >= j1 {
                            continue;
                        }
                        // SAFETY: the run's weights: rows `width` apart.
                        let ws = unsafe { std::slice::from_raw_parts(sp[s].get().add(j0 - r.lo), (n - 1) * width + j1 - j0) };
                        crate::kernels::weighted_values_add(ws, width, j1 - j0, &w[(j0 - c0) * hd..], hd, hd, o_of(&r, n));
                    }
                }
            })
        })
    });
}

/// Keys from which a group's rows take the three phases over all threads (key blocks, rows,
/// column blocks) rather than a task per group: the same bits either way.
const SPLIT_MIN_KEYS: usize = 1024;
/// Keys a task of the score phase.
const KEY_BLOCK: usize = 256;

/// Attention of the query rows `rows` (of `q`) over their groups' q8 caches into `out`: per row
/// the softmax of its scores over keys `lo .. hi` (`crate::kernels::softmax_inplace`) times the
/// values, an empty range giving zeros. Queries are scaled already. Every row's bits are the f32
/// attention's over the widened rows (`kernels::dot`'s scores, `axpy`'s sums in key order),
/// whatever the other rows and groups (see the module docs).
pub(crate) fn attend(q: &[f32], groups: &[Group], rows: &[QRow], out: &mut [f32]) {
    let Some(hd) = groups.first().map(|g| g.kv.hd) else { return };
    assert!(fits(hd) && hd <= MAX_HD, "q8 attention over head rows of {hd}");
    debug_assert!(groups.iter().all(|g| g.kv.hd == hd));
    for r in rows {
        assert!(r.q + hd <= q.len() && r.o + hd <= out.len() && r.lo <= r.hi);
    }
    for g in groups {
        for r in &rows[g.rows.clone()] {
            assert!(r.hi <= g.kv.k.len() / (g.kv.n_kv * row_bytes(hd)) && g.kvh < g.kv.n_kv);
        }
    }
    let op = Ptr(out.as_mut_ptr());
    let span = |g: &Group| {
        let rs = &rows[g.rows.clone()];
        let lo = rs.iter().map(|r| r.lo).min().unwrap_or(0);
        (lo, rs.iter().map(|r| r.hi).max().unwrap_or(0).max(lo))
    };
    let threads = pool::threads();
    let widest = groups.iter().map(|g| span(g).1 - span(g).0).max().unwrap_or(0);
    if groups.len() >= threads || widest < SPLIT_MIN_KEYS {
        // A task per group.
        pool::run(groups.len(), &|gi| {
            let g = &groups[gi];
            // SAFETY: the group's rows' outputs are its own.
            unsafe { group_blocked(q, g, &rows[g.rows.clone()], op) };
        });
        return;
    }
    #[cfg(test)]
    let mut tp = std::time::Instant::now();
    #[cfg(test)]
    let mut lap = |i: usize| {
        let t = std::time::Instant::now();
        PHASE_NS[i].fetch_add(t.duration_since(tp).as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        tp = t;
    };
    // Scores over blocks of keys, weights per row, values per column block and 4 rows.
    let mut soff = Vec::with_capacity(rows.len() + 1);
    soff.push(0usize);
    for r in rows {
        soff.push(soff.last().unwrap() + (r.hi - r.lo));
    }
    let total = soff[rows.len()];
    let mut sc = SCORES.with(|s| std::mem::take(&mut *s.borrow_mut()));
    if sc.len() < total {
        sc.resize(total, 0.0);
    }
    let sp = Ptr(sc.as_mut_ptr());
    let cbs = hd / BLOCK;
    let mut tasks: Vec<(usize, usize, usize)> = Vec::new();
    for (gi, g) in groups.iter().enumerate() {
        let (lo, hi) = span(g);
        for j0 in (lo..hi).step_by(KEY_BLOCK) {
            tasks.push((gi, j0, (j0 + KEY_BLOCK).min(hi)));
        }
    }
    pool::run(tasks.len(), &|i| {
        let (gi, j0, j1) = tasks[i];
        let g = &groups[gi];
        let (rs, so) = (&rows[g.rows.clone()], &soff[g.rows.clone()]);
        // SAFETY: each row's own scores.
        let ptrs: Vec<Ptr> = so.iter().map(|&s| Ptr(unsafe { sp.get().add(s) })).collect();
        let kc = chunk_keys(hd);
        WIDE.with(|w| {
            TILE.with(|kt| {
                let (mut w, mut kt) = (w.borrow_mut(), kt.borrow_mut());
                if w.len() < kc * hd {
                    w.resize(kc * hd, 0.0);
                }
                #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
                kt.resize(crate::attn::TILE_KEYS * hd, 0.0);
                for c0 in (j0..j1).step_by(kc) {
                    let c1 = (c0 + kc).min(j1);
                    widen(&g.kv, true, g.kvh, c0, c1, &mut w);
                    // SAFETY: (row, key) entries of keys j0 .. j1 are this task's.
                    unsafe { score_chunk(q, hd, rs, &ptrs, &w, c0, c1, &mut kt) };
                }
            })
        });
    });
    #[cfg(test)]
    lap(0);
    pool::run(rows.len(), &|i| {
        let n = rows[i].hi - rows[i].lo;
        // SAFETY: row i's own scores.
        crate::kernels::softmax_inplace(unsafe { std::slice::from_raw_parts_mut(sp.get().add(soff[i]), n) });
    });
    #[cfg(test)]
    lap(1);
    // Column blocks a task (NEON): twice as many while that leaves half as many tasks as threads
    // (a one-token step of Qwen3-8B: 2, 16 tasks of 64 columns; 32 tasks of 32 columns decoded
    // 2-3% slower on a DGX Spark, 8 of 128 20% slower).
    #[cfg(target_arch = "aarch64")]
    let vcb = {
        let rchunks: usize = groups.iter().map(|g| g.rows.len().div_ceil(4)).sum();
        let mut v = 1;
        while 2 * v <= cbs && 2 * rchunks * cbs.div_ceil(2 * v) >= threads {
            v *= 2;
        }
        v
    };
    #[cfg(not(target_arch = "aarch64"))]
    let vcb = 1;
    let mut vt: Vec<(usize, usize, usize)> = Vec::new();
    for (gi, g) in groups.iter().enumerate() {
        for cb in (0..cbs).step_by(vcb) {
            for r0 in g.rows.clone().step_by(4) {
                vt.push((gi, cb, r0));
            }
        }
    }
    pool::run(vt.len(), &|i| {
        let (gi, cb, r0) = vt[i];
        let r1 = (r0 + 4).min(groups[gi].rows.end);
        // SAFETY: the rows' columns of blocks cb .. cb + vcb are this task's.
        unsafe { values(&groups[gi], &rows[r0..r1], &soff[r0..r1], cb, (cb + vcb).min(cbs), sp, op) };
    });
    #[cfg(test)]
    lap(2);
    SCORES.with(|s| *s.borrow_mut() = sc);
}

/// Nanoseconds spent in each phase of [`attend`]'s split path (scores, weights, values; tests'
/// benches).
#[cfg(test)]
static PHASE_NS: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// Tokens a group of a prompt's rows (with the query heads of one KV head): the keys widened
/// once for all of them.
pub(crate) const PROMPT_TOKENS: usize = 8;

#[cfg(test)]
mod tests {
    use super::*;

    fn rnd(seed: &mut u64) -> f32 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((*seed >> 40) % 20001) as f32 / 1000.0 - 10.0
    }

    /// Rows round to the nearest code of the half scale of their block's largest magnitude,
    /// and widen back within half a step; zeros, NaNs and huge values give the device's codes.
    #[test]
    fn rounding() {
        let hd = 64;
        let mut seed = 3u64;
        let mut x: Vec<f32> = (0..hd * 3).map(|_| rnd(&mut seed)).collect();
        x[64..96].fill(0.0);
        x[96] = f32::NAN;
        x[128] = 1e30;
        x[129] = -3.0;
        let mut q = vec![0u8; 3 * row_bytes(hd)];
        quant_rows(&mut q, &x, hd);
        assert_eq!(row_bytes(hd), 72);
        let back = dequant_rows(&q, hd);
        for b in 0..2 {
            let blk = &x[32 * b..32 * b + 32];
            let a = blk.iter().fold(0f32, |m, v| m.max(v.abs()));
            let d = half::f16::from_f32(a / 127.0).to_f32();
            for i in 0..32 {
                assert!((back[32 * b + i] - blk[i]).abs() <= d * 0.5 + 1e-6);
            }
        }
        assert!(back[64..96].iter().all(|&v| v == 0.0));
        // The NaN's block: the others' largest sets the scale, the NaN takes -127.
        assert_eq!(q[72 + 32] as i8, -127);
        // 1e30's scale is half's largest; -3 is a code of 0 at that scale.
        assert_eq!(
            half::f16::from_bits(u16::from_le_bytes([q[144 + 64], q[144 + 65]])).to_f32(),
            65504.0
        );
        assert_eq!(q[144] as i8, 127);
        assert_eq!(q[145], 0);
        // Padding is zero.
        assert!(q[64 + 4..72].iter().all(|&b| b == 0));
    }

    /// The vector form of the rounding gives the scalar one's bytes: values over many scales,
    /// halfway values, zeros, subnormals, infinities and NaNs.
    #[test]
    fn vector_rounding_matches_scalar() {
        let hd = 128;
        let mut seed = 9u64;
        let mut x: Vec<f32> = (0..hd * 40)
            .map(|i| rnd(&mut seed) * [1e-3f32, 0.1, 1.0, 30.0, 6e4, 1e7][i / 128 % 6])
            .collect();
        for (i, v) in x[hd..2 * hd].iter_mut().enumerate() {
            *v = (i as f32 - 64.0) * 0.5;
        }
        x[2 * hd..2 * hd + 32].fill(0.0);
        x[3 * hd] = 1e-40;
        x[3 * hd + 33] = f32::INFINITY;
        x[3 * hd + 70] = f32::NAN;
        x[4 * hd + 32..4 * hd + 64].fill(f32::NAN);
        x[5 * hd + 1] = -0.0;
        let n = x.len() / hd * row_bytes(hd);
        let (mut a, mut b) = (vec![0u8; n], vec![1u8; n]);
        quant_rows(&mut a, &x, hd);
        quant_rows_with(&mut b, &x, hd, |x, q| quant_block(x, q));
        assert!(a == b, "the vector rounding differs from the scalar one");
    }

    /// Timing of the rounding (`cargo test --release --lib kv_q8::tests::quant_bench -- --ignored
    /// --nocapture`): a decode step's rows of Qwen3-8B (36 layers, keys and values of 8 heads of
    /// 128) pushed layer by layer into q8 and half caches, and the rounding alone.
    #[test]
    #[ignore]
    fn quant_bench() {
        let (n_kv, hd) = (8usize, 128usize);
        let mut seed = 1u64;
        let row: Vec<f32> = (0..n_kv * hd).map(|_| rnd(&mut seed)).collect();
        for fmt in [crate::model::KvFmt::Q8, crate::model::KvFmt::F16, crate::model::KvFmt::F32] {
            let mut cs: Vec<crate::model::LayerCache> = (0..36).map(|_| crate::model::LayerCache::new_fmt(n_kv, hd, fmt)).collect();
            for c in cs.iter_mut() {
                c.reserve(4096);
            }
            let t0 = std::time::Instant::now();
            for _ in 0..1000 {
                for c in cs.iter_mut() {
                    c.push(&row, &row, 1);
                }
            }
            eprintln!("{fmt:?}: {:.1} us a step", t0.elapsed().as_secs_f64() * 1e3);
        }
        let x: Vec<f32> = (0..1 << 20).map(|_| rnd(&mut seed)).collect();
        let mut q = vec![0u8; x.len() / hd * row_bytes(hd)];
        for (name, f) in [
            ("vector", quant_rows as fn(&mut [u8], &[f32], usize)),
            ("scalar", |d: &mut [u8], s: &[f32], hd: usize| {
                quant_rows_with(d, s, hd, |x, q| quant_block(x, q))
            }),
        ] {
            let t0 = std::time::Instant::now();
            for _ in 0..10 {
                f(&mut q, &x, hd);
            }
            eprintln!(
                "{name}: {:.2} ns a value",
                t0.elapsed().as_secs_f64() * 1e9 / (10.0 * x.len() as f64)
            );
        }
    }

    /// Timing of the attention over q8 and half caches (`cargo test --release --lib
    /// kv_q8::tests::attend_bench -- --ignored --nocapture`): Qwen3-8B's heads (32 on 8 of 128),
    /// a prompt chunk of 512 at the start and the end of 4k and 16k prompts, a verification pass
    /// of 4 and one token after them; median of 5, ms a layer. `OXINFER_ATTN_BENCH=q8` times q8
    /// caches only.
    #[test]
    #[ignore]
    fn attend_bench() {
        use crate::model::{KvFmt, LayerCache, attention_ext};
        let (nh, n_kv, hd) = (32usize, 8usize, 128usize);
        let only = std::env::var("OXINFER_ATTN_BENCH").ok();
        let mut seed = 5u64;
        let n = 16384;
        let k: Vec<f32> = (0..n * n_kv * hd).map(|_| rnd(&mut seed) * 0.3).collect();
        let v: Vec<f32> = (0..n * n_kv * hd).map(|_| rnd(&mut seed)).collect();
        let q: Vec<f32> = (0..512 * nh * hd).map(|_| rnd(&mut seed) * 0.01).collect();
        for fmt in [KvFmt::Q8, KvFmt::F16] {
            if only.as_deref() == Some("q8") && fmt != KvFmt::Q8 {
                continue;
            }
            let mut c = LayerCache::new_fmt(n_kv, hd, fmt);
            c.push(&k, &v, n);
            for (t, end) in [
                (512usize, 512usize),
                (512, 4096),
                (512, 16384),
                (4, 4096),
                (4, 16384),
                (1, 4096),
                (1, 16384),
            ] {
                let mut c = c.clone();
                c.truncate(end);
                let mut out = vec![0f32; t * nh * hd];
                let mut ts: Vec<f64> = (0..5)
                    .map(|_| {
                        let t0 = std::time::Instant::now();
                        attention_ext(&q[..t * nh * hd], &c, nh, t, end - t, None, true, None, &mut out);
                        t0.elapsed().as_secs_f64() * 1e3
                    })
                    .collect();
                ts.sort_by(f64::total_cmp);
                eprintln!("{fmt:?} t {t} ending at {end}: {:.3} ms", ts[2]);
            }
        }
    }

    /// One token's attention over the caches of 36 layers in turn, as a decode step reads them
    /// (cold: 36 layers of q8 rows at 16k are 1.3 GB, of half rows 2.4): `cargo test --release
    /// --lib kv_q8::tests::attend_cold_bench -- --ignored --nocapture`, Qwen3-8B's heads, ms a
    /// layer, median of 7 passes, q8 and half caches alternated pass by pass.
    /// (`OXINFER_ATTN_BENCH_LEN`: the positions, 16,384 by default.)
    #[test]
    #[ignore]
    fn attend_cold_bench() {
        use crate::model::{KvFmt, LayerCache, attention_ext};
        let (nh, n_kv, hd, nl) = (32usize, 8usize, 128usize, 36usize);
        let n: usize = std::env::var("OXINFER_ATTN_BENCH_LEN")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(16384);
        let mut seed = 5u64;
        let k: Vec<f32> = (0..n * n_kv * hd).map(|_| rnd(&mut seed) * 0.3).collect();
        let v: Vec<f32> = (0..n * n_kv * hd).map(|_| rnd(&mut seed)).collect();
        let q: Vec<f32> = (0..nh * hd).map(|_| rnd(&mut seed) * 0.01).collect();
        let fmts = [KvFmt::Q8, KvFmt::F16];
        let layers: Vec<Vec<LayerCache>> = fmts
            .iter()
            .map(|&fmt| {
                let mut c = LayerCache::new_fmt(n_kv, hd, fmt);
                c.push(&k, &v, n);
                (0..nl).map(|_| c.clone()).collect()
            })
            .collect();
        let _decode = crate::pool::decode_scope();
        let mut out = vec![0f32; nh * hd];
        let mut ts = vec![Vec::new(); fmts.len()];
        for p in &PHASE_NS {
            p.store(0, std::sync::atomic::Ordering::Relaxed);
        }
        for _ in 0..7 {
            for (f, ls) in layers.iter().enumerate() {
                let t0 = std::time::Instant::now();
                for c in ls {
                    attention_ext(&q, c, nh, 1, n - 1, None, true, None, &mut out);
                }
                ts[f].push(t0.elapsed().as_secs_f64() * 1e3 / nl as f64);
            }
        }
        for (f, t) in fmts.iter().zip(&mut ts) {
            t.sort_by(f64::total_cmp);
            if matches!(f, KvFmt::Q8) {
                let ph: Vec<f64> = PHASE_NS
                    .iter()
                    .map(|p| p.load(std::sync::atomic::Ordering::Relaxed) as f64 / 1e6 / (7 * nl) as f64)
                    .collect();
                eprintln!(
                    "Q8 phases, ms a layer: scores {:.3}, weights {:.3}, values {:.3}",
                    ph[0], ph[1], ph[2]
                );
            }
            eprintln!(
                "{f:?} 1 token at {n}, {nl} layers: {:.3} ms a layer (min {:.3}, max {:.3})",
                t[3], t[0], t[6]
            );
        }
    }

    /// A reference in f64 over the widened rows.
    fn reference(q: &[f32], kv: &View, kvh: usize, lo: usize, hi: usize) -> Vec<f64> {
        let hd = kv.hd;
        let mut k = vec![0f32; hd];
        let mut s: Vec<f64> = (lo..hi)
            .map(|j| {
                dequant_row(kv.k_row(j, kvh), hd, &mut k);
                q.iter().zip(&k).map(|(&a, &b)| a as f64 * b as f64).sum::<f64>()
            })
            .collect();
        let m = s.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let z: f64 = s
            .iter_mut()
            .map(|x| {
                *x = (*x - m).exp();
                *x
            })
            .sum();
        let mut o = vec![0f64; hd];
        let mut v = vec![0f32; hd];
        for (jj, j) in (lo..hi).enumerate() {
            dequant_row(kv.v_row(j, kvh), hd, &mut v);
            for c in 0..hd {
                o[c] += s[jj] / z * v[c] as f64;
            }
        }
        o
    }

    /// Every row's output is its reference's, and the same bits whether it runs alone, with
    /// other rows in its group, in a task per group or over the three phases.
    #[test]
    fn rows_alone_or_together() {
        for (hd, n_kv, rep, len) in [(64, 2, 4, 300), (128, 8, 4, 2100), (256, 1, 2, 1500), (512, 2, 1, 40)] {
            let mut seed = hd as u64 * 7 + len as u64;
            let rb = row_bytes(hd);
            let kf: Vec<f32> = (0..len * n_kv * hd).map(|_| rnd(&mut seed) * 0.2).collect();
            let vf: Vec<f32> = (0..len * n_kv * hd).map(|_| rnd(&mut seed)).collect();
            let (mut k, mut v) = (vec![0u8; len * n_kv * rb], vec![0u8; len * n_kv * rb]);
            quant_rows(&mut k, &kf, hd);
            quant_rows(&mut v, &vf, hd);
            let kv = View { k: &k, v: &v, n_kv, hd };
            let nh = n_kv * rep;
            let t = 5;
            let qs: Vec<f32> = (0..t * nh * hd).map(|_| rnd(&mut seed) * 0.05).collect();
            // All tokens together: token ti sees len - t + ti + 1 keys.
            let mut rows = Vec::new();
            let mut groups = Vec::new();
            for kvh in 0..n_kv {
                let r0 = rows.len();
                for ti in 0..t {
                    for r in 0..rep {
                        let o = (ti * nh + kvh * rep + r) * hd;
                        rows.push(QRow {
                            q: o,
                            o,
                            lo: if hd == 64 { ti * 7 } else { 0 },
                            hi: len - t + ti + 1,
                        });
                    }
                }
                groups.push(Group {
                    kv,
                    kvh,
                    rows: r0..rows.len(),
                });
            }
            let mut all = vec![f32::NAN; t * nh * hd];
            attend(&qs, &groups, &rows, &mut all);
            // Each row alone.
            for (gi, g) in groups.iter().enumerate() {
                for ri in g.rows.clone() {
                    let r = rows[ri];
                    let mut one = vec![0f32; t * nh * hd];
                    attend(&qs, &[Group { kv, kvh: gi, rows: 0..1 }], &[r], &mut one);
                    let (a, b) = (&all[r.o..r.o + hd], &one[r.o..r.o + hd]);
                    assert!(a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()), "hd {hd} row {ri}");
                    let want = reference(&qs[r.q..r.q + hd], &kv, gi, r.lo, r.hi);
                    for c in 0..hd {
                        assert!(
                            (a[c] as f64 - want[c]).abs() < 2e-5 * (1.0 + want[c].abs()),
                            "{} vs {}",
                            a[c],
                            want[c]
                        );
                    }
                }
            }
        }
    }
}
