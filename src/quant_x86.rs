//! AVX2 and AVX-512F weight and activation quantization. The scalar implementations
//! define the scale, rounding, and choice of the signed maximum for Q4.
#![allow(unsafe_op_in_unsafe_fn)]

use super::{Q4Matrix, QBLOCK, QMatrix, RowOut, WeightInput};
use crate::kernels::simd::{ROUND_BIAS, bias_for_rounding, f16c_to_f32, reduce4};
use std::arch::x86_64::*;

/// One block of 32 inputs, four 256-bit or two 512-bit registers.
trait Block: Copy {
    /// This implementation runs with AVX-512F enabled.
    const WIDE: bool;
    /// Inputs and their absolute maximum. Keep the running maximum
    /// second in vmaxps so NaNs do not change it, as for f32::max.
    unsafe fn load<T: WeightInput>(p: *const T) -> (Self, f32);
    /// Absolute maxima of four consecutive blocks of activations.
    #[inline(always)]
    unsafe fn peaks(p: *const f32) -> __m128 {
        let mut peaks = [0f32; 4];
        for j in 0..4 {
            peaks[j] = Self::load(p.add(j * QBLOCK)).1;
        }
        _mm_loadu_ps(peaks.as_ptr())
    }
    /// For the sign of Q4's maximum, the bits of all tied positions.
    unsafe fn mask(self, peak: f32) -> u32;
    /// Clip, round half away from zero and narrow. A NaN (including
    /// infinity times zero) casts to zero.
    unsafe fn pack(self, inv: f32, lo: f32, hi: f32) -> __m256i;
}
impl Block for [__m256; 4] {
    const WIDE: bool = false;
    #[inline(always)]
    unsafe fn load<T: WeightInput>(p: *const T) -> (Self, f32) {
        let mut v = [_mm256_setzero_ps(); 4];
        let mut m = _mm256_setzero_ps();
        for (j, slot) in v.iter_mut().enumerate() {
            let x = T::load8(p.add(j * 8));
            *slot = x;
            m = _mm256_max_ps(_mm256_andnot_ps(_mm256_set1_ps(-0.0), *slot), m);
        }
        let m = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps::<1>(m));
        let m = _mm_max_ps(m, _mm_movehl_ps(m, m));
        let peak = _mm_cvtss_f32(_mm_max_ss(m, _mm_shuffle_ps::<1>(m, m)));
        (v, peak)
    }
    #[inline(always)]
    unsafe fn mask(self, peak: f32) -> u32 {
        let mut mask = 0u32;
        for (j, a) in self.iter().enumerate() {
            let abs = _mm256_andnot_ps(_mm256_set1_ps(-0.0), *a);
            let eq = _mm256_cmp_ps::<_CMP_EQ_OQ>(abs, _mm256_set1_ps(peak));
            mask |= (_mm256_movemask_ps(eq) as u32) << (8 * j);
        }
        mask
    }
    #[inline(always)]
    unsafe fn pack(self, inv: f32, lo: f32, hi: f32) -> __m256i {
        let sign = _mm256_set1_ps(-0.0);
        let mut r = [_mm256_setzero_si256(); 4];
        for (a, z) in self.into_iter().zip(&mut r) {
            let x = _mm256_mul_ps(a, _mm256_set1_ps(inv));
            let x = _mm256_and_ps(x, _mm256_cmp_ps::<_CMP_ORD_Q>(x, x));
            let x = _mm256_min_ps(_mm256_set1_ps(hi), _mm256_max_ps(x, _mm256_set1_ps(lo)));
            let adj = _mm256_or_ps(_mm256_set1_ps(ROUND_BIAS), _mm256_and_ps(x, sign));
            *z = _mm256_cvttps_epi32(_mm256_add_ps(x, adj));
        }
        let w = _mm256_packs_epi16(_mm256_packs_epi32(r[0], r[1]), _mm256_packs_epi32(r[2], r[3]));
        _mm256_permutevar8x32_epi32(w, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7))
    }
}

/// Load a 32-value block and keep its maxima in 16 lanes so a
/// caller can reduce several independent blocks together.
#[inline(always)]
unsafe fn load_wide<T: WeightInput>(p: *const T) -> ([__m512; 2], __m512) {
    let v = [T::load16(p), T::load16(p.add(16))];
    let mut m = _mm512_setzero_ps();
    for x in v {
        m = _mm512_max_ps(_mm512_abs_ps(x), m);
    }
    (v, m)
}

/// Four blocks share the reduction. Each maximum covers one block,
/// ignoring NaNs in exactly the same way as a single load.
#[inline(always)]
unsafe fn load_four<T: WeightInput>(p: *const T) -> ([[__m512; 2]; 4], __m128) {
    let mut values = [[_mm512_setzero_ps(); 2]; 4];
    let mut maxima = [_mm512_setzero_ps(); 4];
    for j in 0..4 {
        (values[j], maxima[j]) = load_wide(p.add(j * QBLOCK));
    }
    (values, reduce4::<true>(maxima))
}

impl Block for [__m512; 2] {
    const WIDE: bool = true;
    #[inline(always)]
    unsafe fn load<T: WeightInput>(p: *const T) -> (Self, f32) {
        let (v, m) = load_wide(p);
        (v, _mm512_reduce_max_ps(m))
    }
    #[inline(always)]
    unsafe fn peaks(p: *const f32) -> __m128 {
        load_four(p).1
    }
    #[inline(always)]
    unsafe fn mask(self, peak: f32) -> u32 {
        let mut mask = 0u32;
        for (j, a) in self.iter().enumerate() {
            let abs = _mm512_abs_ps(*a);
            let eq = _mm512_cmp_ps_mask::<_CMP_EQ_OQ>(abs, _mm512_set1_ps(peak));
            mask |= (eq as u32) << (16 * j);
        }
        mask
    }
    #[inline(always)]
    unsafe fn pack(self, inv: f32, lo: f32, hi: f32) -> __m256i {
        let mut r = [_mm_setzero_si128(); 2];
        for (a, z) in self.into_iter().zip(&mut r) {
            let x = _mm512_mul_ps(a, _mm512_set1_ps(inv));
            // Remember NaN lanes before clipping and zero them on
            // conversion. In particular, infinity times zero casts to zero.
            let valid = _mm512_cmp_ps_mask::<_CMP_ORD_Q>(x, x);
            let x = _mm512_min_ps(_mm512_set1_ps(hi), _mm512_max_ps(x, _mm512_set1_ps(lo)));
            *z = _mm512_cvtsepi32_epi8(_mm512_maskz_cvttps_epi32(valid, bias_for_rounding(x)));
        }
        _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(r[0]), r[1])
    }
}
#[inline(always)]
unsafe fn half_sums(w: __m256i) -> [i32; 2] {
    let t = _mm256_maddubs_epi16(_mm256_set1_epi8(1), w);
    let t = _mm256_madd_epi16(t, _mm256_set1_epi16(1));
    let t = _mm256_add_epi32(t, _mm256_shuffle_epi32::<0x4e>(t));
    let t = _mm256_add_epi32(t, _mm256_shuffle_epi32::<0xb1>(t));
    [_mm256_cvtsi256_si32(t), _mm256_extract_epi32::<4>(t)]
}

/// Quantize four activation blocks together. Each 128-bit lane holds
/// the sums of the corresponding halves of blocks 0, 1, 2 and 3.
#[inline(always)]
unsafe fn pack_four<B: Block>(p: *const f32, q: *mut i8, inv: &[f32; 4]) -> __m256i {
    let mut partial = [_mm256_setzero_si256(); 4];
    for j in 0..4 {
        let w = B::load(p.add(j * QBLOCK)).0.pack(inv[j], -128.0, 127.0);
        _mm256_storeu_si256(q.add(j * QBLOCK).cast(), w);
        let pairs = _mm256_maddubs_epi16(_mm256_set1_epi8(1), w);
        partial[j] = _mm256_madd_epi16(pairs, _mm256_set1_epi16(1));
    }
    let [a, b, c, d] = partial;
    _mm256_hadd_epi32(_mm256_hadd_epi32(a, b), _mm256_hadd_epi32(c, d))
}

/// Place a block's low and high half sums in neighboring lanes.
#[inline(always)]
unsafe fn interleave_halves(halves: __m256i) -> __m256i {
    _mm256_permutevar8x32_epi32(halves, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7))
}

/// A Q8_K block uses the same signed byte rounding and half-block sums
/// as the per-32 form. Compute its eight integer scales and reciprocals
/// together, preserving both divisions and the scalar ceil and clamp.
#[inline(always)]
unsafe fn block_k<B: Block>(blk: &[f32], q: &mut [i8], s: &mut [i32], bs: &mut [i32]) -> f32 {
    use super::{Q8K_SUB, QK8K};
    assert!(blk.len() == QK8K && q.len() == QK8K && s.len() == 8 && bs.len() == 16);
    let p = blk.as_ptr();
    let mut a32 = [0f32; 8];
    for j in [0, 4] {
        _mm_storeu_ps(a32.as_mut_ptr().add(j), B::peaks(p.add(j * QBLOCK)));
    }
    let amax = a32.iter().fold(0f32, |m, &v| m.max(v));
    let base = if amax > 0.0 { 127.0 * Q8K_SUB / amax } else { 0.0 };
    let den = _mm256_set1_ps(if amax > 0.0 { amax } else { 1.0 });
    let max = _mm256_set1_ps(Q8K_SUB);
    let scaled = _mm256_div_ps(_mm256_mul_ps(_mm256_loadu_ps(a32.as_ptr()), max), den);
    let scale = _mm256_min_ps(max, _mm256_max_ps(_mm256_ceil_ps(scaled), _mm256_set1_ps(1.0)));
    let mut inv = [0f32; 8];
    _mm256_storeu_si256(s.as_mut_ptr().cast(), _mm256_cvttps_epi32(scale));
    _mm256_storeu_ps(inv.as_mut_ptr(), _mm256_div_ps(_mm256_set1_ps(base), scale));
    for (group, inv) in inv.as_chunks::<4>().0.iter().enumerate() {
        let b = group * 4;
        let parts = pack_four::<B>(p.add(b * QBLOCK), q.as_mut_ptr().add(b * QBLOCK), inv);
        let halves = interleave_halves(parts);
        let sc = _mm256_cvtepu32_epi64(_mm_loadu_si128(s.as_ptr().add(b).cast()));
        let twice = _mm256_shuffle_epi32::<0xa0>(sc);
        _mm256_storeu_si256(bs.as_mut_ptr().add(2 * b).cast(), _mm256_mullo_epi32(halves, twice));
    }
    amax / (127.0 * Q8K_SUB)
}

/// # Safety
/// The CPU has AVX2.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn block_k_avx2(blk: &[f32], q: &mut [i8], s: &mut [i32], bs: &mut [i32]) -> f32 {
    block_k::<[__m256; 4]>(blk, q, s, bs)
}

/// # Safety
/// The CPU has AVX2 and AVX-512F.
#[target_feature(enable = "avx2,avx512f")]
pub(super) unsafe fn block_k_avx512(blk: &[f32], q: &mut [i8], s: &mut [i32], bs: &mut [i32]) -> f32 {
    block_k::<[__m512; 2]>(blk, q, s, bs)
}

/// Signed int8 values and, for activations, their two integer sums.
#[inline(always)]
unsafe fn q8_block<B: Block, T: WeightInput, const ACT: bool>(p: *const T, q: *mut i8) -> (f32, [i32; 2]) {
    let (v, peak) = B::load(p);
    let inv = if peak > 0.0 { 127.0 / peak } else { 0.0 };
    let w = v.pack(inv, if ACT { -128.0 } else { -127.0 }, 127.0);
    _mm256_storeu_si256(q.cast(), w);
    let mut sums = [0; 2];
    if ACT {
        sums = half_sums(w);
    }
    (peak, sums)
}

/// # Safety
/// AVX2 and F16C. All slices cover the same whole Q8 blocks.
#[target_feature(enable = "avx2,f16c,fma")]
pub(super) unsafe fn q8<T: WeightInput>(row: &[T], q: &mut [i8], s: &mut [f32]) {
    if crate::kernels::simd::avx512() {
        q8_wide(row, q, s);
    } else {
        q8_row::<[__m256; 4], _>(row, q, s);
    }
}

#[target_feature(enable = "avx2,f16c,fma,avx512f")]
unsafe fn q8_wide<T: WeightInput>(row: &[T], q: &mut [i8], s: &mut [f32]) {
    q8_row::<[__m512; 2], _>(row, q, s);
}

#[inline(always)]
unsafe fn q8_row<B: Block, T: WeightInput>(row: &[T], q: &mut [i8], s: &mut [f32]) {
    debug_assert_eq!(row.len(), s.len() * QBLOCK);
    debug_assert_eq!(q.len(), row.len());
    for (b, d) in s.iter_mut().enumerate() {
        let (peak, _) = q8_block::<B, _, false>(row.as_ptr().add(b * QBLOCK), q.as_mut_ptr().add(b * QBLOCK));
        *d = peak / 127.0;
    }
}

/// # Safety
/// AVX2 and F16C. All slices cover the same whole Q4 blocks.
#[target_feature(enable = "avx2,f16c,fma")]
pub(super) unsafe fn q4<T: WeightInput>(row: &[T], q: &mut [u8], s: &mut [u16]) {
    if crate::kernels::simd::avx512() {
        q4_wide(row, q, s);
    } else {
        q4_row::<[__m256; 4], _>(row, q, s);
    }
}

#[target_feature(enable = "avx2,f16c,fma,avx512f")]
unsafe fn q4_wide<T: WeightInput>(row: &[T], q: &mut [u8], s: &mut [u16]) {
    debug_assert_eq!(row.len(), s.len() * QBLOCK);
    debug_assert_eq!(q.len() * 2, row.len());
    // Four 32-value blocks share the peak reduction, half conversion
    // and reciprocal. Select the signed maximum in input order, just as
    // in q4_row, including ties and all-zero blocks.
    let end = s.len() / 4 * 4;
    for b in (0..end).step_by(4) {
        let (values, m) = load_four(row.as_ptr().add(b * QBLOCK));
        let mut peaks = [0f32; 4];
        _mm_storeu_ps(peaks.as_mut_ptr(), m);
        let mut signed = [0f32; 4];
        for j in 0..4 {
            if peaks[j] != 0.0 {
                let first = values[j].mask(peaks[j]).trailing_zeros() as usize;
                signed[j] = row[(b + j) * QBLOCK + first].f32();
            }
        }
        let h = _mm_cvtps_ph::<0>(_mm_div_ps(_mm_loadu_ps(signed.as_ptr()), _mm_set1_ps(-8.0)));
        _mm_storel_epi64(s.as_mut_ptr().add(b).cast(), h);
        let scale = _mm_cvtph_ps(h);
        let nonzero = _mm_cmpneq_ps(scale, _mm_setzero_ps());
        let one = _mm_set1_ps(1.0);
        let reciprocal = _mm_div_ps(one, _mm_blendv_ps(one, scale, nonzero));
        let mut inv = [0f32; 4];
        _mm_storeu_ps(inv.as_mut_ptr(), _mm_and_ps(nonzero, reciprocal));
        for j in 0..4 {
            store_q4(values[j], inv[j], q.as_mut_ptr().add((b + j) * 16));
        }
    }
    q4_row::<[__m512; 2], _>(&row[end * QBLOCK..], &mut q[end * 16..], &mut s[end..]);
}

#[inline(always)]
unsafe fn store_q4<B: Block>(v: B, inv: f32, dst: *mut u8) {
    let w = _mm256_add_epi8(v.pack(inv, -8.0, 7.0), _mm256_set1_epi8(8));
    let lo = _mm256_castsi256_si128(w);
    let hi = _mm256_extracti128_si256::<1>(w);
    _mm_storeu_si128(dst.cast(), _mm_or_si128(lo, _mm_slli_epi16::<4>(hi)));
}

#[inline(always)]
unsafe fn q4_row<B: Block, T: WeightInput>(row: &[T], q: &mut [u8], s: &mut [u16]) {
    debug_assert_eq!(row.len(), s.len() * QBLOCK);
    debug_assert_eq!(q.len() * 2, row.len());
    for (b, d) in s.iter_mut().enumerate() {
        let p = row.as_ptr().add(b * QBLOCK);
        let (v, peak) = B::load(p);
        // For equal magnitudes the first element chooses the sign.
        // An all-zero block leaves the initial +0 unchanged.
        let mask = v.mask(peak);
        let vmax = if peak == 0.0 {
            0.0
        } else {
            row[b * QBLOCK + mask.trailing_zeros() as usize].f32()
        };
        let h = _mm_cvtps_ph::<0>(_mm_set_ss(vmax / -8.0));
        *d = _mm_cvtsi128_si32(h) as u16;
        let scale = _mm_cvtss_f32(_mm_cvtph_ps(h));
        let inv = if scale != 0.0 { 1.0 / scale } else { 0.0 };
        store_q4(v, inv, q.as_mut_ptr().add(b * 16));
    }
}

/// # Safety
/// AVX2. Both slices cover one activation block.
#[target_feature(enable = "avx2,f16c,fma")]
pub(super) unsafe fn activation(x: &[f32], q: &mut [i8]) -> (f32, [i32; 2]) {
    debug_assert_eq!(x.len(), QBLOCK);
    debug_assert_eq!(q.len(), QBLOCK);
    q8_block::<[__m256; 4], _, true>(x.as_ptr(), q.as_mut_ptr())
}

/// # Safety
/// AVX2. All output slices cover the same complete blocks as the input.
#[target_feature(enable = "avx2,f16c,fma")]
pub(super) unsafe fn quantize_row(row: &[f32], o: RowOut) {
    if crate::kernels::simd::avx512() {
        activations_wide(row, o);
    } else {
        activations::<[__m256; 4]>(row, o);
    }
}

#[target_feature(enable = "avx2,f16c,fma,avx512f")]
unsafe fn activations_wide(row: &[f32], o: RowOut) {
    activations::<[__m512; 2]>(row, o);
}

#[inline(always)]
unsafe fn activations<B: Block>(row: &[f32], o: RowOut) {
    debug_assert_eq!(row.len(), o.scales.len() * QBLOCK);
    debug_assert_eq!(row.len(), o.q.len());
    debug_assert_eq!(o.sums.len(), o.scales.len());
    debug_assert_eq!(o.neg8.len(), o.scales.len());
    debug_assert_eq!(o.neg32h.len(), 2 * o.scales.len());
    debug_assert_eq!(o.fsums.len(), o.scales.len());
    debug_assert_eq!(o.hsums.len(), 2 * o.scales.len());
    // Four independent scales and both integer half sums in registers.
    // Keep zero blocks at a zero reciprocal even when the row is mixed.
    let end = row.len() / QBLOCK / 4 * 4;
    for b in (0..end).step_by(4) {
        let p = row.as_ptr().add(b * QBLOCK);
        let peaks = B::peaks(p);
        let limit = _mm_set1_ps(127.0);
        _mm_storeu_ps(o.scales.as_mut_ptr().add(b), _mm_div_ps(peaks, limit));
        let valid = _mm_cmpgt_ps(peaks, _mm_setzero_ps());
        let den = _mm_blendv_ps(_mm_set1_ps(1.0), peaks, valid);
        let mut inv = [0f32; 4];
        _mm_storeu_ps(inv.as_mut_ptr(), _mm_and_ps(valid, _mm_div_ps(limit, den)));
        let parts = pack_four::<B>(p, o.q.as_mut_ptr().add(b * QBLOCK), &inv);
        let sums = _mm_add_epi32(_mm256_castsi256_si128(parts), _mm256_extracti128_si256::<1>(parts));
        let neg8 = _mm_slli_epi32::<3>(_mm_sub_epi32(_mm_setzero_si128(), sums));
        let neg32 = _mm256_slli_epi32::<5>(_mm256_sub_epi32(_mm256_setzero_si256(), interleave_halves(parts)));
        _mm_storeu_si128(o.sums.as_mut_ptr().add(b).cast(), sums);
        _mm_storeu_si128(o.neg8.as_mut_ptr().add(b).cast(), neg8);
        _mm256_storeu_si256(o.neg32h.as_mut_ptr().add(2 * b).cast(), neg32);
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
    for b in end..nb {
        let (amax, [s0, s1]) = q8_block::<B, _, true>(row.as_ptr().add(b * QBLOCK), q.as_mut_ptr().add(b * QBLOCK));
        scales[b] = amax / 127.0;
        sums[b] = s0 + s1;
        neg8[b] = -8 * (s0 + s1);
        neg32h[2 * b] = -32 * s0;
        neg32h[2 * b + 1] = -32 * s1;
    }

    // Each block needs three exact left-to-right sums, two halves
    // and the whole. Run one independent block per lane.
    let mut b0 = 0;
    if B::WIDE {
        // Each lane follows one block through both halves, in order.
        // Keep a separate chain for the second half's own sum.
        while b0 + 16 <= nb {
            let p = row.as_ptr().add(b0 * QBLOCK);
            let mut h0 = _mm512_set1_ps(-0.0);
            let mut h1 = h0;
            for v in transpose_wide(p) {
                h0 = _mm512_add_ps(h0, v);
            }
            let mut f = h0;
            for v in transpose_wide(p.add(16)) {
                h1 = _mm512_add_ps(h1, v);
                f = _mm512_add_ps(f, v);
            }
            _mm512_storeu_ps(fsums.as_mut_ptr().add(b0), f);
            let ix = _mm512_setr_epi32(0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23);
            let iy = _mm512_add_epi32(ix, _mm512_set1_epi32(8));
            _mm512_storeu_ps(hsums.as_mut_ptr().add(2 * b0), _mm512_permutex2var_ps(h0, ix, h1));
            _mm512_storeu_ps(hsums.as_mut_ptr().add(2 * b0 + 16), _mm512_permutex2var_ps(h0, iy, h1));
            b0 += 16;
        }
    }
    while b0 + 8 <= nb {
        let p = row.as_ptr().add(b0 * QBLOCK);
        let mut h0 = _mm256_set1_ps(-0.0);
        let mut h1 = h0;
        for i in [0, 8] {
            for v in transpose(p.add(i)) {
                h0 = _mm256_add_ps(h0, v);
            }
        }
        // Continue the chain from h0 for the full sum.
        let mut f = h0;
        for i in [16, 24] {
            for v in transpose(p.add(i)) {
                h1 = _mm256_add_ps(h1, v);
                f = _mm256_add_ps(f, v);
            }
        }
        _mm256_storeu_ps(fsums.as_mut_ptr().add(b0), f);
        let lo = _mm256_unpacklo_ps(h0, h1);
        let hi = _mm256_unpackhi_ps(h0, h1);
        _mm256_storeu_ps(hsums.as_mut_ptr().add(2 * b0), _mm256_permute2f128_ps::<0x20>(lo, hi));
        _mm256_storeu_ps(hsums.as_mut_ptr().add(2 * b0 + 8), _mm256_permute2f128_ps::<0x31>(lo, hi));
        b0 += 8;
    }
    for b in b0..nb {
        let blk = &row[b * QBLOCK..(b + 1) * QBLOCK];
        let (h0, h1): (f32, f32) = (blk[..16].iter().sum(), blk[16..].iter().sum());
        hsums[2 * b] = h0;
        hsums[2 * b + 1] = h1;
        fsums[b] = blk.iter().sum();
    }
}

/// The columns of a 16 x 16 tile with row stride QBLOCK.
#[inline(always)]
unsafe fn transpose_wide(p: *const f32) -> [__m512; 16] {
    crate::kernels::simd::transpose16(std::array::from_fn(|i| _mm512_loadu_ps(p.add(i * QBLOCK))))
}

/// The eight columns of an 8 x 8 tile with row stride QBLOCK.
#[inline(always)]
unsafe fn transpose(p: *const f32) -> [__m256; 8] {
    crate::kernels::simd::transpose8(std::array::from_fn(|i| _mm256_loadu_ps(p.add(i * QBLOCK))))
}

/// Move the low and high nibbles of each input byte into neighboring
/// output bytes, with the second half of each block in the high bits.
///
/// # Safety
/// AVX2. Source and destination have equal lengths in whole blocks.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn repack(src: &[u8], dst: &mut [u8]) {
    debug_assert_eq!(src.len(), dst.len());
    let mask = _mm256_set1_epi8(15);
    let (a, ar) = src.as_chunks::<32>();
    let (b, br) = dst.as_chunks_mut::<32>();
    for (p, q) in a.iter().zip(b) {
        let lo = _mm256_loadu_si256(p.as_ptr().cast());
        let hi = _mm256_srli_si256::<8>(lo);
        let even = _mm256_or_si256(_mm256_and_si256(lo, mask), _mm256_andnot_si256(mask, _mm256_slli_epi16::<4>(hi)));
        let odd = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16::<4>(lo), mask), _mm256_andnot_si256(mask, hi));
        _mm256_storeu_si256(q.as_mut_ptr().cast(), _mm256_unpacklo_epi8(even, odd));
    }
    super::repack(ar, br);
}

/// Round to nearest, ties to even. Keep the high bits of a NaN and
/// set its quiet bit as half::bf16 does.
#[inline(always)]
unsafe fn bf16x8(v: __m256) -> __m128i {
    let bits = _mm256_castps_si256(v);
    let odd = _mm256_and_si256(_mm256_srli_epi32::<16>(bits), _mm256_set1_epi32(1));
    let rounded = _mm256_add_epi32(bits, _mm256_add_epi32(odd, _mm256_set1_epi32(0x7fff)));
    let quiet = _mm256_or_si256(bits, _mm256_set1_epi32(0x400000));
    let nan = _mm256_castps_si256(_mm256_cmp_ps::<_CMP_UNORD_Q>(v, v));
    let upper = _mm256_srli_epi32::<16>(_mm256_blendv_epi8(rounded, quiet, nan));
    _mm_packus_epi32(_mm256_castsi256_si128(upper), _mm256_extracti128_si256::<1>(upper))
}

/// # Safety
/// AVX2 and F16C. Inputs and offsets cover the same groups. Output
/// scales hold `repeat` copies of each scale.
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn affine_scales<const MLX: bool>(
    s: &[u16],
    b: &[u16],
    half: [bool; 2],
    scales: &mut [u16],
    offsets: &mut [u16],
    repeat: usize,
) {
    debug_assert_eq!(s.len(), b.len());
    debug_assert_eq!(s.len(), offsets.len());
    debug_assert_eq!(scales.len(), s.len() * repeat);
    let mut i = 0;
    if matches!(repeat, 1 | 2 | 4) {
        let eight = _mm256_set1_ps(8.0);
        while i + 8 <= s.len() {
            let a = _mm_loadu_si128(s.as_ptr().add(i).cast());
            let bias = _mm_loadu_si128(b.as_ptr().add(i).cast());
            let (d, o) = if MLX {
                let scale = if half[0] {
                    _mm256_cvtph_ps(a)
                } else {
                    _mm256_castsi256_ps(_mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(a)))
                };
                let b = if half[1] {
                    _mm256_cvtph_ps(bias)
                } else {
                    _mm256_castsi256_ps(_mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(bias)))
                };
                let d = if half[0] { a } else { _mm256_cvtps_ph::<0>(scale) };
                (d, _mm256_add_ps(b, _mm256_mul_ps(eight, scale)))
            } else {
                (a, _mm256_mul_ps(_mm256_add_ps(eight, _mm256_cvtph_ps(bias)), _mm256_cvtph_ps(a)))
            };
            _mm_storeu_si128(offsets.as_mut_ptr().add(i).cast(), bf16x8(o));
            let p = scales.as_mut_ptr().add(i * repeat).cast();
            if repeat == 1 {
                _mm_storeu_si128(p, d);
            } else {
                let lo = _mm_unpacklo_epi16(d, d);
                let hi = _mm_unpackhi_epi16(d, d);
                if repeat == 2 {
                    _mm_storeu_si128(p, lo);
                    _mm_storeu_si128(p.add(1), hi);
                } else {
                    _mm_storeu_si128(p, _mm_unpacklo_epi32(lo, lo));
                    _mm_storeu_si128(p.add(1), _mm_unpackhi_epi32(lo, lo));
                    _mm_storeu_si128(p.add(2), _mm_unpacklo_epi32(hi, hi));
                    _mm_storeu_si128(p.add(3), _mm_unpackhi_epi32(hi, hi));
                }
            }
            i += 8;
        }
    }
    super::affine_scales::<MLX>(&s[i..], &b[i..], half, &mut scales[i * repeat..], &mut offsets[i..], repeat);
}

/// Dense byte and nibble tables with BF16 affine pairs. Each iteration
/// emits a whole vector without reading beyond the group.
///
/// # Safety
/// AVX2. Each group has a multiple of 16 codes at 4 or 8 bits.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn mlx_lookup([w, scales, biases]: [&[u8]; 3], group: usize, bits: usize, r: usize, out: &mut [f32]) {
    let n = out.len();
    let bytes = group * bits / 8;
    let base = r * (n / group);
    let scale = |d: &[u8], g: usize| crate::kernels::bf16_to_f32(u16::from_le_bytes([d[g * 2], d[g * 2 + 1]]));
    for (i, dst) in out.chunks_exact_mut(group).enumerate() {
        let g = base + i;
        let s = _mm256_set1_ps(scale(scales, g));
        let b = _mm256_set1_ps(scale(biases, g));
        let codes = &w[g * bytes..(g + 1) * bytes];
        if bits == 8 {
            for (o, v) in dst.as_chunks_mut::<8>().0.iter_mut().zip(codes.as_chunks::<8>().0) {
                let q = _mm_loadl_epi64(v.as_ptr().cast());
                let x = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(q));
                _mm256_storeu_ps(o.as_mut_ptr(), _mm256_add_ps(_mm256_mul_ps(x, s), b));
            }
        } else {
            for (o, v) in dst.as_chunks_mut::<16>().0.iter_mut().zip(codes.as_chunks::<8>().0) {
                let q = _mm_loadl_epi64(v.as_ptr().cast());
                let z = _mm_and_si128(_mm_unpacklo_epi8(q, _mm_srli_epi16::<4>(q)), _mm_set1_epi8(15));
                for (j, c) in [(0, z), (8, _mm_srli_si128::<8>(z))] {
                    let x = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(c));
                    _mm256_storeu_ps(o.as_mut_ptr().add(j), _mm256_add_ps(_mm256_mul_ps(x, s), b));
                }
            }
        }
    }
}

/// # Safety
/// AVX2. Input and output bounds are checked by q8_rows.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn dequant_q8(m: &QMatrix, r0: usize, r1: usize, k0: usize, k1: usize, out: &mut [f32]) {
    super::q8_rows(m, r0, r1, k0, k1, out);
}

/// Dispatch once per tile so the common affine group sizes need no
/// integer division in the loop over blocks.
#[inline(always)]
fn q4_tiles(
    m: &Q4Matrix,
    r0: usize,
    r1: usize,
    k0: usize,
    k1: usize,
    out: &mut [f32],
    expand: impl FnMut(&[u8; 16], u16, f32, &mut [f32; QBLOCK]),
) {
    match m.offsets.as_ref().map(|o| o.group) {
        Some(32) => super::q4_rows::<32>(m, r0, r1, k0, k1, out, expand),
        Some(64) => super::q4_rows::<64>(m, r0, r1, k0, k1, out, expand),
        Some(128) => super::q4_rows::<128>(m, r0, r1, k0, k1, out, expand),
        _ => super::q4_rows::<0>(m, r0, r1, k0, k1, out, expand),
    }
}

/// # Safety
/// AVX2 and F16C. Each callback sees a full 32-weight block.
#[target_feature(enable = "avx2,f16c")]
pub(super) unsafe fn dequant_q4(m: &Q4Matrix, r0: usize, r1: usize, k0: usize, k1: usize, out: &mut [f32]) {
    if crate::kernels::simd::avx512() {
        return expand_q4_wide(m, r0, r1, k0, k1, out);
    }
    q4_tiles(m, r0, r1, k0, k1, out, |q, d, bias, y| {
        let scale = _mm256_set1_ps(f16c_to_f32(d));
        let bias = _mm256_set1_ps(bias);
        for i in [0, 8] {
            let v = _mm256_cvtepu8_epi32(_mm_loadl_epi64(q.as_ptr().add(i).cast()));
            let lo = _mm256_and_si256(v, _mm256_set1_epi32(15));
            let hi = _mm256_srli_epi32::<4>(v);
            for (j, x) in [(0, lo), (16, hi)] {
                let c = _mm256_cvtepi32_ps(_mm256_sub_epi32(x, _mm256_set1_epi32(8)));
                _mm256_storeu_ps(y.as_mut_ptr().add(i + j), _mm256_add_ps(_mm256_mul_ps(c, scale), bias));
            }
        }
    });
}

#[target_feature(enable = "avx512f,avx2,f16c")]
unsafe fn expand_q4_wide(m: &Q4Matrix, r0: usize, r1: usize, k0: usize, k1: usize, out: &mut [f32]) {
    q4_tiles(m, r0, r1, k0, k1, out, |q, d, bias, y| {
        let scale = _mm512_set1_ps(f16c_to_f32(d));
        let bias = _mm512_set1_ps(bias);
        let v = _mm512_cvtepu8_epi32(_mm_loadu_si128(q.as_ptr().cast()));
        // Only the low four bits select a lane. This gives the exact
        // signed code as f32 without a mask, subtraction or conversion.
        let levels = _mm512_setr_ps(-8., -7., -6., -5., -4., -3., -2., -1., 0., 1., 2., 3., 4., 5., 6., 7.);
        for (j, x) in [(0, v), (16, _mm512_srli_epi32::<4>(v))] {
            let c = _mm512_permutexvar_ps(x, levels);
            _mm512_storeu_ps(y.as_mut_ptr().add(j), _mm512_add_ps(_mm512_mul_ps(c, scale), bias));
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::{quantize_q4_row, quantize_q8_row};

    fn compare<T: WeightInput>(w: &[T]) {
        let n = w.len();
        let mut q = vec![0i8; n];
        let mut s = vec![0f32; n / QBLOCK];
        let mut v = vec![0i8; n];
        let mut d = vec![0f32; n / QBLOCK];
        quantize_q8_row(w, &mut q, &mut s);
        // SAFETY: AVX2, FMA and F16C checked, one row with complete blocks.
        unsafe { q8(w, &mut v, &mut d) };
        assert_eq!(q, v);
        assert!(s.iter().zip(d).all(|(&a, b)| a.to_bits() == b.to_bits()));

        let mut q = vec![0u8; n / 2];
        let mut s = vec![0u16; n / QBLOCK];
        let mut v = vec![0u8; n / 2];
        let mut d = vec![0u16; n / QBLOCK];
        quantize_q4_row(w, &mut q, &mut s);
        // SAFETY: as above, with Q4 outputs.
        unsafe { q4(w, &mut v, &mut d) };
        assert_eq!(q, v);
        assert_eq!(s, d);
    }

    #[test]
    fn activation_groups_and_tails_match_scalar() {
        if !crate::kernels::simd::avx2() {
            return;
        }
        // Two full 16-block groups plus every narrower remainder.
        for n in 1..=39 {
            let x: Vec<f32> = (0..n * QBLOCK)
                .map(|i| match i / QBLOCK % 7 {
                    1 => -0.0,
                    2 => f32::from_bits(1 + i as u32),
                    _ => ((i * 137 % 201) as f32 - 100.0) / 9.0,
                })
                .collect();
            let xa = crate::quant::quantize_act_with(&x, 1, x.len(), true, false);
            for (b, blk) in x.as_chunks::<QBLOCK>().0.iter().enumerate() {
                let peak = blk.iter().fold(0f32, |m, v| m.max(v.abs()));
                let inv = if peak > 0.0 { 127.0 / peak } else { 0.0 };
                let q = blk.map(|v| crate::quant::round_quant(v * inv) as i8);
                let sum = q.iter().map(|&x| x as i32).sum::<i32>();
                assert_eq!(&xa.q[b * QBLOCK..][..QBLOCK], &q);
                assert_eq!(xa.scales[b].to_bits(), (peak / 127.0).to_bits());
                assert_eq!(xa.sums[b], sum);
                assert_eq!(xa.neg8[b], -8 * sum);
                assert_eq!(xa.fsums[b].to_bits(), blk.iter().sum::<f32>().to_bits());
                for h in 0..2 {
                    let range = 16 * h..16 * (h + 1);
                    let half = q[range.clone()].iter().map(|&x| x as i32).sum::<i32>();
                    assert_eq!(xa.neg32h[2 * b + h], -32 * half);
                    assert_eq!(xa.hsums[2 * b + h].to_bits(), blk[range].iter().sum::<f32>().to_bits());
                }
            }
        }
    }

    #[test]
    fn quantization_preserves_half_integer_boundaries() {
        // Unit scale makes every input the argument to f32::round.
        let mut w = Vec::new();
        for k in 0..127 {
            let mut blk = [127.0f32; QBLOCK];
            for (j, x) in blk[1..].iter_mut().enumerate() {
                let v = f32::from_bits((k as f32 + 0.5).to_bits() + (j / 2) as u32 - 8);
                *x = if j % 2 == 0 { v } else { -v };
                assert_eq!((*x + ROUND_BIAS.copysign(*x)).trunc(), crate::quant::round_quant(*x));
            }
            w.extend(blk);
        }
        if crate::kernels::simd::avx2() {
            compare(&w);
        }
    }

    #[test]
    fn quantization_matches_scalar_bit_for_bit() {
        if !crate::kernels::simd::avx2() {
            return;
        }
        let mut seed = 123u64;
        let mut next = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 32) as u32
        };
        let mut w = vec![0f32; QBLOCK * 256];
        for (i, row) in w.as_chunks_mut::<QBLOCK>().0.iter_mut().enumerate() {
            for (j, v) in row.iter_mut().enumerate() {
                *v = match i {
                    0 => -0.0,
                    1 => {
                        if j == 0 {
                            127.0
                        } else {
                            j as f32 - 15.5
                        }
                    }
                    2 => {
                        if j == 0 {
                            -8.0
                        } else {
                            (j % 16) as f32 - 7.5
                        }
                    }
                    3 => f32::from_bits(j as u32),
                    4 => [0.0, f32::INFINITY, f32::NEG_INFINITY, f32::NAN][j % 4],
                    5 => {
                        if j == 31 {
                            127.0
                        } else {
                            f32::from_bits(0.5f32.to_bits() + j as u32 - 16)
                        }
                    }
                    6..=37 => {
                        if j == i - 6 {
                            -3.0
                        } else if j > i - 6 {
                            3.0
                        } else {
                            1.0
                        }
                    }
                    38..=63 => f32::from_bits(next()),
                    _ => ((next() % 2001) as f32 - 1000.0) * 0.001,
                };
            }
        }
        compare(&w);
        let bits: Vec<_> = w.iter().map(|v| (v.to_bits() >> 16) as u16).collect();
        compare(&bits);
        for blocks in 1..=9 {
            let range = QBLOCK..(blocks + 1) * QBLOCK;
            compare(&w[range.clone()]);
            compare(&bits[range]);
        }
        let xa = crate::quant::quantize_act_with(&w, 1, w.len(), true, false);
        for (b, blk) in w.as_chunks::<QBLOCK>().0.iter().enumerate() {
            let mut q = [0i8; QBLOCK];
            // SAFETY: as above, one complete activation block.
            let (peak, sums) = unsafe { activation(blk, &mut q) };
            let amax = blk.iter().fold(0.0f32, |a, x| a.max(x.abs()));
            let inv = if amax > 0.0 { 127.0 / amax } else { 0.0 };
            assert_eq!(peak.to_bits(), amax.to_bits());
            assert_eq!(&xa.q[b * QBLOCK..][..QBLOCK], &q);
            assert_eq!(xa.scales[b].to_bits(), (amax / 127.0).to_bits());
            assert_eq!(xa.sums[b], sums[0] + sums[1]);
            assert!(blk.iter().zip(q).all(|(x, y)| crate::quant::round_quant(*x * inv) as i8 == y));
            for (v, s) in q.as_chunks::<16>().0.iter().zip(sums) {
                assert_eq!(v.iter().map(|&x| x as i32).sum::<i32>(), s);
            }
        }
    }
}
