//! AVX2 weight and activation quantization. The scalar implementations
//! define the scale, rounding, and choice of the signed maximum for Q4.
#![allow(unsafe_op_in_unsafe_fn)]

use super::{QBLOCK, WeightInput};
use std::arch::x86_64::*;

/// One input block and its absolute maximum. A NaN does not change a
/// running maximum (`f32::max`). Keep the maximum as the second
/// operand so that `vmaxps` ignores NaNs in the first.
#[inline(always)]
unsafe fn block<T: WeightInput>(p: *const T) -> ([__m256; 4], f32) {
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

/// Add with the sign of x, then truncate to round ties away. This is
/// the f32 just below 0.5. At a half-integer the sum rounds to the
/// next integer in magnitude, even at 0.5 (a tie to even). The f32
/// just below the half-integer still rounds below that integer. Using
/// 0.5 itself would incorrectly round 0.49999997 to 1.
const BIAS: f32 = f32::from_bits(0x3eff_ffff);

/// Clip to an integer interval, then round half away from zero as
/// `f32::round`. A NaN (including infinity times zero) casts to zero.
#[inline(always)]
unsafe fn pack(v: [__m256; 4], inv: f32, lo: f32, hi: f32) -> __m256i {
    let sign = _mm256_set1_ps(-0.0);
    let mut r = [_mm256_setzero_si256(); 4];
    for (a, z) in v.into_iter().zip(&mut r) {
        let x = _mm256_mul_ps(a, _mm256_set1_ps(inv));
        let x = _mm256_and_ps(x, _mm256_cmp_ps::<_CMP_ORD_Q>(x, x));
        let x = _mm256_min_ps(_mm256_set1_ps(hi), _mm256_max_ps(x, _mm256_set1_ps(lo)));
        let adj = _mm256_or_ps(_mm256_set1_ps(BIAS), _mm256_and_ps(x, sign));
        *z = _mm256_cvttps_epi32(_mm256_add_ps(x, adj));
    }
    let w = _mm256_packs_epi16(_mm256_packs_epi32(r[0], r[1]), _mm256_packs_epi32(r[2], r[3]));
    _mm256_permutevar8x32_epi32(w, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7))
}

/// Signed int8 values and, for activations, their two integer sums.
#[inline(always)]
unsafe fn q8_block<T: WeightInput, const ACT: bool>(p: *const T, q: *mut i8) -> (f32, [i32; 2]) {
    let (v, peak) = block(p);
    let inv = if peak > 0.0 { 127.0 / peak } else { 0.0 };
    let w = pack(v, inv, if ACT { -128.0 } else { -127.0 }, 127.0);
    _mm256_storeu_si256(q.cast(), w);
    let mut sums = [0; 2];
    if ACT {
        let t = _mm256_maddubs_epi16(_mm256_set1_epi8(1), w);
        let t = _mm256_madd_epi16(t, _mm256_set1_epi16(1));
        let t = _mm256_add_epi32(t, _mm256_shuffle_epi32::<0x4e>(t));
        let t = _mm256_add_epi32(t, _mm256_shuffle_epi32::<0xb1>(t));
        sums = [_mm256_cvtsi256_si32(t), _mm256_extract_epi32::<4>(t)];
    }
    (peak, sums)
}

/// # Safety
/// AVX2 and F16C. All slices cover the same whole Q8 blocks.
#[target_feature(enable = "avx2,f16c,fma")]
pub(super) unsafe fn q8<T: WeightInput>(row: &[T], q: &mut [i8], s: &mut [f32]) {
    debug_assert_eq!(row.len(), s.len() * QBLOCK);
    debug_assert_eq!(q.len(), row.len());
    for (b, d) in s.iter_mut().enumerate() {
        let (peak, _) = q8_block::<_, false>(row.as_ptr().add(b * QBLOCK), q.as_mut_ptr().add(b * QBLOCK));
        *d = peak / 127.0;
    }
}

/// # Safety
/// AVX2 and F16C. All slices cover the same whole Q4 blocks.
#[target_feature(enable = "avx2,f16c,fma")]
pub(super) unsafe fn q4<T: WeightInput>(row: &[T], q: &mut [u8], s: &mut [u16]) {
    debug_assert_eq!(row.len(), s.len() * QBLOCK);
    debug_assert_eq!(q.len() * 2, row.len());
    for (b, d) in s.iter_mut().enumerate() {
        let p = row.as_ptr().add(b * QBLOCK);
        let (v, peak) = block(p);
        // For equal magnitudes the first element chooses the sign.
        // An all-zero block leaves the initial +0 unchanged.
        let mut mask = 0u32;
        for (j, a) in v.iter().enumerate() {
            let abs = _mm256_andnot_ps(_mm256_set1_ps(-0.0), *a);
            let eq = _mm256_cmp_ps::<_CMP_EQ_OQ>(abs, _mm256_set1_ps(peak));
            mask |= (_mm256_movemask_ps(eq) as u32) << (8 * j);
        }
        let vmax = if peak == 0.0 {
            0.0
        } else {
            row[b * QBLOCK + mask.trailing_zeros() as usize].f32()
        };
        let h = _mm_cvtps_ph::<0>(_mm_set_ss(vmax / -8.0));
        *d = _mm_cvtsi128_si32(h) as u16;
        let scale = _mm_cvtss_f32(_mm_cvtph_ps(h));
        let inv = if scale != 0.0 { 1.0 / scale } else { 0.0 };
        let w = _mm256_add_epi8(pack(v, inv, -8.0, 7.0), _mm256_set1_epi8(8));
        let lo = _mm256_castsi256_si128(w);
        let hi = _mm256_extracti128_si256::<1>(w);
        _mm_storeu_si128(q.as_mut_ptr().add(b * 16).cast(), _mm_or_si128(lo, _mm_slli_epi16::<4>(hi)));
    }
}

/// # Safety
/// AVX2. Both slices cover one activation block.
#[target_feature(enable = "avx2,f16c,fma")]
pub(super) unsafe fn activation(x: &[f32], q: &mut [i8]) -> (f32, [i32; 2]) {
    debug_assert_eq!(x.len(), QBLOCK);
    debug_assert_eq!(q.len(), QBLOCK);
    q8_block::<_, true>(x.as_ptr(), q.as_mut_ptr())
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
    fn quantization_preserves_half_integer_boundaries() {
        // Unit scale makes every input the argument to f32::round.
        let mut w = Vec::new();
        for k in 0..127 {
            let mut blk = [127.0f32; QBLOCK];
            for (j, x) in blk[1..].iter_mut().enumerate() {
                let v = f32::from_bits((k as f32 + 0.5).to_bits() + (j / 2) as u32 - 8);
                *x = if j % 2 == 0 { v } else { -v };
                assert_eq!((*x + BIAS.copysign(*x)).trunc(), x.round());
            }
            w.extend(blk);
        }
        if crate::kernels::simd::avx2() {
            compare(&w);
        }
    }

    #[test]
    fn avx2_quantization_matches_scalar_bit_for_bit() {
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
        for blk in w.as_chunks::<QBLOCK>().0 {
            let mut q = [0i8; QBLOCK];
            // SAFETY: as above, one complete activation block.
            let (peak, sums) = unsafe { activation(blk, &mut q) };
            let amax = blk.iter().fold(0.0f32, |a, x| a.max(x.abs()));
            let inv = if amax > 0.0 { 127.0 / amax } else { 0.0 };
            assert_eq!(peak.to_bits(), amax.to_bits());
            assert!(blk.iter().zip(q).all(|(x, y)| (*x * inv).round() as i8 == y));
            for (v, s) in q.as_chunks::<16>().0.iter().zip(sums) {
                assert_eq!(v.iter().map(|&x| x as i32).sum::<i32>(), s);
            }
        }
    }
}
