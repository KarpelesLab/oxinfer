//! MXFP4 as stored by Mistral 5 and Ergo. Adjacent codes share a
//! byte (low nibble first) and each 32 values share one E8M0 scale.
//! The row kernels keep the eight sums and the order of [`crate::kernels::dot`].
#![allow(unsafe_op_in_unsafe_fn)]

use super::{KVALUES_MXFP4, e8m0_half};
use crate::kernels::simd;
use std::arch::x86_64::*;

/// One block of 32 weights, on AVX2. The scale is halved because the
/// table holds twice each E2M1 value.
#[inline(always)]
unsafe fn weights(p: &[u8; 16], s: u8) -> [__m256; 4] {
    let tab = _mm_loadu_si128(KVALUES_MXFP4.as_ptr().cast());
    let c = _mm_loadu_si128(p.as_ptr().cast());
    let lo = _mm_shuffle_epi8(tab, _mm_and_si128(c, _mm_set1_epi8(15)));
    let hi = _mm_shuffle_epi8(tab, _mm_and_si128(_mm_srli_epi16::<4>(c), _mm_set1_epi8(15)));
    let v = [_mm_unpacklo_epi8(lo, hi), _mm_unpackhi_epi8(lo, hi)];
    let d = _mm256_set1_ps(e8m0_half(s));
    std::array::from_fn(|i| {
        let h = v[i / 2];
        let bytes = if i % 2 == 0 { h } else { _mm_srli_si128::<8>(h) };
        _mm256_mul_ps(d, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(bytes)))
    })
}

/// The prompt GEMM unpacks whole rows, including slices of a row,
/// before multiplying them.
///
/// # Safety
/// The CPU has AVX2.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn row(packed: &[u8], scales: &[u8], out: &mut [f32]) {
    for ((p, &s), o) in packed.as_chunks::<16>().0.iter().zip(scales).zip(out.as_chunks_mut::<32>().0) {
        for (k, w) in weights(p, s).into_iter().enumerate() {
            _mm256_storeu_ps(o.as_mut_ptr().add(8 * k), w);
        }
    }
}

/// The blocks at the same position in two rows, one row in each half
/// of the register. AVX-512F and AVX2.
#[inline(always)]
unsafe fn pair(p: [&[u8; 16]; 2], s: [u8; 2]) -> [__m512; 4] {
    let tab = _mm256_broadcastsi128_si256(_mm_loadu_si128(KVALUES_MXFP4.as_ptr().cast()));
    let c = _mm256_set_m128i(_mm_loadu_si128(p[1].as_ptr().cast()), _mm_loadu_si128(p[0].as_ptr().cast()));
    let lo = _mm256_shuffle_epi8(tab, _mm256_and_si256(c, _mm256_set1_epi8(15)));
    let hi = _mm256_shuffle_epi8(tab, _mm256_and_si256(_mm256_srli_epi16::<4>(c), _mm256_set1_epi8(15)));
    // A group of eight from each row side by side.
    let v = [
        _mm256_permute4x64_epi64::<0xd8>(_mm256_unpacklo_epi8(lo, hi)),
        _mm256_permute4x64_epi64::<0xd8>(_mm256_unpackhi_epi8(lo, hi)),
    ];
    let d = _mm512_mask_broadcastss_ps(_mm512_set1_ps(e8m0_half(s[0])), 0xff00, _mm_set_ss(e8m0_half(s[1])));
    std::array::from_fn(|i| {
        let h = v[i / 2];
        let bytes = if i % 2 == 0 {
            _mm256_castsi256_si128(h)
        } else {
            _mm256_extracti128_si256::<1>(h)
        };
        _mm512_mul_ps(d, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(bytes)))
    })
}

/// # Safety
/// AVX-512F and AVX2. `codes` and `scales` contain two complete rows
/// of n values. `x` has T rows.
#[target_feature(enable = "avx512f,avx2")]
unsafe fn dots2<const T: usize>(codes: &[[u8; 16]], scales: &[u8], n: usize, x: &[f32]) -> [[f32; T]; 2] {
    let nb = n / 32;
    let mut acc = [_mm512_setzero_ps(); T];
    for i in 0..nb {
        let w = pair([&codes[i], &codes[i + nb]], [scales[i], scales[i + nb]]);
        for (t, a) in acc.iter_mut().enumerate() {
            for (k, w) in w.iter().enumerate() {
                let xv = _mm256_loadu_si256(x.as_ptr().add(t * n + 32 * i + 8 * k).cast());
                let both = _mm512_castsi512_ps(_mm512_broadcast_i64x4(xv));
                *a = _mm512_add_ps(*a, _mm512_mul_ps(both, *w));
            }
        }
    }
    let mut out = [[0.0; T]; 2];
    for (i, a) in acc.into_iter().enumerate() {
        let mut v = [0f32; 16];
        _mm512_storeu_ps(v.as_mut_ptr(), a);
        out[0][i] = v[..8].iter().sum();
        out[1][i] = v[8..].iter().sum();
    }
    out
}

/// # Safety
/// AVX2. `codes` and `scales` contain one complete row of n values.
/// `x` has T rows.
#[target_feature(enable = "avx2")]
unsafe fn dots<const T: usize>(codes: &[[u8; 16]], scales: &[u8], n: usize, x: &[f32]) -> [f32; T] {
    let mut acc = [_mm256_setzero_ps(); T];
    for (i, (p, &s)) in codes.iter().zip(scales).enumerate() {
        let w = weights(p, s);
        for (t, a) in acc.iter_mut().enumerate() {
            for (k, w) in w.iter().enumerate() {
                let xv = _mm256_loadu_ps(x.as_ptr().add(t * n + 32 * i + 8 * k));
                *a = _mm256_add_ps(*a, _mm256_mul_ps(xv, *w));
            }
        }
    }
    acc.map(|a| {
        let mut v = [0f32; 8];
        _mm256_storeu_ps(v.as_mut_ptr(), a);
        v.iter().sum()
    })
}

/// Multiply a tile of T tokens, two output rows per register with
/// AVX-512F (one for a final odd row), one row per register with AVX2.
///
/// # Safety
/// AVX2. Whole rows of n values in the codes and scales, T complete
/// input rows in x, n a positive multiple of 32.
unsafe fn group<const T: usize>(codes: &[[u8; 16]], scales: &[u8], n: usize, x: &[f32], mut emit: impl FnMut(usize, usize, f32)) {
    let nb = n / 32;
    let nr = codes.len() / nb;
    let mut r = 0;
    if simd::avx512() {
        while r + 1 < nr {
            let ix = r * nb..(r + 2) * nb;
            // SAFETY: feature check above and lengths checked in rows.
            let ys = unsafe { dots2::<T>(&codes[ix.clone()], &scales[ix], n, x) };
            for (i, y) in ys.into_iter().enumerate() {
                for (ti, v) in y.into_iter().enumerate() {
                    emit(r + i, ti, v);
                }
            }
            r += 2;
        }
    }
    for r in r..nr {
        let ix = r * nb..(r + 1) * nb;
        // SAFETY: features and lengths checked in rows.
        let y = unsafe { dots::<T>(&codes[ix.clone()], &scales[ix], n, x) };
        for (ti, v) in y.into_iter().enumerate() {
            emit(r, ti, v);
        }
    }
}

/// Short passes and lightly routed experts in long prompts. Each task
/// emits (row, token, value), without writing a decoded row to memory.
pub(crate) fn rows(packed: &[u8], scales: &[u8], n: usize, x: &[f32], mut emit: impl FnMut(usize, usize, f32)) -> bool {
    if !simd::avx2() || n == 0 || !n.is_multiple_of(32) || n > x.len() {
        return false;
    }
    let codes = packed.as_chunks::<16>().0;
    if !x.len().is_multiple_of(n) || scales.len() != codes.len() || !packed.len().is_multiple_of(n / 2) {
        return false;
    }
    for (ti, tile) in x.chunks(n.saturating_mul(4)).enumerate() {
        let write = |r, t: usize, v| emit(r, 4 * ti + t, v);
        // SAFETY: AVX2 and whole rows checked above, T selected by
        // the tile length. The final tile may have fewer than four rows.
        unsafe {
            match tile.len() / n {
                1 => group::<1>(codes, scales, n, tile, write),
                2 => group::<2>(codes, scales, n, tile, write),
                3 => group::<3>(codes, scales, n, tile, write),
                4 => group::<4>(codes, scales, n, tile, write),
                _ => unreachable!(),
            }
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mxfp4_rows_match_f32() {
        if !simd::avx2() {
            return;
        }
        // Every scale (also subnormals) and code in the row expansion.
        let packed: Vec<u8> = (0..256).flat_map(|_| (0..16).map(|k| k | ((15 - k) << 4))).collect();
        let scales: Vec<u8> = (0..=255).collect();
        let mut out = vec![0f32; 32 * scales.len()];
        // SAFETY: AVX2 checked above.
        unsafe { row(&packed, &scales, &mut out) };
        for (i, &v) in out.iter().enumerate() {
            let code = (packed[i / 2] >> (4 * (i % 2))) & 15;
            let w = KVALUES_MXFP4[code as usize] as f32 * e8m0_half(scales[i / 32]);
            assert_eq!(v.to_bits(), w.to_bits());
        }
        // A pair and an odd tail, both widths of Nano's expert products.
        let mut seed = 321u64;
        let mut rnd = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            (seed >> 43) as u32
        };
        for n in [32, 96, 768, 4096] {
            let p: Vec<u8> = (0..3 * n / 2).map(|_| rnd() as u8).collect();
            let s: Vec<u8> = (0..3 * n / 32).map(|_| (115 + rnd() % 15) as u8).collect();
            let x: Vec<f32> = (0..9 * n).map(|_| rnd() as f32 / 12345.0 - 85.0).collect();
            let mut w = vec![0f32; 3 * n];
            super::super::mxfp4_row(&p, &s, &mut w);
            for t in 1..=9 {
                let mut got = vec![f32::NAN; 3 * t];
                assert!(rows(&p, &s, n, &x[..t * n], |r, ti, v| got[ti * 3 + r] = v));
                for (r, w) in w.chunks_exact(n).enumerate() {
                    for (ti, x) in x[..t * n].chunks_exact(n).enumerate() {
                        assert_eq!(got[ti * 3 + r].to_bits(), crate::kernels::dot(w, x).to_bits());
                    }
                }
            }
        }
    }
}
