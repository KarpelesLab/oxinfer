//! MXFP4 as stored by Mistral 5 and Ergo. Adjacent codes share a
//! byte (low nibble first) and each 32 values share one E8M0 scale.
//! The row kernels keep the eight sums and the order of [`crate::kernels::dot`].
#![allow(unsafe_op_in_unsafe_fn)]

use super::{KVALUES_MXFP4, e8m0_half};
use crate::kernels::simd;
use std::arch::x86_64::*;

/// Every pre-scaled E2M1 value has zeroes in its low 16 bits, including
/// the subnormal values. Split the upper half into two byte tables so
/// that two AVX2 shuffles produce 32 exact weights at a time.
static BYTES: [[u8; 32]; 256] = {
    let mut v = [[0u8; 32]; 256];
    let mut s = 0;
    while s < 256 {
        let mut c = 0;
        while c < 16 {
            let bits = VALUES.0[s][c].to_bits();
            assert!(bits & 0xffff == 0);
            v[s][c] = (bits >> 16) as u8;
            v[s][16 + c] = (bits >> 24) as u8;
            c += 1;
        }
        s += 1;
    }
    v
};

/// One block of 32 weights, on AVX2.
#[inline(always)]
unsafe fn weights(p: &[u8; 16], s: u8) -> [__m256; 4] {
    let table = BYTES[s as usize].as_ptr();
    let lo = _mm256_broadcastsi128_si256(_mm_loadu_si128(table.cast()));
    let hi = _mm256_broadcastsi128_si256(_mm_loadu_si128(table.add(16).cast()));
    // Widen each pair to a word with one nibble in each byte.
    let c = _mm256_cvtepu8_epi16(_mm_loadu_si128(p.as_ptr().cast()));
    let codes = _mm256_and_si256(_mm256_or_si256(c, _mm256_slli_epi16::<4>(c)), _mm256_set1_epi8(15));
    // The two 128-bit lanes unpack separately. Put even groups of
    // four codes in the low lane and odd groups in the high lane.
    let ix = _mm256_permutevar8x32_epi32(codes, _mm256_setr_epi32(0, 2, 4, 6, 1, 3, 5, 7));
    let l = _mm256_shuffle_epi8(lo, ix);
    let h = _mm256_shuffle_epi8(hi, ix);
    let a = _mm256_unpacklo_epi8(l, h);
    let b = _mm256_unpackhi_epi8(l, h);
    let z = _mm256_setzero_si256();
    [
        _mm256_unpacklo_epi16(z, a),
        _mm256_unpackhi_epi16(z, a),
        _mm256_unpacklo_epi16(z, b),
        _mm256_unpackhi_epi16(z, b),
    ]
    .map(|x| _mm256_castsi256_ps(x))
}

/// The prompt GEMM unpacks whole rows, including slices of a row,
/// before multiplying them.
///
/// # Safety
/// The CPU has AVX2.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn row(packed: &[u8], scales: &[u8], out: &mut [f32]) {
    if simd::avx512() {
        return expand(packed, scales, out);
    }
    for ((p, &s), o) in packed.as_chunks::<16>().0.iter().zip(scales).zip(out.as_chunks_mut::<32>().0) {
        for (k, w) in weights(p, s).into_iter().enumerate() {
            _mm256_storeu_ps(o.as_mut_ptr().add(8 * k), w);
        }
    }
}

/// Pre-scaled E2M1 values indexed by the block's E8M0 scale. Each
/// 64-byte row fills one register. Hot blocks tend to share scales.
#[repr(align(64))]
struct Values([[f32; 16]; 256]);
static VALUES: Values = {
    let mut v = [[0f32; 16]; 256];
    let mut s = 0;
    while s < 256 {
        let mut c = 0;
        while c < 16 {
            v[s][c] = KVALUES_MXFP4[c] as f32 * e8m0_half(s as u8);
            c += 1;
        }
        s += 1;
    }
    Values(v)
};

/// One block of 32 weights in element order. The low four bits of each
/// index select one of the 16 values for this scale.
#[inline(always)]
unsafe fn block(p: &[u8; 16], s: u8) -> [__m512; 2] {
    let table = _mm512_load_ps(VALUES.0[s as usize].as_ptr());
    // Each word holds eight codes. Broadcast two words at a time
    // and shift each code into the low bits used by the lookup.
    let c = _mm512_castsi128_si512(_mm_loadu_si128(p.as_ptr().cast()));
    let shifts = _mm512_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28, 0, 4, 8, 12, 16, 20, 24, 28);
    let half = |i, j| {
        let words = _mm512_setr_epi32(i, i, i, i, i, i, i, i, j, j, j, j, j, j, j, j);
        let ix = _mm512_srlv_epi32(_mm512_permutexvar_epi32(words, c), shifts);
        _mm512_permutexvar_ps(ix, table)
    };
    [half(0, 1), half(2, 3)]
}

/// Expansion for the prompt GEMM.
#[target_feature(enable = "avx512f,avx2")]
unsafe fn expand(packed: &[u8], scales: &[u8], out: &mut [f32]) {
    for ((p, &s), o) in packed.as_chunks::<16>().0.iter().zip(scales).zip(out.as_chunks_mut::<32>().0) {
        let [a, b] = block(p, s);
        _mm512_storeu_ps(o.as_mut_ptr(), a);
        _mm512_storeu_ps(o.as_mut_ptr().add(16), b);
    }
}

/// 512 blocks of 16 bytes. The four-row loop below consumes one
/// cache line of codes per iteration across its four streams.
const AHEAD: usize = 512;

/// # Safety
/// AVX-512F and AVX2. Both slices start with at least R complete
/// rows of n values (R is 2 or 4), and x contains T such rows.
#[target_feature(enable = "avx512f,avx2")]
unsafe fn pairs<const T: usize, const R: usize>(codes: &[[u8; 16]], scales: &[u8], n: usize, x: &[f32]) -> [[f32; T]; R] {
    let nb = n / 32;
    let mut acc = [[_mm512_setzero_ps(); T]; 2];
    // Read ahead linearly, independent of the row stride. At the
    // end of a task, keep all hints within the slice.
    let lead = if codes.len() >= R * nb + AHEAD { AHEAD } else { 0 };
    for i in 0..nb {
        if R == 4 {
            _mm_prefetch::<_MM_HINT_T0>(codes.as_ptr().add(lead + 4 * i).cast());
        }
        for r in 0..R / 2 {
            let p = 2 * r * nb + i;
            let a = block(codes.get_unchecked(p), *scales.get_unchecked(p));
            let b = block(codes.get_unchecked(p + nb), *scales.get_unchecked(p + nb));
            for k in 0..2 {
                // Keep each row in eight accumulator lanes, adding positions
                // 0..8 and then 8..16 in dot's order. With one token, multiply
                // both rows by the same 16 inputs before pairing the products.
                if T == 1 {
                    let xv = _mm512_loadu_ps(x.as_ptr().add(32 * i + 16 * k));
                    let (u, v) = (_mm512_mul_ps(xv, a[k]), _mm512_mul_ps(xv, b[k]));
                    acc[r][0] = _mm512_add_ps(acc[r][0], _mm512_shuffle_f32x4::<0x44>(u, v));
                    acc[r][0] = _mm512_add_ps(acc[r][0], _mm512_shuffle_f32x4::<0xee>(u, v));
                    continue;
                }
                // Several tokens reuse the paired weights.
                let lo = _mm512_shuffle_f32x4::<0x44>(a[k], b[k]);
                let hi = _mm512_shuffle_f32x4::<0xee>(a[k], b[k]);
                for (t, sum) in acc[r].iter_mut().enumerate() {
                    let xp = x.as_ptr().add(t * n + 32 * i + 16 * k);
                    let x0 = _mm512_castsi512_ps(_mm512_broadcast_i64x4(_mm256_loadu_si256(xp.cast())));
                    let x1 = _mm512_castsi512_ps(_mm512_broadcast_i64x4(_mm256_loadu_si256(xp.add(8).cast())));
                    *sum = _mm512_add_ps(*sum, _mm512_mul_ps(x0, lo));
                    *sum = _mm512_add_ps(*sum, _mm512_mul_ps(x1, hi));
                }
            }
        }
    }
    let mut out = [[0.; T]; R];
    for r in 0..R / 2 {
        for (t, &a) in acc[r].iter().enumerate() {
            let mut v = [0f32; 16];
            _mm512_storeu_ps(v.as_mut_ptr(), a);
            out[2 * r][t] = v[..8].iter().sum();
            out[2 * r + 1][t] = v[8..].iter().sum();
        }
    }
    out
}

/// # Safety
/// AVX2. `codes` and `scales` contain R complete rows of n values.
/// `x` has T rows.
#[target_feature(enable = "avx2")]
unsafe fn dots<const T: usize, const R: usize>(codes: &[[u8; 16]], scales: &[u8], n: usize, x: &[f32]) -> [[f32; T]; R] {
    let nb = n / 32;
    let mut acc = [[_mm256_setzero_ps(); T]; R];
    for i in 0..nb {
        let w: [[__m256; 4]; R] = std::array::from_fn(|r| {
            let p = r * nb + i;
            weights(codes.get_unchecked(p), *scales.get_unchecked(p))
        });
        for t in 0..T {
            for k in 0..4 {
                let xv = _mm256_loadu_ps(x.as_ptr().add(t * n + 32 * i + 8 * k));
                for r in 0..R {
                    acc[r][t] = _mm256_add_ps(acc[r][t], _mm256_mul_ps(xv, w[r][k]));
                }
            }
        }
    }
    acc.map(|row| {
        row.map(|a| {
            let mut v = [0f32; 8];
            _mm256_storeu_ps(v.as_mut_ptr(), a);
            v.iter().sum()
        })
    })
}

/// Multiply a tile of T tokens, two output rows per register with
/// AVX-512F, one row per register with AVX2.
///
/// # Safety
/// AVX2. Whole rows of n values in the codes and scales, T complete
/// input rows in x, n a positive multiple of 32.
unsafe fn group<const T: usize>(codes: &[[u8; 16]], scales: &[u8], n: usize, x: &[f32], mut emit: impl FnMut(usize, usize, f32)) {
    let nb = n / 32;
    let nr = codes.len() / nb;
    let mut r = 0;
    if simd::avx512() {
        if nr >= 4 {
            for p in codes.iter().take(AHEAD).step_by(4) {
                _mm_prefetch::<_MM_HINT_T0>(p.as_ptr().cast());
            }
            for s in scales.iter().take(AHEAD).step_by(64) {
                _mm_prefetch::<_MM_HINT_T0>((s as *const u8).cast());
            }
        }
        while r + 3 < nr {
            let start = r * nb;
            // SAFETY: feature check above and at least four whole rows.
            let ys = pairs::<T, 4>(&codes[start..], &scales[start..], n, x);
            for (i, y) in ys.into_iter().enumerate() {
                for (ti, v) in y.into_iter().enumerate() {
                    emit(r + i, ti, v);
                }
            }
            r += 4;
        }
        if r + 1 < nr {
            let start = r * nb;
            // SAFETY: at least two rows remain.
            let ys = pairs::<T, 2>(&codes[start..], &scales[start..], n, x);
            for (i, y) in ys.into_iter().enumerate() {
                for (ti, v) in y.into_iter().enumerate() {
                    emit(r + i, ti, v);
                }
            }
            r += 2;
        }
    }
    // Six independent rows reuse one vector of inputs and overlap
    // the multiplies with the ordered additions on AVX2. On AVX-512
    // fewer than two rows remain, so only the last loop can run.
    const R: usize = 6;
    while r + R <= nr {
        let start = r * nb;
        // SAFETY: AVX2 checked above and R full rows remain.
        let ys = dots::<T, R>(&codes[start..], &scales[start..], n, x);
        for (i, y) in ys.into_iter().enumerate() {
            for (ti, v) in y.into_iter().enumerate() {
                emit(r + i, ti, v);
            }
        }
        r += R;
    }
    // Read ahead for the last few long rows.
    for r in r..nr {
        if n >= 2048 {
            let start = r * nb + AHEAD;
            if start < codes.len() {
                for p in codes[start..].iter().take(nb).step_by(4) {
                    _mm_prefetch::<_MM_HINT_T0>(p.as_ptr().cast());
                }
            }
        }
        let ix = r * nb..(r + 1) * nb;
        // SAFETY: features and lengths checked in rows.
        let [y] = unsafe { dots::<T, 1>(&codes[ix.clone()], &scales[ix], n, x) };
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
        // Several groups of six on AVX2 or four on AVX-512, a pair
        // and an odd tail. Include both Nano expert widths.
        let nr = 23;
        let mut seed = 321u64;
        let mut rnd = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            (seed >> 43) as u32
        };
        for n in [32, 96, 768, 4096] {
            let p: Vec<u8> = (0..nr * n / 2).map(|_| rnd() as u8).collect();
            let s: Vec<u8> = (0..nr * n / 32).map(|_| (115 + rnd() % 15) as u8).collect();
            let x: Vec<f32> = (0..9 * n).map(|_| rnd() as f32 / 12345.0 - 85.0).collect();
            let mut w = vec![0f32; nr * n];
            super::super::mxfp4_row(&p, &s, &mut w);
            for t in 1..=9 {
                let mut got = vec![f32::NAN; nr * t];
                assert!(rows(&p, &s, n, &x[..t * n], |r, ti, v| got[ti * nr + r] = v));
                for (r, w) in w.chunks_exact(n).enumerate() {
                    for (ti, x) in x[..t * n].chunks_exact(n).enumerate() {
                        assert_eq!(got[ti * nr + r].to_bits(), crate::kernels::dot(w, x).to_bits());
                    }
                }
            }
        }
    }
}
