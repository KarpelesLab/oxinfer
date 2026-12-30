//! Sparse indexer scores for four 128-wide heads at a time.
//! The same query layout serves Mistral 5 and Qwen4. Their keys are
//! contiguous and strided respectively, one at every `stride` values.
#![allow(unsafe_op_in_unsafe_fn)]

use std::arch::x86_64::*;

/// Add the weighted ReLU of each dot product in head order, returning
/// the number of keys processed. The caller scores the tail.
pub(crate) fn add(scores: &mut [f32], keys: &[f32], stride: usize, q: &[f32], w: &[f32]) -> usize {
    if w.is_empty() || !w.len().is_multiple_of(4) || scores.len() < 2 || !crate::kernels::simd::avx2() {
        return 0;
    }
    assert_eq!(q.len(), w.len() * 128);
    assert!(stride >= 128 && (scores.len() - 1) <= keys.len().saturating_sub(128) / stride);
    let wide = scores.len() >= 4 && crate::kernels::simd::avx512();
    let width = if wide { 4 } else { 2 };
    let done = scores.len() / width * width;
    for (queries, weights) in q.as_chunks::<512>().0.iter().zip(w.as_chunks::<4>().0) {
        // SAFETY: features checked and key, query and weight bounds
        // hold for all complete groups of scores.
        unsafe {
            if wide {
                four(queries, weights, keys, &mut scores[..done], stride);
            } else {
                two(queries, weights, keys, &mut scores[..done], stride);
            }
        }
    }
    done
}

#[target_feature(enable = "avx2")]
unsafe fn two(q: &[f32; 512], w: &[f32; 4], keys: &[f32], out: &mut [f32], stride: usize) {
    let ww = _mm256_castsi256_ps(_mm256_broadcastsi128_si256(_mm_loadu_si128(w.as_ptr().cast())));
    for (b, group) in out.as_chunks_mut::<2>().0.iter_mut().enumerate() {
        let mut acc = [[_mm256_setzero_ps(); 4]; 2];
        for i in 0..16 {
            let k = keys.as_ptr().add(2 * b * stride + 8 * i);
            let kv = [_mm256_loadu_ps(k), _mm256_loadu_ps(k.add(stride))];
            for h in 0..4 {
                let x = _mm256_loadu_ps(q.as_ptr().add(h * 128 + 8 * i));
                for p in 0..2 {
                    acc[p][h] = _mm256_add_ps(acc[p][h], _mm256_mul_ps(x, kv[p]));
                }
            }
        }
        // Transpose each 4 x 4 tile. Within each 128-bit lane the
        // four heads are now adjacent.
        for a in &mut acc {
            let lo0 = _mm256_unpacklo_ps(a[0], a[1]);
            let hi0 = _mm256_unpackhi_ps(a[0], a[1]);
            let lo1 = _mm256_unpacklo_ps(a[2], a[3]);
            let hi1 = _mm256_unpackhi_ps(a[2], a[3]);
            a[0] = _mm256_shuffle_ps::<0x44>(lo0, lo1);
            a[1] = _mm256_shuffle_ps::<0xee>(lo0, lo1);
            a[2] = _mm256_shuffle_ps::<0x44>(hi0, hi1);
            a[3] = _mm256_shuffle_ps::<0xee>(hi0, hi1);
        }
        let mut sum = _mm256_set1_ps(-0.0);
        for j in 0..4 {
            sum = _mm256_add_ps(sum, _mm256_permute2f128_ps::<0x20>(acc[0][j], acc[1][j]));
        }
        for j in 0..4 {
            sum = _mm256_add_ps(sum, _mm256_permute2f128_ps::<0x31>(acc[0][j], acc[1][j]));
        }
        let z = _mm256_mul_ps(_mm256_max_ps(sum, _mm256_setzero_ps()), ww);
        let mut tmp = [[0f32; 4]; 2];
        _mm256_storeu_ps(tmp.as_mut_ptr().cast(), z);
        for (o, x) in group.iter_mut().zip(tmp) {
            for v in x {
                *o += v;
            }
        }
    }
}

#[target_feature(enable = "avx512f,avx2")]
unsafe fn four(q: &[f32; 512], w: &[f32; 4], keys: &[f32], out: &mut [f32], stride: usize) {
    let ww = _mm512_broadcast_f32x4(_mm_loadu_ps(w.as_ptr()));
    for (b, group) in out.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        let mut acc = [[_mm512_setzero_ps(); 4]; 2];
        for i in 0..16 {
            // Two keys per vector, each keeping the eight independent
            // sums of kernels::dot. Share the loads over all heads.
            let mut kv = [_mm512_setzero_ps(); 2];
            for p in 0..2 {
                let k = keys.as_ptr().add((4 * b + 2 * p) * stride + 8 * i);
                let lo = _mm256_castps_si256(_mm256_loadu_ps(k));
                let hi = _mm256_castps_si256(_mm256_loadu_ps(k.add(stride)));
                kv[p] = _mm512_castsi512_ps(_mm512_inserti64x4::<1>(_mm512_castsi256_si512(lo), hi));
            }
            for h in 0..4 {
                let x = _mm512_castps256_ps512(_mm256_loadu_ps(q.as_ptr().add(h * 128 + 8 * i)));
                let x = _mm512_shuffle_f32x4::<0x44>(x, x);
                for p in 0..2 {
                    acc[p][h] = _mm512_add_ps(acc[p][h], _mm512_mul_ps(x, kv[p]));
                }
            }
        }
        // As in two(), gather the four heads into each 128-bit lane.
        // Each sum then runs over elements 0..7 in order.
        for a in &mut acc {
            let lo0 = _mm512_unpacklo_ps(a[0], a[1]);
            let hi0 = _mm512_unpackhi_ps(a[0], a[1]);
            let lo1 = _mm512_unpacklo_ps(a[2], a[3]);
            let hi1 = _mm512_unpackhi_ps(a[2], a[3]);
            a[0] = _mm512_shuffle_ps::<0x44>(lo0, lo1);
            a[1] = _mm512_shuffle_ps::<0xee>(lo0, lo1);
            a[2] = _mm512_shuffle_ps::<0x44>(hi0, hi1);
            a[3] = _mm512_shuffle_ps::<0xee>(hi0, hi1);
        }
        let mut sum = _mm512_set1_ps(-0.0);
        for j in 0..4 {
            sum = _mm512_add_ps(sum, _mm512_shuffle_f32x4::<0x88>(acc[0][j], acc[1][j]));
        }
        for j in 0..4 {
            sum = _mm512_add_ps(sum, _mm512_shuffle_f32x4::<0xdd>(acc[0][j], acc[1][j]));
        }
        let z = _mm512_mul_ps(_mm512_max_ps(sum, _mm512_setzero_ps()), ww);
        let mut tmp = [[0f32; 4]; 4];
        _mm512_storeu_ps(tmp.as_mut_ptr().cast(), z);
        for (o, x) in group.iter_mut().zip(tmp) {
            for v in x {
                *o += v;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scores_match_independent_dot_products() {
        let mut seed = 0x1234_5678u64;
        let mut values = |n: usize| -> Vec<_> {
            (0..n)
                .map(|_| {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    (seed >> 40) as f32 / 8_388_608.0 - 1.0
                })
                .collect()
        };
        // Offsets exercise unaligned weights, keys and queries. Leave
        // no padding after the final strided key.
        for heads in [4, 8, 12] {
            let q = &values(heads * 128 + 1)[1..];
            let w = &values(heads + 1)[1..];
            for stride in [128, 512] {
                for n in 1..=17 {
                    let keys = &values((n - 1) * stride + 129)[1..];
                    let mut got = values(n);
                    let mut want = got.clone();
                    let done = add(&mut got, keys, stride, q, w);
                    let width = if n >= 4 && crate::kernels::simd::avx512() { 4 } else { 2 };
                    assert_eq!(done, if crate::kernels::simd::avx2() { n / width * width } else { 0 });
                    for (i, o) in want[..done].iter_mut().enumerate() {
                        for (query, weight) in q.as_chunks::<128>().0.iter().zip(w) {
                            *o += weight * crate::kernels::dot(query, &keys[i * stride..][..128]).max(0.0);
                        }
                    }
                    assert!(got.iter().zip(&want).all(|(a, b)| a.to_bits() == b.to_bits()));
                }
            }
        }
    }
}
