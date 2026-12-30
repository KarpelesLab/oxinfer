//! LookAtMyQuant table products on AVX-512F. Decode each group once
//! and share it across the input rows, keeping eight sums per token.
#![allow(unsafe_op_in_unsafe_fn)]

use super::{GgmlType, Job, is_trellis, table_len};
use std::arch::x86_64::*;

/// Process rows `r0..r1` of a job if the wide kernel applies. A single
/// token on a trellis still takes `dot_row`: vector gathers did not beat
/// it there. For two or more tokens, sharing each gather across the
/// inputs avoids a temporary row and the separate float dot products.
///
/// # Safety
/// As `run_jobs`. `scales` and `table` belong to the job's matrix.
pub(super) unsafe fn run(job: &Job, scales: &[f32], table: &[f32], r0: usize, r1: usize) -> bool {
    let kind = job.m.kind;
    if !crate::kernels::simd::avx512()
        || !job.m.n_in.is_multiple_of(32)
        || job.m.row_bytes() < 8
        || !(1..=crate::kernels::COLS_MAX).contains(&job.t)
        || (job.t == 1 && is_trellis(kind))
    {
        return false;
    }
    assert!(table.len() >= table_len(kind));
    use GgmlType::*;
    macro_rules! go {
        ($tc:literal) => {
            match kind {
                LM4 => rows::<4, false, $tc>(job, scales, table, r0, r1),
                LM5 => rows::<5, false, $tc>(job, scales, table, r0, r1),
                LM6 => rows::<6, false, $tc>(job, scales, table, r0, r1),
                LM8 => rows::<8, false, $tc>(job, scales, table, r0, r1),
                RTR1 => rows::<1, true, $tc>(job, scales, table, r0, r1),
                RTR2 => rows::<2, true, $tc>(job, scales, table, r0, r1),
                RTR3 => rows::<3, true, $tc>(job, scales, table, r0, r1),
                RTR4 => rows::<4, true, $tc>(job, scales, table, r0, r1),
                _ => return false,
            }
        };
    }
    crate::kernels::with_cols!(job.t, go);
    true
}

#[target_feature(enable = "avx2,avx512f")]
unsafe fn rows<const K: usize, const TR: bool, const TC: usize>(job: &Job, scales: &[f32], table: &[f32], r0: usize, r1: usize) {
    let n = job.m.n_in;
    let groups = n / 16;
    let rb = groups * 2 * K;
    debug_assert_eq!(rb, job.m.row_bytes());
    for r in r0..r1 {
        let src = &job.m.data[r * rb..(r + 1) * rb];
        let mut sums = [_mm256_setzero_ps(); TC];
        for g in 0..groups {
            let start = if TR { (groups - g - 1) * 2 * K } else { g * 2 * K };
            let ix = indices16::<K, TR>(src, start);
            let w = lookup::<K, TR>(table.as_ptr(), ix);
            // The 16 products are independent. Add the first eight and
            // then the other eight into the same lanes, as in dot_row.
            for (j, a) in sums.iter_mut().enumerate() {
                let x = _mm512_loadu_ps(job.x.as_ptr().add(j * n + 16 * g));
                let prod = _mm512_mul_ps(w, x);
                *a = _mm256_add_ps(*a, _mm512_castps512_ps256(prod));
                *a = _mm256_add_ps(*a, _mm256_castsi256_ps(_mm512_extracti64x4_epi64::<1>(_mm512_castps_si512(prod))));
            }
        }
        for (j, a) in sums.iter().enumerate() {
            *job.y.add(j * job.m.n_out + r) = reduce(*a, TC == 1) * scales[r];
        }
    }
}

/// The 4096-entry trellis table uses a gather. For Lloyd-Max codes
/// the whole table fits in 1 to 16 registers. Pick within groups of 32
/// in parallel and select the group with the remaining bits.
#[inline(always)]
unsafe fn lookup<const K: usize, const TR: bool>(p: *const f32, ix: __m512i) -> __m512 {
    if TR {
        _mm512_i32gather_ps::<4>(ix, p)
    } else if K == 4 {
        _mm512_permutexvar_ps(ix, _mm512_loadu_ps(p))
    } else {
        let mut tmp = [_mm512_setzero_ps(); 8];
        let groups = 1 << (K - 5);
        for (j, v) in tmp[..groups].iter_mut().enumerate() {
            *v = _mm512_permutex2var_ps(_mm512_loadu_ps(p.add(32 * j)), ix, _mm512_loadu_ps(p.add(32 * j + 16)));
        }
        for i in 0..K - 5 {
            let m = _mm512_test_epi32_mask(ix, _mm512_set1_epi32(32 << i));
            for j in 0..(groups >> (i + 1)) {
                tmp[j] = _mm512_mask_blend_ps(m, tmp[j * 2], tmp[j * 2 + 1]);
            }
        }
        tmp[0]
    }
}

/// Zero-extend past the end of the row. In particular, the highest
/// trellis window is only K bits long in the file.
#[inline(always)]
unsafe fn read8(src: &[u8], start: usize) -> u64 {
    let p = start.min(src.len() - 8);
    src.as_ptr().add(p).cast::<u64>().read_unaligned() >> ((start - p) * 8)
}

/// Four groups of four windows. Four adjacent windows of width K
/// (12 for a trellis) fit in 32 bits, the full group in one or two
/// 64-bit loads. A trellis reads its windows in reverse column order.
#[inline(always)]
unsafe fn indices16<const K: usize, const TR: bool>(src: &[u8], start: usize) -> __m512i {
    if K == 8 {
        return _mm512_cvtepu8_epi32(_mm_loadu_si128(src.as_ptr().add(start).cast()));
    }
    let lo = read8(src, start);
    let hi = if K <= 3 || (!TR && K == 4) {
        lo >> (8 * K)
    } else {
        read8(src, start + K)
    };
    let parts = _mm_setr_epi32(lo as i32, (lo >> (4 * K)) as i32, hi as i32, (hi >> (4 * K)) as i32);
    let order = if TR {
        _mm512_setr_epi32(3, 3, 3, 3, 2, 2, 2, 2, 1, 1, 1, 1, 0, 0, 0, 0)
    } else {
        _mm512_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3)
    };
    let v = _mm512_permutexvar_epi32(order, _mm512_castsi128_si512(parts));
    let k = K as i32;
    let shifts = if TR {
        _mm_setr_epi32(3 * k, 2 * k, k, 0)
    } else {
        _mm_setr_epi32(0, k, 2 * k, 3 * k)
    };
    let v = _mm512_srlv_epi32(v, _mm512_broadcast_i32x4(shifts));
    _mm512_and_si512(v, _mm512_set1_epi32(if TR { 4095 } else { (1 << K) - 1 }))
}

/// One token has the reduction of `dot_row`. Several have that of
/// `kernels::dot`, which adds the eight lanes from left to right.
#[inline(always)]
unsafe fn reduce(a: __m256, one: bool) -> f32 {
    let mut v = [0f32; 8];
    _mm256_storeu_ps(v.as_mut_ptr(), a);
    if one {
        (v[0] + v[4]) + (v[1] + v[5]) + ((v[2] + v[6]) + (v[3] + v[7]))
    } else {
        v.iter().sum()
    }
}

#[cfg(test)]
mod tests {
    use super::super::{decode_table, dot_row, matrix};
    use super::*;
    use crate::quant::PageVec;

    #[test]
    fn wide_rows_match_portable_bit_for_bit() {
        if !crate::kernels::simd::avx512() {
            return;
        }
        use GgmlType::*;
        let mut seed = 0x1234_5678u64;
        let mut next = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 32) as u32
        };
        let rows = 7;
        for kind in [LM4, LM5, LM6, LM8, RTR1, RTR2, RTR3, RTR4] {
            for n in [32, 64, 96, 512, 2048] {
                let rb = kind.row_bytes(n);
                let mut codes = PageVec::<u8>::zeroed(rb * rows);
                for v in codes.iter_mut() {
                    *v = next() as u8;
                }
                codes[rb..2 * rb].fill(255);
                let table: Vec<_> = (0..table_len(kind)).map(|_| (next() % 2001) as f32 * 0.001 - 1.0).collect();
                let scales: Vec<_> = (0..rows).map(|r| r as f32 * 0.131 - 0.5).collect();
                let m = matrix(kind, codes.into(), &scales, &table, rows, n).unwrap();
                let x: Vec<_> = (0..8 * n).map(|_| (next() % 2001) as f32 * 0.001 - 1.0).collect();
                for t in 1..=8 {
                    let mut y = vec![-9f32; rows * t];
                    let mut want = y.clone();
                    let job = Job {
                        m: &m,
                        x: &x,
                        t,
                        y: y.as_mut_ptr(),
                    };
                    // SAFETY: output covers all rows, x has eight inputs.
                    let used = unsafe { run(&job, &scales, &table, 1, rows) };
                    assert_eq!(used, rb >= 8 && (t != 1 || !is_trellis(kind)));
                    if !used {
                        continue;
                    }
                    let mut w = vec![0f32; n];
                    for r in 1..rows {
                        let row = m.row(r);
                        decode_table(kind, row, &table, &mut w);
                        for j in 0..t {
                            let d = if t == 1 {
                                dot_row(kind, row, &table, &x[..n])
                            } else {
                                crate::kernels::dot(&w, &x[j * n..][..n])
                            };
                            want[j * rows + r] = d * scales[r];
                        }
                    }
                    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                    assert_eq!(bits(&y), bits(&want), "{kind}, {t} tokens, width {n}");
                }
            }
        }
    }
}
