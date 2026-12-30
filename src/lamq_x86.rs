//! LookAtMyQuant table products on x86-64. Decode each group once
//! and share it across the input rows, keeping eight sums per token.
#![allow(unsafe_op_in_unsafe_fn)]

use super::{GgmlType, Job, is_trellis, table_len};
use std::arch::x86_64::*;

/// Process rows `r0..r1` of a job if its kernel applies. Trellises use
/// AVX2. Lloyd-Max codes need AVX-512F for the in-register lookup.
///
/// # Safety
/// As `run_jobs`. `scales` and `table` belong to the job's matrix.
pub(super) unsafe fn run(job: &Job, scales: &[f32], table: &[f32], r0: usize, r1: usize) -> bool {
    let kind = job.m.kind;
    let enabled = if is_trellis(kind) {
        crate::kernels::simd::avx2()
    } else {
        crate::kernels::simd::avx512()
    };
    if !enabled || !job.m.n_in.is_multiple_of(32) || job.m.row_bytes() < 8 || job.t == 0 {
        return false;
    }
    assert!(table.len() >= table_len(kind));
    let run = |c0, c1, r0, r1| {
        use GgmlType::*;
        macro_rules! go {
            ($tc:literal) => {
                match kind {
                    LM4 => rows::<4, $tc>(job, scales, table, c0, r0, r1),
                    LM5 => rows::<5, $tc>(job, scales, table, c0, r0, r1),
                    LM6 => rows::<6, $tc>(job, scales, table, c0, r0, r1),
                    LM8 => rows::<8, $tc>(job, scales, table, c0, r0, r1),
                    RTR1 => trellis::<1, $tc>(job, scales, table, c0, r0, r1),
                    RTR2 => trellis::<2, $tc>(job, scales, table, c0, r0, r1),
                    RTR3 => trellis::<3, $tc>(job, scales, table, c0, r0, r1),
                    RTR4 => trellis::<4, $tc>(job, scales, table, c0, r0, r1),
                    _ => unreachable!(),
                }
            };
        }
        crate::kernels::with_cols!(c1 - c0, go);
    };
    if job.t <= crate::kernels::COLS_MAX {
        run(0, job.t, r0, r1);
    } else {
        // A popular expert can receive many rows during prefill. Reuse
        // its packed weights from cache in groups of up to eight inputs.
        // Pass the activation width in bytes to the int8 tiler.
        let bytes = std::mem::size_of::<f32>() * job.m.n_in;
        crate::kernels::col_tiles(job.t, bytes, r0, r1, job.m.row_bytes(), run);
    }
    true
}

/// The 4,096-entry trellis table fits in L1. Load eight entries with
/// independent scalar indices, then multiply by eight inputs at once.
/// Specializing on K keeps each window shift constant. This beats a
/// 16-lane gather on the tested CPU, including for a single token.
#[target_feature(enable = "avx2")]
unsafe fn trellis<const K: usize, const TC: usize>(job: &Job, scales: &[f32], table: &[f32], c0: usize, r0: usize, r1: usize) {
    let n = job.m.n_in;
    let groups = n / 8;
    let rb = groups * K;
    debug_assert_eq!(rb, job.m.row_bytes());
    for r in r0..r1 {
        let src = &job.m.data[r * rb..(r + 1) * rb];
        let mut sums = [_mm256_setzero_ps(); TC];
        for g in 0..groups {
            // The codes run backwards. The highest window ends at
            // bit 7*K+12 (at most 40). read8 zero-fills at the row end.
            let start = (groups - g - 1) * K;
            let bits = read8(src, start);
            let p = table.as_ptr();
            let get = |i: usize| *p.add(((bits >> (i * K)) & 4095) as usize);
            let w = _mm256_setr_ps(get(7), get(6), get(5), get(4), get(3), get(2), get(1), get(0));
            for (j, a) in sums.iter_mut().enumerate() {
                let x = _mm256_loadu_ps(job.x.as_ptr().add((c0 + j) * n + 8 * g));
                *a = _mm256_add_ps(*a, _mm256_mul_ps(w, x));
            }
        }
        for (j, a) in sums.iter().enumerate() {
            *job.y.add((c0 + j) * job.m.n_out + r) = reduce(*a, job.t == 1 || job.independent) * scales[r];
        }
    }
}

#[target_feature(enable = "avx2,avx512f")]
unsafe fn rows<const K: usize, const TC: usize>(job: &Job, scales: &[f32], table: &[f32], c0: usize, r0: usize, r1: usize) {
    let n = job.m.n_in;
    let groups = n / 16;
    let rb = groups * 2 * K;
    debug_assert_eq!(rb, job.m.row_bytes());
    for r in r0..r1 {
        let src = &job.m.data[r * rb..(r + 1) * rb];
        let mut sums = [_mm256_setzero_ps(); TC];
        for g in 0..groups {
            let ix = indices16::<K>(src, g * 2 * K);
            let w = lookup::<K>(table.as_ptr(), ix);
            // The 16 products are independent. Add the first eight and
            // then the other eight into the same lanes, as in dot_row.
            for (j, a) in sums.iter_mut().enumerate() {
                let x = _mm512_loadu_ps(job.x.as_ptr().add((c0 + j) * n + 16 * g));
                let prod = _mm512_mul_ps(w, x);
                *a = _mm256_add_ps(*a, _mm512_castps512_ps256(prod));
                *a = _mm256_add_ps(*a, _mm256_castsi256_ps(_mm512_extracti64x4_epi64::<1>(_mm512_castps_si512(prod))));
            }
        }
        for (j, a) in sums.iter().enumerate() {
            *job.y.add((c0 + j) * job.m.n_out + r) = reduce(*a, job.t == 1 || job.independent) * scales[r];
        }
    }
}

/// The Lloyd-Max table fits in 1 to 16 registers. Pick within groups of 32
/// in parallel and select the group with the remaining bits.
#[inline(always)]
unsafe fn lookup<const K: usize>(p: *const f32, ix: __m512i) -> __m512 {
    if K == 4 {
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

/// Four groups of four codes. Four adjacent codes fit in 32 bits, the
/// full group in one or two 64-bit loads.
#[inline(always)]
unsafe fn indices16<const K: usize>(src: &[u8], start: usize) -> __m512i {
    if K == 8 {
        return _mm512_cvtepu8_epi32(_mm_loadu_si128(src.as_ptr().add(start).cast()));
    }
    let lo = read8(src, start);
    let hi = if K == 4 { lo >> (8 * K) } else { read8(src, start + K) };
    let parts = _mm_setr_epi32(lo as i32, (lo >> (4 * K)) as i32, hi as i32, (hi >> (4 * K)) as i32);
    let order = _mm512_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3);
    let v = _mm512_permutexvar_epi32(order, _mm512_castsi128_si512(parts));
    let k = K as i32;
    let shifts = _mm_setr_epi32(0, k, 2 * k, 3 * k);
    let v = _mm512_srlv_epi32(v, _mm512_broadcast_i32x4(shifts));
    _mm512_and_si512(v, _mm512_set1_epi32((1 << K) - 1))
}

/// One token has the reduction of `dot_row`. Several have that of
/// `kernels::dot`, which adds the eight lanes from left to right.
#[inline(always)]
unsafe fn reduce(a: __m256, one: bool) -> f32 {
    let mut v = [0f32; 8];
    _mm256_storeu_ps(v.as_mut_ptr(), a);
    if one { super::sum_lanes(v) } else { v.iter().sum() }
}

#[cfg(test)]
mod tests {
    use super::super::{decode_table, dot_row, matrix};
    use super::*;
    use crate::quant::PageVec;

    #[test]
    fn wide_rows_match_portable_bit_for_bit() {
        use GgmlType::*;
        let mut seed = 0x1234_5678u64;
        let mut next = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 32) as u32
        };
        let rows = 7;
        for kind in [LM4, LM5, LM6, LM8, RTR1, RTR2, RTR3, RTR4] {
            for n in [32, 64, 96, 512, 2048, 16384] {
                let rb = kind.row_bytes(n);
                let mut codes = PageVec::<u8>::zeroed(rb * rows);
                for v in codes.iter_mut() {
                    *v = next() as u8;
                }
                codes[rb..2 * rb].fill(255);
                let table: Vec<_> = (0..table_len(kind)).map(|_| (next() % 2001) as f32 * 0.001 - 1.0).collect();
                let scales: Vec<_> = (0..rows).map(|r| r as f32 * 0.131 - 0.5).collect();
                let m = matrix(kind, codes.into(), &scales, &table, rows, n).unwrap();
                let x: Vec<_> = (0..25 * n).map(|_| (next() % 2001) as f32 * 0.001 - 1.0).collect();
                for (t, independent) in (1..=9).chain([15, 16, 17, 25]).flat_map(|t| [(t, false), (t, true)]) {
                    // At this width the tiler handles nine tokens as
                    // 1 + 2 + 2 + 2 + 2. Keep the prompt reduction even
                    // in the one-token group.
                    if n == 16384 && t != 9 {
                        continue;
                    }
                    let mut y = vec![-9f32; rows * t];
                    let mut want = y.clone();
                    let job = Job {
                        m: &m,
                        x: &x,
                        t,
                        independent,
                        y: y.as_mut_ptr(),
                    };
                    // SAFETY: output covers all rows, x has at least t inputs.
                    let used = unsafe { run(&job, &scales, &table, 1, rows) };
                    let simd = if is_trellis(kind) {
                        crate::kernels::simd::avx2()
                    } else {
                        crate::kernels::simd::avx512()
                    };
                    assert_eq!(used, rb >= 8 && simd);
                    if !used {
                        continue;
                    }
                    let mut w = vec![0f32; n];
                    for r in 1..rows {
                        let row = m.row(r);
                        decode_table(kind, row, &table, &mut w);
                        for j in 0..t {
                            let d = if t == 1 || independent {
                                dot_row(kind, row, &table, &x[j * n..][..n])
                            } else {
                                crate::kernels::dot(&w, &x[j * n..][..n])
                            };
                            want[j * rows + r] = d * scales[r];
                        }
                    }
                    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                    assert_eq!(bits(&y), bits(&want), "{kind}, {t} tokens, width {n}, independent={independent}");
                }
            }
        }
    }
}
