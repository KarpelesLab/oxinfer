//! LookAtMyQuant table products on x86-64. Decode each group once
//! and share it across the input rows, keeping eight sums per token.
#![allow(unsafe_op_in_unsafe_fn)]

use super::{GgmlType, Job, table_len};
use std::arch::x86_64::*;

#[inline]
fn enabled(kind: GgmlType, n: usize) -> bool {
    crate::kernels::simd::avx2() && n.is_multiple_of(32) && kind.row_bytes(n) >= 8
}

/// Process rows `r0..r1` of a job if its kernel applies. Trellises use
/// AVX2, pairing output rows where AVX-512F is available. Lloyd-Max
/// codes also use AVX-512F for the in-register lookup.
///
/// # Safety
/// As `run_jobs`. `scales` and `table` belong to the job's matrix.
pub(super) unsafe fn run(job: &Job, scales: &[f32], table: &[f32], mut r0: usize, r1: usize) -> bool {
    let kind = job.m.kind;
    if !enabled(kind, job.m.n_in) || job.t == 0 {
        return false;
    }
    assert!(table.len() >= table_len(kind));
    let wide = crate::kernels::simd::avx512();
    use GgmlType::*;
    if wide && job.t > 8 && job.m.n_in <= 4096 && matches!(kind, RTR1 | RTR2 | RTR3 | RTR4) {
        // Leave an odd last row to the unpaired kernel below.
        let end = r1 - (r1 - r0) % 2;
        if r0 < end {
            packed_trellis(job, scales, table, r0, end);
            r0 = end;
        }
        if r0 == r1 {
            return true;
        }
    }
    let mirrored = wide && kind == LM8 && mirrored_lm8(table);
    let run = |c0, c1, r0, r1| {
        macro_rules! go {
            ($tc:literal) => {
                match kind {
                    LM4 if wide => rows16::<4, $tc, false>(job, scales, table, c0, r0, r1),
                    LM5 if wide => rows16::<5, $tc, false>(job, scales, table, c0, r0, r1),
                    LM6 if wide => rows16::<6, $tc, false>(job, scales, table, c0, r0, r1),
                    LM8 if mirrored => rows16::<8, $tc, true>(job, scales, table, c0, r0, r1),
                    LM8 if wide => rows16::<8, $tc, false>(job, scales, table, c0, r0, r1),
                    LM4 => rows8::<4, false, $tc>(job, scales, table, c0, r0, r1),
                    LM5 => rows8::<5, false, $tc>(job, scales, table, c0, r0, r1),
                    LM6 => rows8::<6, false, $tc>(job, scales, table, c0, r0, r1),
                    LM8 => rows8::<8, false, $tc>(job, scales, table, c0, r0, r1),
                    RTR1 if wide => trellis_pairs::<1, $tc>(job, scales, table, c0, r0, r1, &[]),
                    RTR2 if wide => trellis_pairs::<2, $tc>(job, scales, table, c0, r0, r1, &[]),
                    RTR3 if wide => trellis_pairs::<3, $tc>(job, scales, table, c0, r0, r1, &[]),
                    RTR4 if wide => trellis_pairs::<4, $tc>(job, scales, table, c0, r0, r1, &[]),
                    RTR1 => rows8::<1, true, $tc>(job, scales, table, c0, r0, r1),
                    RTR2 => rows8::<2, true, $tc>(job, scales, table, c0, r0, r1),
                    RTR3 => rows8::<3, true, $tc>(job, scales, table, c0, r0, r1),
                    RTR4 => rows8::<4, true, $tc>(job, scales, table, c0, r0, r1),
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

/// The codes run backwards. The highest window ends at bit
/// 7*K + 12 (at most 40). read8 zero-fills at the row end.
#[inline(always)]
unsafe fn trellis8<const K: usize, const PAIR: bool>(src: &[u8], g: usize, table: &[f32]) -> __m256 {
    let bits = read8(src, src.len() - (g + 1) * K);
    let get = |i: usize| {
        let p = table.as_ptr().add(((bits >> (i * K)) & 4095) as usize);
        // Keep eight independent loads. When AVX-512F is enabled LLVM
        // otherwise turns these into a slower vgatherqps on Zen 5.
        if PAIR { p.read_volatile() } else { *p }
    };
    _mm256_setr_ps(get(7), get(6), get(5), get(4), get(3), get(2), get(1), get(0))
}

#[inline(always)]
unsafe fn lookup8<const K: usize, const TR: bool>(src: &[u8], g: usize, table: &[f32]) -> __m256 {
    let p = table.as_ptr();
    if TR {
        return trellis8::<K, false>(src, g, table);
    }
    if K == 6 {
        // Two overlapping four-byte loads cover exactly six bytes.
        let at = src.as_ptr().add(6 * g);
        let lo = at.cast::<u32>().read_unaligned();
        let hi = at.add(2).cast::<u32>().read_unaligned();
        let get = |v: u32, i: usize| *p.add(((v >> i) & 63) as usize);
        return _mm256_setr_ps(
            get(lo, 0),
            get(lo, 6),
            get(lo, 12),
            get(lo, 18),
            get(hi, 8),
            get(hi, 14),
            get(hi, 20),
            get(hi, 26),
        );
    }
    if K == 8 {
        let at = src.as_ptr().add(8 * g);
        let get = |i: usize| *p.add(*at.add(i) as usize);
        return _mm256_setr_ps(get(0), get(1), get(2), get(3), get(4), get(5), get(6), get(7));
    }
    let bits = read8(src, g * K);
    // LM4 and LM5 fit in two and four registers respectively. The
    // low three bits select a level and bits 3 and 4 select a register.
    let ix = if K == 4 {
        _mm256_srlv_epi32(_mm256_set1_epi32(bits as i32), _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28))
    } else {
        let lo = bits as i32;
        let hi = (bits >> 20) as i32;
        _mm256_srlv_epi32(
            _mm256_setr_epi32(lo, lo, lo, lo, hi, hi, hi, hi),
            _mm256_setr_epi32(0, 5, 10, 15, 0, 5, 10, 15),
        )
    };
    let bit3 = _mm256_castsi256_ps(_mm256_slli_epi32::<28>(ix));
    let half = |i: usize| {
        _mm256_blendv_ps(
            _mm256_permutevar8x32_ps(_mm256_loadu_ps(p.add(i)), ix),
            _mm256_permutevar8x32_ps(_mm256_loadu_ps(p.add(i + 8)), ix),
            bit3,
        )
    };
    if K == 4 {
        half(0)
    } else {
        _mm256_blendv_ps(half(0), half(16), _mm256_castsi256_ps(_mm256_slli_epi32::<27>(ix)))
    }
}

/// Build an AVX2 vector per input group. For the 4096-entry
/// trellis, independent loads avoid the cost of vector gathers.
#[target_feature(enable = "avx2")]
unsafe fn rows8<const K: usize, const TR: bool, const TC: usize>(
    job: &Job,
    scales: &[f32],
    table: &[f32],
    c0: usize,
    r0: usize,
    r1: usize,
) {
    let n = job.m.n_in;
    let groups = n / 8;
    let rb = groups * K;
    debug_assert_eq!(rb, job.m.row_bytes());
    for r in r0..r1 {
        let src = &job.m.data[r * rb..(r + 1) * rb];
        let mut sums = [_mm256_setzero_ps(); TC];
        for g in 0..groups {
            let w = lookup8::<K, TR>(src, g, table);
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

/// Popular experts can share each weight lookup between up to 24
/// tokens. Pack their groups of eight input values side by side, so
/// each pair of output rows streams the inputs in one contiguous read.
/// The largest pack occupies 384 KiB per worker.
unsafe fn packed_trellis(job: &Job, scales: &[f32], table: &[f32], r0: usize, r1: usize) {
    use GgmlType::*;
    let n = job.m.n_in;
    // At least nine tokens per tile: a second tile first
    // appears at 25 tokens, split into groups of 12 and 13.
    let tiles = job.t.div_ceil(24);
    super::ROW.with(|buf| {
        let mut buf = buf.borrow_mut();
        if buf.len() < n * 24 {
            *buf = vec![0.0; n * 24];
        }
        for i in 0..tiles {
            let (start, end) = (i * job.t / tiles, (i + 1) * job.t / tiles);
            let t = end - start;
            let x = &job.x[start * n..end * n];
            let packed = &mut buf[..t * n];
            for (g, dst) in packed.chunks_exact_mut(8 * t).enumerate() {
                for (v, row) in dst.as_chunks_mut::<8>().0.iter_mut().zip(x.chunks_exact(n)) {
                    v.copy_from_slice(&row[g * 8..g * 8 + 8]);
                }
            }
            macro_rules! go {
                ($tc:literal) => {
                    match job.m.kind {
                        RTR1 => trellis_pairs::<1, $tc>(job, scales, table, start, r0, r1, packed),
                        RTR2 => trellis_pairs::<2, $tc>(job, scales, table, start, r0, r1, packed),
                        RTR3 => trellis_pairs::<3, $tc>(job, scales, table, start, r0, r1, packed),
                        RTR4 => trellis_pairs::<4, $tc>(job, scales, table, start, r0, r1, packed),
                        _ => unreachable!(),
                    }
                };
            }
            match t {
                9 => go!(9),
                10 => go!(10),
                11 => go!(11),
                12 => go!(12),
                13 => go!(13),
                14 => go!(14),
                15 => go!(15),
                16 => go!(16),
                17 => go!(17),
                18 => go!(18),
                19 => go!(19),
                20 => go!(20),
                21 => go!(21),
                22 => go!(22),
                23 => go!(23),
                24 => go!(24),
                _ => unreachable!(),
            }
        }
    });
}

/// Broadcast each group of eight inputs over a pair of output rows.
/// Each half keeps its own eight accumulators in the AVX2 kernel's
/// order. A final unpaired row uses the ordinary eight-lane path.
#[target_feature(enable = "avx2,avx512f")]
unsafe fn trellis_pairs<const K: usize, const TC: usize>(
    job: &Job,
    scales: &[f32],
    table: &[f32],
    c0: usize,
    mut r: usize,
    r1: usize,
    packed: &[f32],
) {
    let n = job.m.n_in;
    let groups = n / 8;
    let rb = groups * K;
    let one = job.t == 1 || job.independent;
    if TC > 8 {
        debug_assert_eq!(packed.len(), TC * n);
        debug_assert!((r1 - r).is_multiple_of(2));
    }
    while r + 1 < r1 {
        let src = &job.m.data[r * rb..(r + 2) * rb];
        let (left, right) = src.split_at(rb);
        let mut sums = [_mm512_setzero_ps(); TC];
        for g in 0..groups {
            let u = trellis8::<K, true>(left, g, table);
            let v = trellis8::<K, true>(right, g, table);
            let w = _mm512_castsi512_ps(_mm512_inserti64x4::<1>(
                _mm512_castsi256_si512(_mm256_castps_si256(u)),
                _mm256_castps_si256(v),
            ));
            for (j, a) in sums.iter_mut().enumerate() {
                let row = if TC > 8 {
                    packed.as_ptr().add((g * TC + j) * 8)
                } else {
                    job.x.as_ptr().add((c0 + j) * n + 8 * g)
                };
                let x = _mm512_castsi512_ps(_mm512_broadcast_i64x4(_mm256_loadu_si256(row.cast())));
                *a = _mm512_add_ps(*a, _mm512_mul_ps(w, x));
            }
        }
        for (j, &a) in sums.iter().enumerate() {
            store_pair(job, scales, c0 + j, r, a, one);
        }
        r += 2;
    }
    if TC <= 8 && r < r1 {
        rows8::<K, true, TC>(job, scales, table, c0, r, r1);
    }
}

/// Reduce each half independently and scale by its own output row.
#[inline(always)]
unsafe fn store_pair(job: &Job, scales: &[f32], token: usize, row: usize, a: __m512, one: bool) {
    let dst = job.y.add(token * job.m.n_out + row);
    let lo = _mm512_castps512_ps256(a);
    let hi = _mm256_castsi256_ps(_mm512_extracti64x4_epi64::<1>(_mm512_castps_si512(a)));
    *dst = reduce(lo, one) * scales[row];
    *dst.add(1) = reduce(hi, one) * scales[row + 1];
}

/// Many LM8 tables have two exactly mirrored halves. Check the sign
/// bits too, including those of zeros. A custom table can be asymmetric.
fn mirrored_lm8(table: &[f32]) -> bool {
    table[..128]
        .iter()
        .zip(table[128..256].iter().rev())
        .all(|(a, b)| a.to_bits() ^ (1 << 31) == b.to_bits())
}

/// A sign-extended byte maps 128..255 to -128..-1. Complementing
/// just the negative lanes gives indices 127..0 into the first half.
/// Flip their sign bits after the lookup.
#[inline(always)]
unsafe fn lookup_mirrored(table: *const f32, src: *const u8) -> __m512 {
    let raw = _mm512_cvtepi8_epi32(_mm_loadu_si128(src.cast()));
    let ix = _mm512_xor_si512(raw, _mm512_srai_epi32::<31>(raw));
    let v = lookup::<7>(table, ix);
    let sign = _mm512_and_si512(raw, _mm512_set1_epi32(i32::MIN));
    _mm512_castsi512_ps(_mm512_xor_si512(_mm512_castps_si512(v), sign))
}

#[target_feature(enable = "avx2,avx512f")]
unsafe fn rows16<const K: usize, const TC: usize, const MIRRORED: bool>(
    job: &Job,
    scales: &[f32],
    table: &[f32],
    c0: usize,
    r0: usize,
    r1: usize,
) {
    let n = job.m.n_in;
    let groups = n / 16;
    let rb = groups * 2 * K;
    debug_assert_eq!(rb, job.m.row_bytes());
    let weights = |src: &[u8], g: usize| {
        if MIRRORED {
            debug_assert_eq!(K, 8);
            lookup_mirrored(table.as_ptr(), src.as_ptr().add(g * 16))
        } else {
            lookup::<K>(table.as_ptr(), indices16::<K>(src, g * 2 * K))
        }
    };
    // Each half of an accumulator holds the same eight sums as
    // rows8, for two output rows at once. Keep a few pairs in flight
    // so each input broadcast feeds more than one product. Leave
    // registers for LM8's larger table and for more tokens.
    let pairs = if TC <= 4 && K <= 6 {
        4
    } else if TC <= 6 {
        2
    } else {
        1
    };
    let one = job.t == 1 || job.independent;
    let mut r = r0;
    while r + 2 * pairs <= r1 {
        let rows = &job.m.data[r * rb..(r + 2 * pairs) * rb];
        let mut sums = [[_mm512_setzero_ps(); TC]; 4];
        for g in 0..groups {
            for (p, pair) in sums[..pairs].iter_mut().enumerate() {
                let (first, second) = rows[2 * p * rb..(2 * p + 2) * rb].split_at(rb);
                let u = weights(first, g);
                let v = weights(second, g);
                // Join the low halves, then the high halves. Adding
                // them in this order preserves each lane's rounding.
                let lo = _mm512_shuffle_f32x4::<0x44>(u, v);
                let hi = _mm512_shuffle_f32x4::<0xee>(u, v);
                for (j, a) in pair.iter_mut().enumerate() {
                    let ptr = job.x.as_ptr().add((c0 + j) * n + 16 * g);
                    let x0 = _mm512_castsi512_ps(_mm512_broadcast_i64x4(_mm256_loadu_si256(ptr.cast())));
                    let x1 = _mm512_castsi512_ps(_mm512_broadcast_i64x4(_mm256_loadu_si256(ptr.add(8).cast())));
                    *a = _mm512_add_ps(*a, _mm512_mul_ps(lo, x0));
                    *a = _mm512_add_ps(*a, _mm512_mul_ps(hi, x1));
                }
            }
        }
        for (p, pair) in sums[..pairs].iter().enumerate() {
            let row = r + 2 * p;
            for (j, &a) in pair.iter().enumerate() {
                store_pair(job, scales, c0 + j, row, a, one);
            }
        }
        r += 2 * pairs;
    }
    // Short blocks and any trailing rows.
    for r in r..r1 {
        let src = &job.m.data[r * rb..(r + 1) * rb];
        let mut sums = [_mm256_setzero_ps(); TC];
        for g in 0..groups {
            let w = weights(src, g);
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

/// Sixteen adjacent codes. Only the low K bits of each lane are used
/// by lookup. A nibble group needs eight bytes. For LM5 or LM6, take
/// the last group from the row's final 16-byte window if necessary.
#[inline(always)]
unsafe fn indices16<const K: usize>(src: &[u8], start: usize) -> __m512i {
    let p = src.as_ptr().add(start);
    if K == 8 {
        return _mm512_cvtepu8_epi32(_mm_loadu_si128(p.cast()));
    }
    let bytes = if K == 4 {
        _mm_loadu_si64(p)
    } else if start + 16 <= src.len() {
        _mm_loadu_si128(p.cast())
    } else {
        // At least two groups per row (32 columns). The final ten
        // or twelve bytes can always be loaded with this overlap.
        debug_assert!(start >= 2 * K);
        if K == 5 {
            _mm_srli_si128::<6>(_mm_loadu_si128(p.sub(6).cast()))
        } else {
            _mm_srli_si128::<4>(_mm_loadu_si128(p.sub(4).cast()))
        }
    };
    // Gather one word per four codes. LM5's second and fourth words
    // each start half a byte early, so add four to their shifts.
    let bytes_of_words: [u8; 16] = std::array::from_fn(|i| (i / 4 * K / 2 + i % 4) as u8);
    let shifts: [u32; 16] = std::array::from_fn(|i| (i % 4 * K + (i / 4 * K % 2) * 4) as u32);
    let parts = _mm_shuffle_epi8(bytes, _mm_loadu_si128(bytes_of_words.as_ptr().cast()));
    let order = _mm512_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3);
    let v = _mm512_permutexvar_epi32(order, _mm512_castsi128_si512(parts));
    _mm512_srlv_epi32(v, _mm512_loadu_si512(shifts.as_ptr().cast()))
}

/// One token has the reduction of `dot_row`. Several have that of
/// `kernels::dot`, which adds the eight lanes from left to right.
#[inline(always)]
unsafe fn reduce(a: __m256, one: bool) -> f32 {
    let mut v = [0f32; 8];
    _mm256_storeu_ps(v.as_mut_ptr(), a);
    if one { super::sum_lanes(v) } else { v.iter().sum() }
}

/// Expand a packed row directly to scaled floats for the prompt GEMM
/// and token embedding lookup with the same decoders as the dot products.
pub(super) fn decode(kind: GgmlType, src: &[u8], scale: f32, table: &[f32], y: &mut [f32]) -> bool {
    let n = y.len();
    if !enabled(kind, n) {
        return false;
    }
    let wide = crate::kernels::simd::avx512();
    assert!(src.len() >= kind.row_bytes(n));
    assert!(table.len() >= table_len(kind));
    use GgmlType::*;
    // SAFETY: enabled checks the instruction set, minimum row length
    // and whole groups. src contains all codes for y, and each masked
    // index is below the table length checked above.
    unsafe {
        match kind {
            LM4 if wide => decode_lm::<4>(src, scale, table, y),
            LM5 if wide => decode_lm::<5>(src, scale, table, y),
            LM6 if wide => decode_lm::<6>(src, scale, table, y),
            LM8 if wide => decode_lm::<8>(src, scale, table, y),
            LM4 => decode8::<4, false>(src, scale, table, y),
            LM5 => decode8::<5, false>(src, scale, table, y),
            LM6 => decode8::<6, false>(src, scale, table, y),
            LM8 => decode8::<8, false>(src, scale, table, y),
            RTR1 => decode8::<1, true>(src, scale, table, y),
            RTR2 => decode8::<2, true>(src, scale, table, y),
            RTR3 => decode8::<3, true>(src, scale, table, y),
            RTR4 => decode8::<4, true>(src, scale, table, y),
            _ => return false,
        }
    }
    true
}

#[target_feature(enable = "avx2,avx512f")]
unsafe fn decode_lm<const K: usize>(src: &[u8], scale: f32, table: &[f32], y: &mut [f32]) {
    let sc = _mm512_set1_ps(scale);
    for g in 0..y.len() / 16 {
        let ix = indices16::<K>(src, g * 2 * K);
        let w = lookup::<K>(table.as_ptr(), ix);
        _mm512_storeu_ps(y.as_mut_ptr().add(g * 16), _mm512_mul_ps(w, sc));
    }
}

#[target_feature(enable = "avx2")]
unsafe fn decode8<const K: usize, const TR: bool>(src: &[u8], scale: f32, table: &[f32], y: &mut [f32]) {
    let sc = _mm256_set1_ps(scale);
    let groups = y.len() / 8;
    // The trellis decoder counts backwards from the end of the row,
    // including the skipped groups retained for window overlap.
    let skip = if TR { src.len() / K - groups } else { 0 };
    for g in 0..groups {
        let w = lookup8::<K, TR>(src, skip + g, table);
        _mm256_storeu_ps(y.as_mut_ptr().add(g * 8), _mm256_mul_ps(w, sc));
    }
}

#[cfg(test)]
mod tests {
    use super::super::{decode_table, dot_row, matrix};
    use super::*;
    use crate::quant::PageVec;

    #[test]
    fn mirrored_lm8_accepts_only_exact_opposites() {
        let mut table = [0f32; 256];
        for i in 0..128 {
            table[i] = -(i as f32 * 0.125);
            table[255 - i] = -table[i];
        }
        assert!(mirrored_lm8(&table));
        if crate::kernels::simd::avx512() {
            // Check the bits directly, including the two signs of zero.
            for first in (0..256).step_by(16) {
                let bytes: [u8; 16] = std::array::from_fn(|i| (first + i) as u8);
                let mut lanes = [0f32; 16];
                // SAFETY: AVX-512F was detected, the table has 256
                // entries, and both vectors contain 16 elements.
                unsafe {
                    let v = lookup_mirrored(table.as_ptr(), bytes.as_ptr());
                    _mm512_storeu_ps(lanes.as_mut_ptr(), v);
                }
                for (i, v) in lanes.into_iter().enumerate() {
                    assert_eq!(v.to_bits(), table[first + i].to_bits());
                }
            }
        }
        table[255] = -0.0;
        assert!(!mirrored_lm8(&table));
        table[255] = 0.0;
        table[161] = f32::from_bits(table[161].to_bits() + 1);
        assert!(!mirrored_lm8(&table));
    }

    #[test]
    fn wide_rows_match_portable_bit_for_bit() {
        use GgmlType::*;
        let mut seed = 0x1234_5678u64;
        let mut next = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 32) as u32
        };
        // Starting at row 1 leaves a full eight-row block, three
        // additional pairs and an odd tail.
        let rows = 16;
        for kind in [LM4, LM5, LM6, LM8, RTR1, RTR2, RTR3, RTR4] {
            for n in [32, 64, 96, 512, 2048, 16384] {
                let rb = kind.row_bytes(n);
                let mut codes = PageVec::<u8>::zeroed(rb * rows);
                for v in codes.iter_mut() {
                    *v = next() as u8;
                }
                codes[rb..2 * rb].fill(255);
                let mut table: Vec<_> = (0..table_len(kind)).map(|_| (next() % 2001) as f32 * 0.001 - 1.0).collect();
                // Exercise both the unrestricted and symmetric LM8 lookups.
                if kind == LM8 && n == 512 {
                    for i in 0..128 {
                        table[255 - i] = -table[i];
                    }
                }
                let scales: Vec<_> = (0..rows).map(|r| r as f32 * 0.131 - 0.5).collect();
                let m = matrix(kind, codes.into(), &scales, &table, rows, n).unwrap();
                let mut got = vec![0f32; n];
                let mut want = vec![0f32; n];
                for (r, &scale) in scales.iter().enumerate() {
                    let row = m.row(r);
                    let used = decode(kind, row, scale, &table, &mut got);
                    assert_eq!(used, crate::kernels::simd::avx2() && rb >= 8);
                    if used {
                        decode_table(kind, row, &table, &mut want);
                        for (a, b) in got.iter().zip(&want) {
                            assert_eq!(a.to_bits(), (b * scale).to_bits(), "{kind}, width {n}, row {r}");
                        }
                    }
                }
                let x: Vec<_> = (0..25 * n).map(|_| (next() % 2001) as f32 * 0.001 - 1.0).collect();
                for (t, independent) in (1..=25).flat_map(|t| [(t, false), (t, true)]) {
                    // Cover every packed width and a split tile at 512.
                    if n != 512 && t > 9 && !matches!(t, 15..=17 | 25) {
                        continue;
                    }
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
                    let expected = crate::kernels::simd::avx2() && rb >= 8;
                    assert_eq!(used, expected);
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
