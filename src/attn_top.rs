//! Top-k positions for sparse attention and draft refinement. Find the score at
//! the cutoff, then make one pass in position order to emit everything
//! above it and just enough equal scores to break ties by position.

/// The `k` highest scores (`f32::total_cmp`, ties to the lower
/// position), returned in ascending position order.
pub(crate) fn top_positions(scores: &[f32], k: usize) -> Vec<u32> {
    let n = scores.len();
    if k >= n {
        return (0..n as u32).collect();
    }
    if k == 0 {
        return Vec::new();
    }
    #[cfg(target_arch = "aarch64")]
    if n >= 384 && n <= u32::MAX as usize {
        return neon::select(scores, k);
    }
    let mut keys: Vec<i32> = scores.iter().map(|&x| key(x)).collect();
    #[cfg(target_arch = "x86_64")]
    if n >= 384 && crate::kernels::simd::avx512() {
        // SAFETY: AVX-512F checked above and 0 < k < n.
        return unsafe { wide::select(&mut keys, scores, k) };
    }
    let (cut, ties) = threshold(&mut keys, k);
    let mut out = Vec::with_capacity(k);
    append(&mut out, scores, 0, cut, ties);
    out
}

/// Signed integer ordered as `f32::total_cmp`, including both zeros.
#[inline]
fn key(x: f32) -> i32 {
    let bits = x.to_bits() as i32;
    bits ^ (((bits >> 31) as u32 >> 1) as i32)
}

/// Cutoff and number of positions at the cutoff to keep. Every
/// strictly greater score lies among the first k-1 elements.
fn threshold(keys: &mut [i32], k: usize) -> (i32, usize) {
    let (first, &mut cut, _) = keys.select_nth_unstable_by(k - 1, |a, b| b.cmp(a));
    let ties = 1 + first.iter().filter(|&&x| x == cut).count();
    (cut, ties)
}

fn append(out: &mut Vec<u32>, scores: &[f32], base: usize, cut: i32, mut ties: usize) {
    for (i, &x) in scores.iter().enumerate() {
        let kx = key(x);
        if kx > cut {
            out.push((base + i) as u32);
        } else if kx == cut && ties > 0 {
            ties -= 1;
            out.push((base + i) as u32);
        }
    }
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use super::{append, key, threshold};
    use std::arch::aarch64::*;

    // Byte indices to retain the set lanes of each four-bit mask, in order.
    const LANES: [[u8; 16]; 16] = {
        let mut table = [[255; 16]; 16];
        let mut mask = 0;
        while mask < 16 {
            let mut lane = 0;
            let mut dst = 0;
            while lane < 4 {
                if mask & (1 << lane) != 0 {
                    let mut j = 0;
                    while j < 4 {
                        table[mask][dst] = (4 * lane + j) as u8;
                        dst += 1;
                        j += 1;
                    }
                }
                lane += 1;
            }
            mask += 1;
        }
        table
    };

    #[inline(always)]
    fn ordered(block: &[f32; 4]) -> int32x4_t {
        // SAFETY: NEON is baseline on aarch64. Four scores, transformed as in key().
        unsafe {
            let x = vreinterpretq_s32_f32(vld1q_f32(block.as_ptr()));
            let sign = vreinterpretq_u32_s32(vshrq_n_s32::<31>(x));
            veorq_s32(x, vreinterpretq_s32_u32(vshrq_n_u32::<1>(sign)))
        }
    }

    #[inline(always)]
    fn pack(mask: uint32x4_t, x: uint32x4_t) -> (uint32x4_t, usize) {
        // Each true lane contributes its bit and 16, giving the mask
        // and the number of selected lanes with one horizontal sum.
        // SAFETY: NEON. Both tables contain at least 16 bytes.
        unsafe {
            let m = vaddvq_u32(vandq_u32(mask, vld1q_u32([17, 18, 20, 24].as_ptr()))) as usize;
            let lanes = vld1q_u8(LANES[m & 15].as_ptr());
            let items = vqtbl1q_u8(vreinterpretq_u8_u32(x), lanes);
            (vreinterpretq_u32_u8(items), m >> 4)
        }
    }

    /// Positions above and equal to `pivot` in a block of 16 scores.
    /// Work in the signed integer ordering of f32::total_cmp, including
    /// signed zeros and NaNs. Pack both comparisons into a single sum.
    #[inline(always)]
    fn masks(v: &[f32; 16], pivot: i32) -> (u32, u32) {
        // SAFETY: NEON is baseline on aarch64, the table contains four bit weights.
        unsafe {
            let mut mask = vdupq_n_u32(0);
            let mut bit = vld1q_u32([1, 2, 4, 8].as_ptr());
            for block in v.as_chunks::<4>().0 {
                let order = ordered(block);
                let gt = vandq_u32(vcgtq_s32(order, vdupq_n_s32(pivot)), bit);
                let eq = vandq_u32(vceqq_s32(order, vdupq_n_s32(pivot)), bit);
                mask = vorrq_u32(mask, vorrq_u32(gt, vshlq_n_u32::<16>(eq)));
                bit = vshlq_n_u32::<4>(bit);
            }
            let bits = vaddvq_u32(mask);
            (bits & 0xffff, bits >> 16)
        }
    }

    fn cutoff(scores: &[f32], k: usize) -> (i32, usize) {
        let n = scores.len();
        let mut keys = Vec::<i32>::with_capacity(n);
        if n > 2048 && k <= n / 4 {
            // Aim below the requested score so only a small fraction
            // of keys need partitioning. A miss costs one extra pass.
            const S: usize = 129;
            let mut sample: [i32; S] = std::array::from_fn(|i| key(scores[(2 * i + 1) * n / (2 * S)]));
            let rank = k * S / n;
            let pivot = *sample.select_nth_unstable_by(rank + 4 + rank / 2, |a, b| b.cmp(a)).1;
            let (blocks, rest) = scores.as_chunks::<4>();
            // SAFETY: NEON. Each block contributes at most four keys,
            // so there is space for one full store before every block.
            let mut ties = unsafe {
                let t = vdupq_n_s32(pivot);
                let mut eq = vdupq_n_u32(0);
                for block in blocks {
                    let x = ordered(block);
                    let (items, count) = pack(vcgtq_s32(x, t), vreinterpretq_u32_s32(x));
                    eq = vsubq_u32(eq, vceqq_s32(x, t));
                    vst1q_u32(keys.spare_capacity_mut().as_mut_ptr().cast(), items);
                    keys.set_len(keys.len() + count);
                }
                vaddvq_u32(eq) as usize
            };
            for &s in rest {
                let x = key(s);
                if x > pivot {
                    keys.push(x);
                } else if x == pivot {
                    ties += 1;
                }
            }
            if keys.len() >= k {
                return threshold(&mut keys, k);
            }
            if keys.len() + ties >= k {
                return (pivot, k - keys.len());
            }
            keys.clear();
        }
        keys.extend(scores.iter().map(|&x| key(x)));
        threshold(&mut keys, k)
    }

    pub(super) fn select(scores: &[f32], k: usize) -> Vec<u32> {
        let (cut, mut ties) = cutoff(scores, k);
        // At most one in sixteen scores survives on average. Skip
        // complete groups with no winners and append only set bits.
        if k <= scores.len() / 16 {
            let (blocks, rest) = scores.as_chunks::<16>();
            let mut out = Vec::with_capacity(k);
            for (i, v) in blocks.iter().enumerate() {
                let (mut bits, mut equal) = masks(v, cut);
                while equal != 0 && ties > 0 {
                    // Keep ties at the lowest positions first.
                    bits |= equal & equal.wrapping_neg();
                    equal &= equal - 1;
                    ties -= 1;
                }
                while bits != 0 {
                    out.push((16 * i + bits.trailing_zeros() as usize) as u32);
                    bits &= bits - 1;
                }
            }
            append(&mut out, rest, blocks.len() * 16, cut, ties);
            debug_assert_eq!(out.len(), k);
            return out;
        }
        let (blocks, rest) = scores.as_chunks::<4>();
        let mut out = Vec::<u32>::with_capacity(k + 4);
        // SAFETY: NEON. Store four lanes only where four spare slots
        // remain, making the selected prefix visible to the caller.
        unsafe {
            let mut idx = vld1q_u32([0, 1, 2, 3].as_ptr());
            let t = vdupq_n_s32(cut);
            for (i, block) in blocks.iter().enumerate() {
                let x = ordered(block);
                if ties != 0 && vmaxvq_u32(vceqq_s32(x, t)) != 0 {
                    for (j, &s) in block.iter().enumerate() {
                        let v = key(s);
                        if v > cut || (v == cut && ties != 0) {
                            out.push((4 * i + j) as u32);
                            ties -= (v == cut) as usize;
                        }
                    }
                } else {
                    let (items, count) = pack(vcgtq_s32(x, t), idx);
                    assert!(out.len() <= k);
                    vst1q_u32(out.spare_capacity_mut().as_mut_ptr().cast(), items);
                    out.set_len(out.len() + count);
                }
                idx = vaddq_u32(idx, vdupq_n_u32(4));
            }
        }
        append(&mut out, rest, blocks.len() * 4, cut, ties);
        debug_assert_eq!(out.len(), k);
        out
    }
}

#[cfg(target_arch = "x86_64")]
mod wide {
    use super::{append, threshold};
    use std::arch::x86_64::*;

    /// Partition into higher, equal and lower scores. The middle is
    /// discarded, so we only write the two outer groups. Return the
    /// end of the higher group and the start of the lower one.
    #[inline(always)]
    unsafe fn partition(keys: &mut [i32], pivot: i32) -> (usize, usize) {
        let n = keys.len();
        debug_assert!(n >= 32);
        let rem = n % 16;
        let mut extra = [0i32; 16];
        extra[..rem].copy_from_slice(&keys[16..16 + rem]);
        let (mut hi, mut lo) = (0, n);
        // SAFETY: AVX-512F is enabled by select. Keep two vectors and
        // the remainder aside. Unread keys occupy left..right. There
        // are at least 32 free slots between hi and left plus right
        // and lo. Read from the side with fewer than 16 free slots
        // (either side if both have room), so both ends can always
        // accept a full vector without overwriting unread keys.
        unsafe {
            let head = _mm512_loadu_si512(keys.as_ptr().cast());
            let tail = _mm512_loadu_si512(keys.as_ptr().add(n - 16).cast());
            let (mut left, mut right) = (16 + rem, n - 16);
            let p = _mm512_set1_epi32(pivot);
            for i in 0..n / 16 {
                let x = if i == n / 16 - 1 {
                    head
                } else if i == n / 16 - 2 {
                    tail
                } else if left - hi < 16 {
                    let x = _mm512_loadu_si512(keys.as_ptr().add(left).cast());
                    left += 16;
                    x
                } else {
                    right -= 16;
                    _mm512_loadu_si512(keys.as_ptr().add(right).cast())
                };
                let gt = _mm512_cmpgt_epi32_mask(x, p);
                let lt = _mm512_cmplt_epi32_mask(x, p);
                // Masks are disjoint and together cover at most 16
                // elements. The two stores fit even on the last step.
                lo -= lt.count_ones() as usize;
                _mm512_mask_compressstoreu_epi32(keys.as_mut_ptr().add(hi), gt, x);
                _mm512_mask_compressstoreu_epi32(keys.as_mut_ptr().add(lo), lt, x);
                hi += gt.count_ones() as usize;
                debug_assert!(hi <= lo);
            }
            debug_assert_eq!(left, right);
        }
        for &x in &extra[..rem] {
            if x > pivot {
                keys[hi] = x;
                hi += 1;
            } else if x < pivot {
                lo -= 1;
                keys[lo] = x;
            }
        }
        (hi, lo)
    }

    #[inline(always)]
    unsafe fn cutoff(mut keys: &mut [i32], mut k: usize) -> (i32, usize) {
        // Use an evenly spaced sample to aim near the requested rank.
        // Limit total partition work even for adversarial scores.
        let mut budget = keys.len().saturating_mul(4);
        while keys.len() >= 384 && keys.len() <= budget {
            let n = keys.len();
            budget -= n;
            let mut sample = [0; 17];
            for (i, x) in sample.iter_mut().enumerate() {
                *x = keys[(2 * i + 1) * n / 34];
            }
            let rank = (k - 1) * 17 / n;
            let pivot = *sample.select_nth_unstable_by(rank, |a, b| b.cmp(a)).1;
            // SAFETY: AVX-512F, at least two complete vectors.
            let (hi, lo) = unsafe { partition(keys, pivot) };
            if k <= hi {
                keys = &mut keys[..hi];
            } else if k > lo {
                k -= lo;
                keys = &mut keys[lo..];
            } else {
                return (pivot, k - hi);
            }
        }
        threshold(keys, k)
    }

    /// # Safety
    /// AVX-512F. Keys are the scores in total order and 0 < k < n.
    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn select(keys: &mut [i32], scores: &[f32], k: usize) -> Vec<u32> {
        // SAFETY: feature and k per caller.
        let (cut, mut ties) = unsafe { cutoff(keys, k) };
        let (blocks, rest) = scores.as_chunks::<16>();
        let mut out = Vec::with_capacity(k);
        let mut idx = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
        let t = _mm512_set1_epi32(cut);
        for block in blocks {
            // SAFETY: a complete block of 16 scores.
            let x = unsafe { _mm512_loadu_si512(block.as_ptr().cast()) };
            let b = _mm512_xor_si512(x, _mm512_srli_epi32::<1>(_mm512_srai_epi32::<31>(x)));
            let mut mask = _mm512_cmpgt_epi32_mask(b, t);
            if ties != 0 {
                let eq = _mm512_cmpeq_epi32_mask(b, t);
                let n = eq.count_ones() as usize;
                if n <= ties {
                    mask |= eq;
                    ties -= n;
                } else {
                    // Only the lowest `ties` set bits of eq.
                    let mut skipped = eq;
                    for _ in 0..ties {
                        skipped &= skipped - 1;
                    }
                    mask |= eq ^ skipped;
                    ties = 0;
                }
            }
            let len = out.len() + mask.count_ones() as usize;
            assert!(len <= k);
            // SAFETY: the compressed store writes exactly the checked
            // number of positions to the vector's spare capacity.
            unsafe {
                _mm512_mask_compressstoreu_epi32(out.spare_capacity_mut().as_mut_ptr().cast(), mask, idx);
                out.set_len(len);
            }
            idx = _mm512_add_epi32(idx, _mm512_set1_epi32(16));
        }
        append(&mut out, rest, blocks.len() * 16, cut, ties);
        debug_assert_eq!(out.len(), k);
        out
    }
}

/// Independent sort, including the lower-position tie break.
#[cfg(test)]
pub(crate) fn reference(scores: &[f32], k: usize) -> Vec<u32> {
    let mut idx: Vec<u32> = (0..scores.len() as u32).collect();
    idx.sort_unstable_by(|&a, &b| scores[b as usize].total_cmp(&scores[a as usize]).then(a.cmp(&b)));
    idx.truncate(k);
    idx.sort_unstable();
    idx
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn draft_candidates_stay_in_vocabulary_order() {
        // A vocabulary with the winning scores scattered over its
        // whole range. Equal scores straddle the cutoff.
        let n = 248_320;
        let scores: Vec<_> = (0..n).map(|i| ((i * 31 + 13) % 8191) as f32).collect();
        let ids = top_positions(&scores, 128);
        assert_eq!(ids, reference(&scores, 128));
        assert!(ids.windows(2).all(|pair| pair[0] < pair[1]));
        assert_eq!(top_positions(&scores[..32], 128), (0..32).collect::<Vec<_>>());
    }

    #[test]
    fn a_misleading_sample_still_returns_the_highest_positions() {
        // The samples near each bucket's midpoint all overestimate
        // the cutoff. Most retained scores also tie across blocks.
        for n in 8192..8196 {
            let mut scores: Vec<f32> = (0..n).map(|i| (i % 7) as f32).collect();
            for i in 0..129 {
                scores[(2 * i + 1) * n / 258] = f32::INFINITY;
            }
            for k in [128, 129, 130, 2048] {
                assert_eq!(top_positions(&scores, k), reference(&scores, k));
            }
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn sparse_winners_and_ties_across_the_tail() {
        for n in 4096..4112 {
            // The cutoff ties span several groups of 16. The last
            // positions have higher scores than the tied zeros.
            let mut scores = vec![0.0; n];
            scores[n - 7..].fill(1.0);
            for i in (0..n).step_by(67) {
                scores[i] = 1.0;
            }
            for k in [1, 17, 255, 256, 257] {
                assert_eq!(top_positions(&scores, k), reference(&scores, k));
            }
        }
    }

    #[test]
    fn matches_total_order_across_boundaries_and_all_partition_tails() {
        let mut seed = 17u64;
        let mut next = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 32) as u32
        };
        for n in (380..401).chain([512, 513, 1024, 4097, 65535]) {
            for kind in 0..7 {
                let scores: Vec<_> = (0..n)
                    .map(|i| match kind {
                        // Include arbitrary quiet and signaling NaNs.
                        0 => f32::from_bits(next()),
                        1 => [0.0, -0.0, f32::NAN, 1.0][(next() % 4) as usize],
                        2 => 0.0,
                        3 => i as f32,
                        4 => -(i as f32),
                        5 => i.min(n - i) as f32,
                        _ => (next() % 1024) as f32,
                    })
                    .collect();
                for k in [1, 2, 15, 16, 17, n / 2, n - 1, 512, 2048] {
                    assert_eq!(top_positions(&scores, k), reference(&scores, k), "n={n} k={k} kind={kind}");
                }
            }
        }
    }
}
