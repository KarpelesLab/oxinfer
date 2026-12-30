//! Top-k positions for sparse attention indexers. Find the score at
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
