//! Sparse indexer scores for Mistral 5 and Qwen4, with contiguous or
//! strided keys. Four positions share a load of a query and two heads
//! share a load of each key.

use std::arch::aarch64::*;

/// Add the weighted ReLU of each dot product in head order. The caller
/// scores the last one to three keys.
pub(crate) fn add(scores: &mut [f32], keys: &[f32], stride: usize, q: &[f32], w: &[f32]) -> usize {
    if w.is_empty() || !w.len().is_multiple_of(2) || scores.len() < 4 {
        return 0;
    }
    assert_eq!(q.len(), w.len() * 128);
    assert!(stride >= 128 && scores.len() - 1 <= keys.len().saturating_sub(128) / stride);
    let groups = scores.as_chunks_mut::<4>().0;
    // SAFETY: NEON is baseline on aarch64. Every query and key has
    // 128 floats and only whole groups of four scores are read or stored.
    unsafe {
        for (pair, weights) in q.as_chunks::<128>().0.as_chunks::<2>().0.iter().zip(w.as_chunks::<2>().0) {
            for (b, group) in groups.iter_mut().enumerate() {
                let mut acc = [[[vdupq_n_f32(0.0); 2]; 4]; 2];
                for i in 0..16 {
                    for j in 0..2 {
                        let at = i * 8 + j * 4;
                        let x = pair.each_ref().map(|row| vld1q_f32(row.as_ptr().add(at)));
                        for p in 0..4 {
                            let k = vld1q_f32(keys.as_ptr().add((4 * b + p) * stride + at));
                            for h in 0..2 {
                                acc[h][p][j] = vaddq_f32(acc[h][p][j], vmulq_f32(x[h], k));
                            }
                        }
                    }
                }
                let mut score = vld1q_f32(group.as_ptr());
                for h in 0..2 {
                    // Each lane now adds one key's eight partial sums
                    // in the same order as kernels::dot.
                    let mut sum = vdupq_n_f32(-0.0);
                    for j in 0..2 {
                        for part in super::transpose4x4(acc[h].map(|p| p[j])) {
                            sum = vaddq_f32(sum, part);
                        }
                    }
                    let relu = vmaxnmq_f32(sum, vdupq_n_f32(0.0));
                    score = vaddq_f32(score, vmulq_n_f32(relu, weights[h]));
                }
                vst1q_f32(group.as_mut_ptr(), score);
            }
        }
    }
    groups.len() * 4
}
