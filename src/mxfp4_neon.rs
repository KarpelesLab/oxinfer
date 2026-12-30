//! Mistral 5 and Ergo store adjacent MXFP4 codes in a byte (low nibble first).
//! Decode 32 values at a time. Keep Mistral's eight partial sums and apply
//! the scale after each block, even when several tokens share the weights.

use super::{KVALUES_MXFP4, e8m0_half};
use std::arch::aarch64::*;

/// Doubled E2M1 values including +0 for both zero codes.
const VALUES: crate::quant::neon::NibbleTable = crate::quant::neon::NibbleTable::new(KVALUES_MXFP4);

#[inline(always)]
fn values(codes: &[u8; 16]) -> [float32x4_t; 8] {
    // SAFETY: NEON is part of AArch64. Each vector load reads a complete array.
    unsafe {
        let c = vld1q_u8(codes.as_ptr());
        let low = vandq_u8(c, vdupq_n_u8(15));
        let high = vshrq_n_u8::<4>(c);
        let a = VALUES.lookup(vzip1q_u8(low, high));
        let b = VALUES.lookup(vzip2q_u8(low, high));
        [a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3]]
    }
}

/// An expanded row for the prompt GEMM.
pub(super) fn row(packed: &[u8], scales: &[u8], out: &mut [f32]) {
    for ((codes, &s), o) in packed.as_chunks::<16>().0.iter().zip(scales).zip(out.as_chunks_mut::<32>().0) {
        let d = e8m0_half(s);
        for (w, dst) in values(codes).into_iter().zip(o.as_chunks_mut::<4>().0) {
            // SAFETY: each store writes its four-element chunk.
            unsafe { vst1q_f32(dst.as_mut_ptr(), vmulq_n_f32(w, d)) };
        }
    }
}

/// Put the even inputs before the odd ones within each group of eight.
/// This lets every output row use the low and high nibbles directly.
pub(crate) fn prepare(x: &mut [f32]) {
    assert!(x.len().is_multiple_of(32));
    for group in x.as_chunks_mut::<8>().0 {
        // SAFETY: two four-element vectors cover exactly one group.
        unsafe {
            let p = group.as_mut_ptr();
            let a = vld1q_f32(p);
            let b = vld1q_f32(p.add(4));
            vst1q_f32(p, vuzp1q_f32(a, b));
            vst1q_f32(p.add(4), vuzp2q_f32(a, b));
        }
    }
}

/// Dot one weight row with T token rows, sharing its unpacked vectors.
#[inline(always)]
fn dots<const T: usize>(codes: &[[u8; 16]], scales: &[u8], x: &[f32]) -> [f32; T] {
    let n = scales.len() * 32;
    assert_eq!(x.len(), T * n);
    // SAFETY: block b of token t is in x because b < scales.len() and t < T.
    unsafe {
        let zero = vdupq_n_f32(0.0);
        let mut acc = [[zero; 2]; T];
        for (b, (cs, &s)) in codes.iter().zip(scales).enumerate() {
            let packed = vld1q_u8(cs.as_ptr());
            let even = VALUES.lookup(vandq_u8(packed, vdupq_n_u8(15)));
            let odd = VALUES.lookup(vshrq_n_u8::<4>(packed));
            let d = e8m0_half(s);
            for (t, sums) in acc.iter_mut().enumerate() {
                let xp = x.as_ptr().add(t * n + 32 * b);
                let (mut a, mut b) = (zero, zero);
                for i in 0..4 {
                    a = vfmaq_f32(a, even[i], vld1q_f32(xp.add(8 * i)));
                    b = vfmaq_f32(b, odd[i], vld1q_f32(xp.add(8 * i + 4)));
                }
                sums[0] = vfmaq_n_f32(sums[0], a, d);
                sums[1] = vfmaq_n_f32(sums[1], b, d);
            }
        }
        // Recover the original reduction order. First add lanes 0+4,
        // 2+6 and 1+5, 3+7, then each even pair to the adjacent odd pair.
        acc.map(|[a, b]| {
            let even = vadd_f32(vget_low_f32(a), vget_high_f32(a));
            let odd = vadd_f32(vget_low_f32(b), vget_high_f32(b));
            vaddv_f32(vadd_f32(even, odd))
        })
    }
}

/// One expert's output row for all its tokens, at most four at a time.
/// The inputs have been rearranged once by [`prepare`].
pub(crate) fn dot_rows(packed: &[u8], scales: &[u8], x: &[f32], mut emit: impl FnMut(usize, f32)) {
    let n = scales.len() * 32;
    assert!(n > 0 && packed.len() == scales.len() * 16 && x.len().is_multiple_of(n));
    let codes = packed.as_chunks::<16>().0;
    let mut ti = 0;
    for tile in x.chunks(4 * n) {
        macro_rules! run {
            ($t:literal) => {
                for v in dots::<$t>(codes, scales, tile) {
                    emit(ti, v);
                    ti += 1;
                }
            };
        }
        match tile.len() / n {
            1 => run!(1),
            2 => run!(2),
            3 => run!(3),
            4 => run!(4),
            _ => unreachable!(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn expands_all_mxfp4_codes_and_scales() {
        let packed: Vec<u8> = (0..4096).map(|i| i as u8).collect();
        let scales: Vec<u8> = (0..=255).collect();
        let mut out = vec![0.0; packed.len() * 2];
        row(&packed, &scales, &mut out);
        for (i, &v) in out.iter().enumerate() {
            let code = packed[i / 2] >> (4 * (i % 2)) & 15;
            let expected = KVALUES_MXFP4[code as usize] as f32 * e8m0_half(scales[i / 32]);
            assert_eq!(v.to_bits(), expected.to_bits(), "element {i}");
        }
    }

    #[test]
    fn dot_tiles_preserve_the_eight_lane_sums() {
        for n in [32, 96, 768, 4096] {
            let packed: Vec<u8> = (0..n / 2).map(|i| (71 * i + 33) as u8).collect();
            let scales: Vec<u8> = (0..n / 32).map(|i| (110 + 7 * i % 21) as u8).collect();
            let x: Vec<f32> = (0..9 * n).map(|i| (i * 7919 % 2001) as f32 * 0.001 - 1.0).collect();
            let expected: Vec<f32> = x
                .chunks_exact(n)
                .map(|xr| {
                    let mut acc = [0f32; 8];
                    for (b, &s) in scales.iter().enumerate() {
                        let mut sums = [0f32; 8];
                        for j in 0..32 {
                            let c = packed[b * 16 + j / 2] >> (4 * (j % 2)) & 15;
                            sums[j % 8] = (KVALUES_MXFP4[c as usize] as f32).mul_add(xr[32 * b + j], sums[j % 8]);
                        }
                        for (a, v) in acc.iter_mut().zip(sums) {
                            *a = v.mul_add(e8m0_half(s), *a);
                        }
                    }
                    ((acc[0] + acc[4]) + (acc[1] + acc[5])) + ((acc[2] + acc[6]) + (acc[3] + acc[7]))
                })
                .collect();
            let mut x = x;
            prepare(&mut x);
            for t in 1..=9 {
                let mut count = 0;
                dot_rows(&packed, &scales, &x[..t * n], |i, v| {
                    assert_eq!(i, count);
                    assert_eq!(v.to_bits(), expected[i].to_bits(), "{n} x {t}, row {i}");
                    count += 1;
                });
                assert_eq!(count, t);
            }
        }
    }
}
