//! NEON expansion of 4-bit codes whose table values are small integers.

use super::{QBLOCK, f16_to_f32};
use std::arch::aarch64::*;

/// Every signed byte has an exact f32 representation with both low bytes
/// zero. Look up the two high bytes instead of converting each value.
pub(crate) struct NibbleTable([[u8; 16]; 2]);

impl NibbleTable {
    pub(crate) const fn new(values: [i8; 16]) -> Self {
        let mut bytes = [[0; 16]; 2];
        let mut i = 0;
        while i < 16 {
            let v = (values[i] as f32).to_bits();
            bytes[0][i] = (v >> 16) as u8;
            bytes[1][i] = (v >> 24) as u8;
            i += 1;
        }
        Self(bytes)
    }

    /// One value per lane of `indices`, in order.
    #[inline(always)]
    pub(crate) fn lookup(&self, indices: uint8x16_t) -> [float32x4_t; 4] {
        // SAFETY: NEON is part of AArch64. Each load reads a complete array.
        unsafe {
            let lo = vqtbl1q_u8(vld1q_u8(self.0[0].as_ptr()), indices);
            let hi = vqtbl1q_u8(vld1q_u8(self.0[1].as_ptr()), indices);
            let mut out = [vdupq_n_f32(0.0); 4];
            for (j, bytes) in [vzip1q_u8(lo, hi), vzip2q_u8(lo, hi)].into_iter().enumerate() {
                let bits = vreinterpretq_u16_u8(bytes);
                out[2 * j] = vreinterpretq_f32_u32(vshll_n_u16::<16>(vget_low_u16(bits)));
                out[2 * j + 1] = vreinterpretq_f32_u32(vshll_high_n_u16::<16>(bits));
            }
            out
        }
    }
}

/// Native Q4 and MLX affine rows. A half scale times a centered nibble
/// is exact in f32, so the fused addition preserves even tiny offsets.
#[inline(always)]
pub(super) fn expand_q4(q: &[u8; 16], d: u16, bias: f32, out: &mut [f32; QBLOCK]) {
    const Q4: NibbleTable = NibbleTable::new([-8, -7, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7]);
    let scale = f16_to_f32(d);
    // SAFETY: q holds 16 packed bytes and each half writes 16 of the 32 outputs.
    unsafe {
        let v = vld1q_u8(q.as_ptr());
        let halves = [vandq_u8(v, vdupq_n_u8(15)), vshrq_n_u8::<4>(v)];
        for (h, codes) in halves.into_iter().enumerate() {
            for (i, w) in Q4.lookup(codes).into_iter().enumerate() {
                vst1q_f32(out.as_mut_ptr().add(16 * h + 4 * i), vfmaq_n_f32(vdupq_n_f32(bias), w, scale));
            }
        }
    }
}
