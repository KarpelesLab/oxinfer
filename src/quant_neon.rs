//! NEON weight quantization and expansion of 4-bit codes whose table values are small integers.

use super::{QBLOCK, WeightInput, f16_to_f32, f32_to_f16};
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

type Block = [float32x4_t; 8];

#[inline(always)]
fn values<T: WeightInput>(block: &[T; QBLOCK]) -> (Block, f32) {
    // SAFETY: a complete block of four eight-element loads.
    unsafe {
        let p = block.as_ptr();
        let (a, b) = T::load8(p);
        let (c, d) = T::load8(p.add(8));
        let (e, f) = T::load8(p.add(16));
        let (g, h) = T::load8(p.add(24));
        let max = |u, v| vmaxq_f32(vabsq_f32(u), vabsq_f32(v));
        let lo = vmaxq_f32(max(a, b), max(c, d));
        let hi = vmaxq_f32(max(e, f), max(g, h));
        ([a, b, c, d, e, f, g, h], vmaxvq_f32(vmaxq_f32(lo, hi)))
    }
}

/// The scalar quantizers round halfway cases away from zero, including
/// negative values. Saturate while narrowing in case the reciprocal overflowed.
#[inline(always)]
fn pack(v: Block, inv: f32) -> [int8x16_t; 2] {
    // SAFETY: NEON is part of AArch64.
    unsafe {
        let pair = |i: usize| {
            let round = |x| vqmovn_s32(vcvtaq_s32_f32(vmulq_n_f32(x, inv)));
            vqmovn_s16(vcombine_s16(round(v[i]), round(v[i + 1])))
        };
        [vcombine_s8(pair(0), pair(2)), vcombine_s8(pair(4), pair(6))]
    }
}

pub(super) fn q8<T: WeightInput>(row: &[T], q: &mut [i8], scales: &mut [f32]) {
    debug_assert_eq!(row.len(), scales.len() * QBLOCK);
    debug_assert_eq!(row.len(), q.len());
    for ((block, out), d) in row.as_chunks::<QBLOCK>().0.iter().zip(q.as_chunks_mut::<QBLOCK>().0).zip(scales) {
        let (v, peak) = values(block);
        if !peak.is_finite() {
            super::quantize_q8_row(block, out, std::slice::from_mut(d));
            continue;
        }
        *d = peak / 127.;
        let inv = if peak > 0. { 127. / peak } else { 0. };
        // SAFETY: each store writes one half of a 32-element block.
        unsafe {
            for (j, half) in pack(v, inv).into_iter().enumerate() {
                vst1q_s8(out.as_mut_ptr().add(j * 16), vmaxq_s8(half, vdupq_n_s8(-127)));
            }
        }
    }
}

/// For equal magnitudes the first weight chooses the scale's sign.
/// Keep the earliest group in each lane and reduce their absolute indices.
#[inline(always)]
fn first_peak(v: Block, peak: f32) -> usize {
    // SAFETY: four lane indices, loaded together.
    unsafe {
        let mut group = vdupq_n_u32(32);
        for i in (0..8).rev() {
            let mask = vcageq_f32(v[i], vdupq_n_f32(peak));
            group = vbslq_u32(mask, vdupq_n_u32(4 * i as u32), group);
        }
        vminvq_u32(vaddq_u32(group, vld1q_u32([0, 1, 2, 3].as_ptr()))) as usize
    }
}

pub(super) fn q4<T: WeightInput>(row: &[T], q: &mut [u8], scales: &mut [u16]) {
    debug_assert_eq!(row.len(), scales.len() * QBLOCK);
    debug_assert_eq!(row.len(), q.len() * 2);
    for ((block, out), d) in row.as_chunks::<QBLOCK>().0.iter().zip(q.as_chunks_mut::<16>().0).zip(scales) {
        let (v, peak) = values(block);
        if !peak.is_finite() {
            super::quantize_q4_row(block, out, std::slice::from_mut(d));
            continue;
        }
        let vmax = if peak == 0. { 0. } else { block[first_peak(v, peak)].f32() };
        *d = f32_to_f16(vmax / -8.);
        let scale = f16_to_f32(*d);
        let inv = if scale != 0. { 1. / scale } else { 0. };
        // SAFETY: both halves fit in the 16 packed bytes.
        unsafe {
            let [lo, hi] = pack(v, inv).map(|w| {
                let clamped = vmaxq_s8(vdupq_n_s8(-8), vminq_s8(w, vdupq_n_s8(7)));
                vreinterpretq_u8_s8(vaddq_s8(clamped, vdupq_n_s8(8)))
            });
            vst1q_u8(out.as_mut_ptr(), vorrq_u8(lo, vshlq_n_u8::<4>(hi)));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::{quantize_q4_row, quantize_q8_row};

    fn compare<T: WeightInput>(row: &[T]) {
        let blocks = row.len() / QBLOCK;
        let mut bytes = vec![0i8; row.len()];
        let mut scales = vec![0.; blocks];
        quantize_q8_row(row, &mut bytes, &mut scales);
        let mut codes = vec![0i8; row.len()];
        let mut got = vec![0.; blocks];
        q8(row, &mut codes, &mut got);
        assert_eq!(codes, bytes);
        assert!(scales.iter().zip(got).all(|(&x, y)| x.to_bits() == y.to_bits()));

        let mut bytes = vec![0u8; row.len() / 2];
        let mut scales = vec![0u16; blocks];
        quantize_q4_row(row, &mut bytes, &mut scales);
        let mut codes = vec![0u8; row.len() / 2];
        let mut got = vec![0u16; blocks];
        q4(row, &mut codes, &mut got);
        assert_eq!(codes, bytes);
        assert_eq!(got, scales);
    }

    #[test]
    fn quantization_matches_scalar_bit_for_bit() {
        let mut seed = 314159u32;
        let mut row = vec![0.; 257 * QBLOCK];
        for (i, block) in row.as_chunks_mut::<QBLOCK>().0.iter_mut().enumerate() {
            for (j, x) in block.iter_mut().enumerate() {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                *x = match i {
                    0..32 if i == j => -3.,
                    0..32 if i < j => 3.,
                    0..32 => 1.,
                    32 => -0.,
                    33 => f32::from_bits(j as u32),
                    34 => [0., f32::INFINITY, f32::NEG_INFINITY, f32::NAN][j % 4],
                    35 if j == 0 => -8.,
                    35 => (j % 16) as f32 - 7.5,
                    36 if j == 0 => 127.,
                    36 => j as f32 - 15.5,
                    37..64 => f32::from_bits(seed),
                    _ => (seed as i32) as f32 * 1e-10,
                };
            }
        }
        compare(&row);
        compare(&row.iter().map(|x| (x.to_bits() >> 16) as u16).collect::<Vec<_>>());
    }
}
