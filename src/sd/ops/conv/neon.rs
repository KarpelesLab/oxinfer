//! NEON tiles of four pixels by 16 output channels.

use crate::gpu::ConvGeom;
use std::arch::aarch64::*;

/// x covers g.k padded (g.w + g.k - 1) x cin rows. The weights are packed
/// into groups of 16 output channels. Bias is absent or has cout entries
/// and out is one complete g.ow x cout row.
pub(super) unsafe fn stripe(x: &[f32], packed: &[f32], bias: Option<&[f32]>, g: ConvGeom, cout: usize, block: usize, out: &mut [f32]) {
    debug_assert_eq!(block, 16);
    let step = g.stride * g.cin;
    for oc in (0..cout).step_by(16) {
        let w = &packed[oc * g.k * g.k * g.cin..];
        let b = bias.map(|b| &b[oc..]);
        let mut i = 0;
        macro_rules! run {
            ($n:expr) => {
                while g.ow - i >= $n {
                    // SAFETY: the entire output tile fits and all its
                    // input windows are covered by the padded input rows.
                    unsafe { tile::<$n>(&x[i * step..], w, b, g, cout, &mut out[i * cout + oc..]) };
                    i += $n;
                }
            };
        }
        run!(4);
        run!(2);
        run!(1);
    }
}

/// Accumulate in (ky, kx, ci) order. Load four consecutive input channels
/// per pixel and broadcast one lane at a time across 16 output channels.
#[inline(always)]
unsafe fn tile<const N: usize>(x: &[f32], w: &[f32], bias: Option<&[f32]>, g: ConvGeom, cout: usize, out: &mut [f32]) {
    let step = g.stride * g.cin;
    let stride = (g.w + g.k - 1) * g.cin;
    // SAFETY: each input row holds (N-1)*step+k*cin elements and cin is
    // a multiple of 32. Each weight, bias and output block covers 16 lanes.
    unsafe {
        let mut sums = [[vdupq_n_f32(0.); 4]; N];
        for ky in 0..g.k {
            let xp = x.as_ptr().add(ky * stride);
            let wp = w.as_ptr().add(ky * g.k * g.cin * 16);
            for k in (0..g.k * g.cin).step_by(4) {
                let input: [float32x4_t; N] = std::array::from_fn(|i| vld1q_f32(xp.add(i * step + k)));
                macro_rules! lane {
                    ($lane:literal) => {{
                        let weights: [float32x4_t; 4] = std::array::from_fn(|v| vld1q_f32(wp.add((k + $lane) * 16 + 4 * v)));
                        for i in 0..N {
                            for v in 0..4 {
                                sums[i][v] = vfmaq_laneq_f32::<$lane>(sums[i][v], weights[v], input[i]);
                            }
                        }
                    }};
                }
                lane!(0);
                lane!(1);
                lane!(2);
                lane!(3);
            }
        }
        for i in 0..N {
            for v in 0..4 {
                let mut a = sums[i][v];
                if let Some(b) = bias {
                    a = vaddq_f32(a, vld1q_f32(b.as_ptr().add(v * 4)));
                }
                vst1q_f32(out.as_mut_ptr().add(i * cout + 4 * v), a);
            }
        }
    }
}
