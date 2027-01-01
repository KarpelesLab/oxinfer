//! Direct x86 tiles for 16 or 32 output channels.

use crate::gpu::ConvGeom;
use crate::kernels::{bf16_to_f32, for_chunks};
use std::arch::x86_64::*;

/// [out, 9*cin] bf16 to [out/OC, 9*cin, OC] f32. Transpose in small
/// blocks so the writes stay hot while reading each weight row in order.
pub(super) fn pack(w: &[u16], k: usize, oc: usize) -> Vec<f32> {
    let mut packed = vec![0f32; w.len()];
    for_chunks(&mut packed, oc * k, true, |block, p| {
        let src = &w[block * oc * k..];
        for k0 in (0..k).step_by(32) {
            for i in 0..oc {
                for j in k0..k0 + 32 {
                    p[j * oc + i] = bf16_to_f32(src[i * k + j]);
                }
            }
        }
    });
    packed
}

/// Requires AVX2 + FMA, and AVX-512F for block=32. Input covers three
/// (g.w + 2) x cin rows, weights are packed into 16 or 32 output channels,
/// bias is absent or has cout entries and out is a g.ow x cout row.
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn stripe(x: &[f32], packed: &[f32], bias: Option<&[f32]>, g: ConvGeom, cout: usize, block: usize, out: &mut [f32]) {
    let (cin, width) = (g.cin, g.ow);
    let stride = (g.w + 2) * cin;
    let step = g.stride * cin;
    for oc in (0..cout).step_by(block) {
        let w = &packed[oc * 9 * cin..];
        let b = bias.map(|b| &b[oc..]);
        let mut i = 0;
        macro_rules! run {
            ($kernel:ident, $n:expr) => {
                while width - i >= $n {
                    // SAFETY: the entire output tile fits and all its
                    // 3x3 windows are covered by the padded input rows.
                    unsafe { $kernel::<$n>(&x[i * step..], w, b, g, cout, stride, &mut out[i * cout + oc..]) };
                    i += $n;
                }
            };
        }
        if block == 32 {
            run!(avx512, 8);
            run!(avx512, 4);
            run!(avx512, 1);
        } else {
            run!(avx2, 6);
            run!(avx2, 2);
            run!(avx2, 1);
        }
    }
}

macro_rules! tile {
    ($name:ident, $feat:literal, $lanes:literal, $zero:ident, $load:ident, $splat:ident, $fma:ident, $add:ident, $store:ident) => {
        /// As stripe, starting at the first input of N adjacent pixels and the
        /// first output channel of this OC block. Accumulate in (ky, kx, ci) order.
        #[inline]
        #[target_feature(enable = $feat)]
        unsafe fn $name<const N: usize>(
            x: &[f32],
            w: &[f32],
            bias: Option<&[f32]>,
            g: ConvGeom,
            cout: usize,
            stride: usize,
            out: &mut [f32],
        ) {
            const LANES: usize = $lanes;
            const OC: usize = 2 * LANES;
            let cin = g.cin;
            let step = g.stride * cin;
            let mut sums = [[$zero(); 2]; N];
            // SAFETY: rows cover (N-1)*step+3*cin, each packed weight row
            // and bias block contains OC lanes, and each output pixel has OC
            // writable lanes starting at its current offset.
            unsafe {
                for ky in 0..3 {
                    let xp = x.as_ptr().add(ky * stride);
                    let wp = w.as_ptr().add(ky * 3 * cin * OC);
                    for k in 0..3 * cin {
                        let lo = $load(wp.add(k * OC));
                        let hi = $load(wp.add(k * OC + LANES));
                        for i in 0..N {
                            let v = $splat(*xp.add(i * step + k));
                            sums[i][0] = $fma(lo, v, sums[i][0]);
                            sums[i][1] = $fma(hi, v, sums[i][1]);
                        }
                    }
                }
                for i in 0..N {
                    for j in 0..2 {
                        let mut result = sums[i][j];
                        if let Some(b) = bias {
                            result = $add(result, $load(b.as_ptr().add(LANES * j)));
                        }
                        $store(out.as_mut_ptr().add(i * cout + LANES * j), result);
                    }
                }
            }
        }
    };
}

tile!(
    avx512,
    "avx512f",
    16,
    _mm512_setzero_ps,
    _mm512_loadu_ps,
    _mm512_set1_ps,
    _mm512_fmadd_ps,
    _mm512_add_ps,
    _mm512_storeu_ps
);
tile!(
    avx2,
    "avx2,fma",
    8,
    _mm256_setzero_ps,
    _mm256_loadu_ps,
    _mm256_set1_ps,
    _mm256_fmadd_ps,
    _mm256_add_ps,
    _mm256_storeu_ps
);
