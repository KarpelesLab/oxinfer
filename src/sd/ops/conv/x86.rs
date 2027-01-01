//! Direct x86 tiles for 16 or 32 output channels.

use crate::gpu::ConvGeom;
use std::arch::x86_64::*;

/// Requires AVX2 + FMA, and AVX-512F for block=32. Input covers g.k
/// (g.w + g.k - 1) x cin rows, weights are packed into 16 or 32 output channels,
/// bias is absent or has cout entries and out is a g.ow x cout row.
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn stripe(x: &[f32], packed: &[f32], bias: Option<&[f32]>, g: ConvGeom, cout: usize, block: usize, out: &mut [f32]) {
    let (cin, width) = (g.cin, g.ow);
    let stride = (g.w + g.k - 1) * cin;
    let step = g.stride * cin;
    for oc in (0..cout).step_by(block) {
        let w = &packed[oc * g.k * g.k * cin..];
        let b = bias.map(|b| &b[oc..]);
        let mut i = 0;
        macro_rules! run {
            ($kernel:ident, $n:expr) => {
                while width - i >= $n {
                    // SAFETY: the entire output tile fits and all its
                    // input windows are covered by the padded input rows.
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
            // SAFETY: rows cover (N-1)*step+k*cin, each packed weight row
            // and bias block contains OC lanes, and each output pixel has OC
            // writable lanes starting at its current offset.
            unsafe {
                for ky in 0..g.k {
                    let xp = x.as_ptr().add(ky * stride);
                    let wp = w.as_ptr().add(ky * g.k * cin * OC);
                    for k in 0..g.k * cin {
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
