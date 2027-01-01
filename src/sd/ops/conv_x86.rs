//! Direct channels-last convolution for the large 3x3 layers of an image VAE.
//! One worker reads three neighboring rows, producing a row of output. It reuses
//! a pixel in place across overlapping windows instead of unfolding it nine times
//! and then packing that matrix again for GEMM.

use super::{Conv, timing};
use crate::gpu::ConvGeom;
use crate::kernels::{bf16_to_f32, for_chunks, simd};
use crate::model::Weight;
use std::arch::x86_64::*;

pub(super) fn forward(c: &Conv, x: &[f32], g: ConvGeom, chunk: usize, out: &mut [f32]) -> bool {
    let (h, w, cin, cout) = (g.h, g.w, g.cin, c.cout);
    let Weight::Bf16(weights, _) = &c.lin.w.w else { return false };
    let bias = c.lin.b.as_deref();
    // Two vectors of output channels per pixel in the register tile.
    let block = if simd::avx512() && cout.is_multiple_of(32) { 32 } else { 16 };
    // Input widths divisible by 32 take the input-order FMA path in the shared bf16 GEMM.
    // Keep unusual geometries, split weights and small layers on that path.
    if g.k != 3
        || g.stride != 1
        || c.pad != (1, 1)
        || (g.oh, g.ow) != (h, w)
        || h < 16
        || w < 16
        || cin == 0
        || cout == 0
        || !cin.is_multiple_of(32)
        || !cout.is_multiple_of(block)
        || c.lin.lo.is_some()
        || c.lin.w.fold.is_some()
        || c.lin.w.active_lora().is_some()
        || !simd::avx2()
        || crate::gpu::active().is_some()
    {
        return false;
    }
    let Some(pixels) = h.checked_mul(w) else { return false };
    // Cap packed weights at 16 MiB per call and the three padded rows at
    // 2 MiB per worker. Validate the slices before passing them to the tile.
    let decode_max = crate::kernels::decode_max_tokens();
    if pixels < 1024
        || chunk <= decode_max
        || weights.len() > (16 << 20) / 4
        || pixels.checked_mul(cin) != Some(x.len())
        || pixels.checked_mul(cout) != Some(out.len())
        || cin.checked_mul(cout).and_then(|n| n.checked_mul(9)) != Some(weights.len())
        || bias.is_some_and(|b| b.len() != cout)
        || 3 * (w + 2) * cin > (2 << 20) / 4
    {
        return false;
    }
    let t = timing::start(timing::CONV);
    let packed = pack(weights, 9 * cin, block);
    let stride = (w + 2) * cin;
    for_chunks(out, w * cout, true, |y, row| {
        let mut input = vec![0f32; 3 * stride];
        for (j, r) in input.chunks_exact_mut(stride).enumerate() {
            if (1..=h).contains(&(y + j)) {
                let start = (y + j - 1) * w * cin;
                r[cin..][..w * cin].copy_from_slice(&x[start..][..w * cin]);
            }
        }
        // SAFETY: AVX2 + FMA are present (also AVX-512F for block=32).
        // The slices cover full blocks and one halo pixel on either side.
        unsafe { stripe(&input, &packed, bias, g, cout, block, row) };
    });
    drop(t);
    // A tiny final unfold chunk uses the decode dot products, with a different
    // summation order. Recompute just those pixels to keep exactly the same bits.
    let tail = pixels % chunk;
    if tail != 0 && tail <= decode_max {
        c.unfold_into(x, g, tail, pixels - tail, out);
    }
    true
}

/// [out, 9*cin] bf16 to [out/OC, 9*cin, OC] f32. Transpose in small
/// blocks so the writes stay hot while reading each weight row in order.
fn pack(w: &[u16], k: usize, oc: usize) -> Vec<f32> {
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
/// (width + 2) x cin rows, weights are packed into 16 or 32 output channels,
/// bias is absent or has cout entries and out is a width x cout row.
#[target_feature(enable = "avx2,fma")]
unsafe fn stripe(x: &[f32], packed: &[f32], bias: Option<&[f32]>, g: ConvGeom, cout: usize, block: usize, out: &mut [f32]) {
    let (cin, width) = (g.cin, g.w);
    let stride = (width + 2) * cin;
    for oc in (0..cout).step_by(block) {
        let w = &packed[oc * 9 * cin..];
        let b = bias.map(|b| &b[oc..]);
        let mut i = 0;
        macro_rules! run {
            ($kernel:ident, $n:expr) => {
                while width - i >= $n {
                    // SAFETY: the entire output tile fits and the two extra
                    // input pixels needed by the 3x3 windows are in the halo.
                    unsafe { $kernel::<$n>(&x[i * cin..], w, b, cin, cout, stride, &mut out[i * cout + oc..]) };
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
            cin: usize,
            cout: usize,
            stride: usize,
            out: &mut [f32],
        ) {
            const LANES: usize = $lanes;
            const OC: usize = 2 * LANES;
            let mut sums = [[$zero(); 2]; N];
            // SAFETY: each input row covers (N+2)*cin, each packed weight row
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
                            let v = $splat(*xp.add(i * cin + k));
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sd::ops::Rng;

    #[test]
    fn direct_matches_unfold_including_pixel_and_decode_tails() {
        if !simd::avx2() {
            return;
        }
        crate::gpu::on_cpu(|| {
            let mut rng = Rng::new(724);
            // Odd widths exercise the 4- and 1-pixel tiles. Use small unfold chunks
            // to reach the decode tail without allocating a full 64 MiB buffer.
            for (h, w, cin, cout, bias, tail) in [
                (32, 32, 32, 64, false, 0),
                // A 16-channel block uses AVX2 even on AVX-512 hardware.
                (37, 29, 32, 48, true, 7),
                (32, 33, 64, 16, false, 11),
                (29, 37, 96, 32, true, 7),
                (47, 23, 32, 96, true, 1),
                (17, 61, 64, 32, false, 23),
            ] {
                let input = rng.normals(h * w * cin);
                let weights = rng.normals(cout * 9 * cin);
                let c = Conv::from_kernel(&weights, cout, cin, 3, bias.then(|| rng.normals(cout))).unwrap();
                let g = c.geom(h, w, 1);
                let chunk = h * w - tail;
                let mut direct = vec![f32::NAN; h * w * cout];
                assert!(forward(&c, &input, g, chunk, &mut direct));
                let mut reference = vec![0.; direct.len()];
                c.unfold_into(&input, g, chunk, 0, &mut reference);
                for (i, (a, b)) in direct.iter().zip(reference).enumerate() {
                    assert_eq!(a.to_bits(), b.to_bits(), "{h}x{w} {cin} -> {cout} at {i}: {a} vs {b}");
                }
            }
        })
    }

    #[test]
    fn direct_rejects_ineligible_layers_and_short_buffers() {
        crate::gpu::on_cpu(|| {
            let x = vec![0.; 32 * 32 * 32];
            let mut out = vec![1.; x.len()];
            let weights = vec![0.; 32 * 32 * 9];
            let mut c = Conv::from_kernel(&weights, 32, 32, 3, None).unwrap();
            let g = c.geom(32, 32, 1);
            assert!(!forward(&c, &x[1..], g, 1024, &mut out));
            assert!(!forward(&c, &x, g, 1024, &mut out[1..]));
            assert!(!forward(&c, &x, c.geom(32, 32, 2), 1024, &mut out));
            c.lin.b = Some(vec![0.; 31]);
            assert!(!forward(&c, &x, g, 1024, &mut out));
            c.lin.b = None;
            c = c.with_padding(0, 2);
            assert!(!forward(&c, &x, c.geom(32, 32, 1), 1024, &mut out));
            let split = Conv::from_kernel_exact(&weights, 32, 32, 3, None, true).unwrap();
            assert!(!forward(&split, &x, g, 1024, &mut out));
            let exact = Conv::from_f32(&weights, 32, 32, 3, None).unwrap();
            assert!(!forward(&exact, &x, g, 1024, &mut out));
            let unaligned = Conv::from_kernel(&vec![0.; 31 * 32 * 9], 32, 31, 3, None).unwrap();
            assert!(!forward(&unaligned, &x[..32 * 32 * 31], unaligned.geom(32, 32, 1), 1024, &mut out));
            assert!(out.iter().all(|&x| x == 1.0));
        })
    }
}
