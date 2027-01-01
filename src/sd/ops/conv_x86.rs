//! Direct channels-last convolution for the large 3x3 layers of an image VAE.
//! One worker reads three neighboring rows, producing a row of output. It reuses
//! a pixel in place across overlapping windows instead of unfolding it nine times
//! and then packing that matrix again for GEMM.

use super::{Conv, timing};
use crate::gpu::ConvGeom;
use crate::kernels::{bf16_to_f32, for_chunks, simd};
use crate::model::Weight;
use std::arch::x86_64::*;

/// Two vectors of output channels for each pixel in the register tile.
const OC: usize = 32;

pub(super) fn forward(c: &Conv, x: &[f32], g: ConvGeom, chunk: usize, out: &mut [f32]) -> bool {
    let (h, w, cin, cout) = (g.h, g.w, g.cin, c.cout);
    let Weight::Bf16(weights, _) = &c.lin.w.w else { return false };
    let bias = c.lin.b.as_deref();
    // Multiples of 32 take the input-order FMA path in the shared bf16 GEMM.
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
        || !cout.is_multiple_of(OC)
        || c.lin.lo.is_some()
        || c.lin.w.fold.is_some()
        || c.lin.w.active_lora().is_some()
        || !simd::avx512()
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
    let packed = pack(weights, 9 * cin);
    let stride = (w + 2) * cin;
    for_chunks(out, w * cout, true, |y, row| {
        let mut input = vec![0f32; 3 * stride];
        for (j, r) in input.chunks_exact_mut(stride).enumerate() {
            if (1..=h).contains(&(y + j)) {
                let start = (y + j - 1) * w * cin;
                r[cin..][..w * cin].copy_from_slice(&x[start..][..w * cin]);
            }
        }
        // SAFETY: AVX-512F is available, the length and alignment checks above
        // ensure full OC blocks and the input has one halo pixel on either side.
        unsafe { stripe(&input, &packed, bias, cin, cout, w, row) };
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
fn pack(w: &[u16], k: usize) -> Vec<f32> {
    let mut packed = vec![0f32; w.len()];
    for_chunks(&mut packed, OC * k, true, |block, p| {
        let src = &w[block * OC * k..];
        for k0 in (0..k).step_by(32) {
            for i in 0..OC {
                for j in k0..k0 + 32 {
                    p[j * OC + i] = bf16_to_f32(src[i * k + j]);
                }
            }
        }
    });
    packed
}

/// Requires AVX-512F, three (width + 2) x cin input rows, 9*cin*cout
/// packed weights, optional cout biases and one width x cout output row.
#[target_feature(enable = "avx512f")]
unsafe fn stripe(x: &[f32], packed: &[f32], bias: Option<&[f32]>, cin: usize, cout: usize, width: usize, out: &mut [f32]) {
    let stride = (width + 2) * cin;
    for oc in (0..cout).step_by(OC) {
        let w = &packed[oc * 9 * cin..];
        let b = bias.map(|b| &b[oc..]);
        let mut i = 0;
        macro_rules! run {
            ($n:expr) => {
                while width - i >= $n {
                    // SAFETY: the entire output tile fits and the two extra
                    // input pixels needed by the 3x3 windows are in the halo.
                    unsafe { tile::<$n>(&x[i * cin..], w, b, cin, cout, stride, &mut out[i * cout + oc..]) };
                    i += $n;
                }
            };
        }
        run!(8);
        run!(4);
        run!(1);
    }
}

/// As stripe, starting at the first input of N adjacent pixels and the
/// first output channel of this OC block. Accumulate in (ky, kx, ci) order.
#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn tile<const N: usize>(x: &[f32], w: &[f32], bias: Option<&[f32]>, cin: usize, cout: usize, stride: usize, out: &mut [f32]) {
    let mut sums = [[_mm512_setzero_ps(); 2]; N];
    // SAFETY: each input row covers (N+2)*cin, each packed weight row
    // and bias block contains OC lanes, and each output pixel has OC
    // writable lanes starting at its current offset.
    unsafe {
        for ky in 0..3 {
            let xp = x.as_ptr().add(ky * stride);
            let wp = w.as_ptr().add(ky * 3 * cin * OC);
            for k in 0..3 * cin {
                let lo = _mm512_loadu_ps(wp.add(k * OC));
                let hi = _mm512_loadu_ps(wp.add(k * OC + 16));
                for i in 0..N {
                    let v = _mm512_set1_ps(*xp.add(i * cin + k));
                    sums[i][0] = _mm512_fmadd_ps(lo, v, sums[i][0]);
                    sums[i][1] = _mm512_fmadd_ps(hi, v, sums[i][1]);
                }
            }
        }
        for i in 0..N {
            for j in 0..2 {
                let mut result = sums[i][j];
                if let Some(b) = bias {
                    result = _mm512_add_ps(result, _mm512_loadu_ps(b.as_ptr().add(16 * j)));
                }
                _mm512_storeu_ps(out.as_mut_ptr().add(i * cout + 16 * j), result);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sd::ops::Rng;

    #[test]
    fn direct_matches_unfold_including_pixel_and_decode_tails() {
        if !simd::avx512() {
            return;
        }
        crate::gpu::on_cpu(|| {
            let mut rng = Rng::new(724);
            // Odd widths exercise the 4- and 1-pixel tiles. Use small unfold chunks
            // to reach the decode tail without allocating a full 64 MiB buffer.
            for (h, w, cin, cout, bias, tail) in [
                (32, 32, 32, 64, false, 0),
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
