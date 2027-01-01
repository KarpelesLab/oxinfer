//! Direct channels-last convolution for the large 3x3 layers of an image VAE.
//! A worker keeps three neighboring input rows and produces a row of output.
//! Wide tiles read these rows directly. Projections with few outputs use
//! local scratch for four windows, avoiding a full im2col matrix and repack.

use super::{Conv, timing};
use crate::gpu::ConvGeom;
use crate::kernels::{bf16_to_f32, for_chunks, simd, wide_fn};
use crate::model::Weight;

#[cfg(target_arch = "aarch64")]
mod neon;
#[cfg(target_arch = "x86_64")]
mod x86;

enum Kernel<'a> {
    // RGB or latent inputs use the exact eight-lane dot reduction.
    Input(Vec<f32>),
    // Fewer than eight outputs: the shared matmul uses SIMD dots here too.
    Dots(&'a [u16]),
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    Packed {
        weights: Vec<f32>,
        block: usize,
    },
}

pub(super) fn forward(c: &Conv, x: &[f32], g: ConvGeom, chunk: usize, out: &mut [f32]) -> bool {
    let (h, w, cin, cout) = (g.h, g.w, g.cin, c.cout);
    let Weight::Bf16(weights, _) = &c.lin.w.w else { return false };
    let bias = c.lin.b.as_deref();
    let small_input = matches!(cin, 3 | 4) && cout.is_multiple_of(16);
    // Keep unsupported output widths and alternate reduction orders on the shared path.
    #[cfg(target_arch = "x86_64")]
    if !simd::avx2() {
        return false;
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    if !small_input && cout >= 8 {
        return false;
    }
    #[cfg(target_arch = "aarch64")]
    if crate::kernels::prefill_kernel() == crate::kernels::PrefillGemm::Sme {
        return false;
    }
    // Same padding, or the asymmetric trailing pad of a VAE downsampler.
    let output_shape = match (g.stride, c.pad) {
        (1, (1, 1)) => (h, w),
        (2, (1, 1)) => (h.div_ceil(2), w.div_ceil(2)),
        (2, (0, 1)) => (h / 2, w / 2),
        _ => return false,
    };
    if g.k != 3
        || (g.oh, g.ow) != output_shape
        || g.oh < 16
        || g.ow < 16
        || cin == 0
        || cout == 0
        || (cout >= 8 && !cout.is_multiple_of(16))
        || (!small_input && !cin.is_multiple_of(32))
        || c.lin.lo.is_some()
        || c.lin.w.fold.is_some()
        || c.lin.w.active_lora().is_some()
        || crate::gpu::active().is_some()
    {
        return false;
    }
    let Some(pixels) = g.oh.checked_mul(g.ow) else { return false };
    // Cap packed weights at 16 MiB per call and the three padded rows at
    // 2 MiB per worker. Validate the slices before passing them to a tile.
    let decode_max = crate::kernels::decode_max_tokens();
    if pixels < 1024
        || chunk <= decode_max
        || weights.len() > (16 << 20) / 4
        || h.checked_mul(w).and_then(|n| n.checked_mul(cin)) != Some(x.len())
        || pixels.checked_mul(cout) != Some(out.len())
        || cin.checked_mul(cout).and_then(|n| n.checked_mul(9)) != Some(weights.len())
        || bias.is_some_and(|b| b.len() != cout)
        || 3 * (w + 2) * cin > (2 << 20) / 4
    {
        return false;
    }
    let t = timing::start(timing::CONV);
    let kernel = match cout {
        _ if small_input => Kernel::Input(pack(weights, 9 * cin, 16)),
        1..=7 => Kernel::Dots(weights),
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        _ => {
            #[cfg(target_arch = "aarch64")]
            let block = 16;
            #[cfg(target_arch = "x86_64")]
            let block = if simd::avx512() && cout.is_multiple_of(32) { 32 } else { 16 };
            Kernel::Packed {
                weights: pack(weights, 9 * cin, block),
                block,
            }
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        _ => unreachable!(),
    };
    let stride = (w + 2) * cin;
    let pad = c.pad.0;
    for_chunks(out, g.ow * cout, true, |y, row| {
        let mut input = vec![0f32; 3 * stride];
        for (j, r) in input.chunks_exact_mut(stride).enumerate() {
            let iy = y * g.stride + j;
            if (pad..pad + h).contains(&iy) {
                let start = (iy - pad) * w * cin;
                r[pad * cin..][..w * cin].copy_from_slice(&x[start..][..w * cin]);
            }
        }
        // SAFETY: each padded row covers all input windows, since
        // (ow-1)*stride+3 <= w+2. Output covers one complete row.
        // Weights and bias match cin and cout.
        // Packed blocks use NEON or AVX2 + FMA (AVX-512F for block=32).
        unsafe {
            match &kernel {
                Kernel::Input(w) => small(&input, w, bias, g, cout, row),
                Kernel::Dots(w) => dots(&input, w, bias, g, cout, row),
                #[cfg(target_arch = "aarch64")]
                Kernel::Packed { weights, block } => neon::stripe(&input, weights, bias, g, cout, *block, row),
                #[cfg(target_arch = "x86_64")]
                Kernel::Packed { weights, block } => x86::stripe(&input, weights, bias, g, cout, *block, row),
            }
        }
    });
    drop(t);
    // A tiny final unfold chunk uses the decode dot products, with a different
    // summation order. Recompute just those pixels to keep exactly the same bits.
    let tail = pixels % chunk;
    if !small_input && cout >= 8 && tail != 0 && tail <= decode_max {
        c.unfold_into(x, g, tail, pixels - tail, out);
    }
    true
}

/// [out, 9*cin] bf16 to [out/OC, 9*cin, OC] f32. Transpose in small
/// blocks so the writes stay hot while reading each weight row in order.
fn pack(w: &[u16], k: usize, oc: usize) -> Vec<f32> {
    let mut packed = vec![0f32; w.len()];
    for_chunks(&mut packed, oc * k, w.len() >= 1 << 16, |block, p| {
        let src = &w[block * oc * k..];
        for k0 in (0..k).step_by(32) {
            for i in 0..oc {
                for j in k0..(k0 + 32).min(k) {
                    p[j * oc + i] = bf16_to_f32(src[i * k + j]);
                }
            }
        }
    });
    packed
}

wide_fn!(fn small(x: &[f32], w: &[f32], bias: Option<&[f32]>, g: ConvGeom, cout: usize, out: &mut [f32]) = small_inner);

#[inline(always)]
fn small_inner(x: &[f32], w: &[f32], bias: Option<&[f32]>, g: ConvGeom, cout: usize, out: &mut [f32]) {
    if g.cin == 3 {
        small_row::<3>(x, w, bias, g, cout, out);
    } else {
        small_row::<4>(x, w, bias, g, cout, out);
    }
}

/// For RGB and latent inputs, a 3x3 window has 27 or 36 values. Their
/// matmul uses `kernels::dot`. Keep its eight partial sums and scalar tail,
/// vectorizing over 16 output channels at a time.
#[inline(always)]
fn small_row<const C: usize>(x: &[f32], w: &[f32], bias: Option<&[f32]>, g: ConvGeom, cout: usize, out: &mut [f32]) {
    let stride = (g.w + 2) * C;
    let n = 9 * C;
    for (pixel, dst) in out.chunks_exact_mut(cout).enumerate() {
        let mut input = [0f32; 36];
        for ky in 0..3 {
            let start = ky * stride + pixel * g.stride * C;
            input[ky * 3 * C..][..3 * C].copy_from_slice(&x[start..][..3 * C]);
        }
        for oc in (0..cout).step_by(16) {
            let weights = &w[oc * n..][..16 * n];
            let mut sums = [-0f32; 16];
            for j in 0..8 {
                let mut acc = [0f32; 16];
                for k in 0..n / 8 {
                    let i = k * 8 + j;
                    for lane in 0..16 {
                        acc[lane] += weights[i * 16 + lane] * input[i];
                    }
                }
                for lane in 0..16 {
                    sums[lane] += acc[lane];
                }
            }
            for i in n / 8 * 8..n {
                for lane in 0..16 {
                    sums[lane] += weights[i * 16 + lane] * input[i];
                }
            }
            if let Some(b) = bias {
                for lane in 0..16 {
                    sums[lane] += b[oc + lane];
                }
            }
            dst[oc..][..16].copy_from_slice(&sums);
        }
    }
}

/// RGB and other projections with fewer than eight outputs. Unfold only
/// four pixels at a time in local scratch and consume them immediately.
/// The ordinary GEMM falls back to the same dot products for these rows.
unsafe fn dots(x: &[f32], weights: &[u16], bias: Option<&[f32]>, g: ConvGeom, cout: usize, out: &mut [f32]) {
    let cin = g.cin;
    let stride = (g.w + 2) * cin;
    let n = 9 * cin;
    let mut pixels = vec![0f32; 4 * n];
    for (i, dst) in out.chunks_mut(4 * cout).enumerate() {
        let count = dst.len() / cout;
        for p in 0..count {
            for ky in 0..3 {
                let start = ky * stride + (4 * i + p) * g.stride * cin;
                pixels[p * n + ky * 3 * cin..][..3 * cin].copy_from_slice(&x[start..][..3 * cin]);
            }
        }
        // SAFETY: count is 1..=4, n a multiple of 32. Each output
        // channel has n weights, each input pixel has n activations,
        // and dst covers exactly count times cout disjoint elements.
        unsafe { simd::block_tc(weights.as_ptr(), n, pixels.as_ptr(), dst.as_mut_ptr(), cout, 0, cout, 0, count) };
    }
    if let Some(b) = bias {
        for pixel in out.chunks_exact_mut(cout) {
            for (v, &add) in pixel.iter_mut().zip(b) {
                *v += add;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sd::ops::Rng;

    fn compare(h: usize, w: usize, cin: usize, cout: usize, bias: bool, tail: usize, (stride, pad): (usize, usize)) {
        #[cfg(target_arch = "x86_64")]
        if !simd::avx2() {
            return;
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        if cout >= 8 && !matches!(cin, 3 | 4) {
            return;
        }
        #[cfg(target_arch = "aarch64")]
        if crate::kernels::prefill_kernel() == crate::kernels::PrefillGemm::Sme {
            return;
        }
        crate::gpu::on_cpu(|| {
            let mut rng = Rng::new(724);
            let input = rng.normals(h * w * cin);
            let weights = rng.normals(cout * 9 * cin);
            let c = Conv::from_kernel(&weights, cout, cin, 3, bias.then(|| rng.normals(cout)))
                .unwrap()
                .with_padding(pad, 1);
            let g = c.geom(h, w, stride);
            // Reach the decode tail without allocating a full 64 MiB buffer.
            let chunk = g.oh * g.ow - tail;
            let mut direct = vec![f32::NAN; g.oh * g.ow * cout];
            assert!(forward(&c, &input, g, chunk, &mut direct));
            let mut reference = vec![0.; direct.len()];
            c.unfold_into(&input, g, chunk, 0, &mut reference);
            for (i, (a, b)) in direct.iter().zip(reference).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "{g:?}, {cout} outputs, at {i}: {a} vs {b}");
            }
        })
    }

    #[test]
    fn direct_matches_unfold_including_pixel_and_decode_tails() {
        // Odd widths exercise partial pixel tiles.
        for (h, w, cin, cout, bias, tail) in [
            (32, 35, 3, 48, true, 7),
            (35, 31, 4, 32, false, 0),
            (32, 33, 64, 3, true, 7),
            (37, 29, 32, 1, false, 0),
            (32, 35, 96, 7, true, 13),
            (32, 32, 32, 64, false, 0),
            // A 16-channel block uses AVX2 even on AVX-512 hardware.
            (37, 29, 32, 48, true, 7),
            (32, 33, 64, 16, false, 11),
            (29, 37, 96, 32, true, 7),
            (47, 23, 32, 96, true, 1),
            (17, 61, 64, 32, false, 23),
        ] {
            compare(h, w, cin, cout, bias, tail, (1, 1));
        }
    }

    #[test]
    fn downsample_matches_unfold_for_both_padding_conventions() {
        compare(65, 65, 3, 32, false, 1, (2, 0));
        compare(67, 65, 4, 32, true, 7, (2, 1));
        for (h, w, cout, pad) in [(64, 64, 3, 0), (65, 67, 3, 1), (64, 66, 32, 0), (65, 69, 16, 1), (65, 69, 32, 0)] {
            compare(h, w, 32, cout, true, 5, (2, pad));
        }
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
            assert!(!forward(&c, &x, c.geom(32, 32, 3), 1024, &mut out));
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
