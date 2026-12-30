//! FLUX.1 AutoencoderKL tiling for equirectangular conditioning and output.

use super::{extend_rows, mix};
use crate::flux::vae::Vae;
use crate::sd::ops::Rng;
use anyhow::{Context, Result, ensure};

// Sample size 1024, VAE stride 8, 25% overlap.
const SIDE: usize = 1024;

/// Samples from the masked image's posterior. For wide inputs, combine
/// the tiles' moments *before* sampling and scaling to FLUX latents.
pub(in crate::flux) fn encode(vae: &Vae, rgb: &[f32], h: usize, w: usize, rng: &mut Rng) -> Result<Vec<f32>> {
    let enc = vae.encoder.as_ref().context("FLUX.1 Fill needs the VAE encoder")?;
    let (f, c) = (vae.factor, vae.latent_channels);
    let (lh, lw) = (h / f, w / f);
    let moments = if h <= SIDE && w <= SIDE {
        enc.moments(rgb, h, w).0
    } else {
        assemble(lh, lw, c * 2, SIDE / f, false, |y, x, th, tw| {
            let mut px = Vec::with_capacity(th * f * tw * f * 3);
            for row in rgb[y * f * w * 3..].chunks_exact(w * 3).take(th * f) {
                px.extend_from_slice(&row[x * f * 3..][..tw * f * 3]);
            }
            enc.moments(&px, th * f, tw * f).0
        })?
    };
    ensure!(moments.len() == lh * lw * c * 2, "incompatible VAE encoder dimensions");
    let mut z = Vec::with_capacity(lh * lw * c);
    for p in moments.chunks_exact(c * 2) {
        for (&m, &log_var) in p[..c].iter().zip(&p[c..]) {
            let std = (0.5 * log_var.clamp(-30., 20.)).exp();
            z.push((m + rng.normal() * std - vae.shift_factor) * vae.scaling_factor);
        }
    }
    Ok(z)
}

/// Decode strips covering complete circles, with two extra latent columns
/// to blend across the meridian. Blend pixels before clamping to RGB8.
pub(in crate::flux) fn decode(vae: &Vae, z: &[f32], lh: usize, lw: usize) -> Result<(Vec<f32>, usize, usize)> {
    let (f, c) = (vae.factor, vae.latent_channels);
    let (h, w) = (lh * f, lw * f);
    let pad = 2 * f;
    let wrapped = extend_rows(z, lw * c, 2 * c);
    let mut rgb = assemble(h, w + pad, 3, SIDE, true, |y, _, th, _| {
        let start = y / f * (lw + 2) * c;
        let n = th / f * (lw + 2) * c;
        vae.decode(&wrapped[start..start + n], th / f, lw + 2).0
    })?;
    for row in rgb.chunks_exact_mut((w + pad) * 3) {
        let (out, tail) = row.split_at_mut(w * 3);
        blend_left(out, tail, 3, pad);
    }
    super::crop_rows(&mut rgb, (w + pad) * 3, w * 3);
    Ok((rgb, h, w))
}

// Construct output tiles in raster order. The bottom and right margins
// are used to blend the next tiles. One row of tiles suffices for both.
fn assemble(
    h: usize,
    w: usize,
    c: usize,
    side: usize,
    strips: bool,
    mut run: impl FnMut(usize, usize, usize, usize) -> Vec<f32>,
) -> Result<Vec<f32>> {
    let overlap = side / 4;
    let dy = side - overlap;
    let dx = if strips { w } else { dy };
    let mut out = vec![0.; h * w * c];
    let mut previous = vec![Vec::new(); w.div_ceil(dx)];
    for y in (0..h).step_by(dy) {
        let th = (h - y).min(side);
        for (j, x) in (0..w).step_by(dx).enumerate() {
            let tw = if strips { w } else { (w - x).min(side) };
            let mut tile = run(y, x, th, tw);
            ensure!(tile.len() == th * tw * c, "incompatible VAE tile dimensions");
            if y > 0 {
                let n = th.min(overlap);
                let above = &previous[j];
                let start = above.len() - n * tw * c;
                for (i, (a, b)) in tile.iter_mut().zip(&above[start..]).enumerate() {
                    *a = mix(*b, *a, i / (tw * c), n);
                }
            }
            if j > 0 {
                let prev_w = side.min(w - x + dx);
                let left = previous[j - 1].chunks_exact(prev_w * c);
                for (r, l) in tile.chunks_exact_mut(tw * c).zip(left) {
                    blend_left(r, l, c, tw.min(overlap));
                }
            }
            for (i, row) in tile.chunks_exact(tw * c).take(dy).enumerate() {
                let start = ((y + i) * w + x) * c;
                let n = dx.min(tw) * c;
                out[start..start + n].copy_from_slice(&row[..n]);
            }
            previous[j] = tile;
        }
    }
    Ok(out)
}

fn blend_left(row: &mut [f32], left: &[f32], c: usize, overlap: usize) {
    let start = left.len() - overlap * c;
    for (i, (a, b)) in row.iter_mut().zip(&left[start..]).enumerate() {
        *a = mix(*b, *a, i / c, overlap);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn short_edges_and_corner_weights() {
        // 8 x 8 tiles, 2 columns and 2 rows overlap. Last tile has only one column.
        let tiled = assemble(10, 13, 1, 8, false, |y, x, h, w| vec![(y + x) as f32; h * w]).unwrap();
        assert_eq!(&tiled[..13], &[0., 0., 0., 0., 0., 0., 0., 3., 6., 6., 6., 6., 6.]);
        assert_eq!(tiled[6 * 13 + 6], 0.);
        // Blend vertically, then horizontally with the left tile.
        assert_eq!(tiled[7 * 13 + 7], 5.25);
        assert_eq!(tiled[9 * 13 + 12], 12.);
        let strips = assemble(10, 13, 1, 8, true, |y, x, h, w| {
            assert_eq!((x, w), (0, 13));
            vec![y as f32; h * w]
        })
        .unwrap();
        assert_eq!(&strips[7 * 13..8 * 13], &[3.; 13]);
    }

    #[test]
    fn tiled_identity_including_partial_row() {
        for (h, w) in [(3, 4), (8, 8), (13, 17), (19, 22)] {
            for strips in [false, true] {
                let out = assemble(h, w, 3, 8, strips, |y, x, th, tw| {
                    (0..th * tw * 3)
                        .map(|i| (((y + i / (tw * 3)) * w + x) * 3 + i % (tw * 3)) as f32)
                        .collect()
                })
                .unwrap();
                assert_eq!(out.len(), h * w * 3);
                assert!(out.iter().enumerate().all(|(i, &v)| i as f32 == v));
            }
        }
    }
}
