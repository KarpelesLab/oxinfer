//! Ordered foreground layers, background and sky. Inpainting repaints only
//! the occluded area. The known pixels anchor the depth scale of each new
//! background and remain unchanged outside the removal mask.

use super::{Mode, check_panorama, mesh};
use crate::video::RgbImage;
use anyhow::{Result, ensure};
use std::path::Path;
use std::sync::Arc;

/// Per-pixel selections on the input panorama. Nonzero bytes select a pixel.
#[derive(Default)]
pub struct Masks {
    /// One per object or group, nearest first. Earlier selections win overlaps.
    pub foreground: Vec<Vec<u8>>,
    /// Visible sky. When absent, the background includes the sky.
    pub sky: Option<Vec<u8>>,
}

/// One independently editable mesh layer.
pub struct Surface {
    pub name: String,
    /// Layers split by masks share their full-resolution panorama.
    pub image: Arc<RgbImage>,
    /// Per-pixel radial distances or a single sky radius.
    pub distance: Arc<[f32]>,
    pub mask: Vec<u8>,
}

impl Surface {
    pub fn layer(&self) -> mesh::Layer<'_> {
        mesh::Layer {
            name: &self.name,
            rgb: &self.image.data,
            depth: &self.distance,
            mask: Some(&self.mask),
        }
    }
}

/// A reconstructed panorama in front-to-back order.
pub struct Scene {
    pub surfaces: Vec<Surface>,
}

impl Scene {
    /// A binary GLB with named textured meshes, or a single coloured PLY.
    pub fn write(&self, path: &Path, options: &mesh::MeshOptions) -> Result<mesh::MeshStats> {
        let layers: Vec<_> = self.surfaces.iter().map(Surface::layer).collect();
        let Some(first) = self.surfaces.first() else {
            anyhow::bail!("no surfaces to export")
        };
        mesh::write_scene(path, first.image.width, first.image.height, &layers, options)
    }
}

fn grow(mask: &[u8], w: usize, h: usize, r: usize) -> Vec<u8> {
    // Separable sliding sums with circular longitude and clipped latitude.
    let mut tmp = vec![0u8; mask.len()];
    let mut out = vec![0u8; mask.len()];
    for (src, dst) in mask.chunks_exact(w).zip(tmp.chunks_exact_mut(w)) {
        let hit = |i: usize| usize::from(src[i % w] != 0);
        let mut count = (w - r..=w + r).map(hit).sum::<usize>();
        for (i, v) in dst.iter_mut().enumerate() {
            *v = if count > 0 { 255 } else { 0 };
            count += hit(i + r + 1);
            count -= hit(w + i - r);
        }
    }
    for x in 0..w {
        let hit = |i: usize| usize::from(tmp[i * w + x] != 0);
        let mut count = (0..=r).map(hit).sum::<usize>();
        for y in 0..h {
            out[y * w + x] = if count > 0 { 255 } else { 0 };
            if y + r + 1 < h {
                count += hit(y + r + 1);
            }
            if y >= r {
                count -= hit(y - r);
            }
        }
    }
    out
}

fn complete(
    image: &RgbImage,
    selection: &[u8],
    mode: Mode,
    fill: &mut impl FnMut(Mode, &RgbImage, &RgbImage) -> Result<RgbImage>,
) -> Result<RgbImage> {
    let (width, height) = (image.width, image.height);
    let mask = if mode == Mode::Scene {
        grow(selection, width, height, height / 24)
    } else {
        selection.to_vec()
    };
    let input = RgbImage {
        width,
        height,
        data: mask.iter().flat_map(|&x| [x; 3]).collect(),
    };
    let mut next = fill(mode, image, &input)?;
    ensure!(
        next.width == width && next.height == height && next.data.len() == image.data.len(),
        "inpainted panorama changed dimensions"
    );
    for (i, &m) in selection.iter().enumerate() {
        if m == 0 {
            next.data[3 * i..3 * i + 3].copy_from_slice(&image.data[3 * i..3 * i + 3]);
        }
    }
    Ok(next)
}

fn align(previous: &[f32], next: &mut [f32], removed: &[u8]) {
    let mut ratios: Vec<_> = previous
        .iter()
        .zip(next.iter())
        .zip(removed)
        .filter(|&(_, m)| *m == 0)
        .map(|((&p, &n), _)| p / n)
        .collect();
    let mid = ratios.len() / 2;
    let scale = if ratios.is_empty() {
        1.
    } else {
        *ratios.select_nth_unstable_by(mid, f32::total_cmp).1
    };
    for (i, d) in next.iter_mut().enumerate() {
        // An object removed to reveal a surface behind it cannot be farther
        // than that surface. Leave room for parallax even on a flat estimate.
        *d = if removed[i] == 0 {
            previous[i]
        } else {
            (*d * scale).max(previous[i] * 1.03)
        };
    }
}

/// Split a panorama into named surfaces. `range` returns radial distances at
/// the input resolution. If `inpaint` is true, `fill` receives each removal
/// as a white-to-repaint image for the indicated HunyuanWorld adapter.
/// Without inpainting one depth prediction suffices for every surface.
pub fn reconstruct(
    pano: RgbImage,
    masks: Masks,
    inpaint: bool,
    mut range: impl FnMut(&RgbImage) -> Result<Vec<f32>>,
    mut fill: impl FnMut(Mode, &RgbImage, &RgbImage) -> Result<RgbImage>,
) -> Result<Scene> {
    check_panorama(&pano)?;
    let n = pano.width * pano.height;
    ensure!(
        masks.foreground.iter().chain(masks.sky.iter()).all(|m| m.len() == n),
        "masks must have one byte per panorama pixel"
    );
    let mut seen = vec![false; n];
    let mut foreground = Vec::new();
    for mut mask in masks.foreground {
        for (m, taken) in mask.iter_mut().zip(&mut seen) {
            if *taken {
                *m = 0;
            }
            *taken |= *m != 0;
        }
        if mask.iter().any(|&m| m != 0) {
            foreground.push(mask);
        }
    }
    let mut sky = masks.sky.unwrap_or_else(|| vec![0; n]);
    let mut bg = vec![0; n];
    for i in 0..n {
        if seen[i] {
            sky[i] = 0;
        }
        if (inpaint || !seen[i]) && sky[i] == 0 {
            bg[i] = 255;
        }
    }
    let predict = |image: &RgbImage, range: &mut dyn FnMut(&RgbImage) -> Result<Vec<f32>>| -> Result<Vec<f32>> {
        let d = range(image)?;
        ensure!(
            d.len() == n && d.iter().all(|x| x.is_finite() && *x > 0.),
            "expected {n} finite positive radial distances"
        );
        Ok(d)
    };
    let mut distance: Arc<[f32]> = predict(&pano, &mut range)?.into();
    let mut pano = Arc::new(pano);
    let mut surfaces = Vec::new();
    for (i, mask) in foreground.into_iter().enumerate() {
        let name = format!("foreground-{}", i + 1);
        let (next, next_depth) = if inpaint {
            let next = complete(&pano, &mask, Mode::Scene, &mut fill)?;
            let mut next_depth = predict(&next, &mut range)?;
            align(&distance, &mut next_depth, &mask);
            (Arc::new(next), next_depth.into())
        } else {
            (pano.clone(), distance.clone())
        };
        surfaces.push(Surface {
            name,
            image: pano,
            distance,
            mask,
        });
        pano = next;
        distance = next_depth;
    }
    let mut sky_layer = None;
    if sky.iter().any(|&m| m != 0) {
        let mut radius = 0f32;
        for (&d, &m) in distance.iter().zip(&sky) {
            if m == 0 {
                radius = radius.max(d);
            }
        }
        if radius == 0. {
            radius = distance.iter().copied().fold(0., f32::max);
        }
        let image = if inpaint && sky.contains(&0) {
            let repaint: Vec<_> = sky.iter().map(|&x| if x == 0 { 255 } else { 0 }).collect();
            let result = complete(&pano, &repaint, Mode::Sky, &mut fill)?;
            sky.fill(255);
            Arc::new(result)
        } else {
            pano.clone()
        };
        sky_layer = Some(Surface {
            name: "sky".into(),
            image,
            distance: Arc::new([radius * 1.02]),
            mask: sky,
        });
    }
    if bg.contains(&255) {
        surfaces.push(Surface {
            name: "background".into(),
            image: pano,
            distance,
            mask: bg,
        });
    }
    surfaces.extend(sky_layer);
    Ok(Scene { surfaces })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn image() -> RgbImage {
        RgbImage {
            width: 16,
            height: 8,
            data: vec![112; 384],
        }
    }
    fn masks() -> Masks {
        let mut near = vec![0; 128];
        near[32..42].fill(255);
        let mut far = vec![0; 128];
        far[40..60].fill(255);
        let mut sky = vec![0; 128];
        sky[..36].fill(255);
        Masks {
            foreground: vec![near, far],
            sky: Some(sky),
        }
    }

    #[test]
    fn masks_partition_without_fill() -> Result<()> {
        let mut calls = 0;
        let scene = reconstruct(
            image(),
            masks(),
            false,
            |_| {
                calls += 1;
                Ok(vec![1.; 128])
            },
            |_, _, _| unreachable!(),
        )?;
        assert_eq!(calls, 1);
        assert_eq!(scene.surfaces.len(), 4);
        let first = &scene.surfaces[0];
        assert!(scene.surfaces.iter().all(|s| Arc::ptr_eq(&first.image, &s.image)));
        assert!(scene.surfaces[..3].iter().all(|s| Arc::ptr_eq(&first.distance, &s.distance)));
        for i in 0..128 {
            assert_eq!(scene.surfaces.iter().filter(|s| s.mask[i] != 0).count(), 1);
        }
        assert_ne!(scene.surfaces[0].mask[40], 0);
        Ok(())
    }

    #[test]
    fn occlusion_and_scale_alignment() -> Result<()> {
        let mut scale = 1.;
        let mut modes = vec![];
        let scene = reconstruct(
            image(),
            masks(),
            true,
            |_| {
                scale *= 2.;
                Ok(vec![scale; 128])
            },
            |mode, _, _| {
                modes.push(mode);
                let mut out = image();
                out.data.fill(modes.len() as u8);
                Ok(out)
            },
        )?;
        assert_eq!(modes, [Mode::Scene, Mode::Scene, Mode::Sky]);
        let bg = &scene.surfaces[2];
        assert_eq!(bg.image.data[32 * 3], 1);
        assert_eq!(bg.image.data[44 * 3], 2);
        assert_eq!(bg.image.data[70 * 3], 112);
        assert_eq!(bg.distance[70], 2.);
        assert!(bg.distance[32] > 2.);
        let sky = &scene.surfaces[3];
        assert!(sky.distance[0] > bg.distance[32]);
        assert!(sky.mask.iter().all(|&v| v != 0));
        Ok(())
    }

    #[test]
    fn removal_wraps_at_meridian() {
        let mut m = vec![0; 128];
        m[0] = 255;
        let grown = grow(&m, 16, 8, 1);
        assert_eq!(grown.iter().filter(|&&v| v != 0).count(), 6);
        assert_eq!(grown[15], 255);
        assert_eq!(grown[127], 0);
    }
}
