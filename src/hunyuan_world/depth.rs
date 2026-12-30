//! Panoramic range from overlapping pinhole depth estimates.
//!
//! Each vertex of an icosahedron defines a 90-degree view. Independent
//! monocular estimates can disagree on scale, so fit one scale per view
//! from robust pairwise ratios, then feather in log-distance on the sphere.
//! In particular, the first and last columns are neighbours throughout.

use super::check_panorama;
use crate::video::RgbImage;
use anyhow::{Context, Result, ensure};
use std::f32::consts::{PI, TAU};

/// Distance from the centre along each ray, in the input panorama's pixel order.
pub struct RangeMap {
    /// Pixels with no estimate are set to the far distance of the valid region.
    pub distance: Vec<f32>,
    /// 255 for observed pixels, 0 where all contributing views lacked depth.
    pub valid: Vec<u8>,
}

type Vec3 = [f32; 3];

fn dot(a: Vec3, b: Vec3) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn unit(v: Vec3) -> Vec3 {
    let inv = dot(v, v).sqrt().recip();
    v.map(|x| x * inv)
}

struct Camera {
    forward: Vec3,
    right: Vec3,
    down: Vec3,
}

fn cameras() -> Vec<Camera> {
    let phi = (1.0 + 5f32.sqrt()) * 0.5;
    let mut views = Vec::with_capacity(12);
    for a in [-1., 1.] {
        for b in [-phi, phi] {
            for v in [[0., a, b], [a, b, 0.], [b, 0., a]] {
                let [x, y, z] = unit(v);
                let [u, _, w] = unit([z, 0., -x]);
                views.push(Camera {
                    forward: [x, y, z],
                    right: [u, 0., w],
                    down: [y * w, z * u - x * w, -y * u],
                });
            }
        }
    }
    views
}

impl Camera {
    fn ray(&self, x: f32, y: f32) -> Vec3 {
        unit(std::array::from_fn(|i| self.forward[i] + x * self.right[i] + y * self.down[i]))
    }

    fn render(&self, pano: &RgbImage, size: usize) -> RgbImage {
        let (w, h) = (pano.width, pano.height);
        let coord = |a| (2 * a + 1) as f32 / size as f32 - 1.;
        let mut data = Vec::with_capacity(3 * size * size);
        for j in 0..size {
            for i in 0..size {
                let [x, y, z] = self.ray(coord(i), coord(j));
                let u = (x.atan2(z) / TAU + 0.5) * w as f32 - 0.5;
                let v = ((y.clamp(-1., 1.).asin() / PI + 0.5) * h as f32 - 0.5).clamp(0., (h - 1) as f32);
                let x0 = (u.floor() as isize).rem_euclid(w as isize) as usize;
                let x1 = (x0 + 1) % w;
                let y0 = v as usize;
                let y1 = (y0 + 1).min(h - 1);
                let (fx, fy) = (u - u.floor(), v - y0 as f32);
                for c in 0..3 {
                    let p = |a, b| pano.data[3 * (b * w + a) + c] as f32;
                    let row = |b| p(x0, b) * (1. - fx) + p(x1, b) * fx;
                    data.push((row(y0) * (1. - fy) + row(y1) * fy).round() as u8);
                }
            }
        }
        RgbImage {
            width: size,
            height: size,
            data,
        }
    }
}

struct View {
    camera: Camera,
    depth: Vec<f32>,
    image: RgbImage,
}

impl View {
    // Interpolate optical-axis depth only over valid pixels, then transform
    // to radial distance. A confidence taper brings the view to zero at its edges.
    fn sample(&self, ray: Vec3) -> Option<(f32, f32)> {
        let c = &self.camera;
        let z = dot(ray, c.forward);
        if z <= 0. {
            return None;
        }
        let (x, y) = (dot(ray, c.right) / z, dot(ray, c.down) / z);
        let margin = 1. - x.abs().max(y.abs());
        if margin <= 0. {
            return None;
        }
        let n = self.image.width;
        let px = |u: f32| ((u + 1.) * (0.5 * n as f32) - 0.5).clamp(0., (n - 1) as f32);
        let (u, v) = (px(x), px(y));
        let (x0, y0) = (u as usize, v as usize);
        let (x1, y1) = ((x0 + 1).min(n - 1), (y0 + 1).min(n - 1));
        let (fx, fy) = (u - x0 as f32, v - y0 as f32);
        let (mut distance, mut weight) = (0., 0.);
        for (i, a) in [(x0, 1. - fx), (x1, fx)] {
            for (j, b) in [(y0, 1. - fy), (y1, fy)] {
                let d = self.depth[j * n + i];
                if d.is_finite() && d > 0. {
                    distance += a * b * d;
                    weight += a * b;
                }
            }
        }
        if weight < 0.5 {
            return None;
        }
        let d = distance / (weight * z);
        (d.is_finite() && d > 0.).then(|| (d.ln(), weight * margin * margin))
    }
}

fn offsets(views: &[View]) -> Vec<f32> {
    // Sample angular overlaps independently of output resolution. Solve
    // (offset_i - offset_j) = median(log(d_j) - log(d_i)) for all edges
    // of the overlap graph. Weak regularisation fixes the free global scale
    // and leaves disconnected views at their original scale.
    let n = views.len();
    let mut edges = vec![Vec::new(); n];
    for (i, a) in views.iter().enumerate() {
        for (j, b) in views.iter().enumerate().skip(i + 1) {
            if dot(a.camera.forward, b.camera.forward) < 0. {
                continue;
            }
            let mut ratios = Vec::new();
            for y in 0..48 {
                for x in 0..48 {
                    let ray = a.camera.ray((x as f32 - 23.5) / 24., (y as f32 - 23.5) / 24.);
                    if let (Some((d, _)), Some((e, _))) = (a.sample(ray), b.sample(ray)) {
                        ratios.push(e - d);
                    }
                }
            }
            if ratios.len() >= 12 {
                let mid = ratios.len() / 2;
                let delta = *ratios.select_nth_unstable_by(mid, f32::total_cmp).1;
                let w = (ratios.len() as f32 / 128.).min(1.);
                edges[i].push((j, delta, w));
                edges[j].push((i, -delta, w));
            }
        }
    }
    let mut shifts = vec![0.; n];
    for _ in 0..48 {
        let mut next = Vec::with_capacity(n);
        for (i, adj) in edges.iter().enumerate() {
            let mut step = 0.;
            for &(j, delta, w) in adj {
                step += w * (shifts[j] - shifts[i] + delta);
            }
            next.push(shifts[i] + (step - 0.002 * shifts[i]) / 6.);
        }
        shifts = next;
    }
    shifts
}

/// Generate radial distance from twelve overlapping views, calling `infer`
/// with square RGB images of `size` pixels per side and 90° horizontal and
/// vertical field of view (focal length = size / 2). Return one optical-axis
/// depth per input pixel, with non-positive or non-finite values for missing
/// depth. Scale is relative when using a monocular relative-depth model.
pub fn estimate(pano: &RgbImage, size: usize, infer: impl FnMut(&RgbImage) -> Result<Vec<f32>>) -> Result<RangeMap> {
    ViewCache::default().estimate(pano, size, infer)
}

/// Reuse the last twelve predictions for a sequence of inpainted layers.
/// Use one cache per depth model. Each projected RGB buffer must match byte
/// for byte before its depth is reused, including changes across the seam.
#[derive(Default)]
pub struct ViewCache {
    views: Vec<View>,
}

impl ViewCache {
    /// Like [`estimate`], skipping predictions for unchanged views. Scale
    /// alignment is always recalculated over the complete set.
    pub fn estimate(&mut self, pano: &RgbImage, size: usize, mut infer: impl FnMut(&RgbImage) -> Result<Vec<f32>>) -> Result<RangeMap> {
        check_panorama(pano)?;
        ensure!((16..=4096).contains(&size), "perspective view size must be in 16..=4096");
        for (i, camera) in cameras().into_iter().enumerate() {
            let image = camera.render(pano, size);
            if self.views.get(i).is_some_and(|old| old.image == image) {
                continue;
            }
            let depth = infer(&image).with_context(|| format!("depth view {}/12", i + 1))?;
            ensure!(
                depth.len() == size * size,
                "expected {} depths for {size}x{size} view, got {}",
                size * size,
                depth.len()
            );
            let view = View { camera, depth, image };
            if let Some(v) = self.views.get_mut(i) {
                *v = view;
            } else {
                self.views.push(view);
            }
        }
        stitch(pano, &self.views)
    }
}

fn stitch(pano: &RgbImage, views: &[View]) -> Result<RangeMap> {
    let shifts = offsets(views);
    let (w, h) = (pano.width, pano.height);
    let lon: Vec<_> = (0..w).map(|x| (((x as f32 + 0.5) / w as f32 - 0.5) * TAU).sin_cos()).collect();
    let mut distance = Vec::with_capacity(w * h);
    let mut valid = Vec::with_capacity(w * h);
    for y in 0..h {
        let (s, c) = (((y as f32 + 0.5) / h as f32 - 0.5) * PI).sin_cos();
        for &(u, v) in &lon {
            let ray = [u * c, s, v * c];
            let (mut d, mut weight) = (0., 0.);
            for (a, shift) in views.iter().zip(&shifts) {
                if let Some((z, q)) = a.sample(ray) {
                    d += (z + shift) * q;
                    weight += q;
                }
            }
            let depth = if weight > 0. { (d / weight).exp() } else { 0. };
            let known = depth.is_finite() && depth > 0.;
            distance.push(if known { depth } else { 0. });
            valid.push(if known { 255 } else { 0 });
        }
    }
    apply_far_plane(&mut distance)?;
    Ok(RangeMap { distance, valid })
}

// Near-zero inverse depth at the horizon can place an isolated pixel
// millions of metres away. Bound predictions at the same 99.9th percentile
// used to fill holes, so those outliers don't determine the entire sky.
fn apply_far_plane(distance: &mut [f32]) -> Result<()> {
    let mut samples: Vec<_> = distance.iter().copied().filter(|&d| d > 0.).collect();
    ensure!(!samples.is_empty(), "depth model produced no valid distances");
    let far = samples.len() - 1 - samples.len() / 1000;
    let limit = *samples.select_nth_unstable_by(far, f32::total_cmp).1;
    for d in distance {
        if *d == 0. || *d > limit {
            *d = limit;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pano() -> RgbImage {
        RgbImage {
            width: 128,
            height: 64,
            data: vec![50; 128 * 64 * 3],
        }
    }

    #[test]
    fn spherical_range_across_all_seams_and_poles() {
        let mut i = 0;
        let r = estimate(&pano(), 64, |im| {
            assert!(im.data.iter().all(|&c| c == 50));
            let scale = if i % 2 == 0 { 0.5 } else { 2. };
            i += 1;
            Ok((0..64 * 64)
                .map(|k| {
                    let x = ((k % 64) as f32 - 31.5) / 32.;
                    let y = ((k / 64) as f32 - 31.5) / 32.;
                    5. * scale / (1. + x * x + y * y).sqrt()
                })
                .collect())
        })
        .unwrap();
        assert_eq!(i, 12);
        assert!(!r.valid.contains(&0));
        for d in r.distance {
            assert!((d - 5.).abs() < 0.02, "range {d}");
        }
    }

    #[test]
    fn projection_uses_wrap_and_pixel_centres() {
        let mut img = pano();
        for p in img.data.as_chunks_mut::<3>().0.iter_mut().step_by(img.width) {
            p[0] = 250;
        }
        let a = Camera {
            forward: [0., 0., -1.],
            right: [-1., 0., 0.],
            down: [0., 1., 0.],
        };
        assert_eq!(a.render(&img, 1).data, [150, 50, 50]);
        for cam in cameras() {
            assert!(dot(cam.forward, cam.down).abs() < 1e-6);
            assert!(dot(cam.right, cam.down).abs() < 1e-6);
            assert!((dot(cam.down, cam.down) - 1.).abs() < 1e-6);
        }
    }

    #[test]
    fn inpainting_reuses_only_unchanged_views() -> Result<()> {
        let mut cache = ViewCache::default();
        let mut img = pano();
        let predict = |im: &RgbImage| Ok(im.data.as_chunks::<3>().0.iter().map(|p| p[0] as f32).collect::<Vec<_>>());
        let first = cache.estimate(&img, 32, predict)?;
        let repeated = cache.estimate(&img, 32, |_| unreachable!())?;
        assert_eq!(first.distance, repeated.distance);
        // Touch a strip straddling the longitude seam.
        for y in 28..36 {
            for x in [126, 127, 0, 1] {
                img.data[(y * 128 + x) * 3] = 80;
            }
        }
        let mut calls = 0;
        let refreshed = cache.estimate(&img, 32, |im| {
            calls += 1;
            predict(im)
        })?;
        assert!((1..12).contains(&calls));
        assert_ne!(first.distance, refreshed.distance);
        assert_eq!(estimate(&img, 32, predict)?.distance, refreshed.distance);
        Ok(())
    }

    #[test]
    fn distant_outlier_does_not_set_the_sky_radius() -> Result<()> {
        let mut distances = vec![7.; 1001];
        distances[..4].copy_from_slice(&[1., 0., 100., 1e8]);
        apply_far_plane(&mut distances)?;
        assert_eq!(&distances[..5], &[1., 100., 100., 100., 7.]);
        Ok(())
    }

    #[test]
    fn invalid_predictions_cannot_create_invalid_geometry() {
        let one = estimate(&pano(), 16, |_| Ok(vec![f32::INFINITY; 256]));
        assert!(one.is_err());
        assert!(estimate(&pano(), 16, |_| Ok(vec![])).is_err());
        let mut idx = 0;
        let r = estimate(&pano(), 16, |_| {
            idx += 1;
            Ok(vec![if idx == 1 { 2. } else { f32::NAN }; 256])
        })
        .unwrap();
        assert!(r.valid.contains(&0) && r.valid.contains(&255));
        assert!(r.distance.iter().all(|&d| d > 0. && d.is_finite()));
    }
}
