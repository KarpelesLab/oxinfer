//! The perspective view used to condition PanoDiT-Image.

use super::check_size;
use crate::video::RgbImage;
use anyhow::{Result, bail};
use std::f64::consts::{FRAC_PI_2, PI};

/// Project a perspective view onto the front of a `width` x `height` panorama.
/// Returns the equirectangular RGB image and a Fill mask (white = missing).
/// `fov` is the field of view in degrees of the longer edge (PanoDiT uses 80).
pub fn perspective(image: &RgbImage, width: usize, height: usize, fov: f64) -> Result<(RgbImage, RgbImage)> {
    check_size(width, height)?;
    let (iw, ih) = (image.width, image.height);
    if iw == 0 || ih == 0 || iw.checked_mul(ih).and_then(|n| n.checked_mul(3)) != Some(image.data.len()) {
        bail!("invalid perspective image: expected packed RGB8");
    }
    if !(fov > 0. && fov < 180.) {
        bail!("perspective field of view must be between 0 and 180 degrees");
    }

    // Match the angular sampling at the equator before warping. Downsampling
    // first avoids aliasing in high resolution photos.
    let long = (fov / 360. * width as f64) as usize;
    let short = (long as f64 / (iw.max(ih) as f64 / iw.min(ih) as f64)) as usize;
    if short < 2 {
        bail!("perspective view is too small on this panorama, increase the field of view or the output dimensions");
    }
    let (w, h) = if iw > ih { (long, short) } else { (short, long) };
    let mut src = crate::resample::resize_area_rgb_f32(&image.data, iw, ih, w, h);
    src.iter_mut().for_each(|a| *a = a.round_ties_even());

    let mut data = vec![0; width * height * 3];
    let mut mask = vec![255; data.len()];
    let focal = 0.5 * long as f64 / (0.5 * fov.to_radians()).tan();
    let (cx, cy) = (0.5 * w as f64, 0.5 * h as f64);
    let (dx, dy) = (2. * PI / (width - 1) as f64, PI / (height - 1) as f64);
    // Erode the valid footprint by five pixels, less for tiny previews.
    // It suffices to test the corner of the square furthest from the centre:
    // both |tan(longitude)| and 1 / cos(longitude) grow towards the edges.
    let inset = 5.min(short / 5) as f64;
    let mut any = false;
    for x in 0..width {
        let lon = dx * x as f64 - PI;
        let outer = lon.abs() + inset * dx;
        if outer >= FRAC_PI_2 || focal * outer.tan() >= cx {
            continue;
        }
        let u = cx + focal * lon.tan();
        let vmax = (cy * outer.cos() / focal).atan() - inset * dy;
        let sy = focal / lon.cos();
        for y in 0..height {
            let lat = dy * y as f64 - FRAC_PI_2;
            if lat.abs() >= vmax {
                continue;
            }
            let v = cy + sy * lat.tan();
            let i = (y * width + x) * 3;
            data[i..i + 3].copy_from_slice(&sample(&src, w, h, u, v));
            mask[i..i + 3].fill(0);
            any = true;
        }
    }
    if !any {
        bail!("perspective view covers no pixels, increase the output dimensions");
    }
    let rgb = |data| RgbImage { width, height, data };
    Ok((rgb(data), rgb(mask)))
}

// OpenCV's cubic remap: 1/32-pixel offsets, Keys kernel with a = -0.75,
// constant black border. The eroded mask keeps the view away from the border.
fn sample(src: &[f32], w: usize, h: usize, u: f64, v: f64) -> [u8; 3] {
    fn taps(p: f64) -> [(usize, f32); 4] {
        let p = (p as f32 * 32.).round_ties_even() * (1. / 32.);
        std::array::from_fn(|k| {
            let i = p as isize + k as isize - 1;
            let d = (p - i as f32).abs();
            let a = if d < 1. {
                (1.25 * d - 2.25) * d * d + 1.
            } else {
                -0.75 * (d - 1.) * (d - 2.) * (d - 2.)
            };
            (i as usize, a)
        })
    }
    let mut px = [0f32; 3];
    let columns = taps(u);
    for (y, a) in taps(v) {
        for (x, b) in columns {
            if y < h && x < w {
                for c in 0..3 {
                    px[c] += a * b * src[(y * w + x) * 3 + c];
                }
            }
        }
    }
    px.map(|x| x.round() as u8)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ramp(width: usize, height: usize) -> RgbImage {
        let data = (0..width * height)
            .flat_map(|p| [((p % width) * 255 / (width - 1)) as u8, (p / width * 255 / (height - 1)) as u8, 131])
            .collect();
        RgbImage { width, height, data }
    }

    #[test]
    fn opencv_projection_and_mask() {
        // Independent reference points from area resizing, cubic remap of a
        // red/green ramp and five rounds of 3x3 erosion, as in demo_panogen.
        for (w, h, width, kept, rgb) in [
            (640, 480, 1920, 128_672, [125u8, 121, 131]),
            (480, 640, 1920, 132_708, [125, 122, 131]),
            (100, 100, 384, 5248, [117, 104, 131]),
            (58, 173, 384, 1624, [97, 104, 131]),
        ] {
            let (img, mask) = perspective(&ramp(w, h), width, width / 2, 80.).unwrap();
            assert_eq!(mask.data.iter().filter(|&&b| b == 0).count(), 3 * kept);
            let p = ((width / 4 - 10) * width + width / 2 - 5) * 3;
            for (a, b) in img.data[p..p + 3].iter().zip(rgb) {
                assert!(a.abs_diff(b) <= 1, "{a} vs {b}");
            }
            assert_eq!(&mask.data[p..p + 3], &[0; 3]);
            assert_eq!(&mask.data[..3], &[255; 3]);
            assert_eq!(&img.data[..3], &[0; 3]);
        }
    }

    #[test]
    fn invalid_perspectives() {
        let mut image = ramp(32, 16);
        for fov in [f64::NAN, 0., 0.01, 180.] {
            assert!(perspective(&image, 64, 32, fov).is_err());
        }
        assert!(perspective(&image, 60, 30, 80.).is_err());
        assert!(perspective(&image, 64, 64, 80.).is_err());
        image.width = usize::MAX;
        assert!(perspective(&image, 64, 32, 80.).is_err());
    }
}
