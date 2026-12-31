//! Antialiased bicubic (and Lanczos, bilinear) resizing of 8-bit RGB exactly as the Hugging Face processors run it:
//! Pillow's `Image.resize(size, Image.BICUBIC)` (the image processors' PIL backend) and
//! torchvision's uint8 `resize(..., BICUBIC, antialias=True)` (the video processors, and the
//! image processors' torchvision backend).
//!
//! Both resample separably through an 8-bit intermediate image with the same Keys (a = -0.5)
//! filter, coefficients computed in f64 and applied in fixed point. Pillow (`Resample.c`,
//! Pillow 13) uses 22 fractional bits and runs the vertical pass first when the height shrinks
//! by more than twice as many pixels as the width; torchvision (Pillow-SIMD's scheme) scales
//! each pass's coefficients to fit in int16 and always runs the horizontal pass first.

/// Pillow's fixed-point precision.
const PIL_BITS: u32 = 32 - 8 - 2;

/// Keys bicubic kernel with a = -0.5 (Pillow's `bicubic_filter`).
fn bicubic(x: f64) -> f64 {
    const A: f64 = -0.5;
    let x = x.abs();
    if x < 1.0 {
        ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0
    } else if x < 2.0 {
        (((x - 5.0) * x + 8.0) * x - 4.0) * A
    } else {
        0.0
    }
}

/// Pillow's `sinc_filter`.
fn sinc(x: f64) -> f64 {
    if x == 0.0 {
        return 1.0;
    }
    let x = x * std::f64::consts::PI;
    x.sin() / x
}

/// The resampling kernel: Keys bicubic (support 2), Lanczos-3 (Pillow's `lanczos_filter`) or
/// the triangle (Pillow's `bilinear_filter`, support 1).
#[derive(Clone, Copy, Debug, PartialEq)]
enum Filter {
    Bicubic,
    Lanczos,
    Bilinear,
}

impl Filter {
    fn support(self) -> f64 {
        match self {
            Filter::Bicubic => 2.0,
            Filter::Lanczos => 3.0,
            Filter::Bilinear => 1.0,
        }
    }
    fn eval(self, x: f64) -> f64 {
        match self {
            Filter::Bicubic => bicubic(x),
            Filter::Bilinear => (1.0 - x.abs()).max(0.0),
            Filter::Lanczos if (-3.0..3.0).contains(&x) => sinc(x) * sinc(x / 3.0),
            Filter::Lanczos => 0.0,
        }
    }
}

/// Fixed-point resampling coefficients of one pass: per output pixel, the first input index and
/// the weights, scaled by `2^bits`.
struct Coeffs {
    taps: Vec<(usize, Vec<i32>)>,
    bits: u32,
}

/// Coefficients for resampling `n_in` samples into `n_out` (Pillow's `precompute_coeffs`), in
/// Pillow's 22-bit fixed point, or (`int16`) at the largest precision whose biggest weight fits
/// in an int16 (torchvision).
fn coeffs(n_in: usize, n_out: usize, int16: bool, filter: Filter) -> Coeffs {
    let scale = n_in as f64 / n_out as f64;
    let filterscale = scale.max(1.0);
    let support = filter.support() * filterscale;
    let ss = 1.0 / filterscale;
    let taps: Vec<(usize, Vec<f64>)> = (0..n_out)
        .map(|xx| {
            let center = (xx as f64 + 0.5) * scale;
            // C `(int)` truncation; negative values clamp to 0 anyway.
            let xmin = ((center - support + 0.5) as i64).max(0) as usize;
            let xmax = (((center + support + 0.5) as i64) as usize).min(n_in);
            let w: Vec<f64> = (xmin..xmax).map(|x| filter.eval((x as f64 - center + 0.5) * ss)).collect();
            let ww: f64 = w.iter().sum();
            (xmin, w.iter().map(|&v| if ww != 0.0 { v / ww } else { v }).collect())
        })
        .collect();
    let bits = if int16 {
        let wmax = taps.iter().flat_map(|t| t.1.iter().copied()).fold(0f64, f64::max);
        let mut b = 0;
        while b < 22 && ((0.5 + wmax * (1u32 << (b + 1)) as f64) as i32) < (1 << 15) {
            b += 1;
        }
        b
    } else {
        PIL_BITS
    };
    let one = (1u32 << bits) as f64;
    let taps = taps
        .into_iter()
        .map(|(x0, w)| {
            let k = w
                .iter()
                .map(|&v| if v < 0.0 { (-0.5 + v * one) as i32 } else { (0.5 + v * one) as i32 })
                .collect();
            (x0, k)
        })
        .collect();
    Coeffs { taps, bits }
}

/// Resizes interleaved RGB8 `w`x`h` to `tw`x`th` like Pillow's BICUBIC (antialiased when
/// downscaling). Returns RGB8.
pub fn resize_bicubic_rgb8(rgb: &[u8], w: usize, h: usize, tw: usize, th: usize) -> Vec<u8> {
    let (dh, dw) = (h as i64 - th as i64, w as i64 - tw as i64);
    resize(rgb, w, h, tw, th, dh > 0 && dh > dw * 2, false, Filter::Bicubic)
}

/// Resizes interleaved RGB8 `w`x`h` to `tw`x`th` like Pillow's LANCZOS (diffusers'
/// `VaeImageProcessor` default). Returns RGB8.
pub fn resize_lanczos_rgb8(rgb: &[u8], w: usize, h: usize, tw: usize, th: usize) -> Vec<u8> {
    let (dh, dw) = (h as i64 - th as i64, w as i64 - tw as i64);
    resize(rgb, w, h, tw, th, dh > 0 && dh > dw * 2, false, Filter::Lanczos)
}

/// Resizes interleaved RGB8 `w`x`h` to `tw`x`th` like Pillow's BILINEAR (antialiased when
/// downscaling: Gemma 3's image processor). Returns RGB8.
pub fn resize_bilinear_rgb8(rgb: &[u8], w: usize, h: usize, tw: usize, th: usize) -> Vec<u8> {
    let (dh, dw) = (h as i64 - th as i64, w as i64 - tw as i64);
    resize(rgb, w, h, tw, th, dh > 0 && dh > dw * 2, false, Filter::Bilinear)
}

/// Resizes interleaved RGB8 `w`x`h` to `tw`x`th` like torchvision's uint8 antialiased bilinear.
pub fn resize_bilinear_rgb8_torchvision(rgb: &[u8], w: usize, h: usize, tw: usize, th: usize) -> Vec<u8> {
    resize(rgb, w, h, tw, th, false, true, Filter::Bilinear)
}

/// Resizes interleaved RGB8 `w`x`h` to `tw`x`th` like torchvision's uint8 antialiased bicubic.
pub fn resize_bicubic_rgb8_torchvision(rgb: &[u8], w: usize, h: usize, tw: usize, th: usize) -> Vec<u8> {
    resize(rgb, w, h, tw, th, false, true, Filter::Bicubic)
}

/// Resizes interleaved RGB8 `w`x`h` to `tw`x`th` in float32 (values 0 to 255) like OpenCV's
/// `cv2.resize(float32 image, (tw, th), interpolation=cv2.INTER_AREA)`, which mistral-common
/// prepares images with: each output pixel the average of the source area it covers when
/// neither side grows (whole blocks when both ratios are integers), else OpenCV's stand-in for
/// it, a linear interpolation between two source pixels with the area mode's weights.
pub fn resize_area_rgb_f32(rgb: &[u8], w: usize, h: usize, tw: usize, th: usize) -> Vec<f32> {
    assert!(w > 0 && h > 0 && tw > 0 && th > 0 && rgb.len() == w * h * 3);
    let src: Vec<f32> = rgb.iter().map(|&v| v as f32).collect();
    if (tw, th) == (w, h) {
        return src;
    }
    // (As OpenCV computes them: the inverse of dst / src in doubles.)
    let (sx, sy) = (1.0 / (tw as f64 / w as f64), 1.0 / (th as f64 / h as f64));
    let mut out = vec![0f32; tw * th * 3];
    if sx >= 1.0 && sy >= 1.0 {
        let (ix, iy) = (sx as usize, sy as usize);
        if (sx - ix as f64).abs() < f64::EPSILON && (sy - iy as f64).abs() < f64::EPSILON {
            let scale = 1.0 / (ix * iy) as f32;
            for dy in 0..th {
                for dx in 0..tw {
                    for c in 0..3 {
                        let mut sum = 0f32;
                        for y in 0..iy {
                            for x in 0..ix {
                                sum += src[((dy * iy + y) * w + dx * ix + x) * 3 + c];
                            }
                        }
                        out[(dy * tw + dx) * 3 + c] = sum * scale;
                    }
                }
            }
            return out;
        }
        let (xt, yt) = (area_tab(w, tw, sx), area_tab(h, th, sy));
        let mut buf = vec![0f32; tw * 3];
        let mut sum = vec![0f32; tw * 3];
        let mut prev = usize::MAX;
        for &(dy, y, beta) in &yt {
            buf.fill(0.0);
            for &(dx, x, alpha) in &xt {
                for c in 0..3 {
                    buf[dx * 3 + c] += src[(y * w + x) * 3 + c] * alpha;
                }
            }
            if dy != prev {
                if prev != usize::MAX {
                    out[prev * tw * 3..][..tw * 3].copy_from_slice(&sum);
                }
                for (s, b) in sum.iter_mut().zip(&buf) {
                    *s = beta * b;
                }
                prev = dy;
            } else {
                for (s, b) in sum.iter_mut().zip(&buf) {
                    *s += beta * b;
                }
            }
        }
        if prev != usize::MAX {
            out[prev * tw * 3..][..tw * 3].copy_from_slice(&sum);
        }
        return out;
    }
    // A side grows: two taps per axis, `(first source index, weight of the next one)`.
    let taps = |n_in: usize, n_out: usize, scale: f64| -> Vec<(usize, f32)> {
        let inv = n_out as f64 / n_in as f64;
        (0..n_out)
            .map(|d| {
                let s = (d as f64 * scale).floor() as usize;
                let f = ((d + 1) as f64 - (s + 1) as f64 * inv) as f32;
                let f = if f <= 0.0 { 0.0 } else { f - f.floor() };
                if s >= n_in - 1 { (n_in - 1, 0.0) } else { (s, f) }
            })
            .collect()
    };
    let (xt, yt) = (taps(w, tw, sx), taps(h, th, sy));
    // Rows first, as OpenCV's horizontal pass, then between two of them.
    let mut rows = vec![0f32; h * tw * 3];
    for y in 0..h {
        for (dx, &(x, f)) in xt.iter().enumerate() {
            for c in 0..3 {
                let a = src[(y * w + x) * 3 + c];
                rows[(y * tw + dx) * 3 + c] = if x + 1 < w {
                    a * (1.0 - f) + src[(y * w + x + 1) * 3 + c] * f
                } else {
                    a
                };
            }
        }
    }
    for (dy, &(y, f)) in yt.iter().enumerate() {
        let y1 = (y + 1).min(h - 1);
        for i in 0..tw * 3 {
            out[dy * tw * 3 + i] = rows[y * tw * 3 + i] * (1.0 - f) + rows[y1 * tw * 3 + i] * f;
        }
    }
    out
}

/// OpenCV's `computeResizeAreaTab`: `(output index, source index, weight)` of every source
/// sample an output one averages, shrinking `n_in` to `n_out` (`scale` = in / out).
fn area_tab(n_in: usize, n_out: usize, scale: f64) -> Vec<(usize, usize, f32)> {
    let mut tab = Vec::new();
    for d in 0..n_out {
        let f1 = d as f64 * scale;
        let f2 = f1 + scale;
        let cell = scale.min(n_in as f64 - f1);
        let s2 = (f2.floor() as usize).min(n_in - 1);
        let s1 = (f1.ceil() as usize).min(s2);
        if s1 as f64 - f1 > 1e-3 {
            tab.push((d, s1 - 1, ((s1 as f64 - f1) / cell) as f32));
        }
        for s in s1..s2 {
            tab.push((d, s, (1.0 / cell) as f32));
        }
        if f2 - s2 as f64 > 1e-3 {
            tab.push((d, s2, ((f2 - s2 as f64).min(1.0).min(cell) / cell) as f32));
        }
    }
    tab
}

#[allow(clippy::too_many_arguments)]
fn resize(rgb: &[u8], w: usize, h: usize, tw: usize, th: usize, vertical_first: bool, int16: bool, filter: Filter) -> Vec<u8> {
    assert_eq!(rgb.len(), w * h * 3, "image size mismatch");
    assert!(tw > 0 && th > 0);
    let (mut img, mut cw, mut ch) = (std::borrow::Cow::Borrowed(rgb), w, h);
    for vertical in [vertical_first, !vertical_first] {
        if vertical && ch != th {
            img = pass(&img, cw, ch, &coeffs(ch, th, int16, filter), true).into();
            ch = th;
        } else if !vertical && cw != tw {
            img = pass(&img, cw, ch, &coeffs(cw, tw, int16, filter), false).into();
            cw = tw;
        }
    }
    img.into_owned()
}

/// One resampling pass over `w`x`h` RGB8: columns (horizontal) or rows (vertical) to
/// `k.taps.len()`.
fn pass(src: &[u8], w: usize, h: usize, k: &Coeffs, vertical: bool) -> Vec<u8> {
    let n = k.taps.len();
    let half = 1i32 << (k.bits - 1);
    let clip8 = |ss: i32| (ss >> k.bits).clamp(0, 255) as u8;
    let (ow, oh) = if vertical { (w, n) } else { (n, h) };
    let mut out = vec![0u8; ow * oh * 3];
    let op = SendPtr(out.as_mut_ptr());
    crate::pool::run(oh, &|oy| {
        // SAFETY: each task writes its own output row.
        let o = unsafe { std::slice::from_raw_parts_mut(op.get().add(oy * ow * 3), ow * 3) };
        if vertical {
            let (y0, ky) = &k.taps[oy];
            for (x, ov) in o.iter_mut().enumerate() {
                let mut ss = half;
                for (j, &kj) in ky.iter().enumerate() {
                    ss += src[(y0 + j) * w * 3 + x] as i32 * kj;
                }
                *ov = clip8(ss);
            }
        } else {
            let row = &src[oy * w * 3..(oy + 1) * w * 3];
            for (ox, (x0, kx)) in k.taps.iter().enumerate() {
                let mut ss = [half; 3];
                for (j, &kj) in kx.iter().enumerate() {
                    let p = &row[(x0 + j) * 3..(x0 + j) * 3 + 3];
                    for c in 0..3 {
                        ss[c] += p[c] as i32 * kj;
                    }
                }
                for c in 0..3 {
                    o[ox * 3 + c] = clip8(ss[c]);
                }
            }
        }
    });
    out
}

#[derive(Clone, Copy)]
struct SendPtr(*mut u8);
unsafe impl Send for SendPtr {}
unsafe impl Sync for SendPtr {}
impl SendPtr {
    #[inline(always)]
    fn get(self) -> *mut u8 {
        self.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identity_and_constant() {
        let img: Vec<u8> = (0..4 * 3 * 3).map(|i| (i * 7) as u8).collect();
        assert_eq!(resize_bicubic_rgb8(&img, 4, 3, 4, 3), img);
        assert_eq!(resize_bicubic_rgb8_torchvision(&img, 4, 3, 4, 3), img);
        // A constant image stays constant whatever the scale (weights sum to one).
        let flat = vec![137u8; 37 * 23 * 3];
        for (tw, th) in [(10, 7), (64, 48), (37, 5)] {
            assert!(resize_bicubic_rgb8(&flat, 37, 23, tw, th).iter().all(|&v| v == 137));
            assert!(resize_bicubic_rgb8_torchvision(&flat, 37, 23, tw, th).iter().all(|&v| v == 137));
        }
    }

    /// A 13x9 test pattern, resized to 17x5 below (width up, height down: Pillow and
    /// torchvision run the passes in different orders).
    fn pattern() -> Vec<u8> {
        (0..13 * 9u32)
            .flat_map(|i| [(i * 37 % 256) as u8, ((i * 91 + 17) % 256) as u8, (i * i * 7 % 256) as u8])
            .collect()
    }

    /// Position-weighted checksum.
    fn checksum(v: &[u8]) -> u64 {
        v.iter().enumerate().map(|(i, &x)| (i as u64 + 1) * x as u64).sum()
    }

    /// OpenCV 5.1.0: `cv2.resize(pattern as float32, (tw, th), interpolation=cv2.INTER_AREA)`,
    /// its position-weighted sum in doubles and two of its values. Both sides shrink (the
    /// area table, whole blocks for 12x8 to 6x4), both grow, one of each, one unchanged.
    #[test]
    fn area_matches_opencv() {
        let sum = |v: &[f32]| -> f64 { v.iter().enumerate().map(|(i, &x)| (i as f64 + 1.0) * x as f64).sum() };
        for (tw, th, want, at5, near_end) in [
            (17, 5, 4325651.090600014, 52.74359130859375, 120.1111068725586),
            (28, 28, 366388138.5630679, 0.0, 77.0),
            (5, 4, 242769.08589935303, 107.5726547241211, 150.0),
            (13, 3, 916903.0210075378, 112.66667175292969, 88.66667175292969),
            (26, 18, 130627110.0, 0.0, 77.0),
            (7, 9, 2379961.2355031967, 39.846153259277344, 153.1538543701172),
            (13, 12, 14539641.84723854, 7.0, 77.0),
            (4, 3, 88576.77439880371, 147.7948760986328, 141.20513916015625),
        ] {
            let r = resize_area_rgb_f32(&pattern(), 13, 9, tw, th);
            assert_eq!(r.len(), tw * th * 3);
            let got = sum(&r);
            assert!((got - want).abs() <= want * 2e-7, "{tw}x{th}: {got} for {want}");
            assert!((r[5] as f64 - at5).abs() < 1e-4, "{tw}x{th}: {}", r[5]);
            assert!((r[r.len() - 2] as f64 - near_end).abs() < 1e-4, "{tw}x{th}: {}", r[r.len() - 2]);
        }
        let crop: Vec<u8> = pattern().chunks(13 * 3).take(8).flat_map(|row| row[..12 * 3].to_vec()).collect();
        let r = resize_area_rgb_f32(&crop, 12, 8, 6, 4);
        assert_eq!((sum(&r), r[5]), (363846.0, 32.5));
    }

    #[test]
    fn matches_pillow() {
        // Pillow 13: Image.fromarray(a).resize((3, 2), Image.BICUBIC) for the 5x4 ramp below.
        let a: Vec<u8> = (0..4 * 5)
            .flat_map(|i| {
                let v = (i * 13 % 256) as u8;
                [v, 255 - v, v / 2]
            })
            .collect();
        assert_eq!(resize_bicubic_rgb8(&a, 5, 4, 3, 2), PILLOW_5X4_TO_3X2);
        let r = resize_bicubic_rgb8(&pattern(), 13, 9, 17, 5);
        assert_eq!(&r[..24], &PILLOW_13X9_TO_17X5_HEAD);
        assert_eq!(checksum(&r), 4330021);
    }

    #[test]
    fn lanczos_matches_pillow() {
        // Pillow 13: Image.resize(..., Image.LANCZOS) for the same inputs.
        let a: Vec<u8> = (0..4 * 5)
            .flat_map(|i| {
                let v = (i * 13 % 256) as u8;
                [v, 255 - v, v / 2]
            })
            .collect();
        let want = [39, 216, 19, 61, 194, 30, 83, 172, 41, 164, 91, 82, 186, 69, 93, 208, 47, 104];
        assert_eq!(resize_lanczos_rgb8(&a, 5, 4, 3, 2), want);
        let r = resize_lanczos_rgb8(&pattern(), 13, 9, 17, 5);
        let head = [
            112, 80, 73, 53, 63, 59, 13, 103, 32, 53, 144, 19, 98, 99, 41, 130, 75, 138, 150, 123, 182, 187, 166, 197,
        ];
        assert_eq!(&r[..24], &head);
        assert_eq!(checksum(&r), 4331298);
        let q: Vec<u8> = (0..60u32)
            .flat_map(|y| (0..80u32).flat_map(move |x| [((x * 7 + y * 3) % 256) as u8, ((x * y) % 256) as u8, ((x + 2 * y) % 256) as u8]))
            .collect();
        assert_eq!(checksum(&resize_lanczos_rgb8(&q, 80, 60, 37, 28)), 598100134);
    }

    #[test]
    fn bilinear_matches_pillow() {
        // Pillow 13: Image.resize(..., Image.BILINEAR) for the same inputs.
        let a: Vec<u8> = (0..4 * 5)
            .flat_map(|i| {
                let v = (i * 13 % 256) as u8;
                [v, 255 - v, v / 2]
            })
            .collect();
        let want = [52, 203, 26, 72, 183, 36, 92, 163, 46, 155, 100, 77, 175, 80, 87, 195, 60, 97];
        assert_eq!(resize_bilinear_rgb8(&a, 5, 4, 3, 2), want);
        let r = resize_bilinear_rgb8(&pattern(), 13, 9, 17, 5);
        let head = [
            110, 90, 77, 63, 78, 66, 45, 101, 51, 63, 137, 41, 91, 109, 49, 119, 94, 132, 147, 122, 176, 176, 152, 195,
        ];
        assert_eq!(&r[..24], &head);
        assert_eq!(checksum(&r), 4319167);
        let q: Vec<u8> = (0..60u32)
            .flat_map(|y| (0..80u32).flat_map(move |x| [((x * 7 + y * 3) % 256) as u8, ((x * y) % 256) as u8, ((x + 2 * y) % 256) as u8]))
            .collect();
        assert_eq!(checksum(&resize_bilinear_rgb8(&q, 80, 60, 37, 28)), 598092684);
        // (Up to Gemma 3's 896 x 896.)
        assert_eq!(checksum(&resize_bilinear_rgb8(&q, 80, 60, 896, 896)), 358549117787883);
    }

    #[test]
    fn matches_torchvision() {
        // torchvision 0.29: resize(a, [5, 17], BICUBIC, antialias=True) on the uint8 tensor.
        let r = resize_bicubic_rgb8_torchvision(&pattern(), 13, 9, 17, 5);
        assert_eq!(&r[..24], &TV_13X9_TO_17X5_HEAD);
        assert_eq!(checksum(&r), 4331677);
    }

    const PILLOW_5X4_TO_3X2: [u8; 18] = [43, 212, 21, 64, 191, 32, 85, 170, 42, 162, 93, 81, 183, 72, 91, 204, 51, 102];
    const PILLOW_13X9_TO_17X5_HEAD: [u8; 24] = [
        111, 85, 74, 52, 67, 60, 27, 99, 39, 57, 146, 27, 95, 103, 39, 124, 81, 136, 152, 122, 183, 184, 164, 199,
    ];
    const TV_13X9_TO_17X5_HEAD: [u8; 24] = [
        112, 85, 74, 52, 68, 59, 27, 99, 39, 58, 146, 27, 95, 103, 42, 124, 81, 136, 152, 122, 183, 183, 163, 199,
    ];
}
