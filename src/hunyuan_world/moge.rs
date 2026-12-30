//! MoGe v1 (Ruicheng/moge-vitl) on a square, 90° perspective view of a panorama.
//!
//! The ViT-L/14 uses absolute DINOv2 positions. Its last four normalised patch maps
//! feed the convolutional head, with image-plane coordinates injected at every scale.
//! Predicted points have an unknown shift along the optical axis. Fit that offset by
//! reprojection using the known focal length before stitching the perspective views.

use crate::depth_pro::{Deconv, Dense, Norm, VitBlock};
use crate::kernels::for_chunks;
use crate::sd::ops::{Conv, GroupNorm, Tensors, add_inplace};
use crate::video::RgbImage;
use anyhow::{Context, Result, ensure};
use std::path::Path;

// The checkpoint's maximum training area, rounded down to whole patch tokens,
// then to a square image. The backbone takes the next smaller multiple of 14.
const SIDE: usize = 707;
const PATCH: usize = 14;
const GRID: usize = SIDE / PATCH;
const DIM: usize = 1024;
const BLOCKS: usize = 24;
const PROJ: usize = 512;
const STAGES: [usize; 3] = [256, 128, 64];
const PATCH_DIM: usize = PATCH * PATCH * 3;

fn check(t: &Tensors, name: &str, shape: &[usize]) -> Result<()> {
    let actual = t.shape(name)?;
    ensure!(actual == shape, "MoGe {name} has shape {actual:?}, expected {shape:?}");
    Ok(())
}

fn weights(t: &Tensors, name: &str, shape: &[usize], output: usize) -> Result<()> {
    check(t, &format!("{name}.weight"), shape)?;
    check(t, &format!("{name}.bias"), &[output])
}

struct Encoder {
    mean: Vec<f32>,
    std: Vec<f32>,
    patch: Dense,
    tokens: Vec<f32>,
    blocks: Vec<VitBlock>,
    norm: Norm,
    projections: Vec<Dense>,
}

impl Encoder {
    fn load(t: &Tensors) -> Result<Self> {
        check(t, "image_mean", &[1, 3, 1, 1])?;
        check(t, "image_std", &[1, 3, 1, 1])?;
        check(t, "backbone.cls_token", &[1, 1, DIM])?;
        check(t, "backbone.pos_embed", &[1, 1 + 37 * 37, DIM])?;
        weights(t, "backbone.patch_embed.proj", &[DIM, 3, PATCH, PATCH], DIM)?;
        let patch = Dense::new(
            &t.f32("backbone.patch_embed.proj.weight")?,
            Some(t.f32("backbone.patch_embed.proj.bias")?),
            DIM,
            PATCH_DIM,
        )?;
        let pos = t.f32("backbone.pos_embed")?;
        let mut tokens = t.f32("backbone.cls_token")?;
        add_inplace(&mut tokens, &pos[..DIM]);
        // DINOv2 uses scale_factor=(grid + 0.1)/37 even though the actual grid
        // size is integral. Replacing this with an explicit size shifts positions.
        let scale = (37.0 / (GRID as f64 + 0.1)) as f32;
        tokens.extend(crate::kandinsky_sr::resize_bicubic_scaled(
            &pos[DIM..],
            37,
            37,
            DIM,
            GRID,
            GRID,
            (scale, scale),
        ));
        let mut blocks = Vec::with_capacity(BLOCKS);
        for i in 0..BLOCKS {
            let p = format!("backbone.blocks.{i}");
            check(t, &format!("{p}.gamma_1"), &[DIM])?;
            check(t, &format!("{p}.gamma_2"), &[DIM])?;
            weights(t, &format!("{p}.attn.qkv"), &[DIM * 3, DIM], DIM * 3)?;
            weights(t, &format!("{p}.attn.proj"), &[DIM, DIM], DIM)?;
            weights(t, &format!("{p}.mlp.fc1"), &[DIM * 4, DIM], DIM * 4)?;
            weights(t, &format!("{p}.mlp.fc2"), &[DIM, DIM * 4], DIM)?;
            blocks.push(VitBlock::load(t, &p, 1e-6, DIM)?);
        }
        let mut projections = Vec::new();
        for i in 0..4 {
            let p = format!("head.projects.{i}");
            weights(t, &p, &[PROJ, DIM, 1, 1], PROJ)?;
            projections.push(Dense::load(t, &p, true)?);
        }
        Ok(Self {
            mean: t.f32("image_mean")?,
            std: t.f32("image_std")?,
            patch,
            tokens,
            blocks,
            projections,
            norm: Norm::load(t, "backbone.norm", 1e-6, DIM)?,
        })
    }

    fn encode(&self, image: &RgbImage) -> Vec<f32> {
        let rgb: Vec<_> = image.data.iter().map(|&v| v as f32 / 255.0).collect();
        let mut scaled = crate::unlimited_ocr::interp_bicubic_aa(&rgb, image.width, SIDE, 3);
        for pixel in scaled.as_chunks_mut::<3>().0 {
            for c in 0..3 {
                pixel[c] = (pixel[c] - self.mean[c]) / self.std[c];
            }
        }
        let size = GRID * PATCH;
        let input = crate::step1x::resize_bilinear_aa(&scaled, SIDE, SIDE, size, size);
        // Fold the patch embedding convolution into a matrix product in the
        // checkpoint's channel, row, column order.
        let mut patches = vec![0.0; GRID * GRID * PATCH_DIM];
        for_chunks(&mut patches, GRID * PATCH_DIM, true, |y, row| {
            for (x, patch) in row.as_chunks_mut::<PATCH_DIM>().0.iter_mut().enumerate() {
                for yy in 0..PATCH {
                    for xx in 0..PATCH {
                        let i = ((y * PATCH + yy) * size + x * PATCH + xx) * 3;
                        for c in 0..3 {
                            patch[(c * PATCH + yy) * PATCH + xx] = input[i + c];
                        }
                    }
                }
            }
        });
        let n = GRID * GRID;
        let mut x = self.tokens.clone();
        add_inplace(&mut x[DIM..], &self.patch.fwd(&patches, n));
        let mut projected = vec![0.0; n * PROJ];
        for (i, block) in self.blocks.iter().enumerate() {
            block.fwd(&mut x, n + 1, 16, 1, None);
            if let Some(j) = i.checked_sub(BLOCKS - self.projections.len()) {
                let norm = self.norm.fwd(&x[DIM..]);
                add_inplace(&mut projected, &self.projections[j].fwd(&norm, n));
            }
        }
        projected
    }
}

fn coordinate(i: usize, size: usize) -> f32 {
    (2.0 * i as f32 + 1.0 - size as f32) / size as f32
}

fn with_uv(x: &[f32], size: usize) -> Vec<f32> {
    // UV spans the image normalised by half of its diagonal.
    let c = x.len() / (size * size);
    let mut out = vec![0.0; size * size * (c + 2)];
    for_chunks(&mut out, size * (c + 2), true, |y, row| {
        let v = coordinate(y, size) * std::f32::consts::FRAC_1_SQRT_2;
        for (i, pixel) in row.chunks_exact_mut(c + 2).enumerate() {
            let start = (y * size + i) * c;
            pixel[..c].copy_from_slice(&x[start..start + c]);
            pixel[c] = coordinate(i, size) * std::f32::consts::FRAC_1_SQRT_2;
            pixel[c + 1] = v;
        }
    });
    out
}

fn conv(t: &Tensors, p: &str, cin: usize, cout: usize) -> Result<Conv> {
    weights(t, p, &[cout, cin, 3, 3], cout)?;
    Conv::load_padded(t, p, 0, 0)
}

// Every 3×3 convolution in the head uses replicated edge pixels.
fn replicate(x: &[f32], size: usize, channels: usize) -> Vec<f32> {
    let row_len = size * channels;
    let mut out = vec![0.0; (size + 2) * (size + 2) * channels];
    for_chunks(&mut out, row_len + 2 * channels, size > 16, |y, dst| {
        let row = y.saturating_sub(1).min(size - 1) * row_len;
        let src = &x[row..row + row_len];
        dst[..channels].copy_from_slice(&src[..channels]);
        dst[channels..channels + row_len].copy_from_slice(src);
        dst[channels + row_len..].copy_from_slice(&src[row_len - channels..]);
    });
    out
}

fn convolve(c: &Conv, x: &[f32], size: usize) -> Vec<f32> {
    c.forward(&replicate(x, size, c.cin), size + 2, size + 2, 1).0
}

fn relu(x: &mut [f32]) {
    for_chunks(x, 16384, true, |_, block| block.iter_mut().for_each(|v| *v = v.max(0.0)));
}

struct Residual {
    norm: GroupNorm,
    expand: Conv,
    hidden_norm: GroupNorm,
    contract: Conv,
}

impl Residual {
    fn load(t: &Tensors, p: &str, c: usize) -> Result<Self> {
        let hidden = c * 2;
        weights(t, &format!("{p}.0"), &[c], c)?;
        weights(t, &format!("{p}.3"), &[hidden], hidden)?;
        Ok(Self {
            norm: GroupNorm::load(t, &format!("{p}.0"), 1, 1e-5)?,
            expand: conv(t, &format!("{p}.2"), c, hidden)?,
            hidden_norm: GroupNorm::load(t, &format!("{p}.3"), hidden / 32, 1e-5)?,
            contract: conv(t, &format!("{p}.5"), hidden, c)?,
        })
    }

    fn apply(&self, x: &mut [f32], size: usize) {
        let mut h = x.to_vec();
        self.norm.apply(&mut h, size * size, false);
        relu(&mut h);
        h = convolve(&self.expand, &h, size);
        self.hidden_norm.apply(&mut h, size * size, false);
        relu(&mut h);
        add_inplace(x, &convolve(&self.contract, &h, size));
    }
}

struct Stage {
    upsample: Deconv,
    conv: Conv,
    residual: [Residual; 2],
}

impl Stage {
    fn load(t: &Tensors, i: usize, cin: usize, cout: usize) -> Result<Self> {
        let p = format!("head.upsample_blocks.{i}");
        weights(t, &format!("{p}.0.0"), &[cin + 2, cout, 2, 2], cout)?;
        Ok(Self {
            upsample: Deconv::load(t, &format!("{p}.0.0"))?,
            conv: conv(t, &format!("{p}.0.1"), cout, cout)?,
            residual: [
                Residual::load(t, &format!("{p}.1.layers"), cout)?,
                Residual::load(t, &format!("{p}.2.layers"), cout)?,
            ],
        })
    }

    fn apply(&self, x: &[f32], size: usize) -> Vec<f32> {
        let (up, size, _) = self.upsample.fwd(&with_uv(x, size), size, size);
        let mut h = convolve(&self.conv, &up, size);
        drop(up);
        for r in &self.residual {
            r.apply(&mut h, size);
        }
        h
    }
}

struct Output {
    conv: Conv,
    linear: Dense,
    channels: usize,
}

impl Output {
    fn load(t: &Tensors, i: usize, channels: usize) -> Result<Self> {
        let p = format!("head.output_block.{i}");
        weights(t, &format!("{p}.2"), &[channels, 32, 1, 1], channels)?;
        Ok(Self {
            conv: conv(t, &format!("{p}.0"), STAGES[2] + 2, 32)?,
            linear: Dense::load(t, &format!("{p}.2"), true)?,
            channels,
        })
    }

    fn apply(&self, padded: &[f32], size: usize) -> Vec<f32> {
        let mut x = self.conv.forward(padded, SIDE + 2, SIDE + 2, 1).0;
        relu(&mut x);
        let y = self.linear.fwd(&x, SIDE * SIDE);
        crate::omnigen2::resize_bilinear(&y, SIDE, SIDE, self.channels, size, size)
    }
}

/// The MoGe v1 ViT-L model used for HunyuanWorld perspective views.
pub struct MoGe {
    encoder: Encoder,
    stages: Vec<Stage>,
    points: Output,
    mask: Output,
}

impl MoGe {
    /// Load `Ruicheng/moge-vitl`'s `model.pt` directly with the native tensor reader.
    pub fn load(path: &Path) -> Result<Self> {
        let mut t = Tensors::open_renamed(path, |key| {
            let name = key.strip_prefix("model.").unwrap_or(key);
            Some(name.replace(".ls1.gamma", ".gamma_1").replace(".ls2.gamma", ".gamma_2"))
        })
        .with_context(|| format!("open MoGe v1 {}", path.display()))?;
        t.set_split_f32(true);
        let encoder = Encoder::load(&t).context("load MoGe v1 ViT-L/14 encoder")?;
        let mut stages = Vec::new();
        let mut cin = PROJ;
        for (i, cout) in STAGES.into_iter().enumerate() {
            stages.push(Stage::load(&t, i, cin, cout)?);
            cin = cout;
        }
        Ok(Self {
            encoder,
            stages,
            points: Output::load(&t, 0, 3)?,
            mask: Output::load(&t, 1, 1)?,
        })
    }

    /// Optical-axis depth on the input grid for a **square 90°** view. Values are
    /// relative to the view's scale. Invalid pixels are positive infinity.
    pub fn infer(&self, image: &RgbImage) -> Result<Vec<f32>> {
        let side = image.width;
        ensure!(
            side > 0 && side == image.height && side.checked_mul(side).and_then(|n| n.checked_mul(3)) == Some(image.data.len()),
            "MoGe expects a square RGB perspective view"
        );
        let mut x = self.encoder.encode(image);
        let mut size = GRID;
        for stage in &self.stages {
            x = stage.apply(&x, size);
            size *= 2;
        }
        let c = STAGES[2];
        let features = crate::omnigen2::resize_bilinear(&x, size, size, c, SIDE, SIDE);
        drop(x);
        let padded = replicate(&with_uv(&features, SIDE), SIDE, c + 2);
        drop(features);
        let points = self.points.apply(&padded, side);
        let mask = self.mask.apply(&padded, side);
        Ok(depth(&points, &mask, side))
    }
}

// Fit the scalar camera-space shift by least-squares reprojection of a 64×64
// nearest-neighbour sample. At 90° both image-plane UV and focal length have the
// same factor 1/sqrt(2), which cancels from the normal equation.
fn fit_shift(points: &[f32], mask: &[f32], side: usize) -> f32 {
    let mut samples = Vec::with_capacity(64 * 64);
    for row in 0..64 {
        let y = row * side / 64;
        for col in 0..64 {
            let x = col * side / 64;
            let i = y * side + x;
            if mask[i] > 0.5 {
                let z = points[3 * i + 2].exp() as f64;
                let xy = [points[3 * i] as f64 * z, points[3 * i + 1] as f64 * z];
                let uv = [coordinate(x, side) as f64, coordinate(y, side) as f64];
                samples.push((xy, z, uv));
            }
        }
    }
    if samples.len() < 2 {
        return 0.0;
    }
    let residual = |shift: f64| {
        let mut error = 0.0;
        let mut gradient = 0.0;
        let mut curvature = 0.0;
        for &(xy, z, uv) in &samples {
            let inv = 1.0 / (z + shift);
            for i in 0..2 {
                let projected = xy[i] * inv;
                let r = projected - uv[i];
                let jac = -projected * inv;
                error += r * r;
                gradient += jac * r;
                curvature += jac * jac;
            }
        }
        (error, gradient, curvature)
    };
    let mut shift = 0.0;
    let mut state = residual(shift);
    for _ in 0..32 {
        let (error, gradient, curvature) = state;
        if !curvature.is_finite() || curvature <= 1e-24 {
            break;
        }
        let mut step = -gradient / curvature;
        let mut next = residual(shift + step);
        for _ in 0..12 {
            if next.0 < error {
                break;
            }
            step *= 0.5;
            next = residual(shift + step);
        }
        if !next.0.is_finite() || next.0 >= error {
            break;
        }
        shift += step;
        if error - next.0 <= 1e-3 * error {
            break;
        }
        state = next;
    }
    shift as f32
}

fn depth(points: &[f32], mask: &[f32], side: usize) -> Vec<f32> {
    let shift = fit_shift(points, mask, side);
    points
        .as_chunks::<3>()
        .0
        .iter()
        .zip(mask)
        .map(|(point, &m)| {
            let z = point[2].exp() + shift;
            if m > 0.5 && z > 0.0 && z.is_finite() { z } else { f32::INFINITY }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reprojection_recovers_axis_depth_and_ignores_invalid_pixels() {
        let side = 64;
        for shift in [-0.15, 0.0, 0.75] {
            let mut points = Vec::new();
            let mut mask = Vec::new();
            let mut expected = Vec::new();
            for y in 0..side {
                for x in 0..side {
                    if x == 0 {
                        points.extend([100.0, 20.0, 5.0]);
                        mask.push(0.5);
                        expected.push(f32::INFINITY);
                        continue;
                    }
                    let z = 1.0 + (x + y) as f32 / side as f32;
                    let raw = z - shift;
                    points.extend([coordinate(x, side) * z / raw, coordinate(y, side) * z / raw, raw.ln()]);
                    mask.push(1.0);
                    expected.push(z);
                }
            }
            let result = depth(&points, &mask, side);
            for (&z, target) in result.iter().zip(expected) {
                assert!(z == target || (z - target).abs() < 1e-5, "z {z}, expected {target}");
            }
        }
        assert_eq!(depth(&[0.0; 12], &[0.0; 4], 2), [f32::INFINITY; 4]);
    }

    #[test]
    fn pixel_centres_and_replicated_border() {
        let features = [1.0, 2.0, 3.0, 4.0];
        let xy = with_uv(&features, 2);
        let half = std::f32::consts::FRAC_1_SQRT_2 * 0.5;
        assert_eq!(xy, [1.0, -half, -half, 2.0, half, -half, 3.0, -half, half, 4.0, half, half]);
        let padded = replicate(&xy, 2, 3);
        for y in 0usize..4 {
            for x in 0usize..4 {
                let i = (y * 4 + x) * 3;
                let j = ((y.clamp(1, 2) - 1) * 2 + x.clamp(1, 2) - 1) * 3;
                assert_eq!(padded[i..i + 3], xy[j..j + 3]);
            }
        }
    }

    /// Reference from `MoGeModel.infer(..., fov_x=90, use_fp16=False)`. Use a
    /// procedural image so this check needs only the official checkpoint.
    #[test]
    #[ignore = "requires OXINFER_MOGE_MODEL pointing to Ruicheng/moge-vitl/model.pt"]
    fn real_checkpoint_matches_pytorch() -> Result<()> {
        let model = MoGe::load(Path::new(&std::env::var_os("OXINFER_MOGE_MODEL").context("OXINFER_MOGE_MODEL")?))?;
        let mut data = Vec::with_capacity(512 * 512 * 3);
        for y in 0..512 {
            for x in 0..512 {
                if y < 240 {
                    data.extend([100 + (y / 3) as u8, 145 + (y / 3) as u8, 235]);
                } else {
                    let gray = 40 + 100 * ((x / 24 + y / 32) % 2) as u8;
                    data.extend([gray; 3]);
                }
            }
        }
        let z = model.infer(&RgbImage {
            width: 512,
            height: 512,
            data,
        })?;
        let valid = z.iter().filter(|d| d.is_finite()).count();
        assert!(valid.abs_diff(139_776) < 256, "valid pixels {valid}");
        assert_eq!(z[128], f32::INFINITY);
        for (x, y, expected) in [
            (256, 256, 0.55853933),
            (511, 511, 0.53630894),
            (1, 400, 0.5477677),
            (256, 448, 0.54534787),
        ] {
            let d = z[y * 512 + x];
            assert!((d - expected).abs() < 0.002, "depth at ({x},{y}) is {d}, expected {expected}");
        }
        Ok(())
    }
}
