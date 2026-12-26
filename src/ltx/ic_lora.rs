//! IC-LoRA runs (`ltx_pipelines.ic_lora.ICLoraPipeline`): an in-context LoRA (LTX-2.3's
//! `Lightricks/LTX-2.3-22b-IC-LoRA-*`: union control, motion tracks, ...) with reference videos
//! (`--video-conditioning PATH STRENGTH`: depth, pose, edges, tracks, as the LoRA was trained on)
//! appended to the first stage's video rows as clean latents (`VideoConditionByReferenceLatent`),
//! the LoRA on in that stage only; the second stage is the plain distilled one (the bare
//! checkpoint, no references) unless `--stage-2-ic-lora`.
//!
//! A reference's frames (the clip's first ones) are resized and center-cropped to the stage's
//! size over the LoRA's `reference_downscale_factor` (its metadata; the union control LoRA's is
//! 2: references at half the size), every `reference_temporal_scale_factor`-th frame kept after
//! the first, encoded by the video VAE; their rows' positions are those of their own latent grid
//! with the spatial axes times the downscale factor and time at the reference's rate, shifted so
//! the last patch ends with the clip's.
//!
//! The references' attention with the clip's rows (`ConditioningItemAttentionStrengthWrapper`):
//! `--conditioning-attention-strength S` scales it, `--conditioning-attention-mask FILE[:S]` per
//! row by a grayscale mask video ([`latent_mask`], [`crate::ltx::dit::SelfMask`]).

use super::vae::{Vid, VideoEncoder};
use super::{Image, SPACE_SCALE, TIME_SCALE, VideoInput, resize_center_crop};
use anyhow::{Result, bail};
use std::path::PathBuf;

/// A reference video of an IC-LoRA run and its conditioning strength (1: kept clean).
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct Reference {
    pub video: VideoInput,
    pub strength: f32,
}

impl Reference {
    pub fn new(video: VideoInput, strength: f32) -> Self {
        Self { video, strength }
    }
}

/// The LoRAs' `reference_downscale_factor` and `reference_temporal_scale_factor` (metadata; 1
/// when absent): LoRAs that disagree are refused, as the reference refuses them.
pub fn reference_factors(loras: &[(PathBuf, f32)]) -> Result<(usize, usize)> {
    let (mut scale, mut temporal) = (1usize, 1usize);
    for (path, _) in loras {
        let st = crate::safetensors::SafeTensors::open(path, false)?;
        let read = |k: &str| -> Result<usize> {
            match st.metadata(k) {
                Some(v) => match v.trim().parse::<usize>() {
                    Ok(n) if n >= 1 => Ok(n),
                    _ => bail!("{}: {k} {v:?}", path.display()),
                },
                None => Ok(1),
            }
        };
        for (k, cur) in [
            ("reference_downscale_factor", &mut scale),
            ("reference_temporal_scale_factor", &mut temporal),
        ] {
            let v = read(k)?;
            if v != 1 {
                if *cur != 1 && *cur != v {
                    bail!("conflicting {k} values in the LoRAs: {cur} and {v} ({})", path.display());
                }
                *cur = v;
            }
        }
    }
    Ok((scale, temporal))
}

/// `append_ic_lora_reference_video_conditionings`' frames: the first `frames` of `r` (fewer
/// when it is shorter), resized and center-cropped to `w x h`, in `[-1, 1]`, then (`temporal`
/// above 1) frame 0 and every `temporal`-th after it.
pub fn reference_frames(r: &VideoInput, frames: usize, w: usize, h: usize, temporal: usize) -> Result<Vid> {
    let n = frames.min(r.frames.len());
    if n == 0 {
        bail!("IC-LoRA: a reference video has no frames");
    }
    let keep: Vec<usize> = std::iter::once(0).chain((1..n).step_by(temporal.max(1))).collect();
    let mut v = Vid::new(keep.len(), h, w, 3);
    for (f, &i) in keep.iter().enumerate() {
        let img = Image {
            width: r.width,
            height: r.height,
            rgb: r.frames[i].clone(),
        };
        let px = resize_center_crop(&img, w, h);
        for (o, &b) in v.data[f * w * h * 3..(f + 1) * w * h * 3].iter_mut().zip(&px) {
            *o = b / 127.5 - 1.0;
        }
    }
    Ok(v)
}

/// The latent rows (`[t * h * w, c]`) of a reference: [`reference_frames`] at `w / scale x h /
/// scale` encoded, with its latent grid `(t, h, w)`.
pub fn reference_rows(
    enc: &VideoEncoder,
    r: &VideoInput,
    frames: usize,
    (w, h): (usize, usize),
    (scale, temporal): (usize, usize),
) -> Result<(Vec<f32>, (usize, usize, usize))> {
    if !w.is_multiple_of(scale * SPACE_SCALE) || !h.is_multiple_of(scale * SPACE_SCALE) {
        bail!(
            "IC-LoRA: the stage's size ({w}x{h}) must be a multiple of {} (the LoRA's reference_downscale_factor {scale} times {SPACE_SCALE})",
            scale * SPACE_SCALE
        );
    }
    let v = reference_frames(r, frames, w / scale, h / scale, temporal)?;
    let z = enc.encode(&v);
    Ok((z.data, (z.t, z.h, z.w)))
}

/// `_load_mask_video`: the first `frames` of a mask video resized and center-cropped to `w x h`
/// as the references are, the mean of its channels mapped from `[-1, 1]` to `[0, 1]`: `[f, h, w]`
/// and its frame count.
pub fn mask_pixels(mask: &VideoInput, frames: usize, w: usize, h: usize) -> Result<(Vec<f32>, usize)> {
    let v = reference_frames(mask, frames, w, h, 1)?;
    let px = v
        .data
        .chunks(3)
        .map(|c| (((c[0] + c[1] + c[2]) / 3.0 + 1.0) / 2.0).clamp(0.0, 1.0))
        .collect();
    Ok((px, v.t))
}

/// `downsample_mask_video_to_latent`: the pixel mask (`[f, h, w]`) over a reference's latent grid
/// `(lt, lh, lw)`: each frame area-averaged to `lh x lw` (`interpolate(mode="area")`), the first
/// frame alone, then the rest in groups of `(f - 1) / (lt - 1)` frames averaged; one weight per
/// latent row.
pub fn latent_mask(px: &[f32], (f, h, w): (usize, usize, usize), (lt, lh, lw): (usize, usize, usize)) -> Result<Vec<f32>> {
    if f == 0 || px.len() != f * h * w {
        bail!("IC-LoRA attention mask: {} values for {f} frames of {w}x{h}", px.len());
    }
    // Adaptive average pooling: output i over inputs floor(i n / m) .. ceil((i + 1) n / m).
    let span = |i: usize, n: usize, m: usize| (i * n / m, ((i + 1) * n).div_ceil(m));
    let mut area = vec![0f32; f * lh * lw];
    for k in 0..f {
        let fr = &px[k * h * w..(k + 1) * h * w];
        for y in 0..lh {
            let (y0, y1) = span(y, h, lh);
            for x in 0..lw {
                let (x0, x1) = span(x, w, lw);
                let mut s = 0f32;
                for yy in y0..y1 {
                    s += fr[yy * w + x0..yy * w + x1].iter().sum::<f32>();
                }
                area[(k * lh + y) * lw + x] = s / ((y1 - y0) * (x1 - x0)) as f32;
            }
        }
    }
    let plane = lh * lw;
    let mut out = area[..plane].to_vec();
    if f > 1 && lt > 1 {
        if !(f - 1).is_multiple_of(lt - 1) {
            bail!(
                "IC-LoRA attention mask: {f} frames are not compatible with {lt} latent frames ((frames - 1) must be divisible by {})",
                lt - 1
            );
        }
        let t = (f - 1) / (lt - 1);
        for g in 0..lt - 1 {
            for i in 0..plane {
                let s: f32 = (0..t).map(|j| area[(1 + g * t + j) * plane + i]).sum();
                out.push(s / t as f32);
            }
        }
    } else if lt > 1 {
        bail!("IC-LoRA attention mask: one frame for {lt} latent frames");
    }
    Ok(out)
}

/// `VideoConditionByReferenceLatent.apply_to`'s positions (`[t, y, x]` per row, the middle of
/// each patch) of a reference's `(lt, lh, lw)` latent grid: the pixel bounds with the causal
/// fix, time over `fps / temporal` and (`temporal` above 1) moved back by `temporal - 1` of the
/// clip's frames (clamped at 0), height and width times `scale`.
pub fn reference_positions(lt: usize, lh: usize, lw: usize, fps: f32, scale: usize, temporal: usize) -> Vec<f32> {
    let rate = fps / temporal as f32;
    let shift = (temporal as f32 - 1.0) / fps;
    let bound = |k: usize| -> f32 {
        let t = ((k * TIME_SCALE) as f32 + 1.0 - TIME_SCALE as f32).max(0.0) / rate;
        if temporal != 1 { (t - shift).max(0.0) } else { t }
    };
    let s = scale as f32;
    let mut p = Vec::with_capacity(lt * lh * lw * 3);
    for f in 0..lt {
        let t = (bound(f) + bound(f + 1)) / 2.0;
        for y in 0..lh {
            for x in 0..lw {
                let yy = ((y * SPACE_SCALE) as f32 + ((y + 1) * SPACE_SCALE) as f32) / 2.0 * s;
                let xx = ((x * SPACE_SCALE) as f32 + ((x + 1) * SPACE_SCALE) as f32) / 2.0 * s;
                p.extend_from_slice(&[t, yy, xx]);
            }
        }
    }
    p
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The latent mask: area means, the first frame alone, then groups of frames.
    #[test]
    fn latent_mask_pools_as_the_reference() {
        // 3 frames of 4 x 4 onto 2 latent frames of 2 x 2: frame 0, then frames 1 and 2 averaged.
        let mut px = vec![0f32; 3 * 16];
        px[0] = 1.0; // frame 0, pixel (0, 0): a quarter of latent (0, 0)
        px[16 + 5] = 1.0; // frame 1, pixel (1, 1): latent (0, 0) of the second group
        px[32..48].fill(0.5);
        let m = latent_mask(&px, (3, 4, 4), (2, 2, 2)).unwrap();
        assert_eq!(m.len(), 8);
        assert_eq!(m[0], 0.25);
        assert_eq!(&m[1..4], &[0.0, 0.0, 0.0]);
        assert!((m[4] - (0.25 + 0.5) / 2.0).abs() < 1e-7, "{}", m[4]);
        assert_eq!(m[5], 0.25);
        // Upsampling by area repeats (output 0..3 of 2 inputs: windows [0, 1), [0, 2), [1, 2)).
        let m = latent_mask(&[0.0, 1.0], (1, 1, 2), (1, 1, 3)).unwrap();
        assert_eq!(m, vec![0.0, 0.5, 1.0]);
        assert!(latent_mask(&[0.0; 4 * 4], (4, 2, 2), (3, 1, 1)).is_err());
    }

    /// At scale 1 and the clip's rate the positions are the clip's own.
    #[test]
    fn positions_match_the_clip() {
        assert_eq!(
            reference_positions(3, 2, 4, 24.0, 1, 1),
            super::super::video_positions(3, 2, 4, 24.0)
        );
        let p = reference_positions(2, 1, 1, 24.0, 2, 1);
        // Patch (0, 0): the middle of 32 pixels, times 2.
        assert_eq!(&p[1..3], &[32.0, 32.0]);
        // Temporal 2: frame 0 spans [0, 1) / 12 shifted back by 1 / 24 and clamped: [0, 1 / 24).
        let q = reference_positions(2, 1, 1, 24.0, 1, 2);
        assert!((q[0] - 0.5 / 24.0).abs() < 1e-7, "{}", q[0]);
        // Frame 1: pixels [1, 9) at 12 fps, minus 1 / 24.
        let want = ((1.0 / 12.0 - 1.0 / 24.0) + (9.0 / 12.0 - 1.0 / 24.0)) / 2.0;
        assert!((q[3] - want).abs() < 1e-6, "{} vs {want}", q[3]);
    }
}
