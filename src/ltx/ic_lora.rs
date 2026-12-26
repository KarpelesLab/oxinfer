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
//! Not done: the attention masks (`--conditioning-attention-mask`, a strength below 1), the
//! tiled stages, EXR / HDR references, the source audio.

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
