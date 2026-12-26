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

/// DubIt (`DubItPipeline`): the video to dub (with its soundtrack) and its conditioning strength.
/// The clip takes the video's frames (snapped to `8 k + 1`) and rate; the video is the reference
/// of both stages, the LoRA on in both; its soundtrack's latents are appended to the audio rows
/// as clean reference rows at negative times ([`audio_reference_positions`]), the first stage's
/// audio in their place in the second stage, whose audio stays as the first left it.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct DubIt {
    pub video: VideoInput,
    pub strength: f32,
}

impl DubIt {
    pub fn new(video: VideoInput, strength: f32) -> Self {
        Self { video, strength }
    }
}

/// `patchify_audio_reference_latent(negative_positions=True)`: the positions (middles, seconds)
/// of `n` audio reference rows, moved before 0 by their own span and 0.04 s.
pub fn audio_reference_positions(n: usize) -> Vec<f32> {
    let at = |i: usize| ((i * 4) as f32 + 1.0 - 4.0).max(0.0) * 160.0 / 16000.0;
    let end = at(n);
    (0..n)
        .map(|i| {
            let (s, e) = (at(i) - end - 0.04, at(i + 1) - end - 0.04);
            (s + e) / 2.0
        })
        .collect()
}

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
/// scale` encoded (`tiled`: in the VAE's default tiles, `TileSizeConfig.default()`, as DubIt
/// encodes its reference), with its latent grid `(t, h, w)`.
pub fn reference_rows(
    enc: &VideoEncoder,
    r: &VideoInput,
    frames: usize,
    (w, h): (usize, usize),
    (scale, temporal): (usize, usize),
    tiled: bool,
) -> Result<(Vec<f32>, (usize, usize, usize))> {
    if !w.is_multiple_of(scale * SPACE_SCALE) || !h.is_multiple_of(scale * SPACE_SCALE) {
        bail!(
            "IC-LoRA: the stage's size ({w}x{h}) must be a multiple of {} (the LoRA's reference_downscale_factor {scale} times {SPACE_SCALE})",
            scale * SPACE_SCALE
        );
    }
    let v = reference_frames(r, frames, w / scale, h / scale, temporal)?;
    let z = if tiled {
        enc.encode_tiled(&v, &mut |_, _| {})
    } else {
        enc.encode(&v)
    };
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

/// `FixedSizeSpatialTiling` (`--tile`): the transformer run per step over fixed windows of
/// `height x width` pixels, their predictions blended (`TiledDiffusionModel`); the overlaps are
/// half the window's sides rounded down to 32 pixels (`spatial_tiled_ic_lora_stages`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tiling {
    pub height: usize,
    pub width: usize,
}

impl Tiling {
    /// The reference's default window: its stage-2 size, 1024 x 1536 (`LTX_2_3_PARAMS`).
    pub const DEFAULT: Self = Self { height: 1024, width: 1536 };

    /// The window's checks (`spatial_tiled_ic_lora_stages`): at least 64 pixels, multiples of 32.
    pub fn check(&self) -> Result<()> {
        if self.height < 64 || self.width < 64 {
            bail!("IC-LoRA tiles: the tile height and width must be at least 64 pixels");
        }
        if !self.height.is_multiple_of(32) || !self.width.is_multiple_of(32) {
            bail!("IC-LoRA tiles: the tile height and width must be multiples of 32");
        }
        Ok(())
    }

    /// Whether a stage of `w x h` pixels takes more than one window.
    pub fn splits(&self, w: usize, h: usize) -> bool {
        h > self.height || w > self.width
    }
}

/// One axis' interval of a tile on the latent grid and its blend weights.
#[derive(Clone, Debug, PartialEq)]
pub struct Span {
    pub start: usize,
    pub end: usize,
    pub mask: Vec<f32>,
}

/// `torch.linspace(a, b, n)`, rounded once to float32 (torch's own float32 values differ from
/// these by an ulp at some points: its vectorized and scalar paths round differently).
fn linspace(a: f32, b: f32, n: usize) -> Vec<f32> {
    if n == 1 {
        return vec![a];
    }
    let (a, b) = (a as f64, b as f64);
    let step = (b - a) / (n - 1) as f64;
    (0..n)
        .map(|i| if i < n / 2 { a + step * i as f64 } else { b - step * (n - 1 - i) as f64 } as f32)
        .collect()
}

/// `compute_trapezoidal_mask_1d(length, left, right)`.
fn trapezoid(length: usize, left: usize, right: usize) -> Vec<f32> {
    let (left, right) = (left.min(length), right.min(length));
    let mut m = vec![1f32; length];
    if left > 0 {
        let f = linspace(0.0, 1.0, left + 2);
        for (i, v) in m[..left].iter_mut().enumerate() {
            *v *= f[i + 1];
        }
    }
    if right > 0 {
        let f = linspace(1.0, 0.0, right + 2);
        for (i, v) in m[length - right..].iter_mut().enumerate() {
            *v *= f[i + 1];
        }
    }
    m.iter_mut().for_each(|v| *v = v.clamp(0.0, 1.0));
    m
}

/// `split_by_size_pinned(size, min_overlap)` over `n` cells, with the trapezoidal masks.
pub fn split_pinned(n: usize, size: usize, min_overlap: usize) -> Vec<Span> {
    if n <= size {
        return vec![Span {
            start: 0,
            end: n,
            mask: vec![1.0; n],
        }];
    }
    let limit = 2.max(1 + (n - size) / size.div_ceil(2));
    let mut count = 2;
    while count < limit && (((count * size) as f64 - n as f64) / (count - 1) as f64) < min_overlap as f64 {
        count += 1;
    }
    let (base, rem) = ((n - size) / (count - 1), (n - size) % (count - 1));
    let mut origins = vec![0usize];
    for i in 0..count - 1 {
        origins.push(origins[i] + base + usize::from(i < rem));
    }
    (0..count)
        .map(|i| {
            let start = origins[i];
            let left = if i == 0 { 0 } else { origins[i - 1] + size - start };
            let right = if i == count - 1 { 0 } else { start + size - origins[i + 1] };
            Span {
                start,
                end: start + size,
                mask: trapezoid(size, left, right),
            }
        })
        .collect()
}

/// A tile's rows of a stage and how they blend (`VideoModalityTilingHelper`'s plan).
#[derive(Clone, Debug, PartialEq)]
pub struct TileRun {
    /// The rows the tile runs: its window's clip rows (frame-major), then the conditioning rows
    /// it keeps (in order).
    pub keep: Vec<usize>,
    /// The clip rows among them (the first ones) and the rows of the window's first frame.
    pub clip_rows: usize,
    pub frame_rows: usize,
    /// Per kept row: its weight in the blend (the windows' masks; `1 / tiles keeping it` for a
    /// conditioning row).
    pub weight: Vec<f32>,
    /// The pixels subtracted from the rows' y and x positions (the window's origin).
    pub shift: (f32, f32),
}

/// The windows of a stage's `(lt, lh, lw)` clip (`clip_end`: the end of its last latent frame's
/// time span) with conditioning rows whose boxes (`[t0, t1, y0, y1, x0, x1]`: seconds and
/// pixels, the reference's position bounds) are `cond`: a conditioning row goes to each window it
/// overlaps on every axis, or to all with a negative start time (`_all_tiles_cond_keep`; time
/// never splits).
pub fn tile_plan((lt, lh, lw): (usize, usize, usize), clip_end: f32, cond: &[[f32; 6]], t: &Tiling) -> Vec<TileRun> {
    let s = super::SPACE_SCALE;
    let ys = split_pinned(lh, t.height / s, (t.height / 2) / 32 * 32 / s);
    let xs = split_pinned(lw, t.width / s, (t.width / 2) / 32 * 32 / s);
    let clip = lt * lh * lw;
    let mut plans = Vec::new();
    let mut keepers = vec![0usize; cond.len()];
    let keeps = |b: &[f32; 6], y: &Span, x: &Span| {
        let (ty0, ty1) = ((y.start * s) as f32, (y.end * s) as f32);
        let (tx0, tx1) = ((x.start * s) as f32, (x.end * s) as f32);
        b[0] < 0.0 || (b[0] < clip_end && b[1] > 0.0 && b[2] < ty1 && b[3] > ty0 && b[4] < tx1 && b[5] > tx0)
    };
    for y in &ys {
        for x in &xs {
            let mut keep = Vec::new();
            let mut weight = Vec::new();
            for f in 0..lt {
                for (iy, yy) in (y.start..y.end).enumerate() {
                    for (ix, xx) in (x.start..x.end).enumerate() {
                        keep.push((f * lh + yy) * lw + xx);
                        weight.push(y.mask[iy] * x.mask[ix]);
                    }
                }
            }
            let clip_rows = keep.len();
            for (i, b) in cond.iter().enumerate() {
                if keeps(b, y, x) {
                    keep.push(clip + i);
                    keepers[i] += 1;
                }
            }
            plans.push(TileRun {
                keep,
                clip_rows,
                frame_rows: (y.end - y.start) * (x.end - x.start),
                weight,
                shift: ((y.start * s) as f32, (x.start * s) as f32),
            });
        }
    }
    for p in &mut plans {
        let w: Vec<f32> = p.keep[p.clip_rows..].iter().map(|&r| 1.0 / keepers[r - clip] as f32).collect();
        p.weight.extend(w);
    }
    plans
}

/// The time spans (seconds) of a clip's `lt` latent frames at `fps` (`get_pixel_coords` with
/// the causal fix), of a reference's at its rate (`fps / temporal`, moved back as
/// [`reference_positions`] moves it), and of a one-frame guide at frame `k`.
pub fn clip_times(lt: usize, fps: f32) -> Vec<(f32, f32)> {
    reference_times(lt, fps, 1)
}

pub fn reference_times(lt: usize, fps: f32, temporal: usize) -> Vec<(f32, f32)> {
    let rate = fps / temporal as f32;
    let shift = (temporal as f32 - 1.0) / fps;
    let bound = |k: usize| -> f32 {
        let t = ((k * TIME_SCALE) as f32 + 1.0 - TIME_SCALE as f32).max(0.0) / rate;
        if temporal != 1 { (t - shift).max(0.0) } else { t }
    };
    (0..lt).map(|f| (bound(f), bound(f + 1))).collect()
}

pub fn guide_times(k: usize, fps: f32) -> Vec<(f32, f32)> {
    vec![(k as f32 / fps, (k + 1) as f32 / fps)]
}

/// `TiledDiffusionModel` over `X0Model`: each window's rows of `v` (its clip rows, the
/// conditioning rows it keeps; their positions moved to the window's origin, the mask's rows of
/// them) through the transformer with the whole audio stream `a`; the denoised video rows
/// (`x - t v`, rows `widths.0` wide) summed by the windows' weights (rows no window keeps stay 0,
/// as the reference's), the audio's averaged.
pub fn tiled_x0(
    dit: &super::dit::Dit,
    v: &super::dit::StreamIn,
    a: &super::dit::StreamIn,
    (w, aw): (usize, usize),
    ptb: &super::dit::Perturb,
    mask: Option<&super::dit::SelfMask>,
    tiles: &[TileRun],
) -> (Vec<f32>, Vec<f32>) {
    let mut vo = vec![0f32; v.x.len()];
    let mut ao = vec![0f32; a.x.len()];
    let x0 = |x: &[f32], vel: &[f32], t: &[f32], w: usize| -> Vec<f32> { (0..x.len()).map(|i| x[i] - vel[i] * t[i / w]).collect() };
    for tile in tiles {
        let k = &tile.keep;
        let tx: Vec<f32> = k.iter().flat_map(|&r| v.x[r * w..(r + 1) * w].iter().copied()).collect();
        let tt: Vec<f32> = k.iter().map(|&r| v.t[r]).collect();
        let tt64: Option<Vec<f64>> = v.t64.map(|t| k.iter().map(|&r| t[r]).collect());
        let tp: Vec<f32> = k
            .iter()
            .flat_map(|&r| [v.pos[3 * r], v.pos[3 * r + 1] - tile.shift.0, v.pos[3 * r + 2] - tile.shift.1])
            .collect();
        let m = mask.map(|m| m.select(k));
        let sub = super::dit::StreamIn {
            x: &tx,
            t: &tt,
            sigma: v.sigma,
            pos: &tp,
            ctx: v.ctx,
            keyframe_rows: tile.frame_rows.min(v.keyframe_rows),
            slot_rows: 0..0,
            t64: tt64.as_deref(),
            sigma64: v.sigma64,
        };
        let (vv, av) = dit.forward_masked(&sub, a, ptb, m.as_ref());
        let d = x0(&tx, &vv, &tt, w);
        for (i, &r) in k.iter().enumerate() {
            let g = tile.weight[i];
            for (o, &x) in vo[r * w..(r + 1) * w].iter_mut().zip(&d[i * w..(i + 1) * w]) {
                *o += x * g;
            }
        }
        let da = x0(a.x, &av, a.t, aw);
        ao.iter_mut().zip(&da).for_each(|(o, &x)| *o += x);
    }
    let n = tiles.len() as f32;
    ao.iter_mut().for_each(|x| *x /= n);
    (vo, ao)
}

/// The boxes (`[t0, t1, y0, y1, x0, x1]`) of a latent grid's rows (`(lh, lw)` per frame of
/// `times`, frame-major) with height and width times `scale` (a reference's), as [`tile_plan`]
/// reads them.
pub fn grid_boxes(times: &[(f32, f32)], (lh, lw): (usize, usize), scale: usize) -> Vec<[f32; 6]> {
    let s = (super::SPACE_SCALE * scale) as f32;
    let mut b = Vec::with_capacity(times.len() * lh * lw);
    for &(t0, t1) in times {
        for y in 0..lh {
            for x in 0..lw {
                b.push([t0, t1, y as f32 * s, (y + 1) as f32 * s, x as f32 * s, (x + 1) as f32 * s]);
            }
        }
    }
    b
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `split_by_size_pinned`'s windows and the trapezoidal masks summing to 1.
    #[test]
    fn pinned_windows() {
        // One window when it fits.
        assert_eq!(split_pinned(10, 16, 8).len(), 1);
        // 48 cells in windows of 32 with at least 16 shared: two windows at 0 and 16.
        let w = split_pinned(48, 32, 16);
        assert_eq!(w.iter().map(|s| (s.start, s.end)).collect::<Vec<_>>(), vec![(0, 32), (16, 48)]);
        // 100 cells, windows of 32, 16 shared: the count grows to 5 (origins 0, 17, 34, 51, 68).
        let w = split_pinned(100, 32, 16);
        assert_eq!(w.iter().map(|s| s.start).collect::<Vec<_>>(), vec![0, 17, 34, 51, 68]);
        for n in [48, 100, 33] {
            let w = split_pinned(n, 32, 16);
            let mut sum = vec![0f32; n];
            for s in &w {
                for (i, m) in s.mask.iter().enumerate() {
                    sum[s.start + i] += m;
                }
            }
            assert!(sum.iter().all(|v| (v - 1.0).abs() < 1e-6), "{n}: {sum:?}");
        }
        let t5 = trapezoid(5, 2, 1);
        for (a, b) in t5.iter().zip([1.0 / 3.0, 2.0 / 3.0, 1.0, 1.0, 0.5]) {
            assert!((a - b).abs() < 1e-7, "{t5:?}");
        }
        // The plan: a 2 x 3 grid in windows of 2 x 2 (64 px), a conditioning row over the right column.
        let t = Tiling { height: 64, width: 64 };
        // Rows over the right column (kept by the second window alone) and over the middle (both).
        let p = tile_plan(
            (1, 2, 3),
            1.0 / 24.0,
            &[
                [0.0, 0.01, 0.0, 64.0, 64.0, 96.0],
                [0.0, 0.01, 0.0, 32.0, 40.0, 50.0],
                [0.05, 0.1, 0.0, 64.0, 0.0, 96.0],
            ],
            &t,
        );
        assert_eq!(p.len(), 2);
        // (The third starts after the clip: no window keeps it.)
        assert_eq!(p[0].keep, vec![0, 1, 3, 4, 7]);
        assert_eq!(p[1].keep, vec![1, 2, 4, 5, 6, 7]);
        assert_eq!((p[1].clip_rows, p[1].shift), (4, (0.0, 32.0)));
        assert_eq!((p[0].weight[4], p[1].weight[4], p[1].weight[5]), (0.5, 1.0, 0.5));
        // The clip rows' weights sum to 1 over the windows.
        assert_eq!(p[0].weight[1] + p[1].weight[0], 1.0);
    }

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
