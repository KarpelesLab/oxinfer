//! MiniMax-H3: text to video and first / last frame to video (the `t2va` / `fl2va` tasks of the
//! `transformer/` checkpoint), following diffusers' modular `minimax_h3` pipeline:
//!
//! - the prompt verbatim (no chat template, no BOS or other token around it) through the
//!   Qwen3-VL text encoder with the release's tokenizer, which has seven tokens more than Qwen's
//!   ([`EXTRA_TOKENS`]: `<d>` ... `</d>` around a line of dialogue),
//!   conditioning on `hidden_states[50]`; a keyframe prepends `"<Picture i>: "` and its vision
//!   block, whose rows are tagged as video;
//! - `17 n + 5` frames at 24 fps on a canvas whose sides are multiples of 32: `5 n + 2` latent
//!   frames of `h / 16 x w / 16`, 24 channels, in 2x2 patches;
//! - one packed sequence `[text | keyframe rows | audio rows | video rows]`. Rotary positions: text
//!   rows `(i, 0, 0)`; a video frame at time `n_text + 5/3 * (0, 1, 5, 9, 13, 17, 18, ...)` (the
//!   VAE's 1 + 4 + 4 + 4 + 4 frames per 5 latents) with the aspect-normalized `(y, x)` grid of
//!   H3-Image; a first keyframe at the first frame's time, a last one at `n_text + span - 5/3` (`span`:
//!   the sum of every latent frame's `5/3 * (1 | 4)`); the stereo soundtrack's latents
//!   (40 per second and channel, channel-major) at time `n_text + k`, pinned to the left (first
//!   channel) and right (second channel) ends of the width grid;
//! - two rectified-flow schedules stepped in one forward: `linspace(1, 0, steps)` shifted by 12
//!   (video) and 3 (audio), `steps - 1` evaluations, the timestep `1 - sigma`; keyframe rows are
//!   noised to `t = 0.999` and held there (never stepped); Euler as the blend
//!   `x = r x + (1 - r) (x + (1 - t) v)`, `r = sigma_next / sigma`. The checkpoint is
//!   guidance-distilled: one forward per step, no negative prompt;
//! - the video VAE's ViT decoder ([`super::vae::VaeDecoder::decode_video`]), ImageNet
//!   de-normalization, 8-bit rounding.
//!
//! - the audio rows, one sequence per stereo channel, through the audio VAE's decoder
//!   ([`super::audio_vae::AudioDecoder`]): `latents * latents_std + latents_mean`, 800 samples
//!   at 32 kHz per latent, each channel decoded on its own. Without an audio VAE the audio
//!   latents are still denoised (the model is trained on the joint sequence) and the video is
//!   silent.

use super::audio_vae::AudioDecoder;
use super::corrector::{Corrector, CorrectorSettings};
use super::dit::{Dit, DitConfig, PackedAv, TAG_AUDIO, TAG_IMAGE, TAG_TEXT};
use super::taeh3::Taeh3;
use super::vae::{VaeConfig, VaeDecoder};
use super::video_vae::VideoEncoder;
use crate::clock::Instant;
use crate::safetensors::ModelFiles;
pub use crate::sd::Image;
use crate::sd::ops::Rng;
use anyhow::{Context, Result, bail};
use std::path::{Path, PathBuf};

pub const FPS: usize = 24;
/// The `t` a keyframe's rows are held at.
pub const KEYFRAME_T: f32 = 0.999;
pub(crate) const AUDIO_CHANNELS: usize = 2;
pub(super) const PIXEL_MEAN: [f32; 3] = [0.485, 0.456, 0.406];
pub(super) const PIXEL_STD: [f32; 3] = [0.229, 0.224, 0.225];

/// Whether `path` is a single-file MiniMax-H3 transformer (ComfyUI's
/// `diffusion_models/minimax_h3_*.safetensors`: the release's tensor names, with the audio stream).
pub fn is_h3_transformer_file(path: &Path) -> bool {
    if !path.is_file() || path.extension().is_none_or(|e| e != "safetensors") {
        return false;
    }
    crate::safetensors::SafeTensors::open(path, false).is_ok_and(|st| {
        [
            "video_patch_proj.weight",
            "audio_patch_proj.weight",
            "blocks.0.attn.qkv_proj.weight",
        ]
        .iter()
        .all(|n| st.info(n).is_some())
    })
}

/// Whether `dir` is a MiniMax-H3 release in diffusers' layout (`MiniMaxH3ModularPipeline`), one of
/// the release's own partitions (`FL2VA/`, `Ref2VA/`: `MiniMaxH3Pipeline`), or a single-file
/// transformer ([`is_h3_transformer_file`]).
pub fn is_h3_video(dir: &Path) -> bool {
    if dir.is_file() {
        return is_h3_transformer_file(dir);
    }
    model_index(dir)
        .and_then(|v| v.get("_class_name").and_then(|c| c.as_str()).map(String::from))
        .is_some_and(|c| c == "MiniMaxH3ModularPipeline" || c == "MiniMaxH3Pipeline")
}

fn model_index(dir: &Path) -> Option<serde_json::Value> {
    serde_json::from_slice(&crate::fsx::read(&dir.join("model_index.json")).ok()?).ok()
}

/// The partition of the release's own layout (`fl2va`, `ref2va`) when `dir` is one: `FL2VA/`
/// holds `transformer/` (the original tensor names), `video_vae/` (its wrapper's `config.json`,
/// the model in `source/`), `audio_vae/` (`config.json` with the latent statistics,
/// `metadata.json` with the constructor's arguments), `text_encoder/` and `tokenizer/`.
pub fn release_partition(dir: &Path) -> Option<String> {
    let v = model_index(dir)?;
    if v.get("_class_name")?.as_str()? != "MiniMaxH3Pipeline" {
        return None;
    }
    Some(
        v.get("_minimax_h3")
            .and_then(|m| m.get("partition"))
            .and_then(|p| p.as_str())
            .unwrap_or("fl2va")
            .to_string(),
    )
}

/// The video VAE configuration of the release's layout (`video_vae/config.json` and
/// `video_vae/source/config.json`, `AutoencoderKLLegacy`) in diffusers' keys
/// (`AutoencoderKLMiniMaxH3`, as `scripts/convert_minimax_h3_to_diffusers.py` maps them).
pub fn release_vae_json(video_vae: &Path) -> Result<serde_json::Value> {
    let read = |p: &Path| -> Result<serde_json::Value> { crate::config::read_config_as(p).with_context(|| p.display().to_string()) };
    let w = read(&video_vae.join("config.json"))?;
    let src = video_vae.join(w.get("source_path").and_then(|v| v.as_str()).unwrap_or("source"));
    let c = read(&src.join("config.json"))?;
    let list = |v: Option<&serde_json::Value>| -> Vec<u64> {
        v.and_then(|v| v.as_array())
            .map(|a| a.iter().filter_map(|x| x.as_u64()).collect())
            .unwrap_or_default()
    };
    if c.get("use_vit_decoder").and_then(|v| v.as_bool()) == Some(false) {
        bail!("{}: not the ViT decoder MiniMax-H3 releases", src.display());
    }
    let ch = c.get("ch").and_then(|v| v.as_u64()).unwrap_or(128);
    let channels: Vec<u64> = list(c.get("ch_mult")).iter().map(|m| m * ch).collect();
    let k = c.get("vit_decoder_kwargs").cloned().unwrap_or_default();
    let get = |o: &serde_json::Value, key: &str| o.get(key).cloned().unwrap_or(serde_json::Value::Null);
    let mut o = serde_json::json!({
        "_class_name": "AutoencoderKLMiniMaxH3",
        "latent_channels": get(&w, "latent_channels"),
        "latents_mean": get(&w, "latents_mean"),
        "latents_std": get(&w, "latents_std"),
        "block_out_channels": channels,
        "layers_per_block": c.get("num_res_blocks").and_then(|v| v.as_u64()).unwrap_or(2),
        "spatial_downsample_factors": list(c.get("space_down")),
        "temporal_downsample_factors": list(c.get("time_down")),
        "spatial_padding_mode": c.get("padding_mode").and_then(|v| v.as_str()).unwrap_or("reflect"),
        "decoder_num_layers": get(&k, "num_layers"),
        "decoder_num_attention_heads": get(&k, "heads"),
        "decoder_attention_head_dim": get(&k, "dim_head"),
        "decoder_rope_theta": get(&k, "rope_theta"),
        "decoder_rope_dim_ratio": get(&k, "rope_dim_ratio"),
        "clip_length": get(&w, "vae_clip_length"),
        "token_drop": get(&w, "vae_token_drop"),
        "vae_tile_size": get(&w, "vae_tile_size"),
        "vae_tile_overlap_min": get(&w, "vae_tile_overlap_min"),
    });
    // Unset entries take the loaders' defaults.
    if let Some(m) = o.as_object_mut() {
        m.retain(|_, v| !v.is_null());
    }
    Ok(o)
}

/// Which end of the video a keyframe is anchored to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Anchor {
    First,
    Last,
}

/// `resolve_canvas_size`: `(height, width)` of the canvas for an aspect ratio (short edge 768,
/// at most 768 x 1344 pixels, sides rounded to multiples of 32).
pub fn resolve_canvas(aspect_w: f64, aspect_h: f64, short_edge: usize, max_pixels: usize, multiple: usize) -> Result<(usize, usize)> {
    let ratio = aspect_w / aspect_h;
    if !(0.25..=4.0).contains(&ratio) {
        bail!("MiniMax-H3 supports aspect ratios from 1:4 to 4:1, got {aspect_w}:{aspect_h}");
    }
    let s = short_edge as f64;
    let (mut w, mut h) = if ratio >= 1.0 { (s * ratio, s) } else { (s, s / ratio) };
    let area = w * h;
    if area > max_pixels as f64 {
        let scale = (max_pixels as f64 / area).sqrt();
        (w, h) = (w * scale, h * scale);
    }
    let r = |v: f64| ((v / multiple as f64).round_ties_even() as usize * multiple).max(multiple);
    Ok((r(h), r(w)))
}

/// `align_num_frames`: the next `17 n + 5` (at least 22).
pub fn align_frames(frames: usize, clip: usize, per_clip: usize) -> usize {
    let mut f = frames.max(clip + per_clip);
    while f % clip != per_clip {
        f += 1;
    }
    f
}

/// Latent frames of `17 n + 5` frames: `5 n + 2`.
pub fn latent_frames(frames: usize, clip: usize, per_clip: usize) -> usize {
    (frames - per_clip) / clip * per_clip + 2
}

/// Audio latents per channel covering `frames` frames (40 per second, rounded half to even).
pub fn audio_latents(frames: usize) -> usize {
    (frames as f64 / FPS as f64 * 40.0).round_ties_even() as usize
}

/// `torch.linspace(1, 0, n)` in float32, shifted (`s x / (1 + (s - 1) x)`), consecutive
/// duplicates collapsed: the sigma grid, ending at 0.
pub fn sigmas(n: usize, shift: f32) -> Vec<f32> {
    let step = -1.0f32 / (n as f32 - 1.0);
    let mut out: Vec<f32> = Vec::with_capacity(n);
    for i in 0..n {
        let base = if i < n / 2 {
            1.0 + step * i as f32
        } else {
            0.0 - step * (n - 1 - i) as f32
        };
        let s = shift * base / (1.0 + (shift - 1.0) * base);
        if out.last() != Some(&s) {
            out.push(s);
        }
    }
    out
}

/// numpy's pairwise summation of fewer than 129 float64 values.
fn numpy_sum(v: &[f64]) -> f64 {
    if v.len() < 8 {
        return v.iter().fold(0.0, |a, b| a + b);
    }
    let mut r = [0f64; 8];
    r.copy_from_slice(&v[..8]);
    let whole = v.len() - v.len() % 8;
    for c in v[8..whole].chunks(8) {
        for (a, b) in r.iter_mut().zip(c) {
            *a += b;
        }
    }
    let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
    for x in &v[whole..] {
        res += x;
    }
    res
}

pub(crate) const FRAME_RESCALE: f64 = 5.0 / 3.0;
pub(crate) const FRAMES_PER_LATENT: [f64; 5] = [1.0, 4.0, 4.0, 4.0, 4.0];

/// The packed sequence `[text | keyframe rows | audio rows | video rows]`.
pub struct Layout {
    pub positions: Vec<[f32; 3]>,
    pub tags: Vec<u8>,
    pub text_index: Vec<usize>,
    /// Keyframe rows first, then the generated rows.
    pub video_index: Vec<usize>,
    pub audio_index: Vec<usize>,
    /// How many leading video rows are keyframe rows.
    pub n_cond: usize,
    /// How many leading audio rows are reference soundtrack rows (`ref2va`): clean, held at
    /// `t = 1` and never stepped.
    pub n_cond_audio: usize,
}

/// `build_packed_sequence`: the layout of `lt` latent frames of `lh x lw` with `n_audio` audio
/// latents per channel; `text_tags` tags the text rows (a keyframe's vision block is tagged as
/// video).
pub fn layout(text_tags: &[u8], lt: usize, lh: usize, lw: usize, n_audio: usize, patch: usize, anchors: &[Anchor]) -> Layout {
    let (gh, gw) = (lh / patch, lw / patch);
    let rpf = gh * gw;
    let nt = text_tags.len();
    let n_cond = anchors.len() * rpf;
    let n_arows = n_audio * AUDIO_CHANNELS;
    let (a0, v0) = (nt + n_cond, nt + n_cond + n_arows);
    let n = v0 + lt * rpf;
    let sa = ((lh * lw) as f64).sqrt();
    let (ys, xs) = (super::axis_grid(lh, patch, sa), super::axis_grid(lw, patch, sa));
    let mut pos = vec![[0f64; 3]; n];
    for (i, p) in pos.iter_mut().take(nt).enumerate() {
        p[0] = i as f64;
    }
    let frame = |pos: &mut [[f64; 3]], start: usize, time: f64| {
        for (i, p) in pos[start..start + rpf].iter_mut().enumerate() {
            *p = [time, ys[i / gw], xs[i % gw]];
        }
    };
    for (k, a) in anchors.iter().enumerate() {
        let time = match a {
            Anchor::First => nt as f64,
            Anchor::Last => {
                let spans: Vec<f64> = (0..lt).map(|i| FRAME_RESCALE * FRAMES_PER_LATENT[i % 5]).collect();
                nt as f64 + numpy_sum(&spans) - FRAME_RESCALE
            }
        };
        frame(&mut pos, nt + k * rpf, time);
    }
    for i in 0..n_arows {
        let w = if i < n_audio { xs[0] } else { xs[gw - 1] };
        pos[a0 + i] = [nt as f64 + (i % n_audio) as f64, 0.0, w];
    }
    let mut cum = 0f64;
    for f in 0..lt {
        frame(&mut pos, v0 + f * rpf, nt as f64 + cum);
        cum += FRAME_RESCALE * FRAMES_PER_LATENT[f % 5];
    }
    let mut tags = vec![TAG_IMAGE; n];
    tags[..nt].copy_from_slice(text_tags);
    tags[a0..v0].fill(TAG_AUDIO);
    Layout {
        positions: pos.iter().map(|p| [p[0] as f32, p[1] as f32, p[2] as f32]).collect(),
        tags,
        text_index: (0..nt).collect(),
        video_index: (nt..a0).chain(v0..n).collect(),
        audio_index: (a0..v0).collect(),
        n_cond,
        n_cond_audio: 0,
    }
}

/// Rows `[C, 1, p, p]` of video latents `[C, t, h, w]`, frame-major then row-major.
pub fn patchify_video(lat: &[f32], c: usize, t: usize, h: usize, w: usize, p: usize) -> Vec<f32> {
    let plane = h * w;
    let mut out = Vec::with_capacity(lat.len());
    let mut frame = vec![0f32; c * plane];
    for f in 0..t {
        for ch in 0..c {
            frame[ch * plane..(ch + 1) * plane].copy_from_slice(&lat[(ch * t + f) * plane..(ch * t + f + 1) * plane]);
        }
        out.extend(super::patchify(&frame, c, h, w, p));
    }
    out
}

/// The inverse of [`patchify_video`].
pub fn unpatchify_video(rows: &[f32], c: usize, t: usize, h: usize, w: usize, p: usize) -> Vec<f32> {
    let plane = h * w;
    let per = rows.len() / t;
    let mut lat = vec![0f32; c * t * plane];
    for f in 0..t {
        let frame = super::unpatchify(&rows[f * per..(f + 1) * per], c, h, w, p);
        for ch in 0..c {
            lat[(ch * t + f) * plane..(ch * t + f + 1) * plane].copy_from_slice(&frame[ch * plane..(ch + 1) * plane]);
        }
    }
    lat
}

/// The latent geometry of one request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Geometry {
    pub lt: usize,
    pub lh: usize,
    pub lw: usize,
    pub n_audio: usize,
}

impl Geometry {
    fn check_video(self, n: usize, channels: usize, patch: usize) -> Result<()> {
        let dims = [channels, self.lt, self.lh, self.lw];
        if patch == 0
            || dims.contains(&0)
            || !self.lh.is_multiple_of(patch)
            || !self.lw.is_multiple_of(patch)
            || dims.into_iter().try_fold(1usize, usize::checked_mul) != Some(n)
        {
            bail!("expected H3 video rows for {channels} channels and {patch}x{patch} patches, got {n} values for {self:?}");
        }
        Ok(())
    }

    pub(super) fn check_audio(self, n: usize, channels: usize) -> Result<()> {
        if self.n_audio == 0 || self.n_audio.checked_mul(AUDIO_CHANNELS).and_then(|a| a.checked_mul(channels)) != Some(n) {
            bail!("H3LT soundtrack length does not match the audio decoder");
        }
        Ok(())
    }
}

/// The joint denoising loop over a packed sequence: `video` holds the keyframe rows (already at
/// `t = 0.999`) then the noise rows, `audio` the audio noise rows; `sigmas` the video and audio
/// grids ([`sigmas`]). Returns the final video rows (keyframe rows included) and audio rows.
#[allow(clippy::too_many_arguments)]
pub fn denoise(
    dit: &Dit,
    text: &[f32],
    text_tags: &[u8],
    video: Vec<f32>,
    audio: Vec<f32>,
    g: Geometry,
    anchors: &[Anchor],
    sig: (&[f32], &[f32]),
    progress: &mut dyn FnMut(usize, usize),
) -> Result<(Vec<f32>, Vec<f32>)> {
    let lay = layout(text_tags, g.lt, g.lh, g.lw, g.n_audio, dit.cfg.patch[1], anchors);
    denoise_layout(dit, text, &lay, video, audio, sig, progress)
}

/// [`denoise`] over any packed layout: `video` holds `lay.n_cond` conditioning rows (already at
/// `t = 0.999`) then the noise rows, `audio` `lay.n_cond_audio` clean reference rows then the
/// noise rows. Returns the final rows, conditioning included.
pub fn denoise_layout(
    dit: &Dit,
    text: &[f32],
    lay: &Layout,
    video: Vec<f32>,
    audio: Vec<f32>,
    sig: (&[f32], &[f32]),
    progress: &mut dyn FnMut(usize, usize),
) -> Result<(Vec<f32>, Vec<f32>)> {
    denoise_cancellable(dit, text, lay, video, audio, sig, progress, &StepHooks::default())
}

/// A corrector ([`super::corrector`]) on the generated video rows of a denoising loop: the
/// network, how it is applied, and the latent geometry of those rows.
pub struct CorrectorRun<'a> {
    pub net: &'a Corrector,
    pub settings: CorrectorSettings,
    pub g: Geometry,
    /// The DiT's patch side.
    pub patch: usize,
}

/// The motion and structure guidance of Sulphur-3's ComfyUI pack (`H3MotionGuider`,
/// `H3_Corrector_Advanced_Motion_STG`'s `guidance.py`). On the first `round(steps * until)`
/// steps the video velocity `v` of the prompt is pushed away from two weaker predictions:
/// `g = v + stg_scale (v - v_skip)` with `v_skip` the prompt's velocity with the transformer
/// blocks `stg_layers` bypassed, then `g += motion_scale (g - v_still)` with `v_still` the
/// velocity of a "still" caption (the same scene with every motion frozen). The audio keeps the
/// prompt's velocity; a corrector then runs on `g`. Each guided step costs one forward more for
/// each of the two terms in use.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct MotionGuidance {
    /// The pack's node default is 2, its workflows use 1; 0 (or no still caption): off.
    pub motion_scale: f32,
    pub stg_scale: f32,
    /// Blocks (0-based) bypassed in the structure term; empty: off.
    pub stg_layers: Vec<usize>,
    /// The fraction of the steps, from the first, that are guided.
    pub until: f32,
}

impl Default for MotionGuidance {
    /// The pack's workflows: motion 1, STG 1 on blocks 20, 21, 22, the first quarter of the steps.
    fn default() -> Self {
        Self {
            motion_scale: 1.0,
            stg_scale: 1.0,
            stg_layers: vec![20, 21, 22],
            until: 0.25,
        }
    }
}

impl MotionGuidance {
    /// Sets one option by name (`motion_scale`, `stg_scale`, `stg_layers` as `20,21,22` or
    /// empty, `guidance_until`); false for another name.
    pub fn set(&mut self, key: &str, v: &str) -> Result<bool> {
        let f = || -> Result<f32> { v.parse().with_context(|| format!("{key}: not a number: {v:?}")) };
        match key {
            "motion_scale" => self.motion_scale = f()?,
            "stg_scale" => self.stg_scale = f()?,
            "guidance_until" | "until" => self.until = f()?,
            "stg_layers" => {
                let mut l: Vec<usize> = Vec::new();
                for p in v.split(|c: char| c == ',' || c.is_whitespace()).filter(|p| !p.is_empty()) {
                    let b = p.parse().with_context(|| format!("stg_layers: {p:?} is not a block index"))?;
                    if !l.contains(&b) {
                        l.push(b);
                    }
                }
                self.stg_layers = l;
            }
            _ => return Ok(false),
        }
        Ok(true)
    }

    /// How many leading steps of `steps` are guided (Python's `round`: halves to even).
    pub fn guided_steps(&self, steps: usize) -> usize {
        if self.until <= 0.0 {
            return 0;
        }
        ((steps as f64 * self.until as f64).round_ties_even() as usize).min(steps)
    }
}

/// The motion guidance of a request from its named fields (`still_prompt`, `motion_scale`,
/// `stg_scale`, `stg_layers`, `guidance_until`, as text; [`json_field`] reads them from JSON):
/// the guidance ([`MotionGuidance::default`] with the fields given) when any is set, and the
/// still caption.
pub fn guidance_fields(get: &dyn Fn(&str) -> Option<String>) -> Result<(Option<MotionGuidance>, Option<String>)> {
    let still = get("still_prompt").filter(|s| !s.trim().is_empty());
    let mut g = MotionGuidance::default();
    let mut any = still.is_some();
    for k in ["motion_scale", "stg_scale", "stg_layers", "guidance_until"] {
        if let Some(v) = get(k) {
            g.set(k, &v)?;
            any = true;
        }
    }
    Ok((any.then_some(g), still))
}

/// A JSON request field as text: strings as they are, numbers and booleans printed, arrays
/// joined with commas (`stg_layers: [20, 21, 22]`); None for null or a missing field.
pub fn json_field(v: Option<&serde_json::Value>) -> Option<String> {
    use serde_json::Value;
    match v? {
        Value::Null => None,
        Value::String(s) => Some(s.clone()),
        Value::Array(a) => Some(a.iter().filter_map(|x| json_field(Some(x))).collect::<Vec<_>>().join(",")),
        x => Some(x.to_string()),
    }
}

/// [`MotionGuidance`] in a denoising loop: the still caption's conditioning (`[n, text_dim]`
/// rows) and its packed layout, when the motion term is in use.
pub struct GuidanceRun<'a> {
    pub settings: MotionGuidance,
    pub still: Option<(&'a [f32], &'a Layout)>,
}

/// What a denoising loop does besides the plain Euler steps.
#[derive(Default)]
#[non_exhaustive]
pub struct StepHooks<'a> {
    pub cancel: Option<&'a std::sync::atomic::AtomicBool>,
    pub corrector: Option<CorrectorRun<'a>>,
    pub guidance: Option<GuidanceRun<'a>>,
}

/// [`denoise_layout`] that stops with an error between two steps once `hooks.cancel` is set, with
/// motion / structure guidance and a corrector on the generated video rows' velocity when
/// `hooks` has them.
#[allow(clippy::too_many_arguments)]
pub fn denoise_cancellable(
    dit: &Dit,
    text: &[f32],
    lay: &Layout,
    mut video: Vec<f32>,
    mut audio: Vec<f32>,
    sig: (&[f32], &[f32]),
    progress: &mut dyn FnMut(usize, usize),
    hooks: &StepHooks,
) -> Result<(Vec<f32>, Vec<f32>)> {
    let cancelled = || hooks.cancel.is_some_and(|c| c.load(std::sync::atomic::Ordering::Relaxed));
    let cfg = &dit.cfg;
    let emb = dit.embed_text(text);
    let (pd, ac) = (cfg.patch_dim(), cfg.audio_channels);
    let (sv, sa) = sig;
    let steps = sv.len().min(sa.len()) - 1;
    let guide = hooks.guidance.as_ref().filter(|g| {
        let s = &g.settings;
        (s.motion_scale != 0.0 && g.still.is_some()) || (s.stg_scale != 0.0 && !s.stg_layers.is_empty())
    });
    if let Some(&b) = guide.and_then(|g| g.settings.stg_layers.iter().find(|&&b| b >= cfg.layers)) {
        bail!("stg_layers: block {b} of a transformer of {} blocks", cfg.layers);
    }
    let still = guide.and_then(|g| g.still.filter(|_| g.settings.motion_scale != 0.0));
    if let Some((_, sl)) = still
        && (sl.video_index.len() != lay.video_index.len() || sl.audio_index.len() != lay.audio_index.len() || sl.n_cond != lay.n_cond)
    {
        bail!("motion guidance: the still caption's layout has other video / audio rows than the prompt's");
    }
    let still_emb = still.map(|(t, _)| dit.embed_text(t));
    let guided_steps = guide.map_or(0, |g| g.settings.guided_steps(steps));
    for i in 0..steps {
        if cancelled() {
            bail!("cancelled");
        }
        let (tv, ta) = (1.0 - sv[i], 1.0 - sa[i]);
        // The distinct timesteps, sorted, and every row's index into them (text rows: the video's).
        let tc = tv.max(KEYFRAME_T);
        let mut ts = vec![tv, ta];
        if lay.n_cond > 0 {
            ts.push(tc);
        }
        if lay.n_cond_audio > 0 {
            ts.push(1.0);
        }
        ts.sort_by(|a, b| a.total_cmp(b));
        ts.dedup();
        let at = |t: f32| ts.iter().position(|&v| v == t).unwrap();
        let tidx_of = |l: &Layout| {
            let mut tidx = vec![at(tv); l.positions.len()];
            l.video_index[..l.n_cond].iter().for_each(|&r| tidx[r] = at(tc));
            l.audio_index.iter().for_each(|&r| tidx[r] = at(ta));
            l.audio_index[..l.n_cond_audio].iter().for_each(|&r| tidx[r] = at(1.0));
            tidx
        };
        let temb: Vec<f32> = ts.iter().flat_map(|&t| dit.time_embed(t)).collect();
        let forward = |emb: &[f32], l: &Layout, skip: &[usize]| {
            let tidx = tidx_of(l);
            dit.forward_av(&PackedAv {
                text_embedded: emb,
                video: &video,
                audio: &audio,
                text_index: &l.text_index,
                video_index: &l.video_index,
                audio_index: &l.audio_index,
                positions: &l.positions,
                temb: &temb,
                timestep_index: &tidx,
                tags: &l.tags,
                skip_blocks: skip,
            })
        };
        let (mut v, a) = forward(&emb, lay, &[])?;
        if let Some(g) = guide.filter(|_| i < guided_steps) {
            let s = &g.settings;
            let pos = v.clone();
            if s.stg_scale != 0.0 && !s.stg_layers.is_empty() {
                let (weak, _) = forward(&emb, lay, &s.stg_layers)?;
                v.iter_mut()
                    .zip(&pos)
                    .zip(&weak)
                    .for_each(|((g, &p), &w)| *g += s.stg_scale * (p - w));
            }
            if let (Some((_, sl)), Some(se)) = (still, &still_emb) {
                let (vs, _) = forward(se, sl, &[])?;
                v.iter_mut().zip(&vs).for_each(|(g, &w)| *g += s.motion_scale * (*g - w));
            }
        }
        // x0 from the timestep's sigma, the Euler ratio from the grid's.
        let step = |x: &mut [f32], v: &[f32], t: f32, s: f32, s_next: f32| {
            let (st, r) = (1.0 - t, s_next / s);
            for (xv, &vv) in x.iter_mut().zip(v) {
                *xv = r * *xv + (1.0 - r) * (*xv + st * vv);
            }
        };
        let (c0, a0) = (lay.n_cond * pd, lay.n_cond_audio * ac);
        if let Some(cr) = hooks.corrector.as_ref().filter(|cr| cr.settings.active(i)) {
            // The network works on `[C, T, H, W]` latents: H3's velocity (x0 - z) / sigma is v.
            let (g, p) = (cr.g, cr.patch);
            let c = cr.net.cfg.video_channels;
            let z = unpatchify_video(&video[c0..], c, g.lt, g.lh, g.lw, p);
            let mut vl = unpatchify_video(&v[c0..], c, g.lt, g.lh, g.lw, p);
            let t0 = Instant::now();
            let ratio = cr
                .net
                .correct(&cr.settings, &z, &mut vl, g.lt, g.lh, g.lw, sv[i], sv[i + 1], text)?;
            if std::env::var_os("OXINFER_H3_CORRECTOR_LOG").is_some() {
                eprintln!(
                    "\n[corrector step {i}: sigma {:.4} -> {:.4}, residual / velocity RMS {ratio:.3}, {:.1}s]",
                    sv[i],
                    sv[i + 1],
                    t0.elapsed().as_secs_f64()
                );
            }
            v[c0..].copy_from_slice(&patchify_video(&vl, c, g.lt, g.lh, g.lw, p));
        }
        step(&mut video[c0..], &v[c0..], tv, sv[i], sv[i + 1]);
        step(&mut audio[a0..], &a[a0..], ta, sa[i], sa[i + 1]);
        debug_assert_eq!(audio.len() % ac, 0);
        progress(i + 1, steps);
    }
    Ok((video, audio))
}

const LATENTS_MAGIC: &[u8; 4] = b"H3LT";

/// Denoised rows as a file: `H3LT`, then `lt`, `lh`, `lw`, `n_audio` and the two value counts as
/// little-endian u32, then the video rows (generated rows only) and the audio rows in float32.
pub fn write_latents(path: &Path, g: Geometry, video: &[f32], audio: &[f32]) -> Result<()> {
    use std::io::Write;
    let dims = [g.lt, g.lh, g.lw, g.n_audio, video.len(), audio.len()];
    let mut header = [0; 28];
    header[..4].copy_from_slice(LATENTS_MAGIC);
    for (bytes, dim) in header[4..].as_chunks_mut::<4>().0.iter_mut().zip(dims) {
        *bytes = u32::try_from(dim)
            .context("H3LT: dimensions or row counts exceed u32")?
            .to_le_bytes();
    }
    let mut out = std::io::BufWriter::new(std::fs::File::create(path).with_context(|| format!("write {}", path.display()))?);
    out.write_all(&header)?;
    for part in [video, audio] {
        for v in part {
            out.write_all(&v.to_le_bytes())?;
        }
    }
    out.flush().with_context(|| format!("write {}", path.display()))
}

fn saved_rows(path: &Path, validate: impl FnOnce(Geometry, usize, usize) -> Result<()>) -> Result<(Geometry, Vec<f32>, Vec<f32>)> {
    use std::io::Read;
    let mut file = std::fs::File::open(path).with_context(|| path.display().to_string())?;
    let mut header = [0; 28];
    if file.read_exact(&mut header).is_err() || &header[..4] != LATENTS_MAGIC {
        bail!("{}: not a MiniMax-H3 latent file", path.display());
    }
    let dims: &[[u8; 4]; 6] = header[4..].as_chunks::<4>().0.try_into().unwrap();
    let [lt, lh, lw, n_audio, nv, na] = dims.map(|b| u32::from_le_bytes(b) as usize);
    let expected = 28 + 4 * (nv as u64 + na as u64);
    if file.metadata()?.len() != expected {
        bail!("{}: wrong latent file length, expected {expected} bytes", path.display());
    }
    let g = Geometry { lt, lh, lw, n_audio };
    validate(g, nv, na)?;
    // Keep only the returned rows and a small conversion buffer, even on
    // a long clip. Never allocate from an unchecked count in the header.
    let mut buf = [0u8; 64 << 10];
    let mut read = |n: usize| -> Result<Vec<f32>> {
        let mut out = Vec::new();
        out.try_reserve_exact(n)?;
        while out.len() < n {
            let take = (n - out.len()).min(buf.len() / 4) * 4;
            file.read_exact(&mut buf[..take])?;
            out.extend(buf[..take].as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)));
        }
        Ok(out)
    };
    Ok((g, read(nv)?, read(na)?))
}

/// The video and audio rows of [`write_latents`], for the geometry `g`.
pub fn read_latents(path: &Path, g: Geometry) -> Result<(Vec<f32>, Vec<f32>)> {
    let (_, video, audio) = saved_rows(path, |stored, _, _| {
        if stored != g {
            bail!("{}: latent geometry {stored:?} differs from the request {g:?}", path.display());
        }
        Ok(())
    })?;
    Ok((video, audio))
}

pub(super) fn normalize_rgb(frames: &[&[u8]], plane: usize) -> Result<Vec<f32>> {
    let nf = frames.len();
    if nf == 0 || plane == 0 || frames.iter().any(|f| plane.checked_mul(3) != Some(f.len())) {
        bail!("expected RGB8 frames with {plane} pixels");
    }
    let mut px = vec![0f32; 3 * nf * plane];
    for (f, rgb) in frames.iter().enumerate() {
        for i in 0..plane {
            for ch in 0..3 {
                px[(ch * nf + f) * plane + i] = (rgb[i * 3 + ch] as f32 / 255.0 - PIXEL_MEAN[ch]) / PIXEL_STD[ch];
            }
        }
    }
    Ok(px)
}

fn render(vae: &VaeDecoder<'_>, lat: &[f32], g: Geometry) -> Result<Video> {
    // TAEH3 already emits RGB8. Avoid expanding an entire video to
    // channel-first floats just to quantize it back to the same bytes.
    if let Some(tae) = vae.taeh3() {
        let _scope = crate::gpu::cpu_scope(!vae.gpu);
        return Ok(Video {
            width: g.lw * vae.cfg.patch,
            height: g.lh * vae.cfg.patch,
            frames: tae.decode(lat, g.lt, g.lh, g.lw)?,
            fps: FPS,
            rate: None,
            audio: None,
        });
    }
    let decoded = vae.decode_video(lat, g.lt, g.lh, g.lw);
    vae.release_device();
    let (px, nf) = decoded?;
    let (h, w) = (g.lh * vae.cfg.patch, g.lw * vae.cfg.patch);
    let plane = h * w;
    let frames = (0..nf)
        .map(|f| {
            let mut rgb = vec![0u8; plane * 3];
            for ch in 0..3 {
                let src = &px[(ch * nf + f) * plane..(ch * nf + f + 1) * plane];
                for (i, &v) in src.iter().enumerate() {
                    rgb[i * 3 + ch] = ((v * PIXEL_STD[ch] + PIXEL_MEAN[ch]).clamp(0.0, 1.0) * 255.0).round_ties_even() as u8;
                }
            }
            rgb
        })
        .collect();
    Ok(Video {
        width: w,
        height: h,
        frames,
        fps: FPS,
        rate: None,
        audio: None,
    })
}

#[cfg(feature = "media")]
pub(super) fn encode_saved_rows(model: &Path, frames: &[&[u8]], g: Geometry) -> Result<Vec<f32>> {
    let files = map_part(model)?;
    let (w, h) = (g.lw * 16, g.lh * 16);
    let latents = if model.is_file() && Taeh3::recognizes(&files) {
        Taeh3::from_files(&files)?.encode(frames, h, w)?
    } else {
        let json = video_vae_config(model, &files, false)?;
        let cfg = VaeConfig::from_json(&json)?;
        if cfg.latent_channels != 24 || cfg.axes != 3 || cfg.patch != 16 {
            bail!("expected the H3 video VAE, with 24 latent channels and 16x spatial compression");
        }
        let enc = VideoEncoder::load_json(&json, &cfg, &files)?;
        let (z, lt, lh, lw) = encode_normalized(&cfg, &enc, frames, w, h)?;
        if (lt, lh, lw) != (g.lt, g.lh, g.lw) {
            bail!("expected H3 VAE geometry {g:?}, got {lt}x{lh}x{lw}");
        }
        z
    };
    g.check_video(latents.len(), 24, 2)?;
    Ok(patchify_video(&latents, 24, g.lt, g.lh, g.lw, 2))
}

/// Decode an H3LT file with a standalone video VAE, optionally restoring
/// the audio stream as well. No transformer, tokenizer or text encoder.
pub fn decode_saved(path: &Path, model: &Path, audio: Option<&Path>) -> Result<Video> {
    // H3LT v1 carries no model ID or patch metadata. Check the released
    // geometry before allocating the rows or unpatchifying them.
    let (g, rows, soundtrack) = saved_rows(path, |g, nv, _| {
        g.check_video(nv, 24, 2)?;
        if g.lh > 256 || g.lw > 256 || g.lt % 5 != 2 {
            bail!("expected H3 latent geometry (5n + 2 latent frames, up to 4096 pixels per side), got {g:?}");
        }
        Ok(())
    })?;
    let (h, w, t) = (g.lh, g.lw, g.lt);
    let z = unpatchify_video(&rows, 24, t, h, w, 2);
    drop(rows);
    let files = map_part(model)?;
    let vae = if model.is_file() && Taeh3::recognizes(&files) {
        VaeDecoder::compact(Taeh3::from_files(&files)?)
    } else {
        let json = video_vae_config(model, &files, false)?;
        let cfg = VaeConfig::from_json(&json)?;
        if cfg.latent_channels != 24 || cfg.axes != 3 || cfg.patch != 16 {
            bail!("expected the H3 video VAE, with 24 latent channels and 16x spatial compression");
        }
        VaeDecoder::load(cfg, &files)?
    };
    let mut out = render(&vae, &z, g)?;
    if let Some(apath) = audio {
        let dec = AudioDecoder::load(apath)?;
        g.check_audio(soundtrack.len(), dec.cfg.latent_channels)?;
        out.audio = Some(Soundtrack {
            sample_rate: dec.cfg.sampling_rate,
            channels: dec.decode_rows(&soundtrack, AUDIO_CHANNELS)?,
        });
    }
    Ok(out)
}

/// What [`VideoPipeline::generate`] needs.
#[non_exhaustive]
pub struct VideoParams {
    pub prompt: String,
    /// `(width, height)`; none: 16:9 at a 768 short edge, or the first keyframe's aspect ratio.
    pub size: Option<(usize, usize)>,
    /// Frames at 24 fps, rounded up to `17 n + 5` (the release generates 5 to 15 seconds).
    pub frames: usize,
    /// Points of the sigma grid (the reference's `num_inference_steps`): `steps - 1` forwards.
    pub steps: usize,
    pub seed: u64,
    pub first: Option<Image>,
    pub last: Option<Image>,
    /// The short edge and pixel budget of a canvas resolved from an aspect ratio.
    pub short_edge: usize,
    pub max_pixels: usize,
    /// Keeps the denoised video and audio rows in this file ([`write_latents`]): written when
    /// missing, read instead of denoising when present (the two VAEs can then be run again, or
    /// other ones, on the same rows).
    pub latents: Option<PathBuf>,
    /// Set from another thread to stop the generation between two denoising steps (it then
    /// returns an error saying "cancelled").
    pub cancel: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
    /// Motion / structure guidance ([`MotionGuidance`]); None: one forward per step.
    pub guidance: Option<MotionGuidance>,
    /// The still caption of the motion term (the prompt's scene with every motion frozen).
    pub still_prompt: Option<String>,
}

impl VideoParams {
    /// Whether [`VideoParams::cancel`] is set.
    pub fn cancelled(&self) -> bool {
        self.cancel.as_ref().is_some_and(|c| c.load(std::sync::atomic::Ordering::Relaxed))
    }

    pub fn new(prompt: &str) -> Self {
        Self {
            prompt: prompt.to_string(),
            size: None,
            frames: 124,
            steps: 50,
            seed: 0,
            first: None,
            last: None,
            short_edge: 768,
            max_pixels: 768 * 1344,
            latents: None,
            cancel: None,
            guidance: None,
            still_prompt: None,
        }
    }
}

/// The container and codecs a video is written with (`minimax_h3::encode`, the `media` feature).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum VideoFormat {
    /// H.264 and AAC in MP4: what every browser and player takes (the default).
    Mp4,
    /// VP9 and Opus in WebM (Matroska).
    Webm,
    /// Motion JPEG and 16-bit PCM in AVI.
    Avi,
}

impl VideoFormat {
    /// From a name or a file extension: `mp4`, `webm`, `avi`.
    pub fn parse(s: &str) -> Option<Self> {
        Some(match s.to_ascii_lowercase().as_str() {
            "mp4" | "m4v" | "h264" => Self::Mp4,
            "webm" | "vp9" => Self::Webm,
            "avi" | "mjpeg" => Self::Avi,
            _ => return None,
        })
    }

    pub fn extension(self) -> &'static str {
        match self {
            Self::Mp4 => "mp4",
            Self::Webm => "webm",
            Self::Avi => "avi",
        }
    }

    pub fn mime(self) -> &'static str {
        match self {
            Self::Mp4 => "video/mp4",
            Self::Webm => "video/webm",
            Self::Avi => "video/x-msvideo",
        }
    }
}

/// Generated frames (RGB8, row-major) and their soundtrack.
#[derive(Default)]
#[non_exhaustive]
pub struct Video {
    pub width: usize,
    pub height: usize,
    pub frames: Vec<Vec<u8>>,
    /// Frames per second ([`FPS`] for MiniMax-H3; LongCat-Video-Avatar writes 25), rounded when
    /// the rate is not whole (`rate`).
    pub fps: usize,
    /// The exact rate `num / den` frames per second when it is not `fps` (NTSC's 30000 / 1001:
    /// `fps` 30); the containers store it. `None`: `fps`.
    pub rate: Option<(u32, u32)>,
    /// `None` without an audio VAE (no `audio_vae/` in the release folder and none named).
    pub audio: Option<Soundtrack>,
}

impl Video {
    /// The frame rate as `num / den` frames per second (`rate`, or `fps / 1`).
    pub fn frame_rate(&self) -> (u32, u32) {
        self.rate.unwrap_or((self.fps.max(1) as u32, 1))
    }

    /// The frame rate in frames per second.
    pub fn fps_f64(&self) -> f64 {
        let (n, d) = self.frame_rate();
        n as f64 / d.max(1) as f64
    }
}

/// A frame rate as `num / den`: a whole rate as itself, NTSC's (23.976, 29.97, 59.94, ...) as
/// `1000 k / 1001`, anything else in thousandths.
pub fn rational_rate(fps: f64) -> (u32, u32) {
    let fps = if fps.is_finite() && fps > 0.0 { fps } else { FPS as f64 };
    let r = fps.round();
    if (fps - r).abs() < 1e-4 * fps.max(1.0) {
        return (r as u32, 1);
    }
    let k = (fps * 1.001).round();
    if (fps - k * 1000.0 / 1001.0).abs() < 1e-4 * fps {
        return ((k * 1000.0) as u32, 1001);
    }
    let n = (fps * 1000.0).round() as u32;
    let g = gcd(n, 1000);
    (n / g, 1000 / g)
}

fn gcd(a: u32, b: u32) -> u32 {
    if b == 0 { a.max(1) } else { gcd(b, a % b) }
}

/// A generated soundtrack: one waveform per channel (left, right), samples in `[-1, 1]`.
pub struct Soundtrack {
    pub sample_rate: u32,
    pub channels: Vec<Vec<f32>>,
}

impl Soundtrack {
    /// Samples per channel.
    pub fn len(&self) -> usize {
        self.channels.first().map_or(0, Vec::len)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The samples `range` of every channel, interleaved.
    pub fn interleaved(&self, range: std::ops::Range<usize>) -> Vec<f32> {
        range.flat_map(|i| self.channels.iter().map(move |c| c[i])).collect()
    }

    /// A 16-bit PCM WAV file.
    pub fn to_wav(&self) -> Vec<u8> {
        crate::tts::wav_bytes_channels(&self.interleaved(0..self.len()), self.sample_rate, self.channels.len() as u16)
    }
}

/// The conditioning of one request: `[n, text_dim]` rows and their modality tags.
pub struct Conditioning {
    pub text: Vec<f32>,
    pub tags: Vec<u8>,
}

/// Where the parts of a [`VideoPipeline`] come from.
#[derive(Default)]
#[non_exhaustive]
pub struct Sources {
    /// A release folder in diffusers' layout: its `transformer/`, `vae/`, `tokenizer/` and the two
    /// schedulers' shifts. None: every part is given below, the shifts are 12 and 3.
    pub dir: Option<PathBuf>,
    /// The transformer instead of `dir/transformer`: a folder, or a single file in ComfyUI's
    /// layout (bf16, "pruned", FP8 scaled: see [`super::dit`]).
    pub transformer: Option<PathBuf>,
    /// The video VAE instead of `dir/vae`: a folder, or ComfyUI's single file.
    pub vae: Option<PathBuf>,
    /// The audio VAE instead of `dir/audio_vae`: a folder, or ComfyUI's single file. Without
    /// either the video has no soundtrack.
    pub audio_vae: Option<PathBuf>,
    /// The Qwen3-VL-32B text encoder: a folder, or a GGUF file (text-only prompts).
    pub text_encoder: PathBuf,
    /// The precision of the text encoder's weights (float checkpoints are quantized at load).
    pub text_quant: Option<crate::model::Quant>,
}

/// The tensors of a checkpoint folder or of a single safetensors file, mapped.
fn map_part(path: &Path) -> Result<ModelFiles> {
    let files = if path.is_file() {
        ModelFiles::open_file(path, false)
    } else {
        ModelFiles::open(path, false)
    };
    files.with_context(|| path.display().to_string())
}

fn video_vae_config(path: &Path, files: &ModelFiles, original: bool) -> Result<serde_json::Value> {
    if original {
        release_vae_json(path.parent().context("video VAE folder")?)
    } else if path.is_file() {
        VaeConfig::comfy_json(files)
            .with_context(|| format!("{}: expected ComfyUI's MiniMax-H3 video VAE or taeh3.safetensors", path.display()))?
    } else {
        crate::config::read_config(&path.join("config.json"))
    }
}

pub(super) fn encode_normalized(
    cfg: &VaeConfig,
    enc: &VideoEncoder,
    frames: &[&[u8]],
    w: usize,
    h: usize,
) -> Result<(Vec<f32>, usize, usize, usize)> {
    let (m, t, lh, lw) = enc.encode_rgb(frames, h, w)?;
    let n = cfg.latent_channels * t * lh * lw;
    let noise = Rng::new(42).normals(n);
    let lat = (0..n)
        .map(|i| {
            let std = (0.5 * m[n + i].clamp(-30.0, 20.0)).exp();
            let z = half::f16::from_f32(m[i] + std * noise[i]).to_f32();
            let ch = i / (t * lh * lw);
            (z - cfg.latents_mean[ch]) / cfg.latents_std[ch]
        })
        .collect();
    Ok((lat, t, lh, lw))
}

pub(super) enum VisualEncoder<'a> {
    Full(&'a VideoPipeline, Box<VideoEncoder>),
    Compact(&'a Taeh3, bool),
}

impl VisualEncoder<'_> {
    pub(super) fn encode(&self, frames: &[&[u8]], w: usize, h: usize) -> Result<(Vec<f32>, usize, usize, usize)> {
        match self {
            Self::Full(pipe, enc) => pipe.encode_frames(enc, frames, w, h),
            Self::Compact(tae, gpu) => {
                let _scope = crate::gpu::cpu_scope(!gpu);
                let z = tae.encode(frames, h, w)?;
                let (lh, lw) = (h / 16, w / 16);
                let t = z.len() / (24 * lh * lw);
                Ok((z, t, lh, lw))
            }
        }
    }
}

pub(super) type EncodedMedia = (Vec<super::ref2va::CondLatents>, Vec<Vec<f32>>);

#[cfg(feature = "server")]
pub(super) fn media_bytes((vis, aud): &EncodedMedia) -> usize {
    let video = vis.iter().map(|v| v.lat.capacity()).sum::<usize>();
    let audio = aud.iter().map(Vec::capacity).sum::<usize>();
    4 * (video + audio)
}

#[cfg(feature = "server")]
pub(super) fn context_bytes(v: &[Conditioning]) -> usize {
    v.iter().map(|c| 4 * c.text.capacity() + c.tags.capacity()).sum()
}

pub struct VideoPipeline {
    #[cfg(feature = "server")]
    pub(crate) contexts: crate::conditioning::Cache<Vec<Conditioning>>,
    #[cfg(feature = "server")]
    pub(crate) references: crate::conditioning::Cache<EncodedMedia>,
    pub dir: PathBuf,
    pub text_encoder_dir: PathBuf,
    pub text_quant: crate::model::Quant,
    pub dit: Dit<'static>,
    pub vae: VaeDecoder<'static>,
    /// The audio VAE's decoder, when the folder has `audio_vae/` or one was named.
    pub audio_vae: Option<AudioDecoder>,
    /// Where the audio VAE is (its encoder is loaded on demand: only `ref2va` needs it).
    pub audio_vae_path: Option<PathBuf>,
    /// The release partition the folder is (`fl2va`, `ref2va`), when it says.
    pub partition: Option<String>,
    /// Only the full encoder needs separate weights and a diffusers config.
    encoder_source: Option<(std::sync::Arc<ModelFiles>, serde_json::Value)>,
    /// The sigma shifts of the video and audio schedules.
    pub shifts: (f32, f32),
    /// A corrector on the video velocity ([`super::corrector`]; Sulphur-3's `s3_corrector`).
    pub corrector: Option<Corrector>,
    /// How [`VideoPipeline::corrector`] is applied.
    pub corrector_settings: CorrectorSettings,
}

impl VideoPipeline {
    /// Loads a corrector file ([`super::corrector`]) to apply on every request.
    pub fn load_corrector(&mut self, path: &Path) -> Result<()> {
        let c = Corrector::load(path)?;
        if c.cfg.video_channels != self.vae.cfg.latent_channels || c.cfg.text_dim != self.dit.cfg.text_dim {
            bail!(
                "{}: a corrector for {} latent channels and caption states of {}, this model has {} and {}",
                path.display(),
                c.cfg.video_channels,
                c.cfg.text_dim,
                self.vae.cfg.latent_channels,
                self.dit.cfg.text_dim
            );
        }
        if c.cfg.patch[1] != self.dit.cfg.patch[1] || c.cfg.patch[2] != self.dit.cfg.patch[2] {
            bail!(
                "{}: corrector patches {:?}, the transformer's {:?}",
                path.display(),
                c.cfg.patch,
                self.dit.cfg.patch
            );
        }
        eprintln!("[H3 corrector {}: {} blocks of width {}]", path.display(), c.cfg.depth, c.cfg.width);
        self.corrector = Some(c);
        Ok(())
    }

    /// The corrector of a request with geometry `g`, when one is loaded and its strength not 0.
    pub(crate) fn corrector_run(&self, g: Geometry) -> Option<CorrectorRun<'_>> {
        let net = self.corrector.as_ref().filter(|_| self.corrector_settings.strength != 0.0)?;
        Some(CorrectorRun {
            net,
            settings: self.corrector_settings,
            g,
            patch: self.dit.cfg.patch[1],
        })
    }
}

fn shift_of(dir: &Path, default: f32) -> f32 {
    crate::fsx::read(&dir.join("scheduler_config.json"))
        .ok()
        .and_then(|b| serde_json::from_slice::<serde_json::Value>(&b).ok())
        .and_then(|v| v.get("shift").and_then(|s| s.as_f64()))
        .map_or(default, |s| s as f32)
}

/// The conditioning of `prompt` with `keyframes` (canvas-sized): `"<Picture i>: "` and a vision
/// block per keyframe, then the prompt, after the 50th layer of the text encoder in
/// `text_encoder` (`model`: the release folder, for its tokenizer).
pub fn encode_prompt(model: &Path, text_encoder: &Path, prompt: &str, keyframes: &[&Image]) -> Result<Conditioning> {
    encode_prompt_quant(model, text_encoder, crate::model::Quant::Bf16, prompt, keyframes)
}

/// [`encode_prompt`] with the text encoder's weights at `quant` (a float checkpoint is quantized
/// at load; a GGUF file is used in its own format). `text_encoder` is a folder or a GGUF file of
/// Qwen3-VL-32B-Instruct, which the release's `text_encoder/` is (the same files, by their
/// SHA-256); a GGUF file brings its own tokenizer and no vision tower, so no keyframes. One of
/// ComfyUI's single files (`qwen3vl_32b_minimax_h3_*.safetensors`: the first 50 layers, in bf16,
/// int8 ConvRot or NVFP4, see [`crate::comfy_quant`]) is read for text-only prompts too, with the
/// release's `tokenizer.json` in `model`'s `tokenizer/`, in a `tokenizer/` folder beside the file
/// or beside the file itself.
pub fn encode_prompt_quant(
    model: &Path,
    text_encoder: &Path,
    quant: crate::model::Quant,
    prompt: &str,
    keyframes: &[&Image],
) -> Result<Conditioning> {
    encode_prompts_quant(model, text_encoder, quant, &[prompt], keyframes)?
        .pop()
        .context("no conditioning")
}

/// [`encode_prompt_quant`] for several prompts (each with the same keyframes), with one load of
/// the text encoder.
pub fn encode_prompts_quant(
    model: &Path,
    text_encoder: &Path,
    quant: crate::model::Quant,
    prompts: &[&str],
    keyframes: &[&Image],
) -> Result<Vec<Conditioning>> {
    let vl = load_text_encoder(model, text_encoder, quant, !keyframes.is_empty())?;
    prompts.iter().map(|prompt| encode_with(&vl, prompt, keyframes)).collect()
}

fn encode_with(vl: &crate::qwen_vl::QwenVl, prompt: &str, keyframes: &[&Image]) -> Result<Conditioning> {
    let (mut ids, mut tags, mut images) = (Vec::new(), Vec::new(), Vec::new());
    for (i, k) in keyframes.iter().enumerate() {
        let im = vl.encode_image(&k.rgb, k.width, k.height, 0)?;
        let label = vl.tokenize(&format!("<Picture {}>: ", i + 1))?;
        let block = vl.tokenize(&im.placeholder())?;
        tags.extend(std::iter::repeat_n(TAG_TEXT, label.len()));
        tags.extend(std::iter::repeat_n(TAG_IMAGE, block.len()));
        ids.extend(label);
        ids.extend(block);
        images.push(im);
    }
    let pids = vl.tokenize(prompt)?;
    if pids.is_empty() {
        bail!("empty prompt");
    }
    tags.extend(std::iter::repeat_n(TAG_TEXT, pids.len()));
    ids.extend(pids);
    let mut hs = vl.hidden_states_tokens(ids, &images, None, &[TEXT_LAYER - 1])?;
    let (_, text) = hs.layers.pop().context("layer 50 not captured")?;
    Ok(Conditioning { text, tags })
}

/// The conditioning is transformers' `hidden_states[TEXT_LAYER]`: the residual stream after this
/// many layers of the text encoder.
pub const TEXT_LAYER: usize = 50;

/// The tokens MiniMax's `tokenizer/tokenizer_config.json` adds to Qwen's vocabulary
/// (`additional_special_tokens`): transformers numbers them after the last id of `tokenizer.json`
/// (151668, `</think>`), and ComfyUI's `MINIMAX_EXTRA_TOKENS` names the same ids. Neither the
/// release's `tokenizer.json` nor a GGUF of Qwen3-VL-32B-Instruct holds them (the GGUF's entries
/// there are unused `[PAD151669]`, ...); without them the `<d>` and `</d>` around a line of
/// dialogue are three tokens each.
pub const EXTRA_TOKENS: [(&str, u32); 7] = [
    ("<d>", 151669),
    ("</d>", 151670),
    ("<|cutoff|>", 151671),
    ("<|lyrics_start|>", 151672),
    ("<|lyrics_end|>", 151673),
    ("<|caption_start|>", 151674),
    ("<|caption_end|>", 151675),
];

/// The text encoder of [`encode_prompt_quant`] with the release's tokenizer: the one found for
/// `text_encoder` (see there) with MiniMax's [`EXTRA_TOKENS`]. `vision`: with the vision tower
/// (keyframes).
pub fn load_text_encoder(model: &Path, text_encoder: &Path, quant: crate::model::Quant, vision: bool) -> Result<crate::qwen_vl::QwenVl> {
    use crate::qwen_vl::{QwenVl, QwenVlOptions};
    let parent = text_encoder.parent().map(Path::to_path_buf).unwrap_or_default();
    if text_encoder.is_file() && !crate::gguf::is_gguf(text_encoder) && vision {
        bail!("the vision tower of a single-file text encoder is not read: keyframes need the text encoder's folder");
    }
    let opts = QwenVlOptions {
        quant,
        mmap: true,
        vision,
        tokenizer_dir: [
            model.join("tokenizer"),
            parent.join("tokenizer"),
            text_encoder.to_path_buf(),
            // Beside a single-file text encoder.
            parent.clone(),
        ]
        .into_iter()
        .find(|d| d.join("tokenizer.json").exists()),
        ..Default::default()
    };
    let mut vl = QwenVl::load(text_encoder, &opts)?;
    // ComfyUI's single files stop after the 50th layer.
    if vl.model().cfg.num_hidden_layers < TEXT_LAYER {
        bail!(
            "the text encoder has {} layers; MiniMax-H3 conditions on its {TEXT_LAYER}th",
            vl.model().cfg.num_hidden_layers
        );
    }
    vl.tokenizer.add_special_tokens_at(&EXTRA_TOKENS)?;
    Ok(vl)
}

impl VideoPipeline {
    /// Loads the DiT (`transformer/`) and the video VAE (`vae/`) of the release in `dir` (bf16,
    /// mapped) and the audio VAE's decoder when `audio_vae/` is there; the text encoder from
    /// `text_encoder` when it is used.
    pub fn load(dir: &Path, text_encoder: &Path) -> Result<Self> {
        let src = Sources {
            dir: Some(dir.to_path_buf()),
            text_encoder: text_encoder.to_path_buf(),
            ..Default::default()
        };
        Self::load_from(&src)
    }

    /// Applies LoRA files to the transformer ([`super::lora`]); returns one report line per file.
    pub fn apply_loras(&mut self, specs: &[super::lora::LoraSpec]) -> Result<Vec<String>> {
        super::lora::apply(&mut self.dit, specs)
    }

    /// Loads the DiT and the video VAE from `src` (mapped, in their stored formats) and the audio
    /// VAE's decoder when there is one.
    pub fn load_from(src: &Sources) -> Result<Self> {
        let part = |given: &Option<PathBuf>, sub: &str| -> Result<PathBuf> {
            match (given, &src.dir) {
                (Some(p), _) => Ok(p.clone()),
                (None, Some(d)) => Ok(d.join(sub)),
                (None, None) => bail!("MiniMax-H3: no {sub} given (a single-file transformer needs the VAE named too)"),
            }
        };
        let partition = src.dir.as_deref().and_then(release_partition);
        if let Some(p) = partition.as_deref()
            && p != "fl2va"
            && p != "ref2va"
        {
            bail!("MiniMax-H3: the {p} partition is not supported (the release's FL2VA/ and Ref2VA/ are)");
        }
        let release = partition.is_some();
        let tpath = part(&src.transformer, "transformer")?;
        let dit_files = map_part(&tpath)?;
        let cfg = if tpath.is_file() {
            DitConfig::from_files(&dit_files)
                .with_context(|| format!("{}: not a MiniMax-H3 transformer in ComfyUI's layout", tpath.display()))?
        } else {
            DitConfig::load(&tpath)?
        };
        let dit = Dit::load_owned(cfg, dit_files, None)?;
        if !dit.has_audio() {
            bail!("{}: the transformer has no audio stream (not MiniMax-H3)", tpath.display());
        }
        let vpath = match (&src.vae, &src.dir) {
            (None, Some(d)) if release => {
                let w: serde_json::Value = crate::config::read_config(&d.join("video_vae/config.json"))?;
                d.join("video_vae")
                    .join(w.get("source_path").and_then(|v| v.as_str()).unwrap_or("source"))
            }
            _ => part(&src.vae, "vae")?,
        };
        let files = map_part(&vpath)?;
        let (vae, encoder_source) = if src.vae.is_some() && vpath.is_file() && Taeh3::recognizes(&files) {
            // The compact model owns its filters. No mapping is retained.
            (VaeDecoder::compact(Taeh3::from_files(&files)?), None)
        } else {
            let json = video_vae_config(&vpath, &files, release && src.vae.is_none())?;
            let cfg = VaeConfig::from_json(&json)?;
            let files = std::sync::Arc::new(files);
            (VaeDecoder::load_owned(cfg, files.clone())?, Some((files, json)))
        };
        if vae.cfg.axes != 3 {
            bail!("{}: not a video VAE", vpath.display());
        }
        if vae.cfg.latent_channels != dit.cfg.in_channels {
            bail!(
                "{}: video VAE has {} latent channels but transformer expects {}",
                vpath.display(),
                vae.cfg.latent_channels,
                dit.cfg.in_channels
            );
        }
        // The audio VAE: the one named, or the release folder's; without one there is no soundtrack.
        let apath = match (&src.audio_vae, &src.dir) {
            (Some(p), _) => Some(p.clone()),
            (None, Some(d)) => Some(d.join("audio_vae")).filter(|a| a.join("config.json").exists()),
            (None, None) => None,
        };
        let audio_vae = match &apath {
            Some(apath) => {
                let a = AudioDecoder::load(apath).with_context(|| format!("audio VAE in {}", apath.display()))?;
                if a.cfg.latent_channels != dit.cfg.audio_channels {
                    bail!(
                        "{}: {} latent channels, the transformer's audio rows have {}",
                        apath.display(),
                        a.cfg.latent_channels,
                        dit.cfg.audio_channels
                    );
                }
                Some(a)
            }
            None => None,
        };
        let shift = |sub: &str, key: &str, default: f32| {
            src.dir.as_ref().map_or(default, |d| {
                // The release's layout states them in model_index.json.
                model_index(d)
                    .and_then(|v| v.get("_minimax_h3")?.get("sigma_shift_scales")?.get(key)?.as_f64())
                    .map_or_else(|| shift_of(&d.join(sub), default), |s| s as f32)
            })
        };
        let shifts = (shift("scheduler", "video", 12.0), shift("audio_scheduler", "audio", 3.0));
        // (A shift of 0 makes every sigma 0, one past a float's range none: no schedule.)
        if ![shifts.0, shifts.1].iter().all(|s| s.is_finite() && (1e-3..=1e4).contains(s)) {
            bail!("the schedulers' shifts {shifts:?} are out of range");
        }
        Ok(Self {
            dir: src
                .dir
                .clone()
                .or_else(|| src.text_encoder.parent().map(Path::to_path_buf))
                .unwrap_or_default(),
            #[cfg(feature = "server")]
            contexts: Default::default(),
            #[cfg(feature = "server")]
            references: Default::default(),
            text_encoder_dir: src.text_encoder.clone(),
            text_quant: src.text_quant.unwrap_or(crate::model::Quant::Bf16),
            dit,
            vae,
            encoder_source,
            audio_vae,
            audio_vae_path: apath,
            partition,
            shifts,
            corrector: None,
            corrector_settings: CorrectorSettings::default(),
        })
    }

    /// The canvas `(height, width)`, the aligned frame count and the latent geometry of `p`.
    pub fn geometry(&self, p: &VideoParams) -> Result<(usize, usize, usize, Geometry)> {
        let multiple = self.vae.cfg.patch * self.dit.cfg.patch[1];
        let (h, w) = match (p.size, &p.first, &p.last) {
            (Some((w, h)), _, _) => (h, w),
            (None, Some(k), _) | (None, None, Some(k)) => {
                resolve_canvas(k.width as f64, k.height as f64, p.short_edge, p.max_pixels, multiple)?
            }
            (None, None, None) => resolve_canvas(16.0, 9.0, p.short_edge, p.max_pixels, multiple)?,
        };
        if h % multiple != 0 || w % multiple != 0 || h == 0 || w == 0 {
            bail!("the video size must be multiples of {multiple}, got {w}x{h}");
        }
        let (tcs, _, _, _) = self.vae.chunking();
        let frames = align_frames(p.frames, self.vae.cfg.clip_length, tcs);
        let g = Geometry {
            lt: latent_frames(frames, self.vae.cfg.clip_length, tcs),
            lh: h / self.vae.cfg.patch,
            lw: w / self.vae.cfg.patch,
            n_audio: audio_latents(frames),
        };
        Ok((h, w, frames, g))
    }

    /// The keyframes of `p` on a `w x h` canvas with their anchors: the first given one stretched
    /// (Lanczos), a second one cover-cropped.
    pub fn keyframes(p: &VideoParams, w: usize, h: usize) -> Vec<(Anchor, Image)> {
        let mut out = Vec::new();
        for (a, k) in [(Anchor::First, &p.first), (Anchor::Last, &p.last)] {
            let Some(k) = k else { continue };
            let rgb = if (k.width, k.height) == (w, h) {
                k.rgb.clone()
            } else if out.is_empty() {
                crate::resample::resize_lanczos_rgb8(&k.rgb, k.width, k.height, w, h)
            } else {
                let scale = (w as f64 / k.width as f64).max(h as f64 / k.height as f64);
                let rw = w.max((k.width as f64 * scale).round_ties_even() as usize);
                let rh = h.max((k.height as f64 * scale).round_ties_even() as usize);
                let (left, top) = ((rw - w) / 2, (rh - h) / 2);
                let r = crate::resample::resize_lanczos_rgb8(&k.rgb, k.width, k.height, rw, rh);
                let mut o = Vec::with_capacity(w * h * 3);
                for y in 0..h {
                    o.extend_from_slice(&r[((top + y) * rw + left) * 3..((top + y) * rw + left + w) * 3]);
                }
                o
            };
            out.push((a, Image { width: w, height: h, rgb }));
        }
        out
    }

    /// [`encode_prompt`] with this release's text encoder.
    pub fn encode_prompt(&self, prompt: &str, keyframes: &[&Image]) -> Result<Conditioning> {
        encode_prompt_quant(&self.dir, &self.text_encoder_dir, self.text_quant, prompt, keyframes)
    }

    /// [`Self::encode_prompt`] for several prompts with one load of the text encoder.
    pub fn encode_prompts(&self, prompts: &[&str], keyframes: &[&Image]) -> Result<Vec<Conditioning>> {
        encode_prompts_quant(&self.dir, &self.text_encoder_dir, self.text_quant, prompts, keyframes)
    }

    /// A keyframe's conditioning latents `[C, 1, lh, lw]` (normalized): the posterior sampled with
    /// `noise`, rounded through float16.
    pub fn encode_keyframe(&self, enc: &VideoEncoder, k: &Image, noise: &[f32]) -> Result<Vec<f32>> {
        let (m, t, lh, lw) = enc.encode_rgb(&[&k.rgb], k.height, k.width)?;
        let c = self.vae.cfg.latent_channels;
        let n = c * t * lh * lw;
        if noise.len() != n {
            bail!("keyframe: {} noise values for {n} latents", noise.len());
        }
        Ok((0..n)
            .map(|i| {
                let std = (0.5 * m[n + i].clamp(-30.0, 20.0)).exp();
                let z = half::f16::from_f32(m[i] + std * noise[i]).to_f32();
                let ch = i / (t * lh * lw);
                (z - self.vae.cfg.latents_mean[ch]) / self.vae.cfg.latents_std[ch]
            })
            .collect())
    }

    /// The conditioning latents `([C, t, lh, lw], t, lh, lw)` (normalized) of RGB8 frames of
    /// `w`x`h` (one: a keyframe or an image reference; `17 n + 5`: a video reference): the
    /// posterior sampled under its own generator (seed 42), rounded through float16.
    pub fn encode_frames(&self, enc: &VideoEncoder, frames: &[&[u8]], w: usize, h: usize) -> Result<(Vec<f32>, usize, usize, usize)> {
        encode_normalized(&self.vae.cfg, enc, frames, w, h)
    }

    /// The audio VAE's encoder (loaded on demand: only `ref2va`'s soundtracks need it).
    pub fn audio_encoder(&self) -> Result<super::audio_vae::AudioEncoder> {
        let p = self
            .audio_vae_path
            .as_ref()
            .context("reference audio needs the audio VAE (audio_vae/ or --audio-vae)")?;
        super::audio_vae::AudioEncoder::load(p).with_context(|| format!("audio VAE encoder in {}", p.display()))
    }

    /// The full video encoder. With TAEH3, use `vae.taeh3()` directly.
    pub fn encoder(&self) -> Result<VideoEncoder> {
        let (files, json) = self.encoder_source.as_ref().context("TAEH3 has its own compact encoder")?;
        VideoEncoder::load_json(json, &self.vae.cfg, files)
    }

    pub(super) fn visual_encoder(&self) -> Result<VisualEncoder<'_>> {
        match self.vae.taeh3() {
            Some(tae) if !tae.has_encoder() => bail!("keyframes and visual references need a TAEH3 checkpoint with an encoder"),
            Some(tae) => Ok(VisualEncoder::Compact(tae, self.vae.gpu)),
            None => Ok(VisualEncoder::Full(self, Box::new(self.encoder()?))),
        }
    }

    /// Decodes video rows (generated rows only) into RGB8 frames.
    pub fn decode(&self, rows: &[f32], g: Geometry) -> Result<Video> {
        let c = self.vae.cfg.latent_channels;
        g.check_video(rows.len(), c, self.dit.cfg.patch[1])?;
        let lat = unpatchify_video(rows, c, g.lt, g.lh, g.lw, self.dit.cfg.patch[1]);
        // On an accelerator the transformer's blocks make room for the decoder's, and those for
        // the next sampling's.
        self.dit.release_device();
        if let Some(c) = &self.corrector {
            c.release_device();
        }
        render(&self.vae, &lat, g)
    }

    /// Decodes the audio rows (`[2 n, channels]`, channel-major) into the stereo soundtrack;
    /// `None` without an audio VAE.
    pub fn decode_audio(&self, rows: &[f32]) -> Result<Option<Soundtrack>> {
        let Some(vae) = &self.audio_vae else {
            return Ok(None);
        };
        Ok(Some(Soundtrack {
            sample_rate: vae.cfg.sampling_rate,
            channels: vae.decode_rows(rows, AUDIO_CHANNELS)?,
        }))
    }

    /// Text (and keyframes) to video. `cond`: a conditioning computed earlier
    /// ([`VideoPipeline::encode_prompt`]) instead of running the text encoder.
    pub fn generate(&self, p: &VideoParams, cond: Option<Conditioning>, progress: &mut dyn FnMut(usize, usize)) -> Result<Video> {
        let _scope = crate::gpu::cpu_scope(!self.dit.gpu && !self.vae.gpu);
        if self.partition.as_deref() == Some("ref2va") {
            bail!("the release's Ref2VA/ generates from references only (--ref); text and keyframes need FL2VA/");
        }
        if p.steps < 2 {
            bail!("--steps must be at least 2 (the sigma grid includes its end)");
        }
        let (h, w, frames, g) = self.geometry(p)?;
        if let Some(f) = p.latents.as_ref().filter(|f| f.exists()) {
            let (video, audio) = read_latents(f, g)?;
            g.check_audio(audio.len(), self.dit.cfg.audio_channels)?;
            let t2 = Instant::now();
            let mut out = self.decode(&video, g)?;
            let t_vae = t2.elapsed().as_secs_f64();
            let t3 = Instant::now();
            out.audio = self.decode_audio(&audio)?;
            eprintln!(
                "[MiniMax-H3: {w}x{h}, {frames} frames ({} latent) from the rows in {}, VAE {t_vae:.1}s, audio VAE {:.1}s]",
                g.lt,
                f.display(),
                t3.elapsed().as_secs_f64()
            );
            return Ok(out);
        }
        let keys = Self::keyframes(p, w, h);
        let anchors: Vec<Anchor> = keys.iter().map(|k| k.0).collect();
        let t0 = Instant::now();
        let kf: Vec<&Image> = keys.iter().map(|k| &k.1).collect();
        // The still caption of the motion guidance, encoded with the prompt (one load).
        let still_prompt = p
            .still_prompt
            .as_deref()
            .filter(|_| p.guidance.as_ref().is_some_and(|g| g.motion_scale != 0.0));
        #[cfg(feature = "server")]
        let key = std::cell::OnceCell::new();
        #[cfg(feature = "server")]
        let media_key = || *key.get_or_init(|| crate::conditioning::keyframes(&kf));
        let contexts = if let Some(c) = cond {
            // Never store caller-supplied rows under a textual key.
            let mut v = vec![c];
            if let Some(sp) = still_prompt {
                v.extend(self.encode_prompts(&[sp], &kf)?);
            }
            std::sync::Arc::new(v)
        } else {
            let mut prompts = vec![p.prompt.as_str()];
            prompts.extend(still_prompt);
            let build = || self.encode_prompts(&prompts, &kf);
            #[cfg(feature = "server")]
            let result = self.contexts.resolve(
                || crate::conditioning::prompts(&prompts, Some(media_key())),
                build,
                |c| context_bytes(c),
            )?;
            #[cfg(not(feature = "server"))]
            let result = std::sync::Arc::new(build()?);
            result
        };
        let cond = contexts.first().context("no conditioning")?;
        let still_cond = contexts.get(1);
        let t_enc = t0.elapsed().as_secs_f64();
        let cfg = &self.dit.cfg;
        let (c, patch) = (self.vae.cfg.latent_channels, cfg.patch[1]);
        let plane = g.lh * g.lw;
        // One generator: the posterior and conditioning noise of each keyframe, the video noise,
        // the audio noise (the reference's order; its posterior uses a generator of its own).
        let mut rng = Rng::new(p.seed);
        let mut video = Vec::new();
        if !keys.is_empty() {
            let build = || -> Result<EncodedMedia> {
                let enc = self.visual_encoder()?;
                let mut vis = Vec::with_capacity(keys.len());
                for (_, k) in &keys {
                    let (lat, t, h, w) = enc.encode(&[&k.rgb], w, h)?;
                    vis.push(super::ref2va::CondLatents { lat, t, h, w });
                }
                Ok((vis, Vec::new()))
            };
            #[cfg(feature = "server")]
            let encoded = self.references.resolve(media_key, build, media_bytes)?;
            #[cfg(not(feature = "server"))]
            let encoded = build()?;
            for k in &encoded.0 {
                let z = &k.lat;
                let noise = rng.normals(c * plane);
                let noised: Vec<f32> = z
                    .iter()
                    .zip(&noise)
                    .map(|(&x, &n)| KEYFRAME_T * x + (1.0 - KEYFRAME_T) * n)
                    .collect();
                video.extend(patchify_video(&noised, c, 1, g.lh, g.lw, patch));
            }
        }
        let n_cond_vals = video.len();
        video.extend(patchify_video(&rng.normals(c * g.lt * plane), c, g.lt, g.lh, g.lw, patch));
        let audio = rng.normals(g.n_audio * AUDIO_CHANNELS * cfg.audio_channels);
        let (sv, sa) = (sigmas(p.steps, self.shifts.0), sigmas(p.steps, self.shifts.1));
        let t1 = Instant::now();
        let lay = layout(&cond.tags, g.lt, g.lh, g.lw, g.n_audio, cfg.patch[1], &anchors);
        let still_lay = still_cond.map(|sc| layout(&sc.tags, g.lt, g.lh, g.lw, g.n_audio, cfg.patch[1], &anchors));
        let hooks = StepHooks {
            cancel: p.cancel.as_deref(),
            corrector: self.corrector_run(g),
            guidance: p.guidance.clone().map(|settings| GuidanceRun {
                settings,
                still: still_cond.zip(still_lay.as_ref()).map(|(c, l)| (&c.text[..], l)),
            }),
        };
        let (video, audio) = denoise_cancellable(&self.dit, &cond.text, &lay, video, audio, (&sv, &sa), progress, &hooks)?;
        if p.cancelled() {
            bail!("cancelled");
        }
        let t_dit = t1.elapsed().as_secs_f64();
        if let Some(f) = &p.latents {
            write_latents(f, g, &video[n_cond_vals..], &audio)?;
        }
        let t2 = Instant::now();
        let mut out = self.decode(&video[n_cond_vals..], g)?;
        let t_vae = t2.elapsed().as_secs_f64();
        let t3 = Instant::now();
        out.audio = self.decode_audio(&audio)?;
        eprintln!(
            "\n[MiniMax-H3: {w}x{h}, {frames} frames ({} latent), {} text rows, text {t_enc:.1}s, {} steps {t_dit:.1}s, VAE {t_vae:.1}s, audio VAE {:.1}s]",
            g.lt,
            cond.tags.len(),
            sv.len().min(sa.len()) - 1,
            t3.elapsed().as_secs_f64()
        );
        Ok(out)
    }
}

/// A MiniMax-H3 part named by an option: a local path, `org/name/path/in/repo.safetensors` (or
/// `.gguf`), or a repository id.
fn video_part(spec: &str, cache_dir: Option<&Path>) -> Result<PathBuf> {
    let p = Path::new(spec);
    if p.exists() {
        return Ok(p.to_path_buf());
    }
    if spec.ends_with(".safetensors") || spec.ends_with(".gguf") {
        return crate::engine::resolve_file(spec, cache_dir);
    }
    crate::engine::resolve_model(spec, cache_dir)
}

/// Loads a MiniMax-H3 video model (a release folder, a single-file transformer, or a repo id)
/// with the server's and the C API's options: `text_encoder`, `transformer`, `vae`,
/// `audio_vae` (parts replacing the folder's), `quant` / `text_quant` (the text encoder's
/// precision: bf16 or q8), `lora` (`FILE[:SCALE]`, repeatable; a turbo LoRA sets the step count
/// and the shifts), `shift`, `audio_shift`, `corrector` (an H3 corrector file, e.g. Sulphur-3's
/// `s3_corrector.safetensors`: [`super::corrector`]) and its `corrector_strength`,
/// `corrector_budget`, `corrector_floor`, `corrector_start`, `corrector_end`
/// ([`CorrectorSettings::set`]), `device` (`cpu`: the transformer, its VAE decoder and the corrector on the CPU
/// even with a GPU) and `attention` (the Metal transformer's attention operands: `f32`, the
/// default, `split` or `half`). Returns the pipeline and the step count a turbo LoRA
/// is distilled for.
pub fn load_with_options(src: &str, opts: &[(&str, &str)], cache_dir: Option<&Path>) -> Result<(VideoPipeline, Option<usize>)> {
    use crate::model::Quant;
    let gpu = crate::gpu::media_device(opts)?;
    let _scope = crate::gpu::cpu_scope(!gpu);
    let path = Path::new(src);
    let model = if path.exists() {
        path.to_path_buf()
    } else {
        crate::engine::resolve_model(src, cache_dir)?
    };
    let single = model.is_file();
    let mut s = Sources {
        dir: (!single).then(|| model.clone()),
        transformer: single.then(|| model.clone()),
        text_quant: Some(Quant::Bf16),
        ..Default::default()
    };
    let (mut te, mut loras, mut shift, mut audio_shift) = (None, Vec::new(), None, None);
    let (mut corrector, mut corr_settings) = (None, CorrectorSettings::default());
    let (mut attention, mut inputs) = (None, None);
    let num = |k: &str, v: &str| -> Result<f32> { v.parse().with_context(|| format!("{k}: not a number: {v:?}")) };
    for (k, v) in opts {
        match *k {
            "text_encoder" => te = Some(video_part(v, cache_dir)?),
            "transformer" => s.transformer = Some(video_part(v, cache_dir)?),
            "vae" => s.vae = Some(video_part(v, cache_dir)?),
            "audio_vae" => s.audio_vae = Some(video_part(v, cache_dir)?),
            "quant" | "text_quant" => {
                // Q4 moves the text encoder's hidden states too far (as for Qwen-Image's).
                s.text_quant = Some(match Quant::parse(v).with_context(|| format!("{k}: {v:?} (bf16, q8)"))? {
                    Quant::Q4 => Quant::Q8,
                    q => q,
                })
            }
            "lora" => {
                let mut l = crate::minimax_h3::lora::LoraSpec::parse(v)?;
                l.path = video_part(&l.path.to_string_lossy(), cache_dir)?;
                loras.push(l);
            }
            "shift" => shift = Some(num(k, v)?),
            "audio_shift" => audio_shift = Some(num(k, v)?),
            "corrector" => corrector = Some(video_part(v, cache_dir)?),
            "device" => {}
            "attention" | "gpu_attention" => {
                attention = Some(crate::gpu::dit::AttnPrecision::parse(v).with_context(|| format!("{k}: {v:?} (half, split, f32)"))?)
            }
            "inputs" | "gpu_inputs" => {
                inputs = Some(crate::gpu::dit::InputPrecision::parse(v).with_context(|| format!("{k}: {v:?} (half, split)"))?)
            }
            k if corr_settings.set(k, v)? => {}
            k => bail!(
                "unknown MiniMax-H3 option {k:?} (text_encoder, transformer, vae, audio_vae, quant, lora, shift, audio_shift, corrector, corrector_strength, corrector_budget, corrector_floor, corrector_start, corrector_end, device, attention, inputs)"
            ),
        }
    }
    if single && s.vae.is_none() {
        bail!("{src} is a single-file transformer: name the video VAE with the vae option");
    }
    s.text_encoder = match te {
        Some(t) => t,
        None => crate::minimax_h3::find_text_encoder(&model, cache_dir)?,
    };
    let mut pipe = VideoPipeline::load_from(&s)?;
    if let Some(c) = &corrector {
        pipe.load_corrector(c)?;
    }
    pipe.dit.gpu = gpu;
    pipe.vae.gpu = gpu;
    if attention.is_some() {
        pipe.dit.gpu_attention = attention;
    }
    if inputs.is_some() {
        pipe.dit.gpu_inputs = inputs;
    }
    if let Some(c) = &mut pipe.corrector {
        c.gpu = gpu;
    }
    pipe.corrector_settings = corr_settings;
    for line in pipe.apply_loras(&loras)? {
        eprintln!("{line}");
    }
    let mut steps = None;
    if let Some(t) = loras.iter().find_map(|l| crate::minimax_h3::lora::turbo_settings(&l.path)) {
        steps = Some(t.forwards + 1);
        pipe.shifts = (t.video_shift, t.audio_shift);
    }
    if let Some(v) = shift {
        pipe.shifts.0 = v;
    }
    if let Some(v) = audio_shift {
        pipe.shifts.1 = v;
    }
    Ok((pipe, steps))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn video_mapping_follows_decoder() {
        let dir = crate::testdir::path("h3-video-mapping");
        super::super::tiny::write_tiny_video_release(&dir).unwrap();
        let (owner, mut decoder) = {
            let pipe = VideoPipeline::load(&dir, &dir.join("text_encoder")).unwrap();
            let (files, _) = pipe.encoder_source.as_ref().unwrap();
            (std::sync::Arc::downgrade(files), pipe.vae)
        };
        assert!(owner.upgrade().is_some());
        decoder.gpu = false;
        let z = vec![0.0; decoder.cfg.latent_channels * 7 * 4 * 4];
        let (pixels, frames) = decoder.decode_video(&z, 7, 4, 4).unwrap();
        assert!(frames > 0 && !pixels.is_empty() && pixels.iter().all(|x| x.is_finite()));
        drop(decoder);
        assert!(owner.upgrade().is_none());
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn geometry_helpers() {
        assert_eq!(resolve_canvas(16.0, 9.0, 768, 768 * 1344, 32).unwrap(), (768, 1344));
        assert_eq!(resolve_canvas(1.0, 1.0, 768, 768 * 1344, 32).unwrap(), (768, 768));
        assert!(resolve_canvas(5.0, 1.0, 768, 768 * 1344, 32).is_err());
        assert_eq!(align_frames(124, 17, 5), 124);
        assert_eq!(align_frames(125, 17, 5), 141);
        assert_eq!(align_frames(1, 17, 5), 22);
        assert_eq!(latent_frames(124, 17, 5), 37);
        assert_eq!(latent_frames(22, 17, 5), 7);
        assert_eq!(audio_latents(124), 207);
    }

    /// A byte-level BPE tokenizer over printable ASCII with Qwen's last added token, as the
    /// release's `tokenizer.json` (and a GGUF's vocabulary) has it: nothing at 151669 and after.
    fn ascii_tokenizer() -> crate::tokenizer::Tokenizer {
        let mut vocab = serde_json::Map::new();
        for (i, c) in (b'!'..=b'~').enumerate() {
            vocab.insert((c as char).to_string(), serde_json::json!(i));
        }
        vocab.insert("\u{120}".into(), serde_json::json!(vocab.len()));
        let byte_level = serde_json::json!({"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false});
        let j = serde_json::json!({
            "version": "1.0",
            "added_tokens": [{"id": 151668, "content": "</think>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": false}],
            "normalizer": {"type": "NFC"},
            "pre_tokenizer": byte_level,
            "decoder": byte_level,
            "model": {"type": "BPE", "vocab": vocab, "merges": []},
        });
        crate::tokenizer::Tokenizer::from_bytes(serde_json::to_vec(&j).unwrap()).unwrap()
    }

    #[test]
    fn dialogue_tags_are_single_tokens() {
        let text = "says: <d>[English] Hi.</d> Then";
        let mut tok = ascii_tokenizer();
        let ids = |t: &crate::tokenizer::Tokenizer| t.encode(text, false).unwrap().get_ids().to_vec();
        let plain = ids(&tok);
        assert!(!plain.iter().any(|&i| i >= 151669));
        tok.add_special_tokens_at(&EXTRA_TOKENS).unwrap();
        let got = ids(&tok);
        // The ids of MiniMax's tokenizer_config.json through transformers, and of ComfyUI.
        assert_eq!(tok.token_to_id("<d>"), Some(151669));
        assert_eq!(tok.token_to_id("</d>"), Some(151670));
        assert_eq!(tok.token_to_id("<|caption_end|>"), Some(151675));
        assert_eq!(got.iter().filter(|&&i| i == 151669).count(), 1);
        assert_eq!(got.iter().filter(|&&i| i == 151670).count(), 1);
        // `<d>` and `</d>` were 3 and 4 tokens, the rest of the text is unchanged.
        assert_eq!(got.len() + 5, plain.len());
        let open = got.iter().position(|&i| i == 151669).unwrap();
        assert_eq!(got[..open], plain[..open]);
        assert_eq!(tok.decode(&got, false).unwrap(), text);
        // A second time changes nothing; an id held by another token is refused.
        tok.add_special_tokens_at(&EXTRA_TOKENS).unwrap();
        assert_eq!(ids(&tok), got);
        assert!(tok.add_special_tokens_at(&[("<x>", 151669)]).is_err());
        assert!(tok.add_special_tokens_at(&[("<d>", 7)]).is_err());
    }

    #[test]
    fn motion_guidance_fields() {
        let none = guidance_fields(&|_| None).unwrap();
        assert_eq!(none, (None, None));
        let f = |k: &str| match k {
            "still_prompt" => Some("frozen".to_string()),
            "stg_layers" => Some("3, 4 4".to_string()),
            "guidance_until" => Some("0.5".to_string()),
            _ => None,
        };
        let (g, still) = guidance_fields(&f).unwrap();
        let g = g.unwrap();
        assert_eq!(still.as_deref(), Some("frozen"));
        assert_eq!(g.stg_layers, vec![3, 4]);
        assert_eq!((g.motion_scale, g.stg_scale), (1.0, 1.0));
        // Python's round: 20 x 0.25 = 5 steps; 10 x 0.25 = 2.5 -> 2.
        assert_eq!(MotionGuidance::default().guided_steps(20), 5);
        assert_eq!(MotionGuidance::default().guided_steps(10), 2);
        assert!(guidance_fields(&|k| (k == "stg_layers").then(|| "x".to_string())).is_err());
        assert_eq!(json_field(Some(&serde_json::json!([20, 21]))).as_deref(), Some("20,21"));
        assert_eq!(json_field(Some(&serde_json::json!(1.5))).as_deref(), Some("1.5"));
    }

    #[test]
    fn sigma_grid() {
        let s = sigmas(50, 12.0);
        assert_eq!(s[0], 1.0);
        assert_eq!(*s.last().unwrap(), 0.0);
        assert!(s.windows(2).all(|w| w[1] < w[0]));
        // linspace(1, 0, 3) = 1, 0.5, 0; shifted by 3: 1, 0.75, 0.
        assert_eq!(sigmas(3, 3.0), vec![1.0, 0.75, 0.0]);
    }

    #[test]
    fn packed_layout() {
        let tags = [TAG_TEXT; 3];
        let l = layout(&tags, 7, 4, 8, 5, 2, &[Anchor::First, Anchor::Last]);
        let rpf = 2 * 4;
        assert_eq!(l.n_cond, 2 * rpf);
        assert_eq!(l.positions.len(), 3 + 2 * rpf + 10 + 7 * rpf);
        assert_eq!(l.video_index.len(), 9 * rpf);
        assert_eq!(l.audio_index, (3 + 2 * rpf..3 + 2 * rpf + 10).collect::<Vec<_>>());
        // Frame times: 3 + 5/3 * (0, 1, 5, 9, 13, 17, 18).
        let v0 = 3 + 2 * rpf + 10;
        let t = |f: usize| l.positions[v0 + f * rpf][0];
        assert!((t(1) - (3.0 + 5.0 / 3.0)).abs() < 1e-5);
        assert!((t(6) - (3.0 + 30.0)).abs() < 1e-5);
        // The first keyframe sits at the first frame's time, the last one at the clip's span less
        // one unit frame: 3 + 5/3 * (22 - 1).
        assert_eq!(l.positions[3][0], 3.0);
        assert!((l.positions[3 + rpf][0] - 38.0).abs() < 1e-5);
        // Audio: channel-major, at the ends of the width grid.
        assert_eq!(l.positions[3 + 2 * rpf + 5][0], 3.0);
        assert!(l.positions[3 + 2 * rpf][2] < l.positions[3 + 2 * rpf + 5][2]);
        assert_eq!(l.tags[3 + 2 * rpf], TAG_AUDIO);
    }

    #[test]
    fn latents_file_roundtrip() {
        let g = Geometry {
            lt: 2,
            lh: 4,
            lw: 6,
            n_audio: 3,
        };
        let video: Vec<f32> = (0..2 * 2 * 3 * 8).map(|i| i as f32 * 0.5).collect();
        let audio: Vec<f32> = (0..2 * 3 * 4).map(|i| -(i as f32)).collect();
        let path = crate::testdir::path("h3-latents.bin");
        write_latents(&path, g, &video, &audio).unwrap();
        assert_eq!(read_latents(&path, g).unwrap(), (video, audio));
        // Rows of another request are refused.
        assert!(read_latents(&path, Geometry { lt: 3, ..g }).is_err());
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn saved_latents_validate_lengths_and_boundaries() {
        let g = Geometry {
            lt: 7,
            lh: 16,
            lw: 28,
            n_audio: 37,
        };
        let video: Vec<f32> = (0..24 * g.lt * g.lh * g.lw).map(|i| i as f32 / 8192.).collect();
        let audio = vec![-0.25; 2 * 32 * g.n_audio];
        let path = crate::testdir::path("h3-latent-lengths.bin");
        write_latents(&path, g, &video, &audio).unwrap();
        assert_eq!(read_latents(&path, g).unwrap(), (video, audio));
        let mut data = std::fs::read(&path).unwrap();
        // A short row, trailing bytes, then an inconsistent row count.
        std::fs::write(&path, &data[..data.len() - 1]).unwrap();
        assert!(read_latents(&path, g).is_err());
        data.push(0);
        std::fs::write(&path, &data).unwrap();
        assert!(read_latents(&path, g).is_err());
        data[20..24].copy_from_slice(&u32::MAX.to_le_bytes());
        std::fs::write(&path, &data[..28]).unwrap();
        assert!(read_latents(&path, g).is_err());
        write_latents(&path, g, &[1.0], &[]).unwrap();
        let err = decode_saved(&path, Path::new("unused"), None).err().unwrap();
        assert!(err.to_string().contains("24 channels"));
        assert!(g.check_audio(36 * 2 * 32, 32).is_err());
        assert!(g.check_audio(37 * 2 * 32, 32).is_ok());
        assert!(Geometry { lt: 0, ..g }.check_video(0, 24, 2).is_err());
        assert!(Geometry { lw: usize::MAX - 1, ..g }.check_video(1, 24, 2).is_err());
        assert!(Geometry { lw: 3, ..g }.check_video(24 * g.lt * g.lh * 3, 24, 2).is_err());
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn patch_roundtrip() {
        let (c, t, h, w) = (3, 2, 4, 6);
        let lat: Vec<f32> = (0..c * t * h * w).map(|i| i as f32).collect();
        let rows = patchify_video(&lat, c, t, h, w, 2);
        assert_eq!(unpatchify_video(&rows, c, t, h, w, 2), lat);
    }

    #[test]
    fn release_vae_config_in_diffusers_keys() {
        // `FL2VA/video_vae/config.json` and `source/config.json` (abridged) give the keys of the
        // root `vae/config.json` (`AutoencoderKLMiniMaxH3`).
        let dir = crate::testdir::path("h3-vae-cfg");
        std::fs::create_dir_all(dir.join("source")).unwrap();
        std::fs::write(
            dir.join("config.json"),
            r#"{"_class_name": "MiniMaxH3VideoVAE", "source_path": "source", "vae_clip_length": 17, "vae_token_drop": 3,
                "vae_tile_size": 256, "vae_tile_overlap_min": 64, "latent_channels": 2,
                "latents_mean": [0.5, -0.25], "latents_std": [1.5, 2.0]}"#,
        )
        .unwrap();
        std::fs::write(
            dir.join("source/config.json"),
            r#"{"_class_name": "AutoencoderKLLegacy", "ch": 128, "ch_mult": [1, 2, 2, 4, 4, 8], "num_res_blocks": 2,
                "padding_mode": "reflect", "space_down": [2, 2, 2, 2, 1, 1], "time_down": [1, 2, 2, 1, 1, 1],
                "use_vit_decoder": true, "vit_decoder_kwargs": {"dim_head": 64, "heads": 32, "num_layers": 36,
                "rope_dim_ratio": 0.75, "rope_theta": 100.0}}"#,
        )
        .unwrap();
        let c = release_vae_json(&dir).unwrap();
        std::fs::remove_dir_all(&dir).ok();
        let want = serde_json::json!({
            "_class_name": "AutoencoderKLMiniMaxH3", "latent_channels": 2, "latents_mean": [0.5, -0.25],
            "latents_std": [1.5, 2.0], "block_out_channels": [128, 256, 256, 512, 512, 1024], "layers_per_block": 2,
            "spatial_downsample_factors": [2, 2, 2, 2, 1, 1], "temporal_downsample_factors": [1, 2, 2, 1, 1, 1],
            "spatial_padding_mode": "reflect", "decoder_num_layers": 36, "decoder_num_attention_heads": 32,
            "decoder_attention_head_dim": 64, "decoder_rope_theta": 100.0, "decoder_rope_dim_ratio": 0.75,
            "clip_length": 17, "token_drop": 3, "vae_tile_size": 256, "vae_tile_overlap_min": 64,
        });
        assert_eq!(c, want);
        let cfg = VaeConfig::from_json(&c).unwrap();
        assert_eq!(
            (cfg.axes, cfg.patch_t, cfg.dim, cfg.layers, cfg.clip_length, cfg.token_drop),
            (3, 4, 2048, 36, 17, 3)
        );
    }
}
