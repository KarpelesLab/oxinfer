//! The two-stage generation (`inference/pipeline/inference_engine.py`, `Magi2InferenceEngine`):
//!
//! 1. the prompt and the negative prompt through the text encoder (then freed);
//! 2. the transformer from Gaussian video latents (`[48, T, H/16, W/16]` with
//!    `T = (25 s - 1) / 8 + 1`) and audio latents (`[25 s, 64]`), `steps` UniPC steps under
//!    classifier-free guidance (video 5, audio 7: the conditional and unconditional branches
//!    packed in one batch);
//! 3. optionally the refiner: the video latents upscaled (trilinear, corners aligned) to
//!    `2 T - 1` frames at the refiner's size, renoised to the zero-SNR schedule's level 220, then
//!    5 UniPC steps (shift 5) under guidance 2 (one pass per branch), without audio;
//! 4. the video decoder and the audio decoder (its waveform, made at 25 latents x 2048 samples
//!    per second, resampled to 44.1 kHz).

use super::config::SampleConfig;
use super::data::{self, Dims, Item, RefImage};
use super::dit::Packed;
use super::sampler::{UniPc, cfg, renoise, zero_snr_sigmas};
use crate::model::Quant;
use anyhow::Result;

/// A transformer pass: the velocities of a packed sequence (`[tokens, cout]`).
pub type Forward<'f> = dyn Fn(&Packed) -> Result<Vec<f32>> + 'f;

/// Deterministic Gaussian noise (splitmix64, Box-Muller).
pub struct Noise(u64);

impl Noise {
    pub fn new(seed: u64) -> Self {
        Self(seed ^ 0x9E37_79B9_7F4A_7C15)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    pub fn gauss(&mut self, n: usize) -> Vec<f32> {
        let mut out = Vec::with_capacity(n + 1);
        while out.len() < n {
            let u1 = ((self.next_u64() >> 11) as f64 + 0.5) / (1u64 << 53) as f64;
            let u2 = ((self.next_u64() >> 11) as f64) / (1u64 << 53) as f64;
            let r = (-2.0 * u1.ln()).sqrt();
            let a = 2.0 * std::f64::consts::PI * u2;
            out.push((r * a.cos()) as f32);
            out.push((r * a.sin()) as f32);
        }
        out.truncate(n);
        out
    }
}

/// The text conditions of a run.
pub struct Cond {
    /// `[n, text_dim]`.
    pub text: Vec<f32>,
    /// The unconditional branch's (the negative prompt's, or none).
    pub null: Vec<f32>,
    pub images: Vec<RefImage>,
}

/// Stage 2: the first stage's sampling loop. `video` / `audio` start as noise and are returned
/// denoised. `progress(step, steps)`.
#[allow(clippy::too_many_arguments)]
pub fn sample_preview(
    model: &Forward,
    cout: usize,
    cond: &Cond,
    d: &Dims,
    mut video: Vec<f32>,
    mut audio: Vec<f32>,
    s: &SampleConfig,
    progress: &mut dyn FnMut(usize, usize),
) -> Result<(Vec<f32>, Vec<f32>)> {
    let mut sv = UniPc::new(s.steps, s.shift);
    let mut sa = UniPc::new(s.steps, s.shift);
    let guided = s.video_cfg != 1.0 || s.audio_cfg != 1.0;
    let n = sv.steps();
    for i in 0..n {
        let t = sv.timesteps[i] as f32 / 1000.0;
        let mut items = vec![Item {
            video: &video,
            audio: &audio,
            text: &cond.text,
            images: &cond.images,
            t,
        }];
        if guided {
            // `use_ref_for_uncond`: the reference images stay in the unconditional branch.
            items.push(Item {
                video: &video,
                audio: &audio,
                text: &cond.null,
                images: &cond.images,
                t,
            });
        }
        let p = data::pack_preview(&items, d);
        let out = model(&p)?;
        let mut br = data::unpack_preview(&out, cout, &p, d);
        let (vv, va) = if guided {
            let (vu, au) = br.pop().unwrap();
            let (vc, ac) = br.pop().unwrap();
            (cfg(&vc, &vu, s.video_cfg), cfg(&ac, &au, s.audio_cfg))
        } else {
            br.pop().unwrap()
        };
        video = sv.step(&vv, &video);
        if !audio.is_empty() {
            audio = sa.step(&va, &audio);
        }
        progress(i + 1, n);
    }
    Ok((video, audio))
}

/// `F.interpolate(mode="trilinear", align_corners=True)` of `[c, t, h, w]` to `[c, ot, oh, ow]`.
pub fn trilinear(x: &[f32], c: usize, [t, h, w]: [usize; 3], [ot, oh, ow]: [usize; 3]) -> Vec<f32> {
    let taps = |n: usize, on: usize| -> Vec<(usize, usize, f32)> {
        (0..on)
            .map(|i| {
                let src = if on > 1 { i as f32 * (n - 1) as f32 / (on - 1) as f32 } else { 0.0 };
                let i0 = (src.floor() as usize).min(n - 1);
                let i1 = (i0 + 1).min(n - 1);
                (i0, i1, src - i0 as f32)
            })
            .collect()
    };
    let (tt, th, tw) = (taps(t, ot), taps(h, oh), taps(w, ow));
    let mut out = vec![0f32; c * ot * oh * ow];
    crate::kernels::for_chunks(&mut out, ot * oh * ow, c > 1, |ch, o| {
        let xc = &x[ch * t * h * w..(ch + 1) * t * h * w];
        let at = |a: usize, b: usize, cc: usize| xc[(a * h + b) * w + cc];
        for (oi, &(t0, t1, ft)) in tt.iter().enumerate() {
            for (oj, &(h0, h1, fh)) in th.iter().enumerate() {
                for (ok, &(w0, w1, fw)) in tw.iter().enumerate() {
                    let l = |a: usize| {
                        let r0 = at(a, h0, w0) * (1.0 - fw) + at(a, h0, w1) * fw;
                        let r1 = at(a, h1, w0) * (1.0 - fw) + at(a, h1, w1) * fw;
                        r0 * (1.0 - fh) + r1 * fh
                    };
                    o[(oi * oh + oj) * ow + ok] = l(t0) * (1.0 - ft) + l(t1) * ft;
                }
            }
        }
    });
    out
}

/// Stage 3: the refiner. `video` (`[c, t, h, w]` of the first stage) is upscaled to `2 t - 1`
/// frames of `rh x rw` latents, renoised with `noise`, and denoised; returns the refined latents.
#[allow(clippy::too_many_arguments)]
pub fn refine(
    model: &Forward,
    cout: usize,
    text: &[f32],
    null: &[f32],
    video: &[f32],
    d: &Dims,
    (rh, rw): (usize, usize),
    s: &SampleConfig,
    noise: &mut Noise,
    progress: &mut dyn FnMut(usize, usize),
) -> Result<Vec<f32>> {
    let ot = 2 * d.t - 1;
    let mut x = trilinear(video, d.c, [d.t, d.h, d.w], [ot, rh, rw]);
    if s.refiner_noise_value != 0 {
        let sig = zero_snr_sigmas()[s.refiner_noise_value];
        let n = noise.gauss(x.len());
        renoise(&mut x, &n, sig);
    }
    let rd = Dims {
        t: ot,
        h: rh,
        w: rw,
        time_channels: 0,
        ..*d
    };
    let mut sch = UniPc::new(s.refiner_steps, s.refiner_shift);
    let steps = sch.steps();
    let nv = ot * rh * rw;
    let velocity = |txt: &[f32], x: &[f32]| -> Result<Vec<f32>> {
        let p = data::pack_refiner(x, &[], txt, &rd);
        let out = model(&p)?;
        Ok(data::latent_of(&out[..nv * cout], cout, d.c, nv))
    };
    for i in 0..steps {
        let v = if s.refiner_video_cfg == 0.0 {
            velocity(null, &x)?
        } else {
            let c = velocity(text, &x)?;
            let u = velocity(null, &x)?;
            cfg(&c, &u, s.refiner_video_cfg)
        };
        x = sch.step(&v, &x);
        progress(i + 1, steps);
    }
    Ok(x)
}

/// `torch.Tensor.to(torch.bfloat16)`: round to nearest, ties to even.
fn bf16(x: f32) -> f32 {
    let b = x.to_bits();
    f32::from_bits(((b + 0x7fff + ((b >> 16) & 1)) >> 16) << 16)
}

/// An image-to-video reference's pixels as `Magi2InferenceEngine._encode_image` (with
/// `ref_image_type = "original"`) gives them to the Wan2.2 encoder, for a `width x height`
/// generation: the long side scaled to the generation's long side (the other one truncated),
/// fitted into that box with Pillow's LANCZOS and letterboxed on white (`resizepad`), then
/// diffusers' `VideoProcessor(vae_scale_factor=32).preprocess`: both sides floored to multiples
/// of 32, LANCZOS again, `2 x / 255 - 1`, and the reference's cast to bfloat16. `rgb`: RGB8
/// `iw x ih`. Returns `[3, h, w]` and `(h, w)`.
pub fn image_pixels(rgb: &[u8], iw: usize, ih: usize, width: usize, height: usize) -> Result<(Vec<f32>, usize, usize)> {
    use crate::resample::resize_lanczos_rgb8;
    anyhow::ensure!(
        iw > 0 && ih > 0 && rgb.len() == iw * ih * 3,
        "MAGI-2: an image of {iw}x{ih} with {} bytes",
        rgb.len()
    );
    let ml = width.max(height);
    // Python's `int(a * ml / b)`: a float64 quotient, truncated.
    let (th, tw) = if iw > ih {
        (((ih * ml) as f64 / iw as f64) as usize, ml)
    } else {
        (ml, ((iw * ml) as f64 / ih as f64) as usize)
    };
    let (h32, w32) = (th - th % 32, tw - tw % 32);
    anyhow::ensure!(
        h32 > 0 && w32 > 0,
        "MAGI-2: a {iw}x{ih} image scales to {tw}x{th}, below the encoder's 32 pixels"
    );
    // `resizepad`.
    let scale = (tw as f64 / iw as f64).min(th as f64 / ih as f64);
    let rw = ((iw as f64 * scale).round_ties_even() as usize).clamp(1, tw);
    let rh = ((ih as f64 * scale).round_ties_even() as usize).clamp(1, th);
    let small = resize_lanczos_rgb8(rgb, iw, ih, rw, rh);
    let mut canvas = vec![255u8; tw * th * 3];
    let (x0, y0) = ((tw - rw) / 2, (th - rh) / 2);
    for y in 0..rh {
        let d = ((y0 + y) * tw + x0) * 3;
        canvas[d..d + rw * 3].copy_from_slice(&small[y * rw * 3..(y + 1) * rw * 3]);
    }
    // `VideoProcessor.preprocess`.
    let img = resize_lanczos_rgb8(&canvas, tw, th, w32, h32);
    let n = h32 * w32;
    let mut out = vec![0f32; 3 * n];
    for (i, px) in img.as_chunks::<3>().0.iter().enumerate() {
        for c in 0..3 {
            out[c * n + i] = bf16(2.0 * (px[c] as f32 / 255.0) - 1.0);
        }
    }
    Ok((out, h32, w32))
}

/// The image-to-video references of a run: each image's Wan2.2 latent (`encoder`) and its
/// text row, the prompt's condition `text` (of the prompt [`super::text::figure_prompt`]
/// wrote) pooled over its `<Figure k>` (images numbered from 1, as the reference numbers a
/// single image).
pub fn ref_images(
    encoder: &dyn super::ImageEncoder,
    te: &super::text::TextEncoder,
    prompt: &str,
    text: &[f32],
    text_dim: usize,
    images: &[crate::video::RgbImage],
    (width, height): (usize, usize),
) -> Result<Vec<RefImage>> {
    let mut out = Vec::with_capacity(images.len());
    for (k, im) in images.iter().enumerate() {
        let (px, h, w) = image_pixels(&im.data, im.width, im.height, width, height)?;
        let latent = encoder.encode_image(&px, h, w)?;
        let token = te.special_token(prompt, &format!("<Figure {}>", k + 1), text, text_dim)?;
        out.push(RefImage {
            latent,
            h: h / 16,
            w: w / 16,
            token,
        });
    }
    Ok(out)
}

/// The reference's negative prompt (`DEFAULT_NEGATIVE_PROMPT` of `inference_engine.py`: video,
/// audio and voice defects).
pub const NEGATIVE_PROMPT: &str = concat!(
    "Bright tones, overexposed, static, blurred details, subtitles, style, works, paintings, ",
    "images, static, overall gray, worst quality, low quality, JPEG compression residue, ",
    "ugly, incomplete, extra fingers, poorly drawn hands, poorly drawn faces, deformed, ",
    "disfigured, misshapen limbs, fused fingers, still picture, messy background, three legs,",
    " many people in the background, walking backwards, low quality, worst quality, poor ",
    "quality, noise, background noise, hiss, hum, buzz, crackle, static, compression ",
    "artifacts, MP3 artifacts, digital clipping, distortion, muffled, muddy, unclear, echo, ",
    "reverb, room echo, over-reverberated, hollow sound, distant, washed out, harsh, shrill, ",
    "piercing, grating, tinny, thin sound, boomy, bass-heavy, flat EQ, over-compressed, ",
    "abrupt cut, jarring transition, sudden silence, looping artifact, music, instrumental, ",
    "sirens, alarms, crowd noise, unrelated sound effects, chaotic, disorganized, messy, ",
    "cheap sound, emotionless, flat delivery, deadpan, lifeless, apathetic, robotic, ",
    "mechanical, monotone, flat intonation, undynamic, boring, reading from a script, AI ",
    "voice, synthetic, text-to-speech, TTS, insincere, fake emotion, exaggerated, overly ",
    "dramatic, melodramatic, cheesy, cringey, hesitant, unconfident, tired, weak voice, ",
    "stuttering, stammering, mumbling, slurred speech, mispronounced, bad articulation, lisp,",
    " vocal fry, creaky voice, mouth clicks, lip smacks, wet mouth sounds, heavy breathing, ",
    "audible inhales, plosives, p-pops, coughing, clearing throat, sneezing, speaking too ",
    "fast, rushed, speaking too slow, dragged out, unnatural pauses, awkward silence, choppy,",
    " disconnected, multiple speakers, two voices, background talking, out of tune, off-key, ",
    "autotune artifacts",
);

/// A run's settings.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct Params {
    pub prompt: String,
    /// The unconditional branch's prompt (None: [`NEGATIVE_PROMPT`] when the release uses one).
    pub negative: Option<String>,
    pub seconds: f32,
    /// The first stage's size (pixels, multiples of 16).
    pub width: usize,
    pub height: usize,
    /// The refiner's size (None: no refiner).
    pub refine: Option<(usize, usize)>,
    pub steps: Option<usize>,
    pub refiner_steps: Option<usize>,
    pub seed: u64,
    /// The transformers' dense projections: bf16 as stored or quantized at load.
    pub quant: Quant,
    /// The routed experts (108B of the preview's 114B): Q4 by default, to fit a 96 GB card.
    pub expert_quant: Quant,
    /// The text encoder's weights.
    pub text_quant: Quant,
    /// Image to video: the reference images (`<Figure 1>`, `<Figure 2>`, ...; the reference's
    /// `--image`), each encoded by the Wan2.2 VAE at about the generation's size.
    pub images: Vec<crate::video::RgbImage>,
}

impl Params {
    /// The reference's 540p preset (896x512, 10 s, no refiner).
    pub fn new(prompt: &str) -> Self {
        Self {
            prompt: prompt.to_string(),
            negative: None,
            seconds: 10.0,
            width: 896,
            height: 512,
            refine: None,
            steps: None,
            refiner_steps: None,
            seed: 42,
            quant: Quant::Bf16,
            expert_quant: Quant::Q4,
            text_quant: Quant::Bf16,
            images: Vec::new(),
        }
    }
}

/// What a run makes: the latents (always), and the decoded clip when the decoders could load.
pub struct Generated {
    /// `[48, t, h, w]`.
    pub video_latent: Vec<f32>,
    pub latent_shape: [usize; 4],
    /// `[l, 64]`.
    pub audio_latent: Vec<f32>,
    pub frames: Option<super::Frames>,
    pub fps: f32,
    pub audio: Option<super::Audio>,
    /// Why the clip was not decoded.
    pub decode_error: Option<String>,
}

/// A MAGI-2-preview release folder (the Hugging Face repository's layout).
pub struct Release {
    pub dir: std::path::PathBuf,
}

impl Release {
    pub fn new(dir: &std::path::Path) -> Self {
        Self { dir: dir.to_path_buf() }
    }

    /// The whole run (see the module docs). `progress(stage, step, steps)`.
    pub fn generate(&self, p: &Params, progress: &mut dyn FnMut(&str, usize, usize)) -> Result<Generated> {
        self.generate_cancellable(p, progress, &|| false)
    }

    /// Stop between stages and before each transformer pass.
    pub(crate) fn generate_cancellable(
        &self,
        p: &Params,
        progress: &mut dyn FnMut(&str, usize, usize),
        cancelled: &dyn Fn() -> bool,
    ) -> Result<Generated> {
        use super::config::{DitConfig, RefinerConfig};
        use crate::safetensors::ModelFiles;
        use anyhow::{Context, bail};
        let check = || -> Result<()> {
            anyhow::ensure!(!cancelled(), "cancelled");
            Ok(())
        };
        check()?;
        let mut s = SampleConfig::preview();
        if let Some(n) = p.steps {
            s.steps = n;
        }
        if let Some(n) = p.refiner_steps {
            s.refiner_steps = n;
        }
        if !p.width.is_multiple_of(16) || !p.height.is_multiple_of(16) || p.width == 0 || p.height == 0 {
            bail!("MAGI-2: the size must be a multiple of 16 (got {}x{})", p.width, p.height);
        }
        // 1. Text.
        let te = super::text::TextEncoder::new(&self.dir.join("text_encoder"))?;
        let negative = match &p.negative {
            Some(n) => n.clone(),
            None if s.negative_prompt => NEGATIVE_PROMPT.to_string(),
            None => String::new(),
        };
        progress("text", 0, 1);
        // Image to video: the prompt tells which image is the first frame.
        let prompt = if p.images.is_empty() {
            p.prompt.clone()
        } else {
            super::text::figure_prompt(&p.prompt)
        };
        let mut enc = te.encode(&[&prompt, &negative], p.text_quant)?;
        let null = enc.pop().unwrap();
        let text = enc.pop().unwrap();
        if text.is_empty() {
            bail!("MAGI-2: empty prompt");
        }
        progress("text", 1, 1);
        check()?;
        // 2. The first stage.
        let files = ModelFiles::open(&self.dir.join("preview"), false)?;
        let cfg = DitConfig::from_files(&files, DitConfig::preview())?;
        let images = if p.images.is_empty() {
            Vec::new()
        } else {
            progress("image", 0, p.images.len());
            let enc = super::load_image_encoder(&self.dir).context("MAGI-2 image encoder (vae/Wan2.2_VAE.pth)")?;
            let r = ref_images(&*enc, &te, &prompt, &text, cfg.text_in, &p.images, (p.width, p.height))?;
            progress("image", p.images.len(), p.images.len());
            r
        };
        let (t, at) = s.lengths(p.seconds);
        let d = Dims {
            c: cfg.video_in,
            t,
            h: p.height / s.spatial_stride,
            w: p.width / s.spatial_stride,
            audio_c: cfg.audio_in,
            text_dim: cfg.text_in,
            time_channels: cfg.time_channels,
        };
        let mut noise = Noise::new(p.seed);
        let v0 = noise.gauss(d.c * d.t * d.h * d.w);
        let a0 = noise.gauss(at * d.audio_c);
        let cout = cfg.video_in.max(cfg.audio_in);
        let (video, audio) = {
            check()?;
            let dit = super::dit::Dit::load_with(cfg, &files, p.quant, p.expert_quant, None).context("MAGI-2 transformer")?;
            let f = |x: &Packed| {
                check()?;
                dit.forward(x)
            };
            let cond = Cond {
                text: text.clone(),
                null: null.clone(),
                images,
            };
            sample_preview(&f, cout, &cond, &d, v0, a0, &s, &mut |i, n| progress("preview", i, n))?
        };
        drop(files);
        let mut shape = [d.c, d.t, d.h, d.w];
        let mut video = video;
        let mut fps = s.fps;
        check()?;
        // 3. The refiner.
        if let Some((rw, rh)) = p.refine {
            let (rh, rw) = (rh / s.refiner_spatial_stride, rw / s.refiner_spatial_stride);
            let files = ModelFiles::open(&self.dir.join("refiner"), false)?;
            let rc = RefinerConfig::from_files(&files, RefinerConfig::release())?;
            let rf = super::refiner::Refiner::load(rc, &files, p.quant).context("MAGI-2 refiner")?;
            let grid = [2 * d.t - 1, rh, rw];
            let f = |x: &Packed| {
                check()?;
                rf.forward(x, grid)
            };
            video = refine(&f, cout, &text, &null, &video, &d, (rh, rw), &s, &mut noise, &mut |i, n| {
                progress("refiner", i, n)
            })?;
            shape = [d.c, grid[0], rh, rw];
            fps *= 2.0;
        }
        check()?;
        // 4. Decoding.
        let mut out = Generated {
            video_latent: video,
            latent_shape: shape,
            audio_latent: audio,
            frames: None,
            fps,
            audio: None,
            decode_error: None,
        };
        match super::load_video_decoder(&self.dir, super::VideoDecoderKind::TurboPreview)
            .and_then(|dec| dec.decode(&out.video_latent, shape[1], shape[2], shape[3]))
        {
            Ok(f) => out.frames = Some(f),
            Err(e) => out.decode_error = Some(format!("{e:#}")),
        }
        check()?;
        if !out.audio_latent.is_empty() {
            match super::load_audio_decoder(&self.dir.join("stable-audio-open-1.0"), super::AudioDecoderKind::StableAudio)
                .and_then(|dec| dec.decode(&out.audio_latent, out.audio_latent.len() / d.audio_c))
            {
                Ok(a) => out.audio = Some(a),
                Err(e) => {
                    let m = format!("audio: {e:#}");
                    out.decode_error = Some(out.decode_error.take().map_or(m.clone(), |v| format!("{v}; {m}")));
                }
            }
        }
        Ok(out)
    }
}

#[cfg(all(test, has_test_data))]
mod tests {
    use super::*;
    use serde_json::Value;

    /// The reference's `_encode_image` preprocessing (`resizepad`, diffusers'
    /// `VideoProcessor.preprocess`, the bfloat16 cast; `tools/magi2_text_tiny.py`) of a random
    /// 50 x 31 image: landscape and portrait generations, a portrait image.
    #[test]
    fn image_pixels_match_the_reference_preprocessing() {
        let raw = std::fs::read(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/magi2_text/ref.json")).unwrap();
        let r: Value = serde_json::from_slice(&raw).unwrap();
        let im = &r["image"];
        let (iw, ih) = (im["width"].as_u64().unwrap() as usize, im["height"].as_u64().unwrap() as usize);
        let rgb: Vec<u8> = im["rgb"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u8).collect();
        // The transposed image (`Image.Transpose.TRANSPOSE`: x and y swapped).
        let mut tr = vec![0u8; rgb.len()];
        for y in 0..ih {
            for x in 0..iw {
                let (s, d) = ((y * iw + x) * 3, (x * ih + y) * 3);
                tr[d..d + 3].copy_from_slice(&rgb[s..s + 3]);
            }
        }
        for c in im["cases"].as_array().unwrap() {
            let (gw, gh) = (
                c["gen_width"].as_u64().unwrap() as usize,
                c["gen_height"].as_u64().unwrap() as usize,
            );
            let (src, w, h) = if c["transposed"].as_bool().unwrap() {
                (&tr, ih, iw)
            } else {
                (&rgb, iw, ih)
            };
            let (px, ph, pw) = image_pixels(src, w, h, gw, gh).unwrap();
            let shape: Vec<usize> = c["shape"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap() as usize)
                .collect();
            assert_eq!([ph, pw], [shape[0], shape[1]], "{gw}x{gh}");
            let want: Vec<f32> = c["pixels"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32).collect();
            let diff = px.iter().zip(&want).filter(|(a, b)| a != b).count();
            assert_eq!(diff, 0, "{gw}x{gh}: {diff} of {} pixels differ", want.len());
        }
    }
}
