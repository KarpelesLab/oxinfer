//! HunyuanWorld-1.0 equirectangular panoramas. The text adapter runs on FLUX.1 dev,
//! the other three on FLUX.1 Fill dev. In all four cases the output is a 2:1
//! longitude/latitude map with the horizon at the equator.

mod projection;
pub(super) mod tiles;

pub use projection::perspective;

use super::{Image, Inputs, Options, Pipeline, Progress, Timings};
use anyhow::{Result, bail};

/// Which HunyuanWorld-1.0 adapter the pipeline was loaded with.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    /// PanoDiT-Text, text to panorama.
    Text,
    /// PanoDiT-Image, a perspective photo to panorama.
    Image,
    /// PanoInpaint-Scene, complete a scene behind foreground objects.
    Scene,
    /// PanoInpaint-Sky, complete the sky behind the scene.
    Sky,
}

const DEFAULT_WIDTH: usize = 1920;
const DEFAULT_HEIGHT: usize = 960;

impl Mode {
    /// Generation settings from the PanoDiT and PanoInpaint demos. For a smaller
    /// panorama, set both dimensions, keeping the 2:1 aspect ratio.
    pub fn options(self) -> Options {
        let (guidance, true_cfg_scale, seed) = match self {
            Self::Text => (30., 1., 42),
            Self::Image => (30., 2., 42),
            Self::Scene => (30., 5., 25),
            Self::Sky => (20., 5., 25),
        };
        Options {
            width: Some(DEFAULT_WIDTH),
            height: Some(DEFAULT_HEIGHT),
            steps: Some(50),
            max_sequence_length: Some(512),
            guidance: Some(guidance),
            true_cfg_scale,
            seed,
            ..Default::default()
        }
    }
}

fn check_size(w: usize, h: usize) -> Result<()> {
    if h == 0 || !h.is_multiple_of(16) || h.checked_mul(2) != Some(w) {
        bail!("HunyuanWorld expects a 2:1 panorama with height a multiple of 16, got {w}x{h}");
    }
    // Cap runaway allocations before projecting the input or preparing transformer
    // activations. At 8192 x 4096, even an f32 image alone takes 384 MiB.
    if h > 4096 {
        bail!("panorama size {w}x{h} exceeds 8192x4096");
    }
    Ok(())
}

impl Mode {
    fn prompts(self, prompt: &str, o: &mut Options) -> String {
        match self {
            Self::Text => prompt.to_string(),
            Self::Image => {
                let mut neg = String::from("human, person, people, messy, low-quality, blur, noise, low-resolution");
                if let Some(more) = o.negative_prompt.as_ref().filter(|s| !s.is_empty()) {
                    neg.push_str(", ");
                    neg.push_str(more);
                }
                o.negative_prompt = Some(neg);
                format!("{prompt}, high-quality, high-resolution, sharp, clear, 8k")
            }
            Self::Scene => {
                o.negative_prompt.get_or_insert_with(|| {
                    "foreground object, people, chair, plant, tree, boulder, building, tower, blurry, low resolution, mosaic".into()
                });
                prompt.to_string()
            }
            Self::Sky => {
                o.negative_prompt.get_or_insert_with(|| {
                    "objects, text, blur, noise, low resolution, trees, grass, land, mountains, buildings, rivers, sea".into()
                });
                if prompt.is_empty() {
                    "sky-coverage, whole sky image, ultra-high definition stratosphere".into()
                } else {
                    prompt.to_string()
                }
            }
        }
    }
}

impl Pipeline {
    /// Generate a HunyuanWorld-1.0 panorama with the corresponding adapter loaded
    /// via [`super::LoadOptions::loras`]. Start with [`Mode::options`].
    ///
    /// * [`Mode::Text`] needs only the prompt and FLUX.1 dev.
    /// * [`Mode::Image`] takes a perspective photo in `inp.init`. Passing a mask as
    ///   well selects an already projected image (e.g. from [`perspective`]).
    /// * [`Mode::Scene`] and [`Mode::Sky`] take a panorama and a white-to-repaint
    ///   mask. An empty sky prompt selects the default sky description. For both
    ///   modes `negative_prompt` overrides the built-in negative prompt.
    ///
    /// All three image modes use FLUX.1 Fill dev at full strength. They produce
    /// a complete image, including the VAE reconstruction of the visible region.
    pub fn panorama(&self, mode: Mode, prompt: &str, inp: &Inputs, o: &Options, progress: Progress) -> Result<(Image, Timings)> {
        let cfg = &self.transformer.cfg;
        let (base, channels) = if mode == Mode::Text {
            ("FLUX.1 dev", 64)
        } else {
            ("FLUX.1 Fill dev", 384)
        };
        if self.is_chroma() || !self.has_guidance() || cfg.in_channels != channels || cfg.out_channels != 64 {
            bail!("HunyuanWorld {mode:?} needs {base} with distilled guidance, {channels} input and 64 output channels");
        }
        if self.vae.latent_channels != 16 || self.vae.factor != 8 || (mode != Mode::Text && self.vae.encoder.is_none()) {
            bail!("HunyuanWorld needs the 16-channel FLUX.1 VAE (8x downsampling), including its encoder for Fill");
        }
        if !inp.references.is_empty() || !inp.image_prompts.is_empty() || inp.control.is_some() {
            bail!("HunyuanWorld does not take Kontext, Redux or control inputs");
        }
        match mode {
            Mode::Text if inp.init.is_some() || inp.mask.is_some() => bail!("PanoDiT-Text takes only a prompt"),
            Mode::Image if inp.init.is_none() => bail!("PanoDiT-Image needs a reference image"),
            Mode::Scene | Mode::Sky if inp.init.is_none() || inp.mask.is_none() => bail!("PanoInpaint needs a panorama and a mask"),
            _ => {}
        }
        let mut o = o.clone();
        let defaults = mode.options();
        let (w, h) = (o.width.unwrap_or(DEFAULT_WIDTH), o.height.unwrap_or(DEFAULT_HEIGHT));
        check_size(w, h)?;
        o.width = Some(w);
        o.height = Some(h);
        o.steps = o.steps.or(defaults.steps);
        o.guidance = o.guidance.or(defaults.guidance);
        if o.strength.unwrap_or(1.) != 1. || o.steps == Some(0) {
            bail!("HunyuanWorld needs full strength and at least one step");
        }
        if !o.true_cfg_scale.is_finite() || o.guidance.is_some_and(|g| !g.is_finite()) {
            bail!("HunyuanWorld guidance and true CFG scale must be finite");
        }
        let projected;
        let inputs = if let (Mode::Image, Some(image), None) = (mode, inp.init, inp.mask) {
            projected = perspective(image, w, h, 80.)?;
            Inputs {
                init: Some(&projected.0),
                mask: Some(&projected.1),
                ..Default::default()
            }
        } else {
            *inp
        };
        let prompt = mode.prompts(prompt, &mut o);
        self.render_inner(&prompt, &inputs, &o, progress, Some(Seam::new(mode, w / 16)))
    }
}

/// PanoDiT and PanoInpaint repeat the first six latent columns on the right.
/// They get distinct rotary positions, and start with identical noise and
/// identical Fill conditioning. No shift is applied in the image demo.
#[derive(Clone, Copy)]
pub(super) struct Seam {
    columns: usize,
    extra: usize,
    pub(super) steps: usize,
}

impl Seam {
    fn new(mode: Mode, columns: usize) -> Self {
        Self {
            columns,
            extra: columns.min(3), // each token covers two latent columns
            steps: match mode {
                Mode::Text | Mode::Image => 4,
                Mode::Scene | Mode::Sky => 5,
            },
        }
    }

    pub(super) fn extend(self, t: &[f32], channels: usize) -> Vec<f32> {
        extend_rows(t, self.columns * channels, self.extra * channels)
    }

    /// Cross-fade into the *left* copy only. In a packed token the feature
    /// (channel, dy, dx) has dx in the low bit, so this needs no unpacking.
    pub(super) fn blend(self, x: &mut [f32]) {
        for row in x.chunks_exact_mut((self.columns + self.extra) * 64) {
            let (out, tail) = row.split_at_mut(self.columns * 64);
            for (i, (a, b)) in out.iter_mut().zip(tail).enumerate() {
                *a = mix(*b, *a, 2 * (i / 64) + i % 2, 2 * self.extra);
            }
        }
    }

    pub(super) fn finish(self, x: &mut Vec<f32>) {
        self.blend(x);
        crop_rows(x, (self.columns + self.extra) * 64, self.columns * 64);
    }
}

fn mix(prev: f32, next: f32, i: usize, overlap: usize) -> f32 {
    let t = i as f32 / overlap as f32;
    (1. - t) * prev + t * next
}

fn extend_rows(x: &[f32], width: usize, extra: usize) -> Vec<f32> {
    let mut y = Vec::with_capacity(x.len() / width * (width + extra));
    for row in x.chunks_exact(width) {
        y.extend_from_slice(row);
        y.extend_from_slice(&row[..extra]);
    }
    y
}

fn crop_rows(x: &mut Vec<f32>, width: usize, keep: usize) {
    let count = x.len() / width;
    for i in 1..count {
        x.copy_within(i * width..i * width + keep, i * keep);
    }
    x.truncate(count * keep);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::flux::vae;

    #[test]
    fn seam_matches_folding_the_unpacked_latents() {
        let (h, w, c) = (6, 12, 16);
        let s = Seam::new(Mode::Text, w / 2);
        let src: Vec<f32> = (0..h * w * c).map(|i| i as f32).collect();
        let mut tokens = s.extend(&vae::pack(&src, h, w, c), 4 * c);
        let mut expected = extend_rows(&src, w * c, 6 * c);
        assert_eq!(vae::unpack(&tokens, h, w + 6, c), expected);
        // After a pass the two copies can differ. Blend only the left one,
        // including both pixels of every packed channel, then drop the right.
        for row in expected.chunks_exact_mut((w + 6) * c) {
            for v in &mut row[w * c..] {
                *v += 60.;
            }
        }
        tokens = vae::pack(&expected, h, w + 6, c);
        s.finish(&mut tokens);
        assert_eq!(tokens.len(), src.len());
        for (i, actual) in vae::unpack(&tokens, h, w, c).into_iter().enumerate() {
            let dx = i / c % w;
            let expected = src[i] + 10. * 6usize.saturating_sub(dx) as f32;
            assert!((actual - expected).abs() < 2e-4, "{i}: {actual} vs {expected}");
        }
    }

    #[test]
    fn fill_extension_includes_all_mask_channels() {
        let s = Seam::new(Mode::Image, 4);
        let src: Vec<f32> = (0..2 * 4 * 320).map(|i| i as f32).collect();
        let ext = s.extend(&src, 320);
        assert_eq!(ext.len(), 2 * 7 * 320);
        for (old, new) in src.chunks_exact(s.columns * 320).zip(ext.chunks_exact((s.columns + s.extra) * 320)) {
            assert_eq!(&new[..4 * 320], old);
            assert_eq!(&new[4 * 320..], &old[..3 * 320]);
        }
    }

    #[test]
    fn tiny_panorama_modes() -> Result<()> {
        use crate::flux::{LoadOptions, tiny};
        use crate::sd3::tiny as s3;
        use crate::video::RgbImage;
        let dir = crate::testdir::TestDir::new("flux-world-tiny");
        tiny::write_pipeline(&dir, false)?;
        let opts = LoadOptions {
            device: crate::platform::DevicePref::Cpu,
            ..Default::default()
        };
        let preview = |mode: Mode| Options {
            width: Some(64),
            height: Some(32),
            max_sequence_length: Some(16),
            steps: Some(2),
            ..mode.options()
        };
        crate::gpu::on_cpu(|| {
            let text = Pipeline::load(dir.to_str().unwrap(), &opts)?;
            let (image, tm) = text.panorama(Mode::Text, "a lake", &Inputs::default(), &preview(Mode::Text), &mut |_, _| true)?;
            assert_eq!((image.width, image.height, image.rgb.len()), (64, 32, 64 * 32 * 3));
            assert!(image.rgb.iter().any(|&v| v != image.rgb[0]));
            assert_eq!((tm.tokens, tm.transformer_calls), (16 + 2 * (4 + 3), 2));
            let rgb = image.into_rgb();
            let photo = Inputs {
                init: Some(&rgb),
                ..Default::default()
            };
            assert!(
                text.panorama(Mode::Image, "", &photo, &preview(Mode::Image), &mut |_, _| true)
                    .is_err()
            );

            let fill_dir = dir.join("fill");
            tiny::write_transformer_sized(&fill_dir, false, 384, 64, s3::JOINT, s3::CLIP_L)?;
            let lo = LoadOptions {
                transformer: Some(fill_dir.to_string_lossy().into_owned()),
                ..opts
            };
            let fill = Pipeline::load(dir.to_str().unwrap(), &lo)?;
            assert!(fill.panorama(Mode::Sky, "", &photo, &preview(Mode::Sky), &mut |_, _| true).is_err());
            let mask = RgbImage {
                width: 64,
                height: 32,
                data: (0..64 * 32 * 3).map(|i| if i < 64 * 16 * 3 { 255 } else { 0 }).collect(),
            };
            let masked = Inputs {
                mask: Some(&mask),
                ..photo
            };
            let mut results = Vec::new();
            for mode in [Mode::Image, Mode::Scene, Mode::Sky] {
                let inp = if mode == Mode::Image { &photo } else { &masked };
                let mut calls = Vec::new();
                let (img, tm) = fill.panorama(mode, "", inp, &preview(mode), &mut |a, b| {
                    calls.push((a, b));
                    true
                })?;
                assert_eq!((img.width, img.height, img.rgb.len()), (64, 32, 64 * 32 * 3));
                assert_eq!((tm.tokens, tm.transformer_calls), (16 + 2 * (4 + 3), 4));
                assert_eq!(calls, [(1, 2), (2, 2)]);
                assert!(img.rgb.iter().any(|&v| v != img.rgb[0]));
                results.push(img.rgb);
            }
            assert_ne!(results[0], results[1]);
            assert_ne!(results[1], results[2]);
            // A standard Fill run uses the same encoder and mask packing, without the extra columns.
            let (_, tm) = fill.render("", &masked, &preview(Mode::Scene), &mut |_, _| true)?;
            assert_eq!((tm.tokens, tm.transformer_calls), (16 + 2 * 4, 2));
            Ok(())
        })
    }
}
