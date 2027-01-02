//! Two-pass SD 1.x generation. The second pass is an ordinary img2img edit
//! of the decoded and resized first image, with a fresh RNG and solver.

use super::{EditInput, Image, Params, Pipeline, RgbImage, Sampler, Timings};
use crate::clock::Instant;
use anyhow::{Result, ensure};
use std::sync::atomic::Ordering::Relaxed;

/// Optional refinement after text-to-image. Start with [`HiresFix::default`]
/// and adjust the scale, schedule length or fraction of that schedule to run.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct HiresFix {
    /// Multiplier for both sides. Each rounds to the nearest legal UNet size.
    pub scale: f64,
    /// Full length of the second pass's noise schedule.
    pub steps: usize,
    /// Fraction of the schedule to run, from the low-noise end.
    pub strength: f32,
}

impl Default for HiresFix {
    fn default() -> Self {
        Self {
            scale: 1.5,
            steps: 36,
            strength: 0.5,
        }
    }
}

impl HiresFix {
    /// An explicit setting implies the second pass unless explicitly disabled,
    /// in which case conflicting options are an error.
    pub fn resolve(enabled: Option<bool>, scale: Option<f64>, steps: Option<usize>, strength: Option<f32>) -> Result<Option<Self>> {
        let customized = scale.is_some() || steps.is_some() || strength.is_some();
        ensure!(
            enabled != Some(false) || !customized,
            "hires_fix=false conflicts with hires_scale, hires_steps or hires_strength"
        );
        if !enabled.unwrap_or(customized) {
            return Ok(None);
        }
        let defaults = Self::default();
        let cfg = Self {
            scale: scale.unwrap_or(defaults.scale),
            steps: steps.unwrap_or(defaults.steps),
            strength: strength.unwrap_or(defaults.strength),
        };
        cfg.check()?;
        Ok(Some(cfg))
    }

    fn check(self) -> Result<()> {
        ensure!(self.scale > 1. && self.scale <= 4., "hires_scale must be in (1, 4]");
        ensure!((1..=200).contains(&self.steps), "hires_steps must be in 1..=200");
        ensure!(self.strength > 0. && self.strength <= 1., "hires_strength must be in (0, 1]");
        ensure!(
            self.denoise_steps() > 0,
            "hires_strength leaves no denoising steps at hires_steps={}",
            self.steps
        );
        Ok(())
    }

    /// Number of denoising steps actually run in the refinement pass.
    pub fn denoise_steps(self) -> usize {
        edit_steps(self.steps, self.strength)
    }
}

// Same rounding for ordinary edits and the high-resolution pass.
pub(super) fn edit_steps(steps: usize, strength: f32) -> usize {
    ((steps as f64 * strength as f64 + 1e-4).floor() as usize).min(steps)
}

impl Pipeline {
    /// Required multiple of each output dimension.
    pub fn size_multiple(&self) -> usize {
        8 * self.unet.down_factor()
    }

    /// Whether this model can perform both text-to-image and SD 1.x refinement.
    pub fn hires_supported(&self) -> bool {
        self.clip_skip_max().is_some() && !self.needs_image()
    }

    /// Validate the second pass before spending time on the first. Returns
    /// the final dimensions (width, height), or None for a single pass.
    pub fn hires_size(&self, p: &Params) -> Result<Option<(usize, usize)>> {
        let Some(h) = p.hires_fix else { return Ok(None) };
        ensure!(self.hires_supported(), "hires_fix requires an SD 1.x text-to-image model");
        h.check()?;
        if p.sampler == Sampler::Lcm {
            ensure!(
                h.steps <= self.schedule.lcm_steps(),
                "hires_steps exceeds the LCM maximum of {}",
                self.schedule.lcm_steps()
            );
        }
        let m = self.size_multiple();
        let side = |v: usize| -> Result<usize> {
            ensure!(
                (64..=4096).contains(&v) && v.is_multiple_of(m),
                "base size must be 64..=4096 and a multiple of {m}"
            );
            let scaled = (v as f64 * h.scale / m as f64).round() as usize * m;
            ensure!(scaled <= 4096, "hires_scale exceeds the maximum output side of 4096 pixels");
            Ok(scaled)
        };
        let size = (side(p.width)?, side(p.height)?);
        ensure!(
            size != (p.width, p.height),
            "hires_scale leaves the size unchanged after rounding to multiples of {m}"
        );
        Ok(Some(size))
    }

    pub(super) fn generate_hires(
        &self,
        p: &Params,
        h: HiresFix,
        count: usize,
        progress: &mut dyn FnMut(usize, usize, usize) -> bool,
    ) -> Result<Vec<(Image, Timings)>> {
        let (width, height) = self.hires_size(p)?.unwrap();
        let steps = p.steps.max(1);
        let total = steps
            .checked_add(h.denoise_steps())
            .ok_or_else(|| anyhow::anyhow!("too many steps"))?;
        let t = Instant::now();
        // Size-independent for SD 1.x. Reuse both branches across passes and seeds.
        let conditions = self.conditions(p, p.guidance > 1., p.width, p.height)?;
        let text = t.elapsed().as_secs_f64();
        let t = Instant::now();
        self.encoder()?;
        let load = t.elapsed().as_secs_f64();
        let mut base = p.clone();
        base.hires_fix = None;
        let mut refine = base.clone();
        refine.width = width;
        refine.height = height;
        refine.steps = h.steps;
        let mut results = Vec::new();
        for index in 0..count {
            base.seed = p.seed.wrapping_add(index as u64);
            refine.seed = base.seed;
            let (img, mut tm) = self
                .generate_pass(&base, None, 1, Some(&conditions), &mut |_, k, _| progress(index, k, total))?
                .pop()
                .unwrap();
            ensure!(!self.cancel.load(Relaxed), "cancelled");
            let t = Instant::now();
            // Resample the whole frame even if rounding changed the aspect ratio slightly.
            let data = crate::resample::resize_bicubic_rgb8(&img.rgb, img.width, img.height, width, height);
            drop(img);
            let input = EditInput::new(RgbImage { width, height, data }).with_strength(h.strength);
            tm.encode += t.elapsed().as_secs_f64();
            ensure!(!self.cancel.load(Relaxed), "cancelled");
            let (output, final_tm) = self
                .generate_pass(&refine, Some(&input), 1, Some(&conditions), &mut |_, k, _| {
                    progress(index, steps + k, total)
                })?
                .pop()
                .unwrap();
            if index == 0 {
                tm.text = text;
                tm.encode += load;
            }
            tm.encode += final_tm.encode;
            tm.denoise += final_tm.denoise;
            tm.decode += final_tm.decode;
            tm.unet_calls += final_tm.unet_calls;
            results.push((output, tm));
        }
        Ok(results)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sd::{compel::PromptSyntax, lora::LoraSpec, tiny};
    use crate::testdir::TestDir;

    #[test]
    fn settings_and_schedules() {
        assert_eq!(HiresFix::resolve(None, None, None, None).unwrap(), None);
        let h = HiresFix::resolve(Some(true), None, None, None).unwrap().unwrap();
        assert_eq!((h.scale, h.steps, h.strength, h.denoise_steps()), (1.5, 36, 0.5, 18));
        assert!(HiresFix::resolve(Some(false), Some(2.), None, None).is_err());
        assert!(HiresFix::resolve(None, None, Some(1), Some(0.5)).is_err());
        assert!(HiresFix::resolve(None, None, Some(201), None).is_err());
        for scale in [1., 4.1, f64::NAN, f64::INFINITY] {
            assert!(HiresFix::resolve(None, Some(scale), None, None).is_err());
        }
        for strength in [0., 1.01, f32::NAN, f32::INFINITY] {
            assert!(HiresFix::resolve(None, None, None, Some(strength)).is_err());
        }
    }

    #[test]
    fn hires_batch_matches_manual_upscale_and_edit_with_lora_and_clip_skip() -> Result<()> {
        crate::gpu::on_cpu(|| {
            let dir = TestDir::new("sd-hires");
            tiny::write_pipeline(&dir)?;
            tiny::write_deep_clip(&dir)?;
            let path = dir.join("ink.safetensors");
            tiny::write_lora(&path)?;
            let pipe = Pipeline::load_with_loras(&dir, &[LoraSpec::new(path, 0.75)], &mut |_| {})?;
            let mut p = pipe.params("a (cat)1.2");
            p.negative = "(dog)0.7".into();
            p.prompt_syntax = PromptSyntax::Compel;
            p.clip_skip = 2;
            p.seed = u64::MAX;
            p.steps = 3;
            p.width = 80;
            p.height = 64;
            p.guidance = 3.5;
            p.sampler = Sampler::Dpmpp2mSdeKarras;
            p.hires_fix = HiresFix::resolve(None, Some(1.5), Some(5), Some(0.4))?;
            assert_eq!(pipe.hires_size(&p)?, Some((128, 96)));
            let mut progress = Vec::new();
            let batch = pipe.generate_batch(&p, None, 2, &mut |i, k, n| {
                progress.push((i, k, n));
                true
            })?;
            let expected = (0..2).flat_map(|i| (1..=5).map(move |k| (i, k, 5))).collect::<Vec<_>>();
            assert_eq!(progress, expected);
            assert_eq!(batch.len(), 2);
            assert!(batch[0].0.rgb != batch[1].0.rgb);
            assert_eq!(batch[1].1.text, 0.);
            for (i, (img, timing)) in batch.into_iter().enumerate() {
                assert_eq!((img.width, img.height, timing.unet_calls), (128, 96, 10));
                let mut manual = p.clone();
                manual.seed = p.seed.wrapping_add(i as u64);
                manual.hires_fix = None;
                let (base, _) = pipe.generate(&manual, &mut |_, _| {})?;
                let up = RgbImage {
                    width: 128,
                    height: 96,
                    data: crate::resample::resize_bicubic_rgb8(&base.rgb, 80, 64, 128, 96),
                };
                manual.steps = 5;
                manual.width = 128;
                manual.height = 96;
                let (reference, _) = pipe.img2img(&manual, &up, 0.4, &mut |_, _| {})?;
                assert!(img.rgb == reference.rgb, "seed {}", manual.seed);
            }
            Ok(())
        })
    }

    #[test]
    fn hires_validation_cancellation_and_midpoints() -> Result<()> {
        crate::gpu::on_cpu(|| {
            let dir = TestDir::new("sd-hires-cancel");
            tiny::write_pipeline(&dir)?;
            let pipe = Pipeline::load(&dir)?;
            let mut p = pipe.params("forest");
            p.hires_fix = HiresFix::resolve(None, Some(1.01), None, None)?;
            assert!(pipe.hires_size(&p).is_err());
            p.hires_fix = HiresFix::resolve(None, None, Some(4), None)?;
            p.width = 4096;
            assert!(pipe.hires_size(&p).is_err());
            p.width = 64;
            p.steps = 2;
            p.sampler = Sampler::Kdpm2;
            p.guidance = 1.;
            let cancel = pipe.cancel_flag();
            let stopped = pipe.generate(&p, &mut |k, n| {
                assert!(k <= 2);
                assert_eq!(n, 4);
                if k == 2 {
                    cancel.store(true, Relaxed);
                }
            });
            assert!(stopped.err().unwrap().to_string().contains("cancelled"));
            let interrupted = pipe.generate_batch(&p, None, 2, &mut |i, k, _| i == 0 && k < 3);
            assert!(interrupted.err().unwrap().to_string().contains("cancelled"));
            let (img, timing) = pipe.generate(&p, &mut |_, _| {})?;
            assert_eq!(timing.unet_calls, 6);
            let e = EditInput::new(RgbImage {
                width: img.width,
                height: img.height,
                data: img.rgb,
            });
            assert!(pipe.generate_from(&p, &e, &mut |_, _| {}).is_err());
            tiny::write_xl_pipeline(&dir)?;
            let xl = Pipeline::load(&dir)?;
            assert!(xl.hires_size(&p).is_err());
            Ok(())
        })
    }
}
