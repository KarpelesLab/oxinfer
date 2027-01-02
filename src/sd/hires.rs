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
