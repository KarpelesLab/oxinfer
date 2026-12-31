//! SAM3 still-image instance segmentation with a text prompt.
//!
//! [`Sam3::load`] reads a local Transformers SAM3 checkpoint, including the
//! detector inside a SAM3 video checkpoint. Only the text-conditioned
//! still-image path runs. All projections and attention use the CPU kernels.

mod detector;
mod mask;
mod ops;
mod output;
pub use output::union_png;
mod text;
mod vision;

use anyhow::{Context, Result, bail, ensure};
use detector::Detector;
use mask::Masks;
use ops::{Weights, dim};
use serde_json::Value;
use std::path::Path;
use text::Text;
use vision::Vision;

/// Instance and mask probabilities are compared strictly against their thresholds.
#[derive(Debug, Clone, Copy)]
pub struct Sam3Options {
    pub threshold: f32,
    pub mask_threshold: f32,
    pub max_masks: usize,
}

impl Default for Sam3Options {
    fn default() -> Self {
        Self {
            threshold: 0.5,
            mask_threshold: 0.5,
            max_masks: 100,
        }
    }
}

/// One detection in the original image's coordinate system.
#[derive(Debug, Clone)]
pub struct Instance {
    /// Confidence including the prompt's presence probability.
    pub score: f32,
    /// `[left, top, right, bottom]` in pixels, as predicted before clipping.
    pub bbox: [f32; 4],
    /// One byte per pixel in row-major order, 255 inside and 0 outside.
    pub mask: Vec<u8>,
}

fn config(dir: &Path) -> Result<Value> {
    let mut cfg: Value = serde_json::from_slice(&crate::fsx::read(&dir.join("config.json"))?).context("SAM3 config.json")?;
    match cfg["model_type"].as_str() {
        Some("sam3") => Ok(cfg),
        Some("sam3_video") => Ok(cfg["detector_config"].take()),
        _ => bail!("expected a SAM3 or SAM3 video detector checkpoint in {}", dir.display()),
    }
}

/// Whether the local Transformers configuration identifies a SAM3 detector.
pub fn is_model(dir: &Path) -> bool {
    config(dir).is_ok()
}

/// An owned SAM3 detector. The image and prompt activations are local to each call.
pub struct Sam3 {
    text: Text,
    vision: Vision,
    detector: Detector,
    masks: Masks,
}

impl std::fmt::Debug for Sam3 {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Sam3")
            .field("image_size", &self.vision.size)
            .field("vision_layers", &self.vision.blocks.len())
            .field("text_layers", &self.text.blocks.len())
            .finish_non_exhaustive()
    }
}

impl Sam3 {
    /// Load config, tokenizer and float safetensors, validating the required
    /// weight shapes before accepting an inference request.
    pub fn load(dir: &Path) -> Result<Self> {
        let cfg = config(dir)?;
        let d = dim(&cfg["vision_config"], "fpn_hidden_size", 256, 1024)?;
        ensure!(d.is_multiple_of(8), "SAM3 pyramid width must split into eight groups");
        let weights = Weights::open(dir)?;
        let text = Text::load(&weights, dir, &cfg["text_config"], d)?;
        let vision = Vision::load(&weights, &cfg["vision_config"], d)?;
        let detector = Detector::load(&weights, &cfg, d, vision.grid)?;
        let masks = Masks::load(&weights, &cfg["mask_decoder_config"], d)?;
        Ok(Self {
            text,
            vision,
            detector,
            masks,
        })
    }

    /// Segment tightly packed RGB8 pixels, returning instances in descending score order.
    pub fn segment(&self, rgb: &[u8], width: usize, height: usize, text: &str, options: &Sam3Options) -> Result<Vec<Instance>> {
        self.segment_with(rgb, width, height, text, options, |_, _| Ok(()))
    }

    /// Like [`Self::segment`], reporting (completed steps, total steps) at
    /// the start, after each transformer block and at mask processing stages.
    /// Returning an error from the callback cancels the operation.
    pub fn segment_with(
        &self,
        rgb: &[u8],
        width: usize,
        height: usize,
        text: &str,
        options: &Sam3Options,
        mut progress: impl FnMut(usize, usize) -> Result<()>,
    ) -> Result<Vec<Instance>> {
        check_input(rgb, width, height, options)?;
        let ids = self.text.ids(text)?;
        // Two detection steps outside the transformer layers, two mask
        // upsampling stages, then the final resize to original coordinates.
        let total = self.text.blocks.len() + self.vision.blocks.len() + self.detector.steps() + 5;
        progress(0, total)?;
        let mut done = 0;
        let mut tick = || {
            done += 1;
            progress(done, total)
        };
        let instances = crate::gpu::on_cpu(|| -> Result<_> {
            if options.max_masks == 0 {
                return Ok(Vec::new());
            }
            let text = self.text.forward(&ids, &mut tick)?;
            let pixels = self.vision.pixels(rgb, width, height);
            let backbone = self.vision.backbone(&pixels, &mut tick)?;
            let coarse = self.vision.level(&backbone, 0);
            tick()?;
            let pred = self.detector.forward(coarse, &text, &mut tick)?;
            let selected = pred.select(options.threshold, options.max_masks);
            tick()?;
            if selected.is_empty() {
                return Ok(Vec::new());
            }
            let logits = self.masks.forward(&self.vision, &backbone, &text, &pred, &selected, &mut tick)?;
            let side = self.vision.grid * 4;
            let resizer = mask::Resizer::new(side, width, height);
            let mut result = Vec::with_capacity(selected.len());
            for ((i, score), mask) in selected.into_iter().zip(logits.chunks_exact(side * side)) {
                let [x0, y0, x1, y1] = pred.boxes[i];
                result.push(Instance {
                    score,
                    bbox: [x0 * width as f32, y0 * height as f32, x1 * width as f32, y1 * height as f32],
                    mask: resizer.apply(mask, options.mask_threshold),
                });
            }
            Ok(result)
        })?;
        progress(total, total)?;
        Ok(instances)
    }
}

fn check_input(rgb: &[u8], width: usize, height: usize, options: &Sam3Options) -> Result<()> {
    let bytes = width.checked_mul(height).and_then(|n| n.checked_mul(3));
    ensure!(
        !rgb.is_empty() && bytes == Some(rgb.len()),
        "SAM3 expected tightly packed RGB8 pixels for {width}x{height}"
    );
    ensure!((0.0..=1.0).contains(&options.threshold), "SAM3 threshold must be in [0, 1]");
    ensure!(
        (0.0..=1.0).contains(&options.mask_threshold),
        "SAM3 mask threshold must be in [0, 1]"
    );
    Ok(())
}

#[cfg(test)]
mod tests;
