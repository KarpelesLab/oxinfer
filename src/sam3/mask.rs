//! Prompt-conditioned pixel decoder and instance masks.

use super::detector::Predictions;
use super::ops::{Activation, Attention, Mlp, Weights, dim, sigmoid};
use super::vision::Vision;
use crate::kernels::{add_inplace, for_chunks};
use crate::sd::ops::{Conv, GroupNorm, LayerNorm, matmul_f32};
use anyhow::{Result, ensure};
use serde_json::Value;

pub(super) struct Masks {
    norm: LayerNorm,
    cross: Attention,
    stages: [(Conv, GroupNorm); 2],
    projection: Conv,
    embed: Mlp,
}

impl Masks {
    pub fn load(t: &Weights, cfg: &Value, d: usize) -> Result<Self> {
        let heads = dim(cfg, "num_attention_heads", 8, 128)?;
        ensure!(
            dim(cfg, "hidden_size", 256, 1024)? == d && d.is_multiple_of(heads),
            "invalid SAM3 mask decoder width"
        );
        ensure!(
            dim(cfg, "num_upsampling_stages", 3, 128)? >= 2,
            "SAM3 requires two pixel decoder stages"
        );
        // The backbone supplies three spatial resolutions. The coarsest
        // is replaced by DETR output, leaving two skip connections.
        let stage = |i| -> Result<_> {
            let p = "mask_decoder.pixel_decoder";
            let conv = t.conv(&format!("{p}.conv_layers.{i}"), d, d, 3, true)?;
            let name = format!("{p}.norms.{i}");
            let w = t.tensor(&format!("{name}.weight"), &[d])?;
            let norm = GroupNorm::from_parts(&name, w, t.bias(&name, d)?, 8, 1e-5)?;
            Ok((conv, norm))
        };
        Ok(Self {
            norm: t.norm("mask_decoder.prompt_cross_attn_norm", d, 1e-5)?,
            cross: Attention::load(t, "mask_decoder.prompt_cross_attn", d, heads, false)?,
            stages: [stage(0)?, stage(1)?],
            projection: t.conv("mask_decoder.instance_projection", d, d, 1, true)?,
            embed: Mlp::head(t, "mask_decoder.mask_embedder.layers", &[d, d, d, d])?,
        })
    }

    /// Returns one square of logits per selected query, in score order.
    pub fn forward(
        &self,
        vision: &Vision,
        backbone: &[f32],
        text: &[f32],
        pred: &Predictions,
        selected: &[(usize, f32)],
        tick: &mut dyn FnMut() -> Result<()>,
    ) -> Result<Vec<f32>> {
        let d = self.norm.width();
        let mut side = vision.grid;
        let q = self.norm.forward(&pred.image, side * side);
        let mut x = self.cross.forward(&q, text, text);
        add_inplace(&mut x, &pred.image);
        for (i, (conv, norm)) in self.stages.iter().enumerate() {
            let mut skip = vision.level(backbone, i + 1);
            // Nearest-neighbour expansion straight into the skip connection.
            for_chunks(&mut skip, side * 2 * d, true, |y, line| {
                for (col, pixel) in line.chunks_exact_mut(d).enumerate() {
                    let source = (y / 2 * side + col / 2) * d;
                    for (a, &b) in pixel.iter_mut().zip(&x[source..][..d]) {
                        *a += b;
                    }
                }
            });
            side *= 2;
            x = conv.forward(&skip, side, side, 1).0;
            norm.apply(&mut x, side * side, false);
            Activation::Relu.apply(&mut x);
            tick()?;
        }
        let pixels = self.projection.forward(&x, side, side, 1).0;
        let mut queries = Vec::with_capacity(selected.len() * d);
        for &(i, _) in selected {
            queries.extend_from_slice(&pred.queries[i * d..][..d]);
        }
        Ok(matmul_f32(&pixels, side * side, d, &self.embed.forward(&queries), selected.len()))
    }
}

pub(super) fn resize(logits: &[f32], side: usize, width: usize, height: usize, threshold: f32) -> Vec<u8> {
    // Interpolate probabilities, then threshold at the original image size.
    let probabilities: Vec<_> = logits.iter().copied().map(sigmoid).collect();
    crate::omnigen2::resize_bilinear(&probabilities, side, side, 1, width, height)
        .into_iter()
        .map(|p| if p > threshold { 255 } else { 0 })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mask_resizes_probabilities_before_thresholding() {
        // sigmoid(-2) and sigmoid(10) average to about 0.56.
        let logits = [-2.0, 10.0, -2.0, 10.0];
        assert_eq!(resize(&logits, 2, 3, 1, 0.6), [0, 0, 255]);
        assert_eq!(resize(&[0.0], 1, 2, 2, 0.5), [0; 4]);
    }
}
