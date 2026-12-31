//! Prompt-conditioned pixel decoder and instance masks.

use super::detector::Predictions;
use super::ops::{Activation, Attention, Mlp, Weights, dim, sigmoid};
use super::vision::Vision;
use crate::kernels::{add_inplace, for_chunks};
use crate::sd::ops::{Conv, GroupNorm, LayerNorm, matmul_f32, par_chunks};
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

/// Output pixel centers in the mask grid, shared across all instances.
/// Interpolate probabilities and threshold straight into the byte mask,
/// avoiding a full-resolution float image for each instance.
pub(super) struct Resizer {
    side: usize,
    x: Vec<(usize, usize, f32)>,
    y: Vec<(usize, usize, f32)>,
}

impl Resizer {
    pub fn new(side: usize, width: usize, height: usize) -> Self {
        let axis = |len: usize| {
            let scale = side as f32 / len as f32;
            (0..len)
                .map(|i| {
                    let coordinate = ((i as f32 + 0.5) * scale - 0.5).max(0.0);
                    let left = (coordinate as usize).min(side - 1);
                    (left, (left + 1).min(side - 1), coordinate - left as f32)
                })
                .collect()
        };
        Self {
            side,
            x: axis(width),
            y: axis(height),
        }
    }

    pub fn apply(&self, logits: &[f32], threshold: f32) -> Vec<u8> {
        let mut probabilities = logits.to_vec();
        for_chunks(&mut probabilities, 4096, logits.len() >= 8192, |_, chunk| {
            chunk.iter_mut().for_each(|v| *v = sigmoid(*v));
        });
        let width = self.x.len();
        let mut mask = vec![0; width * self.y.len()];
        let rows = (4096 / width).max(1);
        par_chunks(&mut mask, rows * width, &|i, chunk| {
            for (row, &(a, b, fy)) in chunk.chunks_exact_mut(width).zip(&self.y[i * rows..]) {
                let top = &probabilities[a * self.side..][..self.side];
                let bot = &probabilities[b * self.side..][..self.side];
                for (out, &(l, r, fx)) in row.iter_mut().zip(&self.x) {
                    let u = top[l] * (1.0 - fx) + top[r] * fx;
                    let v = bot[l] * (1.0 - fx) + bot[r] * fx;
                    *out = if u * (1.0 - fy) + v * fy > threshold { 255 } else { 0 };
                }
            }
        });
        mask
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mask_resizes_probabilities_before_thresholding() {
        // sigmoid(-2) and sigmoid(10) average to about 0.56.
        let logits = [-2.0, 10.0, -2.0, 10.0];
        assert_eq!(Resizer::new(2, 3, 1).apply(&logits, 0.6), [0, 0, 255]);
        assert_eq!(Resizer::new(1, 2, 2).apply(&[0.0], 0.5), [0; 4]);
    }

    #[test]
    fn fused_mask_matches_bilinear_float_output() {
        let side = 96;
        let logits: Vec<_> = (0..side * side).map(|i| ((i % 113) as f32 - 53.0) / 9.0).collect();
        let probabilities: Vec<_> = logits.iter().copied().map(sigmoid).collect();
        for (w, h) in [(1, 1), (7, 3), (257, 83), (160, 113)] {
            let reference = crate::omnigen2::resize_bilinear(&probabilities, side, side, 1, w, h);
            let expected: Vec<_> = reference.into_iter().map(|p| if p > 0.4 { 255 } else { 0 }).collect();
            assert_eq!(Resizer::new(side, w, h).apply(&logits, 0.4), expected);
        }
    }
}
