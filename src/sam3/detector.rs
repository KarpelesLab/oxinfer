//! Prompt-conditioned DETR. The encoder mixes text into the image grid.
//! Each decoder layer predicts a delta in logit space to refine its boxes.

use super::ops::{Attention, Mlp, Stack, Weights, add, dim, sigmoid};
use crate::kernels::{add_inplace, dot, dots, for_chunks, softmax_inplace, weighted_values};
use crate::sd::ops::{LayerNorm, Linear};
use anyhow::{Result, ensure};
use serde_json::Value;
use std::f32::consts::TAU;

// These LayerNorms use torch's default even when a DETR config lists 1e-6.
const EPS: f32 = 1e-5;

struct EncoderLayer {
    norm1: LayerNorm,
    norm2: LayerNorm,
    norm3: LayerNorm,
    image: Attention,
    cross: Attention,
    mlp: Mlp,
}

impl EncoderLayer {
    fn load(t: &Weights, s: Stack, i: usize) -> Result<Self> {
        let p = format!("detr_encoder.layers.{i}");
        Ok(Self {
            norm1: t.norm(&format!("{p}.layer_norm1"), s.width, EPS)?,
            norm2: t.norm(&format!("{p}.layer_norm2"), s.width, EPS)?,
            norm3: t.norm(&format!("{p}.layer_norm3"), s.width, EPS)?,
            image: Attention::load(t, &format!("{p}.self_attn"), s.width, s.heads, false)?,
            cross: Attention::load(t, &format!("{p}.cross_attn"), s.width, s.heads, false)?,
            mlp: Mlp::ffn(t, &format!("{p}.mlp"), s)?,
        })
    }

    fn forward(&self, image: &mut [f32], pos: &[f32], text: &[f32]) {
        let rows = image.len() / self.image.width;
        let value = self.norm1.forward(image, rows);
        let qk = add(&value, pos);
        add_inplace(image, &self.image.forward(&qk, &qk, &value));
        let q = self.norm2.forward(image, rows);
        add_inplace(image, &self.cross.forward(&q, text, text));
        let x = self.norm3.forward(image, rows);
        add_inplace(image, &self.mlp.forward(&x));
    }
}

/// Concatenate d/2 sine and cosine features for each normalized coordinate.
fn sine(coords: impl Iterator<Item = f32>, d: usize) -> Vec<f32> {
    let freq: Vec<_> = (0..d / 4).map(|i| 10000f32.powf((4 * i) as f32 / d as f32)).collect();
    let mut out = Vec::with_capacity(coords.size_hint().0 * (d / 2));
    for v in coords {
        for f in &freq {
            let (s, c) = (v * TAU / f).sin_cos();
            out.extend([s, c]);
        }
    }
    out
}

fn xyxy([x, y, w, h]: [f32; 4]) -> [f32; 4] {
    [x - w * 0.5, y - h * 0.5, x + w * 0.5, y + h * 0.5]
}

fn refine(value: f32, delta: f32) -> f32 {
    let logit = (value.max(0.001) / (1.0 - value).max(0.001)).ln();
    sigmoid(logit + delta)
}

/// Relative position bias factorizes into x and y offsets from the four
/// box edges. Keep two [queries, side, heads] arrays instead of expanding
/// them across all image positions.
struct Bias {
    x: Vec<f32>,
    y: Vec<f32>,
    side: usize,
}

impl Bias {
    fn new(boxes: &[[f32; 4]], side: usize, x: &Mlp, y: &Mlp) -> Self {
        let axis = |axis: usize, head: &Mlp| {
            let mut offsets = Vec::with_capacity(boxes.len() * side * 2);
            for &b in boxes {
                let edges = xyxy(b);
                for i in 0..side {
                    let point = i as f32 / side as f32;
                    for edge in [edges[axis], edges[axis + 2]] {
                        let v = 8.0 * (point - edge);
                        offsets.push(v.signum() * (v.abs() + 1.0).log2() / 3.0);
                    }
                }
            }
            head.forward(&offsets)
        };
        Self {
            x: axis(0, x),
            y: axis(1, y),
            side,
        }
    }

    fn attention(&self, attn: &Attention, query: &[f32], key: &[f32], value: &[f32]) -> Vec<f32> {
        let [q, k, v] = attn.project(query, key, value);
        let (d, heads, side) = (attn.width, attn.heads, self.side);
        let dh = d / heads;
        let scale = 1.0 / (dh as f32).sqrt();
        let mut output = vec![0.0; q.len()];
        for_chunks(&mut output, dh, true, |i, head| {
            let (row, h) = (i / heads, i % heads);
            let mut logits = vec![0.0; side * side];
            dots(&q[i * dh..][..dh], &k[h * dh..], d, &mut logits);
            if row == 0 {
                // The leading query is the presence token and has no box.
                logits.iter_mut().for_each(|v| *v *= scale);
            } else {
                let base = (row - 1) * side * heads + h;
                for (y, line) in logits.chunks_exact_mut(side).enumerate() {
                    let by = self.y[base + y * heads];
                    for (x, v) in line.iter_mut().enumerate() {
                        *v = *v * scale + (by + self.x[base + x * heads]);
                    }
                }
            }
            softmax_inplace(&mut logits);
            weighted_values(&logits, &v[h * dh..], d, dh, head);
        });
        attn.finish(&output)
    }
}

struct DecoderLayer {
    queries: Attention,
    query_norm: LayerNorm,
    text: Attention,
    text_norm: LayerNorm,
    image: Attention,
    image_norm: LayerNorm,
    mlp: Mlp,
    mlp_norm: LayerNorm,
}

impl DecoderLayer {
    fn load(t: &Weights, s: Stack, i: usize) -> Result<Self> {
        let p = format!("detr_decoder.layers.{i}");
        let attn = |key| Attention::load(t, &format!("{p}.{key}"), s.width, s.heads, false);
        let norm = |key| t.norm(&format!("{p}.{key}_layer_norm"), s.width, EPS);
        Ok(Self {
            queries: attn("self_attn")?,
            query_norm: norm("self_attn")?,
            text: attn("text_cross_attn")?,
            text_norm: norm("text_cross_attn")?,
            image: attn("vision_cross_attn")?,
            image_norm: norm("vision_cross_attn")?,
            mlp: Mlp::ffn(t, &format!("{p}.mlp"), s)?,
            mlp_norm: norm("mlp")?,
        })
    }

    fn forward(&self, x: &mut Vec<f32>, pos: &[f32], text: &[f32], image: &[f32], keys: &[f32], bias: &Bias) {
        // The decoder uses post-norm and adds the same query positions before
        // each of its three attention projections.
        let rows = x.len() / self.queries.width;
        let residual = |x: &mut Vec<f32>, delta: Vec<f32>, norm: &LayerNorm| {
            add_inplace(x, &delta);
            *x = norm.forward(x, rows);
        };
        let qk = add(x, pos);
        let y = self.queries.forward(&qk, &qk, x);
        residual(x, y, &self.query_norm);
        let y = self.text.forward(&add(x, pos), text, text);
        residual(x, y, &self.text_norm);
        let y = bias.attention(&self.image, &add(x, pos), keys, image);
        residual(x, y, &self.image_norm);
        let y = self.mlp.forward(x);
        residual(x, y, &self.mlp_norm);
    }
}

struct Scoring {
    text_mlp: Mlp,
    norm: LayerNorm,
    text: Linear,
    query: Linear,
}

impl Scoring {
    fn load(t: &Weights, s: Stack) -> Result<Self> {
        let d = s.width;
        Ok(Self {
            text_mlp: Mlp::head(t, "dot_product_scoring.text_mlp", &[d, s.inner, d])?,
            norm: t.norm("dot_product_scoring.text_mlp_out_norm", d, EPS)?,
            text: t.linear("dot_product_scoring.text_proj", d, d)?,
            query: t.linear("dot_product_scoring.query_proj", d, d)?,
        })
    }

    fn logits(&self, query: &[f32], text: &[f32]) -> Vec<f32> {
        let d = self.norm.width();
        let n = text.len() / d;
        let tokens = self.norm.forward(&add(text, &self.text_mlp.forward(text)), n);
        let mut pooled = vec![0.0; d];
        for token in tokens.chunks_exact(d) {
            add_inplace(&mut pooled, token);
        }
        pooled.iter_mut().for_each(|v| *v /= n as f32);
        let prompt = self.text.forward(&pooled, 1);
        let scale = 1.0 / (d as f32).sqrt();
        self.query
            .forward(query, query.len() / d)
            .chunks_exact(d)
            .map(|row| (dot(row, &prompt) * scale).clamp(-12.0, 12.0))
            .collect()
    }
}

pub(super) struct Predictions {
    pub image: Vec<f32>,
    pub queries: Vec<f32>,
    pub boxes: Vec<[f32; 4]>,
    pub logits: Vec<f32>,
    pub presence: f32,
}

impl Predictions {
    pub fn select(&self, threshold: f32, max_masks: usize) -> Vec<(usize, f32)> {
        let presence = sigmoid(self.presence);
        let mut scores: Vec<_> = self
            .logits
            .iter()
            .enumerate()
            .map(|(i, &logit)| (i, sigmoid(logit) * presence))
            .filter(|&(_, s)| s > threshold)
            .collect();
        scores.sort_by(|a, b| b.1.total_cmp(&a.1));
        scores.truncate(max_masks);
        scores
    }
}

pub(super) struct Detector {
    side: usize,
    positions: Vec<f32>,
    encoder: Vec<EncoderLayer>,
    decoder: Vec<DecoderLayer>,
    initial_queries: Vec<f32>,
    initial_boxes: Vec<[f32; 4]>,
    box_head: Mlp,
    ref_head: Mlp,
    bias_x: Mlp,
    bias_y: Mlp,
    output_norm: LayerNorm,
    presence_head: Mlp,
    presence_norm: LayerNorm,
    scoring: Scoring,
}

impl Detector {
    pub fn load(t: &Weights, cfg: &Value, d: usize, side: usize) -> Result<Self> {
        let enc = Stack::load(&cfg["detr_encoder_config"], [256, 8, 2048, 6], true)?;
        let dec_cfg = &cfg["detr_decoder_config"];
        let dec = Stack::load(dec_cfg, [256, 8, 2048, 6], true)?;
        ensure!(enc.width == d && dec.width == d, "SAM3 feature width and DETR widths must agree");
        let n = dim(dec_cfg, "num_queries", 200, 4096)?;
        let mut initial_queries = t.tensor("detr_decoder.presence_token.weight", &[1, d])?;
        initial_queries.extend(t.tensor("detr_decoder.query_embed.weight", &[n, d])?);
        let boxes = t.tensor("detr_decoder.reference_points.weight", &[n, 4])?;
        let initial_boxes = boxes.as_chunks::<4>().0.iter().map(|b| b.map(sigmoid)).collect();
        let coord = |i: usize| (i + 1) as f32 / (side as f32 + 1e-6);
        let positions = sine((0..side * side).flat_map(|p| [coord(p / side), coord(p % side)]), d);
        Ok(Self {
            side,
            positions,
            encoder: (0..enc.layers).map(|i| EncoderLayer::load(t, enc, i)).collect::<Result<_>>()?,
            decoder: (0..dec.layers).map(|i| DecoderLayer::load(t, dec, i)).collect::<Result<_>>()?,
            initial_queries,
            initial_boxes,
            box_head: Mlp::head(t, "detr_decoder.box_head", &[d, d, d, 4])?,
            ref_head: Mlp::head(t, "detr_decoder.ref_point_head", &[2 * d, d, d])?,
            bias_x: Mlp::head(t, "detr_decoder.box_rpb_embed_x", &[2, d, dec.heads])?,
            bias_y: Mlp::head(t, "detr_decoder.box_rpb_embed_y", &[2, d, dec.heads])?,
            output_norm: t.norm("detr_decoder.output_layer_norm", d, EPS)?,
            presence_head: Mlp::head(t, "detr_decoder.presence_head", &[d, d, d, 1])?,
            presence_norm: t.norm("detr_decoder.presence_layer_norm", d, EPS)?,
            scoring: Scoring::load(t, dec)?,
        })
    }

    pub fn steps(&self) -> usize {
        self.encoder.len() + self.decoder.len()
    }

    pub fn forward(&self, mut image: Vec<f32>, text: &[f32], tick: &mut dyn FnMut() -> Result<()>) -> Result<Predictions> {
        for layer in &self.encoder {
            layer.forward(&mut image, &self.positions, text);
            tick()?;
        }
        let keys = add(&image, &self.positions);
        let mut x = self.initial_queries.clone();
        let mut boxes = self.initial_boxes.clone();
        let mut queries = Vec::new();
        let d = self.output_norm.width();
        for layer in &self.decoder {
            let code = sine(boxes.iter().flat_map(|&[x, y, w, h]| [y, x, w, h]), d);
            let mut pos = vec![0.0; d]; // no position for the presence token
            pos.extend(self.ref_head.forward(&code));
            let bias = Bias::new(&boxes, self.side, &self.bias_x, &self.bias_y);
            layer.forward(&mut x, &pos, text, &image, &keys, &bias);
            queries = self.output_norm.forward(&x[d..], boxes.len());
            for (v, delta) in boxes.as_flattened_mut().iter_mut().zip(self.box_head.forward(&queries)) {
                *v = refine(*v, delta);
            }
            tick()?;
        }
        let presence = self.presence_head.forward(&self.presence_norm.forward(&x[..d], 1))[0].clamp(-10.0, 10.0);
        let logits = self.scoring.logits(&queries, text);
        Ok(Predictions {
            image,
            queries,
            boxes: boxes.into_iter().map(xyxy).collect(),
            logits,
            presence,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn score_filters_on_presence_then_ranks_and_caps() {
        let pred = Predictions {
            image: vec![],
            queries: vec![],
            boxes: vec![],
            logits: vec![0.0, 3.0, -1.0, 2.0],
            presence: 0.0,
        };
        assert!(pred.select(0.5, 4).is_empty());
        assert_eq!(pred.select(0.25, 4), [(1, sigmoid(3.0) / 2.0), (3, sigmoid(2.0) / 2.0)]);
        assert_eq!(pred.select(0.0, 1), [(1, sigmoid(3.0) / 2.0)]);
    }
}
