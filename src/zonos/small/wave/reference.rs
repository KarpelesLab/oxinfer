//! Reference compressor. Project both the raw wave latents and a learned,
//! bidirectional residual. A segment is one independent reference or user clip.
use super::{Attention, DIM, EPS, LATENT, SLOTS, check, gelu};
use crate::kernels::{self, for_chunks};
use crate::zonos::file::{Gg, Mat, add_bias};
use anyhow::{Result, ensure};
use std::sync::atomic::AtomicBool;

const FF: usize = 2816;
const LAYERS: usize = 16;

pub(super) struct Reference {
    proj: Mat,
    bias: Vec<f32>,
    in_norm: Vec<f32>,
    input: Mat,
    layers: Vec<Layer>,
    out_norm: Vec<f32>,
    proj1: Mat,
    proj2: Mat,
}

struct Layer {
    attn_norm: Vec<f32>,
    qkv: Mat,
    temperature: Vec<f32>,
    out: Mat,
    ffn_norm: Vec<f32>,
    up: Mat,
    down: Mat,
}

// Always project eight slots. Both the unused slots and the missing tail
// frames of the final group must be zero in each projection.
fn group_frames(x: &[f32], compression: usize) -> Vec<f32> {
    let groups = x.chunks(compression * LATENT);
    let mut y = vec![0.; groups.len() * SLOTS * LATENT];
    for (row, frames) in y.chunks_mut(SLOTS * LATENT).zip(groups) {
        row[..frames.len()].copy_from_slice(frames);
    }
    y
}

impl Reference {
    pub(super) fn load(g: &Gg) -> Result<Self> {
        ensure!(
            g.usize("latent_dim")? == LATENT
                && g.usize("enc.dim")? == LATENT
                && g.usize("enc.layers")? == LAYERS
                && g.usize("enc.head_dim")? == 128
                && g.usize("enc.ff")? == FF
                && g.usize("x")? == SLOTS
                && g.usize("x_tts")? == 2
                && g.usize("x_user")? == 4
                && g.usize("out_dim")? == DIM
                && g.f64("norm_eps")? as f32 == EPS
                && g.f64("qk_norm_eps")? as f32 == 1e-6
                && g.f64("rope.freq_base")? == 10000.,
            "unsupported ZONOS3-Small reference compressor layout"
        );
        let mut layers = Vec::new();
        for i in 0..LAYERS {
            let p = format!("enc.layers.{i}");
            layers.push(Layer {
                attn_norm: g.f32(&format!("{p}.attention_norm.weight"), &[LATENT])?,
                qkv: g.mat(&format!("{p}.wqkv.weight"), 3 * LATENT, LATENT)?,
                temperature: g.f32(&format!("{p}.temp_abs"), &[LATENT / 128])?,
                out: g.mat(&format!("{p}.wo.weight"), LATENT, LATENT)?,
                ffn_norm: g.f32(&format!("{p}.ffn_norm.weight"), &[LATENT])?,
                up: g.mat(&format!("{p}.w13.weight"), 2 * FF, LATENT)?,
                down: g.mat(&format!("{p}.w2.weight"), LATENT, FF)?,
            });
        }
        Ok(Self {
            proj: g.mat("proj.weight", DIM, SLOTS * LATENT)?,
            bias: g.f32("proj.bias", &[DIM])?,
            in_norm: g.f32("enc.in_norm.weight", &[LATENT])?,
            input: g.mat("enc.w_in.weight", LATENT, LATENT)?,
            layers,
            out_norm: g.f32("enc.out_norm.weight", &[LATENT])?,
            proj1: g.mat("enc.proj1.weight", DIM, SLOTS * LATENT)?,
            proj2: g.mat("enc.proj2.weight", DIM, DIM)?,
        })
    }

    pub(super) fn forward(&self, mut x: Vec<f32>, compression: usize, cancel: &AtomicBool) -> Result<Vec<f32>> {
        check(cancel)?;
        let n = x.len() / LATENT;
        let rows = n.div_ceil(compression);
        let mut y = self.proj.mul(&group_frames(&x, compression), rows, true);
        add_bias(&mut y, &self.bias);
        kernels::rmsnorm_f32w_rows_inplace(&mut x, LATENT, &self.in_norm, EPS);
        let mut h = self.input.mul(&x, n, true);
        let attn = Attention::dense(n);
        for layer in &self.layers {
            check(cancel)?;
            kernels::rmsnorm_f32w_rows(&h, LATENT, &layer.attn_norm, EPS, &mut x);
            {
                let qkv = layer.qkv.mul(&x, n, true);
                let a = attn.forward(&qkv, LATENT, 0, n, Some(&layer.temperature), cancel)?;
                kernels::add_inplace(&mut h, &layer.out.mul(&a, n, true));
            }
            check(cancel)?;
            kernels::rmsnorm_f32w_rows(&h, LATENT, &layer.ffn_norm, EPS, &mut x);
            let up = layer.up.mul(&x, n, true);
            let mut act = vec![0.; n * FF];
            for_chunks(&mut act, FF, true, |i, row| {
                let (value, gate) = up[i * 2 * FF..(i + 1) * 2 * FF].split_at(FF);
                row.copy_from_slice(gate);
                kernels::silu_mul_serial(row, value);
            });
            kernels::add_inplace(&mut h, &layer.down.mul(&act, n, true));
        }
        check(cancel)?;
        kernels::rmsnorm_f32w_rows_inplace(&mut h, LATENT, &self.out_norm, EPS);
        let mut hidden = self.proj1.mul(&group_frames(&h, compression), rows, true);
        gelu(&mut hidden);
        kernels::add_inplace(&mut y, &self.proj2.mul(&hidden, rows, true));
        Ok(y)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compression_keeps_frames_contiguous_and_zero_fills_other_slots() {
        let x: Vec<_> = (1..=5 * LATENT).map(|v| v as f32).collect();
        for compression in [2, 4] {
            let grouped = group_frames(&x, compression);
            assert_eq!(grouped.len(), 5usize.div_ceil(compression) * SLOTS * LATENT);
            for (frames, row) in x.chunks(compression * LATENT).zip(grouped.chunks(SLOTS * LATENT)) {
                assert_eq!(&row[..frames.len()], frames);
                assert!(row[frames.len()..].iter().all(|&v| v == 0.));
            }
        }
    }
}
