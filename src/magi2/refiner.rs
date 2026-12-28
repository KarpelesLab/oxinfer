//! MAGI-2-preview's refiner (`inference/model/magi2_refiner.py`, `refiner/` of
//! `sand-ai/MAGI-2-preview`): a dense 6.7B transformer (30 layers of 4096, 32 query heads over 8
//! key / value heads) that takes the preview's clip, upscaled in time and space and partly
//! renoised, to 1088x1920 in 5 steps.
//!
//! The same packed sequence as the preview's (video latents, audio latents, text rows) with the
//! same embedders and rotary embedding, but a plain residual (no hyper-connections), dense
//! clamped SwiGLU MLPs, a per-head gate on the attention and no sinks, no diffusion time input,
//! and block-local attention: the video grid is cut into blocks of 8 x 4 x 4 latent positions and
//! each block's tokens attend to the 5 x 5 x 5 blocks around it plus every non-video row
//! ([`super::nn::Window`]); the non-video rows attend to everything.

use super::config::RefinerConfig;
use super::dit::{Adapters, Attention, Dense, Packed};
use super::nn::{Keys, Order, Window};
use crate::model::Quant;
use crate::safetensors::ModelFiles;
use anyhow::{Context, Result};

struct Layer<'a> {
    attn: Attention<'a>,
    mlp: Dense<'a>,
}

pub struct Refiner<'a> {
    pub cfg: RefinerConfig,
    adapters: Adapters<'a>,
    layers: Vec<Layer<'a>>,
}

impl<'a> Refiner<'a> {
    pub fn load(cfg: RefinerConfig, files: &'a ModelFiles, q: Quant) -> Result<Self> {
        let adapters = Adapters::load(files, cfg.hidden, cfg.video_in, cfg.audio_in, cfg.text_in, cfg.head_dim)?;
        let mut layers = Vec::with_capacity(cfg.layers);
        for l in 0..cfg.layers {
            let p = format!("block.layers.{l}");
            let nm = cfg.modalities(l);
            let attn = Attention::load(
                files,
                &format!("{p}.attention"),
                cfg.hidden,
                cfg.heads(),
                cfg.kv_heads,
                cfg.head_dim,
                nm,
                0,
                cfg.gating,
                q,
            )
            .with_context(|| format!("MAGI-2 refiner layer {l} attention"))?;
            let mlp = Dense::load(files, &format!("{p}.mlp"), "up_gate_proj", cfg.hidden, cfg.ffn, nm, q)
                .with_context(|| format!("MAGI-2 refiner layer {l} MLP"))?;
            layers.push(Layer { attn, mlp });
        }
        Ok(Self { cfg, adapters, layers })
    }

    /// The velocities of every token of `p` (one sequence: video tokens first, a `grid` of
    /// `(t, h, w)` latent positions in raster order, then the rest).
    pub fn forward(&self, p: &Packed, grid: [usize; 3]) -> Result<Vec<f32>> {
        let width = self.cfg.hidden;
        let (x, rope) = self.adapters.embed(p, width)?;
        let ord = Order::new(&p.modality);
        let mut h = ord.sort(&x, width);
        drop(x);
        let nv: usize = grid.iter().product();
        let win = Window {
            grid,
            block: self.cfg.block,
            radius: self.cfg.radius,
            tail: p.len() - nv,
        };
        let cu = [0, p.len()];
        let keys = if self.cfg.window { Keys::Window(&win) } else { Keys::Segments(&cu) };
        for l in &self.layers {
            let a = l.attn.forward(&h, &ord, &rope, &keys);
            h.iter_mut().zip(&a).for_each(|(x, d)| *x += d);
            let m = l.mlp.forward(&h, &ord.counts);
            h.iter_mut().zip(&m).for_each(|(x, d)| *x += d);
        }
        let x = ord.unsort(&h, width);
        Ok(self.adapters.head(&x, &p.modality, width))
    }
}
