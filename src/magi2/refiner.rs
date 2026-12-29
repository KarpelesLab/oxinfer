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
//!
//! With CUDA active, a forward runs whole on the card (`crate::cuda::magi2_refiner`: the weights
//! resident in bf16, the window attention a flash kernel over each block's key ranges); a
//! forward it declines (the reason said once) and every other backend take the CPU path here.
//! `OXINFER_MAGI2_REFINER_GPU=0` keeps it on the CPU.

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
    #[cfg_attr(
        not(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32")))),
        allow(dead_code)
    )]
    files: &'a ModelFiles,
    #[cfg(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32"))))]
    dev: std::sync::Mutex<Dev>,
}

/// The device session: not tried yet, declined for good, or running.
#[cfg(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32"))))]
enum Dev {
    Untried,
    Off,
    On(Box<crate::cuda::magi2_refiner::Session>),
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
        Ok(Self {
            cfg,
            adapters,
            layers,
            files,
            #[cfg(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32"))))]
            dev: std::sync::Mutex::new(Dev::Untried),
        })
    }

    /// The forward on the card, when CUDA is active and the session takes it (None: the CPU's).
    #[cfg(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32"))))]
    fn forward_device(&self, p: &Packed, grid: [usize; 3]) -> Option<Vec<f32>> {
        use crate::cuda::CudaBackend;
        let mut d = self.dev.lock().unwrap_or_else(|e| e.into_inner());
        if matches!(*d, Dev::Off) {
            return None;
        }
        let be = crate::gpu::active()?.as_any()?.downcast_ref::<CudaBackend>()?;
        if matches!(*d, Dev::Untried) {
            if std::env::var("OXINFER_MAGI2_REFINER_GPU").is_ok_and(|v| v == "0") {
                *d = Dev::Off;
                return None;
            }
            match crate::cuda::magi2_refiner::Session::new(be, self.files, &self.cfg, &self.adapters.bands) {
                Ok(s) => *d = Dev::On(Box::new(s)),
                Err(why) => {
                    eprintln!("[magi2 refiner: no CUDA session ({why}); the refiner runs on the CPU]");
                    *d = Dev::Off;
                    return None;
                }
            }
        }
        let Dev::On(s) = &mut *d else { return None };
        match s.forward(p, grid) {
            Ok(y) => Some(y),
            Err(why) => {
                note(&format!("[magi2 refiner cuda: a forward declined ({why}); it runs on the CPU]"));
                None
            }
        }
    }

    /// The device session's memory: weights and activation buffers (bytes), when it runs.
    pub fn device_bytes(&self) -> Option<(usize, usize)> {
        #[cfg(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32"))))]
        if let Dev::On(s) = &*self.dev.lock().unwrap_or_else(|e| e.into_inner()) {
            return Some((s.weight_bytes(), s.buffer_bytes()));
        }
        None
    }

    /// [`Self::forward`] on the CPU, whatever the backend.
    pub fn forward_host(&self, p: &Packed, grid: [usize; 3]) -> Result<Vec<f32>> {
        self.forward_cpu(p, grid)
    }

    /// The velocities of every token of `p` (one sequence: video tokens first, a `grid` of
    /// `(t, h, w)` latent positions in raster order, then the rest).
    pub fn forward(&self, p: &Packed, grid: [usize; 3]) -> Result<Vec<f32>> {
        #[cfg(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32"))))]
        if let Some(y) = self.forward_device(p, grid) {
            return Ok(y);
        }
        self.forward_cpu(p, grid)
    }

    fn forward_cpu(&self, p: &Packed, grid: [usize; 3]) -> Result<Vec<f32>> {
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

/// Says each message once.
#[cfg_attr(
    not(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32")))),
    allow(dead_code)
)]
fn note(why: &str) {
    static SEEN: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());
    let mut s = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if !s.iter().any(|x| x == why) {
        eprintln!("{why}");
        s.push(why.to_string());
    }
}
