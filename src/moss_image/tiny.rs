//! A tiny random MOSS-Image transformer in diffusers' layout (uniform noise from a fixed-seed
//! generator: deterministic, meaningless) for the tests of the loaders without a released one:
//! [`write_transformer`] writes a `transformer/` folder, [`run_transformer`] loads it on the CPU
//! and runs one denoising call.

use super::lora::LoraSet;
use super::transformer::Transformer;
use crate::flux::tiny::Tensors;
use crate::model::Quant;
use anyhow::Result;
use serde_json::json;
use std::path::Path;

/// Writes the transformer folder `dir` (`config.json`, `diffusion_pytorch_model.safetensors`):
/// width 32 in two heads of 16, two blocks, 8 latent channels, text states of 24.
pub fn write_transformer(dir: &Path) -> Result<()> {
    let (d, f, heads, layers, td, freq, lat) = (32, 48, 2, 2, 24, 16, 8);
    let hd = d / heads;
    let cfg = json!({
        "_class_name": "MOSSImageTransformer", "dim": d, "ffn_dim": f, "freq_dim": freq,
        "latent_channels": lat, "num_heads": heads, "num_layers": layers, "rope_base": 10000.0, "text_dim": td,
    });
    let mut t = Tensors::new(0x40);
    let w = |t: &mut Tensors, n: &str, o: usize, i: usize| t.add(&format!("{n}.weight"), &[o, i], 2.0 / (i as f32).sqrt(), 0.0);
    let norm = |t: &mut Tensors, n: &str, c: usize| t.add(&format!("{n}.weight"), &[c], 0.2, 1.0);
    w(&mut t, "video_embedder", d, lat);
    w(&mut t, "text_embedder.proj", d, td);
    for j in 0..2 {
        let p = format!("text_embedder.blocks.{j}");
        norm(&mut t, &format!("{p}.norm1"), d);
        norm(&mut t, &format!("{p}.norm2"), d);
        norm(&mut t, &format!("{p}.q_norm"), hd);
        norm(&mut t, &format!("{p}.k_norm"), hd);
        w(&mut t, &format!("{p}.qkv"), 3 * d, d);
        w(&mut t, &format!("{p}.proj"), d, d);
        w(&mut t, &format!("{p}.ffn_gate"), f, d);
        w(&mut t, &format!("{p}.ffn_up"), f, d);
        w(&mut t, &format!("{p}.ffn_down"), d, f);
    }
    w(&mut t, "time_embedding.0", d, freq);
    w(&mut t, "time_embedding.2", d, d);
    w(&mut t, "shared_block_modulation", 6 * d, d);
    w(&mut t, "video_head_modulation", 2 * d, d);
    norm(&mut t, "final_norm_video", d);
    w(&mut t, "final_linear_video", lat, d);
    for i in 0..layers {
        let p = format!("layers.{i}");
        for n in ["norm1", "norm2"] {
            norm(&mut t, &format!("{p}.{n}"), d);
        }
        norm(&mut t, &format!("{p}.q_norm"), hd);
        norm(&mut t, &format!("{p}.k_norm"), hd);
        for n in ["q", "k", "v", "o"] {
            w(&mut t, &format!("{p}.proj.{n}"), d, d);
        }
        w(&mut t, &format!("{p}.proj.ffn_up_gate"), 2 * f, d);
        w(&mut t, &format!("{p}.proj.ffn_down"), d, f);
    }
    std::fs::create_dir_all(dir)?;
    std::fs::write(dir.join("config.json"), serde_json::to_vec(&cfg)?)?;
    t.write(&dir.join("diffusion_pytorch_model.safetensors"))
}

/// Loads the transformer folder `dir` on the CPU and runs one denoising call: three text
/// states of the config's width and a 2 x 3 latent.
pub fn run_transformer(dir: &Path) -> Result<()> {
    let m = Transformer::load(dir, Quant::Bf16, &LoraSet::default(), true)?;
    let c = &m.cfg;
    let (lh, lw) = (2, 3);
    let text: Vec<f32> = (0..3 * c.text_dim).map(|i| (i % 9) as f32 * 0.1).collect();
    let x: Vec<f32> = (0..lh * lw * c.latent_channels).map(|i| (i % 7) as f32 * 0.1).collect();
    crate::gpu::on_cpu(|| -> Result<()> {
        let cond = m.embed_text(&text)?;
        let s = m.step_mod(500.0);
        m.forward(&x, lh, lw, &cond, &s, &[]);
        Ok(())
    })
}
