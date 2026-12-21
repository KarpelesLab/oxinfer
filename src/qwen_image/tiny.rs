//! A tiny random Qwen-Image transformer in diffusers' layout (uniform noise from a fixed-seed
//! generator: deterministic, meaningless) for the tests of the loaders without a released one:
//! [`write_transformer`] writes a `transformer/` folder, [`run_transformer`] loads it on the CPU
//! and runs one denoising call.

use super::transformer::{ImageShape, Transformer, TransformerConfig};
use super::weights::Loader;
use crate::flux::tiny::Tensors;
use crate::model::Quant;
use crate::safetensors::ModelFiles;
use anyhow::Result;
use serde_json::json;
use std::path::Path;

/// Writes the transformer folder `dir` (`config.json`, `diffusion_pytorch_model.safetensors`):
/// two heads of 16, two blocks, 16 latent channels in 2 x 2 patches, text states of 24.
pub fn write_transformer(dir: &Path) -> Result<()> {
    let (heads, hd, inc, ja, layers) = (2, 16, 16, 24, 2);
    let d = heads * hd;
    let cfg = json!({
        "_class_name": "QwenImageTransformer2DModel", "patch_size": 2, "in_channels": inc, "out_channels": 4,
        "num_layers": layers, "attention_head_dim": hd, "num_attention_heads": heads,
        "joint_attention_dim": ja, "guidance_embeds": false, "axes_dims_rope": [4, 6, 6],
    });
    let mut t = Tensors::new(0x9e);
    t.linear("time_text_embed.timestep_embedder.linear_1", d, 256);
    t.linear("time_text_embed.timestep_embedder.linear_2", d, d);
    t.linear("img_in", d, inc);
    t.linear("txt_in", d, ja);
    t.add("txt_norm.weight", &[ja], 0.2, 1.0);
    t.linear("norm_out.linear", 2 * d, d);
    t.linear("proj_out", 4 * 4, d);
    for l in 0..layers {
        let b = format!("transformer_blocks.{l}");
        t.linear(&format!("{b}.img_mod.1"), 6 * d, d);
        t.linear(&format!("{b}.txt_mod.1"), 6 * d, d);
        for n in [
            "to_q",
            "to_k",
            "to_v",
            "add_q_proj",
            "add_k_proj",
            "add_v_proj",
            "to_out.0",
            "to_add_out",
        ] {
            t.linear(&format!("{b}.attn.{n}"), d, d);
        }
        for n in ["norm_q", "norm_k", "norm_added_q", "norm_added_k"] {
            t.add(&format!("{b}.attn.{n}.weight"), &[hd], 0.2, 1.0);
        }
        for m in ["img_mlp", "txt_mlp"] {
            t.linear(&format!("{b}.{m}.net.0.proj"), 4 * d, d);
            t.linear(&format!("{b}.{m}.net.2"), d, 4 * d);
        }
    }
    std::fs::create_dir_all(dir)?;
    std::fs::write(dir.join("config.json"), serde_json::to_vec(&cfg)?)?;
    t.write(&dir.join("diffusion_pytorch_model.safetensors"))
}

/// Loads the transformer folder `dir` on the CPU and runs one denoising call: three text
/// tokens and a 2 x 3 latent of patches.
pub fn run_transformer(dir: &Path) -> Result<()> {
    let cfg = TransformerConfig::load(dir)?;
    let files = ModelFiles::open(dir, true)?;
    let ld = Loader {
        files: &files,
        quant: Quant::Bf16,
        lora: None,
        prefix: String::new(),
    };
    let m = Transformer::load(cfg, &ld)?;
    let c = &m.cfg;
    let shape = ImageShape {
        frames: 1,
        rows: 2,
        cols: 3,
    };
    let hidden: Vec<f32> = (0..3 * c.joint_attention_dim).map(|i| (i % 9) as f32 * 0.1).collect();
    let img: Vec<f32> = (0..shape.tokens() * c.in_channels).map(|i| (i % 7) as f32 * 0.1).collect();
    crate::gpu::on_cpu(|| {
        let txt = m.embed_text(&hidden, 3);
        m.forward(&img, &[shape], &txt, 0.5);
    });
    Ok(())
}
