//! A tiny random Step1X-Edit transformer in diffusers' layout (uniform noise from a fixed-seed
//! generator: deterministic, meaningless) for the tests of the loaders without a released one:
//! [`write_transformer`] writes a `transformer/` folder, [`run_transformer`] loads it on the CPU
//! and runs the connector and one denoising call.

use super::transformer::{Config, Transformer};
use crate::flux::rope::Rope;
use crate::flux::tiny::{Tensors, blocks};
use crate::model::Quant;
use anyhow::Result;
use serde_json::json;
use std::path::Path;

/// Writes the transformer folder `dir` (`config.json`, `diffusion_pytorch_model.safetensors`):
/// two heads of 16, one double and one single block, a one-block connector of width 24 (two
/// heads) over VL states of 20.
pub fn write_transformer(dir: &Path) -> Result<()> {
    let (heads, hd, inc, ci, ch, vec_in) = (2, 16, 16, 20, 24, 12);
    let d = heads * hd;
    let cfg = json!({
        "_class_name": "Step1XEditTransformer2DModel", "patch_size": 1, "in_channels": inc,
        "num_layers": 1, "num_single_layers": 1, "attention_head_dim": hd, "num_attention_heads": heads,
        "joint_attention_dim": ch, "timestep_in_dim": 256, "vector_in_dim": vec_in,
        "connector_in_channels": ci, "connector_hidden_size": ch, "connector_heads_num": 2,
        "connector_depth": 1, "axes_dims_rope": [4, 6, 6], "guidance_embeds": false,
    });
    let mut t = Tensors::new(0x51);
    let p = "connector.S";
    t.linear(&format!("{p}.input_embedder"), ch, ci);
    t.linear(&format!("{p}.t_embedder.mlp.0"), ch, 256);
    t.linear(&format!("{p}.t_embedder.mlp.2"), ch, ch);
    t.linear(&format!("{p}.c_embedder.linear_1"), ch, ci);
    t.linear(&format!("{p}.c_embedder.linear_2"), ch, ch);
    let b = format!("{p}.individual_token_refiner.blocks.0");
    for n in ["norm1", "norm2"] {
        t.add(&format!("{b}.{n}.weight"), &[ch], 0.2, 1.0);
        t.add(&format!("{b}.{n}.bias"), &[ch], 0.1, 0.0);
    }
    t.linear(&format!("{b}.self_attn_qkv"), 3 * ch, ch);
    t.linear(&format!("{b}.self_attn_proj"), ch, ch);
    t.linear(&format!("{b}.mlp.fc1"), 4 * ch, ch);
    t.linear(&format!("{b}.mlp.fc2"), ch, 4 * ch);
    t.linear(&format!("{b}.adaLN_modulation.1"), 2 * ch, ch);
    t.linear("connector.global_proj_out", vec_in, ci);
    t.linear("time_embed.in_layer", d, 256);
    t.linear("time_embed.out_layer", d, d);
    t.linear("vec_embed.in_layer", d, vec_in);
    t.linear("vec_embed.out_layer", d, d);
    t.linear("context_embedder", d, ch);
    t.linear("x_embedder", d, inc);
    t.linear("norm_out.linear", 2 * d, d);
    t.linear("proj_out", inc, d);
    blocks(&mut t, d, hd, 1, 1, true);
    std::fs::create_dir_all(dir)?;
    std::fs::write(dir.join("config.json"), serde_json::to_vec(&cfg)?)?;
    t.write(&dir.join("diffusion_pytorch_model.safetensors"))
}

/// Loads the transformer folder `dir` on the CPU and runs the connector on four VL states (three
/// tokens and a padding row) and one denoising call on a 2 x 3 latent.
pub fn run_transformer(dir: &Path) -> Result<()> {
    let cfg = Config::load(dir)?;
    let m = Transformer::load(dir, cfg, Quant::Bf16, true)?;
    let c = &m.cfg;
    let (n, h, w) = (4, 2, 3);
    let hidden: Vec<f32> = (0..n * c.connector_in).map(|i| (i % 9) as f32 * 0.1).collect();
    let rope = Rope::new(&Rope::flux_ids(n, h, w, &[]), &c.axes, c.theta);
    let img: Vec<f32> = (0..h * w * c.in_channels).map(|i| (i % 7) as f32 * 0.1).collect();
    crate::gpu::on_cpu(|| {
        let cond = m.prepare(&hidden, n, 3, &[], &[false; 4]);
        m.forward(&img, h * w, &cond, 0.5, &rope);
    });
    Ok(())
}
