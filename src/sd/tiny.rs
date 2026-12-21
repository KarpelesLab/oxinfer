//! A tiny random Stable Diffusion 1.x UNet in diffusers' layout (uniform noise from a fixed-seed
//! generator: deterministic, meaningless) for the tests of the loaders without a released one:
//! [`write_unet`] writes a `unet/` folder, [`run_unet`] loads it on the CPU and runs one pass.

use super::ops::Tensors;
use super::unet::Unet;
use crate::flux::tiny::Tensors as Writer;
use anyhow::Result;
use serde_json::json;
use std::path::Path;

/// The text width of the tiny UNet's cross-attention.
pub const CROSS: usize = 24;

fn conv(t: &mut Writer, p: &str, cout: usize, cin: usize, k: usize) {
    t.add(&format!("{p}.weight"), &[cout, cin, k, k], 2.0 / ((cin * k * k) as f32).sqrt(), 0.0);
    t.add(&format!("{p}.bias"), &[cout], 0.1, 0.0);
}

fn norm(t: &mut Writer, p: &str, c: usize) {
    t.add(&format!("{p}.weight"), &[c], 0.2, 1.0);
    t.add(&format!("{p}.bias"), &[c], 0.1, 0.0);
}

fn resnet(t: &mut Writer, p: &str, cin: usize, cout: usize, temb: usize) {
    norm(t, &format!("{p}.norm1"), cin);
    conv(t, &format!("{p}.conv1"), cout, cin, 3);
    t.linear(&format!("{p}.time_emb_proj"), cout, temb);
    norm(t, &format!("{p}.norm2"), cout);
    conv(t, &format!("{p}.conv2"), cout, cout, 3);
    if cin != cout {
        conv(t, &format!("{p}.conv_shortcut"), cout, cin, 1);
    }
}

fn transformer(t: &mut Writer, p: &str, c: usize) {
    norm(t, &format!("{p}.norm"), c);
    conv(t, &format!("{p}.proj_in"), c, c, 1);
    let b = format!("{p}.transformer_blocks.0");
    for n in ["norm1", "norm2", "norm3"] {
        norm(t, &format!("{b}.{n}"), c);
    }
    for (a, kv) in [("attn1", c), ("attn2", CROSS)] {
        t.add(&format!("{b}.{a}.to_q.weight"), &[c, c], 0.3, 0.0);
        t.add(&format!("{b}.{a}.to_k.weight"), &[c, kv], 0.3, 0.0);
        t.add(&format!("{b}.{a}.to_v.weight"), &[c, kv], 0.3, 0.0);
        t.linear(&format!("{b}.{a}.to_out.0"), c, c);
    }
    t.linear(&format!("{b}.ff.net.0.proj"), 8 * c, c);
    t.linear(&format!("{b}.ff.net.2"), c, 4 * c);
    conv(t, &format!("{p}.proj_out"), c, c, 1);
}

/// Writes the UNet folder `dir` (`config.json`, `diffusion_pytorch_model.safetensors`): blocks of
/// 32 and 64 channels, one ResNet each, cross-attention (two heads) in the first block and the
/// middle, 4 latent channels.
pub fn write_unet(dir: &Path) -> Result<()> {
    let (c0, c1, temb) = (32, 64, 128);
    let cfg = json!({
        "_class_name": "UNet2DConditionModel", "sample_size": 8, "in_channels": 4, "out_channels": 4,
        "block_out_channels": [c0, c1], "layers_per_block": 1, "attention_head_dim": 2,
        "cross_attention_dim": CROSS, "norm_eps": 1e-5, "flip_sin_to_cos": true, "freq_shift": 0,
        "down_block_types": ["CrossAttnDownBlock2D", "DownBlock2D"],
        "up_block_types": ["UpBlock2D", "CrossAttnUpBlock2D"],
    });
    let mut t = Writer::new(0x5d);
    conv(&mut t, "conv_in", c0, 4, 3);
    t.linear("time_embedding.linear_1", temb, c0);
    t.linear("time_embedding.linear_2", temb, temb);
    resnet(&mut t, "down_blocks.0.resnets.0", c0, c0, temb);
    transformer(&mut t, "down_blocks.0.attentions.0", c0);
    conv(&mut t, "down_blocks.0.downsamplers.0.conv", c0, c0, 3);
    resnet(&mut t, "down_blocks.1.resnets.0", c0, c1, temb);
    resnet(&mut t, "mid_block.resnets.0", c1, c1, temb);
    transformer(&mut t, "mid_block.attentions.0", c1);
    resnet(&mut t, "mid_block.resnets.1", c1, c1, temb);
    // The skips, last first: down 1's ResNet (64), the downsampler (32), down 0's ResNet (32),
    // conv_in (32).
    resnet(&mut t, "up_blocks.0.resnets.0", c1 + c1, c1, temb);
    resnet(&mut t, "up_blocks.0.resnets.1", c1 + c0, c1, temb);
    conv(&mut t, "up_blocks.0.upsamplers.0.conv", c1, c1, 3);
    resnet(&mut t, "up_blocks.1.resnets.0", c1 + c0, c0, temb);
    resnet(&mut t, "up_blocks.1.resnets.1", c0 + c0, c0, temb);
    transformer(&mut t, "up_blocks.1.attentions.0", c0);
    transformer(&mut t, "up_blocks.1.attentions.1", c0);
    norm(&mut t, "conv_norm_out", c0);
    conv(&mut t, "conv_out", 4, c0, 3);
    std::fs::create_dir_all(dir)?;
    std::fs::write(dir.join("config.json"), serde_json::to_vec(&cfg)?)?;
    t.write(&dir.join("diffusion_pytorch_model.safetensors"))
}

/// Loads the UNet folder `dir` on the CPU and runs one pass over an 8 x 8 latent at the
/// pipeline's default size's scale, with a text context of three tokens of its cross-attention
/// width (as the pipeline gives it, after checking it against the text encoder's).
pub fn run_unet(dir: &Path) -> Result<()> {
    let t = Tensors::open(&dir.join("diffusion_pytorch_model.safetensors"))?;
    let u = Unet::load(dir, t)?;
    let (h, w) = (8, 8);
    let latent: Vec<f32> = (0..h * w * u.in_channels).map(|i| (i % 7) as f32 * 0.1).collect();
    let ctx: Vec<f32> = (0..3 * u.cross_dim).map(|i| (i % 5) as f32 * 0.1).collect();
    crate::gpu::on_cpu(|| u.forward(&latent, h, w, 500.0, &ctx, 3));
    Ok(())
}
