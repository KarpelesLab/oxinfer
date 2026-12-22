//! A tiny random Haru audio codec (uniform noise from a fixed-seed generator: deterministic,
//! meaningless) for the tests of the loaders without a released checkpoint: [`write_codec`]
//! writes `config.json` (its `codec` section) and the weights, [`run_codec`] loads them on the
//! CPU, encodes a clip and decodes latents of the config's width; [`write_head`] and
//! [`run_head`] do the same for the latent head (a frame sampled from a hidden state).

use super::codec::{Codec, CodecConfig};
use crate::flux::tiny::Tensors;
use crate::safetensors::ModelFiles;
use anyhow::Result;
use serde_json::json;
use std::path::Path;

/// Writes the codec into the folder `dir`: 4 base channels, ratios 2 and 3, one block a stage,
/// latents of 6.
pub fn write_codec(dir: &Path) -> Result<()> {
    let (c, latent, ratios) = (4usize, 6usize, [2usize, 3]);
    let n = ratios.len();
    let cfg = json!({
        "codec": {
            "latent_dim": latent, "base_channels": c, "ratios": ratios, "encoder_depths": [1, 1, 1],
            "decoder_depths": [1, 1, 1], "norm_eps": 1e-6, "latent_std": 1.0,
        },
    });
    let mut t = Tensors::new(0x4a);
    let conv = |t: &mut Tensors, p: &str, co: usize, ci: usize, k: usize| {
        t.add(&format!("{p}.weight"), &[co, ci, k], 2.0 / ((ci * k) as f32).sqrt(), 0.0);
        t.add(&format!("{p}.bias"), &[co], 0.1, 0.0);
    };
    let block = |t: &mut Tensors, p: &str, ch: usize| {
        t.add(&format!("{p}.norm.weight"), &[ch], 0.2, 1.0);
        t.add(&format!("{p}.conv.weight"), &[ch, 1, 7], 0.5, 0.0);
        t.add(&format!("{p}.conv.bias"), &[ch], 0.1, 0.0);
        t.add(&format!("{p}.gamma"), &[ch], 0.2, 0.0);
        t.add(&format!("{p}.ffn_norm.weight"), &[ch], 0.2, 1.0);
        t.linear(&format!("{p}.fc1"), 4 * ch, ch);
        t.linear(&format!("{p}.fc2"), ch, 4 * ch);
        t.add(&format!("{p}.ffn_gamma"), &[ch], 0.2, 0.0);
    };
    conv(&mut t, "codec.encoder.stem", c, 1, 3);
    for i in 0..=n {
        if i > 0 {
            let s = ratios[n - i];
            conv(&mut t, &format!("codec.encoder.down.{}", i - 1), c << i, c << (i - 1), 2 * s);
        }
        block(&mut t, &format!("codec.encoder.stages.{i}.0"), c << i);
    }
    conv(&mut t, "codec.encoder.head", latent, c << n, 3);
    conv(&mut t, "codec.decoder.stem", c << n, latent, 3);
    for i in 0..=n {
        if i > 0 {
            let s = ratios[i - 1];
            // A transposed convolution: [in, out, k].
            let (ci, co) = (c << (n - i + 1), c << (n - i));
            t.add(&format!("codec.decoder.up.{}.weight", i - 1), &[ci, co, 2 * s], 0.5, 0.0);
            t.add(&format!("codec.decoder.up.{}.bias", i - 1), &[co], 0.1, 0.0);
        }
        block(&mut t, &format!("codec.decoder.stages.{i}.0"), c << (n - i));
    }
    conv(&mut t, "codec.decoder.head", 1, c, 3);
    std::fs::create_dir_all(dir)?;
    std::fs::write(dir.join("config.json"), cfg.to_string())?;
    crate::bagel::tiny::write_bf16(&dir.join("model.safetensors"), &t.list)
}

/// Loads [`write_codec`]'s folder `dir` on the CPU (the config as the model reads it), encodes
/// two frames of a tone and decodes two latents of the config's width.
pub fn run_codec(dir: &Path) -> Result<()> {
    let raw = crate::config::read_config(&dir.join("config.json"))?;
    let cfg: CodecConfig = serde_json::from_value(raw["codec"].clone())?;
    // (The codec borrows its files for the life of the model: the model's are kept as long.)
    let files: &'static ModelFiles = Box::leak(Box::new(ModelFiles::open(dir, true)?));
    let codec = Codec::load(files, &cfg)?;
    let audio: Vec<f32> = (0..2 * codec.frame_samples).map(|i| (i as f32 * 0.3).sin() * 0.3).collect();
    crate::gpu::on_cpu(|| {
        codec.encode(&audio);
        codec.decode(&vec![0.1; 2 * cfg.latent_dim]);
    });
    Ok(())
}

/// Writes the latent head into the folder `dir`: width 16, latents of 6, two layers, a
/// feed-forward of 1.5 times the width, 4 flow steps.
pub fn write_head(dir: &Path) -> Result<()> {
    let (h, d, layers, ffn) = (16usize, 6usize, 2usize, 24usize);
    let cfg = json!({
        "head": {
            "hidden_size": h, "latent_dim": d, "num_layers": layers, "ffn_ratio": 1.5, "norm_eps": 1e-5,
            "interval_embed": 7.0, "num_steps": 4, "guidance_scale": 1.5, "guidance_range": [1.0, 2.0],
        },
    });
    let mut t = Tensors::new(0x4b);
    let w = |t: &mut Tensors, n: &str, o: usize, i: usize| t.add(n, &[o, i], 2.0 / (i as f32).sqrt(), 0.0);
    for l in 0..layers {
        let p = format!("head.layers.{l}");
        t.add(&format!("{p}.norm.weight"), &[h], 0.2, 1.0);
        w(&mut t, &format!("{p}.ada.weight"), 3 * h, h);
        w(&mut t, &format!("{p}.ffn.gate_proj.weight"), ffn, h);
        w(&mut t, &format!("{p}.ffn.up_proj.weight"), ffn, h);
        w(&mut t, &format!("{p}.ffn.down_proj.weight"), h, ffn);
    }
    w(&mut t, "head.latent_proj.weight", h, d);
    w(&mut t, "head.cond_proj.weight", h, h);
    for e in ["t_embed", "dt_embed", "h_embed", "omega_embed"] {
        w(&mut t, &format!("head.{e}.fc1.weight"), h, 256);
        w(&mut t, &format!("head.{e}.fc2.weight"), h, h);
    }
    w(&mut t, "head.final.ada.weight", 2 * h, h);
    w(&mut t, "head.final.proj.weight", d, h);
    std::fs::create_dir_all(dir)?;
    std::fs::write(dir.join("config.json"), cfg.to_string())?;
    crate::bagel::tiny::write_bf16(&dir.join("model.safetensors"), &t.list)
}

/// Loads [`write_head`]'s folder `dir` on the CPU (the config as the model reads it) and samples
/// a latent with guidance.
pub fn run_head(dir: &Path) -> Result<()> {
    let raw = crate::config::read_config(&dir.join("config.json"))?;
    let cfg: super::head::HeadConfig = serde_json::from_value(raw["head"].clone())?;
    let files: &'static ModelFiles = Box::leak(Box::new(ModelFiles::open(dir, true)?));
    let head = super::head::Head::load(files, cfg)?;
    let c = &head.cfg;
    let hidden: Vec<f32> = (0..c.hidden_size).map(|i| (i % 5) as f32 * 0.2).collect();
    let noise: Vec<f32> = (0..c.latent_dim).map(|i| (i % 3) as f32 - 1.0).collect();
    crate::gpu::on_cpu(|| head.sample(&hidden, &noise, c.guidance_scale));
    Ok(())
}
