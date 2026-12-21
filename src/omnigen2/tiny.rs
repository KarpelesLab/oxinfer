//! A tiny random OmniGen2 transformer in diffusers' layout (uniform noise from a fixed-seed
//! generator: deterministic, meaningless) for the tests of the loaders without a released one:
//! [`write_transformer`] writes a `transformer/` folder, [`run_transformer`] loads it on the CPU
//! and runs a denoising call with a reference image.

use super::transformer::{Grid, Transformer, TransformerConfig};
use super::weights::Loader;
use crate::flux::tiny::Tensors;
use crate::model::Quant;
use crate::safetensors::ModelFiles;
use anyhow::Result;
use serde_json::json;
use std::path::Path;

/// Writes the transformer folder `dir` (`config.json`, `diffusion_pytorch_model.safetensors`):
/// width 32 in 2 heads of 16 over 1 KV head, a refiner layer of each kind and two joint layers,
/// 4 latent channels in 2 x 2 patches, text states of 24.
pub fn write_transformer(dir: &Path) -> Result<()> {
    let cfg = json!({
        "_class_name": "OmniGen2Transformer2DModel", "patch_size": 2, "in_channels": 4, "hidden_size": 32,
        "num_layers": 2, "num_refiner_layers": 1, "num_attention_heads": 2, "num_kv_heads": 1,
        "multiple_of": 16, "norm_eps": 1e-5, "axes_dim_rope": [4, 6, 6], "axes_lens": [64, 32, 32],
        "text_feat_dim": 24, "timestep_scale": 1000.0,
    });
    let c: TransformerConfig = serde_json::from_value(cfg.clone())?;
    let (d, te, hd, f, pd) = (c.hidden_size, c.temb_dim(), c.head_dim(), c.ffn_dim(), c.patch_dim());
    let kv = c.num_kv_heads * hd;
    let mut t = Tensors::new(0x02);
    let block = |t: &mut Tensors, p: &str, modulated: bool| {
        if modulated {
            t.linear(&format!("{p}.norm1.linear"), 4 * d, te);
            t.add(&format!("{p}.norm1.norm.weight"), &[d], 0.2, 1.0);
        } else {
            t.add(&format!("{p}.norm1.weight"), &[d], 0.2, 1.0);
        }
        for (n, o) in [("to_q", d), ("to_k", kv), ("to_v", kv), ("to_out.0", d)] {
            t.linear(&format!("{p}.attn.{n}"), o, d);
        }
        for (n, len) in [
            ("attn.norm_q", hd),
            ("attn.norm_k", hd),
            ("norm2", d),
            ("ffn_norm1", d),
            ("ffn_norm2", d),
        ] {
            t.add(&format!("{p}.{n}.weight"), &[len], 0.2, 1.0);
        }
        t.linear(&format!("{p}.feed_forward.linear_1"), f, d);
        t.linear(&format!("{p}.feed_forward.linear_2"), d, f);
        t.linear(&format!("{p}.feed_forward.linear_3"), f, d);
    };
    t.linear("x_embedder", d, pd);
    t.linear("ref_image_patch_embedder", d, pd);
    t.linear("time_caption_embed.timestep_embedder.linear_1", te, 256);
    t.linear("time_caption_embed.timestep_embedder.linear_2", te, te);
    t.add("time_caption_embed.caption_embedder.0.weight", &[c.text_feat_dim], 0.2, 1.0);
    t.linear("time_caption_embed.caption_embedder.1", d, c.text_feat_dim);
    for (p, n, m) in [
        ("noise_refiner", 1, true),
        ("ref_image_refiner", 1, true),
        ("context_refiner", 1, false),
        ("layers", 2, true),
    ] {
        for i in 0..n {
            block(&mut t, &format!("{p}.{i}"), m);
        }
    }
    t.linear("norm_out.linear_1", d, te);
    t.linear("norm_out.linear_2", 4 * c.out(), d);
    t.add("image_index_embedding", &[5, d], 0.2, 0.0);
    std::fs::create_dir_all(dir)?;
    std::fs::write(dir.join("config.json"), cfg.to_string())?;
    t.write(&dir.join("diffusion_pytorch_model.safetensors"))
}

/// Loads [`write_transformer`]'s folder `dir` on the CPU and runs three text tokens, a 2 x 2
/// reference image and a 2 x 3 target through it.
pub fn run_transformer(dir: &Path) -> Result<()> {
    let cfg = TransformerConfig::load(dir)?;
    let files = ModelFiles::open(dir, true)?;
    let ld = Loader {
        files: &files,
        quant: Quant::Bf16,
        prefix: String::new(),
    };
    let m = Transformer::load(cfg, &ld)?;
    let c = &m.cfg;
    let (rg, tg) = (Grid { rows: 2, cols: 2 }, Grid { rows: 2, cols: 3 });
    let pd = c.patch_dim();
    let hidden: Vec<f32> = (0..3 * c.text_feat_dim).map(|i| (i % 9) as f32 * 0.1).collect();
    let refp: Vec<f32> = (0..rg.tokens() * pd).map(|i| (i % 5) as f32 * 0.1).collect();
    let target: Vec<f32> = (0..tg.tokens() * pd).map(|i| (i % 7) as f32 * 0.1).collect();
    crate::gpu::on_cpu(|| -> Result<()> {
        let sc = m.step_cond(0.5);
        let text = m.embed_text(&hidden, 3)?;
        let r = m.embed_ref(&refp, rg, 0, &sc)?;
        let x = m.embed_noise(&target, tg, &sc)?;
        m.joint(&text, &[(&r, rg)], &x, tg, &sc)?;
        Ok(())
    })
}
