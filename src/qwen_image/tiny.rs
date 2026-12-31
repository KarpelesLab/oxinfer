//! A tiny random Qwen-Image transformer in diffusers' layout (uniform noise from a fixed-seed
//! generator: deterministic, meaningless) for the tests of the loaders without a released one:
//! [`write_transformer`] writes a `transformer/` folder, [`run_transformer`] loads it on the CPU
//! and runs one denoising call; [`write_pipeline`] writes a whole text-to-image pipeline around
//! one (a tiny Qwen3 text encoder, the VAE, the scheduler), [`run_pipeline`] generates and edits
//! with it.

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
    write_transformer_sized(dir, 24, false)
}

/// [`write_transformer`] with text states of `ja`.
fn write_transformer_sized(dir: &Path, ja: usize, layered: bool) -> Result<()> {
    let (heads, hd, inc, layers) = (2, 16, 16, 2);
    let d = heads * hd;
    let mut cfg = json!({
        "_class_name": "QwenImageTransformer2DModel", "patch_size": 2, "in_channels": inc, "out_channels": 4,
        "num_layers": layers, "attention_head_dim": hd, "num_attention_heads": heads,
        "joint_attention_dim": ja, "guidance_embeds": false, "axes_dims_rope": [4, 6, 6],
    });
    let mut t = Tensors::new(0x9e);
    if layered {
        cfg["use_layer3d_rope"] = json!(true);
        cfg["use_additional_t_cond"] = json!(true);
        t.add("time_text_embed.addition_t_embedding.weight", &[2, d], 0.2, 0.0);
    }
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

/// Writes a tiny Qwen-Image VAE (`config.json`, `diffusion_pytorch_model.safetensors`; Wan 2.1's
/// layout, as Qwen-Image's): base width 8, widths 8, 16, 16, 16, one ResNet a level, 4 latent
/// channels, the encoder included.
pub fn write_vae(dir: &Path) -> Result<()> {
    write_vae_channels(dir, 3)
}

fn write_vae_channels(dir: &Path, channels: usize) -> Result<()> {
    // Layered always runs at 640 or 1024, so keep the fixture narrow
    // with a further downsampling level to shorten the joint sequence.
    let (b, mult): (usize, &[usize]) = if channels == 4 { (4, &[1, 2, 2, 2, 2]) } else { (8, &[1, 2, 2, 2]) };
    let (z, nrb) = (4usize, 1usize);
    let cfg = json!({
        "_class_name": "AutoencoderKLQwenImage", "base_dim": b, "z_dim": z, "dim_mult": mult,
        "num_res_blocks": nrb, "attn_scales": [], "temperal_downsample": [false, true, true], "dropout": 0.0,
        "latents_mean": [0.1, -0.2, 0.05, 0.0], "latents_std": [1.5, 2.0, 1.8, 2.2],
    });
    let mut t = Tensors::new(0x9ea);
    let conv3 = |t: &mut Tensors, p: &str, cout: usize, cin: usize, k: usize| {
        t.add(
            &format!("{p}.weight"),
            &[cout, cin, k, k, k],
            1.0 / ((cin * k * k) as f32).sqrt(),
            0.0,
        );
        t.add(&format!("{p}.bias"), &[cout], 0.1, 0.0);
    };
    let conv2 = |t: &mut Tensors, p: &str, cout: usize, cin: usize| {
        t.add(&format!("{p}.weight"), &[cout, cin, 3, 3], 1.0 / ((cin * 9) as f32).sqrt(), 0.0);
        t.add(&format!("{p}.bias"), &[cout], 0.1, 0.0);
    };
    let res = |t: &mut Tensors, p: &str, cin: usize, cout: usize| {
        t.add(&format!("{p}.norm1.gamma"), &[cin], 0.2, 1.0);
        conv3(t, &format!("{p}.conv1"), cout, cin, 3);
        t.add(&format!("{p}.norm2.gamma"), &[cout], 0.2, 1.0);
        conv3(t, &format!("{p}.conv2"), cout, cout, 3);
        if cin != cout {
            conv3(t, &format!("{p}.conv_shortcut"), cout, cin, 1);
        }
    };
    let mid = |t: &mut Tensors, p: &str, c: usize| {
        res(t, &format!("{p}.mid_block.resnets.0"), c, c);
        let a = format!("{p}.mid_block.attentions.0");
        t.add(&format!("{a}.norm.gamma"), &[c], 0.2, 1.0);
        t.add(&format!("{a}.to_qkv.weight"), &[3 * c, c, 1, 1], 0.5, 0.0);
        t.add(&format!("{a}.to_qkv.bias"), &[3 * c], 0.1, 0.0);
        t.add(&format!("{a}.proj.weight"), &[c, c, 1, 1], 0.5, 0.0);
        t.add(&format!("{a}.proj.bias"), &[c], 0.1, 0.0);
        res(t, &format!("{p}.mid_block.resnets.1"), c, c);
    };
    let dims: Vec<usize> = std::iter::once(b).chain(mult.iter().map(|m| b * m)).collect();
    let nm = mult.len();
    conv3(&mut t, "encoder.conv_in", b, channels, 3);
    let mut idx = 0;
    for i in 0..nm {
        let mut cin = dims[i];
        for _ in 0..nrb {
            res(&mut t, &format!("encoder.down_blocks.{idx}"), cin, dims[i + 1]);
            (cin, idx) = (dims[i + 1], idx + 1);
        }
        if i != nm - 1 {
            conv2(&mut t, &format!("encoder.down_blocks.{idx}.resample.1"), cin, cin);
            idx += 1;
        }
    }
    let top = dims[nm];
    mid(&mut t, "encoder", top);
    t.add("encoder.norm_out.gamma", &[top], 0.2, 1.0);
    conv3(&mut t, "encoder.conv_out", 2 * z, top, 3);
    conv3(&mut t, "quant_conv", 2 * z, 2 * z, 1);
    conv3(&mut t, "post_quant_conv", z, z, 1);
    let ddims: Vec<usize> = std::iter::once(b * mult[nm - 1]).chain(mult.iter().rev().map(|m| b * m)).collect();
    conv3(&mut t, "decoder.conv_in", ddims[0], z, 3);
    mid(&mut t, "decoder", ddims[0]);
    for i in 0..nm {
        let mut cin = if i > 0 { ddims[i] / 2 } else { ddims[i] };
        let cout = ddims[i + 1];
        for j in 0..=nrb {
            res(&mut t, &format!("decoder.up_blocks.{i}.resnets.{j}"), cin, cout);
            cin = cout;
        }
        if i != nm - 1 {
            conv2(&mut t, &format!("decoder.up_blocks.{i}.upsamplers.0.resample.1"), cout / 2, cout);
        }
    }
    t.add("decoder.norm_out.gamma", &[ddims[nm]], 0.2, 1.0);
    conv3(&mut t, "decoder.conv_out", channels, ddims[nm], 3);
    std::fs::create_dir_all(dir)?;
    std::fs::write(dir.join("config.json"), serde_json::to_vec(&cfg)?)?;
    t.write(&dir.join("diffusion_pytorch_model.safetensors"))
}

/// Writes a whole tiny Qwen-Image text-to-image pipeline folder: `model_index.json`, a tiny
/// Qwen3 language model as the text encoder (with its byte tokenizer), the transformer sized for
/// it, the VAE ([`write_vae`]) and the scheduler.
pub fn write_pipeline(dir: &Path) -> Result<()> {
    std::fs::create_dir_all(dir)?;
    let index = json!({
        "_class_name": "QwenImagePipeline", "_diffusers_version": "0.35.0",
        "scheduler": ["diffusers", "FlowMatchEulerDiscreteScheduler"],
        "text_encoder": ["transformers", "Qwen2_5_VLForConditionalGeneration"],
        "tokenizer": ["transformers", "Qwen2Tokenizer"],
        "transformer": ["diffusers", "QwenImageTransformer2DModel"], "vae": ["diffusers", "AutoencoderKLQwenImage"],
    });
    std::fs::write(dir.join("model_index.json"), serde_json::to_vec(&index)?)?;
    crate::qwen::tiny::write_dense(&dir.join("text_encoder"), false)?;
    std::fs::create_dir_all(dir.join("tokenizer"))?;
    std::fs::copy(dir.join("text_encoder/tokenizer.json"), dir.join("tokenizer/tokenizer.json"))?;
    write_transformer_sized(&dir.join("transformer"), 64, false)?;
    write_vae(&dir.join("vae"))?;
    let sched = json!({
        "_class_name": "FlowMatchEulerDiscreteScheduler", "base_image_seq_len": 256, "base_shift": 0.5,
        "max_image_seq_len": 8192, "max_shift": 0.9, "num_train_timesteps": 1000, "shift": 1.0,
        "shift_terminal": 0.02, "time_shift_type": "exponential", "use_dynamic_shifting": true,
    });
    std::fs::create_dir_all(dir.join("scheduler"))?;
    std::fs::write(dir.join("scheduler/scheduler_config.json"), serde_json::to_vec(&sched)?)?;
    Ok(())
}

/// Writes a whole tiny Qwen-Image-Edit-2509 pipeline folder (`QwenImageEditPlusPipeline`):
/// [`write_pipeline`]'s with a vision-language text encoder (`qwen::tiny::write_dense_vl`: a
/// Qwen2.5-VL tower) whose tokenizer has the vision markers.
pub fn write_edit_pipeline(dir: &Path) -> Result<()> {
    write_pipeline(dir)?;
    let mut index: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.join("model_index.json"))?)?;
    index["_class_name"] = json!("QwenImageEditPlusPipeline");
    std::fs::write(dir.join("model_index.json"), serde_json::to_vec(&index)?)?;
    let te = dir.join("text_encoder");
    std::fs::remove_dir_all(&te)?;
    crate::qwen::tiny::write_dense_vl(&te)?;
    std::fs::copy(te.join("tokenizer.json"), dir.join("tokenizer/tokenizer.json"))?;
    Ok(())
}

/// A tiny Qwen-Image-Layered pipeline with a captioner, 3D RoPE and RGBA VAE.
pub fn write_layered_pipeline(dir: &Path) -> Result<()> {
    write_edit_pipeline(dir)?;
    let file = dir.join("model_index.json");
    let mut index: serde_json::Value = serde_json::from_slice(&std::fs::read(&file)?)?;
    index["_class_name"] = json!("QwenImageLayeredPipeline");
    std::fs::write(file, serde_json::to_vec(&index)?)?;
    // Layered uses a linear time shift without a terminal stretch.
    let file = dir.join("scheduler/scheduler_config.json");
    let mut sched: serde_json::Value = serde_json::from_slice(&std::fs::read(&file)?)?;
    sched["time_shift_type"] = json!("linear");
    sched["shift_terminal"] = json!(null);
    std::fs::write(file, serde_json::to_vec(&sched)?)?;
    write_transformer_sized(&dir.join("transformer"), 64, true)?;
    write_vae_channels(&dir.join("vae"), 4)
}

/// Loads [`write_edit_pipeline`]'s folder on the CPU and edits a 40 x 28 picture (through the
/// vision tower, and the VAE at the pipeline's fixed 1024 x 1024 area) in two guided steps.
pub fn run_edit_pipeline(dir: &Path) -> Result<()> {
    let o = super::Options {
        device: crate::platform::DevicePref::Cpu,
        ..Default::default()
    };
    crate::gpu::on_cpu(|| {
        let mut p = super::Pipeline::load(&dir.to_string_lossy(), o)?;
        let pic = |w: usize, h: usize| crate::video::RgbImage {
            width: w,
            height: h,
            data: (0..w * h * 3).map(|i| (i * 37 % 251) as u8).collect(),
        };
        let mut prm = super::Params::new("redder");
        (prm.steps, prm.width, prm.height) = (2, Some(32), Some(32));
        p.edit(&[pic(40, 28)], &prm, &mut |_, _| {})?;
        Ok(())
    })
}

/// Loads the pipeline folder `dir` on the CPU, generates a 32 x 48 image in two guided steps and
/// edits it (image to image, the VAE's encoder).
pub fn run_pipeline(dir: &Path) -> Result<()> {
    let o = super::Options {
        device: crate::platform::DevicePref::Cpu,
        ..Default::default()
    };
    crate::gpu::on_cpu(|| {
        let mut p = super::Pipeline::load(&dir.to_string_lossy(), o)?;
        let mut prm = super::Params::new("a cat");
        (prm.steps, prm.width, prm.height) = (2, Some(32), Some(48));
        let (img, _) = p.generate(&prm, &mut |_, _| {})?;
        let img = crate::video::RgbImage {
            width: img.width,
            height: img.height,
            data: img.rgb,
        };
        prm.strength = Some(0.6);
        prm.steps = 4;
        p.edit(&[img], &prm, &mut |_, _| {})?;
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The edit pipeline (the text encoder's vision tower) loads and edits, and leaves the
    /// process's `gpu::set_exact` setting as it found it (its conditioning runs with exact
    /// matmuls; putting back `gpu::exact()` instead turned "never set" into "off", which moved
    /// the other tests' CUDA GEMMs to f16 operands: `gpu::exact_setting`).
    #[test]
    fn tiny_edit_pipeline_runs() {
        let dir = crate::testdir::path("qwen-image-edit-pipeline");
        write_edit_pipeline(&dir).unwrap();
        let before = crate::gpu::exact_setting();
        run_edit_pipeline(&dir).unwrap();
        assert_eq!(crate::gpu::exact_setting(), before);
    }

    /// A VAE config with no levels (and a base width its middle blocks' weights fit) is an
    /// error, not an index past the empty `dim_mult`.
    #[test]
    fn vae_without_levels_is_an_error() {
        let dir = crate::testdir::path("qwen-image-vae-levels");
        write_vae(&dir).unwrap();
        let mut cfg: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.join("config.json")).unwrap()).unwrap();
        (cfg["base_dim"], cfg["dim_mult"]) = (json!(16), json!([]));
        std::fs::write(dir.join("config.json"), serde_json::to_vec(&cfg).unwrap()).unwrap();
        assert!(super::super::vae::Vae::load(&dir, true).is_err());
    }
}
