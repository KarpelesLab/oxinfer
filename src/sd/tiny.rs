//! A tiny random Stable Diffusion 1.x UNet in diffusers' layout (uniform noise from a fixed-seed
//! generator: deterministic, meaningless) for the tests of the loaders without a released one:
//! [`write_unet`] writes a `unet/` folder, [`run_unet`] loads it on the CPU and runs one pass;
//! [`write_pipeline`] writes a whole pipeline around it (CLIP text encoder and tokenizer, VAE,
//! scheduler), [`run_pipeline`] loads it and generates and edits a 64 x 64 image;
//! [`write_xl_pipeline`] writes an SDXL one (a second text encoder, the added conditioning),
//! which [`run_pipeline`] runs too.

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
    if temb > 0 {
        t.linear(&format!("{p}.time_emb_proj"), cout, temb);
    }
    norm(t, &format!("{p}.norm2"), cout);
    conv(t, &format!("{p}.conv2"), cout, cout, 3);
    if cin != cout {
        conv(t, &format!("{p}.conv_shortcut"), cout, cin, 1);
    }
}

fn transformer(t: &mut Writer, p: &str, c: usize, cross: usize) {
    norm(t, &format!("{p}.norm"), c);
    conv(t, &format!("{p}.proj_in"), c, c, 1);
    let b = format!("{p}.transformer_blocks.0");
    for n in ["norm1", "norm2", "norm3"] {
        norm(t, &format!("{b}.{n}"), c);
    }
    for (a, kv) in [("attn1", c), ("attn2", cross)] {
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
    write_unet_with(dir, CROSS, None, 4)
}

/// [`write_unet`] with a cross-attention width of `cross` and (`add`: the pooled embedding's
/// width and a time id's) SDXL's added conditioning.
pub(crate) fn write_unet_with(dir: &Path, cross: usize, add: Option<(usize, usize)>, input: usize) -> Result<()> {
    let (c0, c1, temb) = (32, 64, 128);
    let mut cfg = json!({
        "_class_name": "UNet2DConditionModel", "sample_size": 8, "in_channels": input, "out_channels": 4,
        "block_out_channels": [c0, c1], "layers_per_block": 1, "attention_head_dim": 2,
        "cross_attention_dim": cross, "norm_eps": 1e-5, "flip_sin_to_cos": true, "freq_shift": 0,
        "down_block_types": ["CrossAttnDownBlock2D", "DownBlock2D"],
        "up_block_types": ["UpBlock2D", "CrossAttnUpBlock2D"],
    });
    let mut t = Writer::new(0x5d);
    conv(&mut t, "conv_in", c0, input, 3);
    t.linear("time_embedding.linear_1", temb, c0);
    t.linear("time_embedding.linear_2", temb, temb);
    if let Some((pooled, time_dim)) = add {
        cfg["addition_embed_type"] = json!("text_time");
        cfg["addition_time_embed_dim"] = json!(time_dim);
        cfg["projection_class_embeddings_input_dim"] = json!(pooled + 6 * time_dim);
        t.linear("add_embedding.linear_1", temb, pooled + 6 * time_dim);
        t.linear("add_embedding.linear_2", temb, temb);
    }
    let transformer = |t: &mut Writer, p: &str, c: usize| transformer(t, p, c, cross);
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

/// The tiny CLIP text encoder's vocabulary: the start and end markers, then each lowercase letter
/// alone and ending a word.
fn clip_vocab() -> Vec<String> {
    let mut v = vec!["<|startoftext|>".to_string(), "<|endoftext|>".to_string()];
    for c in 'a'..='z' {
        v.push(c.to_string());
        v.push(format!("{c}</w>"));
    }
    v.push("ca".into());
    v
}

/// Writes a tiny CLIP text encoder (`config.json`, `model.safetensors`, width [`CROSS`], two
/// heads, one layer, 8 positions) into `dir` and its tokenizer into `tok`.
pub fn write_clip(dir: &Path, tok: &Path) -> Result<()> {
    write_clip_with(dir, tok, CROSS, None)
}

/// [`write_clip`] of width `h` and (`proj`) a `text_projection` to that many values, as SDXL's
/// second encoder (`CLIPTextModelWithProjection`).
fn write_clip_with(dir: &Path, tok: &Path, h: usize, proj: Option<usize>) -> Result<()> {
    write_clip_named(dir, tok, h, proj, "text_model.", 1)
}

/// [`write_clip`] as transformers 5 saves a `CLIPTextModel`: without the `text_model.` level.
/// The same weights.
#[cfg(test)]
pub(crate) fn write_clip_flat(dir: &Path, tok: &Path) -> Result<()> {
    write_clip_named(dir, tok, CROSS, None, "", 1)
}

#[cfg(test)]
pub(crate) fn write_deep_clip(dir: &Path) -> Result<()> {
    write_clip_named(&dir.join("text_encoder"), &dir.join("tokenizer"), CROSS, None, "text_model.", 3)
}

fn write_clip_named(dir: &Path, tok: &Path, h: usize, proj: Option<usize>, p: &str, depth: usize) -> Result<()> {
    let (ff, pos) = (48, 8);
    let vocab = clip_vocab();
    let cfg = json!({
        "architectures": [if proj.is_some() { "CLIPTextModelWithProjection" } else { "CLIPTextModel" }], "hidden_size": h, "intermediate_size": ff,
        "num_attention_heads": 2, "num_hidden_layers": depth, "max_position_embeddings": pos,
        "vocab_size": vocab.len(), "hidden_act": "quick_gelu", "layer_norm_eps": 1e-5,
    });
    let mut t = Writer::new(0xc1);
    t.add(&format!("{p}embeddings.token_embedding.weight"), &[vocab.len(), h], 0.5, 0.0);
    t.add(&format!("{p}embeddings.position_embedding.weight"), &[pos, h], 0.2, 0.0);
    for i in 0..depth {
        let l = format!("{p}encoder.layers.{i}");
        norm(&mut t, &format!("{l}.layer_norm1"), h);
        for n in ["q_proj", "k_proj", "v_proj", "out_proj"] {
            t.linear(&format!("{l}.self_attn.{n}"), h, h);
        }
        norm(&mut t, &format!("{l}.layer_norm2"), h);
        t.linear(&format!("{l}.mlp.fc1"), ff, h);
        t.linear(&format!("{l}.mlp.fc2"), h, ff);
    }
    norm(&mut t, &format!("{p}final_layer_norm"), h);
    if let Some(n) = proj {
        t.add("text_projection.weight", &[n, h], 0.3, 0.0);
    }
    std::fs::create_dir_all(dir)?;
    std::fs::write(dir.join("config.json"), serde_json::to_vec(&cfg)?)?;
    t.write(&dir.join("model.safetensors"))?;
    std::fs::create_dir_all(tok)?;
    let ids: serde_json::Map<String, serde_json::Value> = vocab.iter().enumerate().map(|(i, s)| (s.clone(), json!(i))).collect();
    std::fs::write(tok.join("vocab.json"), serde_json::to_vec(&ids)?)?;
    std::fs::write(tok.join("merges.txt"), "#version: 0.2\nc a\n")?;
    let tc = json!({
        "model_max_length": pos, "bos_token": "<|startoftext|>", "eos_token": "<|endoftext|>",
        "pad_token": "<|endoftext|>",
    });
    Ok(std::fs::write(tok.join("tokenizer_config.json"), serde_json::to_vec(&tc)?)?)
}

fn mid_attn(t: &mut Writer, p: &str, c: usize, old_names: bool) {
    norm(t, &format!("{p}.group_norm"), c);
    let names = if old_names {
        ["query", "key", "value", "proj_attn"]
    } else {
        ["to_q", "to_k", "to_v", "to_out.0"]
    };
    for n in names {
        t.linear(&format!("{p}.{n}"), c, c);
    }
}

/// Writes a tiny `AutoencoderKL` (`config.json`, `diffusion_pytorch_model.safetensors`): 32
/// channels throughout, four blocks each way (three resamplings: 8 x), 4 latent channels, the
/// encoder included.
pub fn write_vae(dir: &Path) -> Result<()> {
    write_vae_with(dir, false)
}

/// [`write_vae`], with the attention's projections named as diffusers named them before 0.16
/// when `old_names` (`query`, `key`, `value`, `proj_attn`): the same weights.
pub(crate) fn write_vae_with(dir: &Path, old_names: bool) -> Result<()> {
    let (c, lc) = (32, 4);
    let cfg = json!({
        "_class_name": "AutoencoderKL", "in_channels": 3, "out_channels": 3, "latent_channels": lc,
        "block_out_channels": [c, c, c, c], "layers_per_block": 1, "norm_num_groups": 32,
        "sample_size": 64, "scaling_factor": 0.18215,
        "down_block_types": ["DownEncoderBlock2D", "DownEncoderBlock2D", "DownEncoderBlock2D", "DownEncoderBlock2D"],
        "up_block_types": ["UpDecoderBlock2D", "UpDecoderBlock2D", "UpDecoderBlock2D", "UpDecoderBlock2D"],
    });
    let mut t = Writer::new(0x7a);
    conv(&mut t, "encoder.conv_in", c, 3, 3);
    for b in 0..4 {
        resnet(&mut t, &format!("encoder.down_blocks.{b}.resnets.0"), c, c, 0);
        if b < 3 {
            conv(&mut t, &format!("encoder.down_blocks.{b}.downsamplers.0.conv"), c, c, 3);
        }
    }
    for (p, cout) in [("encoder", 2 * lc), ("decoder", 3)] {
        resnet(&mut t, &format!("{p}.mid_block.resnets.0"), c, c, 0);
        mid_attn(&mut t, &format!("{p}.mid_block.attentions.0"), c, old_names);
        resnet(&mut t, &format!("{p}.mid_block.resnets.1"), c, c, 0);
        norm(&mut t, &format!("{p}.conv_norm_out"), c);
        conv(&mut t, &format!("{p}.conv_out"), cout, c, 3);
    }
    conv(&mut t, "quant_conv", 2 * lc, 2 * lc, 1);
    conv(&mut t, "post_quant_conv", lc, lc, 1);
    conv(&mut t, "decoder.conv_in", c, lc, 3);
    for b in 0..4 {
        resnet(&mut t, &format!("decoder.up_blocks.{b}.resnets.0"), c, c, 0);
        if b < 3 {
            conv(&mut t, &format!("decoder.up_blocks.{b}.upsamplers.0.conv"), c, c, 3);
        }
    }
    std::fs::create_dir_all(dir)?;
    std::fs::write(dir.join("config.json"), serde_json::to_vec(&cfg)?)?;
    t.write(&dir.join("diffusion_pytorch_model.safetensors"))
}

/// Writes a whole tiny SD 1.x pipeline folder: `model_index.json`, the text encoder and its
/// tokenizer ([`write_clip`]), the UNet ([`write_unet`]), the VAE ([`write_vae`]) and an Euler
/// scheduler.
pub fn write_pipeline(dir: &Path) -> Result<()> {
    std::fs::create_dir_all(dir)?;
    let index = json!({
        "_class_name": "StableDiffusionPipeline", "_diffusers_version": "0.30.0",
        "text_encoder": ["transformers", "CLIPTextModel"], "tokenizer": ["transformers", "CLIPTokenizer"],
        "unet": ["diffusers", "UNet2DConditionModel"], "vae": ["diffusers", "AutoencoderKL"],
        "scheduler": ["diffusers", "EulerDiscreteScheduler"],
    });
    std::fs::write(dir.join("model_index.json"), serde_json::to_vec(&index)?)?;
    write_clip(&dir.join("text_encoder"), &dir.join("tokenizer"))?;
    write_unet(&dir.join("unet"))?;
    write_vae(&dir.join("vae"))?;
    let sched = json!({
        "_class_name": "EulerDiscreteScheduler", "num_train_timesteps": 1000, "beta_start": 0.00085,
        "beta_end": 0.012, "beta_schedule": "scaled_linear", "prediction_type": "epsilon",
        "timestep_spacing": "leading", "steps_offset": 1,
    });
    std::fs::create_dir_all(dir.join("scheduler"))?;
    Ok(std::fs::write(
        dir.join("scheduler/scheduler_config.json"),
        serde_json::to_vec(&sched)?,
    )?)
}

/// Writes a whole tiny SDXL pipeline folder: [`write_pipeline`]'s with a second text encoder
/// (width 16, a 12-wide projection: the pooled embedding) and its tokenizer, and a UNet whose
/// cross-attention takes both encoders' states (24 + 16) and whose added conditioning takes
/// the pooled embedding and six size ids of 8.
pub fn write_xl_pipeline(dir: &Path) -> Result<()> {
    let (h2, pooled, time_dim) = (16, 12, 8);
    write_pipeline(dir)?;
    let index = json!({
        "_class_name": "StableDiffusionXLPipeline", "_diffusers_version": "0.30.0",
        "text_encoder": ["transformers", "CLIPTextModel"], "tokenizer": ["transformers", "CLIPTokenizer"],
        "text_encoder_2": ["transformers", "CLIPTextModelWithProjection"], "tokenizer_2": ["transformers", "CLIPTokenizer"],
        "unet": ["diffusers", "UNet2DConditionModel"], "vae": ["diffusers", "AutoencoderKL"],
        "scheduler": ["diffusers", "EulerDiscreteScheduler"], "force_zeros_for_empty_prompt": true,
    });
    std::fs::write(dir.join("model_index.json"), serde_json::to_vec(&index)?)?;
    write_clip_with(&dir.join("text_encoder_2"), &dir.join("tokenizer_2"), h2, Some(pooled))?;
    write_unet_with(&dir.join("unet"), CROSS + h2, Some((pooled, time_dim)), 4)
}

/// A deterministic LoCon on the input convolution and a PEFT pair on the first CLIP
/// encoder, compatible with both tiny pipelines.
pub fn write_lora(path: &Path) -> Result<()> {
    let mut t = Writer::new(0xad);
    t.add("lora_unet_conv_in.lora_down.weight", &[2, 4, 3, 3], 0.45, 0.0);
    t.add("lora_unet_conv_in.lora_up.weight", &[32, 2, 1, 1], 0.45, 0.0);
    let p = "text_encoder.text_model.encoder.layers.0.self_attn.v_proj";
    t.add(&format!("{p}.lora_A.weight"), &[2, CROSS], 0.5, 0.0);
    t.add(&format!("{p}.lora_B.weight"), &[CROSS, 2], 0.5, 0.0);
    t.write(path)
}

/// Loads the pipeline folder `dir` on the CPU, generates a 64 x 64 image in two steps (with
/// guidance) and edits it (image-to-image, the VAE's encoder).
pub fn run_pipeline(dir: &Path) -> Result<()> {
    crate::gpu::on_cpu(|| {
        let p = super::Pipeline::load(dir)?;
        let mut prm = p.params("a cat");
        (prm.steps, prm.width, prm.height) = (2, 64, 64);
        let (img, _) = p.generate(&prm, &mut |_, _| {})?;
        let img = crate::video::RgbImage {
            width: img.width,
            height: img.height,
            data: img.rgb,
        };
        prm.steps = 4;
        p.img2img(&prm, &img, 0.5, &mut |_, _| {})?;
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sd::{EditInput, Pipeline};
    use crate::video::RgbImage;

    #[test]
    fn batches_match_individual_seeds_for_generation_and_edits() -> Result<()> {
        crate::gpu::on_cpu(|| {
            let dir = crate::testdir::TestDir::new("sd-batch-edits");
            write_pipeline(&dir)?;
            let im = RgbImage {
                width: 64,
                height: 64,
                data: (0..64 * 64 * 3).map(|i| i as u8).collect(),
            };
            let edit = EditInput::new(im.clone()).with_strength(0.5);
            let mask = EditInput::new(im.clone()).with_mask(im).with_strength(0.5);
            for (channels, inputs) in [
                (4, vec![None, Some(&edit), Some(&mask)]),
                (8, vec![Some(&edit)]),
                (9, vec![Some(&mask)]),
            ] {
                write_unet_with(&dir.join("unet"), CROSS, None, channels)?;
                let pipe = Pipeline::load(&dir)?;
                let mut params = pipe.params("forest");
                params.steps = 2;
                params.guidance = 2.;
                assert!(pipe.generate_batch(&params, None, 0, &mut |_, _, _| true).is_err());
                for e in inputs {
                    params.seed = u64::MAX;
                    let mut events = Vec::new();
                    let batch = pipe.generate_batch(&params, e, 2, &mut |i, k, n| {
                        events.push((i, k, n));
                        true
                    })?;
                    assert_eq!(batch.len(), 2);
                    assert_eq!(events.first().unwrap().0, 0);
                    assert_eq!(events.last().unwrap().0, 1);
                    assert_eq!(batch[1].1.text, 0.);
                    for (i, (im, _)) in batch.into_iter().enumerate() {
                        params.seed = u64::MAX.wrapping_add(i as u64);
                        let (single, _) = match e {
                            None => pipe.generate(&params, &mut |_, _| {})?,
                            Some(edit) => pipe.generate_from(&params, edit, &mut |_, _| {})?,
                        };
                        assert!(single.rgb == im.rgb, "batch image {i}, {channels} channels");
                    }
                }
                if channels == 4 {
                    let mut events = 0;
                    let r = pipe.generate_batch(&params, None, 2, &mut |_, _, _| {
                        events += 1;
                        false
                    });
                    assert!(r.is_err());
                    assert_eq!(events, 1);
                    pipe.generate(&params, &mut |_, _| {})?;
                }
            }
            Ok(())
        })
    }

    /// A text encoder saved without its `text_model.` level (transformers 5) is the same
    /// encoder: the same image, also with a LoRA on it in PEFT's names and in kohya's.
    #[test]
    fn a_text_encoder_without_the_text_model_level_is_the_same() -> Result<()> {
        use crate::sd::lora::LoraSpec;
        crate::gpu::on_cpu(|| {
            let dir = crate::testdir::TestDir::new("sd-flat-text-encoder");
            write_pipeline(&dir)?;
            let peft = dir.join("peft.safetensors");
            write_lora(&peft)?;
            let kohya = dir.join("kohya.safetensors");
            let mut t = Writer::new(0xae);
            let p = "lora_te_text_model_encoder_layers_0_self_attn_v_proj";
            t.add(&format!("{p}.lora_down.weight"), &[2, CROSS], 0.5, 0.0);
            t.add(&format!("{p}.lora_up.weight"), &[CROSS, 2], 0.5, 0.0);
            t.write(&kohya)?;
            let run = || -> Result<Vec<Vec<u8>>> {
                [None, Some(&peft), Some(&kohya)]
                    .into_iter()
                    .map(|l| {
                        let loras: Vec<LoraSpec> = l.into_iter().map(|p| LoraSpec::new(p, 1.0)).collect();
                        let pipe = Pipeline::load_with_loras(&dir, &loras, &mut |_| {})?;
                        let mut params = pipe.params("forest");
                        params.steps = 2;
                        params.seed = 3;
                        Ok(pipe.generate(&params, &mut |_, _| {})?.0.rgb)
                    })
                    .collect()
            };
            let nested = run()?;
            // (The LoRAs change the image: each is merged, not passed over.)
            assert!(nested[0] != nested[1] && nested[0] != nested[2]);
            write_clip_flat(&dir.join("text_encoder"), &dir.join("tokenizer"))?;
            let flat = run()?;
            assert!(nested == flat);
            // The tokenizer as transformers 5 saves it too: `tokenizer.json` alone, its merges
            // as pairs and then as lines.
            let tok = dir.join("tokenizer");
            let vocab: serde_json::Value = serde_json::from_slice(&std::fs::read(tok.join("vocab.json"))?)?;
            std::fs::remove_file(tok.join("vocab.json"))?;
            std::fs::remove_file(tok.join("merges.txt"))?;
            for merges in [json!([["c", "a"]]), json!(["c a"])] {
                let t = json!({"model": {"type": "BPE", "vocab": vocab, "merges": merges}});
                std::fs::write(tok.join("tokenizer.json"), serde_json::to_vec(&t)?)?;
                assert!(nested == run()?);
            }
            Ok(())
        })
    }

    /// A VAE whose attention has the names of diffusers before 0.16 (gsdf/Counterfeit-V2.5)
    /// is the same VAE: the same image from text, and from an image (the encoder's attention).
    #[test]
    fn a_vae_with_the_old_attention_names_is_the_same() -> Result<()> {
        crate::gpu::on_cpu(|| {
            let dir = crate::testdir::TestDir::new("sd-old-vae-names");
            write_pipeline(&dir)?;
            let im = RgbImage {
                width: 64,
                height: 64,
                data: (0..64 * 64 * 3).map(|i| (i * 7) as u8).collect(),
            };
            let edit = EditInput::new(im).with_strength(0.5);
            let run = || -> Result<_> {
                let pipe = Pipeline::load(&dir)?;
                let mut params = pipe.params("forest");
                params.steps = 2;
                params.seed = 3;
                Ok((
                    pipe.generate(&params, &mut |_, _| {})?.0.rgb,
                    pipe.generate_from(&params, &edit, &mut |_, _| {})?.0.rgb,
                ))
            };
            let new = run()?;
            write_vae_with(&dir.join("vae"), true)?;
            let old = run()?;
            assert!(new == old);
            Ok(())
        })
    }

    /// The SDXL pipeline (both text encoders, the added conditioning) loads, generates and
    /// edits.
    #[test]
    fn tiny_xl_pipeline_runs() {
        let dir = crate::testdir::path("sdxl-pipeline");
        super::write_xl_pipeline(&dir).unwrap();
        super::run_pipeline(&dir).unwrap();
    }
}
