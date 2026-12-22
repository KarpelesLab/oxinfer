//! A tiny random Janus language model (uniform noise from a fixed-seed generator: deterministic,
//! meaningless) for the tests of the loaders without a released checkpoint: [`write`] writes
//! `config.json` (its `language_config`) and the weights, [`run`] loads them on the CPU and runs
//! a few tokens through the decoder and the head; [`write_pro`] writes a whole Janus-Pro around
//! it (its image generation parts and VQ decoder, a byte tokenizer with the special tokens),
//! [`run_pro`] loads it and generates an image.

use super::llm::{LlamaConfig, Llm};
use crate::flux::tiny::Tensors;
use crate::model::Quant;
use crate::safetensors::ModelFiles;
use anyhow::Result;
use serde_json::json;
use std::path::Path;

/// Writes a two-layer Llama decoder of width 32 (4 heads over 2 KV heads) with its head into
/// the folder `dir`.
pub fn write(dir: &Path) -> Result<()> {
    let mut t = Tensors::new(0x1a);
    write_llm(dir, &mut t, 64)?;
    crate::bagel::tiny::write_bf16(&dir.join("model.safetensors"), &t.list)
}

/// The language model of [`write`] with a vocabulary of `vocab`: its tensors into `t`, its
/// `config.json` into `dir`.
fn write_llm(dir: &Path, t: &mut Tensors, vocab: usize) -> Result<serde_json::Value> {
    let (h, inter, layers, nh, nkv) = (32, 48, 2, 4, 2);
    let hd = h / nh;
    let cfg = json!({
        "model_type": "multi_modality",
        "language_config": {
            "model_type": "llama", "hidden_size": h, "intermediate_size": inter, "num_hidden_layers": layers,
            "num_attention_heads": nh, "num_key_value_heads": nkv, "vocab_size": vocab, "rms_norm_eps": 1e-6,
            "rope_theta": 10000.0,
        },
    });
    let p = "language_model";
    let w = |t: &mut Tensors, n: &str, o: usize, i: usize| t.add(&format!("{n}.weight"), &[o, i], 2.0 / (i as f32).sqrt(), 0.0);
    t.add(&format!("{p}.model.embed_tokens.weight"), &[vocab, h], 0.6, 0.0);
    t.add(&format!("{p}.model.norm.weight"), &[h], 0.2, 1.0);
    w(t, &format!("{p}.lm_head"), vocab, h);
    for i in 0..layers {
        let l = format!("{p}.model.layers.{i}");
        t.add(&format!("{l}.input_layernorm.weight"), &[h], 0.2, 1.0);
        t.add(&format!("{l}.post_attention_layernorm.weight"), &[h], 0.2, 1.0);
        for (n, o, k) in [
            ("self_attn.q_proj", nh * hd, h),
            ("self_attn.k_proj", nkv * hd, h),
            ("self_attn.v_proj", nkv * hd, h),
            ("self_attn.o_proj", h, nh * hd),
            ("mlp.gate_proj", inter, h),
            ("mlp.up_proj", inter, h),
            ("mlp.down_proj", h, inter),
        ] {
            w(t, &format!("{l}.{n}"), o, k);
        }
    }
    std::fs::create_dir_all(dir)?;
    std::fs::write(dir.join("config.json"), cfg.to_string())?;
    Ok(cfg)
}

/// The special tokens Janus-Pro looks up.
const SPECIAL: [&str; 5] = [
    "<begin_of_image>",
    "<end_of_image>",
    "<image_placeholder>",
    "<｜▁pad▁｜>",
    "<｜end▁of▁sentence｜>",
];

/// Writes a whole tiny Janus-Pro into the folder `dir`: [`write`]'s language model over a byte
/// tokenizer and the special tokens Janus-Pro looks up, 32 image codes of 8 values, the generation head and aligner, and
/// a VQ decoder of 32 channels with five upsamplings (a 12 x 12 grid of tokens per 384 x 384
/// image). No understanding tower (SigLIP-L's sizes are fixed).
pub fn write_pro(dir: &Path) -> Result<()> {
    write_pro_with(dir, false)
}

/// [`write_pro`] with (`und`) the understanding tower: SigLIP-L at its fixed width (1024, 16
/// heads, 16-pixel patches), one block (`select_layer` 1) on 32-pixel images (a 2 x 2 grid),
/// and the aligner into the language model.
pub fn write_pro_und(dir: &Path) -> Result<()> {
    write_pro_with(dir, true)
}

fn write_pro_with(dir: &Path, und: bool) -> Result<()> {
    let (h, codes, cd, te, c) = (32usize, 32usize, 8usize, 32usize, 32usize);
    let mut t = Tensors::new(0x1b);
    let mut cfg = write_llm(dir, &mut t, 256 + SPECIAL.len())?;
    if und {
        let (w, size, patch) = (1024usize, 32usize, 16usize);
        let grid = size / patch;
        cfg["vision_config"] = json!({"cls": "CLIPVisionTower", "params": {
            "model_name": "siglip_large_patch16_384", "image_size": size, "select_layer": 1}});
        cfg["aligner_config"] = json!({"cls": "MlpProjector", "params": {"depth": 2, "input_dim": w, "n_embed": h}});
        let v = "vision_model.vision_tower";
        t.add(&format!("{v}.pos_embed"), &[1, grid * grid, w], 0.2, 0.0);
        t.linear(&format!("{v}.patch_embed.proj"), w, 3 * patch * patch);
        let b = format!("{v}.blocks.0");
        for n in ["norm1", "norm2"] {
            t.add(&format!("{b}.{n}.weight"), &[w], 0.2, 1.0);
            t.add(&format!("{b}.{n}.bias"), &[w], 0.1, 0.0);
        }
        t.linear(&format!("{b}.attn.qkv"), 3 * w, w);
        t.linear(&format!("{b}.attn.proj"), w, w);
        t.linear(&format!("{b}.mlp.fc1"), 4 * w, w);
        t.linear(&format!("{b}.mlp.fc2"), w, 4 * w);
        t.add(&format!("{v}.norm.weight"), &[w], 0.2, 1.0);
        t.add(&format!("{v}.norm.bias"), &[w], 0.1, 0.0);
        t.linear("aligner.layers.0", h, w);
        t.linear("aligner.layers.2", h, h);
    }
    cfg["gen_vision_config"] = json!({"cls": "VQ-16", "params": {"image_token_size": codes, "n_embed": cd}});
    cfg["gen_head_config"] = json!({"params": {"image_token_embed": te, "image_token_size": codes, "n_embed": h}});
    cfg["gen_aligner_config"] = json!({"params": {"depth": 2, "input_dim": cd, "n_embed": h}});
    std::fs::write(dir.join("config.json"), cfg.to_string())?;
    let tok = crate::inkling::tiny::byte_tokenizer(&SPECIAL, 256);
    std::fs::write(dir.join("tokenizer.json"), tok.to_string())?;
    t.add("gen_embed.weight", &[codes, cd], 1.0, 0.0);
    t.linear("gen_aligner.layers.0", h, cd);
    t.linear("gen_aligner.layers.2", h, h);
    t.linear("gen_head.output_mlp_projector", te, h);
    t.linear("gen_head.vision_head", codes, te);
    let p = "gen_vision_model";
    t.add(&format!("{p}.quantize.embedding.weight"), &[codes, cd], 1.0, 0.0);
    let conv = |t: &mut Tensors, n: &str, o: usize, i: usize, k: usize| {
        t.add(&format!("{n}.weight"), &[o, i, k, k], 1.0 / ((i * k * k) as f32).sqrt(), 0.0);
        t.add(&format!("{n}.bias"), &[o], 0.1, 0.0);
    };
    let norm = |t: &mut Tensors, n: &str| {
        t.add(&format!("{n}.weight"), &[c], 0.2, 1.0);
        t.add(&format!("{n}.bias"), &[c], 0.1, 0.0);
    };
    let res = |t: &mut Tensors, n: &str| {
        norm(t, &format!("{n}.norm1"));
        conv(t, &format!("{n}.conv1"), c, c, 3);
        norm(t, &format!("{n}.norm2"));
        conv(t, &format!("{n}.conv2"), c, c, 3);
    };
    let attn = |t: &mut Tensors, n: &str| {
        norm(t, &format!("{n}.norm"));
        for q in ["q", "k", "v", "proj_out"] {
            conv(t, &format!("{n}.{q}"), c, c, 1);
        }
    };
    conv(&mut t, &format!("{p}.post_quant_conv"), cd, cd, 1);
    let d = format!("{p}.decoder");
    conv(&mut t, &format!("{d}.conv_in"), c, cd, 3);
    res(&mut t, &format!("{d}.mid.0"));
    attn(&mut t, &format!("{d}.mid.1"));
    res(&mut t, &format!("{d}.mid.2"));
    for l in 0..6 {
        res(&mut t, &format!("{d}.conv_blocks.{l}.res.0"));
        if l == 0 {
            attn(&mut t, &format!("{d}.conv_blocks.{l}.attn.0"));
        }
        if l < 5 {
            conv(&mut t, &format!("{d}.conv_blocks.{l}.upsample.conv"), c, c, 3);
        }
    }
    norm(&mut t, &format!("{d}.norm_out"));
    conv(&mut t, &format!("{d}.conv_out"), 3, c, 3);
    crate::bagel::tiny::write_bf16(&dir.join("model.safetensors"), &t.list)
}

/// Loads [`write_pro`]'s folder `dir` on the CPU (generation only) and generates an image with
/// guidance.
pub fn run_pro(dir: &Path) -> Result<()> {
    let mut o = super::JanusOptions::default();
    (o.device, o.generation, o.understanding) = (crate::platform::DevicePref::Cpu, true, false);
    crate::gpu::on_cpu(|| {
        let j = super::Janus::load(&dir.to_string_lossy(), &o)?;
        j.generate_image("a cat", &super::ImageOptions::default())?;
        Ok(())
    })
}

/// The special tokens JanusFlow looks up.
const SPECIAL_FLOW: [&str; 6] = [
    "<image_beg>",
    "<image_end>",
    "<image_placeholder>",
    "<｜▁pad▁｜>",
    "<｜end▁of▁sentence｜>",
    "<｜begin▁of▁generation｜>",
];

/// Writes a whole tiny JanusFlow into the folder `dir`: [`write`]'s language model over a byte
/// tokenizer with the tokens JanusFlow looks up, the rectified-flow encoder and decoder
/// (`ShallowUViT`, 16 channels, one ConvNeXt block each, 2 x 2 patches of the 4-channel latent)
/// with their aligners, and the tiny SD VAE (`sd::tiny::write_vae`) in `vae/`.
pub fn write_flow(dir: &Path) -> Result<()> {
    let (h, c) = (32usize, 16usize);
    let mut t = Tensors::new(0x1f);
    let mut cfg = write_llm(dir, &mut t, 256 + SPECIAL_FLOW.len())?;
    cfg["vision_gen_enc_config"] = json!({"cls": "ShallowUViTEncoder", "params": {
        "block_out_channels": [c], "input_channels": 4, "stride": 2, "kernel_size": 2, "padding": 0,
        "layers_in_middle": 1, "norm_eps": 1e-6}});
    cfg["vision_gen_dec_config"] = json!({"cls": "ShallowUViTDecoder", "params": {
        "in_channels": c, "out_channels": 4, "upsamples": 1, "layers_in_middle": 1, "norm_eps": 1e-6}});
    std::fs::write(dir.join("config.json"), cfg.to_string())?;
    let tok = crate::inkling::tiny::byte_tokenizer(&SPECIAL_FLOW, 256);
    std::fs::write(dir.join("tokenizer.json"), tok.to_string())?;
    let convnext = |t: &mut Tensors, p: &str, c: usize| {
        t.add(&format!("{p}.depthwise.weight"), &[c, 1, 7, 7], 0.3, 0.0);
        t.add(&format!("{p}.depthwise.bias"), &[c], 0.1, 0.0);
        t.add(&format!("{p}.norm.weight"), &[c], 0.2, 1.0);
        t.linear(&format!("{p}.channelwise_linear_1"), 4 * c, c);
        t.add(&format!("{p}.channelwise_norm.weight"), &[4 * c], 0.2, 0.0);
        t.add(&format!("{p}.channelwise_norm.bias"), &[4 * c], 0.1, 0.0);
        t.linear(&format!("{p}.channelwise_linear_2"), c, 4 * c);
        t.linear(&format!("{p}.cond_embeds_mapper"), 2 * c, h);
    };
    let e = "vision_gen_enc_model";
    t.linear(&format!("{e}.time_embed.linear_1"), h, c);
    t.linear(&format!("{e}.time_embed.linear_2"), h, h);
    t.linear(&format!("{e}.in_conv"), c, 4 * 2 * 2);
    convnext(&mut t, &format!("{e}.mid_block.res_blocks.0"), c);
    t.linear("vision_gen_enc_aligner", h, c);
    let d = "vision_gen_dec_model";
    t.add("vision_gen_dec_aligner_norm.weight", &[h], 0.2, 1.0);
    t.linear("vision_gen_dec_aligner", c, h);
    t.add(&format!("{d}.input_norm.weight"), &[c], 0.2, 1.0);
    convnext(&mut t, &format!("{d}.mid_block.res_blocks.0"), 2 * c);
    t.add(&format!("{d}.out_convs.0.norm.weight"), &[2 * c], 0.2, 1.0);
    t.linear(&format!("{d}.out_convs.0.unpatch_conv"), 4 * 4, 2 * c);
    crate::bagel::tiny::write_bf16(&dir.join("model.safetensors"), &t.list)?;
    crate::sd::tiny::write_vae(&dir.join("vae"))
}

/// Loads [`write_flow`]'s folder `dir` on the CPU (generation only) and generates an image in
/// two guided steps.
pub fn run_flow(dir: &Path) -> Result<()> {
    let mut o = super::JanusOptions::default();
    (o.device, o.generation, o.understanding) = (crate::platform::DevicePref::Cpu, true, false);
    crate::gpu::on_cpu(|| {
        let j = super::Janus::load(&dir.to_string_lossy(), &o)?;
        let io = super::ImageOptions {
            steps: 2,
            ..Default::default()
        };
        j.generate_image("a cat", &io)?;
        Ok(())
    })
}

/// Loads [`write_pro_und`]'s folder `dir` on the CPU (understanding only) and answers a
/// question about a 40 x 24 picture with a few tokens.
pub fn run_pro_und(dir: &Path) -> Result<()> {
    let mut o = super::JanusOptions::default();
    (o.device, o.generation, o.understanding) = (crate::platform::DevicePref::Cpu, false, true);
    crate::gpu::on_cpu(|| {
        let j = super::Janus::load(&dir.to_string_lossy(), &o)?;
        let pic = crate::video::RgbImage {
            width: 40,
            height: 24,
            data: (0..40 * 24 * 3).map(|i| (i * 37 % 251) as u8).collect(),
        };
        let c = super::ChatOptions {
            max_tokens: 3,
            ..Default::default()
        };
        j.understand("what?", &[pic], &c, &mut |_| crate::generate::Flow::Continue)?;
        Ok(())
    })
}

/// Loads [`write`]'s folder `dir` on the CPU and runs three tokens through the decoder and the
/// head.
pub fn run(dir: &Path) -> Result<()> {
    let cfg = crate::config::read_config(&dir.join("config.json"))?;
    let lcfg = LlamaConfig::from_json(&cfg["language_config"])?;
    let files = ModelFiles::open(dir, true)?;
    let llm = Llm::load(lcfg, &files, "language_model.", Quant::Bf16)?;
    crate::gpu::on_cpu(|| {
        let mut st = llm.new_state(1);
        let x = llm.forward(&mut st, llm.embed(&[1, 2, 3]), 3);
        llm.logits(&x, 3);
    });
    Ok(())
}

#[cfg(test)]
mod tests {
    /// The whole JanusFlow loads and generates.
    #[test]
    fn tiny_flow_runs() {
        let dir = crate::testdir::path("janus-flow");
        super::write_flow(&dir).unwrap();
        super::run_flow(&dir).unwrap();
    }

    /// The understanding tower (SigLIP-L at its fixed width) loads and answers.
    #[test]
    fn tiny_understanding_runs() {
        let dir = crate::testdir::path("janus-pro-und");
        super::write_pro_und(&dir).unwrap();
        super::run_pro_und(&dir).unwrap();
    }
}
