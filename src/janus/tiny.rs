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
    let (h, codes, cd, te, c) = (32usize, 32usize, 8usize, 32usize, 32usize);
    let mut t = Tensors::new(0x1b);
    let mut cfg = write_llm(dir, &mut t, 256 + SPECIAL.len())?;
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
