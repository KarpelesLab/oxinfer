//! A tiny random Janus language model (uniform noise from a fixed-seed generator: deterministic,
//! meaningless) for the tests of the loaders without a released checkpoint: [`write`] writes
//! `config.json` (its `language_config`) and the weights, [`run`] loads them on the CPU and runs
//! a few tokens through the decoder and the head.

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
    let (h, inter, layers, nh, nkv, vocab) = (32, 48, 2, 4, 2, 64);
    let hd = h / nh;
    let cfg = json!({
        "model_type": "multi_modality",
        "language_config": {
            "model_type": "llama", "hidden_size": h, "intermediate_size": inter, "num_hidden_layers": layers,
            "num_attention_heads": nh, "num_key_value_heads": nkv, "vocab_size": vocab, "rms_norm_eps": 1e-6,
            "rope_theta": 10000.0,
        },
    });
    let mut t = Tensors::new(0x1a);
    let p = "language_model";
    let w = |t: &mut Tensors, n: &str, o: usize, i: usize| t.add(&format!("{n}.weight"), &[o, i], 2.0 / (i as f32).sqrt(), 0.0);
    t.add(&format!("{p}.model.embed_tokens.weight"), &[vocab, h], 0.6, 0.0);
    t.add(&format!("{p}.model.norm.weight"), &[h], 0.2, 1.0);
    w(&mut t, &format!("{p}.lm_head"), vocab, h);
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
            w(&mut t, &format!("{l}.{n}"), o, k);
        }
    }
    std::fs::create_dir_all(dir)?;
    std::fs::write(dir.join("config.json"), cfg.to_string())?;
    crate::bagel::tiny::write_bf16(&dir.join("model.safetensors"), &t.list)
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
