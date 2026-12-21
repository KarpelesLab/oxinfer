//! A tiny random Fish Audio tower (uniform noise from a fixed-seed generator: deterministic,
//! meaningless) for the tests of the tower and the loaders without a released one
//! ([`write_tower`], [`run_tower`]).

use super::tower::{Tower, TowerConfig};
use crate::model::Quant;
use crate::safetensors::ModelFiles;
use anyhow::Result;
use std::path::Path;

/// Writes a random tower (3 codebooks of 16 entries, 2 shared layers, width 16) into the folder
/// `dir`: `config.json` (its `audio_decoder_config`) and `model.safetensors`.
pub fn write_tower(dir: &Path) -> Result<()> {
    let j = serde_json::json!({
        "dim": 16, "intermediate_size": 32, "n_head": 4, "n_local_heads": 2, "head_dim": 8, "norm_eps": 1e-6,
        "rope_base": 10000.0, "rotary_percent": 0.5, "vocab_size": 16, "num_codebooks": 3,
        "shared_enrichment_layers": 2, "vq_backbone_codebooks": 1,
    });
    let cfg: TowerConfig = serde_json::from_value(j.clone())?;
    let mut seed = 11u64;
    let mut rnd = |shape: &[usize]| -> Vec<f32> {
        (0..shape.iter().product())
            .map(|_| {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                ((seed >> 40) as f32 / (1u64 << 24) as f32) - 0.5
            })
            .collect()
    };
    let mut t: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
    let mut add = |n: String, shape: &[usize]| {
        let v = rnd(shape);
        t.push((n, shape.to_vec(), v));
    };
    let (d, mi, hd, v) = (cfg.dim, cfg.intermediate_size, cfg.head_dim, cfg.vocab_size);
    add("audio_decoder.codebook_embeddings.weight".into(), &[v * cfg.num_codebooks, d]);
    let layers = (0..cfg.shared_enrichment_layers)
        .map(|i| (format!("audio_decoder_mtp_shared.layers.{i}"), "semantic_embedding"))
        .chain((0..cfg.num_codebooks - 1).map(|i| (format!("audio_decoder_mtp.layers.{i}"), "codebook_embedding")));
    for (p, e) in layers {
        add(format!("{p}.{e}.weight"), &[v, d]);
        add(format!("{p}.eh_proj.weight"), &[d, 2 * d]);
        for n in [
            "enorm",
            "hnorm",
            "final_layernorm",
            "transformer_layer.attention_norm",
            "transformer_layer.ffn_norm",
        ] {
            add(format!("{p}.{n}.weight"), &[d]);
        }
        let a = format!("{p}.transformer_layer.attention");
        add(format!("{a}.q_norm.weight"), &[hd]);
        add(format!("{a}.k_norm.weight"), &[hd]);
        add(format!("{a}.wqkv.weight"), &[2 * cfg.n_head * hd + 2 * cfg.n_local_heads * hd, d]);
        add(format!("{a}.wo.weight"), &[d, cfg.n_head * hd]);
        let f = format!("{p}.transformer_layer.feed_forward");
        add(format!("{f}.w1.weight"), &[mi, d]);
        add(format!("{f}.w3.weight"), &[mi, d]);
        add(format!("{f}.w2.weight"), &[d, mi]);
    }
    for i in 0..cfg.num_codebooks - 1 {
        add(format!("audio_decoder_mtp.heads.{i}.weight"), &[v, d]);
    }
    std::fs::create_dir_all(dir)?;
    std::fs::write(
        dir.join("config.json"),
        serde_json::json!({ "audio_decoder_config": j }).to_string(),
    )?;
    crate::cellgemma::tiny::write_safetensors(&dir.join("model.safetensors"), &t)
}

/// Loads the tower of the folder `dir` ([`write_tower`]) on the CPU and runs it on three rows
/// (two audio frames and a text row) and a decoding step.
pub fn run_tower(dir: &Path) -> Result<()> {
    let j = crate::config::read_config(&dir.join("config.json"))?;
    let cfg: TowerConfig = serde_json::from_value(j["audio_decoder_config"].clone())?;
    cfg.check()?;
    let files = ModelFiles::open_file(&dir.join("model.safetensors"), true)?;
    let tower = Tower::load(cfg, &files, Quant::Bf16)?;
    let c = &tower.cfg;
    let codes: Vec<u32> = (0..c.num_codebooks as u32).map(|i| i % c.vocab_size as u32).collect();
    let hidden: Vec<f32> = (0..4 * c.dim).map(|i| (i % 11) as f32 * 0.1 - 0.5).collect();
    let rows: Vec<Option<&[u32]>> = vec![Some(&codes), Some(&codes), None];
    let next: Vec<Option<&[u32]>> = vec![Some(&codes), None, Some(&codes)];
    let mut st = tower.new_state();
    crate::gpu::on_cpu(|| {
        tower.prefill(&mut st, &hidden[..3 * c.dim], &rows, &next);
        tower.step(&mut st, &hidden[3 * c.dim..], None, Some(0), &mut |_, _| 0);
    });
    Ok(())
}
