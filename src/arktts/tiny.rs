//! A tiny random ArkTTS language model (the slow and the fast transformer; uniform noise from a
//! fixed-seed generator: deterministic, meaningless) for the tests of the loaders without a
//! released checkpoint: [`write`] writes `config.json` and `model.safetensors`, [`run`] loads
//! them on the CPU and runs a row through the slow transformer and a frame through the fast one.

use super::lm::{Lm, LmConfig};
use crate::flux::tiny::Tensors;
use crate::safetensors::ModelFiles;
use anyhow::Result;
use serde_json::json;
use std::path::Path;

/// Writes the model into the folder `dir`: width 32 (4 heads of 8 over 2 KV heads), two slow
/// and one fast layer, 3 codebooks of 16 codes whose semantic tokens are ids 40..=55 of 64.
pub fn write(dir: &Path) -> Result<()> {
    let (d, nh, nkv, hd, inter, vocab, cs, nc) = (32, 4, 2, 8, 48, 64, 16, 3);
    let cfg = json!({
        "vocab_size": vocab, "dim": d, "n_layer": 2, "n_head": nh, "n_local_heads": nkv, "head_dim": hd,
        "intermediate_size": inter, "max_seq_len": 64, "rope_base": 10000.0, "norm_eps": 1e-6,
        "attention_qkv_bias": true, "codebook_size": cs, "num_codebooks": nc, "semantic_begin_id": 40,
        "semantic_end_id": 40 + cs - 1, "n_fast_layer": 1, "fast_dim": d, "fast_n_head": nh,
        "fast_n_local_heads": nkv, "fast_head_dim": hd, "fast_intermediate_size": inter,
        "fast_attention_qkv_bias": false, "eos_token_id": 2, "codec_filename": "codec.pth",
        "codec_sample_rate": 44100, "codec_frame_size": 2048,
    });
    let mut t = Tensors::new(0xa7);
    let w = |t: &mut Tensors, n: &str, o: usize, i: usize| t.add(n, &[o, i], 2.0 / (i as f32).sqrt(), 0.0);
    let qkv = (nh + 2 * nkv) * hd;
    for (p, n, bias) in [("layers", 2, true), ("fast_layers", 1, false)] {
        for i in 0..n {
            let b = format!("{p}.{i}");
            t.add(&format!("{b}.attention_norm.weight"), &[d], 0.2, 1.0);
            t.add(&format!("{b}.ffn_norm.weight"), &[d], 0.2, 1.0);
            w(&mut t, &format!("{b}.attention.wqkv.weight"), qkv, d);
            if bias {
                t.add(&format!("{b}.attention.wqkv.bias"), &[qkv], 0.1, 0.0);
            }
            w(&mut t, &format!("{b}.attention.wo.weight"), d, nh * hd);
            w(&mut t, &format!("{b}.feed_forward.w1.weight"), inter, d);
            w(&mut t, &format!("{b}.feed_forward.w3.weight"), inter, d);
            w(&mut t, &format!("{b}.feed_forward.w2.weight"), d, inter);
        }
    }
    t.add("embeddings.weight", &[vocab, d], 0.6, 0.0);
    t.add("codebook_embeddings.weight", &[cs * nc, d], 0.6, 0.0);
    t.add("fast_embeddings.weight", &[cs, d], 0.6, 0.0);
    w(&mut t, "fast_output.weight", cs, d);
    t.add("norm.weight", &[d], 0.2, 1.0);
    t.add("fast_norm.weight", &[d], 0.2, 1.0);
    std::fs::create_dir_all(dir)?;
    std::fs::write(dir.join("config.json"), cfg.to_string())?;
    crate::bagel::tiny::write_bf16(&dir.join("model.safetensors"), &t.list)
}

/// Loads [`write`]'s folder `dir` on the CPU (the config as the model reads it) and runs a text
/// row and a semantic row through the slow transformer, then a frame through the fast one.
pub fn run(dir: &Path) -> Result<()> {
    let cfg: LmConfig = crate::config::read_config_as(&dir.join("config.json"))?;
    let files = ModelFiles::open(dir, true)?;
    let lm = Lm::load(&files, cfg)?;
    let c = &lm.cfg;
    let mut rows = vec![0u32; 2 * (c.num_codebooks + 1)];
    rows[0] = 1;
    rows[c.num_codebooks + 1] = c.semantic_begin_id;
    crate::gpu::on_cpu(|| -> Result<()> {
        let mut cache = lm.new_cache();
        let (_, hidden) = lm.slow(&mut cache, &rows, 2)?;
        let mut fast = lm.new_fast_cache();
        lm.fast_begin(&mut fast, &hidden);
        for code in 0..c.num_codebooks.saturating_sub(1) {
            lm.fast_step(&mut fast, code as u32 % c.codebook_size.max(1) as u32)?;
        }
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A codec named by a path that leaves the model's folder is refused (the sweeps cannot set
    /// strings).
    #[test]
    fn codec_paths_outside_the_folder_are_errors() {
        let dir = crate::testdir::path("arktts-codec-name");
        write(&dir).unwrap();
        let base: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.join("config.json")).unwrap()).unwrap();
        for name in ["../codec.pth", "/etc/passwd", "voices/../../codec.pth", ""] {
            let mut cfg = base.clone();
            cfg["codec_filename"] = json!(name);
            std::fs::write(dir.join("config.json"), cfg.to_string()).unwrap();
            assert!(run(&dir).is_err(), "{name:?}");
        }
    }
}
