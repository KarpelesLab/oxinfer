//! A tiny random CellGemma checkpoint, for tests that run the pipeline end to end (the engine,
//! the server's `/v1/perturbations`) without the real model and without Python: a Gemma 4 text
//! model of 3 layers of 256 (two sliding, one full, per-layer embeddings) over a byte-level
//! `tokenizer.json` with Gemma 4's turn tokens from id 256, plus two expression decoders
//! (`decoders/tiny`, `decoders/other`) of the real shape (12 features, hidden widths 32-32-32),
//! a `controls_sample.json` with three cells of [`GENES`] and a `kg_sentences.json`. The weights
//! are noise from a fixed-seed generator (deterministic, meaningless) in float32.

use anyhow::Result;
use serde_json::{Value, json};
use std::path::Path;

/// The genes of the sample controls (and of the decoders' mean deltas).
pub const GENES: [&str; 8] = ["MYC", "GAPDH", "ACTB", "TP53", "IFNG", "CD4", "MT-CO1", "RPL3"];
/// The special tokens at their ids here (from 256).
pub const SPECIAL: [&str; 6] = ["<pad>", "<eos>", "<bos>", "<|turn>", "<turn|>", "<|think|>"];
const VOCAB: usize = 272;
const H: usize = 256;

fn lcg(s: &mut u64) -> f32 {
    *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    ((*s >> 40) as f32 / (1u64 << 24) as f32) - 0.5
}

fn rnd(s: &mut u64, n: usize, scale: f32) -> Vec<f32> {
    (0..n).map(|_| lcg(s) * scale).collect()
}

type Tensors = Vec<(String, Vec<usize>, Vec<f32>)>;

/// `tensors` (name, shape, values) as one float32 safetensors file.
pub fn write_safetensors(path: &Path, tensors: &[(String, Vec<usize>, Vec<f32>)]) -> Result<()> {
    let mut header = serde_json::Map::new();
    let mut data = Vec::new();
    for (name, shape, vals) in tensors {
        anyhow::ensure!(vals.len() == shape.iter().product::<usize>(), "{name}: shape and values differ");
        let start = data.len();
        for &v in vals {
            data.extend_from_slice(&v.to_le_bytes());
        }
        header.insert(
            name.clone(),
            json!({ "dtype": "F32", "shape": shape, "data_offsets": [start, data.len()] }),
        );
    }
    let mut j = serde_json::to_vec(&header)?;
    while !j.len().is_multiple_of(8) {
        j.push(b' ');
    }
    let mut out = (j.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(&j);
    out.extend_from_slice(&data);
    std::fs::write(path, out)?;
    Ok(())
}

/// The decoder weights of [`write_decoder`]: element `i` of each tensor is a fixed function of
/// `i` and `seed` (`tools/ref_cellgemma.py --tiny` builds the same).
pub fn decoder_tensors(seed: u64) -> Tensors {
    let f = |name: &str, shape: Vec<usize>, k: f32| {
        let n: usize = shape.iter().product();
        let v = (0..n).map(|i| (((i as f32) * 0.37 + k + seed as f32 * 0.11).sin()) * 0.5).collect();
        (name.to_string(), shape, v)
    };
    let d0 = super::FEATURES + 1;
    let mut t: Tensors = vec![
        f("bn0.weight", vec![d0], 1.0),
        f("bn0.bias", vec![d0], 2.0),
        f("bn0.running_mean", vec![d0], 3.0),
    ];
    // Positive variances.
    t.push((
        "bn0.running_var".into(),
        vec![d0],
        (0..d0).map(|i| 0.5 + 0.1 * i as f32 + seed as f32 * 0.01).collect(),
    ));
    let mut d = d0;
    for (k, h) in [32usize, 32, 32, 1].into_iter().enumerate() {
        let i = 2 * k + 1;
        t.push(f(&format!("mlp.{i}.weight"), vec![h, d], 4.0 + i as f32));
        t.push(f(&format!("mlp.{i}.bias"), vec![h], 5.0 + i as f32));
        d = h;
    }
    // The output straddles 0 (both branches of the activation).
    t.retain(|(n, _, _)| n != "mlp.7.bias");
    t.push(("mlp.7.bias".into(), vec![1], vec![if seed == 1 { -1.862 } else { -2.5 }]));
    t
}

/// Writes an expression decoder folder (`config.json`, `model.safetensors`,
/// `mean_delta_global.json` over [`GENES`]).
pub fn write_decoder(dir: &Path, seed: u64) -> Result<()> {
    std::fs::create_dir_all(dir)?;
    std::fs::write(
        dir.join("config.json"),
        json!({"input_dim": 12, "hidden_dims": [32, 32, 32]}).to_string(),
    )?;
    let mut t = decoder_tensors(seed);
    // The reference's `mlp.0` is `bn0` again.
    let bn: Vec<_> = t
        .iter()
        .filter(|(n, _, _)| n.starts_with("bn0."))
        .map(|(n, s, v)| (n.replacen("bn0", "mlp.0", 1), s.clone(), v.clone()))
        .collect();
    t.extend(bn);
    write_safetensors(&dir.join("model.safetensors"), &t)?;
    let mean: serde_json::Map<String, Value> = GENES
        .iter()
        .enumerate()
        .map(|(i, g)| (g.to_lowercase(), json!(((i as f64) * 0.9 + seed as f64).cos() * 0.8)))
        .collect();
    std::fs::write(dir.join("mean_delta_global.json"), Value::Object(mean).to_string())?;
    Ok(())
}

/// The expression of sample cell `cell` (some genes at 0, ties among the others).
pub fn sample_expression(cell: usize) -> Vec<f32> {
    (0..GENES.len())
        .map(|i| match (i + cell) % 4 {
            0 => 0.0,
            1 => 1.5,
            _ => 0.25 + 0.5 * ((i * 7 + cell * 3) % 5) as f32,
        })
        .collect()
}

/// Writes the whole checkpoint into `dir`.
pub fn write_tiny(dir: &Path, seed: u64) -> Result<()> {
    write_tiny_with(dir, seed, 0.02)
}

/// [`write_tiny`] with token embeddings (the output projection too) 25 times larger: its
/// next-token distributions have a likeliest token well apart from the others, where
/// [`write_tiny`]'s are close to uniform whatever the hidden state (two computations of
/// those cannot be told apart by their distributions: `crate::devcheck`).
pub fn write_tiny_sharp(dir: &Path, seed: u64) -> Result<()> {
    write_tiny_with(dir, seed, 0.5)
}

fn write_tiny_with(dir: &Path, seed: u64, embed: f32) -> Result<()> {
    std::fs::create_dir_all(dir)?;
    let (heads, kv, hd, ghd, inter, p) = (2usize, 1usize, 256usize, 512usize, 512usize, 64usize);
    let types = ["sliding_attention", "sliding_attention", "full_attention"];
    let nl = types.len();
    let cfg = json!({
        "architectures": ["Gemma4ForCausalLM"], "model_type": "gemma4_text", "hidden_size": H,
        "intermediate_size": inter, "num_hidden_layers": nl, "num_attention_heads": heads,
        "num_key_value_heads": kv, "num_global_key_value_heads": kv, "head_dim": hd, "global_head_dim": ghd,
        "vocab_size": VOCAB, "vocab_size_per_layer_input": VOCAB, "hidden_size_per_layer_input": p,
        "sliding_window": 16, "final_logit_softcapping": 30.0, "rms_norm_eps": 1e-6, "layer_types": types,
        "pad_token_id": 256, "eos_token_id": 257, "bos_token_id": 258, "tie_word_embeddings": true,
        "hidden_activation": "gelu_pytorch_tanh",
    });
    std::fs::write(dir.join("config.json"), serde_json::to_vec_pretty(&cfg)?)?;
    let tok = crate::inkling::tiny::byte_tokenizer(&SPECIAL, 256);
    std::fs::write(dir.join("tokenizer.json"), serde_json::to_vec(&tok)?)?;
    std::fs::write(
        dir.join("tokenizer_config.json"),
        json!({"bos_token": "<bos>", "eos_token": "<eos>", "pad_token": "<pad>"}).to_string(),
    )?;
    let mut s = seed.wrapping_mul(31).wrapping_add(5);
    let si = 2.0 / (H as f32).sqrt();
    let mut t: Tensors = vec![("model.embed_tokens.weight".into(), vec![VOCAB, H], rnd(&mut s, VOCAB * H, embed))];
    t.push((
        "model.embed_tokens_per_layer.weight".into(),
        vec![VOCAB, nl * p],
        rnd(&mut s, VOCAB * nl * p, 2.0),
    ));
    t.push((
        "model.per_layer_model_projection.weight".into(),
        vec![nl * p, H],
        rnd(&mut s, nl * p * H, si),
    ));
    let norm = |s: &mut u64, n: usize| -> Vec<f32> { rnd(s, n, 0.4).iter().map(|v| 1.0 + v).collect() };
    t.push(("model.per_layer_projection_norm.weight".into(), vec![p], norm(&mut s, p)));
    t.push(("model.norm.weight".into(), vec![H], norm(&mut s, H)));
    for (l, ty) in types.iter().enumerate() {
        let pf = format!("model.layers.{l}.");
        let d = if *ty == "sliding_attention" { hd } else { ghd };
        t.push((
            format!("{pf}self_attn.q_proj.weight"),
            vec![heads * d, H],
            rnd(&mut s, heads * d * H, si),
        ));
        t.push((format!("{pf}self_attn.k_proj.weight"), vec![kv * d, H], rnd(&mut s, kv * d * H, si)));
        t.push((format!("{pf}self_attn.v_proj.weight"), vec![kv * d, H], rnd(&mut s, kv * d * H, si)));
        t.push((
            format!("{pf}self_attn.o_proj.weight"),
            vec![H, heads * d],
            rnd(&mut s, H * heads * d, 1.0),
        ));
        // Small attention logits (Gemma 4 does not scale them).
        let q: Vec<f32> = rnd(&mut s, d, 0.4).iter().map(|v| 0.1 * (1.0 + v)).collect();
        t.push((format!("{pf}self_attn.q_norm.weight"), vec![d], q));
        t.push((format!("{pf}self_attn.k_norm.weight"), vec![d], norm(&mut s, d)));
        for n in [
            "input_layernorm",
            "post_attention_layernorm",
            "pre_feedforward_layernorm",
            "post_feedforward_layernorm",
            "post_per_layer_input_norm",
        ] {
            t.push((format!("{pf}{n}.weight"), vec![H], norm(&mut s, H)));
        }
        for (n, o, i) in [("gate", inter, H), ("up", inter, H), ("down", H, inter)] {
            t.push((format!("{pf}mlp.{n}_proj.weight"), vec![o, i], rnd(&mut s, o * i, si)));
        }
        t.push((format!("{pf}per_layer_input_gate.weight"), vec![p, H], rnd(&mut s, p * H, si)));
        t.push((format!("{pf}per_layer_projection.weight"), vec![H, p], rnd(&mut s, H * p, 0.2)));
    }
    write_safetensors(&dir.join("model.safetensors"), &t)?;

    write_decoder(&dir.join(super::DECODERS_DIR).join("tiny"), 1)?;
    write_decoder(&dir.join(super::DECODERS_DIR).join("other"), 2)?;
    let cells: Vec<Value> = (0..3)
        .map(|c| json!({"cell_id": format!("cell-{c}"), "prompt_sentence": "", "expression": sample_expression(c)}))
        .collect();
    let controls = json!({"tiny": {"cell_line": "TINY1", "cell_line_id": "CVCL_0000", "genes": GENES, "cells": cells}});
    std::fs::write(dir.join(super::CONTROLS_FILE), controls.to_string())?;
    let kg = json!({"MYC": "MYC\nMYC functional MAX\n", "IFNG": "IFNG\nIFNG functional IFNGR1\n"});
    std::fs::write(dir.join(super::KG_FILE), kg.to_string())?;
    Ok(())
}
