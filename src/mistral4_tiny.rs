//! A tiny random Mistral Large 4 checkpoint in transformers' naming (float32 noise from a
//! fixed-seed generator: deterministic, meaningless), for tests that run the model, the engine
//! and the server without a real one and without Python ([`write_tiny`]). It only needs to run:
//! nothing here is checked against Mistral's code.
//!
//! [`tiny_json`]: five layers of 32 (2 heads; a latent of 8, 4 rotary and 4 non-rotary lanes),
//! a NoPE layer (the fourth), a layer on another's latent cache (the second on the first's),
//! indexers of 4 heads of 8 on the first, third and fifth layers with the others on their
//! choice (`index_topk` 6, so a query past six keys attends to the six chosen), a dense first
//! layer and four routed experts (two per token) with a shared one after it, LeRoPE factors and
//! soft-capped logits. The tokenizer is a byte-level one with the chat format's tokens
//! ([`SPECIAL`]).

use crate::config::Mistral4Config;
use anyhow::{Context, Result};
use serde_json::{Value, json};
use std::path::Path;

/// The chat format's tokens, from id [`SPECIAL_BASE`] in [`write_tiny`]'s tokenizer.
pub const SPECIAL: [&str; 13] = [
    "<unk>",
    "<s>",
    "</s>",
    "[INST]",
    "[/INST]",
    "[SYSTEM_PROMPT]",
    "[/SYSTEM_PROMPT]",
    "[MODEL_SETTINGS]",
    "[/MODEL_SETTINGS]",
    "[THINK]",
    "[/THINK]",
    "[TOOL_CALLS]",
    "[AVAILABLE_TOOLS]",
];
/// The id of the first special token.
pub const SPECIAL_BASE: u32 = 256;
/// The vocabulary: the bytes and [`SPECIAL`].
pub const VOCAB: usize = 256 + SPECIAL.len();

/// The `config.json` of the tiny model; `over`: keys replaced.
pub fn tiny_json(over: Value) -> Value {
    let mut c = json!({
        "model_type": "mistral_large4",
        "hidden_size": 32, "intermediate_size": 48, "moe_intermediate_size": 16, "num_hidden_layers": 5,
        "num_attention_heads": 2, "vocab_size": VOCAB, "rms_norm_eps": 1e-5,
        "kv_lora_rank": 8, "qk_rope_head_dim": 4, "qk_nope_head_dim": 4, "v_head_dim": 8,
        "n_routed_experts": 4, "num_experts_per_tok": 2, "n_shared_experts": 1, "routed_scaling_factor": 1.5,
        "n_group": 2, "topk_group": 2, "first_k_dense_replace": 1,
        "index_topk": 6, "index_head_dim": 8, "index_n_heads": 4,
        "indexer_types": ["full", "shared", "full", "shared", "full"],
        "no_rope_layer_interval": 4,
        "kv_source_layers": [0, 0, 2, 3, 4],
        "final_logit_softcapping": 30.0,
        "eos_token_id": SPECIAL_BASE + 2, "bos_token_id": SPECIAL_BASE + 1,
    });
    for (k, v) in over.as_object().into_iter().flatten() {
        c[k] = v.clone();
    }
    c
}

/// Writes the checkpoint folder `dir` (`config.json`, `model.safetensors`, `tokenizer.json`)
/// of `tiny_json(over)` and returns its config.
pub fn write_tiny(dir: &Path, over: Value) -> Result<Mistral4Config> {
    std::fs::create_dir_all(dir).with_context(|| dir.display().to_string())?;
    let config = tiny_json(over);
    std::fs::write(dir.join("config.json"), serde_json::to_vec_pretty(&config)?)?;
    let c = Mistral4Config::load(dir)?;
    let (h, v, nh, lat) = (c.hidden_size, c.vocab_size, c.num_attention_heads, c.kv_lora_rank);
    let (ni, di, vd) = (c.index_n_heads, c.index_head_dim, c.v_head_dim);
    let (ne, mi) = (c.n_routed_experts, c.moe_intermediate_size);
    let mut seed = 0x6d697374u64;
    let mut rng = move || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (seed >> 40) as f32 / (1u64 << 23) as f32 - 1.0
    };
    let mut tensors: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
    // `scale` times uniform noise, plus `bias`.
    let mut add = |name: String, shape: &[usize], scale: f32, bias: f32| {
        let n: usize = shape.iter().product();
        let bytes = (0..n).flat_map(|_| (bias + scale * rng()).to_le_bytes()).collect();
        tensors.push((name, shape.to_vec(), bytes));
    };
    // A matrix's noise scale: unit-variance outputs for unit-variance inputs, times `gain`.
    let mat = |fan_in: usize, gain: f32| gain * (3.0 / fan_in as f32).sqrt();
    add("model.embed_tokens.weight".into(), &[v, h], 1.2, 0.0);
    add("lm_head.weight".into(), &[v, h], mat(h, 3.0), 0.0);
    add("model.norm.weight".into(), &[h], 0.2, 1.0);
    add("model.rotary_emb.alpha".into(), &[c.qk_rope_head_dim / 2], 0.3, 0.0);
    for l in 0..c.num_hidden_layers {
        let p = format!("model.layers.{l}.");
        add(format!("{p}input_layernorm.weight"), &[h], 0.2, 1.0);
        add(format!("{p}post_attention_layernorm.weight"), &[h], 0.2, 1.0);
        let ap = format!("{p}self_attn.");
        let dr = if c.has_rope(l) { c.qk_rope_head_dim } else { 0 };
        let dn = c.qk_head_dim() - dr;
        if c.kv_source(l) == l {
            add(format!("{ap}kv_a_proj_with_mqa.weight"), &[lat + dr, h], mat(h, 1.0), 0.0);
            add(format!("{ap}kv_a_layernorm.weight"), &[lat], 0.2, 1.0);
        }
        add(format!("{ap}kv_b_proj.weight"), &[nh * (dn + vd), lat], mat(lat, 1.5), 0.0);
        add(format!("{ap}q_proj.weight"), &[nh * (dn + dr), h], mat(h, 1.5), 0.0);
        add(format!("{ap}o_proj.weight"), &[h, nh * vd], mat(nh * vd, 1.0), 0.0);
        add(format!("{ap}softmax_scaling.scale"), &[nh], 0.1, 0.3);
        add(format!("{ap}softmax_scaling.bias"), &[nh], 0.2, 1.0);
        if c.full_indexer(l) {
            let ip = format!("{ap}indexer.");
            add(format!("{ip}q_input_norm.weight"), &[h], 0.2, 1.0);
            add(format!("{ip}q_input_norm.bias"), &[h], 0.2, 0.0);
            add(format!("{ip}wq_b.weight"), &[ni * di, h], mat(h, 2.0), 0.0);
            add(format!("{ip}wk.weight"), &[di, h], mat(h, 2.0), 0.0);
            add(format!("{ip}k_norm.weight"), &[di], 0.2, 1.0);
            add(format!("{ip}k_norm.bias"), &[di], 0.2, 0.0);
            add(format!("{ip}weights_proj.weight"), &[ni, h], mat(h, 1.0), 0.0);
            add(format!("{ip}softmax_scaling.scale"), &[ni], 0.1, 0.3);
            add(format!("{ip}softmax_scaling.bias"), &[ni], 0.2, 1.0);
        }
        let mp = format!("{p}mlp.");
        let mut mlp = |mp: &str, inter: usize| {
            add(format!("{mp}gate_proj.weight"), &[inter, h], mat(h, 1.0), 0.0);
            add(format!("{mp}up_proj.weight"), &[inter, h], mat(h, 1.0), 0.0);
            add(format!("{mp}down_proj.weight"), &[h, inter], mat(inter, 1.0), 0.0);
        };
        if !c.is_moe(l) {
            mlp(&mp, c.intermediate_size);
            continue;
        }
        for e in 0..ne {
            mlp(&format!("{mp}experts.{e}."), mi);
        }
        mlp(&format!("{mp}shared_experts."), mi * c.n_shared_experts);
        add(format!("{mp}gate.weight"), &[ne, h], mat(h, 3.0), 0.0);
    }
    let mut head = serde_json::Map::new();
    let mut data = Vec::new();
    for (name, shape, bytes) in tensors {
        let entry = json!({"dtype": "F32", "shape": shape, "data_offsets": [data.len(), data.len() + bytes.len()]});
        head.insert(name, entry);
        data.extend(bytes);
    }
    let mut head = Value::Object(head).to_string();
    while !head.len().is_multiple_of(8) {
        head.push(' ');
    }
    let mut file = (head.len() as u64).to_le_bytes().to_vec();
    file.extend_from_slice(head.as_bytes());
    file.extend(data);
    let path = dir.join("model.safetensors");
    std::fs::write(&path, file).with_context(|| path.display().to_string())?;
    let tok = crate::inkling::tiny::byte_tokenizer(&SPECIAL, SPECIAL_BASE);
    std::fs::write(dir.join("tokenizer.json"), serde_json::to_vec(&tok)?)?;
    Ok(c)
}
