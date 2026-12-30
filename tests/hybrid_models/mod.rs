//! `mod hybrid_models;` in an integration test: tiny Gemma 4 and Nemotron-H models at sizes
//! the CUDA device's kernels take, for the tests of a split between host and device
//! (`tests/cuda_hybrid*.rs`).

#![allow(dead_code)]

use std::path::{Path, PathBuf};

/// The vocabulary of [`tiny_gemma`].
pub const GEMMA_VOCAB: usize = 512;

/// The tiny Nemotron-H at sizes the device's kernels take (heads of 64 for the attention and
/// Mamba-2, 128 wide, as `tests/gpu_nemotron_short.rs`), in bf16 as the release, its blocks
/// `pattern` (`ME*-M*`: with the last two on the device, a Mamba-2 block and an attention block
/// there and on the host), in `dir`/`name`.
pub fn tiny_nemotron(dir: &Path, name: &str, pattern: &str) -> PathBuf {
    let dir = dir.join(name);
    std::fs::create_dir_all(&dir).unwrap();
    oxinfer::nemotron::tiny::write_engine_model(
        &dir,
        serde_json::json!({
            "torch_dtype": "bfloat16", "hybrid_override_pattern": pattern,
            "hidden_size": 128, "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 64,
            "mamba_num_heads": 4, "mamba_head_dim": 64, "n_groups": 2, "ssm_state_size": 64,
            "intermediate_size": 128, "moe_intermediate_size": 64, "moe_shared_expert_intermediate_size": 64,
        }),
    );
    dir
}

fn lcg(s: &mut u64) -> f32 {
    *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    ((*s >> 40) as f32 / (1u64 << 24) as f32) - 0.5
}

/// `tensors` (name, shape, values) as one bf16 safetensors file.
fn write_safetensors(path: &Path, tensors: &[(String, Vec<usize>, Vec<f32>)]) {
    let mut header = serde_json::Map::new();
    let mut data = Vec::new();
    for (name, shape, vals) in tensors {
        assert_eq!(vals.len(), shape.iter().product::<usize>(), "{name}");
        let start = data.len();
        for &v in vals {
            data.extend_from_slice(&((v.to_bits() + 0x8000) >> 16).to_le_bytes()[..2]);
        }
        header.insert(
            name.clone(),
            serde_json::json!({ "dtype": "BF16", "shape": shape, "data_offsets": [start, data.len()] }),
        );
    }
    let mut json = serde_json::to_vec(&header).unwrap();
    while !json.len().is_multiple_of(8) {
        json.push(b' ');
    }
    let mut out = (json.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(&json);
    out.extend_from_slice(&data);
    std::fs::write(path, out).unwrap();
}

/// A tiny random Gemma 4 of `layers` layers, sliding and full ones in turn (no per-layer
/// embeddings, no KV sharing): sliding layers with heads of 256 and full ones with heads of 512
/// whose keys are the values; with `moe`, 8 routed GELU experts beside each dense MLP, all of
/// them routed (a top-k of random routers puts tokens on near-ties that rounding flips). In
/// `dir`/`gemma` (`gemma-moe`), with `layers` in the name past 4.
pub fn tiny_gemma(dir: &Path, moe: bool, layers: usize) -> PathBuf {
    gemma(dir, moe, layers, 0)
}

/// A dense Gemma 4 with E2B's additional per-layer input tables.
pub fn tiny_gemma_ple(dir: &Path) -> PathBuf {
    gemma(dir, false, 4, 64)
}

fn gemma(dir: &Path, moe: bool, layers: usize, ple: usize) -> PathBuf {
    let base = if moe {
        "gemma-moe"
    } else if ple > 0 {
        "gemma-ple"
    } else {
        "gemma"
    };
    let dir = dir.join(if layers == 4 {
        base.to_string()
    } else {
        format!("{base}-{layers}")
    });
    std::fs::create_dir_all(&dir).unwrap();
    const H: usize = 256;
    let (n_exp, mi) = (8usize, 128usize);
    let (heads, kv, hd, ghd, inter) = (2usize, 1usize, 256usize, 512usize, 256usize);
    let types: Vec<&str> = (0..layers)
        .map(|l| if l % 2 == 0 { "sliding_attention" } else { "full_attention" })
        .collect();
    let mut cfg = serde_json::json!({
        "model_type": "gemma4_text", "hidden_size": H, "intermediate_size": inter, "num_hidden_layers": types.len(),
        "num_attention_heads": heads, "num_key_value_heads": kv, "num_global_key_value_heads": kv,
        "head_dim": hd, "global_head_dim": ghd, "attention_k_eq_v": true, "vocab_size": GEMMA_VOCAB,
        "hidden_size_per_layer_input": ple, "vocab_size_per_layer_input": GEMMA_VOCAB, "sliding_window": 24, "final_logit_softcapping": 30.0,
        "rms_norm_eps": 1e-6, "layer_types": types, "num_kv_shared_layers": 0,
    });
    if moe {
        let m = cfg.as_object_mut().unwrap();
        m.insert("enable_moe_block".into(), true.into());
        m.insert("num_experts".into(), n_exp.into());
        m.insert("top_k_experts".into(), n_exp.into());
        m.insert("moe_intermediate_size".into(), mi.into());
    }
    std::fs::write(dir.join("config.json"), serde_json::to_vec(&cfg).unwrap()).unwrap();
    let mut s = 7u64 + moe as u64;
    let mut rnd = |n: usize, scale: f32| -> Vec<f32> { (0..n).map(|_| lcg(&mut s) * scale).collect() };
    let mut t = vec![(
        "model.embed_tokens.weight".to_string(),
        vec![GEMMA_VOCAB, H],
        rnd(GEMMA_VOCAB * H, 0.2),
    )];
    let norm = |rnd: &mut dyn FnMut(usize, f32) -> Vec<f32>, name: String, n: usize| {
        let v = rnd(n, 0.4).iter().map(|v| 1.0 + v).collect();
        (name, vec![n], v)
    };
    t.push(norm(&mut rnd, "model.norm.weight".into(), H));
    if ple > 0 {
        let w = layers * ple;
        t.push((
            "model.embed_tokens_per_layer.weight".into(),
            vec![GEMMA_VOCAB, w],
            rnd(GEMMA_VOCAB * w, 0.1),
        ));
        t.push(("model.per_layer_model_projection.weight".into(), vec![w, H], rnd(w * H, 0.2)));
        t.push(norm(&mut rnd, "model.per_layer_projection_norm.weight".into(), ple));
    }
    for (l, ty) in types.iter().enumerate() {
        let p = format!("model.layers.{l}.");
        if ple > 0 {
            t.push((format!("{p}per_layer_input_gate.weight"), vec![ple, H], rnd(ple * H, 0.1)));
            t.push((format!("{p}per_layer_projection.weight"), vec![H, ple], rnd(H * ple, 0.1)));
            t.push(norm(&mut rnd, format!("{p}post_per_layer_input_norm.weight"), H));
        }
        let d = if *ty == "sliding_attention" { hd } else { ghd };
        let s_in = (H as f32).powf(-0.5) * 2.0;
        t.push((format!("{p}self_attn.q_proj.weight"), vec![heads * d, H], rnd(heads * d * H, s_in)));
        t.push((format!("{p}self_attn.k_proj.weight"), vec![kv * d, H], rnd(kv * d * H, s_in)));
        if *ty == "sliding_attention" {
            t.push((format!("{p}self_attn.v_proj.weight"), vec![kv * d, H], rnd(kv * d * H, s_in)));
        }
        t.push((format!("{p}self_attn.o_proj.weight"), vec![H, heads * d], rnd(H * heads * d, 0.1)));
        // (Attention logits of a few units: random queries and keys of norm sqrt(d) would make
        // every softmax nearly one-hot, flipped by rounding.)
        let (name, shape, q_norm) = norm(&mut rnd, format!("{p}self_attn.q_norm.weight"), d);
        t.push((name, shape, q_norm.iter().map(|v| v * 0.1).collect()));
        t.push(norm(&mut rnd, format!("{p}self_attn.k_norm.weight"), d));
        let mut norms = vec![
            "input_layernorm",
            "post_attention_layernorm",
            "pre_feedforward_layernorm",
            "post_feedforward_layernorm",
        ];
        if moe {
            norms.extend([
                "post_feedforward_layernorm_1",
                "pre_feedforward_layernorm_2",
                "post_feedforward_layernorm_2",
            ]);
        }
        for n in norms {
            t.push(norm(&mut rnd, format!("{p}{n}.weight"), H));
        }
        t.push((format!("{p}mlp.gate_proj.weight"), vec![inter, H], rnd(inter * H, s_in)));
        t.push((format!("{p}mlp.up_proj.weight"), vec![inter, H], rnd(inter * H, s_in)));
        t.push((format!("{p}mlp.down_proj.weight"), vec![H, inter], rnd(H * inter, 0.1)));
        if moe {
            t.push((format!("{p}router.proj.weight"), vec![n_exp, H], rnd(n_exp * H, 4.0)));
            t.push(norm(&mut rnd, format!("{p}router.scale"), H));
            t.push(norm(&mut rnd, format!("{p}router.per_expert_scale"), n_exp));
            t.push((
                format!("{p}experts.gate_up_proj"),
                vec![n_exp, 2 * mi, H],
                rnd(n_exp * 2 * mi * H, s_in),
            ));
            t.push((format!("{p}experts.down_proj"), vec![n_exp, H, mi], rnd(n_exp * H * mi, 0.1)));
        }
    }
    write_safetensors(&dir.join("model.safetensors"), &t);
    dir
}
