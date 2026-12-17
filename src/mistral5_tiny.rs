//! A tiny random Mistral 5 checkpoint in Mistral's layout (`params.json`,
//! `consolidated.safetensors`: noise from a fixed-seed generator, deterministic, meaningless),
//! for tests that run the model and the engine without a real one and without Python
//! ([`write_tiny`]). It only needs to run: nothing here is checked against Mistral's code
//! (`tools/ref_mistral5.py` is the independent reference a real or tiny checkpoint is compared
//! with).
//!
//! [`tiny_params`]: six blocks of 32 over three streams (`M-M*EMEM*E`: a recurrent block with a
//! dense feed-forward, one without any, attention with a mixture, a recurrent block with a
//! mixture, a bare recurrent block, attention with a mixture). Recurrent blocks have 2 heads
//! (keys of 8, values of 16, three updates); attention 4 heads of 8 over one key / value head,
//! with indexers of 2 heads of 8 (`topk` 6: a query past six positions attends to the six
//! chosen); mixtures 4 experts (two per token, hidden 64, latent 32) stored as MXFP4, as the
//! release stores them, and a shared expert.

use super::*;
use serde_json::json;

struct Rng(u64);
impl Rng {
    fn bits(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0 >> 33
    }
    fn next(&mut self) -> f32 {
        (self.bits() as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
    }
}

/// `params.json` of the tiny model with a vocabulary of `vocab` tokens; `over`: keys replaced.
pub fn tiny_params(vocab: usize, over: Value) -> Value {
    let pattern = "M-M*EMEM*E";
    let sharing: Vec<&str> = pattern.chars().map(|c| if c == '*' { "full" } else { "off" }).collect();
    let dsa = json!({"topk": 6, "n_heads": 2, "head_dim": 8, "rope_head_dim": 0, "norm_eps": 1e-6});
    let mut main_dsa = dsa.clone();
    main_dsa["sharing"] = json!(sharing.join(","));
    let mut j = json!({
        "dim": 32, "n_layers": pattern.len(), "head_dim": 8, "hidden_dim": 64, "n_heads": 4, "n_kv_heads": 1,
        "norm_eps": 1e-5, "vocab_size": vocab, "tied_embeddings": false, "max_position_embeddings": 4096,
        "nope": "nope",
        "dsa": main_dsa,
        "moe": {
            "num_experts": 4, "num_experts_per_tok": 2, "num_expert_groups": 1, "routed_scale": 3.16,
            "expert_hidden_dim": 64, "num_shared_experts": 1, "expert_latent_dim": 32, "expert_latent_rms_norm": true,
            "shortcut_moe_pos1": true, "experts_fake_quant": "mxfp4", "renorm_strategy": "NORMALIZED_SIGMOID",
            "router_bias_space": "score",
        },
        "mtp": {
            "n_layers": 1, "depth": 3, "norm_strategy": "megatron", "dspark": null, "is_moe": true, "nope": "nope",
            "shortcut_moe": true, "dsa": dsa,
        },
        "hybrid_layer_pattern": pattern,
        "layer_naming_convention": "megatron",
        "ffn_type": "squared_relu",
        "squared_relu_tanh_clamp_scale": 16.0,
        "gdp": {
            "n_qk_heads": 2, "n_v_heads": 2, "qk_head_dim": 8, "v_head_dim": 16, "conv_kernel_size": 4,
            "output_gate": "mamba2", "decay": {"activation": "softplus", "lower_bound": null}, "num_householder": 3,
        },
        "residual": {"residual_discount": null, "wide_residual": {
            "num_residuals": 3, "wide_embedding": false, "retention": {"init": 0.999, "max_forget": 0.1},
        }},
    });
    for (k, v) in over.as_object().into_iter().flatten() {
        j[k] = v.clone();
    }
    j
}

enum Data {
    /// Stored as bf16.
    F(Vec<f32>),
    /// Stored as float32 (`router_biases`).
    F32(Vec<f32>),
    U8(Vec<u8>),
}

/// Writes `params.json` and `consolidated.safetensors` of the model of `params`
/// ([`tiny_params`]) into `dir`.
pub fn write_tiny(dir: &Path, params: &Value) -> Result<Mistral5Config> {
    let c = Mistral5Config::from_json(params)?;
    let (h, v) = (c.dim, c.vocab_size);
    let mut rng = Rng(0x35a1);
    let mut tensors: Vec<(String, Vec<usize>, Data)> = Vec::new();
    let mat = |fan_in: usize, gain: f32| gain * (3.0 / fan_in as f32).sqrt();
    {
        // `scale` times uniform noise plus `bias`.
        let mut add = |name: String, shape: &[usize], scale: f32, bias: f32| {
            let n: usize = shape.iter().product();
            tensors.push((name, shape.to_vec(), Data::F((0..n).map(|_| bias + scale * rng.next()).collect())));
        };
        add("tok_embeddings.weight".into(), &[v, h], 1.5, 0.0);
        add("output.weight".into(), &[v, h], mat(h, 4.0), 0.0);
        add("norm.weight".into(), &[h], 0.2, 1.0);
        add("wide_residual_readout.read_logit".into(), &[c.streams], 1.5, 0.0);
        let conn = |add: &mut dyn FnMut(String, &[usize], f32, f32), p: String| {
            add(format!("{p}reader.read_logit"), &[c.streams], 1.5, 0.0);
            add(format!("{p}writer.write_logit"), &[c.streams], 1.5, -1.0);
            add(format!("{p}writer.discount.retention_logit"), &[c.streams], 2.0, 2.0);
        };
        let attention = |add: &mut dyn FnMut(String, &[usize], f32, f32), p: String, ic: &IndexerConfig| {
            let (q, kv) = (c.n_heads * c.head_dim, c.n_kv_heads * c.head_dim);
            add(format!("{p}wq.weight"), &[q, h], mat(h, 3.0), 0.0);
            add(format!("{p}wk.weight"), &[kv, h], mat(h, 3.0), 0.0);
            add(format!("{p}wv.weight"), &[kv, h], mat(h, 2.0), 0.0);
            add(format!("{p}wo.weight"), &[h, q], mat(q, 2.0), 0.0);
            add(format!("{p}indexer.q_input_norm.weight"), &[h], 0.2, 1.0);
            add(format!("{p}indexer.q_input_norm.bias"), &[h], 0.2, 0.0);
            add(format!("{p}indexer.wq_b.weight"), &[ic.heads * ic.dim, h], mat(h, 2.0), 0.0);
            add(format!("{p}indexer.wk.weight"), &[ic.dim, h], mat(h, 2.0), 0.0);
            add(format!("{p}indexer.k_norm.weight"), &[ic.dim], 0.2, 1.0);
            add(format!("{p}indexer.k_norm.bias"), &[ic.dim], 0.2, 0.0);
            add(format!("{p}indexer.weights_proj.weight"), &[ic.heads, h], mat(h, 2.0), 0.0);
        };
        let moe = |add: &mut dyn FnMut(String, &[usize], f32, f32), p: String| {
            let (f, l) = (c.moe.hidden, c.moe.latent);
            add(format!("{p}gate.weight"), &[c.moe.experts, h], mat(h, 3.0), 0.0);
            add(format!("{p}routed_expert_down_proj.weight"), &[l, h], mat(h, 2.0), 0.0);
            add(format!("{p}routed_expert_up_proj.weight"), &[h, l], mat(l, 2.0), 0.0);
            add(format!("{p}routed_expert_norm.weight"), &[l], 0.2, 1.0);
            add(format!("{p}shared_experts.w1.weight"), &[f, h], mat(h, 2.0), 0.0);
            add(format!("{p}shared_experts.w2.weight"), &[h, f], mat(f, 2.0), 0.0);
        };
        for b in &c.blocks {
            let lp = format!("layers.{}.", b.layer);
            let p = format!("{lp}attention.");
            add(format!("{lp}attention_norm.weight"), &[h], 0.2, 1.0);
            conn(&mut add, format!("{lp}attention_connection."));
            match b.mixer {
                MixerKind::Gdp => {
                    let g = &c.gdp;
                    let (nh, r, dk, dv, kn) = (g.heads, g.householder, g.qk_dim, g.v_dim, g.kernel);
                    add(format!("{p}wq.weight"), &[nh * dk, h], mat(h, 2.0), 0.0);
                    add(format!("{p}wk.weight"), &[nh * r * dk, h], mat(h, 2.0), 0.0);
                    add(format!("{p}wv.weight"), &[nh * r * dv, h], mat(h, 2.0), 0.0);
                    add(format!("{p}wo_gate.weight"), &[nh * dv, h], mat(h, 2.0), 0.0);
                    add(format!("{p}w_decay.weight"), &[nh, h], mat(h, 2.0), 0.0);
                    add(format!("{p}w_beta.weight"), &[nh * r, h], mat(h, 2.0), 0.0);
                    add(format!("{p}q_conv1d.weight"), &[nh * dk, kn], 0.6, 0.0);
                    add(format!("{p}k_conv1d.weight"), &[nh * r * dk, kn], 0.6, 0.0);
                    add(format!("{p}v_conv1d.weight"), &[nh * r * dv, kn], 0.6, 0.0);
                    add(format!("{p}decay.A_log"), &[nh], 1.0, -1.0);
                    add(format!("{p}decay.dt_bias"), &[nh], 2.0, -1.0);
                    add(format!("{p}o_norm.weight"), &[nh * dv], 0.2, 1.0);
                    add(format!("{p}wo.weight"), &[h, nh * dv], mat(nh * dv, 2.0), 0.0);
                }
                MixerKind::Attention => attention(&mut add, p, &c.indexer),
            }
            let fp = format!("layers.{}.", b.ffn_layer);
            if b.ffn != FfnKind::None {
                add(format!("{fp}ffn_norm.weight"), &[h], 0.2, 1.0);
                conn(&mut add, format!("{fp}ffn_connection."));
            }
            match b.ffn {
                FfnKind::None => {}
                FfnKind::Dense => {
                    add(format!("{fp}ffn.ffn.w1.weight"), &[c.hidden_dim, h], mat(h, 2.0), 0.0);
                    add(format!("{fp}ffn.ffn.w2.weight"), &[h, c.hidden_dim], mat(c.hidden_dim, 2.0), 0.0);
                }
                FfnKind::Moe => {
                    add(format!("{fp}shortcut_moe_reader.read_logit"), &[c.streams], 1.5, 0.0);
                    add(format!("{fp}shortcut_moe_pre_norm.weight"), &[h], 0.2, 1.0);
                    moe(&mut add, fp);
                }
            }
        }
        if let Some(m) = &c.mtp {
            let p = "mtp_layers.0.".to_string();
            add("mtp_linear.weight".into(), &[h, 2 * h], mat(2 * h, 2.0), 0.0);
            for n in ["mtp_norm_e", "mtp_norm_h", "mtp_norm"] {
                add(format!("{n}.weight"), &[h], 0.2, 1.0);
            }
            add(format!("{p}attention_norm.weight"), &[h], 0.2, 1.0);
            add(format!("{p}ffn_norm.weight"), &[h], 0.2, 1.0);
            if m.shortcut {
                add(format!("{p}shortcut_moe_pre_norm.weight"), &[h], 0.2, 1.0);
            }
            attention(&mut add, format!("{p}attention."), &m.indexer);
            moe(&mut add, p);
        }
    }
    // The routed experts as MXFP4: two E2M1 codes a byte (the low nibble first), an E8M0
    // exponent per 32 values. Random codes; exponents that keep the values near a unit fan-in.
    // (`"experts_fake_quant": null`: plain bf16 experts instead.)
    let mxfp4 = params["moe"]["experts_fake_quant"] == "mxfp4";
    let (f, l, ne) = (c.moe.hidden, c.moe.latent, c.moe.experts);
    let mut prefixes: Vec<String> = c
        .blocks
        .iter()
        .filter(|b| b.ffn == FfnKind::Moe)
        .map(|b| format!("layers.{}.", b.ffn_layer))
        .collect();
    if c.mtp.is_some() {
        prefixes.push("mtp_layers.0.".into());
    }
    for p in prefixes {
        tensors.push((
            format!("{p}router_biases"),
            vec![ne],
            Data::F32((0..ne).map(|_| 0.3 * rng.next()).collect()),
        ));
        for e in 0..ne {
            for (w, n_out, n_in) in [("w1", f, l), ("w2", l, f)] {
                if !mxfp4 {
                    let s = mat(n_in, 2.0);
                    let vals = (0..n_out * n_in).map(|_| s * rng.next()).collect();
                    tensors.push((format!("{p}experts.{e}.{w}.weight"), vec![n_out, n_in], Data::F(vals)));
                    continue;
                }
                let codes: Vec<u8> = (0..n_out * n_in / 2).map(|_| (rng.bits() & 0xFF) as u8).collect();
                let scales: Vec<u8> = (0..n_out * n_in / 32).map(|_| 122 + (rng.bits() % 3) as u8).collect();
                tensors.push((format!("{p}experts.{e}.{w}.weight"), vec![n_out, n_in / 2], Data::U8(codes)));
                tensors.push((format!("{p}experts.{e}.{w}.weight_scale"), vec![n_out, n_in / 32], Data::U8(scales)));
            }
        }
    }
    let mut head = serde_json::Map::new();
    let mut data: Vec<u8> = Vec::new();
    for (name, shape, vals) in tensors {
        let (dtype, bytes): (&str, Vec<u8>) = match vals {
            Data::F(x) => ("BF16", x.iter().flat_map(|&x| half::bf16::from_f32(x).to_le_bytes()).collect()),
            Data::F32(x) => ("F32", x.iter().flat_map(|x| x.to_le_bytes()).collect()),
            Data::U8(x) => ("U8", x),
        };
        let entry = json!({"dtype": dtype, "shape": shape, "data_offsets": [data.len(), data.len() + bytes.len()]});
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
    std::fs::create_dir_all(dir)?;
    std::fs::write(dir.join("consolidated.safetensors"), file)?;
    std::fs::write(dir.join("params.json"), params.to_string())?;
    Ok(c)
}
