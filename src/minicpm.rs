//! MiniCPM5 MoE (`model_type` "minicpm5_moe", openbmb/MiniCPM5-15B-A2.5B), on the Qwen code path
//! (`crate::qwen`): a pre-norm decoder of full-attention layers whose attention output is gated
//! per channel, a dense first layer, then DeepSeek-style MoE layers.
//!
//! ```text
//! layer:  x += o_proj(attn(q, k, v) * sigmoid(g)),   [q_h | g_h] = q_proj(norm(x)) per head h
//!         x += ffn(norm(x))
//! attn:   GQA (32 query heads, 2 KV heads of 128), RoPE on the halves (theta 5e6), no q / k norm
//! ffn:    layers < first_k_dense_replace: silu(gate x) * (up x) -> down (intermediate_size)
//!         others: the 16 of 160 experts with the largest sigmoid(router x) + bias, weighted by
//!         their sigmoid scores renormalized over the 16, times routed_scaling_factor (3.66),
//!         plus one ungated shared expert (moe_intermediate_size * n_shared_experts)
//! ```
//!
//! The checkpoint's `q_proj` holds each head's query rows followed by its gate rows (transformers
//! renames it `q_gate_proj`): Qwen3.5's gated-attention layout. The router (`mlp.gate.weight`)
//! and its selection bias (`mlp.gate.e_score_correction_bias`) are float32. There is no muP-style
//! scaling (no `scale_emb`, `scale_depth` or `dim_model_base`, unlike MiniCPM 1-4), and the
//! RMSNorms scale by their weight (not `1 + weight`).
//!
//! The chat format is [`crate::chat::MiniCpmChat`]: ChatML after `<s>`, a `<think>` block opened
//! by the generation prompt (closed at once without thinking), and tool calls written as
//! `<function name="..."><param name="...">value</param></function>`.

use crate::config::QwenConfig;
use anyhow::{Result, bail};
use serde_json::Value;

/// Whether `model_type` is MiniCPM5's MoE.
pub fn is_model_type(model_type: &str) -> bool {
    model_type == "minicpm5_moe"
}

/// The MiniCPM5 keys of a `config.json` that `QwenConfig` does not read, with transformers'
/// defaults (`MiniCPM5MoeConfig`).
#[derive(Debug, Clone)]
pub(crate) struct Moe {
    n_routed: usize,
    n_shared: usize,
    /// "dense" / "sparse" per layer.
    mlp_types: Vec<String>,
    head_dim: Option<usize>,
}

impl Moe {
    /// From the raw config (`has_head_dim`: it names the head size). Refuses what this code
    /// does not run: ungated attention, group-limited routing, routing weights not renormalized,
    /// another activation, RoPE scaling.
    pub(crate) fn from_json(c: &Value, has_head_dim: bool) -> Result<Self> {
        let u = |k: &str, d: u64| c.get(k).and_then(Value::as_u64).unwrap_or(d) as usize;
        let b = |k: &str| c.get(k).and_then(Value::as_bool);
        if b("use_gated_attention") == Some(false) {
            bail!("MiniCPM5: checkpoints without gated attention (use_gated_attention false) are not supported");
        }
        if b("norm_topk_prob") == Some(false) {
            bail!("MiniCPM5: routing weights without renormalization (norm_topk_prob false) are not supported");
        }
        if u("n_group", 1) > 1 {
            bail!("MiniCPM5: group-limited routing (n_group {}) is not supported", u("n_group", 1));
        }
        if let Some(a) = c.get("hidden_act").and_then(Value::as_str)
            && a != "silu"
        {
            bail!("MiniCPM5: activation {a:?} is not supported (silu is)");
        }
        if c.get("attention_bias").and_then(Value::as_bool) == Some(true) {
            bail!("MiniCPM5: attention biases are not supported");
        }
        let rope_type = |r: Option<&Value>| {
            r.and_then(|r| r.get("rope_type").or_else(|| r.get("type")))
                .and_then(Value::as_str)
                .map(str::to_string)
        };
        for r in [c.get("rope_scaling"), c.get("rope_parameters")] {
            if let Some(t) = rope_type(r)
                && t != "default"
            {
                bail!("MiniCPM5: RoPE scaling {t:?} is not supported");
            }
        }
        let layers = u("num_hidden_layers", 28);
        let mlp_types: Vec<String> = match c.get("mlp_layer_types").and_then(Value::as_array) {
            Some(a) => a.iter().map(|v| v.as_str().unwrap_or("sparse").to_string()).collect(),
            None => {
                let dense = u("first_k_dense_replace", 1);
                (0..layers)
                    .map(|l| if l < dense { "dense" } else { "sparse" }.to_string())
                    .collect()
            }
        };
        if mlp_types.len() != layers || mlp_types.iter().any(|t| t != "dense" && t != "sparse") {
            bail!("MiniCPM5: mlp_layer_types must name each of the {layers} layers dense or sparse");
        }
        let n_routed = c
            .get("n_routed_experts")
            .or_else(|| c.get("num_local_experts"))
            .and_then(Value::as_u64)
            .unwrap_or(160) as usize;
        Ok(Moe {
            n_routed,
            n_shared: u("n_shared_experts", 1),
            mlp_types,
            head_dim: (!has_head_dim).then_some(128),
        })
    }

    /// Sets the Qwen code path's switches for MiniCPM5 on `cfg` (parsed from the same config).
    pub(crate) fn configure(&self, cfg: &mut QwenConfig) {
        cfg.layer_types = Some(vec!["full_attention".to_string(); cfg.num_hidden_layers]);
        cfg.attn_output_gate = true;
        cfg.qk_norm = false;
        cfg.zero_centered_norm = false;
        if let Some(hd) = self.head_dim {
            cfg.head_dim = hd;
        }
        if cfg.moe_intermediate_size == 0 {
            cfg.moe_intermediate_size = 512;
        }
        if cfg.num_experts_per_tok == 0 {
            cfg.num_experts_per_tok = 16;
        }
        cfg.num_experts = Some(self.n_routed);
        cfg.shared_expert_intermediate_size = cfg.moe_intermediate_size * self.n_shared;
        cfg.scoring_func = Some("sigmoid".to_string());
        if cfg.routed_scaling_factor.is_none() {
            cfg.routed_scaling_factor = Some(3.66);
        }
        cfg.dense_intermediate_size = cfg.intermediate_size;
        cfg.mlp_layer_types = Some(self.mlp_types.clone());
        if cfg.rope_theta.is_none() && cfg.rope_parameters.is_none() {
            cfg.rope_theta = Some(5_000_000.0);
        }
    }
}

/// Tiny random MiniCPM5 checkpoints for tests (bf16 noise from a fixed seed): [`tiny::write`].
#[doc(hidden)]
pub mod tiny {
    use anyhow::{Context, Result};
    use serde_json::json;
    use std::path::Path;

    /// The checkpoint's shape: hidden 256, 4 query heads and 2 KV heads of 128 (the sizes the GPU
    /// decode kernels take), a dense first layer then two MoE layers of 8 experts (3 per token)
    /// and a shared expert.
    pub const H: usize = 256;
    pub const VOCAB: usize = 300;
    pub const LAYERS: usize = 3;
    pub const HEADS: usize = 4;
    pub const KV_HEADS: usize = 2;
    pub const HEAD_DIM: usize = 128;
    pub const DENSE_INTER: usize = 384;
    pub const EXPERTS: usize = 8;
    pub const TOP_K: usize = 3;
    pub const EXPERT_INTER: usize = 64;
    pub const SCALE: f64 = 2.5;
    pub const THETA: f64 = 10_000.0;

    /// A tensor: its name, shape, values (bf16-rounded unless stored as float32) and whether it is
    /// stored as float32.
    pub type Tensor = (String, Vec<usize>, Vec<f32>, bool);

    /// What adds a tensor: name, shape, noise scale, offset, stored as float32.
    type AddFn<'x> = dyn FnMut(String, &[usize], f32, f32, bool) + 'x;

    /// The config, as the release's `config.json` writes it.
    pub fn config() -> serde_json::Value {
        json!({
            "architectures": ["MiniCPM5MoEForCausalLM"], "model_type": "minicpm5_moe",
            "hidden_size": H, "intermediate_size": DENSE_INTER, "num_hidden_layers": LAYERS,
            "num_attention_heads": HEADS, "num_key_value_heads": KV_HEADS, "head_dim": HEAD_DIM,
            "vocab_size": VOCAB, "rms_norm_eps": 1e-6, "rope_theta": THETA, "rope_scaling": null,
            "hidden_act": "silu", "tie_word_embeddings": false, "moe_intermediate_size": EXPERT_INTER,
            "n_routed_experts": EXPERTS, "n_shared_experts": 1, "num_experts_per_tok": TOP_K,
            "first_k_dense_replace": 1, "routed_scaling_factor": SCALE, "use_gated_attention": true,
            "bos_token_id": 0, "eos_token_id": [1, 2],
        })
    }

    /// The tensors of the checkpoint, in the release's naming.
    pub fn tensors() -> Vec<Tensor> {
        let mut seed = 0x6d69_6e69_6370_6d35u64;
        let mut out: Vec<Tensor> = Vec::new();
        let mut add = |name: String, shape: &[usize], scale: f32, bias: f32, f32_: bool| {
            let n: usize = shape.iter().product();
            let v = (0..n)
                .map(|_| {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    let x = bias + scale * (((seed >> 40) as f32 / (1u64 << 24) as f32) - 0.5);
                    if f32_ {
                        x
                    } else {
                        f32::from_bits((x.to_bits() + 0x8000) & 0xffff_0000)
                    }
                })
                .collect();
            out.push((name, shape.to_vec(), v, f32_));
        };
        let m = |fan_in: usize, gain: f32| gain * 2.0 * (3.0 / fan_in as f32).sqrt();
        add("model.embed_tokens.weight".into(), &[VOCAB, H], 1.0, 0.0, false);
        add("lm_head.weight".into(), &[VOCAB, H], m(H, 1.0), 0.0, false);
        add("model.norm.weight".into(), &[H], 0.4, 1.0, false);
        for l in 0..LAYERS {
            let p = format!("model.layers.{l}.");
            add(format!("{p}input_layernorm.weight"), &[H], 0.4, 1.0, false);
            add(format!("{p}post_attention_layernorm.weight"), &[H], 0.4, 1.0, false);
            let a = format!("{p}self_attn.");
            add(format!("{a}q_proj.weight"), &[2 * HEADS * HEAD_DIM, H], m(H, 1.5), 0.0, false);
            add(format!("{a}k_proj.weight"), &[KV_HEADS * HEAD_DIM, H], m(H, 1.5), 0.0, false);
            add(format!("{a}v_proj.weight"), &[KV_HEADS * HEAD_DIM, H], m(H, 1.0), 0.0, false);
            add(
                format!("{a}o_proj.weight"),
                &[H, HEADS * HEAD_DIM],
                m(HEADS * HEAD_DIM, 1.0),
                0.0,
                false,
            );
            let mlp = |add: &mut AddFn, p: &str, inter: usize| {
                add(format!("{p}gate_proj.weight"), &[inter, H], m(H, 1.0), 0.0, false);
                add(format!("{p}up_proj.weight"), &[inter, H], m(H, 1.0), 0.0, false);
                add(format!("{p}down_proj.weight"), &[H, inter], m(inter, 1.0), 0.0, false);
            };
            if l == 0 {
                mlp(&mut add, &format!("{p}mlp."), DENSE_INTER);
            } else {
                add(format!("{p}mlp.gate.weight"), &[EXPERTS, H], m(H, 1.0), 0.0, true);
                add(format!("{p}mlp.gate.e_score_correction_bias"), &[EXPERTS], 0.2, 0.0, true);
                for e in 0..EXPERTS {
                    mlp(&mut add, &format!("{p}mlp.experts.{e}."), EXPERT_INTER);
                }
                mlp(&mut add, &format!("{p}mlp.shared_experts."), EXPERT_INTER);
            }
        }
        out
    }

    /// Writes the checkpoint folder `dir`: `config.json`, `model.safetensors` and a byte-level
    /// `tokenizer.json` (tokens 0 to 255 are the bytes).
    pub fn write(dir: &Path) -> Result<()> {
        std::fs::create_dir_all(dir).with_context(|| dir.display().to_string())?;
        std::fs::write(dir.join("config.json"), serde_json::to_vec_pretty(&config())?)?;
        let tok = crate::inkling::tiny::byte_tokenizer(&["<|im_start|>", "<|im_end|>", "<think>", "</think>"], 256);
        std::fs::write(dir.join("tokenizer.json"), serde_json::to_vec(&tok)?)?;
        let mut head = serde_json::Map::new();
        let mut data = Vec::new();
        for (name, shape, vals, f32_) in tensors() {
            let start = data.len();
            for v in vals {
                if f32_ {
                    data.extend_from_slice(&v.to_le_bytes());
                } else {
                    data.extend_from_slice(&((v.to_bits() >> 16) as u16).to_le_bytes());
                }
            }
            let dtype = if f32_ { "F32" } else { "BF16" };
            head.insert(name, json!({"dtype": dtype, "shape": shape, "data_offsets": [start, data.len()]}));
        }
        let mut head = serde_json::Value::Object(head).to_string();
        while !head.len().is_multiple_of(8) {
            head.push(' ');
        }
        let mut file = (head.len() as u64).to_le_bytes().to_vec();
        file.extend_from_slice(head.as_bytes());
        file.extend(data);
        let path = dir.join("model.safetensors");
        std::fs::write(&path, file).with_context(|| path.display().to_string())
    }

    /// The logits after each of `ids` (`[ids.len(), VOCAB]`), computed from the definition in f64
    /// (transformers' `MiniCPM5MoeForCausalLM`, written out plainly).
    pub fn reference(ids: &[u32]) -> Vec<f32> {
        let ts = tensors();
        let get = |n: &str| -> Vec<f64> {
            let t = ts.iter().find(|t| t.0 == n).unwrap_or_else(|| panic!("{n}"));
            t.2.iter().map(|&v| v as f64).collect()
        };
        // y[o] = sum_i w[o, i] x[i]
        let mv = |w: &[f64], x: &[f64]| -> Vec<f64> { w.chunks(x.len()).map(|r| r.iter().zip(x).map(|(a, b)| a * b).sum()).collect() };
        let norm = |x: &[f64], w: &[f64]| -> Vec<f64> {
            let r = 1.0 / (x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64 + 1e-6).sqrt();
            x.iter().zip(w).map(|(v, w)| v * r * w).collect()
        };
        let silu = |v: f64| v / (1.0 + (-v).exp());
        let sig = |v: f64| 1.0 / (1.0 + (-v).exp());
        let mlp = |p: &str, x: &[f64]| -> Vec<f64> {
            let g = mv(&get(&format!("{p}gate_proj.weight")), x);
            let u = mv(&get(&format!("{p}up_proj.weight")), x);
            let a: Vec<f64> = g.iter().zip(&u).map(|(g, u)| silu(*g) * u).collect();
            mv(&get(&format!("{p}down_proj.weight")), &a)
        };
        let rope = |v: &mut [f64], pos: usize| {
            let half = HEAD_DIM / 2;
            for i in 0..half {
                let f = pos as f64 / THETA.powf((2 * i) as f64 / HEAD_DIM as f64);
                let (c, s) = (f.cos(), f.sin());
                let (a, b) = (v[i], v[i + half]);
                v[i] = a * c - b * s;
                v[i + half] = b * c + a * s;
            }
        };
        let emb = get("model.embed_tokens.weight");
        let mut xs: Vec<Vec<f64>> = ids.iter().map(|&t| emb[t as usize * H..(t as usize + 1) * H].to_vec()).collect();
        let n = ids.len();
        for l in 0..LAYERS {
            let p = format!("model.layers.{l}.");
            let (wq, wk, wv, wo) = (
                get(&format!("{p}self_attn.q_proj.weight")),
                get(&format!("{p}self_attn.k_proj.weight")),
                get(&format!("{p}self_attn.v_proj.weight")),
                get(&format!("{p}self_attn.o_proj.weight")),
            );
            let ln_in = get(&format!("{p}input_layernorm.weight"));
            let (mut q, mut g, mut k, mut v) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
            for (pos, x) in xs.iter().enumerate() {
                let hn = norm(x, &ln_in);
                let qg = mv(&wq, &hn);
                let (mut qs, mut gs) = (Vec::new(), Vec::new());
                for hh in 0..HEADS {
                    let mut qh = qg[hh * 2 * HEAD_DIM..hh * 2 * HEAD_DIM + HEAD_DIM].to_vec();
                    rope(&mut qh, pos);
                    qs.push(qh);
                    gs.extend_from_slice(&qg[hh * 2 * HEAD_DIM + HEAD_DIM..(hh + 1) * 2 * HEAD_DIM]);
                }
                let mut kk = mv(&wk, &hn);
                for kh in kk.chunks_mut(HEAD_DIM) {
                    rope(kh, pos);
                }
                q.push(qs);
                g.push(gs);
                k.push(kk);
                v.push(mv(&wv, &hn));
            }
            for i in 0..n {
                let mut att = vec![0f64; HEADS * HEAD_DIM];
                for hh in 0..HEADS {
                    let kh = hh / (HEADS / KV_HEADS);
                    let s: Vec<f64> = (0..=i)
                        .map(|j| {
                            let kr = &k[j][kh * HEAD_DIM..(kh + 1) * HEAD_DIM];
                            q[i][hh].iter().zip(kr).map(|(a, b)| a * b).sum::<f64>() / (HEAD_DIM as f64).sqrt()
                        })
                        .collect();
                    let mx = s.iter().cloned().fold(f64::MIN, f64::max);
                    let e: Vec<f64> = s.iter().map(|v| (v - mx).exp()).collect();
                    let z: f64 = e.iter().sum();
                    for (j, w) in e.iter().enumerate() {
                        for d in 0..HEAD_DIM {
                            att[hh * HEAD_DIM + d] += w / z * v[j][kh * HEAD_DIM + d];
                        }
                    }
                }
                for (a, gv) in att.iter_mut().zip(&g[i]) {
                    *a *= sig(*gv);
                }
                for (x, o) in xs[i].iter_mut().zip(mv(&wo, &att)) {
                    *x += o;
                }
            }
            let ln_post = get(&format!("{p}post_attention_layernorm.weight"));
            for x in xs.iter_mut() {
                let hn = norm(x, &ln_post);
                let y = if l == 0 {
                    mlp(&format!("{p}mlp."), &hn)
                } else {
                    let logits = mv(&get(&format!("{p}mlp.gate.weight")), &hn);
                    let bias = get(&format!("{p}mlp.gate.e_score_correction_bias"));
                    let s: Vec<f64> = logits.iter().map(|&v| sig(v)).collect();
                    let mut order: Vec<usize> = (0..EXPERTS).collect();
                    order.sort_by(|&a, &b| (s[b] + bias[b]).total_cmp(&(s[a] + bias[a])));
                    let chosen = &order[..TOP_K];
                    let z: f64 = chosen.iter().map(|&e| s[e]).sum::<f64>() + 1e-20;
                    let mut y = mlp(&format!("{p}mlp.shared_experts."), &hn);
                    for &e in chosen {
                        let w = s[e] / z * SCALE;
                        for (y, d) in y.iter_mut().zip(mlp(&format!("{p}mlp.experts.{e}."), &hn)) {
                            *y += w * d;
                        }
                    }
                    y
                };
                for (x, d) in x.iter_mut().zip(y) {
                    *x += d;
                }
            }
        }
        let (fnorm, head) = (get("model.norm.weight"), get("lm_head.weight"));
        xs.iter()
            .flat_map(|x| mv(&head, &norm(x, &fnorm)).into_iter().map(|v| v as f32))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::Quant;
    use crate::qwen::QwenModel;
    use crate::safetensors::ModelFiles;

    #[test]
    fn released_config() {
        let raw = serde_json::json!({
            "architectures": ["MiniCPM5MoEForCausalLM"], "bos_token_id": 0, "eos_token_id": [1, 130073],
            "pad_token_id": 1, "hidden_act": "silu", "hidden_size": 2048, "initializer_range": 0.02,
            "intermediate_size": 8192, "max_position_embeddings": 524288, "model_type": "minicpm5_moe",
            "num_attention_heads": 32, "num_hidden_layers": 28, "num_key_value_heads": 2, "rms_norm_eps": 1e-06,
            "rope_scaling": null, "rope_theta": 5000000, "tie_word_embeddings": false, "torch_dtype": "bfloat16",
            "use_cache": true, "vocab_size": 130560, "head_dim": 128, "moe_intermediate_size": 512,
            "n_routed_experts": 160, "n_shared_experts": 1, "num_experts_per_tok": 16, "first_k_dense_replace": 1,
            "routed_scaling_factor": 3.66, "use_gated_attention": true,
        });
        let c = QwenConfig::from_json(raw.clone(), false).unwrap();
        assert_eq!(
            (c.num_experts, c.num_experts_per_tok, c.moe_intermediate_size),
            (Some(160), 16, 512)
        );
        assert_eq!((c.shared_expert_intermediate_size, c.dense_intermediate_size), (512, 8192));
        assert!(c.router_sigmoid() && c.routed_scaling_factor == Some(3.66));
        assert!(c.attn_output_gate && !c.qk_norm && !c.zero_centered_norm);
        assert!((0..28).all(|l| c.is_full(l) && c.is_dense_mlp(l) == (l == 0)));
        assert_eq!((c.rope_theta(), c.rotary_dim(), c.head_dim), (5e6, 128, 128));
        assert_eq!(c.eos_id(), Some(130073));
        // transformers' saved form: `mlp_layer_types` and `rope_parameters`.
        let mut saved = raw.clone();
        let o = saved.as_object_mut().unwrap();
        o.remove("first_k_dense_replace");
        o.remove("rope_theta");
        let mut types = vec!["sparse"; 28];
        types[0] = "dense";
        types[5] = "dense";
        o.insert("mlp_layer_types".into(), serde_json::json!(types));
        o.insert(
            "rope_parameters".into(),
            serde_json::json!({"rope_type": "default", "rope_theta": 5000000.0}),
        );
        let s = QwenConfig::from_json(saved, false).unwrap();
        assert!((0..28).all(|l| s.is_dense_mlp(l) == (l == 0 || l == 5)));
        assert_eq!(s.rope_theta(), 5e6);
        // What this code does not run is refused.
        let bad = |k: &str, v: serde_json::Value| {
            let mut r = raw.clone();
            r[k] = v;
            QwenConfig::from_json(r, false).is_err()
        };
        assert!(bad("use_gated_attention", false.into()));
        assert!(bad("n_group", 8.into()));
        assert!(bad("norm_topk_prob", false.into()));
        assert!(bad("hidden_act", "gelu".into()));
        assert!(bad("rope_scaling", serde_json::json!({"rope_type": "yarn", "factor": 4.0})));
    }

    /// The tiny random model against the definition computed in f64: the logits after a prompt
    /// run in one pass, in passes of a few tokens and token by token.
    #[test]
    fn tiny_model_matches_definition() {
        let dir = std::env::temp_dir().join(format!("oxinfer-minicpm5-test-{}", std::process::id()));
        tiny::write(&dir).unwrap();
        let files = ModelFiles::open(&dir, true).unwrap();
        let cfg = QwenConfig::load(&dir).unwrap();
        std::fs::remove_dir_all(&dir).ok();
        let m = QwenModel::load(cfg, &files, Quant::Bf16).unwrap();
        let ids: Vec<u32> = (0..23u32).map(|i| (i * 37 + 11) % tiny::VOCAB as u32).collect();
        let want = tiny::reference(&ids);
        let v = tiny::VOCAB;
        let scale = want.iter().fold(0f32, |a, b| a.max(b.abs()));
        let diff = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
        let tol = 2e-3 * scale;
        // One pass: the last token's logits.
        let mut s = m.new_session();
        let l = m.forward(&mut s, &ids);
        let d = diff(&l, &want[(ids.len() - 1) * v..]);
        assert!(d <= tol, "one pass: max diff {d} (logits up to {scale})");
        // A prompt pass, then one token at a time.
        let mut s = m.new_session();
        m.forward(&mut s, &ids[..9]);
        for (i, &t) in ids.iter().enumerate().skip(9) {
            let l = m.forward(&mut s, &[t]);
            let d = diff(&l, &want[i * v..(i + 1) * v]);
            assert!(d <= tol, "step {i}: max diff {d} (logits up to {scale})");
            assert_eq!(
                crate::sampler::argmax(&l),
                crate::sampler::argmax(&want[i * v..(i + 1) * v]),
                "step {i}"
            );
        }
    }

    /// The prompts are the release's `chat_template.jinja` rendered by jinja2 (transformers'
    /// settings), byte for byte: thinking on and off, a system prompt, tools with and without
    /// one, and a round of two calls (one value in CDATA) and their results.
    #[test]
    fn chat_matches_template() {
        use crate::chat::{ChatFormat, MiniCpmChat};
        use crate::tools::{ToolCall, ToolResult, ToolSpec};
        let f = MiniCpmChat;
        let tools = [ToolSpec::new(
            "get_weather",
            "Weather of a city",
            serde_json::json!({"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}, "required": ["city"]}),
        )];
        let defs = "# Tools\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n{\"type\": \"function\", \"function\": {\"name\": \"get_weather\", \"description\": \"Weather of a city\", \"parameters\": {\"type\": \"object\", \"properties\": {\"city\": {\"type\": \"string\"}, \"days\": {\"type\": \"integer\"}}, \"required\": [\"city\"]}}}\n</tools>\n\nTool usage guidelines:\n- You may call zero or more functions. If no function calls are needed, just answer normally and do not include any <function ... </function>.\n- When calling a function, return an XML object within <function ... </function> using:\n<function name=\"function-name\"><param name=\"param-name\">param-value</param></function>\n- param-value may be multi-line. If it contains <, & or newline characters, wrap it in a CDATA block: <param name=\"param-name\"><![CDATA[...multi-line value...]]></param>";
        assert_eq!(
            f.first_turn(None, true, &[], "Hi there"),
            "<s><|im_start|>user\nHi there<|im_end|>\n<|im_start|>assistant\n<think>\n"
        );
        assert_eq!(
            f.first_turn(Some("Be brief."), false, &[], "Hi there"),
            "<s><|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nHi there<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        );
        assert_eq!(
            f.first_turn(Some("Be brief."), true, &tools, "Weather in Paris?"),
            format!(
                "<s><|im_start|>system\nBe brief.\n\n{defs}<|im_end|>\n<|im_start|>user\nWeather in Paris?<|im_end|>\n<|im_start|>assistant\n<think>\n"
            )
        );
        let mut a = serde_json::Map::new();
        a.insert("city".into(), "Paris".into());
        a.insert("days".into(), 2.into());
        let mut b = serde_json::Map::new();
        b.insert("city".into(), "a<b\nc".into());
        let calls = [ToolCall::new("get_weather", a), ToolCall::new("get_weather", b)];
        let reply = f.assistant_text("Checking.", &calls);
        let mut round = f.first_turn(None, false, &tools, "Weather in Paris?");
        round.push_str(&reply);
        round.push_str(&f.tool_results(
            &[ToolResult::new("get_weather", "sunny"), ToolResult::new("get_weather", "rain")],
            false,
        ));
        assert_eq!(
            round,
            format!(
                "<s><|im_start|>system\n{defs}<|im_end|>\n<|im_start|>user\nWeather in Paris?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nChecking.\n<function name=\"get_weather\"><param name=\"city\">Paris</param><param name=\"days\">2</param></function>\n<function name=\"get_weather\"><param name=\"city\"><![CDATA[a<b\nc]]></param></function><|im_end|>\n<|im_start|>user\n<tool_response>\nsunny\n</tool_response>\n<tool_response>\nrain\n</tool_response><|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
            )
        );
        // The calls read back, the declared string kept a string.
        assert_eq!(f.parse_tool_calls_for(&reply, &tools), calls);
        let mut n = serde_json::Map::new();
        n.insert("city".into(), "42".into());
        assert_eq!(
            f.parse_tool_calls_for("<function name=\"get_weather\"><param name=\"city\">42</param></function>", &tools),
            [ToolCall::new("get_weather", n)]
        );
        // A system prompt with the template's placeholder gets the tools in its place.
        assert_eq!(
            f.conversation_start_tools(Some("A<tool_def_sep>B"), false, &tools),
            format!("<s><|im_start|>system\nA{defs}B<|im_end|>\n")
        );
    }
}
