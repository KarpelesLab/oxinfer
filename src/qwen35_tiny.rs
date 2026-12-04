//! Tiny random Qwen3.5 checkpoints (bf16 noise from a fixed-seed generator: deterministic,
//! meaningless) for tests that run the model, its MTP layer, the engine and the server without a
//! real one ([`write`]): three Gated DeltaNet layers then a gated full-attention layer of width
//! 256, with the head sizes the GPU decode kernels take (128), dense or MoE (4 experts, 2 per
//! token, a gated shared expert), with or without an MTP layer, beside a byte-level
//! `tokenizer.json` (one token per byte) carrying the chat format's tokens ([`SPECIAL`] from
//! [`SPECIAL_BASE`]).

use anyhow::{Context, Result};
use serde_json::json;
use std::path::Path;

/// The chat format's tokens, from id [`SPECIAL_BASE`].
pub const SPECIAL: [&str; 7] = [
    "<|endoftext|>",
    "<|im_start|>",
    "<|im_end|>",
    "<think>",
    "</think>",
    "<tool_call>",
    "</tool_call>",
];
/// The id of the first special token.
pub const SPECIAL_BASE: u32 = 256;
/// The vocabulary: the bytes and [`SPECIAL`].
pub const VOCAB: usize = 256 + SPECIAL.len();
/// The hidden size.
pub const H: usize = 256;

/// Tensors being written: name, shape, values (stored as bf16).
struct Tensors {
    list: Vec<(String, Vec<usize>, Vec<f32>)>,
    /// Tensors stored as given (Qwen4's int64 hash constants, FP8 tables): name, dtype, shape,
    /// bytes.
    raw: Vec<(String, &'static str, Vec<usize>, Vec<u8>)>,
    seed: u64,
}

impl Tensors {
    fn new(seed: u64) -> Self {
        Tensors {
            list: Vec::new(),
            raw: Vec::new(),
            seed,
        }
    }

    /// `scale` times uniform noise in [-0.5, 0.5), plus `bias`.
    fn add(&mut self, name: String, shape: &[usize], scale: f32, bias: f32) {
        let n: usize = shape.iter().product();
        let v = (0..n)
            .map(|_| {
                self.seed = self.seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                bias + scale * (((self.seed >> 40) as f32 / (1u64 << 24) as f32) - 0.5)
            })
            .collect();
        self.list.push((name, shape.to_vec(), v));
    }

    fn add_i64(&mut self, name: String, vals: &[i64]) {
        let bytes = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        self.raw.push((name, "I64", vec![vals.len()], bytes));
    }

    fn write(self, dir: &Path) -> Result<()> {
        self.write_as(&dir.join("model.safetensors"))
    }

    fn write_as(self, path: &Path) -> Result<()> {
        let mut head = serde_json::Map::new();
        let mut data = Vec::new();
        for (name, shape, vals) in self.list {
            let start = data.len();
            for v in vals {
                data.extend_from_slice(&((v.to_bits() + 0x8000) >> 16).to_le_bytes()[..2]);
            }
            head.insert(name, json!({"dtype": "BF16", "shape": shape, "data_offsets": [start, data.len()]}));
        }
        for (name, dtype, shape, bytes) in self.raw {
            let start = data.len();
            data.extend(bytes);
            head.insert(name, json!({"dtype": dtype, "shape": shape, "data_offsets": [start, data.len()]}));
        }
        let mut head = serde_json::Value::Object(head).to_string();
        while !head.len().is_multiple_of(8) {
            head.push(' ');
        }
        let mut file = (head.len() as u64).to_le_bytes().to_vec();
        file.extend_from_slice(head.as_bytes());
        file.extend(data);
        std::fs::write(path, file).with_context(|| path.display().to_string())
    }
}

/// Writes the checkpoint folder `dir` (`config.json`, `model.safetensors`, `tokenizer.json`):
/// a MoE model with `moe`, with an MTP layer with `mtp`.
pub fn write(dir: &Path, moe: bool, mtp: bool) -> Result<()> {
    std::fs::create_dir_all(dir).with_context(|| dir.display().to_string())?;
    let (heads, kv, hd, inter) = (2usize, 1usize, 128usize, 512usize);
    let (nk, nv, dk, dv, kc) = (2usize, 2usize, 128usize, 128usize, 4usize);
    let (ne, mi) = (4usize, 128usize);
    let types = ["linear_attention", "linear_attention", "linear_attention", "full_attention"];
    let im_end = SPECIAL_BASE + 2;
    let mut config = json!({
        "model_type": if moe { "qwen3_5_moe_text" } else { "qwen3_5_text" },
        "hidden_size": H, "intermediate_size": inter, "num_hidden_layers": types.len(),
        "num_attention_heads": heads, "num_key_value_heads": kv, "head_dim": hd, "vocab_size": VOCAB,
        "rms_norm_eps": 1e-6, "layer_types": types, "full_attention_interval": 4, "attn_output_gate": true,
        "linear_conv_kernel_dim": kc, "linear_key_head_dim": dk, "linear_value_head_dim": dv,
        "linear_num_key_heads": nk, "linear_num_value_heads": nv, "tie_word_embeddings": true,
        "eos_token_id": im_end,
        "rope_parameters": { "rope_type": "default", "rope_theta": 10000000, "partial_rotary_factor": 0.25 },
    });
    if moe {
        config["num_experts"] = json!(ne);
        config["num_experts_per_tok"] = json!(2);
        config["moe_intermediate_size"] = json!(mi);
        config["shared_expert_intermediate_size"] = json!(mi);
    }
    if mtp {
        config["mtp_num_hidden_layers"] = json!(1);
    }
    std::fs::write(dir.join("config.json"), serde_json::to_vec_pretty(&config)?)?;
    let tok = crate::inkling::tiny::byte_tokenizer(&SPECIAL, SPECIAL_BASE);
    std::fs::write(dir.join("tokenizer.json"), serde_json::to_vec(&tok)?)?;

    let mut t = Tensors::new(7);
    let si = 2.0 / (H as f32).sqrt();
    t.add("model.embed_tokens.weight".into(), &[VOCAB, H], 0.05, 0.0);
    // Zero-centred norms (1 + w).
    t.add("model.norm.weight".into(), &[H], 0.4, 0.0);
    let attn = |t: &mut Tensors, p: &str| {
        t.add(format!("{p}self_attn.q_proj.weight"), &[2 * heads * hd, H], si, 0.0);
        t.add(format!("{p}self_attn.k_proj.weight"), &[kv * hd, H], si, 0.0);
        t.add(format!("{p}self_attn.v_proj.weight"), &[kv * hd, H], si, 0.0);
        t.add(format!("{p}self_attn.o_proj.weight"), &[H, heads * hd], 1.0, 0.0);
        t.add(format!("{p}self_attn.q_norm.weight"), &[hd], 0.4, 0.0);
        t.add(format!("{p}self_attn.k_norm.weight"), &[hd], 0.4, 0.0);
    };
    let ffn = |t: &mut Tensors, p: &str| {
        let mlp = |t: &mut Tensors, p: &str, inter: usize| {
            for (n, o, i) in [("gate", inter, H), ("up", inter, H), ("down", H, inter)] {
                t.add(format!("{p}{n}_proj.weight"), &[o, i], si, 0.0);
            }
        };
        if moe {
            t.add(format!("{p}mlp.gate.weight"), &[ne, H], 1.0, 0.0);
            for e in 0..ne {
                mlp(t, &format!("{p}mlp.experts.{e}."), mi);
            }
            mlp(t, &format!("{p}mlp.shared_expert."), mi);
            t.add(format!("{p}mlp.shared_expert_gate.weight"), &[1, H], 1.0, 0.0);
        } else {
            mlp(t, &format!("{p}mlp."), inter);
        }
        for n in ["input_layernorm", "post_attention_layernorm"] {
            t.add(format!("{p}{n}.weight"), &[H], 0.4, 0.0);
        }
    };
    let conv_dim = 2 * nk * dk + nv * dv;
    for (l, ty) in types.iter().enumerate() {
        let p = format!("model.layers.{l}.");
        if *ty == "full_attention" {
            attn(&mut t, &p);
        } else {
            let g = format!("{p}linear_attn.");
            t.add(format!("{g}in_proj_qkv.weight"), &[conv_dim, H], si, 0.0);
            t.add(format!("{g}in_proj_z.weight"), &[nv * dv, H], si, 0.0);
            t.add(format!("{g}in_proj_b.weight"), &[nv, H], si, 0.0);
            t.add(format!("{g}in_proj_a.weight"), &[nv, H], si, 0.0);
            t.add(format!("{g}conv1d.weight"), &[conv_dim, 1, kc], 1.0, 0.0);
            t.add(format!("{g}A_log"), &[nv], 1.0, 0.0);
            t.add(format!("{g}dt_bias"), &[nv], 1.0, 0.0);
            t.add(format!("{g}norm.weight"), &[dv], 0.4, 1.0);
            t.add(format!("{g}out_proj.weight"), &[H, nv * dv], 1.0, 0.0);
        }
        ffn(&mut t, &p);
    }
    if mtp {
        t.add("mtp.fc.weight".into(), &[H, 2 * H], 2.0 / (2.0 * H as f32).sqrt(), 0.0);
        t.add("mtp.pre_fc_norm_embedding.weight".into(), &[H], 0.4, 0.0);
        t.add("mtp.pre_fc_norm_hidden.weight".into(), &[H], 0.4, 0.0);
        t.add("mtp.norm.weight".into(), &[H], 0.4, 0.0);
        attn(&mut t, "mtp.layers.0.");
        ffn(&mut t, "mtp.layers.0.");
    }
    t.write(dir)
}

/// Writes a random PEFT LoRA adapter for [`write`]'s dense models into the folder `dir`
/// (`adapter_config.json`, `adapter_model.safetensors`): rank 4, alpha 8, on the MLP projections
/// of every layer, `A` and `B` noise of width `scale` from `seed`.
pub fn write_adapter(dir: &Path, seed: u64, scale: f32) -> Result<()> {
    std::fs::create_dir_all(dir).with_context(|| dir.display().to_string())?;
    let (r, inter, layers) = (4usize, 512usize, 4usize);
    let mut t = Tensors::new(seed);
    for l in 0..layers {
        for (m, n_out, n_in) in [("gate_proj", inter, H), ("up_proj", inter, H), ("down_proj", H, inter)] {
            let p = format!("base_model.model.model.layers.{l}.mlp.{m}");
            t.add(format!("{p}.lora_A.weight"), &[r, n_in], scale, 0.0);
            t.add(format!("{p}.lora_B.weight"), &[n_out, r], scale, 0.0);
        }
    }
    t.write_as(&dir.join("adapter_model.safetensors"))?;
    let config = json!({
        "peft_type": "LORA", "r": r, "lora_alpha": 2 * r,
        "target_modules": ["gate_proj", "up_proj", "down_proj"],
    });
    let path = dir.join("adapter_config.json");
    std::fs::write(&path, config.to_string()).with_context(|| path.display().to_string())
}

/// Writes a tiny random DSpark draft for [`write`]'s models into the folder `dir` (`config.json`
/// and bf16 safetensors in the Hugging Face layout): one Qwen3 GQA layer half as wide as the
/// target, with its own embeddings and LM head, blocks of 3, reading the streams entering the
/// target's layers 0 and 1, a Markov head and a confidence head.
pub fn write_draft(dir: &Path, seed: u64) -> Result<()> {
    std::fs::create_dir_all(dir).with_context(|| dir.display().to_string())?;
    let (nh, nkv, hd, inter, dh) = (2usize, 1usize, 16usize, 32usize, H / 2);
    let config = json!({
        "architectures": ["Qwen3DSparkModel"], "model_type": "qwen3", "hidden_size": dh,
        "num_hidden_layers": 1, "num_attention_heads": nh, "num_key_value_heads": nkv, "head_dim": hd,
        "intermediate_size": inter, "rms_norm_eps": 1e-6, "vocab_size": VOCAB, "block_size": 3,
        "target_layer_ids": [0, 1], "mask_token_id": SPECIAL_BASE, "markov_rank": 16,
        "markov_head_type": "vanilla", "layer_types": ["full_attention"],
        "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"},
    });
    std::fs::write(dir.join("config.json"), serde_json::to_vec_pretty(&config)?)?;
    let mut t = Tensors::new(seed);
    let s = |n: usize| 2.0 / (n as f32).sqrt();
    t.add("fc.weight".into(), &[dh, 2 * H], s(2 * H), 0.0);
    t.add("hidden_norm.weight".into(), &[dh], 0.4, 1.0);
    t.add("norm.weight".into(), &[dh], 0.4, 1.0);
    t.add("embed_tokens.weight".into(), &[VOCAB, dh], 0.6, 0.0);
    t.add("lm_head.weight".into(), &[VOCAB, dh], s(dh), 0.0);
    t.add("markov_head.markov_w1.weight".into(), &[VOCAB, 16], 0.6, 0.0);
    t.add("markov_head.markov_w2.weight".into(), &[VOCAB, 16], 0.6, 0.0);
    t.add("confidence_head.proj.weight".into(), &[1, dh + 16], 0.1, 0.0);
    t.add("confidence_head.proj.bias".into(), &[1], 0.0, 1.0);
    for (n, shape) in [
        ("input_layernorm.weight", vec![dh]),
        ("post_attention_layernorm.weight", vec![dh]),
        ("self_attn.q_norm.weight", vec![hd]),
        ("self_attn.k_norm.weight", vec![hd]),
        ("self_attn.q_proj.weight", vec![nh * hd, dh]),
        ("self_attn.k_proj.weight", vec![nkv * hd, dh]),
        ("self_attn.v_proj.weight", vec![nkv * hd, dh]),
        ("self_attn.o_proj.weight", vec![dh, nh * hd]),
        ("mlp.gate_proj.weight", vec![inter, dh]),
        ("mlp.up_proj.weight", vec![inter, dh]),
        ("mlp.down_proj.weight", vec![dh, inter]),
    ] {
        if n.contains("norm") {
            t.add(format!("layers.0.{n}"), &shape, 0.4, 1.0);
        } else {
            t.add(format!("layers.0.{n}"), &shape, s(shape[1]), 0.0);
        }
    }
    t.write(dir)
}

/// Writes a tiny random dense checkpoint into the folder `dir`, in the Hugging Face layout of
/// Qwen3 (`llama` false: per-head query / key norms) or Llama 3 (`llama` true: none): three
/// full-attention layers of width 64 (4 heads over 2 key / value heads of 16), SiLU MLPs of 128,
/// tied embeddings, [`write`]'s tokenizer. The models the LoRA trainer's tests run
/// (`crate::lora_train`).
pub fn write_dense(dir: &Path, llama: bool) -> Result<()> {
    std::fs::create_dir_all(dir).with_context(|| dir.display().to_string())?;
    let (h, heads, kv, hd, inter, layers) = (64usize, 4usize, 2usize, 16usize, 128usize, 3usize);
    let config = json!({
        "architectures": [if llama { "LlamaForCausalLM" } else { "Qwen3ForCausalLM" }],
        "model_type": if llama { "llama" } else { "qwen3" },
        "hidden_size": h, "intermediate_size": inter, "num_hidden_layers": layers,
        "num_attention_heads": heads, "num_key_value_heads": kv, "head_dim": hd, "vocab_size": VOCAB,
        "rms_norm_eps": 1e-6, "rope_theta": 10000.0, "hidden_act": "silu", "attention_bias": false,
        "max_position_embeddings": 4096, "tie_word_embeddings": true, "eos_token_id": SPECIAL_BASE + 2,
    });
    std::fs::write(dir.join("config.json"), serde_json::to_vec_pretty(&config)?)?;
    let tok = crate::inkling::tiny::byte_tokenizer(&SPECIAL, SPECIAL_BASE);
    std::fs::write(dir.join("tokenizer.json"), serde_json::to_vec(&tok)?)?;
    let mut t = Tensors::new(11);
    let s = |n: usize| 2.0 / (n as f32).sqrt();
    t.add("model.embed_tokens.weight".into(), &[VOCAB, h], 0.6, 0.0);
    t.add("model.norm.weight".into(), &[h], 0.4, 1.0);
    for l in 0..layers {
        let p = format!("model.layers.{l}.");
        for (n, o, i) in [
            ("self_attn.q_proj", heads * hd, h),
            ("self_attn.k_proj", kv * hd, h),
            ("self_attn.v_proj", kv * hd, h),
            ("self_attn.o_proj", h, heads * hd),
            ("mlp.gate_proj", inter, h),
            ("mlp.up_proj", inter, h),
            ("mlp.down_proj", h, inter),
        ] {
            t.add(format!("{p}{n}.weight"), &[o, i], s(i), 0.0);
        }
        if !llama {
            t.add(format!("{p}self_attn.q_norm.weight"), &[hd], 0.4, 1.0);
            t.add(format!("{p}self_attn.k_norm.weight"), &[hd], 0.4, 1.0);
        }
        for n in ["input_layernorm", "post_attention_layernorm"] {
            t.add(format!("{p}{n}.weight"), &[h], 0.4, 1.0);
        }
    }
    t.write(dir)
}

/// The scale of [`write_qwen4`]'s FP8 n-gram table.
const FP8_TABLE_SCALE: f32 = 0.5;

/// An FP8 E4M3 value.
fn e4m3(b: u8) -> f32 {
    let (e, m) = (((b >> 3) & 15) as i32, (b & 7) as f32);
    let v = if e == 0 {
        m / 8.0 * (2f32).powi(-6)
    } else {
        (1.0 + m / 8.0) * (2f32).powi(e - 7)
    };
    if b & 0x80 != 0 { -v } else { v }
}

/// Writes a tiny random Qwen4 checkpoint into the folder `dir`, in the layout of the
/// Qwen/Qwen4-35B-A3B release (the names and shapes of its safetensors headers, scaled down):
/// `config.json` of `model_type` `qwen4_moe` with the text model in `text_config`, the weights
/// under `model.language_model.`, two Gated DeltaNet layers then a QSA attention layer (fused
/// `index_qk_proj`, a budget of 8 tokens so that longer prompts attend sparsely) then another
/// Gated DeltaNet layer, hyper-connections of 4 streams in place of the norms, MoE layers (4 experts as 3D
/// `gate_up_proj` / `down_proj`, 2 per token, a gated shared expert), the n-gram embedding on the
/// second layer (its table in two row shards, its hash constants as int64 buffers), an MTP layer
/// (`mtp.fc_embedding` / `mtp.fc_hidden`). As in the release, the tokenizer and chat template are
/// only in `tokenizer-compat/`; the top has a `tiktoken.model` (here a stand-in that is not one).
/// With `fp8_table`, the n-gram table is FP8 E4M3 rows sharing one bf16 scale (the layout of
/// Qwen/Qwen4-35B-A3B-FP8's), otherwise bf16 with the same values.
pub fn write_qwen4(dir: &Path, fp8_table: bool) -> Result<()> {
    let compat = dir.join(crate::engine::COMPAT_TOKENIZER_DIR);
    std::fs::create_dir_all(&compat).with_context(|| compat.display().to_string())?;
    let (h, hc, lr) = (128usize, 4usize, 32usize);
    let w = hc * h;
    let (heads, kv, hd) = (4usize, 2usize, 64usize);
    let (nk, nv, dk, dv, kc) = (2usize, 4usize, 32usize, 32usize, 4usize);
    let (ne, mi) = (4usize, 64usize);
    let (ixh, ixd) = (4usize, 32usize);
    // N-gram embedding: bigrams and trigrams, 2 heads each, rows of 32.
    let (per, e) = (2usize, 128usize);
    let sizes: [i64; 4] = [1009, 1013, 1019, 1021];
    let offsets: Vec<i64> = sizes.iter().scan(0, |a, s| Some(std::mem::replace(a, *a + s))).collect();
    let rows = (sizes.iter().sum::<i64>() as usize).next_multiple_of(128);
    let dim = e / (2 * per);
    let types = ["linear_attention", "linear_attention", "full_attention", "linear_attention"];
    let (eot, im_end) = (SPECIAL_BASE, SPECIAL_BASE + 2);
    let mut text = json!({
        "model_type": "qwen4_moe_text",
        "hidden_size": h, "num_hidden_layers": types.len(), "layer_types": types, "full_attention_interval": 3,
        "num_attention_heads": heads, "num_key_value_heads": kv, "head_dim": hd, "vocab_size": VOCAB,
        "rms_norm_eps": 1e-6, "hidden_act": "silu", "attention_bias": false, "tie_word_embeddings": false,
        "linear_conv_kernel_dim": kc, "linear_key_head_dim": dk, "linear_value_head_dim": dv,
        "linear_num_key_heads": nk, "linear_num_value_heads": nv, "mamba_ssm_dtype": "float32",
        "num_experts": ne, "num_experts_per_tok": 2, "moe_intermediate_size": mi, "shared_expert_intermediate_size": mi,
        "bos_token_id": eot, "eos_token_id": eot,
        "rope_parameters": {"rope_type": "default", "rope_theta": 10000000, "partial_rotary_factor": 0.25,
                            "mrope_section": [3, 3, 2], "mrope_interleaved": true},
    });
    // (Two objects: one is past `json!`'s recursion limit.)
    let exp = json!({
        "hc_count": hc, "hc_lowrank": lr, "output_gate_type": "sigmoid",
        "indexer_budget": 8, "indexer_compress_ratio": 4, "indexer_head_dim": ixd, "indexer_n_heads": ixh, "indexer_kv_heads": 1,
        "ple_layer_ids": [2], "ple_embed_dim": e, "ple_conv_kernel_size": 4, "ngram_size": 3, "heads_per_ngram": per,
        "ngram_vocab_size_base": 1000, "make_ngram_vocab_size_divisible_by": 128, "split_ngram_parts": 2,
        "mtp": {"hybrid": true, "layer_types": ["full_attention"], "num_hidden_layers": 1},
        "mtp_num_hidden_layers": 1, "mtp_use_dedicated_embeddings": false,
    });
    if let (Some(t), serde_json::Value::Object(x)) = (text.as_object_mut(), exp) {
        t.extend(x);
    }
    let config = json!({
        "architectures": ["Qwen4MoeForConditionalGeneration"], "model_type": "qwen4_moe",
        "tie_word_embeddings": false, "text_config": text,
    });
    std::fs::write(dir.join("config.json"), serde_json::to_vec_pretty(&config)?)?;
    std::fs::write(
        dir.join("generation_config.json"),
        serde_json::to_vec(&json!({"eos_token_id": [im_end, eot], "pad_token_id": eot}))?,
    )?;
    std::fs::write(dir.join("tiktoken.model"), "not a vocabulary\n")?;
    let tok = crate::inkling::tiny::byte_tokenizer(&SPECIAL, SPECIAL_BASE);
    std::fs::write(compat.join("tokenizer.json"), serde_json::to_vec(&tok)?)?;
    std::fs::write(
        compat.join("chat_template.jinja"),
        "{#- Qwen4 Jinja chat template for compatibility only. -#}\n{{- '<|im_start|>system\\n' + 'Reasoning effort is set to ' + effort + '.' -}}\n",
    )?;

    let mut t = Tensors::new(13);
    let s = |n: usize| 2.0 / (n as f32).sqrt();
    let hcs = |t: &mut Tensors, p: &str| {
        t.add(format!("{p}hc_norm.weight"), &[w], 0.4, 0.0);
        t.add(format!("{p}input_mix_weight_down.weight"), &[lr, w], s(w), 0.0);
        t.add(format!("{p}input_mix_weight_up.weight"), &[w, lr], s(lr), 0.0);
    };
    let layer_hc = |t: &mut Tensors, p: &str| {
        for m in ["attn_hyper_connection.", "mlp_hyper_connection."] {
            hcs(t, &format!("{p}{m}"));
            t.add(format!("{p}{m}block_inject_weight.weight"), &[hc, w], s(w), 0.0);
        }
    };
    let attn = |t: &mut Tensors, p: &str| {
        let a = format!("{p}self_attn.");
        t.add(format!("{a}q_proj.weight"), &[2 * heads * hd, h], s(h), 0.0);
        t.add(format!("{a}k_proj.weight"), &[kv * hd, h], s(h), 0.0);
        t.add(format!("{a}v_proj.weight"), &[kv * hd, h], s(h), 0.0);
        t.add(format!("{a}o_proj.weight"), &[h, heads * hd], s(heads * hd), 0.0);
        t.add(format!("{a}q_norm.weight"), &[hd], 0.4, 0.0);
        t.add(format!("{a}k_norm.weight"), &[hd], 0.4, 0.0);
        t.add(format!("{a}indexer.index_qk_proj.weight"), &[(ixh + 1) * ixd, h], s(h), 0.0);
        t.add(format!("{a}indexer.q_layernorm.weight"), &[ixd], 0.4, 0.0);
        t.add(format!("{a}indexer.k_layernorm.weight"), &[ixd], 0.4, 0.0);
    };
    let moe = |t: &mut Tensors, p: &str| {
        let m = format!("{p}mlp.");
        t.add(format!("{m}gate.weight"), &[ne, h], 1.0, 0.0);
        t.add(format!("{m}experts.gate_up_proj"), &[ne, 2 * mi, h], s(h), 0.0);
        t.add(format!("{m}experts.down_proj"), &[ne, h, mi], s(mi), 0.0);
        for (n, o, i) in [("gate", mi, h), ("up", mi, h), ("down", h, mi)] {
            t.add(format!("{m}shared_expert.{n}_proj.weight"), &[o, i], s(i), 0.0);
        }
        t.add(format!("{m}shared_expert_gate.weight"), &[1, h], 1.0, 0.0);
    };
    let lm = "model.language_model.";
    t.add(format!("{lm}embed_tokens.weight"), &[VOCAB, h], 0.6, 0.0);
    t.add("lm_head.weight".into(), &[VOCAB, h], s(h), 0.0);
    hcs(&mut t, &format!("{lm}hyper_connection_mixer."));
    let conv_dim = 2 * nk * dk + nv * dv;
    for (l, ty) in types.iter().enumerate() {
        let p = format!("{lm}layers.{l}.");
        layer_hc(&mut t, &p);
        if *ty == "full_attention" {
            attn(&mut t, &p);
        } else {
            let g = format!("{p}linear_attn.");
            t.add(format!("{g}in_proj_qkv.weight"), &[conv_dim, h], s(h), 0.0);
            t.add(format!("{g}in_proj_z.weight"), &[nv * dv, h], s(h), 0.0);
            t.add(format!("{g}in_proj_b.weight"), &[nv, h], s(h), 0.0);
            t.add(format!("{g}in_proj_a.weight"), &[nv, h], s(h), 0.0);
            t.add(format!("{g}conv1d.weight"), &[conv_dim, 1, kc], 1.0, 0.0);
            t.add(format!("{g}A_log"), &[nv], 1.0, 0.0);
            t.add(format!("{g}dt_bias"), &[nv], 1.0, 0.0);
            t.add(format!("{g}norm.weight"), &[dv], 0.4, 1.0);
            t.add(format!("{g}out_proj.weight"), &[h, nv * dv], s(nv * dv), 0.0);
        }
        moe(&mut t, &p);
        if l == 1 {
            let q = format!("{p}ple.");
            t.add(format!("{q}conv1d.weight"), &[w, 1, 4], 0.6, 0.0);
            t.add(format!("{q}key_proj.weight"), &[w, e], s(e), 0.0);
            t.add(format!("{q}value_proj.weight"), &[h, e], s(e), 0.0);
            for n in ["norm_conv", "norm_key", "norm_query"] {
                t.add(format!("{q}{n}.weight"), &[w], 0.4, 0.0);
            }
            let ep = format!("{q}ple_embedding.");
            // FP8 E4M3 values from their own generator (no NaN), times a power of two: the same
            // table as FP8 rows with one scale or as bf16 (each value exact in both).
            let mut g = 99u64;
            let mut byte = || {
                g = g.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let b = (g >> 56) as u8;
                if b & 0x7f == 0x7f { b ^ 1 } else { b }
            };
            for k in 0..2 {
                let name = format!("{ep}ngram_embedding.shard_{k}.weight");
                let q: Vec<u8> = (0..rows / 2 * dim).map(|_| byte()).collect();
                if fp8_table {
                    t.raw.push((name, "F8_E4M3", vec![rows / 2, dim], q));
                } else {
                    let v = q.iter().map(|&b| e4m3(b) * FP8_TABLE_SCALE).collect();
                    t.list.push((name, vec![rows / 2, dim], v));
                }
            }
            if fp8_table {
                // (Not `add`: the other weights draw the same noise in both layouts.)
                t.list
                    .push((format!("{ep}ngram_embedding.weight_scale"), vec![1], vec![FP8_TABLE_SCALE]));
            }
            t.add_i64(format!("{ep}layer_multipliers"), &[23703573157769, 20109073645365, 8052911324071]);
            t.add_i64(format!("{ep}ngram_heads_offsets"), &offsets);
            t.add_i64(format!("{ep}ngram_heads_vocab_sizes"), &sizes);
        }
    }
    t.add("mtp.fc_embedding.weight".into(), &[h, h], s(h), 0.0);
    t.add("mtp.fc_hidden.weight".into(), &[h, h], s(h), 0.0);
    t.add("mtp.pre_fc_norm_embedding.weight".into(), &[h], 0.4, 0.0);
    t.add("mtp.pre_fc_norm_hidden.weight".into(), &[w], 0.4, 0.0);
    hcs(&mut t, "mtp.hyper_connection_mixer.");
    layer_hc(&mut t, "mtp.layers.0.");
    attn(&mut t, "mtp.layers.0.");
    moe(&mut t, "mtp.layers.0.");
    t.write(dir)
}

#[cfg(test)]
mod tests {
    use crate::config::QwenConfig;
    use crate::model::Quant;
    use crate::qwen::{QwenModel, QwenSession};
    use crate::qwen_mtp::{MtpDecoder, MtpOptions};
    use crate::safetensors::ModelFiles;
    use crate::sampler::{Sampler, argmax};

    fn load(tag: &str, moe: bool, mtp: bool) -> (&'static QwenModel<'static>, &'static ModelFiles) {
        let dir = std::env::temp_dir().join(format!("oxinfer-q35-tiny-{tag}-{}", std::process::id()));
        super::write(&dir, moe, mtp).unwrap();
        let files: &'static ModelFiles = Box::leak(Box::new(ModelFiles::open(&dir, true).unwrap()));
        let cfg = QwenConfig::load(&dir).unwrap();
        let m = Box::leak(Box::new(QwenModel::load(cfg, files, Quant::Bf16).unwrap()));
        (m, files)
    }

    /// Test tokens. (In lib tests `kernels::set_decode_max_tokens` is per thread, so the passes
    /// of 8 to 15 tokens of a test keep one kernel choice whatever other tests set.)
    fn toks(n: usize, seed: u32) -> Vec<u32> {
        (0..n as u32).map(|i| (i * 37 + seed * 11 + 5) % super::SPECIAL_BASE).collect()
    }

    fn bits(v: &[f32]) -> Vec<u32> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    /// Greedy one-token steps from `first`: the logits after each.
    fn steps(m: &QwenModel, s: &mut QwenSession, first: u32, n: usize) -> Vec<Vec<f32>> {
        let mut t = first;
        (0..n)
            .map(|_| {
                let l = m.forward(s, &[t]);
                t = argmax(&l);
                l
            })
            .collect()
    }

    /// A session gone back to a checkpoint (after a reply ran past it) gives the logits of a
    /// fresh session that ran the same passes, bit for bit: dense and MoE, to the prompt but its
    /// last token and to the shared prefix; checkpoints past the position gone back to go.
    #[test]
    fn checkpoint_cut_back_matches_fresh() {
        for moe in [false, true] {
            let (m, _) = load(&format!("cp{moe}"), moe, false);
            let (a, b, c) = (toks(40, 1), toks(17, 2), toks(7, 3));
            let mut s = m.new_session();
            assert!(s.checkpointable());
            m.forward(&mut s, &a[..20]);
            s.checkpoint(2);
            m.forward(&mut s, &a[20..39]);
            s.checkpoint(2);
            assert_eq!(s.checkpoint_positions(), [20, 39]);
            let l = m.forward(&mut s, &a[39..]);
            steps(m, &mut s, argmax(&l), 30);
            assert_eq!(s.reachable(45), 39);
            assert_eq!(s.reachable(30), 20);
            assert_eq!(s.reachable(10), 0);
            assert!(s.cut_to(30).is_err(), "no checkpoint there");
            // To the previous prompt but its last token.
            s.cut_to(39).unwrap();
            assert_eq!(s.pos, 39);
            let got = m.forward(&mut s, &b);
            let got_steps = steps(m, &mut s, argmax(&got), 6);
            let mut f = m.new_session();
            m.forward(&mut f, &a[..20]);
            m.forward(&mut f, &a[20..39]);
            let want = m.forward(&mut f, &b);
            assert_eq!(bits(&got), bits(&want), "moe {moe}: after the cut back");
            for (g, w) in got_steps.iter().zip(steps(m, &mut f, argmax(&want), 6)) {
                assert_eq!(bits(g), bits(&w), "moe {moe}: steps after the cut back");
            }
            // To the shared prefix: the later checkpoint goes.
            s.cut_to(20).unwrap();
            assert_eq!(s.checkpoint_positions(), [20]);
            let got = m.forward(&mut s, &c);
            let mut f = m.new_session();
            m.forward(&mut f, &a[..20]);
            assert_eq!(bits(&got), bits(&m.forward(&mut f, &c)), "moe {moe}: to the prefix");
            // At most `max`: the lowest and the newest stay.
            s.checkpoint(2);
            m.forward(&mut s, &b);
            s.checkpoint(2);
            assert_eq!(s.checkpoint_positions(), [20, 44]);
            // Off.
            let mut s = m.new_session();
            m.forward(&mut s, &a);
            s.checkpoint(0);
            assert!(s.checkpoint_positions().is_empty());
        }
    }

    /// The MTP decoder goes back to a checkpoint with its layer's cache and pending rows: the
    /// logits and the greedy speculative reply are those of a fresh decoder's same passes.
    #[test]
    fn mtp_checkpoint_cut_back_matches_fresh() {
        for moe in [false, true] {
            let (m, files) = load(&format!("mtp{moe}"), moe, true);
            let mtp = Box::leak(Box::new(m.load_mtp(files).unwrap()));
            let opts = MtpOptions {
                draft_tokens: 3,
                stop: Vec::new(),
                ..MtpOptions::default()
            };
            let (a, b) = (toks(40, 4), toks(17, 5));
            let reply = |d: &mut MtpDecoder, l: &[f32], n: usize| {
                let mut g = Sampler::new(0.0, 0, 1.0, 1);
                let mut out = vec![argmax(l)];
                d.push(out[0]);
                while out.len() < n {
                    out.extend(d.step(&mut g, n - out.len()));
                }
                out
            };
            let mut d = MtpDecoder::new(m, mtp, opts.clone());
            d.prefill(&a[..20], 512);
            d.checkpoint(2);
            d.prefill(&a[20..39], 512);
            d.checkpoint(2);
            let l = d.prefill(&a[39..], 512);
            reply(&mut d, &l, 30);
            assert!(d.has_checkpoint(39) && d.has_checkpoint(20));
            assert_eq!(d.reachable(45), 39);
            d.cut_to(39).unwrap();
            let got = d.prefill(&b, 512);
            let got_reply = reply(&mut d, &got, 16);
            let mut f = MtpDecoder::new(m, mtp, opts.clone());
            f.prefill(&a[..20], 512);
            f.prefill(&a[20..39], 512);
            let want = f.prefill(&b, 512);
            assert_eq!(bits(&got), bits(&want), "moe {moe}");
            assert_eq!(got_reply, reply(&mut f, &want, 16), "moe {moe}");
            d.cut_to(20).unwrap();
            assert!(!d.has_checkpoint(39));
            let got = d.prefill(&b, 512);
            let mut f = MtpDecoder::new(m, mtp, opts.clone());
            f.prefill(&a[..20], 512);
            assert_eq!(bits(&got), bits(&f.prefill(&b, 512)), "moe {moe}: to the prefix");
        }
    }

    /// The release layout of Qwen4 (`super::write_qwen4`: `qwen4_moe`, `model.language_model.`,
    /// the n-gram table in row shards with int64 hash constants, the fused QSA projection, MTP
    /// with `fc_embedding` / `fc_hidden`) loads as Qwen4-Exp. A prompt past the QSA budget (so
    /// that later tokens attend sparsely) and across an EOS (which resets the n-grams) gives the
    /// same last logits in one pass and in three; MTP speculative decoding from the checkpoint's
    /// own MTP layer gives the plain greedy tokens.
    #[test]
    fn qwen4_release_layout_runs() {
        let dir = std::env::temp_dir().join(format!("oxinfer-q4-tiny-model-{}", std::process::id()));
        super::write_qwen4(&dir, false).unwrap();
        assert_eq!(crate::config::model_type(&dir).unwrap(), "qwen4_moe");
        let files: &'static ModelFiles = Box::leak(Box::new(ModelFiles::open(&dir, true).unwrap()));
        let cfg = QwenConfig::load(&dir).unwrap();
        assert!(cfg.is_exp());
        let m = Box::leak(Box::new(QwenModel::load(cfg, files, Quant::Bf16).unwrap()));
        let mut a = toks(40, 7);
        a[9] = super::SPECIAL_BASE;
        let mut s = m.new_session();
        let whole = m.forward(&mut s, &a);
        let mut s2 = m.new_session();
        m.forward(&mut s2, &a[..17]);
        m.forward(&mut s2, &a[17..39]);
        let parts = m.forward(&mut s2, &a[39..]);
        let scale = whole.iter().fold(0f32, |x, v| x.max(v.abs()));
        let diff = whole.iter().zip(&parts).fold(0f32, |x, (p, q)| x.max((p - q).abs()));
        assert!(diff <= 1e-3 * scale, "one pass against three: {diff} of {scale}");
        assert_eq!(argmax(&whole), argmax(&parts));
        let plain = {
            let mut s = m.new_session();
            let l = m.forward(&mut s, &a);
            let mut out = vec![argmax(&l)];
            for l in steps(m, &mut s, out[0], 15) {
                out.push(argmax(&l));
            }
            out
        };
        let mtp = Box::leak(Box::new(m.load_mtp(files).unwrap()));
        let opts = MtpOptions {
            draft_tokens: 3,
            stop: Vec::new(),
            ..MtpOptions::default()
        };
        let mut d = MtpDecoder::new(m, mtp, opts);
        let l = d.prefill(&a, 512);
        let mut g = Sampler::new(0.0, 0, 1.0, 1);
        let mut out = vec![argmax(&l)];
        d.push(out[0]);
        while out.len() < plain.len() {
            out.extend(d.step(&mut g, plain.len() - out.len()));
        }
        assert_eq!(out, plain);
    }

    /// The n-gram table as FP8 rows with one scale (Qwen/Qwen4-35B-A3B-FP8's layout) gives the
    /// logits of the same table in bf16, bit for bit, over a prompt that reads many of its rows.
    #[test]
    fn qwen4_fp8_ngram_table() {
        let run = |fp8: bool| {
            let dir = std::env::temp_dir().join(format!("oxinfer-q4-tiny-fp8{fp8}-{}", std::process::id()));
            super::write_qwen4(&dir, fp8).unwrap();
            let files: &'static ModelFiles = Box::leak(Box::new(ModelFiles::open(&dir, true).unwrap()));
            let m = QwenModel::load(QwenConfig::load(&dir).unwrap(), files, Quant::Bf16).unwrap();
            let mut s = m.new_session();
            let l = m.forward(&mut s, &toks(40, 3));
            let mut out = bits(&l);
            for l in steps(&m, &mut s, argmax(&l), 4) {
                out.extend(bits(&l));
            }
            out
        };
        assert_eq!(run(true), run(false));
    }

    /// The engine on the same checkpoint: the tokenizer from `tokenizer-compat/` (not the
    /// top-level `tiktoken.model`), Qwen4's chat format from the template there, a reply.
    #[test]
    fn qwen4_release_layout_chats() {
        use crate::engine::{Engine, EngineOptions, Flow, Message};
        let dir = std::env::temp_dir().join(format!("oxinfer-q4-tiny-engine-{}", std::process::id()));
        super::write_qwen4(&dir, false).unwrap();
        let tok = crate::engine::load_tokenizer(&dir).unwrap();
        assert_eq!(tok.token_to_id("<|im_end|>"), Some(super::SPECIAL_BASE + 2));
        assert!(crate::chat::QwenChat::for_model(&dir).qwen4);
        let mut o = EngineOptions::default();
        o.set("device", "cpu").unwrap();
        let mut e = Engine::load(dir.to_str().unwrap(), &o).unwrap();
        e.config_mut().max_tokens = 6;
        let hi = [Message::user("Hi")];
        let text = e.render(&hi).unwrap().0;
        // (Thinking is off unless asked for.)
        assert!(
            text.starts_with("<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"),
            "{text}"
        );
        assert!(
            text.ends_with("<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think></think>"),
            "{text}"
        );
        let r = e.chat(&hi, &mut |_| Flow::Continue).unwrap();
        assert!(r.stats.prompt_tokens > 0);
    }
}
