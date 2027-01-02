//! Tiny random Qwen3.5 checkpoints (bf16 noise from a fixed-seed generator: deterministic,
//! meaningless) for tests that run the model, its MTP layer, the engine and the server without a
//! real one ([`write()`]): three Gated DeltaNet layers then a gated full-attention layer of width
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
    /// Store `list` as f32 (else bf16).
    f32: bool,
}

impl Tensors {
    fn new(seed: u64) -> Self {
        Tensors {
            list: Vec::new(),
            raw: Vec::new(),
            seed,
            f32: false,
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
                if self.f32 {
                    data.extend_from_slice(&v.to_le_bytes());
                } else {
                    data.extend_from_slice(&((v.to_bits() + 0x8000) >> 16).to_le_bytes()[..2]);
                }
            }
            let dtype = if self.f32 { "F32" } else { "BF16" };
            head.insert(name, json!({"dtype": dtype, "shape": shape, "data_offsets": [start, data.len()]}));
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

/// Writes a random PEFT LoRA adapter for [`write()`]'s dense models into the folder `dir`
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

/// Writes a random PEFT LoRA adapter of [`write()`]'s dense MTP layer into the folder `dir`: rank
/// 4, alpha 8, on `mtp.fc`, the layer's query, key, value and output projections and its MLP
/// projections, `A` and `B` noise of width `scale` from `seed`.
pub fn write_mtp_adapter(dir: &Path, seed: u64, scale: f32) -> Result<()> {
    std::fs::create_dir_all(dir).with_context(|| dir.display().to_string())?;
    let (r, heads, kv, hd, inter) = (4usize, 2usize, 1usize, 128usize, 512usize);
    let mut t = Tensors::new(seed);
    let p = "base_model.model.mtp.";
    let mods = [
        ("fc".to_string(), H, 2 * H),
        ("layers.0.self_attn.q_proj".into(), 2 * heads * hd, H),
        ("layers.0.self_attn.k_proj".into(), kv * hd, H),
        ("layers.0.self_attn.v_proj".into(), kv * hd, H),
        ("layers.0.self_attn.o_proj".into(), H, heads * hd),
        ("layers.0.mlp.gate_proj".into(), inter, H),
        ("layers.0.mlp.up_proj".into(), inter, H),
        ("layers.0.mlp.down_proj".into(), H, inter),
    ];
    for (m, n_out, n_in) in mods {
        t.add(format!("{p}{m}.lora_A.weight"), &[r, n_in], scale, 0.0);
        t.add(format!("{p}{m}.lora_B.weight"), &[n_out, r], scale, 0.0);
    }
    t.write_as(&dir.join("adapter_model.safetensors"))?;
    let config = json!({
        "peft_type": "LORA", "r": r, "lora_alpha": 2 * r,
        "target_modules": ["fc", "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    });
    let path = dir.join("adapter_config.json");
    std::fs::write(&path, config.to_string()).with_context(|| path.display().to_string())
}

/// Writes a tiny random DSpark draft for [`write()`]'s models into the folder `dir` (`config.json`
/// and bf16 safetensors in the Hugging Face layout): one Qwen3 GQA layer half as wide as the
/// target, with its own embeddings and LM head, blocks of 3, reading the streams entering the
/// target's layers 0 and 1, a Markov head and a confidence head.
pub fn write_draft(dir: &Path, seed: u64) -> Result<()> {
    write_draft_of(dir, seed, 16)
}

/// [`write_draft`] with attention heads of 64 dimensions, which a CUDA device's decode plans
/// take (heads of 64 to 512): this draft's passes run there, with device copies of its KV
/// caches.
pub fn write_draft_device(dir: &Path, seed: u64) -> Result<()> {
    write_draft_of(dir, seed, 64)
}

/// [`write_draft`] with heads of `hd` dimensions.
fn write_draft_of(dir: &Path, seed: u64, hd: usize) -> Result<()> {
    std::fs::create_dir_all(dir).with_context(|| dir.display().to_string())?;
    let (nh, nkv, inter, dh) = (2usize, 1usize, 32usize, H / 2);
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
/// tied embeddings, [`write()`]'s tokenizer. The models the LoRA trainer's tests run
/// (`crate::lora_train`).
pub fn write_dense(dir: &Path, llama: bool) -> Result<()> {
    write_dense_sized(dir, llama, 64, 16, 128, 3)
}

/// The vision markers of [`write_dense_vl`]'s tokenizer, after [`SPECIAL`].
pub const VL_SPECIAL: [&str; 4] = ["<|vision_start|>", "<|vision_end|>", "<|image_pad|>", "<|video_pad|>"];

/// [`write_dense`] (Qwen3, not Llama) as a vision-language model, as Qwen-Image-Edit's text
/// encoder is one: the tokenizer and vocabulary with [`VL_SPECIAL`] after [`SPECIAL`], and a
/// Qwen2.5-VL vision tower (`visual.*`: 2 blocks of 32, 2 heads, window attention in the first,
/// 14-pixel patches merged 2 x 2 into the model's 64).
pub fn write_dense_vl(dir: &Path) -> Result<()> {
    write_dense_sized(dir, false, 64, 16, 128, 3)?;
    let mut special: Vec<&str> = SPECIAL.to_vec();
    special.extend(VL_SPECIAL);
    let vocab = SPECIAL_BASE as usize + special.len();
    let tok = crate::inkling::tiny::byte_tokenizer(&special, SPECIAL_BASE);
    std::fs::write(dir.join("tokenizer.json"), serde_json::to_vec(&tok)?)?;
    let (vh, vinter, depth, heads, patch, merge, tp, out) = (32usize, 48usize, 2usize, 2usize, 14usize, 2usize, 2usize, 64usize);
    let mut cfg: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.join("config.json"))?)?;
    cfg["vocab_size"] = json!(vocab);
    let id = |t: &str| SPECIAL_BASE as usize + special.iter().position(|s| *s == t).unwrap();
    cfg["vision_start_token_id"] = json!(id("<|vision_start|>"));
    cfg["vision_end_token_id"] = json!(id("<|vision_end|>"));
    cfg["image_token_id"] = json!(id("<|image_pad|>"));
    cfg["video_token_id"] = json!(id("<|video_pad|>"));
    cfg["vision_config"] = json!({
        "depth": depth, "hidden_size": vh, "hidden_act": "silu", "intermediate_size": vinter, "num_heads": heads,
        "in_channels": 3, "patch_size": patch, "spatial_merge_size": merge, "temporal_patch_size": tp,
        "out_hidden_size": out, "window_size": 112, "fullatt_block_indexes": [1], "tokens_per_second": 2,
    });
    std::fs::write(dir.join("config.json"), serde_json::to_vec_pretty(&cfg)?)?;
    // The language model's tensors again, with the larger vocabulary, and the tower's.
    let st = crate::safetensors::ModelFiles::open(dir, true)?;
    let mut names: Vec<String> = st.names().cloned().collect();
    names.sort();
    let mut t = Tensors::new(12);
    for n in &names {
        let info = st.info(n).context("tensor")?;
        let (mut shape, mut v) = (info.shape.clone(), st.f32(n)?);
        if n == "model.embed_tokens.weight" {
            let h = shape[1];
            v.extend((0..(vocab - shape[0]) * h).map(|i| ((i * 7919) % 97) as f32 / 97.0 - 0.5));
            shape[0] = vocab;
        }
        t.list.push((n.clone(), shape, v));
    }
    drop(st);
    let s = |n: usize| 2.0 / (n as f32).sqrt();
    let lin = |t: &mut Tensors, n: &str, o: usize, i: usize| {
        t.add(format!("visual.{n}.weight"), &[o, i], s(i), 0.0);
        t.add(format!("visual.{n}.bias"), &[o], 0.1, 0.0);
    };
    t.add(
        "visual.patch_embed.proj.weight".into(),
        &[vh, 3, tp, patch, patch],
        s(3 * tp * patch * patch),
        0.0,
    );
    for l in 0..depth {
        let b = format!("blocks.{l}");
        t.add(format!("visual.{b}.norm1.weight"), &[vh], 0.4, 1.0);
        t.add(format!("visual.{b}.norm2.weight"), &[vh], 0.4, 1.0);
        lin(&mut t, &format!("{b}.attn.qkv"), 3 * vh, vh);
        lin(&mut t, &format!("{b}.attn.proj"), vh, vh);
        lin(&mut t, &format!("{b}.mlp.gate_proj"), vinter, vh);
        lin(&mut t, &format!("{b}.mlp.up_proj"), vinter, vh);
        lin(&mut t, &format!("{b}.mlp.down_proj"), vh, vinter);
    }
    let mh = vh * merge * merge;
    t.add("visual.merger.ln_q.weight".into(), &[vh], 0.4, 1.0);
    lin(&mut t, "merger.mlp.0", mh, mh);
    lin(&mut t, "merger.mlp.2", out, mh);
    t.write(dir)
}

/// [`write_dense`] at sizes a GPU backend has decode kernels for: width 256, heads of 64,
/// MLPs of 512.
pub fn write_dense_device(dir: &Path, llama: bool) -> Result<()> {
    write_dense_sized(dir, llama, 256, 64, 512, 3)
}

/// [`write_dense_device`] (the Qwen3 layout) with `layers` layers.
pub fn write_dense_device_layers(dir: &Path, layers: usize) -> Result<()> {
    write_dense_sized(dir, false, 256, 64, 512, layers)
}

/// A single dense Qwen3 block with whole 1,024-column tiles for
/// the tensor-core gate and up projections of multi-session plans.
pub fn write_dense_device_wide(dir: &Path) -> Result<()> {
    write_dense_sized(dir, false, 1024, 64, 1024, 1)
}

/// [`write_dense`] of width `h` with heads of `hd`, MLPs of `inter` and `layers` layers.
fn write_dense_sized(dir: &Path, llama: bool, h: usize, hd: usize, inter: usize, layers: usize) -> Result<()> {
    std::fs::create_dir_all(dir).with_context(|| dir.display().to_string())?;
    let (heads, kv) = (4usize, 2usize);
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

/// Writes a tiny random Qwen3 MoE checkpoint (`qwen3_moe`: Qwen3-30B-A3B's layer at small
/// sizes) into the folder `dir`: width 256, 4 query heads over 2 key / value heads of 128 with
/// query / key norms, three layers of which the middle one is dense (`mlp_only_layers`, an MLP of
/// 512) and the others 16 softmax-routed SiLU experts of 128, 4 per token, renormalized, no shared
/// expert; one module per expert (the releases' layout), [`write()`]'s tokenizer.
pub fn write_qwen3_moe(dir: &Path) -> Result<()> {
    write_qwen3_moe_routed(dir, true)
}

/// [`write_qwen3_moe`] with `norm_topk_prob` as given: false, the chosen experts keep their
/// softmax weights over all the experts (transformers' default).
pub fn write_qwen3_moe_routed(dir: &Path, norm_topk_prob: bool) -> Result<()> {
    std::fs::create_dir_all(dir).with_context(|| dir.display().to_string())?;
    let (h, heads, kv, hd, inter, layers) = (H, 4usize, 2usize, 128usize, 512usize, 3usize);
    let (ne, k, mi) = (16usize, 4usize, 128usize);
    let config = json!({
        "architectures": ["Qwen3MoeForCausalLM"], "model_type": "qwen3_moe",
        "hidden_size": h, "intermediate_size": inter, "num_hidden_layers": layers,
        "num_attention_heads": heads, "num_key_value_heads": kv, "head_dim": hd, "vocab_size": VOCAB,
        "rms_norm_eps": 1e-6, "rope_theta": 1000000.0, "hidden_act": "silu", "attention_bias": false,
        "max_position_embeddings": 4096, "tie_word_embeddings": false, "eos_token_id": SPECIAL_BASE + 2,
        "num_experts": ne, "num_experts_per_tok": k, "moe_intermediate_size": mi,
        "norm_topk_prob": norm_topk_prob, "decoder_sparse_step": 1, "mlp_only_layers": [1],
    });
    std::fs::write(dir.join("config.json"), serde_json::to_vec_pretty(&config)?)?;
    let tok = crate::inkling::tiny::byte_tokenizer(&SPECIAL, SPECIAL_BASE);
    std::fs::write(dir.join("tokenizer.json"), serde_json::to_vec(&tok)?)?;
    let mut t = Tensors::new(13);
    let s = |n: usize| 2.0 / (n as f32).sqrt();
    t.add("model.embed_tokens.weight".into(), &[VOCAB, h], 0.6, 0.0);
    t.add("lm_head.weight".into(), &[VOCAB, h], s(h), 0.0);
    t.add("model.norm.weight".into(), &[h], 0.4, 1.0);
    for l in 0..layers {
        let p = format!("model.layers.{l}.");
        for (n, o, i) in [
            ("self_attn.q_proj", heads * hd, h),
            ("self_attn.k_proj", kv * hd, h),
            ("self_attn.v_proj", kv * hd, h),
            ("self_attn.o_proj", h, heads * hd),
        ] {
            t.add(format!("{p}{n}.weight"), &[o, i], s(i), 0.0);
        }
        t.add(format!("{p}self_attn.q_norm.weight"), &[hd], 0.4, 1.0);
        t.add(format!("{p}self_attn.k_norm.weight"), &[hd], 0.4, 1.0);
        let mlp = |t: &mut Tensors, p: &str, inter: usize| {
            for (n, o, i) in [("gate", inter, h), ("up", inter, h), ("down", h, inter)] {
                t.add(format!("{p}{n}_proj.weight"), &[o, i], s(i), 0.0);
            }
        };
        if l == 1 {
            mlp(&mut t, &format!("{p}mlp."), inter);
        } else {
            // (Wide enough that the choice of experts changes from token to token.)
            t.add(format!("{p}mlp.gate.weight"), &[ne, h], 4.0 * s(h), 0.0);
            for e in 0..ne {
                mlp(&mut t, &format!("{p}mlp.experts.{e}."), mi);
            }
        }
        for n in ["input_layernorm", "post_attention_layernorm"] {
            t.add(format!("{p}{n}.weight"), &[h], 0.4, 1.0);
        }
    }
    t.write(dir)
}

/// The checkpoint [`write_qwen3_moe`] wrote into `dir` as the GGUF file `path`, as llama.cpp's
/// converter lays out a `qwen3moe` file (the experts stacked per layer, the dense layer's MLP
/// as `ffn_gate` / `ffn_up` / `ffn_down`; `expert_weights_norm` false where the config's
/// `norm_topk_prob` is not true), with the folder's tokenizer; the tensors `kind`
/// names a ggml format for (by GGUF name and shape) quantized to it, the others float32.
pub fn write_qwen3_moe_gguf(dir: &Path, path: &Path, kind: &dyn Fn(&str, &[usize]) -> Option<crate::ggml::GgmlType>) -> Result<()> {
    write_qwen3_gguf(dir, path, kind)
}

/// The checkpoint [`write_dense_device`] (Qwen3, not Llama) or [`write_qwen3_moe`] wrote into
/// `dir` as the GGUF file `path`: a dense one as a `qwen3` file (the embedding tied, as the
/// folder's), a MoE one as [`write_qwen3_moe_gguf`] says. GGUF data is aligned (32 bytes): the
/// matrices of a streamed file are read in place by a device whose kernels load 16 bytes at a
/// time (`cuda::stream_units`).
pub fn write_qwen3_gguf(dir: &Path, path: &Path, kind: &dyn Fn(&str, &[usize]) -> Option<crate::ggml::GgmlType>) -> Result<()> {
    use crate::deepseek4::tiny::{Meta, gguf_bytes_as};
    let c: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.join("config.json"))?)?;
    let n = |k: &str| c[k].as_u64().with_context(|| format!("config: {k}")).map(|v| v as usize);
    let (h, nl, inter, hd, nh, nkv) = (
        n("hidden_size")?,
        n("num_hidden_layers")?,
        n("intermediate_size")?,
        n("head_dim")?,
        n("num_attention_heads")?,
        n("num_key_value_heads")?,
    );
    let moe = c.get("num_experts").is_some();
    let (ne, mi, v) = if moe {
        (n("num_experts")?, n("moe_intermediate_size")?, n("vocab_size")?)
    } else {
        (0, 0, n("vocab_size")?)
    };
    let files = crate::safetensors::ModelFiles::open(dir, true)?;
    let get = |name: &str| files.f32(name).with_context(|| name.to_string());
    let mut tensors: Vec<(String, Vec<usize>, Vec<f32>)> =
        vec![("token_embd.weight".into(), vec![v, h], get("model.embed_tokens.weight")?)];
    if files.has("lm_head.weight") {
        tensors.push(("output.weight".into(), vec![v, h], get("lm_head.weight")?));
    }
    tensors.push(("output_norm.weight".into(), vec![h], get("model.norm.weight")?));
    for l in 0..nl {
        let (b, p) = (format!("blk.{l}."), format!("model.layers.{l}."));
        for (to, from, shape) in [
            ("attn_norm", "input_layernorm", vec![h]),
            ("ffn_norm", "post_attention_layernorm", vec![h]),
            ("attn_q", "self_attn.q_proj", vec![nh * hd, h]),
            ("attn_k", "self_attn.k_proj", vec![nkv * hd, h]),
            ("attn_v", "self_attn.v_proj", vec![nkv * hd, h]),
            ("attn_output", "self_attn.o_proj", vec![h, nh * hd]),
            ("attn_q_norm", "self_attn.q_norm", vec![hd]),
            ("attn_k_norm", "self_attn.k_norm", vec![hd]),
        ] {
            tensors.push((format!("{b}{to}.weight"), shape, get(&format!("{p}{from}.weight"))?));
        }
        if files.has(&format!("{p}mlp.gate.weight")) {
            tensors.push((format!("{b}ffn_gate_inp.weight"), vec![ne, h], get(&format!("{p}mlp.gate.weight"))?));
            for (to, from, shape) in [
                ("ffn_gate_exps", "gate_proj", vec![ne, mi, h]),
                ("ffn_up_exps", "up_proj", vec![ne, mi, h]),
                ("ffn_down_exps", "down_proj", vec![ne, h, mi]),
            ] {
                let mut all = Vec::new();
                for e in 0..ne {
                    all.extend(get(&format!("{p}mlp.experts.{e}.{from}.weight"))?);
                }
                tensors.push((format!("{b}{to}.weight"), shape, all));
            }
        } else {
            for (to, from, shape) in [
                ("ffn_gate", "gate_proj", vec![inter, h]),
                ("ffn_up", "up_proj", vec![inter, h]),
                ("ffn_down", "down_proj", vec![h, inter]),
            ] {
                tensors.push((format!("{b}{to}.weight"), shape, get(&format!("{p}mlp.{from}.weight"))?));
            }
        }
    }
    let a = if moe { "qwen3moe" } else { "qwen3" };
    let u = |x: usize| Meta::U32(x as u32);
    let mut meta: Vec<(String, Meta)> = vec![
        ("general.architecture".into(), Meta::Str(a)),
        (format!("{a}.block_count"), u(nl)),
        (format!("{a}.context_length"), u(n("max_position_embeddings")?)),
        (format!("{a}.embedding_length"), u(h)),
        (format!("{a}.feed_forward_length"), u(inter)),
        (format!("{a}.attention.head_count"), u(nh)),
        (format!("{a}.attention.head_count_kv"), u(nkv)),
        (format!("{a}.attention.key_length"), u(hd)),
        (format!("{a}.attention.value_length"), u(hd)),
        (
            format!("{a}.rope.freq_base"),
            Meta::F32(c["rope_theta"].as_f64().unwrap_or(1e6) as f32),
        ),
        (
            format!("{a}.attention.layer_norm_rms_epsilon"),
            Meta::F32(c["rms_norm_eps"].as_f64().unwrap_or(1e-6) as f32),
        ),
    ];
    if moe {
        meta.push((format!("{a}.expert_count"), u(ne)));
        meta.push((format!("{a}.expert_used_count"), u(n("num_experts_per_tok")?)));
        meta.push((format!("{a}.expert_feed_forward_length"), u(mi)));
    }
    // (llama.cpp's converter writes no such key for the releases, which renormalize.)
    if moe && c["norm_topk_prob"].as_bool() != Some(true) {
        meta.push((format!("{a}.expert_weights_norm"), Meta::Bool(false)));
    }
    // The tokenizer: the model vocabulary by id, the added tokens as control tokens.
    let tok: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.join("tokenizer.json"))?)?;
    let mut tokens: Vec<String> = (0..v).map(|i| format!("<unused{i}>")).collect();
    let mut types = vec![5i32; v];
    let mut set = |id: &serde_json::Value, text: &str, ty: i32| -> Result<()> {
        let id = id.as_u64().context("token id")? as usize;
        *tokens.get_mut(id).context("a token id past the vocabulary")? = text.to_string();
        types[id] = ty;
        Ok(())
    };
    for (text, id) in tok["model"]["vocab"].as_object().context("tokenizer vocabulary")? {
        set(id, text, 1)?;
    }
    for t in tok["added_tokens"].as_array().into_iter().flatten() {
        set(&t["id"], t["content"].as_str().unwrap_or_default(), 3)?;
    }
    let eos = tokens.iter().position(|t| t == "<|im_end|>").context("no <|im_end|>")? as u32;
    meta.push(("tokenizer.ggml.model".into(), Meta::Str("gpt2")));
    meta.push(("tokenizer.ggml.pre".into(), Meta::Str("qwen2")));
    meta.push(("tokenizer.ggml.tokens".into(), Meta::Strs(tokens)));
    meta.push(("tokenizer.ggml.token_type".into(), Meta::I32s(types)));
    meta.push(("tokenizer.ggml.merges".into(), Meta::Strs(Vec::new())));
    meta.push(("tokenizer.ggml.eos_token_id".into(), Meta::U32(eos)));
    meta.push(("tokenizer.ggml.add_bos_token".into(), Meta::Bool(false)));
    let meta: Vec<(&str, Meta)> = meta
        .iter_mut()
        .map(|(k, v)| (k.as_str(), std::mem::replace(v, Meta::Bool(false))))
        .collect();
    std::fs::write(path, gguf_bytes_as(&meta, &tensors, kind)).with_context(|| path.display().to_string())
}

/// Writes a tiny random Liquid LFM3 checkpoint (`crate::lfm3`) into the folder `dir`: width 64,
/// a gated short convolution of 3 taps, a full-attention layer (4 heads over 2 key / value heads
/// of 16, each head's output gated), a sliding-attention layer of window 4 and another
/// convolution; SiLU MLPs of 96, sandwich norms, tied embeddings, [`write()`]'s tokenizer.
pub fn write_lfm3(dir: &Path) -> Result<()> {
    std::fs::create_dir_all(dir).with_context(|| dir.display().to_string())?;
    let (h, heads, kv, hd, inter, k) = (64usize, 4usize, 2usize, 16usize, 96usize, 3usize);
    let types = ["conv", "full_attention", "sliding_attention", "conv"];
    let config = json!({
        "architectures": ["Lfm3ForCausalLM"], "model_type": "lfm3", "hidden_size": h,
        "intermediate_size": inter, "num_hidden_layers": types.len(), "num_attention_heads": heads,
        "num_key_value_heads": kv, "head_dim": hd, "vocab_size": VOCAB, "norm_eps": 1e-5,
        "conv_L_cache": k, "conv_bias": false, "sliding_window": 4, "use_sandwich_norm": true,
        "layer_types": types, "max_position_embeddings": 4096, "tie_embedding": true,
        "eos_token_id": SPECIAL_BASE + 2,
        "rope_parameters": {
            "full_attention": {"rope_theta": 1000000.0, "partial_rotary_factor": 0.5},
            "sliding_attention": {"rope_theta": 10000.0},
        },
    });
    std::fs::write(dir.join("config.json"), serde_json::to_vec_pretty(&config)?)?;
    let tok = crate::inkling::tiny::byte_tokenizer(&SPECIAL, SPECIAL_BASE);
    std::fs::write(dir.join("tokenizer.json"), serde_json::to_vec(&tok)?)?;
    let mut t = Tensors::new(31);
    let s = |n: usize| 2.0 / (n as f32).sqrt();
    t.add("model.embed_tokens.weight".into(), &[VOCAB, h], 0.6, 0.0);
    t.add("model.embedding_norm.weight".into(), &[h], 0.4, 1.0);
    for (l, ty) in types.iter().enumerate() {
        let p = format!("model.layers.{l}.");
        let mut mats: Vec<(String, usize, usize)> = vec![
            ("feed_forward.w1".into(), inter, h),
            ("feed_forward.w3".into(), inter, h),
            ("feed_forward.w2".into(), h, inter),
        ];
        if *ty == "conv" {
            mats.push(("conv.in_proj".into(), 3 * h, h));
            mats.push(("conv.out_proj".into(), h, h));
            t.add(format!("{p}conv.conv.weight"), &[h, 1, k], 0.5, 0.0);
        } else {
            mats.extend([
                ("self_attn.q_proj".into(), heads * hd, h),
                ("self_attn.k_proj".into(), kv * hd, h),
                ("self_attn.v_proj".into(), kv * hd, h),
                ("self_attn.o_proj".into(), h, heads * hd),
                ("self_attn.gate_proj".into(), heads, h),
            ]);
            t.add(format!("{p}self_attn.q_norm.weight"), &[hd], 0.4, 1.0);
            t.add(format!("{p}self_attn.k_norm.weight"), &[hd], 0.4, 1.0);
        }
        for (n, o, i) in mats {
            t.add(format!("{p}{n}.weight"), &[o, i], s(i), 0.0);
        }
        for n in ["operator_norm", "ffn_norm", "post_operator_norm", "post_ffn_norm"] {
            t.add(format!("{p}{n}.weight"), &[h], 0.4, 1.0);
        }
    }
    t.write(dir)
}

/// Writes a tiny random Qwen3.5 checkpoint for the LoRA trainer's tests (`crate::lora_train`)
/// into the folder `dir`: width 64, two Gated DeltaNet layers, a gated full-attention layer (4
/// heads over 2 key / value heads of 16, a quarter of each rotated), a third Gated DeltaNet
/// layer; the DeltaNet layers with 4 value heads over 2 key heads of 16 and a convolution of 4;
/// SiLU MLPs of 96, tied embeddings, [`write()`]'s tokenizer.
pub fn write_train(dir: &Path) -> Result<()> {
    std::fs::create_dir_all(dir).with_context(|| dir.display().to_string())?;
    let (h, heads, kv, hd, inter) = (64usize, 4usize, 2usize, 16usize, 96usize);
    let (nk, nv, dk, dv, kc) = (2usize, 4usize, 16usize, 16usize, 4usize);
    let types = ["linear_attention", "linear_attention", "full_attention", "linear_attention"];
    let config = json!({
        "model_type": "qwen3_5_text",
        "hidden_size": h, "intermediate_size": inter, "num_hidden_layers": types.len(),
        "num_attention_heads": heads, "num_key_value_heads": kv, "head_dim": hd, "vocab_size": VOCAB,
        "rms_norm_eps": 1e-6, "layer_types": types, "full_attention_interval": 4, "attn_output_gate": true,
        "linear_conv_kernel_dim": kc, "linear_key_head_dim": dk, "linear_value_head_dim": dv,
        "linear_num_key_heads": nk, "linear_num_value_heads": nv, "tie_word_embeddings": true,
        "eos_token_id": SPECIAL_BASE + 2,
        "rope_parameters": { "rope_type": "default", "rope_theta": 10000000, "partial_rotary_factor": 0.25 },
    });
    std::fs::write(dir.join("config.json"), serde_json::to_vec_pretty(&config)?)?;
    let tok = crate::inkling::tiny::byte_tokenizer(&SPECIAL, SPECIAL_BASE);
    std::fs::write(dir.join("tokenizer.json"), serde_json::to_vec(&tok)?)?;
    let mut t = Tensors::new(13);
    let s = |n: usize| 2.0 / (n as f32).sqrt();
    t.add("model.embed_tokens.weight".into(), &[VOCAB, h], 0.6, 0.0);
    // Zero-centred norms (1 + w), the DeltaNet's gated norm a plain weight.
    t.add("model.norm.weight".into(), &[h], 0.4, 0.0);
    let conv_dim = 2 * nk * dk + nv * dv;
    for (l, ty) in types.iter().enumerate() {
        let p = format!("model.layers.{l}.");
        let mats: Vec<(&str, usize, usize)> = if *ty == "full_attention" {
            vec![
                ("self_attn.q_proj", 2 * heads * hd, h),
                ("self_attn.k_proj", kv * hd, h),
                ("self_attn.v_proj", kv * hd, h),
                ("self_attn.o_proj", h, heads * hd),
            ]
        } else {
            vec![
                ("linear_attn.in_proj_qkv", conv_dim, h),
                ("linear_attn.in_proj_z", nv * dv, h),
                ("linear_attn.in_proj_b", nv, h),
                ("linear_attn.in_proj_a", nv, h),
                ("linear_attn.out_proj", h, nv * dv),
            ]
        };
        for (n, o, i) in mats
            .into_iter()
            .chain([("mlp.gate_proj", inter, h), ("mlp.up_proj", inter, h), ("mlp.down_proj", h, inter)])
        {
            t.add(format!("{p}{n}.weight"), &[o, i], s(i), 0.0);
        }
        if *ty == "full_attention" {
            t.add(format!("{p}self_attn.q_norm.weight"), &[hd], 0.4, 0.0);
            t.add(format!("{p}self_attn.k_norm.weight"), &[hd], 0.4, 0.0);
        } else {
            let g = format!("{p}linear_attn.");
            t.add(format!("{g}conv1d.weight"), &[conv_dim, 1, kc], 1.0, 0.0);
            t.add(format!("{g}A_log"), &[nv], 1.0, 0.0);
            t.add(format!("{g}dt_bias"), &[nv], 1.0, 0.0);
            t.add(format!("{g}norm.weight"), &[dv], 0.4, 1.0);
        }
        for n in ["input_layernorm", "post_attention_layernorm"] {
            t.add(format!("{p}{n}.weight"), &[h], 0.4, 0.0);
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
    write_qwen4_layers(dir, fp8_table, &QWEN4_LAYERS)
}

/// The layers of [`write_qwen4`]'s model.
pub const QWEN4_LAYERS: [&str; 4] = ["linear_attention", "linear_attention", "full_attention", "linear_attention"];

/// [`write_qwen4`] with the layers `types` (`linear_attention` or `full_attention` each; the
/// n-gram embedding is before the second).
pub fn write_qwen4_layers(dir: &Path, fp8_table: bool, types: &[&str]) -> Result<()> {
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

/// Writes a tiny loop adapter for [`write_qwen4_layers`]'s models (`crate::qwen4_loop`) at
/// `path` (`ckpt_best.safetensors`, in f32) and its metadata beside it (`ckpt_best.json`), in the
/// layout of `sliderforthewin/Looped-Qwen4-35B-A3B`'s canonical checkpoint: the layers `core`
/// looped, cross-pass mixers before `mixers`, rank 32, up to 8 passes of which 3 trained, LoRA
/// pairs on the core's first layer with zero `B` (as all of the release's are), and gates large
/// enough for the passes to change the outputs; LoopCD-Hidden's `omega` in the metadata.
pub fn write_qwen4_loop(path: &Path, core: (usize, usize), mixers: &[usize], cd_omega: f64) -> Result<()> {
    let (h, hc, r, slots) = (128usize, 4usize, 32usize, 7usize);
    let w = hc * h;
    let mut t = Tensors::new(29);
    t.f32 = true;
    let s = |n: usize| 2.0 / (n as f32).sqrt();
    let gates = |t: &mut Tensors, names: [&str; 3], bias: f32| {
        t.add(names[0].into(), &[hc, h], 0.6, bias);
        t.add(names[1].into(), &[slots, hc, h], 0.6, 0.0);
        t.add(names[2].into(), &[slots, hc, h], 0.6, 0.0);
    };
    let we = "workspace_entry.";
    t.add(format!("{we}norm_s.weight"), &[hc, h], 0.4, 0.0);
    t.add(format!("{we}norm_a.weight"), &[hc, h], 0.4, 0.0);
    t.add(format!("{we}entry_a"), &[r, 2 * w], s(2 * w), 0.0);
    t.add(format!("{we}entry_b"), &[w, r], s(r), 0.0);
    let n = |a: &str| format!("{we}{a}");
    gates(&mut t, [&n("g_state_base"), &n("g_state_pass"), &n("g_state_rem")], 0.3);
    gates(&mut t, [&n("g_mix_base"), &n("g_mix_pass"), &n("g_mix_rem")], 0.2);
    for &l in mixers {
        let p = format!("cross_pass_mixers.{l}.");
        t.add(format!("{p}norm.weight"), &[hc, h], 0.4, 0.0);
        t.add(format!("{p}mix_a"), &[r, w], s(w), 0.0);
        t.add(format!("{p}mix_b"), &[w, r], s(r), 0.0);
        let n = |a: &str| format!("{p}{a}");
        gates(&mut t, [&n("gamma"), &n("gamma_pass"), &n("gamma_rem")], 0.2);
        gates(&mut t, [&n("delta_kappa"), &n("dkappa_pass"), &n("dkappa_rem")], 0.0);
    }
    let lp = format!("layers.{}.mlp.shared_expert.gate_proj.", core.0);
    t.add(format!("{lp}lora_a"), &[16, h], s(h), 0.0);
    t.add(format!("{lp}lora_b"), &[64, 16], 0.0, 0.0);
    t.add(format!("{lp}pass_delta"), &[slots, 16], 0.1, 0.0);
    t.add(format!("{lp}rem_delta"), &[slots, 16], 0.1, 0.0);
    if let Some(d) = path.parent() {
        std::fs::create_dir_all(d).with_context(|| d.display().to_string())?;
    }
    t.write_as(path)?;
    let meta = json!({
        "format": "looped-qwen4-exp-v1", "version": 1, "step": 0,
        "loop_config": {
            "core_start": core.0, "core_end": core.1, "num_passes": 3, "max_passes": slots + 1, "max_trained_passes": 3,
            "hc_count": hc, "hidden_size": h, "entry_rank": r, "mixer_rank": r, "mixer_layers": mixers,
            "lora_rank": 16, "lora_alpha": 32.0, "per_pass_conditioning": true,
            "s_hat_mode": "rms_match", "mixer_source": "core_exit", "loop_cd_omega": cd_omega, "loop_cd_ref": "first",
            "loop_cd_rms_match": true, "loop_cd_rms_mode": "per_stream", "delta_rms_match": true,
        },
    });
    let mp = path.with_extension("json");
    std::fs::write(&mp, serde_json::to_vec_pretty(&meta)?).with_context(|| mp.display().to_string())
}

#[cfg(test)]
mod tests {
    use crate::config::QwenConfig;
    use crate::model::Quant;
    use crate::qwen::{QwenModel, QwenSession};
    use crate::qwen_mtp::{MtpDecoder, MtpOptions};
    use crate::safetensors::ModelFiles;
    use crate::sampler::{Sampler, argmax};

    #[test]
    fn mlx_qwen35_preserves_norms_and_8bit_linears_beside_a_pt_draft() -> anyhow::Result<()> {
        use crate::model::Weight;
        use crate::qwen::Loader;
        use serde_json::json;
        let dir = crate::testdir::TestDir::new("mlx-qwen35");
        super::write(&dir, false, true)?;
        let cfg = QwenConfig::load(&dir)?;
        let pt = ModelFiles::open(&dir, true)?;
        let mtp_name = "mtp.norm.weight";
        let draft = Loader {
            cfg: &cfg,
            files: &pt,
            quant: Quant::Bf16,
        };
        let delta = pt.f32(mtp_name)?;
        assert_eq!(draft.norm(mtp_name, delta.len())?, delta.iter().map(|v| 1. + v).collect::<Vec<_>>());

        // MLX-VLM already applied the offset, and packed the head at
        // eight bits even though the other weights are four-bit.
        let head = "language_model.lm_head";
        let header = json!({
            "__metadata__": { "format": "mlx" },
            "language_model.model.norm.weight": {"dtype":"BF16","shape":[2],"data_offsets":[0,4]},
            "language_model.lm_head.weight": {"dtype":"U32","shape":[1,16],"data_offsets":[4,68]},
            "language_model.lm_head.scales": {"dtype":"BF16","shape":[1,1],"data_offsets":[68,70]},
            "language_model.lm_head.biases": {"dtype":"BF16","shape":[1,1],"data_offsets":[70,72]},
        });
        let h = serde_json::to_vec(&header)?;
        let mut file = (h.len() as u64).to_le_bytes().to_vec();
        file.extend(h);
        let bf16 = |x| half::bf16::from_f32(x).to_bits().to_le_bytes();
        file.extend(bf16(0.75));
        file.extend(bf16(1.25));
        file.extend(0u8..64);
        file.extend(bf16(0.5));
        file.extend(bf16(-1.));
        let mlx_dir = dir.join("mlx");
        std::fs::create_dir(&mlx_dir)?;
        std::fs::write(mlx_dir.join("model.safetensors"), file)?;
        std::fs::write(
            mlx_dir.join("config.json"),
            json!({
                "model_type":"qwen3_5", "quantization":{"bits":4, "group_size":64, (head):{"bits":8}}
            })
            .to_string(),
        )?;
        let mlx = ModelFiles::open(&mlx_dir, true)?;
        assert_eq!(Loader::precision(&mlx, Quant::Q4), Quant::Bf16);
        // Also exercise a mixed checkpoint's fallback precision.
        let ld = Loader {
            cfg: &cfg,
            files: &mlx,
            quant: Quant::Q4,
        };
        assert_eq!(ld.norm("model.language_model.norm.weight", 2)?, [0.75, 1.25]);
        let layer = ld.lin("lm_head.weight", 1, 64)?;
        let Weight::Bf16(w, _) = &layer.w else {
            panic!("8-bit MLX head was requantized")
        };
        for (i, &v) in w.iter().enumerate() {
            assert_eq!(half::bf16::from_bits(v).to_f32(), i as f32 * 0.5 - 1.);
        }
        Ok(())
    }

    fn load(tag: &str, moe: bool, mtp: bool) -> (&'static QwenModel<'static>, &'static ModelFiles) {
        let dir = crate::testdir::path(&format!("q35-tiny-{tag}"));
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

    /// A Qwen session's KV caches take no room past the configuration's context (the tiny
    /// dense checkpoint's `max_position_embeddings` of 4,096) for a prompt's positions ahead,
    /// and the hybrid checkpoint, which gives none, none.
    #[test]
    fn kv_room_stops_at_the_context_length() {
        let dir = crate::testdir::path("q35-tiny-context");
        super::write_dense(&dir, false).unwrap();
        let files = ModelFiles::open(&dir, true).unwrap();
        let cfg = QwenConfig::load(&dir).unwrap();
        assert_eq!(cfg.context_length, Some(4096));
        {
            let m = QwenModel::load(cfg, &files, Quant::Bf16).unwrap();
            let mut s = m.new_session();
            m.forward(&mut s, &toks(40, 1));
            for c in s.kv.iter_mut().flatten() {
                assert_eq!(c.limit(), 4096);
                c.reserve(5000);
                assert_eq!(c.room(), 4096);
            }
        }
        drop(files);
        std::fs::remove_dir_all(&dir).unwrap();
        let (m, _) = load("context-hybrid", false, false);
        assert_eq!(m.cfg.context_length, None);
        let s = m.new_session();
        assert!(s.kv.iter().flatten().all(|c| c.limit() == usize::MAX));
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

    /// A session started over in its own buffers ([`QwenModel::renew_session`]) and a decoder
    /// started over ([`MtpDecoder::start_over`]) give a new one's logits, bit for bit, after
    /// passes, steps, a checkpoint, a way back to it and a rewind: the dense and the MoE
    /// Qwen3.5 (Gated DeltaNet states) and Qwen4 (the n-gram conv state, the indexer's keys).
    #[test]
    fn a_session_started_over_is_a_new_one() {
        let q4 = {
            let dir = crate::testdir::path("q35-tiny-renew-q4");
            super::write_qwen4(&dir, false).unwrap();
            let files: &'static ModelFiles = Box::leak(Box::new(ModelFiles::open(&dir, true).unwrap()));
            let cfg = QwenConfig::load(&dir).unwrap();
            &*Box::leak(Box::new(QwenModel::load(cfg, files, Quant::Bf16).unwrap()))
        };
        for (name, m) in [
            ("dense", load("renew-d", false, false).0),
            ("moe", load("renew-m", true, false).0),
            ("qwen4", q4),
        ] {
            let (a, b) = (toks(40, 1), toks(23, 2));
            let want = {
                let mut f = m.new_session();
                m.forward(&mut f, &b[..9]);
                let l = m.forward(&mut f, &b[9..]);
                let mut all = vec![l.clone()];
                all.extend(steps(m, &mut f, argmax(&l), 5));
                all
            };
            let mut s = m.new_session();
            for round in 0..3 {
                m.forward(&mut s, &a[..20]);
                s.checkpoint(2);
                let l = m.forward(&mut s, &a[20..]);
                steps(m, &mut s, argmax(&l), 7 + round);
                if round == 1 {
                    s.cut_to(20).unwrap();
                    m.forward(&mut s, &b);
                }
                m.renew_session(&mut s);
                assert_eq!(s.pos, 0, "{name}");
                assert!(s.checkpoint_positions().is_empty(), "{name}");
                m.forward(&mut s, &b[..9]);
                let l = m.forward(&mut s, &b[9..]);
                let mut got = vec![l.clone()];
                got.extend(steps(m, &mut s, argmax(&l), 5));
                for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                    assert_eq!(bits(g), bits(w), "{name}, round {round}: step {i} after starting over");
                }
                m.renew_session(&mut s);
            }
        }
        // The decoder: its reply after starting over is a new decoder's.
        let (m, files) = load("renew-mtp", false, true);
        let mtp = Box::leak(Box::new(m.load_mtp(files).unwrap()));
        let opts = MtpOptions {
            draft_tokens: 3,
            stop: Vec::new(),
            ..MtpOptions::default()
        };
        let reply = |d: &mut MtpDecoder, l: &[f32], n: usize| {
            let mut g = Sampler::new(0.0, 0, 1.0, 1);
            let mut out = vec![argmax(l)];
            d.push(out[0]);
            while out.len() < n {
                out.extend(d.step(&mut g, n - out.len()));
            }
            out
        };
        let (a, b) = (toks(40, 4), toks(17, 5));
        let mut f = MtpDecoder::new(m, mtp, opts.clone());
        let want = f.prefill(&b, 512);
        let want_reply = reply(&mut f, &want, 16);
        let mut d = MtpDecoder::new(m, mtp, opts);
        d.prefill(&a[..20], 512);
        d.checkpoint(2);
        let l = d.prefill(&a[20..], 512);
        reply(&mut d, &l, 30);
        d.start_over();
        assert!(!d.has_checkpoint(20));
        let got = d.prefill(&b, 512);
        assert_eq!(bits(&got), bits(&want), "the decoder started over");
        assert_eq!(reply(&mut d, &got, 16), want_reply, "the decoder started over");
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

    /// A reply decoded with plain steps on a DSpark decoder over a session with recurrent
    /// layers ([`DsparkDecoder::plain_turn_checkpointed`]: what a request does beside others on
    /// the server, from its prompt or between two rounds) gives the plain tokens, and so does
    /// the next turn, which drafts again: the next prompt goes back to the checkpoint of the
    /// plain turn's start and runs its tokens again, so the draft's context is the one of a
    /// decoder that read the reply as a prompt (the same draft logits, bit for bit) and the
    /// session is where plain decoding is. Dense and MoE.
    ///
    /// [`DsparkDecoder::plain_turn_checkpointed`]: crate::dspark::DsparkDecoder::plain_turn_checkpointed
    #[test]
    fn dspark_plain_turns_keep_the_plain_tokens() {
        use crate::dspark::{Dspark, DsparkDecoder, DsparkOptions};
        use crate::generate::{self, Flow, Start, TextLm};
        const N: usize = 12;
        let greedy = || Sampler::new(0.0, 0, 1.0, 1);
        let (a, b) = (toks(40, 4), toks(17, 5));
        for (name, moe) in [("dense", false), ("moe", true)] {
            let (m, _) = load(&format!("dplain-{name}"), moe, false);
            let dir = crate::testdir::path(&format!("q35-tiny-dplain-{name}-draft"));
            super::write_draft(&dir, 11).unwrap();
            let df: &'static ModelFiles = Box::leak(Box::new(ModelFiles::open(&dir, true).unwrap()));
            let draft = Dspark::load(&dir, df, m.cfg.hidden_size, m.cfg.vocab_size, Quant::Bf16).unwrap();
            std::fs::remove_dir_all(&dir).ok();
            let opts = || DsparkOptions {
                draft_tokens: 3,
                cost_aware: false,
                fast_verify: false,
                device: Some(false),
                ..Default::default()
            };
            let last = |hs: &[f32]| TextLm::logits(m, &hs[hs.len() - m.cfg.hidden_size..], 1);
            // Plain decoding, two turns.
            let mut s = m.new_session();
            assert!(s.checkpointable(), "{name}: no recurrent layers");
            let lg = last(&generate::prefill(m, &mut s, &a, 512, &[]));
            let want1 = generate::decode(m, &mut s, lg, &mut greedy(), &[], N, &mut |_| Flow::Continue).tokens;
            let lg = last(&generate::prefill(m, &mut s, &b, 512, &[]));
            let pos2 = s.pos;
            let want2 = generate::decode(m, &mut s, lg, &mut greedy(), &[], N, &mut |_| Flow::Continue).tokens;
            for rounds_first in [false, true] {
                let what = format!("{name}, rounds first {rounds_first}");
                let mut d = DsparkDecoder::new(m, &draft, opts());
                let lg = d.prefill(&a, 512);
                let (got, at, fed) = if rounds_first {
                    // Two rounds, then the others arrive.
                    let asked = std::cell::Cell::new(0);
                    let (r, yielded) = generate::decode_rounds_until(&mut d, &lg, &mut greedy(), &[], N, &mut |_| Flow::Continue, &|| {
                        asked.set(asked.get() + 1);
                        asked.get() > 2
                    });
                    assert!(yielded && r.tokens.len() < N, "{what}: {} tokens in two rounds", r.tokens.len());
                    let (n, run) = (r.tokens.len(), *r.tokens.last().unwrap());
                    let at = d.plain_turn_checkpointed(3);
                    let rest = generate::decode_from(m, &mut d.sess, r.tokens, Start::Run(run), &mut greedy(), &[], N, &mut |_| {
                        Flow::Continue
                    });
                    let fed = rest.tokens[n - 1..][..d.sess.pos - at].to_vec();
                    (rest.tokens, at, fed)
                } else {
                    let at = d.plain_turn_checkpointed(3);
                    let r = generate::decode(m, &mut d.sess, lg, &mut greedy(), &[], N, &mut |_| Flow::Continue);
                    let fed = r.tokens[..d.sess.pos - at].to_vec();
                    (r.tokens, at, fed)
                };
                assert!(d.has_checkpoint(at), "{what}: no checkpoint of the plain turn's start");
                d.end_plain_turn(at, &fed);
                assert_eq!(got, want1, "{what}: the plain turn");
                // No checkpoint over the plain tokens, which the draft has not seen.
                let pos = d.sess.pos;
                d.checkpoint(3);
                assert!(!d.has_checkpoint(pos), "{what}");
                let lg = d.prefill(&b, 512);
                assert_eq!(d.sess.pos, pos2, "{what}: the position after the second prompt");
                // A decoder that ran the same passes with the reply as a prompt.
                let mut f = DsparkDecoder::new(m, &draft, opts());
                if rounds_first {
                    let lg = f.prefill(&a, 512);
                    let asked = std::cell::Cell::new(0);
                    generate::decode_rounds_until(&mut f, &lg, &mut greedy(), &[], N, &mut |_| Flow::Continue, &|| {
                        asked.set(asked.get() + 1);
                        asked.get() > 2
                    });
                    assert_eq!(f.sess.pos, at, "{what}");
                } else {
                    f.prefill(&a, 512);
                }
                let again: Vec<u32> = fed.iter().chain(&b).copied().collect();
                assert_eq!(
                    bits(&lg),
                    bits(&f.prefill(&again, 512)),
                    "{what}: the logits after the second prompt"
                );
                let drafts = |d: &mut DsparkDecoder<QwenModel>| {
                    let dr = d.draft();
                    let (lg, toks) = dr.draft_logits(m, d.draft_session_mut(), 7, 3);
                    (bits(&lg), toks)
                };
                assert!(drafts(&mut d) == drafts(&mut f), "{what}: the drafts after the plain turn");
                let before = d.stats.drafted;
                let got = generate::decode_rounds(&mut d, &lg, &mut greedy(), &[], N, &mut |_| Flow::Continue).tokens;
                assert!(d.stats.drafted > before, "{what}: no drafts after the plain turn");
                assert_eq!(got, want2, "{what}: the turn after it");
            }
        }
    }

    /// A reply decoded with plain steps on an MTP decoder ([`MtpDecoder::plain_turn`]: what a
    /// request does beside others on the server, from its prompt or between two rounds) gives
    /// the plain tokens, and so does the next turn: with the layer again where the session
    /// goes back to the plain turn's start (a checkpoint of it, Qwen3.5's and Qwen4-Exp's: the
    /// turn's tokens run again for the layer's rows), with plain steps where it cannot (no
    /// checkpoint allowed).
    #[test]
    fn mtp_plain_turns_keep_the_plain_tokens() {
        use crate::generate::{self, Flow, Start, TextLm};
        let q4 = {
            let dir = crate::testdir::path("q4-tiny-plain");
            super::write_qwen4(&dir, false).unwrap();
            let files: &'static ModelFiles = Box::leak(Box::new(ModelFiles::open(&dir, true).unwrap()));
            let m: &'static QwenModel<'static> = Box::leak(Box::new(
                QwenModel::load(QwenConfig::load(&dir).unwrap(), files, Quant::Bf16).unwrap(),
            ));
            (m, files)
        };
        let models = [
            ("dense", load("plain-d", false, true)),
            ("moe", load("plain-m", true, true)),
            ("qwen4", q4),
        ];
        const N: usize = 12;
        let greedy = || Sampler::new(0.0, 0, 1.0, 1);
        let (a, b) = (toks(40, 4), toks(17, 5));
        for (name, (m, files)) in models {
            let mtp = Box::leak(Box::new(m.load_mtp(files).unwrap()));
            let last = |hs: &[f32]| TextLm::logits(m, &hs[hs.len() - m.cfg.hidden_size..], 1);
            // Plain decoding, two turns.
            let mut s = m.new_session();
            let lg = last(&generate::prefill(m, &mut s, &a, 512, &[]));
            let want1 = generate::decode(m, &mut s, lg, &mut greedy(), &[], N, &mut |_| Flow::Continue).tokens;
            let lg = last(&generate::prefill(m, &mut s, &b, 512, &[]));
            let pos2 = s.pos;
            let want2 = generate::decode(m, &mut s, lg, &mut greedy(), &[], N, &mut |_| Flow::Continue).tokens;
            for (rounds_first, cps) in [(false, 3), (true, 3), (false, 0), (true, 0), (true, 1)] {
                let what = format!("{name}, rounds first {rounds_first}, {cps} checkpoints");
                let opts = MtpOptions {
                    draft_tokens: 3,
                    stop: Vec::new(),
                    ..MtpOptions::default()
                };
                let mut d = MtpDecoder::new(m, mtp, opts.clone());
                let lg = d.prefill(&a, 512);
                let (got, fed) = if rounds_first {
                    // Two rounds, then the others arrive.
                    let asked = std::cell::Cell::new(0);
                    let (r, yielded) = generate::decode_rounds_until(&mut d, &lg, &mut greedy(), &[], N, &mut |_| Flow::Continue, &|| {
                        asked.set(asked.get() + 1);
                        asked.get() > 2
                    });
                    assert!(yielded && r.tokens.len() < N, "{what}: {} tokens in two rounds", r.tokens.len());
                    let (n, run) = (r.tokens.len(), *r.tokens.last().unwrap());
                    let at = d.plain_turn(cps);
                    let rest = generate::decode_from(m, &mut d.sess, r.tokens, Start::Run(run), &mut greedy(), &[], N, &mut |_| {
                        Flow::Continue
                    });
                    let fed = rest.tokens[n - 1..][..d.sess.pos - at].to_vec();
                    d.end_plain_turn(at, &fed);
                    (rest.tokens, fed)
                } else {
                    let at = d.plain_turn(cps);
                    let r = generate::decode(m, &mut d.sess, lg, &mut greedy(), &[], N, &mut |_| Flow::Continue);
                    let fed = r.tokens[..d.sess.pos - at].to_vec();
                    d.end_plain_turn(at, &fed);
                    (r.tokens, fed)
                };
                assert_eq!(got, want1, "{what}: the plain turn");
                assert_eq!(d.drafting(), cps > 0, "{what}");
                // No checkpoint over the plain tokens, which the layer has not seen.
                let pos = d.sess.pos;
                d.checkpoint(3);
                assert!(!d.has_checkpoint(pos), "{what}");
                let lg = d.prefill(&b, 512);
                assert_eq!(d.sess.pos, pos2, "{what}: the position after the second prompt");
                if d.drafting() && !rounds_first {
                    // The session went back to the reply's start and read it as a prompt.
                    let mut f = MtpDecoder::new(m, mtp, opts);
                    f.prefill(&a, 512);
                    let again: Vec<u32> = fed.iter().chain(&b).copied().collect();
                    assert_eq!(
                        bits(&lg),
                        bits(&f.prefill(&again, 512)),
                        "{what}: the logits after the second prompt"
                    );
                }
                let got = if d.drafting() {
                    let before = d.stats.drafted;
                    let r = generate::decode_mtp(&mut d, &lg, &mut greedy(), &[], N, &mut |_| Flow::Continue).tokens;
                    assert!(d.stats.drafted > before, "{what}: no drafts after the plain turn");
                    r
                } else {
                    let at = d.plain_turn(3);
                    assert_eq!(at, d.sess.pos);
                    generate::decode(m, &mut d.sess, lg, &mut greedy(), &[], N, &mut |_| Flow::Continue).tokens
                };
                assert_eq!(got, want2, "{what}: the turn after it");
            }
        }
    }

    /// A prompt read without the MTP layer's rows ([`MtpDecoder::prefill_plain`]: what a
    /// request does beside others on the server), in two parts after a head read with them,
    /// and a plain turn after it: the prompt's hidden states wait, the session takes a
    /// checkpoint of the prompt's end as any, the next prefill goes back there (not to the
    /// head: the main model keeps the prompt) and runs the turn's tokens again, the layer runs
    /// the prompt's rows as its passes would have, and the decoder then drafts as one that read
    /// them with the rows: the logits after each part and after the next prompt, the plain
    /// turn's tokens, the rounds' drafts and acceptances and their tokens, bit for bit. Qwen3.5
    /// dense and MoE (Gated DeltaNet checkpoints) and Qwen4-Exp.
    #[test]
    fn mtp_prompt_read_plainly_gets_its_rows_later() {
        use crate::generate::{self, Flow};
        let q4 = {
            let dir = crate::testdir::path("q4-tiny-plain-prompt");
            super::write_qwen4(&dir, false).unwrap();
            let files: &'static ModelFiles = Box::leak(Box::new(ModelFiles::open(&dir, true).unwrap()));
            let m: &'static QwenModel<'static> = Box::leak(Box::new(
                QwenModel::load(QwenConfig::load(&dir).unwrap(), files, Quant::Bf16).unwrap(),
            ));
            (m, files)
        };
        let models = [
            ("dense", load("plain-prompt-d", false, true)),
            ("moe", load("plain-prompt-m", true, true)),
            ("qwen4", q4),
        ];
        const N: usize = 12;
        let greedy = || Sampler::new(0.0, 0, 1.0, 1);
        let (head, p1, p2, b) = (toks(9, 4), toks(11, 6), toks(1, 8), toks(7, 5));
        for (name, (m, files)) in models {
            let mtp = Box::leak(Box::new(m.load_mtp(files).unwrap()));
            let opts = MtpOptions {
                draft_tokens: 3,
                stop: Vec::new(),
                ..MtpOptions::default()
            };
            let run = |plain: bool| {
                let mut d = MtpDecoder::new(m, mtp, opts.clone());
                d.prefill(&head, 512);
                d.checkpoint(3);
                let (mut logits, mut lg) = (Vec::new(), Vec::new());
                for p in [&p1, &p2] {
                    // (Passes of 4: the prompt in several.)
                    lg = if plain {
                        d.prefill_plain(p, 4).expect("the layer drafts")
                    } else {
                        d.prefill(p, 4)
                    };
                    assert!(d.sees_all(), "{name}");
                    logits.push(bits(&lg));
                }
                // (A prompt checkpoint over the plain prompt, the next prompt's way back.)
                d.checkpoint(4);
                let end = d.sess.pos;
                assert!(d.has_checkpoint(end), "{name}");
                let at = d.plain_turn(4);
                assert_eq!(at, end, "{name}");
                assert!(d.drafting(), "{name}");
                let first = generate::decode(m, &mut d.sess, lg, &mut greedy(), &[], N, &mut |_| Flow::Continue);
                let fed = d.sess.pos - at;
                d.end_plain_turn(at, &first.tokens[..fed]);
                let lg = d.prefill(&b, 512);
                assert!(d.sees_all() && d.has_checkpoint(end), "{name}");
                assert_eq!(d.reachable(end), end, "{name}");
                logits.push(bits(&lg));
                let before = d.stats.drafted;
                let next = generate::decode_mtp(&mut d, &lg, &mut greedy(), &[], N, &mut |_| Flow::Continue).tokens;
                assert!(d.stats.drafted > before, "{name}: no drafts after the plain prompt");
                (logits, first.tokens, next, d.stats.drafted, d.stats.accepted, d.sess.pos)
            };
            let (with, without) = (run(false), run(true));
            assert_eq!(without, with, "{name}");
        }
    }

    /// Sampled MTP decoding gives the tokens plain decoding samples with the same seed, whatever
    /// the rounds drafted (fixed lengths, lengths that grow and shrink, cost-aware ones that
    /// follow measured times; prompt lookup in the rounds): every token takes the one draw of
    /// the generator that plain decoding takes there, and the drafts' uniforms are peeked.
    /// Qwen3.5 dense and MoE (Gated DeltaNet rewinds) and Qwen4-Exp.
    #[test]
    fn sampled_mtp_matches_plain_decoding() {
        use crate::generate::{self, Flow, TextLm};
        let q4 = {
            let dir = crate::testdir::path("q4-tiny-seeded");
            super::write_qwen4(&dir, false).unwrap();
            let files: &'static ModelFiles = Box::leak(Box::new(ModelFiles::open(&dir, true).unwrap()));
            let m: &'static QwenModel<'static> = Box::leak(Box::new(
                QwenModel::load(QwenConfig::load(&dir).unwrap(), files, Quant::Bf16).unwrap(),
            ));
            (m, files)
        };
        let models = [
            ("dense", load("seeded-d", false, true)),
            ("moe", load("seeded-m", true, true)),
            ("qwen4", q4),
        ];
        let samplers: [&dyn Fn(u64) -> Sampler; 3] = [
            &|seed| Sampler::new(0.6, 0, 1.0, seed),
            &|seed| Sampler::new(1.0, 12, 0.9, seed),
            &|seed| Sampler::new(0.6, 0, 1.0, seed).with_repetition_penalty(1.1),
        ];
        // (A prompt that repeats itself, so that prompt lookup drafts too.)
        let prompt: Vec<u32> = toks(12, 3).into_iter().cycle().take(40).collect();
        const N: usize = 32;
        for (mi, (name, (m, files))) in models.into_iter().enumerate() {
            let mtp = Box::leak(Box::new(m.load_mtp(files).unwrap()));
            let mut drafted = 0;
            // (Every sampler on the dense model, the cut one on the others: debug builds are slow.)
            for (i, sampler) in samplers.iter().enumerate().filter(|s| mi == 0 || s.0 == 1) {
                for seed in [1u64, 2] {
                    let want = {
                        let mut s = m.new_session();
                        let hs = generate::prefill(m, &mut s, &prompt, 512, &[]);
                        let lg = TextLm::logits(m, &hs[hs.len() - m.cfg.hidden_size..], 1);
                        generate::decode(m, &mut s, lg, &mut sampler(seed), &[], N, &mut |_| Flow::Continue).tokens
                    };
                    // (draft tokens, adaptive, cost-aware, prompt lookup)
                    for (k, adaptive, cost_aware, lookup) in [
                        (1, false, false, false),
                        (3, false, false, false),
                        (3, true, false, true),
                        (3, false, true, false),
                        (3, false, true, true),
                    ] {
                        let mut d = MtpDecoder::new(
                            m,
                            mtp,
                            MtpOptions {
                                draft_tokens: k,
                                adaptive,
                                cost_aware,
                                stop: Vec::new(),
                                ..MtpOptions::default()
                            },
                        );
                        if lookup {
                            d.lookup = Some(crate::lookup::Lookup::new(Default::default()));
                        }
                        let lg = d.prefill(&prompt, 512);
                        let got = generate::decode_mtp(&mut d, &lg, &mut sampler(seed), &[], N, &mut |_| Flow::Continue).tokens;
                        assert_eq!(
                            got, want,
                            "{name}, sampler {i}, seed {seed}, k {k}, adaptive {adaptive}, cost-aware {cost_aware}, lookup {lookup}"
                        );
                        if !cost_aware {
                            drafted += d.stats.drafted;
                        }
                    }
                }
            }
            assert!(drafted > 0, "{name}: no drafts verified");
        }
    }

    #[test]
    fn qwen4_stream_predictions_keep_the_exact_route() {
        let _host = crate::gpu::cpu_scope(true);
        let dir = crate::testdir::path("qwen4-stream-predictions");
        super::write_qwen4(&dir, false).unwrap();
        let files = ModelFiles::open(&dir, false).unwrap();
        let cfg = QwenConfig::load(&dir).unwrap();
        let mut model = QwenModel::load(cfg.clone(), &files, Quant::Bf16).unwrap();
        let reference = QwenModel::load(cfg, &files, Quant::Bf16).unwrap();
        let opts = crate::stream::StreamOptions {
            predict_experts: true,
            part_cache_bytes: Some(0),
            ..Default::default()
        };
        let stream = crate::stream::attach_qwen(&mut model, None, &[&files], 0, opts).unwrap();
        let (mut a, mut b) = (model.new_session(), reference.new_session());
        let ids = toks(16, 11);
        assert_eq!(model.forward(&mut a, &ids[..5]), reference.forward(&mut b, &ids[..5]));
        for token in ids[5..].chunks(1) {
            assert_eq!(model.forward(&mut a, token), reference.forward(&mut b, token));
        }
        assert!(stream.stats().parts > 0);
        drop((model, reference, stream));
        drop(files);
        std::fs::remove_dir_all(dir).ok();
    }

    #[test]
    fn qwen4_streamed_rows_share_layer_reads_and_match_solo_steps() {
        let _host = crate::gpu::cpu_scope(true);
        let dir = crate::testdir::path("qwen4-stream-rows");
        super::write_qwen4(&dir, false).unwrap();
        let files = ModelFiles::open(&dir, false).unwrap();
        let cfg = QwenConfig::load(&dir).unwrap();
        let reference = QwenModel::load(cfg.clone(), &files, Quant::Bf16).unwrap();
        let mut m = QwenModel::load(cfg, &files, Quant::Bf16).unwrap();
        let opts = crate::stream::StreamOptions {
            resident_bytes: Some(0),
            prefetch_bytes: 0,
            part_cache_bytes: Some(0),
            ..Default::default()
        };
        let reader = crate::stream::attach_qwen(&mut m, None, &[&files], 0, opts).unwrap();
        // Different n-gram histories and attention budgets. The sixteenth
        // row forces a second group, each holding the head just once.
        let mut solo: Vec<_> = [1, 5, 8, 17, 32, 43, 59, 72, 3, 16, 20, 25, 6, 7, 40, 42]
            .into_iter()
            .enumerate()
            .map(|(i, len)| {
                let mut session = reference.new_session();
                reference.forward(&mut session, &toks(len, i as u32 + 5));
                session
            })
            .collect();
        let mut batch = solo.clone();
        let units = reader.plan().units.iter().filter(|u| !u.2).count() as u64;
        assert!(units > 0);
        let before = reader.stats();
        let prompt = toks(9, 21);
        assert_eq!(m.forward(&mut batch[0], &prompt), reference.forward(&mut solo[0], &prompt));
        assert_eq!((reader.stats() - before).units, units);
        for (step, n) in [1usize, 2, 5, 7, 8, 15, 16, 4].into_iter().enumerate() {
            let ids = toks(n, step as u32 + 13);
            let mut sessions: Vec<_> = batch[..n].iter_mut().collect();
            let before = reader.stats();
            let got = m.forward_batch(&mut sessions, &ids);
            let delta = reader.stats() - before;
            assert_eq!(delta.units, units * n.div_ceil(15) as u64);
            assert!(delta.parts > 0, "missing routed expert reads");
            for (i, &token) in ids.iter().enumerate() {
                let want = reference.forward(&mut solo[i], &[token]);
                assert_eq!(got[i], want, "row {i} of {n}");
                assert_eq!(m.mtp_hidden(&batch[i], &[]), reference.mtp_hidden(&solo[i], &[]));
                assert_eq!(batch[i].pos, solo[i].pos);
            }
            solo.rotate_left(1);
            batch.rotate_left(1);
        }
        drop((m, reference, reader));
        drop(files);
        std::fs::remove_dir_all(dir).ok();
    }

    /// The release layout of Qwen4 (`super::write_qwen4`: `qwen4_moe`, `model.language_model.`,
    /// the n-gram table in row shards with int64 hash constants, the fused QSA projection, MTP
    /// with `fc_embedding` / `fc_hidden`) loads as Qwen4-Exp. A prompt past the QSA budget (so
    /// that later tokens attend sparsely) and across an EOS (which resets the n-grams) gives the
    /// same last logits in one pass and in three; MTP speculative decoding from the checkpoint's
    /// own MTP layer gives the plain greedy tokens.
    #[test]
    fn qwen4_release_layout_runs() {
        let dir = crate::testdir::path("q4-tiny-model");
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

    /// An adapter on the n-gram embedding's projections (`layers.N.ple.key_proj` /
    /// `value_proj`, which AtomicChat's Qwen4 abliteration adapter edits) attaches to them and
    /// changes the logits.
    #[test]
    fn qwen4_ple_lora() {
        let dir = crate::testdir::path("q4-tiny-ple-lora");
        super::write_qwen4(&dir, false).unwrap();
        let files: &'static ModelFiles = Box::leak(Box::new(ModelFiles::open(&dir, true).unwrap()));
        let cfg = QwenConfig::load(&dir).unwrap();
        let h = cfg.hidden_size;
        let mut m = QwenModel::load(cfg, files, Quant::Bf16).unwrap();
        let (layer, e) = {
            let p = m.exp.as_ref().unwrap().ple.as_ref().unwrap();
            (p.layer, p.e)
        };
        let a = toks(24, 5);
        let base = m.forward(&mut m.new_session(), &a);
        let ad_dir = dir.join("adapter");
        let module = crate::lora::PeftModule {
            key: format!("base_model.model.model.layers.{layer}.ple.value_proj"),
            a: (0..e).map(|i| ((i % 7) as f32 - 3.0) * 0.05).collect(),
            b: (0..h).map(|i| ((i % 5) as f32 - 2.0) * 0.3).collect(),
        };
        let config = serde_json::json!({"r": 1, "lora_alpha": 1, "target_modules": ["value_proj"]});
        crate::lora::write_peft(&ad_dir, &config, 1, &[module]).unwrap();
        let mut ad = crate::lora::LoraAdapter::load(&ad_dir).unwrap();
        ad.set_strength(1.0);
        assert_eq!(m.attach_lora(&mut ad).unwrap(), 1);
        let adapted = m.forward(&mut m.new_session(), &a);
        let diff = base.iter().zip(&adapted).fold(0f32, |x, (p, q)| x.max((p - q).abs()));
        assert!(diff > 1e-3, "the adapter changed nothing ({diff})");
        std::fs::remove_dir_all(&dir).ok();
    }

    /// A model's own int8 planes for the CPU's decode kernels ([`QwenModel::act_planes`]) on
    /// int8 matrices: passes of 7 tokens have the one-token steps' bits whatever the planes,
    /// and the steps with three planes are nearer the float pass (the prompt in one pass on
    /// the f32 kernels) than those with one. (A random tiny model routes at near ties, so no
    /// bound on the distance itself: `examples/planes_check` measures it.)
    #[test]
    fn qwen4_decode_planes_cpu() {
        let dir = crate::testdir::path("q4-tiny-planes");
        super::write_qwen4(&dir, false).unwrap();
        let files: &'static ModelFiles = Box::leak(Box::new(ModelFiles::open(&dir, true).unwrap()));
        let mut m = QwenModel::load(QwenConfig::load(&dir).unwrap(), files, Quant::Q8).unwrap();
        // What a routed Qwen4 model loads with: three planes (two for the head), and the prompt
        // GEMM of the routed models.
        if std::env::var_os("OXINFER_QWEN_ACT_PLANES").is_none() {
            let p = crate::qwen::ROUTED_DECODE_PLANES;
            assert!(m.act_planes == Some((crate::quant::ActPlanes::all(p), p.min(crate::qwen::HEAD_PLANES))));
        }
        assert_eq!(m.prompt_gemm, Some(crate::kernels::routed_prompt_gemm()));
        let (v, prompt) = (m.cfg.vocab_size, toks(42, 9));
        let run = |m: &QwenModel, chunk: usize| -> Vec<f32> {
            let mut s = m.new_session();
            prompt
                .chunks(chunk)
                .flat_map(|c| {
                    let hs = m.forward_impl(&mut s, c, &[], false, false);
                    m.logits(&hs, c.len())
                })
                .collect()
        };
        let float = run(&m, prompt.len());
        let far = |x: &[f32]| {
            x.chunks(v).zip(float.chunks(v)).fold(0f32, |w, (x, y)| {
                let scale = y.iter().fold(0f32, |w, v| w.max(v.abs()));
                w.max(x.iter().zip(y).fold(0f32, |w, (p, q)| w.max((p - q).abs())) / scale)
            })
        };
        let mut dist = Vec::new();
        for planes in [1usize, 2, 3] {
            m.act_planes = Some((crate::quant::ActPlanes::all(planes), planes.min(crate::qwen::HEAD_PLANES)));
            let one = run(&m, 1);
            assert_eq!(bits(&run(&m, 7)), bits(&one), "passes of 7 with {planes} planes");
            dist.push(far(&one));
        }
        eprintln!(
            "[Qwen4 on the CPU, int8 matrices: decode steps with 1 / 2 / 3 activation planes are {:.1e} / {:.1e} / {:.1e} of the logits' scale from the float pass]",
            dist[0], dist[1], dist[2]
        );
        assert!(
            dist[2] < dist[0],
            "three planes ({:.1e}) no nearer than one ({:.1e})",
            dist[2],
            dist[0]
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    /// The n-gram table as FP8 rows with one scale (Qwen/Qwen4-35B-A3B-FP8's layout) gives the
    /// logits of the same table in bf16, bit for bit, over a prompt that reads many of its rows.
    #[test]
    fn qwen4_fp8_ngram_table() {
        let run = |fp8: bool| {
            let dir = crate::testdir::path(&format!("q4-tiny-fp8{fp8}"));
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
        let dir = crate::testdir::path("q4-tiny-engine");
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

    /// Six layers (Gated DeltaNet, Gated DeltaNet, QSA, Gated DeltaNet, QSA, Gated DeltaNet) for
    /// the loop tests: a core of `LOOP_CORE` with both kinds of layer and a coda after it.
    const LOOP_LAYERS: [&str; 6] = [
        "linear_attention",
        "linear_attention",
        "full_attention",
        "linear_attention",
        "full_attention",
        "linear_attention",
    ];
    const LOOP_CORE: (usize, usize) = (2, 5);
    const LOOP_MIXERS: [usize; 2] = [2, 4];

    /// The tiny Qwen4 of [`LOOP_LAYERS`] and its loop adapter (`super::write_qwen4_loop`).
    fn loop_model(tag: &str) -> (&'static ModelFiles, std::path::PathBuf, std::path::PathBuf) {
        let dir = crate::testdir::path(&format!("q4-tiny-loop-{tag}"));
        super::write_qwen4_layers(&dir, false, &LOOP_LAYERS).unwrap();
        let ck = dir.join("loop").join(crate::qwen4_loop::CKPT);
        super::write_qwen4_loop(&ck, LOOP_CORE, &LOOP_MIXERS, 0.0).unwrap();
        let files: &'static ModelFiles = Box::leak(Box::new(ModelFiles::open(&dir, true).unwrap()));
        (files, dir, ck)
    }

    fn looped(
        dir: &std::path::Path,
        files: &'static ModelFiles,
        ck: &std::path::Path,
        depth: usize,
        omega: f32,
    ) -> &'static QwenModel<'static> {
        let mut m = QwenModel::load(QwenConfig::load(dir).unwrap(), files, Quant::Bf16).unwrap();
        let o = crate::qwen4_loop::LoopOptions {
            depth: Some(depth),
            cd_omega: Some(omega),
        };
        m.attach_loop(ck, &o).unwrap();
        Box::leak(Box::new(m))
    }

    /// The trainer's loop (`loop_math.py` and `LoopedQwen4Exp.forward_from_anchor` of
    /// `jasontitus/loopedqwen-next`) written out plainly over the raw checkpoint, on the base
    /// model `m`: every pass in a session of its own (the trainer runs each pass over the whole
    /// sequence; here each over the same chunks), its layers run one by one, the gates summed per
    /// pass from the base, pass and remaining-pass tables, the entry, mixers and LoopCD-Hidden in
    /// f64. The logits of the last token of each of `chunks`.
    fn loop_reference(m: &QwenModel, ck: &std::path::Path, depth: usize, omega: f64, chunks: &[Vec<u32>]) -> Vec<Vec<f32>> {
        let ex = m.exp.as_deref().unwrap();
        let f = ModelFiles::open_file(ck, true).unwrap();
        let g = |n: &str| -> Vec<f64> { f.f32(n).unwrap().into_iter().map(f64::from).collect() };
        let meta: serde_json::Value = serde_json::from_slice(&std::fs::read(ck.with_extension("json")).unwrap()).unwrap();
        let lc = &meta["loop_config"];
        let u = |k: &str| lc[k].as_u64().unwrap() as usize;
        let (cs, ce) = (u("core_start"), u("core_end"));
        let mixers: Vec<usize> = lc["mixer_layers"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as usize)
            .collect();
        let (h, hc) = (m.cfg.hidden_size, m.cfg.hc_count);
        let w = hc * h;
        let rank = f.info("workspace_entry.entry_a").unwrap().shape[0];
        // `clamp_pass_slot`: 7 slots, capped at max_trained_passes - 2.
        let cap = (u("max_trained_passes") - 2).min(u("max_passes") - 2);
        let gate = |pfx: &str, base: &str, pass: &str, rem: &str, p: usize| -> Vec<f64> {
            let (pe, re) = ((p - 1).min(cap), (depth - 1 - p).min(cap));
            let (b, ps, rs) = (g(&format!("{pfx}{base}")), g(&format!("{pfx}{pass}")), g(&format!("{pfx}{rem}")));
            (0..w).map(|i| b[i] + ps[pe * w + i] + rs[re * w + i]).collect()
        };
        let rms = |v: &[f64]| (v.iter().map(|x| x * x).sum::<f64>() / v.len() as f64 + 1e-6).sqrt();
        // GroupedRMSNorm: per stream, x / rms(x) * (1 + weight).
        let norm = |x: &[f64], wt: &[f64]| -> Vec<f64> {
            let mut o = vec![0f64; w];
            for s in 0..hc {
                let r = rms(&x[s * h..(s + 1) * h]);
                for i in s * h..(s + 1) * h {
                    o[i] = x[i] / r * (1.0 + wt[i]);
                }
            }
            o
        };
        let lowrank = |a: &[f64], b: &[f64], x: &[f64]| -> Vec<f64> {
            let n_in = x.len();
            let lo: Vec<f64> = (0..rank).map(|k| (0..n_in).map(|i| a[k * n_in + i] * x[i]).sum()).collect();
            (0..w).map(|o| (0..rank).map(|k| b[o * rank + k] * lo[k]).sum()).collect()
        };
        let f64s = |v: &[f32]| -> Vec<f64> { v.iter().map(|&x| x as f64).collect() };
        let f32s = |v: &[f64]| -> Vec<f32> { v.iter().map(|&x| x as f32).collect() };
        let we = "workspace_entry.";
        let (ea, eb) = (g(&format!("{we}entry_a")), g(&format!("{we}entry_b")));
        let (ns_w, na_w) = (g(&format!("{we}norm_s.weight")), g(&format!("{we}norm_a.weight")));
        let mut sess: Vec<QwenSession> = (0..depth).map(|_| m.new_session()).collect();
        let mut out = Vec::new();
        for toks in chunks {
            let t = toks.len();
            let (mut x, rope) = m.exp_begin(&mut sess[0], toks, &[]);
            for l in 0..cs {
                m.exp_layer(ex, &mut sess[0], l, l, &mut x, &rope, false, true);
            }
            let anchor = f64s(&x);
            for l in cs..ce {
                m.exp_layer(ex, &mut sess[0], l, l, &mut x, &rope, false, true);
            }
            let s0 = f64s(&x);
            let mut sp = s0.clone();
            for (p, ps) in sess.iter_mut().enumerate().skip(1) {
                let gs = gate(we, "g_state_base", "g_state_pass", "g_state_rem", p);
                let gm = gate(we, "g_mix_base", "g_mix_pass", "g_mix_rem", p);
                let mut xn = vec![0f64; t * w];
                for ti in 0..t {
                    let (a, s) = (&anchor[ti * w..(ti + 1) * w], &sp[ti * w..(ti + 1) * w]);
                    let (ns, na) = (norm(s, &ns_w), norm(a, &na_w));
                    let d = lowrank(&ea, &eb, &[ns.clone(), na].concat());
                    for st in 0..hc {
                        let rg = st * h..(st + 1) * h;
                        let (ra, rn, rd) = (rms(&a[rg.clone()]), rms(&ns[rg.clone()]), rms(&d[rg.clone()]));
                        for i in rg {
                            let s_hat = ns[i] * ra / rn;
                            xn[ti * w + i] = a[i] + gs[i].tanh() * (s_hat - a[i]) + gm[i].tanh() * d[i] * ra / rd;
                        }
                    }
                }
                let mut xf = f32s(&xn);
                for l in cs..ce {
                    if mixers.contains(&l) {
                        let q = format!("cross_pass_mixers.{l}.");
                        let gg = gate(&q, "gamma", "gamma_pass", "gamma_rem", p);
                        let dk = gate(&q, "delta_kappa", "dkappa_pass", "dkappa_rem", p);
                        let (ma, mb, mw) = (g(&format!("{q}mix_a")), g(&format!("{q}mix_b")), g(&format!("{q}norm.weight")));
                        for ti in 0..t {
                            let d = lowrank(&ma, &mb, &norm(&sp[ti * w..(ti + 1) * w], &mw));
                            let x4 = f64s(&xf[ti * w..(ti + 1) * w]);
                            for st in 0..hc {
                                let rg = st * h..(st + 1) * h;
                                let (rx, rd) = (rms(&x4[rg.clone()]), rms(&d[rg.clone()]));
                                for i in rg {
                                    xf[ti * w + i] = (x4[i] + dk[i].tanh() * x4[i] + gg[i].tanh() * d[i] * rx / rd) as f32;
                                }
                            }
                        }
                    }
                    m.exp_layer(ex, ps, l, l, &mut xf, &rope, false, false);
                }
                sp = f64s(&xf);
            }
            if depth > 1 {
                let mut e = sp.clone();
                if omega != 0.0 {
                    for ti in 0..t {
                        for st in 0..hc {
                            let rg = ti * w + st * h..ti * w + (st + 1) * h;
                            let ext: Vec<f64> = rg.clone().map(|i| sp[i] + omega * (sp[i] - s0[i])).collect();
                            let k = rms(&sp[rg.clone()]) / rms(&ext);
                            for (j, i) in rg.enumerate() {
                                e[i] = ext[j] * k;
                            }
                        }
                    }
                }
                x = f32s(&e);
            }
            for l in ce..m.layers.len() {
                m.exp_layer(ex, &mut sess[0], l, l, &mut x, &rope, false, true);
            }
            for s in &mut sess[1..] {
                s.pos += t;
            }
            let (hs, _) = m.exp_end(ex, &mut sess[0], x, t, false);
            out.push(m.logits(&hs[(t - 1) * h..], 1));
        }
        out
    }

    fn rel_diff(a: &[f32], b: &[f32]) -> f32 {
        let scale = b.iter().fold(0f32, |x, v| x.max(v.abs()));
        a.iter().zip(b).fold(0f32, |x, (p, q)| x.max((p - q).abs())) / scale
    }

    /// The loop adapter (`crate::qwen4_loop`) on a tiny Qwen4 against [`loop_reference`]: a
    /// prompt past the QSA budget and across an EOS in three passes, then one-token steps, at
    /// depths 2, 3 and 5 (past the trained 3: the clamped slots) and with LoopCD-Hidden; the
    /// passes change the logits. Depth 1 is the base model bit for bit; the whole prompt in one
    /// pass gives the chunked passes' last logits.
    #[test]
    fn qwen4_loop_matches_reference() {
        let (files, dir, ck) = loop_model("ref");
        let base = Box::leak(Box::new(
            QwenModel::load(QwenConfig::load(&dir).unwrap(), files, Quant::Bf16).unwrap(),
        ));
        let mut a = toks(40, 7);
        a[9] = super::SPECIAL_BASE;
        let chunks: Vec<Vec<u32>> = [&a[..17], &a[17..39], &a[39..], &[5], &[77], &[200], &[3]]
            .iter()
            .map(|c| c.to_vec())
            .collect();
        let run = |m: &QwenModel| -> Vec<Vec<f32>> {
            let mut s = m.new_session();
            chunks.iter().map(|c| m.forward(&mut s, c)).collect()
        };
        let plain = run(base);
        let one = looped(&dir, files, &ck, 1, 0.0);
        for (g, w) in run(one).iter().zip(&plain) {
            assert_eq!(bits(g), bits(w), "depth 1 against the base model");
        }
        for (depth, omega) in [(2, 0.0), (3, 0.0), (5, 0.0), (3, 0.15)] {
            let m = looped(&dir, files, &ck, depth, omega);
            let got = run(m);
            let want = loop_reference(base, &ck, depth, omega as f64, &chunks);
            for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                let d = rel_diff(g, w);
                assert!(d < 1e-3, "depth {depth} omega {omega} step {i}: {d}");
                assert_eq!(argmax(g), argmax(w), "depth {depth} omega {omega} step {i}");
            }
            let moved = got.iter().zip(&plain).map(|(g, p)| rel_diff(g, p)).fold(0f32, f32::max);
            assert!(moved > 0.05, "depth {depth}: the loop changes the logits by {moved} only");
            // The trainer's form: the whole sequence in one pass.
            let mut s = m.new_session();
            let whole = m.forward(&mut s, &a);
            assert!(rel_diff(&whole, &got[2]) < 1e-3, "depth {depth}: one pass against three");
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    /// MTP speculative decoding over a looped model (verification passes of several tokens,
    /// rewinds of every pass's caches) gives the plain greedy tokens.
    #[test]
    fn qwen4_loop_mtp_greedy() {
        let (files, dir, ck) = loop_model("mtp");
        let m = looped(&dir, files, &ck, 3, 0.0);
        let mut a = toks(40, 9);
        a[11] = super::SPECIAL_BASE;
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
        std::fs::remove_dir_all(&dir).ok();
    }

    /// Qwen3 MoE's config: Qwen3's attention (full, ungated, plain norms), the layers of
    /// `mlp_only_layers` and off the `decoder_sparse_step` dense, the others routed experts
    /// without a shared expert, the top k renormalized unless `norm_topk_prob` is true (missing:
    /// transformers' false); a step of 0 refused.
    #[test]
    fn qwen3_moe_config() {
        let dir = crate::testdir::path("q3moe-config");
        super::write_qwen3_moe(&dir).unwrap();
        let raw: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.join("config.json")).unwrap()).unwrap();
        let c = QwenConfig::from_json(raw.clone(), false).unwrap();
        assert_eq!((c.num_experts, c.num_experts_per_tok, c.moe_intermediate_size), (Some(16), 4, 128));
        assert_eq!((c.shared_expert_intermediate_size, c.dense_intermediate_size), (0, 512));
        assert!((0..3).all(|l| c.is_full(l) && c.is_dense_mlp(l) == (l == 1)));
        assert!(!c.attn_output_gate && !c.zero_centered_norm && c.qk_norm && c.rotary_dim() == 128);
        assert_eq!(c.rope_theta(), 1e6);
        let with = |k: &str, v: serde_json::Value| {
            let mut r = raw.clone();
            r[k] = v;
            QwenConfig::from_json(r, false)
        };
        // (Layer 1, the only odd one, is in `mlp_only_layers` too.)
        let c = with("decoder_sparse_step", serde_json::json!(2)).unwrap();
        assert!((0..3).all(|l| c.is_dense_mlp(l)), "{:?}", c.mlp_layer_types);
        let mut r = raw.clone();
        (r["decoder_sparse_step"], r["mlp_only_layers"]) = (serde_json::json!(2), serde_json::json!([]));
        let c = QwenConfig::from_json(r, false).unwrap();
        assert!((0..3).all(|l| c.is_dense_mlp(l) == (l != 1)), "{:?}", c.mlp_layer_types);
        let c = with("mlp_only_layers", serde_json::json!([])).unwrap();
        assert!((0..3).all(|l| !c.is_dense_mlp(l)));
        assert!(with("num_experts", serde_json::json!(0)).unwrap().num_experts.is_none());
        assert!(c.routes_renormalized());
        for v in [serde_json::json!(false), serde_json::Value::Null] {
            assert!(!with("norm_topk_prob", v).unwrap().routes_renormalized());
        }
        let mut r = raw.clone();
        r.as_object_mut().unwrap().remove("norm_topk_prob");
        assert!(!QwenConfig::from_json(r, false).unwrap().routes_renormalized());
        for (k, v) in [
            ("decoder_sparse_step", serde_json::json!(0)),
            ("moe_intermediate_size", serde_json::json!(0)),
        ] {
            assert!(with(k, v.clone()).is_err(), "{k} = {v}");
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    /// The tiny Qwen3 MoE as llama.cpp's `qwen3moe` GGUF (float32, its values the folder's
    /// bf16 ones) loads as the same model: the same config, and logits within float rounding
    /// of the folder's after a prompt pass and steps; prompt passes split anywhere and one-token
    /// steps give one pass's logits.
    #[test]
    fn qwen3_moe_gguf_matches_folder() {
        qwen3_moe_gguf_matches(true);
    }

    /// The same with `norm_topk_prob` false: the GGUF says so (`expert_weights_norm` false) and
    /// loads as the same model, whose top k keep their softmax weights over all the experts:
    /// other logits than the renormalized model's from the same weights.
    #[test]
    fn qwen3_moe_unnormalized_gguf_matches_folder() {
        qwen3_moe_gguf_matches(false);
    }

    fn qwen3_moe_gguf_matches(norm: bool) {
        let dir = crate::testdir::path(if norm { "q3moe-gguf" } else { "q3moe-gguf-nonorm" });
        super::write_qwen3_moe_routed(&dir, norm).unwrap();
        let gdir = dir.join("tiny-qwen3moe.gguf");
        super::write_qwen3_moe_gguf(&dir, &gdir, &|_, _| None).unwrap();
        if !norm {
            let rdir = crate::testdir::path("q3moe-gguf-renorm");
            super::write_qwen3_moe(&rdir).unwrap();
            let rst = ModelFiles::open(&rdir, true).unwrap();
            let rm = QwenModel::load(QwenConfig::load(&rdir).unwrap(), &rst, Quant::Bf16).unwrap();
            let st = ModelFiles::open(&dir, true).unwrap();
            let c = QwenConfig::load(&dir).unwrap();
            assert!(!c.routes_renormalized());
            let m = QwenModel::load(c, &st, Quant::Bf16).unwrap();
            let p = toks(23, 4);
            let (a, b) = (rm.forward(&mut rm.new_session(), &p), m.forward(&mut m.new_session(), &p));
            let diff = a.iter().zip(&b).fold(0f32, |m, (x, y)| m.max((x - y).abs()));
            assert!(diff > 1e-2, "the routing weights made no difference: {diff}");
            drop((rm, m));
            drop((rst, st));
            std::fs::remove_dir_all(&rdir).ok();
        }
        let st = ModelFiles::open(&dir, true).unwrap();
        let a = QwenModel::load(QwenConfig::load(&dir).unwrap(), &st, Quant::Bf16).unwrap();
        let gg = ModelFiles::open(&gdir, true).unwrap();
        let gc = QwenConfig::load(&gdir).unwrap();
        assert_eq!(gc.routes_renormalized(), norm);
        assert_eq!(crate::config::model_type(&gdir).unwrap(), "qwen3_moe");
        assert_eq!(
            (gc.num_experts, gc.num_experts_per_tok, gc.moe_intermediate_size),
            (Some(16), 4, 128)
        );
        assert!((0..3).all(|l| gc.is_dense_mlp(l) == (l == 1)), "{:?}", gc.mlp_layer_types);
        let b = QwenModel::load(gc, &gg, Quant::Bf16).unwrap();
        let p = toks(23, 4);
        let (mut sa, mut sb) = (a.new_session(), b.new_session());
        let (mut la, mut lb) = (a.forward(&mut sa, &p), b.forward(&mut sb, &p));
        for i in 0..8 {
            let scale = la.iter().fold(0f32, |m, v| m.max(v.abs()));
            let diff = la.iter().zip(&lb).fold(0f32, |m, (x, y)| m.max((x - y).abs()));
            assert!(diff <= 2e-2 * scale.max(1.0), "step {i}: {diff} of {scale}");
            assert_eq!(argmax(&la), argmax(&lb), "step {i}");
            let t = argmax(&la);
            (la, lb) = (a.forward(&mut sa, &[t]), b.forward(&mut sb, &[t]));
        }
        // A pass split in two, and one-token steps, give the whole pass's logits.
        let whole = a.forward(&mut a.new_session(), &p);
        let mut s = a.new_session();
        a.forward(&mut s, &p[..9]);
        let split = a.forward(&mut s, &p[9..]);
        let mut s = a.new_session();
        let mut one = Vec::new();
        for &t in &p {
            one = a.forward(&mut s, &[t]);
        }
        for (what, l) in [("split", &split), ("steps", &one)] {
            let diff = whole.iter().zip(l).fold(0f32, |m, (x, y)| m.max((x - y).abs()));
            assert!(diff <= 1e-3, "{what}: {diff}");
        }
        drop((a, b));
        drop((st, gg));
        std::fs::remove_dir_all(&dir).ok();
    }
}
