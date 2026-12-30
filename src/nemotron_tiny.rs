//! A tiny random Nemotron-H checkpoint (float32 noise from a fixed-seed generator, rounded to
//! bf16: deterministic, meaningless), for tests that run the model and the engine without a real
//! one and without Python ([`write_tiny`], [`write_engine_model`]). It only needs to run:
//! nothing here is checked against NVIDIA's code.
//!
//! [`tiny_json`]: six blocks of 32 with every block type (`ME*EM-`: Mamba-2 with 4 heads of 8
//! in 2 groups of state 8, attention with 4 heads of 8 over 2 key-value heads, mixtures of 4
//! experts, 2 per token, with a shared one, a dense MLP).

use super::*;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
    }
}

/// The `config.json` of the tiny model with a vocabulary of `vocab` tokens; `over`: keys replaced.
pub fn tiny_json(vocab: usize, over: Value) -> Value {
    let mut j = json!({
        "model_type": "nemotron_h", "hidden_size": 32, "vocab_size": vocab,
        "hybrid_override_pattern": "ME*EM-", "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 8,
        "mamba_num_heads": 4, "mamba_head_dim": 8, "n_groups": 2, "ssm_state_size": 8,
        "intermediate_size": 40, "moe_intermediate_size": 16, "moe_shared_expert_intermediate_size": 24,
        "n_routed_experts": 4, "num_experts_per_tok": 2, "routed_scaling_factor": 2.5,
    });
    for (k, v) in over.as_object().into_iter().flatten() {
        j[k] = v.clone();
    }
    j
}

/// The tiny model as a folder the engine loads: its checkpoint (transformers' layout) with the
/// vocabulary of a byte tokenizer (`qwen::tiny`'s), `config.json` and `tokenizer.json`; `over`:
/// keys of [`tiny_json`] replaced (the sizes a device's kernels take, for a test on one).
pub fn write_engine_model(dir: &Path, over: Value) {
    let (_, config) = write_tiny(dir, 0, tiny_json(crate::qwen::tiny::VOCAB, over));
    std::fs::write(dir.join("config.json"), config.to_string()).unwrap();
    let tok = crate::inkling::tiny::byte_tokenizer(&crate::qwen::tiny::SPECIAL, crate::qwen::tiny::SPECIAL_BASE);
    std::fs::write(dir.join("tokenizer.json"), serde_json::to_vec(&tok).unwrap()).unwrap();
}

/// Writes `model.safetensors` of the model of config `j` ([`tiny_json`]) into `dir`, in one of
/// the layouts: 0 transformers' (stacked experts), 1 the release's (one module per expert), 2
/// NeMo's (experts with the matrix axes swapped, `_fp32_params`). The same values in all three.
pub fn write_tiny(dir: &Path, layout: usize, j: Value) -> (NemotronConfig, Value) {
    let c = NemotronConfig::from_json(&j).unwrap();
    let (h, v, ne, mi) = (c.hidden_size, c.vocab_size, c.n_routed_experts, c.moe_intermediate_size);
    let mut rng = Rng(0x4e3);
    let mut tensors: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
    // `scale` times uniform noise plus `bias`, rounded to bf16 (so that the transposed
    // experts, kept as bf16, hold the same values).
    let mut add = |name: String, shape: &[usize], scale: f32, bias: f32| {
        let n: usize = shape.iter().product();
        let vals = (0..n).map(|_| half::bf16::from_f32(bias + scale * rng.next()).to_f32()).collect();
        tensors.push((name, shape.to_vec(), vals));
    };
    let mat = |fan_in: usize, gain: f32| gain * (3.0 / fan_in as f32).sqrt();
    let n = &NAMES[layout];
    add(n.embed.into(), &[v, h], 1.5, 0.0);
    add(n.head.into(), &[v, h], mat(h, 4.0), 0.0);
    add(n.norm.into(), &[h], 0.2, 1.0);
    for (l, b) in c.blocks.iter().enumerate() {
        let lp = format!("{}{l}.", n.layers);
        let p = format!("{lp}mixer.");
        add(format!("{lp}norm.weight"), &[h], 0.2, 1.0);
        match b {
            Block::Mamba => {
                let (inner, cd, nh) = (c.mamba_inner(), c.conv_dim(), c.mamba_num_heads);
                let fp = if layout == 2 { format!("{p}_fp32_params.") } else { p.clone() };
                add(format!("{p}in_proj.weight"), &[inner + cd + nh, h], mat(h, 2.0), 0.0);
                add(format!("{p}conv1d.weight"), &[cd, 1, c.conv_kernel], 0.6, 0.0);
                add(format!("{p}conv1d.bias"), &[cd], 0.2, 0.0);
                add(format!("{fp}dt_bias"), &[nh], 3.0, -3.0);
                add(format!("{fp}A_log"), &[nh], 1.0, 0.0);
                add(format!("{fp}D"), &[nh], 0.5, 1.0);
                add(format!("{p}norm.weight"), &[inner], 0.2, 1.0);
                add(format!("{p}out_proj.weight"), &[h, inner], mat(inner, 2.0), 0.0);
            }
            Block::Attention => {
                let (q, kv) = (c.num_attention_heads * c.head_dim, c.num_key_value_heads * c.head_dim);
                add(format!("{p}q_proj.weight"), &[q, h], mat(h, 3.0), 0.0);
                add(format!("{p}k_proj.weight"), &[kv, h], mat(h, 3.0), 0.0);
                add(format!("{p}v_proj.weight"), &[kv, h], mat(h, 2.0), 0.0);
                add(format!("{p}o_proj.weight"), &[h, q], mat(q, 2.0), 0.0);
            }
            Block::Moe => {
                add(format!("{p}gate.weight"), &[ne, h], mat(h, 3.0), 0.0);
                add(format!("{p}gate.e_score_correction_bias"), &[ne], 0.3, 0.0);
                add(format!("{p}experts.up_proj"), &[ne, mi, h], mat(h, 2.0), 0.0);
                add(format!("{p}experts.down_proj"), &[ne, h, mi], mat(mi, 2.0), 0.0);
                let si = c.moe_shared_expert_intermediate_size;
                add(format!("{p}shared_experts.up_proj.weight"), &[si, h], mat(h, 2.0), 0.0);
                add(format!("{p}shared_experts.down_proj.weight"), &[h, si], mat(si, 2.0), 0.0);
            }
            Block::Mlp => {
                add(format!("{p}up_proj.weight"), &[c.intermediate_size, h], mat(h, 2.0), 0.0);
                add(
                    format!("{p}down_proj.weight"),
                    &[h, c.intermediate_size],
                    mat(c.intermediate_size, 2.0),
                    0.0,
                );
            }
        }
    }
    // The stacked experts in the layout's storage.
    let mut stored: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
    for (name, shape, vals) in tensors {
        let kind = ["up", "down"].into_iter().find(|k| name.ends_with(&format!("experts.{k}_proj")));
        match (kind, layout) {
            (Some(kind), 1) => {
                let base = name.strip_suffix(&format!("{kind}_proj")).unwrap();
                let per = shape[1] * shape[2];
                for e in 0..shape[0] {
                    stored.push((
                        format!("{base}{e}.{kind}_proj.weight"),
                        shape[1..].to_vec(),
                        vals[e * per..(e + 1) * per].to_vec(),
                    ));
                }
            }
            (Some(kind), 2) => {
                let base = name.strip_suffix(&format!("{kind}_proj")).unwrap();
                let (e, o, i) = (shape[0], shape[1], shape[2]);
                let mut sw = vec![0f32; vals.len()];
                for x in 0..e {
                    for r in 0..o {
                        for cc in 0..i {
                            sw[(x * i + cc) * o + r] = vals[(x * o + r) * i + cc];
                        }
                    }
                }
                let n = if kind == "up" { "gate_and_up_projs" } else { "down_projs" };
                stored.push((format!("{base}{n}"), vec![e, i, o], sw));
            }
            _ => stored.push((name, shape, vals)),
        }
    }
    let mut head = serde_json::Map::new();
    let mut data: Vec<u8> = Vec::new();
    // (`"torch_dtype": "bfloat16"` in `j`: stored as the release stores them, the same
    // values. A float32 checkpoint this small is loaded as it is, exact, and a bf16 one in
    // the formats of a release: what a device's prompt plan takes.)
    let bf16 = j["torch_dtype"] == "bfloat16";
    for (name, shape, vals) in stored {
        let bytes: Vec<u8> = match bf16 {
            true => vals.iter().flat_map(|&x| half::bf16::from_f32(x).to_le_bytes()).collect(),
            false => vals.iter().flat_map(|x| x.to_le_bytes()).collect(),
        };
        let dtype = if bf16 { "BF16" } else { "F32" };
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
    std::fs::create_dir_all(dir).unwrap();
    std::fs::write(dir.join("model.safetensors"), file).unwrap();
    (c, j)
}

/// The checkpoint [`write_tiny`] wrote into `dir` in transformers' layout (0) as the GGUF file
/// `path`, as llama.cpp converts the releases (`nemotron_h_moe`, float32; the metadata the
/// config is read from, and the folder's `tokenizer.json` when it has one). `four`: every
/// shape with four sizes, ones after the tensor's own, as some converters write them.
pub fn write_gguf(dir: &Path, path: &Path, c: &NemotronConfig, four: bool) -> Result<()> {
    write_gguf_rows(dir, path, c, four, false, false)
}

/// As write_gguf, optionally padding matrices like a ShimQuant release.
pub(super) fn write_gguf_rows(dir: &Path, path: &Path, c: &NemotronConfig, four: bool, pad: bool, q8: bool) -> Result<()> {
    use crate::deepseek4::tiny::{Meta, gguf_bytes_as};
    let files = ModelFiles::open(dir, true)?;
    let mut tensors: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
    // (`shape`: PyTorch's order, the reverse of the file's.)
    let mut put = |to: String, from: &str, shape: &[usize], map: &dyn Fn(f32) -> f32| -> Result<()> {
        let vals: Vec<f32> = files.f32(from).with_context(|| from.to_string())?.into_iter().map(map).collect();
        let mut shape = shape.to_vec();
        while four && shape.len() < 4 {
            shape.insert(0, 1);
        }
        tensors.push((to, shape, vals));
        Ok(())
    };
    let same = |x: f32| x;
    let (h, v, n) = (c.hidden_size, c.vocab_size, &NAMES[0]);
    put("token_embd.weight".into(), n.embed, &[v, h], &same)?;
    put("output.weight".into(), n.head, &[v, h], &same)?;
    put("output_norm.weight".into(), n.norm, &[h], &same)?;
    let (mut ff, mut kv) = (Vec::new(), Vec::new());
    for (l, b) in c.blocks.iter().enumerate() {
        let (p, g) = (format!("{}{l}.mixer.", n.layers), format!("blk.{l}."));
        put(format!("{g}attn_norm.weight"), &format!("{}{l}.norm.weight", n.layers), &[h], &same)?;
        let mut mv = |to: &str, from: &str, shape: &[usize]| put(format!("{g}{to}"), &format!("{p}{from}"), shape, &same);
        let (f, k) = match b {
            Block::Mamba => {
                let (inner, cd, nh) = (c.mamba_inner(), c.conv_dim(), c.mamba_num_heads);
                mv("ssm_in.weight", "in_proj.weight", &[inner + cd + nh, h])?;
                mv("ssm_conv1d.weight", "conv1d.weight", &[cd, c.conv_kernel])?;
                mv("ssm_conv1d.bias", "conv1d.bias", &[cd])?;
                mv("ssm_dt.bias", "dt_bias", &[nh])?;
                mv("ssm_d", "D", &[nh, 1])?;
                mv("ssm_norm.weight", "norm.weight", &[inner])?;
                mv("ssm_out.weight", "out_proj.weight", &[h, inner])?;
                put(format!("{g}ssm_a"), &format!("{p}A_log"), &[nh, 1], &|a| -a.exp())?;
                (0, 0)
            }
            Block::Attention => {
                let (q, kvd) = (c.num_attention_heads * c.head_dim, c.num_key_value_heads * c.head_dim);
                mv("attn_q.weight", "q_proj.weight", &[q, h])?;
                mv("attn_k.weight", "k_proj.weight", &[kvd, h])?;
                mv("attn_v.weight", "v_proj.weight", &[kvd, h])?;
                mv("attn_output.weight", "o_proj.weight", &[h, q])?;
                (0, c.num_key_value_heads)
            }
            Block::Moe => {
                let (ne, mi, si) = (c.n_routed_experts, c.moe_intermediate_size, c.moe_shared_expert_intermediate_size);
                mv("ffn_gate_inp.weight", "gate.weight", &[ne, h])?;
                mv("exp_probs_b.bias", "gate.e_score_correction_bias", &[ne])?;
                mv("ffn_up_exps.weight", "experts.up_proj", &[ne, mi, h])?;
                mv("ffn_down_exps.weight", "experts.down_proj", &[ne, h, mi])?;
                mv("ffn_up_shexp.weight", "shared_experts.up_proj.weight", &[si, h])?;
                mv("ffn_down_shexp.weight", "shared_experts.down_proj.weight", &[h, si])?;
                (mi, 0)
            }
            Block::Mlp => {
                mv("ffn_up.weight", "up_proj.weight", &[c.intermediate_size, h])?;
                mv("ffn_down.weight", "down_proj.weight", &[h, c.intermediate_size])?;
                (c.intermediate_size, 0)
            }
        };
        ff.push(f as u32);
        kv.push(k as u32);
    }
    let u = |x: usize| Meta::U32(x as u32);
    let meta: Vec<(&str, Meta)> = vec![
        ("general.architecture", Meta::Str("nemotron_h_moe")),
        ("nemotron_h_moe.block_count", u(c.blocks.len())),
        ("nemotron_h_moe.context_length", u(c.context_length.unwrap_or(8192))),
        ("nemotron_h_moe.embedding_length", u(h)),
        ("nemotron_h_moe.vocab_size", u(v)),
        ("nemotron_h_moe.feed_forward_length", Meta::U32s(ff)),
        ("nemotron_h_moe.attention.head_count", u(c.num_attention_heads)),
        ("nemotron_h_moe.attention.head_count_kv", Meta::U32s(kv)),
        ("nemotron_h_moe.attention.key_length", u(c.head_dim)),
        (
            "nemotron_h_moe.attention.layer_norm_rms_epsilon",
            Meta::F32(c.layer_norm_epsilon as f32),
        ),
        ("nemotron_h_moe.ssm.conv_kernel", u(c.conv_kernel)),
        ("nemotron_h_moe.ssm.state_size", u(c.ssm_state_size)),
        ("nemotron_h_moe.ssm.group_count", u(c.n_groups)),
        ("nemotron_h_moe.ssm.inner_size", u(c.mamba_inner())),
        ("nemotron_h_moe.ssm.time_step_rank", u(c.mamba_num_heads)),
        ("nemotron_h_moe.expert_count", u(c.n_routed_experts)),
        ("nemotron_h_moe.expert_used_count", u(c.num_experts_per_tok)),
        ("nemotron_h_moe.expert_feed_forward_length", u(c.moe_intermediate_size)),
        (
            "nemotron_h_moe.expert_shared_feed_forward_length",
            u(c.moe_shared_expert_intermediate_size),
        ),
        ("nemotron_h_moe.expert_weights_scale", Meta::F32(c.routed_scaling_factor as f32)),
    ];
    // The tokenizer, when the folder has one ([`write_engine_model`]'s byte tokenizer): the
    // model vocabulary by id, the added tokens as control tokens, ids past them unused.
    let mut meta: Vec<(String, Meta)> = meta.into_iter().map(|(k, v)| (k.to_string(), v)).collect();
    // Leave K and V unchanged, exercising mixed-width QKV.
    let projection = |name: &str| {
        matches!(
            name.strip_prefix("blk.").and_then(|r| r.split_once('.')).map(|(_, k)| k),
            Some(
                "ssm_in.weight"
                    | "attn_q.weight"
                    | "ffn_up_exps.weight"
                    | "ffn_down_exps.weight"
                    | "ffn_up_shexp.weight"
                    | "ffn_down_shexp.weight"
                    | "ffn_up.weight"
                    | "ffn_down.weight"
            )
        )
    };
    if pad {
        for (name, shape, values) in &mut tensors {
            if !projection(name) {
                continue;
            }
            let w = shape.last_mut().unwrap();
            meta.push((format!("lattice.pad.orig_ne0.{name}"), u(*w)));
            let padded = w.next_multiple_of(256);
            let mut out = Vec::new();
            for row in values.chunks_exact(*w) {
                out.extend_from_slice(row);
                // Deliberately nonzero, so the loader cannot rely on the
                // quantized tail decoding to exactly zero.
                out.resize(out.len() + padded - *w, 123.);
            }
            *values = out;
            *w = padded;
        }
    }
    if let Ok(b) = std::fs::read(dir.join("tokenizer.json")) {
        let tok: Value = serde_json::from_slice(&b)?;
        let mut tokens: Vec<String> = (0..v).map(|i| format!("<unused{i}>")).collect();
        let mut types = vec![5i32; v];
        let mut set = |id: &Value, text: &str, ty: i32| -> Result<()> {
            let id = id.as_u64().context("write_gguf: token id")? as usize;
            *tokens.get_mut(id).context("write_gguf: a token id past the vocabulary")? = text.to_string();
            types[id] = ty;
            Ok(())
        };
        for (text, id) in tok["model"]["vocab"].as_object().context("write_gguf: tokenizer vocabulary")? {
            set(id, text, 1)?;
        }
        for t in tok["added_tokens"].as_array().into_iter().flatten() {
            set(&t["id"], t["content"].as_str().unwrap_or_default(), 3)?;
        }
        let id = |text: &str| tokens.iter().position(|t| t == text).map(|i| i as u32);
        let eos = id("<|im_end|>").or(id("<|endoftext|>")).context("write_gguf: no EOS token")?;
        meta.push(("tokenizer.ggml.model".into(), Meta::Str("gpt2")));
        meta.push(("tokenizer.ggml.pre".into(), Meta::Str("llama-bpe")));
        meta.push(("tokenizer.ggml.tokens".into(), Meta::Strs(tokens)));
        meta.push(("tokenizer.ggml.token_type".into(), Meta::I32s(types)));
        meta.push(("tokenizer.ggml.merges".into(), Meta::Strs(Vec::new())));
        meta.push(("tokenizer.ggml.eos_token_id".into(), Meta::U32(eos)));
        meta.push(("tokenizer.ggml.add_bos_token".into(), Meta::Bool(false)));
    }
    let meta: Vec<(&str, Meta)> = meta
        .iter_mut()
        .map(|(k, v)| (k.as_str(), std::mem::replace(v, Meta::Bool(false))))
        .collect();
    let bytes = gguf_bytes_as(&meta, &tensors, &|name, _| {
        (q8 && projection(name)).then_some(crate::ggml::GgmlType::Q8_0)
    });
    std::fs::write(path, bytes).with_context(|| path.display().to_string())
}
