//! A tiny random Gemma 3 checkpoint as transformers saves one (`config.json`, `model.safetensors`
//! in bf16 with its tensor names: noise from a fixed-seed generator, deterministic, meaningless)
//! and the same model as llama.cpp's converter writes a `gemma3` GGUF file ([`write_gguf`]), for
//! tests that check the GGUF path against the safetensors one without a real model.
//!
//! [`config_mm`] / [`write_mm`]: the same text model in `Gemma3ForConditionalGeneration` with a
//! SigLIP tower ([`vision_config`]: two layers of 32 over 8 x 8 patches of 4 pixels, pooled to
//! [`IMAGE_TOKENS`] soft tokens) in either checkpoint layout ([`Layout`]), and the tower as
//! llama.cpp's `gemma3` `mmproj` file ([`write_mmproj`]).
//!
//! [`config`]: seven layers of [`HIDDEN`] (five sliding ones with a window of [`WINDOW`], a global
//! one, a sliding one: the release's pattern), 2 query heads of 256 on 1 key / value head, an MLP
//! of 512, a vocabulary of [`VOCAB`], the 4B's linear RoPE scaling of the global layers (8) and
//! its `query_pre_attn_scalar` (the head dim), tied embeddings.

use anyhow::{Context, Result};
use serde_json::{Value, json};
use std::path::Path;

pub const HIDDEN: usize = 256;
pub const VOCAB: usize = 1500;
pub const WINDOW: usize = 16;
const HEAD_DIM: usize = 256;
/// The multimodal model's image tokens: `<start_of_image>`, `<end_of_image>` (control tokens of
/// the vocabulary, `vocab`) and `<image_soft_token>`, an added token after the vocabulary's
/// pieces, inside the embedding's rows (the text model has [`MM_VOCAB`], as the release has
/// 262,208 rows for 262,144 pieces and the token). The GGUF file, whose embedding is cut to the
/// pieces, has no such token: its stand-in is the last `<unusedN>` piece,
/// [`GGUF_IMAGE_TOKEN`].
pub const BOI: u32 = 7;
pub const EOI: u32 = 8;
pub const IMAGE_TOKEN: u32 = VOCAB as u32;
pub const GGUF_IMAGE_TOKEN: u32 = VOCAB as u32 - 1;
pub const MM_VOCAB: usize = VOCAB + 4;
/// Soft tokens per image, and the side of the square images are resized to.
pub const IMAGE_TOKENS: usize = 16;
pub const IMAGE_SIZE: usize = 32;

/// `config.json` of the tiny model, as the release writes its text config; `over`: keys
/// replaced.
pub fn config(over: Value) -> Value {
    let mut c = json!({
        "architectures": ["Gemma3ForCausalLM"],
        "model_type": "gemma3_text",
        "hidden_size": HIDDEN, "intermediate_size": 512, "num_hidden_layers": 7,
        "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": HEAD_DIM,
        "query_pre_attn_scalar": HEAD_DIM, "vocab_size": VOCAB, "sliding_window": WINDOW,
        "sliding_window_pattern": 6, "rms_norm_eps": 1e-6, "rope_theta": 1_000_000.0,
        "rope_local_base_freq": 10_000.0, "rope_scaling": {"rope_type": "linear", "factor": 8.0},
        "max_position_embeddings": 131072, "final_logit_softcapping": null,
        "attn_logit_softcapping": null, "hidden_activation": "gelu_pytorch_tanh",
        "bos_token_id": 2, "eos_token_id": [1, 106], "pad_token_id": 0, "torch_dtype": "bfloat16",
    });
    for (k, v) in over.as_object().into_iter().flatten() {
        c[k] = v.clone();
    }
    c
}

/// The tiny SigLIP tower's `vision_config`.
pub fn vision_config() -> Value {
    json!({
        "model_type": "siglip_vision_model", "hidden_size": 32, "intermediate_size": 64,
        "num_hidden_layers": 2, "num_attention_heads": 2, "num_channels": 3,
        "image_size": IMAGE_SIZE, "patch_size": 4, "layer_norm_eps": 1e-6,
        "hidden_act": "gelu_pytorch_tanh", "attention_dropout": 0.0, "vision_use_head": false,
    })
}

/// `config.json` of the multimodal model (`Gemma3ForConditionalGeneration`): the text config of
/// [`config`] with `text_over`, [`vision_config`], the image tokens.
pub fn config_mm(text_over: Value) -> Value {
    let mut over = json!({"vocab_size": MM_VOCAB});
    for (k, v) in text_over.as_object().into_iter().flatten() {
        over[k] = v.clone();
    }
    let mut text = config(over);
    let o = text.as_object_mut().unwrap();
    for k in ["architectures", "bos_token_id", "eos_token_id", "pad_token_id"] {
        o.remove(k);
    }
    json!({
        "architectures": ["Gemma3ForConditionalGeneration"],
        "model_type": "gemma3", "text_config": text, "vision_config": vision_config(),
        "mm_tokens_per_image": IMAGE_TOKENS, "boi_token_index": BOI, "eoi_token_index": EOI,
        "image_token_index": IMAGE_TOKEN, "bos_token_id": 2, "eos_token_id": [1, 106], "pad_token_id": 0,
        "torch_dtype": "bfloat16",
    })
}

/// The tensor names of a multimodal checkpoint: transformers before 4.52 and Google's release
/// (`language_model.model.*`, `vision_tower.vision_model.*`, `multi_modal_projector.*`), or
/// after (`model.language_model.*`, `model.vision_tower.vision_model.*`,
/// `model.multi_modal_projector.*`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Layout {
    Google,
    Hf,
}

/// The tower's and projector's tensors of the multimodal `config` under `tower` and `proj`.
fn vision_tensors(c: &Value, tower: &str, proj: &str) -> Vec<(String, Vec<usize>, Vec<f32>)> {
    let v = &c["vision_config"];
    let n = |k: &str| v[k].as_u64().unwrap() as usize;
    let (h, inter, p, side) = (
        n("hidden_size"),
        n("intermediate_size"),
        n("patch_size"),
        n("image_size") / n("patch_size"),
    );
    let text = c["text_config"]["hidden_size"].as_u64().unwrap() as usize;
    let mut s = 0x51e1u64;
    let mut out = Vec::new();
    let bf = |x: f32| half::bf16::from_f32(x).to_f32();
    // (`base` + `scale` noise: norm gains near 1.)
    let mut add = |name: String, shape: &[usize], base: f32, scale: f32| {
        let len: usize = shape.iter().product();
        out.push((name, shape.to_vec(), (0..len).map(|_| bf(base + scale * lcg(&mut s))).collect()));
    };
    let e = format!("{tower}embeddings.");
    add(
        format!("{e}patch_embedding.weight"),
        &[h, 3, p, p],
        0.0,
        2.0 / ((3 * p * p) as f32).sqrt(),
    );
    add(format!("{e}patch_embedding.bias"), &[h], 0.0, 0.2);
    add(format!("{e}position_embedding.weight"), &[side * side, h], 0.0, 0.5);
    let si = 2.0 / (h as f32).sqrt();
    for l in 0..n("num_hidden_layers") {
        let b = format!("{tower}encoder.layers.{l}.");
        for nm in ["layer_norm1", "layer_norm2"] {
            add(format!("{b}{nm}.weight"), &[h], 1.0, 0.4);
            add(format!("{b}{nm}.bias"), &[h], 0.0, 0.2);
        }
        for nm in ["q_proj", "k_proj", "v_proj", "out_proj"] {
            add(format!("{b}self_attn.{nm}.weight"), &[h, h], 0.0, si);
            add(format!("{b}self_attn.{nm}.bias"), &[h], 0.0, 0.2);
        }
        add(format!("{b}mlp.fc1.weight"), &[inter, h], 0.0, si);
        add(format!("{b}mlp.fc1.bias"), &[inter], 0.0, 0.2);
        add(format!("{b}mlp.fc2.weight"), &[h, inter], 0.0, 2.0 / (inter as f32).sqrt());
        add(format!("{b}mlp.fc2.bias"), &[h], 0.0, 0.2);
    }
    add(format!("{tower}post_layernorm.weight"), &[h], 1.0, 0.4);
    add(format!("{tower}post_layernorm.bias"), &[h], 0.0, 0.2);
    // (`x @ W`: `[vision, text]`.)
    add(format!("{proj}mm_input_projection_weight"), &[h, text], 0.0, si);
    add(format!("{proj}mm_soft_emb_norm.weight"), &[h], 0.0, 0.6);
    out
}

fn lcg(s: &mut u64) -> f32 {
    *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    ((*s >> 40) as f32 / (1u64 << 24) as f32) - 0.5
}

/// The tensors of the model of `config`: name, shape, values (rounded to bf16).
fn tensors(c: &Value) -> Vec<(String, Vec<usize>, Vec<f32>)> {
    let n = |k: &str| c[k].as_u64().unwrap() as usize;
    let (h, v, nl, inter, hd) = (
        n("hidden_size"),
        n("vocab_size"),
        n("num_hidden_layers"),
        n("intermediate_size"),
        n("head_dim"),
    );
    let (q, kv) = (n("num_attention_heads") * hd, n("num_key_value_heads") * hd);
    let mut s = 0x6e33u64;
    let mut out = Vec::new();
    let bf = |x: f32| half::bf16::from_f32(x).to_f32();
    let mut add = |name: String, shape: &[usize], scale: f32| {
        let len: usize = shape.iter().product();
        out.push((name, shape.to_vec(), (0..len).map(|_| bf(scale * lcg(&mut s))).collect()));
    };
    let si = 2.0 / (h as f32).sqrt();
    add("model.embed_tokens.weight".into(), &[v, h], 0.1);
    // (Norm weights: Gemma scales by `1 + weight`.)
    add("model.norm.weight".into(), &[h], 0.6);
    for l in 0..nl {
        let p = format!("model.layers.{l}.");
        add(format!("{p}self_attn.q_proj.weight"), &[q, h], si);
        add(format!("{p}self_attn.k_proj.weight"), &[kv, h], si);
        add(format!("{p}self_attn.v_proj.weight"), &[kv, h], si);
        add(format!("{p}self_attn.o_proj.weight"), &[h, q], 2.0 / (q as f32).sqrt());
        add(format!("{p}self_attn.q_norm.weight"), &[hd], 0.6);
        add(format!("{p}self_attn.k_norm.weight"), &[hd], 0.6);
        for nm in [
            "input_layernorm",
            "post_attention_layernorm",
            "pre_feedforward_layernorm",
            "post_feedforward_layernorm",
        ] {
            add(format!("{p}{nm}.weight"), &[h], 0.6);
        }
        add(format!("{p}mlp.gate_proj.weight"), &[inter, h], si);
        add(format!("{p}mlp.up_proj.weight"), &[inter, h], si);
        add(format!("{p}mlp.down_proj.weight"), &[h, inter], 2.0 / (inter as f32).sqrt());
    }
    out
}

/// Writes the checkpoint of `config` ([`config`]) into `dir`: `config.json` and a bf16
/// `model.safetensors`.
pub fn write(dir: &Path, config: &Value) -> Result<()> {
    write_tensors(dir, config, tensors(config))
}

/// Writes the multimodal checkpoint of `config` ([`config_mm`]) into `dir` with the tensor
/// names of `layout`, and the tokenizer of the GGUF file ([`write_gguf`]: its vocabulary as
/// transformers converts it) as `tokenizer.json`, for the engine.
pub fn write_mm(dir: &Path, config: &Value, layout: Layout) -> Result<()> {
    let (text, tower, proj) = match layout {
        Layout::Google => ("language_model.model.", "vision_tower.vision_model.", "multi_modal_projector."),
        Layout::Hf => (
            "model.language_model.",
            "model.vision_tower.vision_model.",
            "model.multi_modal_projector.",
        ),
    };
    let mut t: Vec<_> = tensors(&config["text_config"])
        .into_iter()
        .map(|(n, s, v)| (format!("{text}{}", n.strip_prefix("model.").unwrap_or(&n)), s, v))
        .collect();
    t.extend(vision_tensors(config, tower, proj));
    write_tensors(dir, config, t)?;
    let side = dir.join("gguf-tokenizer");
    std::fs::create_dir_all(&side)?;
    let g = side.join("tok.gguf");
    write_gguf(dir, &g, &|_, _| None)?;
    let mut tok = crate::gguf::header(&g)?.tokenizer_json()?;
    std::fs::remove_dir_all(&side)?;
    // (The release's added `<image_soft_token>`, after the pieces.)
    tok["added_tokens"].as_array_mut().context("tokenizer: added tokens")?.push(json!({
        "id": IMAGE_TOKEN, "content": crate::gemma3_vision::IMAGE_TOKEN, "single_word": false,
        "lstrip": false, "rstrip": false, "normalized": false, "special": true,
    }));
    std::fs::write(dir.join("tokenizer.json"), tok.to_string())?;
    Ok(())
}

fn write_tensors(dir: &Path, config: &Value, tensors: Vec<(String, Vec<usize>, Vec<f32>)>) -> Result<()> {
    std::fs::create_dir_all(dir)?;
    std::fs::write(dir.join("config.json"), config.to_string())?;
    let mut header = serde_json::Map::new();
    let mut data = Vec::new();
    for (name, shape, vals) in tensors {
        let start = data.len();
        data.extend(vals.iter().flat_map(|&x| half::bf16::from_f32(x).to_le_bytes()));
        header.insert(name, json!({"dtype": "BF16", "shape": shape, "data_offsets": [start, data.len()]}));
    }
    let mut head = serde_json::to_vec(&header)?;
    head.resize(head.len().next_multiple_of(8), b' ');
    let mut file = (head.len() as u64).to_le_bytes().to_vec();
    file.extend(head);
    file.extend(data);
    let path = dir.join("model.safetensors");
    std::fs::write(&path, file).with_context(|| path.display().to_string())
}

/// The tiny vocabulary as llama.cpp's converter stores the release's SentencePiece model: the
/// special tokens (control), `<start_of_turn>` / `<end_of_turn>` at the release's ids 105 / 106,
/// user-defined tokens (a newline run and a space run, written with spaces), the 256 byte
/// tokens, `▁`, the letters and some of their pairs with descending scores, then `<unusedN>`
/// control tokens. Added tokens have the converter's score of -1000.
fn vocab(n: usize) -> (Vec<String>, Vec<f32>, Vec<i32>) {
    let mut t: Vec<(String, f32, i32)> = ["<pad>", "<eos>", "<bos>", "<unk>", "<mask>"]
        .iter()
        .map(|s| (s.to_string(), -1000.0, 3))
        .collect();
    t.push(("[multimodal]".into(), -1000.0, 4));
    while t.len() < 105 {
        let i = t.len();
        let name = match i as u32 {
            BOI => "<start_of_image>".to_string(),
            EOI => "<end_of_image>".to_string(),
            _ => format!("<unused{i}>"),
        };
        t.push((name, -1000.0, 3));
    }
    t.push(("<start_of_turn>".into(), -1000.0, 3));
    t.push(("<end_of_turn>".into(), -1000.0, 3));
    t.push(("\n".into(), -1000.0, 4));
    t.push(("\n\n".into(), -1000.0, 4));
    t.push(("  ".into(), -1000.0, 4));
    t.push(("   ".into(), -1000.0, 4));
    for b in 0..=255u8 {
        t.push((format!("<0x{b:02X}>"), 0.0, 6));
    }
    let mut score = -1.0f32;
    let mut normal = |t: &mut Vec<(String, f32, i32)>, s: String| {
        t.push((s, score, 1));
        score -= 1.0;
    };
    normal(&mut t, "\u{2581}".into());
    let letters: Vec<char> = "etaoinshrdlucmfwyp".chars().collect();
    for c in &letters {
        normal(&mut t, c.to_string());
    }
    for a in &letters[..8] {
        normal(&mut t, format!("\u{2581}{a}"));
        for b in &letters[..8] {
            normal(&mut t, format!("{a}{b}"));
        }
    }
    normal(&mut t, "\u{2581}the".into());
    while t.len() < n {
        let i = t.len();
        t.push((format!("<unused{i}>"), -1000.0, 3));
    }
    t.truncate(n);
    (
        t.iter().map(|x| x.0.clone()).collect(),
        t.iter().map(|x| x.1).collect(),
        t.iter().map(|x| x.2).collect(),
    )
}

/// The release's chat template (`tokenizer.chat_template` of llama.cpp's files).
pub const CHAT_TEMPLATE: &str = "{{ bos_token }}\n{%- if messages[0]['role'] == 'system' -%}\n    {%- if messages[0]['content'] is string -%}\n        {%- set first_user_prefix = messages[0]['content'] + '\n\n' -%}\n    {%- else -%}\n        {%- set first_user_prefix = messages[0]['content'][0]['text'] + '\n\n' -%}\n    {%- endif -%}\n    {%- set loop_messages = messages[1:] -%}\n{%- else -%}\n    {%- set first_user_prefix = \"\" -%}\n    {%- set loop_messages = messages -%}\n{%- endif -%}\n{%- for message in loop_messages -%}\n    {%- if (message['role'] == 'user') != (loop.index0 % 2 == 0) -%}\n        {{ raise_exception(\"Conversation roles must alternate user/assistant/user/assistant/...\") }}\n    {%- endif -%}\n    {%- if (message['role'] == 'assistant') -%}\n        {%- set role = \"model\" -%}\n    {%- else -%}\n        {%- set role = message['role'] -%}\n    {%- endif -%}\n    {{ '<start_of_turn>' + role + '\n' + (first_user_prefix if loop.first else \"\") }}\n    {%- if message['content'] is string -%}\n        {{ message['content'] | trim }}\n    {%- elif message['content'] is iterable -%}\n        {%- for item in message['content'] -%}\n            {%- if item['type'] == 'image' -%}\n                {{ '<start_of_image>' }}\n            {%- elif item['type'] == 'text' -%}\n                {{ item['text'] | trim }}\n            {%- endif -%}\n        {%- endfor -%}\n    {%- else -%}\n        {{ raise_exception(\"Invalid content type\") }}\n    {%- endif -%}\n    {{ '<end_of_turn>\n' }}\n{%- endfor -%}\n{%- if add_generation_prompt -%}\n    {{'<start_of_turn>model\n'}}\n{%- endif -%}\n";

/// Writes the checkpoint in `dir` ([`write()`]) as the GGUF file `path`, as llama.cpp's converter
/// (`Gemma3Model` in `conversion/gemma.py`) does: its tensor names, every norm weight with
/// Gemma's `1 +` added in float32, the embedding's rows past the tokenizer's dropped (none
/// here), the text config's keys (the sliding window, the global layers' RoPE base and linear
/// scaling; the local layers' base and the 5:1 pattern are llama.cpp's defaults), and the
/// tokenizer as its SentencePiece vocabulary (`vocab`). `kind`: the ggml format of each
/// matrix by its GGUF name and shape (None: BF16, as the release's weights; the norms are
/// always F32).
pub fn write_gguf(dir: &Path, path: &Path, kind: &dyn Fn(&str, &[usize]) -> Option<crate::ggml::GgmlType>) -> Result<()> {
    use crate::deepseek4::tiny::{Meta, gguf_bytes_as};
    let mut c: Value = serde_json::from_slice(&std::fs::read(dir.join("config.json"))?)?;
    // (A multimodal checkpoint: its text model, as the converter reads it.)
    if c.get("text_config").is_some() {
        c = c["text_config"].clone();
    }
    let n = |k: &str| c[k].as_u64().with_context(|| format!("config: {k}")).map(|v| v as usize);
    let (h, v, nl, inter, hd) = (
        n("hidden_size")?,
        n("vocab_size")?,
        n("num_hidden_layers")?,
        n("intermediate_size")?,
        n("head_dim")?,
    );
    let (nh, nkv) = (n("num_attention_heads")?, n("num_key_value_heads")?);
    let files = crate::safetensors::ModelFiles::open(dir, true)?;
    let prefix = ["model.", "language_model.model.", "model.language_model."]
        .into_iter()
        .find(|p| files.has(&format!("{p}embed_tokens.weight")))
        .context("no text model")?;
    let get = |name: &str| {
        let name = format!("{prefix}{}", name.strip_prefix("model.").unwrap_or(name));
        files.f32(&name).with_context(|| name.clone())
    };
    let plus1 = |name: &str| -> Result<Vec<f32>> { Ok(get(name)?.into_iter().map(|w| w + 1.0).collect()) };
    // (The embedding cut to the tokenizer's pieces, as the converter does: [`MM_VOCAB`] rows
    // of the multimodal model to [`VOCAB`].)
    let v = v.min(VOCAB);
    let mut embed = get("model.embed_tokens.weight")?;
    embed.truncate(v * h);
    let mut t: Vec<(String, Vec<usize>, Vec<f32>)> = vec![
        ("token_embd.weight".into(), vec![v, h], embed),
        ("output_norm.weight".into(), vec![h], plus1("model.norm.weight")?),
    ];
    for l in 0..nl {
        let (b, p) = (format!("blk.{l}."), format!("model.layers.{l}."));
        for (to, from, shape) in [
            ("attn_q", "self_attn.q_proj", vec![nh * hd, h]),
            ("attn_k", "self_attn.k_proj", vec![nkv * hd, h]),
            ("attn_v", "self_attn.v_proj", vec![nkv * hd, h]),
            ("attn_output", "self_attn.o_proj", vec![h, nh * hd]),
            ("ffn_gate", "mlp.gate_proj", vec![inter, h]),
            ("ffn_up", "mlp.up_proj", vec![inter, h]),
            ("ffn_down", "mlp.down_proj", vec![h, inter]),
        ] {
            t.push((format!("{b}{to}.weight"), shape, get(&format!("{p}{from}.weight"))?));
        }
        for (to, from, len) in [
            ("attn_norm", "input_layernorm", h),
            ("post_attention_norm", "post_attention_layernorm", h),
            ("ffn_norm", "pre_feedforward_layernorm", h),
            ("post_ffw_norm", "post_feedforward_layernorm", h),
            ("attn_q_norm", "self_attn.q_norm", hd),
            ("attn_k_norm", "self_attn.k_norm", hd),
        ] {
            t.push((format!("{b}{to}.weight"), vec![len], plus1(&format!("{p}{from}.weight"))?));
        }
    }
    let a = "gemma3";
    let f = |k: &str| c[k].as_f64().unwrap_or(0.0) as f32;
    let (tokens, scores, types) = vocab(v);
    let mut meta: Vec<(String, Meta)> = vec![
        ("general.architecture".into(), Meta::Str(a)),
        ("general.type".into(), Meta::Str("model")),
        (format!("{a}.context_length"), Meta::U32(n("max_position_embeddings")? as u32)),
        (format!("{a}.embedding_length"), Meta::U32(h as u32)),
        (format!("{a}.block_count"), Meta::U32(nl as u32)),
        (format!("{a}.feed_forward_length"), Meta::U32(inter as u32)),
        (format!("{a}.attention.head_count"), Meta::U32(nh as u32)),
        (format!("{a}.attention.layer_norm_rms_epsilon"), Meta::F32(f("rms_norm_eps"))),
        (format!("{a}.attention.key_length"), Meta::U32(hd as u32)),
        (format!("{a}.attention.value_length"), Meta::U32(hd as u32)),
        (format!("{a}.rope.freq_base"), Meta::F32(f("rope_theta"))),
        (format!("{a}.attention.sliding_window"), Meta::U32(n("sliding_window")? as u32)),
        (format!("{a}.attention.head_count_kv"), Meta::U32(nkv as u32)),
    ];
    if let Some(factor) = c["rope_scaling"]["factor"].as_f64() {
        meta.push((format!("{a}.rope.scaling.type"), Meta::Str("linear")));
        meta.push((format!("{a}.rope.scaling.factor"), Meta::F32(factor as f32)));
    }
    meta.extend([
        ("tokenizer.ggml.model".into(), Meta::Str("llama")),
        ("tokenizer.ggml.pre".into(), Meta::Str("default")),
        ("tokenizer.ggml.tokens".into(), Meta::Strs(tokens)),
        ("tokenizer.ggml.scores".into(), Meta::F32s(scores)),
        ("tokenizer.ggml.token_type".into(), Meta::I32s(types)),
        ("tokenizer.ggml.bos_token_id".into(), Meta::U32(2)),
        ("tokenizer.ggml.eos_token_id".into(), Meta::U32(1)),
        ("tokenizer.ggml.unknown_token_id".into(), Meta::U32(3)),
        ("tokenizer.ggml.padding_token_id".into(), Meta::U32(0)),
        ("tokenizer.ggml.add_bos_token".into(), Meta::Bool(true)),
        ("tokenizer.ggml.add_eos_token".into(), Meta::Bool(false)),
        ("tokenizer.chat_template".into(), Meta::Str(CHAT_TEMPLATE)),
        ("tokenizer.ggml.add_space_prefix".into(), Meta::Bool(false)),
    ]);
    let meta: Vec<(&str, Meta)> = meta
        .iter_mut()
        .map(|(k, v)| (k.as_str(), std::mem::replace(v, Meta::Bool(false))))
        .collect();
    let kind = |name: &str, shape: &[usize]| {
        if shape.len() < 2 {
            None
        } else {
            Some(kind(name, shape).unwrap_or(crate::ggml::GgmlType::BF16))
        }
    };
    std::fs::write(path, gguf_bytes_as(&meta, &t, &kind)).with_context(|| path.display().to_string())
}

/// Writes the tower of the multimodal checkpoint in `dir` ([`write_mm`]) as llama.cpp's
/// converter writes Gemma 3's `mmproj` file (`Gemma3VisionModel`): its tensor names, the patch
/// and position embeddings in float32 and the projection in float16 (its
/// `tensor_force_quant`), the rest BF16 as stored, the soft-token norm with its `1 +` added,
/// the `clip.vision.*` keys (the pooling factor only when it is not 4).
pub fn write_mmproj(dir: &Path, path: &Path) -> Result<()> {
    write_mmproj_with(dir, path, false)
}

/// [`write_mmproj`]; `legacy`: the MLP's matrices named as llama.cpp's first converter of
/// these files (`gemma3_convert_encoder_to_gguf.py`, ggml-org's files) names them, `ffn_down`
/// the first and `ffn_up` the second.
pub fn write_mmproj_with(dir: &Path, path: &Path, legacy: bool) -> Result<()> {
    use crate::deepseek4::tiny::{Meta, gguf_bytes_as};
    use crate::ggml::GgmlType;
    let c: Value = serde_json::from_slice(&std::fs::read(dir.join("config.json"))?)?;
    let v = &c["vision_config"];
    let n = |k: &str| v[k].as_u64().with_context(|| format!("vision_config: {k}")).map(|x| x as usize);
    let files = crate::safetensors::ModelFiles::open(dir, true)?;
    let (tower, proj) = if files.has("model.vision_tower.vision_model.post_layernorm.weight") {
        ("model.vision_tower.vision_model.", "model.multi_modal_projector.")
    } else {
        ("vision_tower.vision_model.", "multi_modal_projector.")
    };
    let mut t: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
    for name in files.names() {
        let (gguf, plus1) = if let Some(r) = name.strip_prefix(tower) {
            let ours = (0..n("num_hidden_layers")?)
                .flat_map(|l| {
                    [
                        "layer_norm1",
                        "layer_norm2",
                        "mlp.fc1",
                        "mlp.fc2",
                        "self_attn.q_proj",
                        "self_attn.k_proj",
                        "self_attn.v_proj",
                        "self_attn.out_proj",
                    ]
                    .into_iter()
                    .map(move |m| (l, m))
                })
                .chain(std::iter::once((usize::MAX, "")))
                .find_map(|(l, m)| {
                    let base = format!("encoder.layers.{l}.{m}.");
                    let gg = match m {
                        "layer_norm1" => "ln1",
                        "layer_norm2" => "ln2",
                        "mlp.fc1" if legacy => "ffn_down",
                        "mlp.fc2" if legacy => "ffn_up",
                        "mlp.fc1" => "ffn_up",
                        "mlp.fc2" => "ffn_down",
                        "self_attn.q_proj" => "attn_q",
                        "self_attn.k_proj" => "attn_k",
                        "self_attn.v_proj" => "attn_v",
                        _ => "attn_out",
                    };
                    r.strip_prefix(&base).map(|sfx| format!("v.blk.{l}.{gg}.{sfx}"))
                });
            let top = match r {
                "embeddings.patch_embedding.weight" => Some("v.patch_embd.weight".to_string()),
                "embeddings.patch_embedding.bias" => Some("v.patch_embd.bias".into()),
                "embeddings.position_embedding.weight" => Some("v.position_embd.weight".into()),
                "post_layernorm.weight" => Some("v.post_ln.weight".into()),
                "post_layernorm.bias" => Some("v.post_ln.bias".into()),
                _ => ours,
            };
            (top.with_context(|| format!("tower tensor {name}"))?, false)
        } else if let Some(r) = name.strip_prefix(proj) {
            match r {
                "mm_input_projection_weight" => ("mm.input_projection.weight".to_string(), false),
                "mm_soft_emb_norm.weight" => ("mm.soft_emb_norm.weight".to_string(), true),
                _ => anyhow::bail!("projector tensor {name}"),
            }
        } else {
            continue;
        };
        let mut vals = files.f32(name)?;
        if plus1 {
            vals.iter_mut().for_each(|w| *w += 1.0);
        }
        t.push((gguf, files.info(name).unwrap().shape.clone(), vals));
    }
    t.sort_by(|a, b| a.0.cmp(&b.0));
    let image_size = n("image_size")?;
    let patch = n("patch_size")?;
    let per_side = (c["mm_tokens_per_image"].as_u64().context("mm_tokens_per_image")? as usize).isqrt();
    let mut meta: Vec<(&str, Meta)> = vec![
        ("general.architecture", Meta::Str("clip")),
        ("general.type", Meta::Str("clip-vision")),
        ("clip.projector_type", Meta::Str(crate::gemma3_vision::PROJECTOR)),
        ("clip.has_vision_encoder", Meta::Bool(true)),
        ("clip.vision.image_size", Meta::U32(image_size as u32)),
        ("clip.vision.patch_size", Meta::U32(patch as u32)),
        ("clip.vision.embedding_length", Meta::U32(n("hidden_size")? as u32)),
        ("clip.vision.feed_forward_length", Meta::U32(n("intermediate_size")? as u32)),
        (
            "clip.vision.projection_dim",
            Meta::U32(c["text_config"]["hidden_size"].as_u64().unwrap_or(0) as u32),
        ),
        ("clip.vision.block_count", Meta::U32(n("num_hidden_layers")? as u32)),
        ("clip.vision.attention.head_count", Meta::U32(n("num_attention_heads")? as u32)),
        (
            "clip.vision.attention.layer_norm_epsilon",
            Meta::F32(v["layer_norm_eps"].as_f64().unwrap_or(1e-6) as f32),
        ),
        ("clip.vision.image_mean", Meta::F32s(vec![0.5; 3])),
        ("clip.vision.image_std", Meta::F32s(vec![0.5; 3])),
        ("clip.use_gelu", Meta::Bool(true)),
    ];
    // (The pooling, only when not 4: the release's 64 patches a side into 16.)
    let factor = image_size / patch / per_side.max(1);
    if factor != 4 {
        meta.push(("clip.vision.projector.scale_factor", Meta::U32(factor as u32)));
    }
    let kind = |name: &str, shape: &[usize]| match name {
        "v.patch_embd.weight" | "v.position_embd.weight" => None,
        "mm.input_projection.weight" => Some(GgmlType::F16),
        _ if shape.len() >= 2 => Some(GgmlType::BF16),
        _ => None,
    };
    std::fs::write(path, gguf_bytes_as(&meta, &t, &kind)).with_context(|| path.display().to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ggml::GgmlType;
    use crate::model::{Model, Quant};
    use crate::safetensors::ModelFiles;

    /// The logits of 40 tokens in one pass (the window is 16), then of 8 greedy one-token steps.
    fn logits(path: &Path) -> Vec<f32> {
        let files = ModelFiles::open(path, true).unwrap();
        let m = Model::load(crate::config::TextConfig::load(path).unwrap(), &files, Quant::Bf16).unwrap();
        let ids: Vec<u32> = (0..40u32).map(|i| (i * 37 + 5) % VOCAB as u32).collect();
        let mut s = m.new_session();
        let mut l = m.forward(&mut s, &ids);
        let mut out = l.clone();
        for _ in 0..8 {
            l = m.forward(&mut s, &[crate::sampler::argmax(&l)]);
            out.extend(&l);
        }
        out
    }

    /// llama.cpp's `gemma3` file of the checkpoint reads as the checkpoint: its config (the 5:1
    /// pattern, the global layers' RoPE scaling, the query scale), the norms with their `1 +`
    /// taken as stored, the same logits bit for bit with bf16 weights; Q8_0 weights near them.
    #[test]
    fn a_gguf_file_runs_as_the_checkpoint() {
        let dir = crate::testdir::path("gemma3-gguf-tiny");
        write(&dir, &config(json!({}))).unwrap();
        let gguf = dir.join("gguf").join("tiny-BF16.gguf");
        std::fs::create_dir_all(gguf.parent().unwrap()).unwrap();
        write_gguf(&dir, &gguf, &|_, _| None).unwrap();
        let (a, b) = (
            crate::config::TextConfig::load(&dir).unwrap(),
            crate::config::TextConfig::load(&gguf).unwrap(),
        );
        assert!(b.gemma3 && b.gemma3_gguf && b.norm_offset() == 0.0 && a.norm_offset() == 1.0);
        assert_eq!(a.layer_types, b.layer_types);
        assert_eq!(b.layer_types.as_ref().unwrap()[5], "full_attention");
        assert_eq!(
            (a.sliding_window, a.head_dim, a.query_scale()),
            (b.sliding_window, b.head_dim, b.query_scale())
        );
        for sliding in [false, true] {
            let (x, y) = (a.rope_spec(sliding), b.rope_spec(sliding));
            assert_eq!((x.theta, x.factor, x.proportion), (y.theta, y.factor, y.proportion));
        }
        assert_eq!(b.rope_spec(false).factor, 8.0);
        assert_eq!(crate::config::load_eos_ids(&gguf), vec![1, 106]);
        let want = logits(&dir);
        let top = want.iter().fold(0f32, |m, x| m.max(x.abs()));
        assert!(top > 1.0, "degenerate logits");
        assert!(want == logits(&gguf), "BF16 GGUF: not the checkpoint's logits");
        let q8 = dir.join("q8").join("tiny-Q8_0.gguf");
        std::fs::create_dir_all(q8.parent().unwrap()).unwrap();
        write_gguf(&dir, &q8, &|_, _| Some(GgmlType::Q8_0)).unwrap();
        let got = logits(&q8);
        let worst = want.iter().zip(&got).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
        assert!(worst < 0.05 * top, "Q8_0 GGUF: {worst} of {top}");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// The 45 x 30 picture of the reference run (a PNG of these pixels).
    fn picture() -> Vec<u8> {
        (0..30usize)
            .flat_map(|y| {
                (0..45usize).flat_map(move |x| [((x * 7 + y * 3) % 256) as u8, ((x * y) % 256) as u8, ((x + 10 * y) % 256) as u8])
            })
            .collect()
    }

    /// The reference run's prompt: a few tokens, the image as the processor expands it (a blank
    /// line, `<start_of_image>`, the placeholders, `<end_of_image>`, a blank line), a few more.
    fn image_prompt(image: u32) -> Vec<u32> {
        let mut ids = vec![2, 105, 300, 301, 107, 108, BOI];
        ids.extend([image; IMAGE_TOKENS]);
        ids.extend([EOI, 108, 310, 320, 330, 340, 350, 106, 107, 105, 360]);
        ids
    }

    /// The soft tokens of [`picture`] and the logits `[t, vocab]` of [`image_prompt`] with them
    /// (`edit`: changes them, to see what depends on them), the tower from `tower`; the logits
    /// of the first [`VOCAB`] ids.
    fn image_logits(model: &Path, tower: &Path, edit: &dyn Fn(&mut [f32])) -> (Vec<f32>, Vec<f32>) {
        use crate::gemma3_vision::{Gemma3Vision, Gemma3VisionConfig, open_mmproj};
        let files = ModelFiles::open(model, true).unwrap();
        let cfg = crate::config::TextConfig::load(model).unwrap();
        let (h, vocab) = (cfg.hidden_size, cfg.vocab_size);
        let m = Model::load(cfg, &files, Quant::Bf16).unwrap();
        let (vc, side) = match tower.extension().is_some_and(|e| e == "gguf") {
            true => (
                Gemma3VisionConfig::from_mmproj(tower, model).unwrap(),
                Some(open_mmproj(tower).unwrap()),
            ),
            false => (Gemma3VisionConfig::load(tower).unwrap().unwrap(), None),
        };
        let gguf = model.extension().is_some_and(|e| e == "gguf");
        assert_eq!(vc.image_token_id, if gguf { GGUF_IMAGE_TOKEN } else { IMAGE_TOKEN });
        let v = Gemma3Vision::load(vc, side.as_ref().unwrap_or(&files), h).unwrap();
        let mut soft = v.encode(&v.preprocess(&picture(), 45, 30).unwrap());
        edit(&mut soft);
        let ids = image_prompt(v.cfg.image_token_id);
        let mm: Vec<(usize, &[f32])> = (0..IMAGE_TOKENS).map(|k| (7 + k, &soft[k * h..(k + 1) * h])).collect();
        let hs = m.forward_hidden_mm(&mut m.new_session(), &ids, &mm);
        let logits = m.logits(&hs, ids.len());
        let logits = logits.chunks(vocab).flat_map(|r| r[..VOCAB].to_vec()).collect();
        (soft, logits)
    }

    /// transformers' `Gemma3ForConditionalGeneration` in float32 on the tiny checkpoint and
    /// the picture (`tools/ref_gemma3_vision.py`, transformers 5.27.1, Pillow 13): its soft
    /// tokens and logits, from either checkpoint layout and from the GGUF file with the
    /// `mmproj` file (its projection in float16). The logits of the image's tokens are those of
    /// the image blocks' bidirectional attention: the plain causal mask gives others (the
    /// image's first token's, 0.68 away).
    #[test]
    fn matches_transformers_with_an_image() {
        let base = crate::testdir::path("gemma3-tiny-vision-ref");
        let (google, hf, gdir) = (base.join("google"), base.join("hf"), base.join("gguf"));
        write_mm(&google, &config_mm(json!({})), Layout::Google).unwrap();
        write_mm(&hf, &config_mm(json!({})), Layout::Hf).unwrap();
        std::fs::create_dir_all(&gdir).unwrap();
        let (gguf, mmproj) = (gdir.join("tiny-BF16.gguf"), gdir.join("mmproj-tiny.gguf"));
        write_gguf(&google, &gguf, &|_, _| None).unwrap();
        write_mmproj(&google, &mmproj).unwrap();
        // (The first files' names of the MLP's matrices, in a folder of its own.)
        let ldir = base.join("legacy");
        std::fs::create_dir_all(&ldir).unwrap();
        let (lgguf, legacy) = (ldir.join("tiny-BF16.gguf"), ldir.join("mmproj-legacy.gguf"));
        std::fs::copy(&gguf, &lgguf).unwrap();
        write_mmproj_with(&google, &legacy, true).unwrap();
        // (Positions: `<start_of_image>`, the first and last soft tokens, `<end_of_image>`, the
        // blank line after it, the last token; vocabulary ids 0, 105, 300, 1310, 1499.)
        let want: [(usize, [f32; 5]); 6] = [
            (6, [0.056355, -0.77766, 0.928896, -0.292966, -0.293272]),
            (7, [0.267535, -0.201485, 0.09192, 0.225618, 0.290547]),
            (22, [-0.023468, 0.066822, 0.093871, 0.04573, 0.716058]),
            (23, [-0.414966, 0.18421, -0.035338, 0.588787, 0.636868]),
            (24, [-0.433745, 0.588969, 0.580728, 1.12366, 0.412198]),
            (33, [-0.06848, -0.266029, 0.66183, 1.647161, 0.592615]),
        ];
        let causal_7 = [-0.280363, -0.310792, 0.098258, 0.904096, -0.332944];
        let soft_head = [-0.215226, -1.099763, 1.08466, -0.390108];
        let soft_tail = [0.17061, 0.845665, -0.890927, 0.197569];
        for (model, tower) in [(&google, &google), (&hf, &hf), (&gguf, &mmproj), (&lgguf, &legacy)] {
            let (soft, logits) = image_logits(model, tower, &|_| {});
            let close = |a: &[f32], b: &[f32], tol: f32| a.iter().zip(b).all(|(x, y)| (x - y).abs() <= tol);
            assert!(
                close(&soft[..4], &soft_head, 2e-6),
                "{}: soft tokens {:?}",
                model.display(),
                &soft[..4]
            );
            assert!(close(&soft[soft.len() - 4..], &soft_tail, 2e-6), "{}: soft tokens", model.display());
            for (p, w) in &want {
                let got: Vec<f32> = [0, 105, 300, 1310, 1499].iter().map(|&i| logits[p * VOCAB + i]).collect();
                assert!(close(&got, w, 1e-5), "{}: position {p}: {got:?} for {w:?}", model.display());
            }
            let first: Vec<f32> = [0, 105, 300, 1310, 1499].iter().map(|&i| logits[7 * VOCAB + i]).collect();
            assert!(!close(&first, &causal_7, 0.1), "the causal mask's logits");
        }
        std::fs::remove_dir_all(&base).unwrap();
    }

    /// An image's soft tokens see the whole image on the global layers and on the sliding ones
    /// (Gemma 3's mask, unlike Gemma 4's sliding-only one): changing the last soft token changes
    /// what the first one gives, and nothing before the image.
    #[test]
    fn image_tokens_see_each_other_on_every_layer() {
        for kind in ["full_attention", "sliding_attention"] {
            let dir = crate::testdir::path(&format!("gemma3-tiny-vision-mask-{kind}"));
            write_mm(
                &dir,
                &config_mm(json!({"num_hidden_layers": 2, "layer_types": [kind, kind]})),
                Layout::Google,
            )
            .unwrap();
            let (_, a) = image_logits(&dir, &dir, &|_| {});
            let (_, b) = image_logits(&dir, &dir, &|s| {
                let n = s.len();
                s[n - HIDDEN..].iter_mut().for_each(|v| *v = -*v);
            });
            let row = |l: &[f32], p: usize| l[p * VOCAB..(p + 1) * VOCAB].to_vec();
            let moved = |p: usize| row(&a, p).iter().zip(row(&b, p)).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
            assert!(moved(6) == 0.0, "{kind}: a token before the image moved by {}", moved(6));
            assert!(
                moved(7) > 1e-3,
                "{kind}: the first soft token does not see the last one ({})",
                moved(7)
            );
            std::fs::remove_dir_all(&dir).unwrap();
        }
    }

    /// The vocabulary as transformers converts the SentencePiece model: user-defined tokens
    /// with `▁` for their spaces, merges by score, then longer left and right parts first;
    /// the control tokens but `<mask>` and `<unusedN>` special.
    #[test]
    fn the_tokenizer_is_transformers_conversion() {
        let dir = crate::testdir::path("gemma3-gguf-tok");
        write(&dir, &config(json!({"num_hidden_layers": 1}))).unwrap();
        let gguf = dir.join("gguf").join("tiny.gguf");
        std::fs::create_dir_all(gguf.parent().unwrap()).unwrap();
        write_gguf(&dir, &gguf, &|_, _| None).unwrap();
        let h = crate::gguf::header(&gguf).unwrap();
        let j = h.tokenizer_json().unwrap();
        let merges: Vec<(String, String)> = serde_json::from_value(j["model"]["merges"].clone()).unwrap();
        let s = |a: &str, b: &str| (a.replace(' ', "\u{2581}"), b.replace(' ', "\u{2581}"));
        assert_eq!(merges[..4], [s("  ", " "), s(" ", "  "), s("\n", "\n"), s(" ", " ")]);
        assert_eq!(j["model"]["vocab"]["\u{2581}\u{2581}"], 109);
        let special = |id: u64| j["added_tokens"].as_array().unwrap().iter().find(|t| t["id"] == id).unwrap()["special"].clone();
        assert_eq!(
            [
                special(1),
                special(4),
                special(5),
                special(6),
                special(105),
                special(106),
                special(107)
            ],
            [true, false, false, false, true, true, false].map(serde_json::Value::Bool)
        );
        let tok = h.tokenizer().unwrap();
        let ids = tok.encode("<start_of_turn>user\nthe  that", false).unwrap();
        let ids = ids.get_ids();
        assert_eq!(&ids[..1], &[105]);
        assert!(ids.contains(&107) && ids.contains(&109), "{ids:?}");
        assert_eq!(tok.decode(ids, false).unwrap(), "<start_of_turn>user\nthe  that");
        assert_eq!(tok.decode(ids, true).unwrap(), "user\nthe  that");
        // (The template's `<bos>`, and a plain encoding's.)
        assert_eq!(tok.encode("a", true).unwrap().get_ids()[0], 2);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Several images through the tower in one call get the soft tokens each gets alone.
    #[test]
    fn images_together_are_the_images_alone() {
        use crate::gemma3_vision::{Gemma3Vision, Gemma3VisionConfig};
        let dir = crate::testdir::path("gemma3-tiny-vision-many");
        write_mm(&dir, &config_mm(json!({})), Layout::Hf).unwrap();
        let files = ModelFiles::open(&dir, true).unwrap();
        let h = crate::config::TextConfig::load(&dir).unwrap().hidden_size;
        let v = Gemma3Vision::load(Gemma3VisionConfig::load(&dir).unwrap().unwrap(), &files, h).unwrap();
        let pic = picture();
        let flipped: Vec<u8> = pic.iter().rev().copied().collect();
        let imgs = [
            v.preprocess(&pic, 45, 30).unwrap(),
            v.preprocess(&flipped, 45, 30).unwrap(),
            v.preprocess(&pic, 30, 45).unwrap(),
        ];
        let alone: Vec<Vec<f32>> = imgs.iter().map(|i| v.encode(i)).collect();
        assert_ne!(alone[0], alone[1]);
        assert_eq!(v.encode_many(&imgs.iter().collect::<Vec<_>>()), alone);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
