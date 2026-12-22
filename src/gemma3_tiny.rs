//! A tiny random Gemma 3 checkpoint as transformers saves one (`config.json`, `model.safetensors`
//! in bf16 with its tensor names: noise from a fixed-seed generator, deterministic, meaningless)
//! and the same model as llama.cpp's converter writes a `gemma3` GGUF file ([`write_gguf`]), for
//! tests that check the GGUF path against the safetensors one without a real model.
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
    std::fs::create_dir_all(dir)?;
    std::fs::write(dir.join("config.json"), config.to_string())?;
    let mut header = serde_json::Map::new();
    let mut data = Vec::new();
    for (name, shape, vals) in tensors(config) {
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
        t.push((format!("<unused{i}>"), -1000.0, 3));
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
    let c: Value = serde_json::from_slice(&std::fs::read(dir.join("config.json"))?)?;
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
    let get = |name: &str| files.f32(name).with_context(|| name.to_string());
    let plus1 = |name: &str| -> Result<Vec<f32>> { Ok(get(name)?.into_iter().map(|w| w + 1.0).collect()) };
    let mut t: Vec<(String, Vec<usize>, Vec<f32>)> = vec![
        ("token_embd.weight".into(), vec![v, h], get("model.embed_tokens.weight")?),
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
}
