//! Tiny random DeepSeek V4 and V4.1 checkpoints in DeepSeek's naming (float32 noise from a
//! fixed-seed generator: deterministic, meaningless), for tests that run the model without a
//! real one and without Python ([`write_v4`], [`write_v41`]), and, with a byte-level
//! `tokenizer.json` carrying the chat format's tokens, through the engine and the server
//! ([`write_chat`]). `tools/deepseek4_tiny.py` makes checkpoints checked against DeepSeek's
//! code; these only need to run.
//!
//! - V4 ([`v4_json`]): four layers of 16 (2 heads of 8, a window of 4) with a hash layer, a CSA
//!   layer (rate 4) whose indexer chooses, a heavily compressed layer (rate 8) and a window-only
//!   one; 4 experts of which 2 per token.
//! - V4.1 ([`v41_json`]): six layers with key sources at rates 2 and 1, an index layer on another
//!   layer's keys, candidate blocks from layer 3 used by layer 4, engram lookups before two
//!   layers.
//! - V4.1 with a vision tower ([`write_chat_vision`], [`vision_json`]): a ViT of two layers, 16
//!   wide, on patches of 2 pixels merged 3 x 3 (one cell per 6 x 6 pixels), at most 40 positions
//!   an image; [`write_mmproj`] writes the same tower as llama.cpp's `mmproj` file.

use crate::config::DeepSeek4Config;
use anyhow::{Context, Result, bail};
use serde_json::{Value, json};
use std::path::Path;

/// The chat format's tokens, from id [`SPECIAL_BASE`] in [`write_chat`]'s tokenizer.
pub const SPECIAL: [&str; 7] = [
    "<｜begin▁of▁sentence｜>",
    "<｜end▁of▁sentence｜>",
    "<｜User｜>",
    "<｜Assistant｜>",
    "<｜System｜>",
    "<think>",
    "</think>",
];
/// What V4.1's format marks besides (the tags of tool calls, the grounding tags of a past
/// reply), after [`SPECIAL`] in [`write_chat`]'s tokenizer: a control token the tokenizer lacks
/// is an error ([`crate::chat::Prompt::encode`]).
pub const MARKED: [&str; 9] = [
    "｜DSML｜",
    "<｜/polygon｜>",
    "<｜polygon｜>",
    "<｜/point｜>",
    "<｜point｜>",
    "<｜/box｜>",
    "<｜box｜>",
    "<｜/ref｜>",
    "<｜ref｜>",
];
/// The id of the first special token.
pub const SPECIAL_BASE: u32 = 256;
/// The vocabulary of [`write_chat`]'s checkpoints: the bytes, [`SPECIAL`] and [`MARKED`].
pub const CHAT_VOCAB: usize = 256 + SPECIAL.len() + MARKED.len();
/// The id of the image placeholder ([`crate::deepseek41_vision::IMAGE_PLACEHOLDER`]) in
/// [`write_chat_vision`]'s tokenizer, after [`SPECIAL`] and [`MARKED`].
pub const IMAGE_TOKEN: u32 = CHAT_VOCAB as u32;

/// The `config.json` of the tiny V4 model; `over`: keys replaced.
pub fn v4_json(over: Value) -> Value {
    let ratios = [0usize, 4, 8, 0];
    let mut c = json!({
        "model_type": "deepseek_v4",
        "hidden_size": 16, "num_hidden_layers": ratios.len(), "num_attention_heads": 2, "head_dim": 8,
        "qk_rope_head_dim": 4, "q_lora_rank": 8, "o_groups": 2, "o_lora_rank": 4, "vocab_size": 32,
        "n_routed_experts": 4, "n_shared_experts": 1, "num_experts_per_tok": 2, "moe_intermediate_size": 8,
        "routed_scaling_factor": 1.5, "swiglu_limit": 1.5, "num_hash_layers": 1, "sliding_window": 4,
        "compress_ratios": ratios, "index_n_heads": 2, "index_head_dim": 8, "index_topk": 2
    });
    for (k, v) in over.as_object().into_iter().flatten() {
        c[k] = v.clone();
    }
    c
}

/// The `config.json` of the tiny V4.1 model; `over`: keys of `text_config` replaced.
pub fn v41_json(over: Value) -> Value {
    let mut c = json!({
        "model_type": "deepseek_v41",
        "text_config": {
            "hidden_size": 16, "num_hidden_layers": 6, "num_attention_heads": 2, "head_dim": 8,
            "qk_rope_head_dim": 4, "q_lora_rank": 8, "o_groups": 2, "o_lora_rank": 4, "vocab_size": 32,
            "n_routed_experts": 4, "n_shared_experts": 1, "num_experts_per_tok": 2, "moe_intermediate_size": 8,
            "routed_scaling_factor": 1.5, "swiglu_limit": 1.5, "sliding_window": 4, "rms_norm_eps": 1e-20,
            "compress_ratios": [0, 2, 2, 1, 1, 0], "kv_source_layer_ids": [1, 3],
            "index_source_layer_ids": [1, 2, 3, 4], "index_n_heads": 8, "index_head_dim": 8, "index_topk": 2,
            "candidate_source_layer_id": 3, "candidate_topk_blocks": 2, "candidate_block_size": 2,
            "engram_layer_ids": [1, 3], "engram_max_ngram_size": 3, "engram_vocab_size": 20,
            "engram_n_heads": 2, "engram_head_dim": 4, "engram_pad_token_id": 2,
            "engram_multipliers": [[7, 11, 13], [17, 19, 23]],
            "engram_token_map": (0..32).map(|i| i % 20).collect::<Vec<i32>>(),
        }
    });
    for (k, v) in over.as_object().into_iter().flatten() {
        c["text_config"][k] = v.clone();
    }
    c
}

/// A deterministic uniform generator in [-1, 1).
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 40) as f32 / (1u64 << 23) as f32 - 1.0
    }
}

/// Tensors being written: name, dtype, shape, little-endian bytes.
struct Tensors {
    list: Vec<(String, &'static str, Vec<usize>, Vec<u8>)>,
    rng: Rng,
}

impl Tensors {
    /// `scale` times uniform noise, plus `bias`.
    fn add(&mut self, name: String, shape: &[usize], scale: f32, bias: f32) {
        let n: usize = shape.iter().product();
        let bytes = (0..n).flat_map(|_| (bias + scale * self.rng.next()).to_le_bytes()).collect();
        self.list.push((name, "F32", shape.to_vec(), bytes));
    }

    /// A matrix of MXFP4 values: random E2M1 codes, exponents that put the values' size near
    /// that of `scale` times uniform noise. `packed`: as compressed-tensors MXFP4
    /// (`.weight_packed` / `.weight_scale`, the routed experts of DeepSeek's releases); else the
    /// same values as floats (`.weight`), which no kernel rounds.
    fn add_mxfp4(&mut self, base: String, n_out: usize, n_in: usize, scale: f32, packed: bool) {
        const VALUES: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
        assert!(n_in.is_multiple_of(32), "MXFP4 rows are whole blocks of 32");
        let byte = |r: &mut Rng| ((r.next() + 1.0) * 128.0).min(255.0) as u8;
        let codes: Vec<u8> = (0..n_out * n_in / 2).map(|_| byte(&mut self.rng)).collect();
        // (The codes' values have a root mean square of 2.9, the noise's is scale / sqrt(3).)
        let e = 127 + (scale / 5.0).log2().round() as i32;
        let exps: Vec<u8> = (0..n_out * n_in / 32)
            .map(|_| (e + byte(&mut self.rng) as i32 % 3 - 1) as u8)
            .collect();
        if packed {
            self.list
                .push((format!("{base}.weight_packed"), "U8", vec![n_out, n_in / 2], codes));
            self.list.push((format!("{base}.weight_scale"), "U8", vec![n_out, n_in / 32], exps));
            return;
        }
        let bytes = (0..n_out * n_in)
            .flat_map(|i| {
                let c = (codes[i / 2] >> (4 * (i % 2))) & 0xF;
                let v = VALUES[(c & 7) as usize] * 2f32.powi(exps[i / 32] as i32 - 127);
                (if c & 8 != 0 { -v } else { v }).to_le_bytes()
            })
            .collect();
        self.list.push((format!("{base}.weight"), "F32", vec![n_out, n_in], bytes));
    }

    fn write(self, dir: &Path) -> Result<()> {
        let mut head = serde_json::Map::new();
        let mut data = Vec::new();
        for (name, dtype, shape, bytes) in self.list {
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
        std::fs::create_dir_all(dir).with_context(|| dir.display().to_string())?;
        let path = dir.join("model.safetensors");
        std::fs::write(&path, file).with_context(|| path.display().to_string())
    }
}

/// A matrix's noise scale: unit-variance outputs for unit-variance inputs, times `gain`.
fn mat(fan_in: usize, gain: f32) -> f32 {
    gain * (3.0 / fan_in as f32).sqrt()
}

/// The parts every layer of both versions has: norms, hyper-connections, the attention's
/// projections and sink.
fn common_layer(t: &mut Tensors, c: &DeepSeek4Config, p: &str) {
    let (h, nh, hd, ql) = (c.hidden_size, c.num_attention_heads, c.head_dim, c.q_lora_rank);
    let (g, r, hc) = (c.o_groups, c.o_lora_rank, c.hc_mult);
    let mix = (2 + hc) * hc;
    for part in ["attn", "ffn"] {
        t.add(format!("{p}{part}_norm.weight"), &[h], 0.2, 1.0);
        t.add(format!("{p}hc_{part}_fn"), &[mix, hc * h], mat(hc * h, 4.0), 0.0);
        t.add(format!("{p}hc_{part}_base"), &[mix], 0.5, 0.0);
        t.add(format!("{p}hc_{part}_scale"), &[3], 0.25, 0.75);
    }
    t.add(format!("{p}attn.wq_a.weight"), &[ql, h], mat(h, 2.0), 0.0);
    t.add(format!("{p}attn.q_norm.weight"), &[ql], 0.2, 1.0);
    t.add(format!("{p}attn.wq_b.weight"), &[nh * hd, ql], mat(ql, 2.0), 0.0);
    t.add(format!("{p}attn.wkv.weight"), &[hd, h], mat(h, 2.0), 0.0);
    t.add(format!("{p}attn.kv_norm.weight"), &[hd], 0.2, 1.0);
    t.add(format!("{p}attn.wo_a.weight"), &[g * r, nh * hd / g], mat(nh * hd / g, 1.0), 0.0);
    t.add(format!("{p}attn.wo_b.weight"), &[h, g * r], mat(g * r, 1.0), 0.0);
    t.add(format!("{p}attn.attn_sink"), &[nh], 1.0, 0.0);
}

/// The routed and shared experts of a layer (`mxfp4`: the routed ones hold MXFP4 values, packed
/// or as floats, see [`Tensors::add_mxfp4`]).
fn experts(t: &mut Tensors, c: &DeepSeek4Config, p: &str, mxfp4: Option<bool>) {
    let (h, ne, mi) = (c.hidden_size, c.n_routed_experts, c.moe_intermediate_size);
    for e in 0..if mxfp4.is_some() { ne } else { 0 } {
        let packed = mxfp4 == Some(true);
        t.add_mxfp4(format!("{p}ffn.experts.{e}.w1"), mi, h, mat(h, 2.0), packed);
        t.add_mxfp4(format!("{p}ffn.experts.{e}.w3"), mi, h, mat(h, 2.0), packed);
        t.add_mxfp4(format!("{p}ffn.experts.{e}.w2"), h, mi, mat(mi, 1.0), packed);
    }
    let routed = (0..if mxfp4.is_some() { 0 } else { ne }).map(|e| format!("experts.{e}"));
    for e in routed.chain(["shared_experts".to_string()]) {
        t.add(format!("{p}ffn.{e}.w1.weight"), &[mi, h], mat(h, 2.0), 0.0);
        t.add(format!("{p}ffn.{e}.w3.weight"), &[mi, h], mat(h, 2.0), 0.0);
        t.add(format!("{p}ffn.{e}.w2.weight"), &[h, mi], mat(mi, 1.0), 0.0);
    }
}

fn top(t: &mut Tensors, c: &DeepSeek4Config) {
    let (h, v) = (c.hidden_size, c.vocab_size);
    t.add("embed.weight".into(), &[v, h], 1.7, 0.0);
    t.add("head.weight".into(), &[v, h], mat(h, 4.0), 0.0);
    t.add("norm.weight".into(), &[h], 0.2, 1.0);
}

/// Writes the tiny V4 model of `v4_json(over)` into `dir` (`config.json`,
/// `model.safetensors`) and returns its config.
pub fn write_v4(dir: &Path, over: Value) -> Result<DeepSeek4Config> {
    let json = v4_json(over);
    let c = DeepSeek4Config::from_json(json.clone())?;
    let (h, hc, v, ne, k) = (c.hidden_size, c.hc_mult, c.vocab_size, c.n_routed_experts, c.num_experts_per_tok);
    let (ni, di, hd, ql) = (c.index_n_heads, c.index_head_dim, c.head_dim, c.q_lora_rank);
    let mut t = Tensors {
        list: Vec::new(),
        rng: Rng(0x5eed),
    };
    top(&mut t, &c);
    t.add("hc_head_fn".into(), &[hc, hc * h], mat(hc * h, 4.0), 0.0);
    t.add("hc_head_base".into(), &[hc], 0.5, 0.0);
    t.add("hc_head_scale".into(), &[1], 0.25, 0.75);
    for l in 0..c.num_hidden_layers {
        let p = format!("layers.{l}.");
        let ratio = c.compress_ratios[l];
        common_layer(&mut t, &c, &p);
        let compressor = |t: &mut Tensors, p: String, d: usize| {
            let w = if ratio == 4 { 2 * d } else { d };
            t.add(format!("{p}wkv.weight"), &[w, h], mat(h, 1.0), 0.0);
            t.add(format!("{p}wgate.weight"), &[w, h], mat(h, 3.0), 0.0);
            t.add(format!("{p}ape"), &[ratio, w], 0.5, 0.0);
            t.add(format!("{p}norm.weight"), &[d], 0.2, 1.0);
        };
        if ratio > 0 {
            compressor(&mut t, format!("{p}attn.compressor."), hd);
        }
        if ratio == 4 {
            compressor(&mut t, format!("{p}attn.indexer.compressor."), di);
            t.add(format!("{p}attn.indexer.wq_b.weight"), &[ni * di, ql], mat(ql, 2.0), 0.0);
            t.add(format!("{p}attn.indexer.weights_proj.weight"), &[ni, h], mat(h, 1.0), 0.0);
        }
        t.add(format!("{p}ffn.gate.weight"), &[ne, h], mat(h, 3.0), 0.0);
        if l >= c.num_hash_layers {
            t.add(format!("{p}ffn.gate.bias"), &[ne], 0.3, 0.0);
        }
        experts(&mut t, &c, &p, None);
    }
    // The hash layers' experts of each token id (distinct).
    for l in 0..c.num_hash_layers {
        let tab: Vec<u8> = (0..v)
            .flat_map(|tk| (0..k).map(move |j| ((tk * 3 + j * (1 + tk % (ne - 1))) % ne) as i32))
            .flat_map(|e| e.to_le_bytes())
            .collect();
        t.list.push((format!("layers.{l}.ffn.gate.tid2eid"), "I32", vec![v, k], tab));
    }
    t.write(dir)?;
    std::fs::write(dir.join("config.json"), serde_json::to_vec_pretty(&json)?)?;
    Ok(c)
}

/// Writes the tiny V4.1 model of `v41_json(over)` into `dir` (`config.json`,
/// `model.safetensors`) and returns its config.
pub fn write_v41(dir: &Path, over: Value) -> Result<DeepSeek4Config> {
    write_v41_json(dir, v41_json(over), None)
}

/// [`write_v41`] with routed experts of MXFP4 values. `packed`: as compressed-tensors MXFP4
/// (`weight_packed` / `weight_scale`, which the loader repacks into ggml's MXFP4 blocks); else
/// the same values as floats, the reference for the packed model. The hidden and expert sizes
/// must be multiples of 32.
pub fn write_v41_mxfp4(dir: &Path, over: Value, packed: bool) -> Result<DeepSeek4Config> {
    write_v41_json(dir, v41_json(over), Some(packed))
}

/// The `vision_config` of the tiny V4.1 model with a tower.
pub fn vision_json() -> Value {
    json!({
        "model_type": "deepseek_v41_vision", "num_hidden_layers": 2, "hidden_size": 16, "num_attention_heads": 2,
        "intermediate_size": 12, "patch_size": 2, "rope_theta": 10000, "downsample_ratio": 3,
        "max_image_tokens": 40, "min_pixels": 0, "max_wh_ratio": null,
    })
}

/// The tower's tensors (`vision.*`, `aligner.*`, the three delimiter embeddings) for a text
/// model `h` wide.
fn vision(t: &mut Tensors, v: &crate::config::Ds41VisionConfig, h: usize) {
    let (vh, inter) = (v.hidden_size, v.intermediate_size);
    let d = 3 * v.patch_size * v.patch_size;
    t.add("vision.patch_embed.proj.weight".into(), &[vh, d], mat(d, 1.0), 0.0);
    t.add("vision.patch_embed.proj.bias".into(), &[vh], 0.1, 0.0);
    for l in 0..v.num_hidden_layers {
        let p = format!("vision.blocks.{l}.");
        t.add(format!("{p}norm1.weight"), &[vh], 0.2, 1.0);
        t.add(format!("{p}attn.wqkv.weight"), &[3 * vh, vh], mat(vh, 2.0), 0.0);
        t.add(format!("{p}attn.wqkv.bias"), &[3 * vh], 0.1, 0.0);
        t.add(format!("{p}attn.wo.weight"), &[vh, vh], mat(vh, 1.0), 0.0);
        t.add(format!("{p}attn.wo.bias"), &[vh], 0.1, 0.0);
        t.add(format!("{p}norm2.weight"), &[vh], 0.2, 1.0);
        t.add(format!("{p}mlp.w1.weight"), &[2 * inter, vh], mat(vh, 2.0), 0.0);
        t.add(format!("{p}mlp.w2.weight"), &[vh, inter], mat(inter, 1.0), 0.0);
    }
    t.add("vision.norm.weight".into(), &[vh], 0.2, 1.0);
    let md = vh * v.downsample_ratio * v.downsample_ratio;
    t.add("aligner.w1.weight".into(), &[h, md], mat(md, 2.0), 0.0);
    t.add("aligner.w1.bias".into(), &[h], 0.1, 0.0);
    t.add("aligner.w2.weight".into(), &[h, h], mat(h, 2.0), 0.0);
    t.add("aligner.w2.bias".into(), &[h], 0.1, 0.0);
    for name in ["image_start", "image_end", "image_newline"] {
        t.add(name.into(), &[h], 1.0, 0.0);
    }
}

/// [`write_v41`] from the whole `config.json` (with a `vision_config`: the tower too).
fn write_v41_json(dir: &Path, json: Value, mxfp4: Option<bool>) -> Result<DeepSeek4Config> {
    let c = DeepSeek4Config::from_json(json.clone())?;
    let (h, hd, ql, hc, ne) = (c.hidden_size, c.head_dim, c.q_lora_rank, c.hc_mult, c.n_routed_experts);
    let (ni, di, ed) = (c.index_n_heads, c.index_head_dim, c.engram_head_dim);
    let cols = (c.engram_max_ngram_size - 1) * c.engram_n_heads;
    let mut t = Tensors {
        list: Vec::new(),
        rng: Rng(0x5eed41),
    };
    top(&mut t, &c);
    // The primes above 19, two heads per n-gram size and layer: 23 + 29 + 31 + 37, then
    // 41 + 43 + 47 + 53.
    let rows = [120usize, 184];
    for l in 0..c.num_hidden_layers {
        let p = format!("layers.{l}.");
        let ratio = c.ratio(l);
        common_layer(&mut t, &c, &p);
        if c.kv_source_layer_ids.contains(&l) {
            t.add(format!("{p}attn.compressor.wkv.weight"), &[hd, h], mat(h, 2.0), 0.0);
            if ratio > 1 {
                t.add(format!("{p}attn.compressor.wgate.weight"), &[hd, h], mat(h, 3.0), 0.0);
            }
            t.add(format!("{p}attn.compressor.norm.weight"), &[hd], 0.2, 1.0);
            t.add(format!("{p}attn.indexer.wk.weight"), &[di, hd], mat(hd, 2.0), 0.0);
            t.add(format!("{p}attn.indexer.k_norm.weight"), &[di], 0.2, 1.0);
        }
        if c.index_source_layer_ids.contains(&l) {
            t.add(format!("{p}attn.indexer.wq_b.weight"), &[ni * di, ql], mat(ql, 2.0), 0.0);
            t.add(format!("{p}attn.indexer.weights_proj.weight"), &[ni, h], mat(h, 1.0), 0.0);
        }
        if let Some(li) = c.engram_layer_ids.iter().position(|&e| e == l) {
            t.add(format!("{p}engram.embed.weight"), &[rows[li], ed], 1.0, 0.0);
            t.add(
                format!("{p}engram.wkv.weight"),
                &[(hc + 1) * h, cols * ed],
                mat(cols * ed, 3.0),
                0.0,
            );
            t.add(format!("{p}engram.q_weight"), &[hc, h], 0.3, 1.0);
            t.add(format!("{p}engram.k_weight"), &[hc, h], 0.3, 1.0);
        }
        t.add(format!("{p}ffn.gate.weight"), &[ne, h], mat(h, 3.0), 0.0);
        t.add(format!("{p}ffn.gate.bias"), &[ne], 0.3, 0.0);
        t.add(format!("{p}ffn.gate.bias_vl"), &[ne], 2.0, 0.0);
        experts(&mut t, &c, &p, mxfp4);
    }
    if let Some(v) = &c.vision_config {
        vision(&mut t, v, h);
    }
    t.write(dir)?;
    std::fs::write(dir.join("config.json"), serde_json::to_vec_pretty(&json)?)?;
    Ok(c)
}

/// [`write_chat`]'s V4.1 model with the vision tower of [`vision_json`] and the image
/// placeholder as token [`IMAGE_TOKEN`] (the keys of `over` replace those of the text config).
pub fn write_chat_vision(dir: &Path, over: Value) -> Result<DeepSeek4Config> {
    let vocab = CHAT_VOCAB + 1;
    let mut o = json!({"vocab_size": vocab, "engram_token_map": (0..vocab).map(|i| (i % 20) as i32).collect::<Vec<i32>>()});
    for (k, v) in over.as_object().into_iter().flatten() {
        o[k] = v.clone();
    }
    let mut json = v41_json(o);
    json["image_token_id"] = json!(IMAGE_TOKEN);
    json["vision_config"] = vision_json();
    let c = write_v41_json(dir, json, None)?;
    let mut special = SPECIAL.to_vec();
    special.extend(MARKED);
    special.push(crate::deepseek41_vision::IMAGE_PLACEHOLDER);
    let tok = crate::inkling::tiny::byte_tokenizer(&special, SPECIAL_BASE);
    std::fs::write(dir.join("tokenizer.json"), serde_json::to_vec(&tok)?)?;
    Ok(c)
}

/// Writes the vision tower of the checkpoint in `dir` ([`write_chat_vision`]) as llama.cpp's
/// `deepseek41v` `mmproj` file `path`: its tensor names, the patch embedding as a convolution
/// kernel, each fused SwiGLU input projection as its gate and up halves, float32.
pub fn write_mmproj(dir: &Path, path: &Path) -> Result<()> {
    let c = DeepSeek4Config::load(dir)?;
    let v = c.vision_config.as_ref().context("no vision_config")?;
    let files = crate::safetensors::ModelFiles::open(dir, true)?;
    let (h, vh, inter, p) = (c.hidden_size, v.hidden_size, v.intermediate_size, v.patch_size);
    let mut tensors: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
    let put = |t: &mut Vec<(String, Vec<usize>, Vec<f32>)>, to: String, from: &str, shape: Vec<usize>| -> Result<()> {
        t.push((to, shape, files.f32(from)?));
        Ok(())
    };
    put(
        &mut tensors,
        "v.patch_embd.weight".into(),
        "vision.patch_embed.proj.weight",
        vec![vh, 3, p, p],
    )?;
    put(&mut tensors, "v.patch_embd.bias".into(), "vision.patch_embed.proj.bias", vec![vh])?;
    put(&mut tensors, "v.post_ln.weight".into(), "vision.norm.weight", vec![vh])?;
    let md = vh * v.downsample_ratio * v.downsample_ratio;
    put(&mut tensors, "mm.1.weight".into(), "aligner.w1.weight", vec![h, md])?;
    put(&mut tensors, "mm.1.bias".into(), "aligner.w1.bias", vec![h])?;
    put(&mut tensors, "mm.2.weight".into(), "aligner.w2.weight", vec![h, h])?;
    put(&mut tensors, "mm.2.bias".into(), "aligner.w2.bias", vec![h])?;
    put(&mut tensors, "v.token_embd.img_start".into(), "image_start", vec![h])?;
    put(&mut tensors, "v.token_embd.img_end".into(), "image_end", vec![h])?;
    put(&mut tensors, "v.image_newline".into(), "image_newline", vec![h])?;
    for l in 0..v.num_hidden_layers {
        let (to, from) = (format!("v.blk.{l}."), format!("vision.blocks.{l}."));
        for (a, b, shape) in [
            ("ln1.weight", "norm1.weight", vec![vh]),
            ("ln2.weight", "norm2.weight", vec![vh]),
            ("attn_qkv.weight", "attn.wqkv.weight", vec![3 * vh, vh]),
            ("attn_qkv.bias", "attn.wqkv.bias", vec![3 * vh]),
            ("attn_out.weight", "attn.wo.weight", vec![vh, vh]),
            ("attn_out.bias", "attn.wo.bias", vec![vh]),
            ("ffn_down.weight", "mlp.w2.weight", vec![vh, inter]),
        ] {
            put(&mut tensors, format!("{to}{a}"), &format!("{from}{b}"), shape)?;
        }
        let w1 = files.f32(&format!("{from}mlp.w1.weight"))?;
        tensors.push((format!("{to}ffn_gate.weight"), vec![inter, vh], w1[..inter * vh].to_vec()));
        tensors.push((format!("{to}ffn_up.weight"), vec![inter, vh], w1[inter * vh..].to_vec()));
    }
    let meta: Vec<(&str, Meta)> = vec![
        ("general.architecture", Meta::Str("clip")),
        ("clip.projector_type", Meta::Str(crate::deepseek41_vision::PROJECTOR)),
        ("clip.vision.block_count", Meta::U32(v.num_hidden_layers as u32)),
        ("clip.vision.embedding_length", Meta::U32(vh as u32)),
        ("clip.vision.attention.head_count", Meta::U32(v.num_attention_heads as u32)),
        ("clip.vision.feed_forward_length", Meta::U32(inter as u32)),
        ("clip.vision.patch_size", Meta::U32(p as u32)),
        ("clip.vision.projection_dim", Meta::U32(h as u32)),
        ("clip.vision.projector.scale_factor", Meta::U32(v.downsample_ratio as u32)),
        ("clip.vision.image_min_pixels", Meta::U32(v.min_pixels as u32)),
    ];
    std::fs::write(path, gguf_bytes(&meta, &tensors)).with_context(|| path.display().to_string())
}

/// Writes the V4.1 checkpoint of `dir` ([`write_chat`] with `v41`, [`write_chat_vision`]) as
/// the GGUF file `path`, as llama.cpp converts the release (`deepseek41`; what
/// `tools/deepseek41_gguf.py` writes in its default layout): llama.cpp's tensor names, a layer's
/// routed experts stacked, the tables of all engram layers in one `per_layer_token_embd.weight`,
/// the product of the engram gate's two weights as `blk.N.engram_gate`, the hash inputs in the
/// header (`ple.*`, `engram.token_map`, the offsets counted over the table of all layers), in
/// float32. And the tokenizer of the checkpoint as the release's files carry theirs
/// (`tokenizer.ggml.*`: a byte-level BPE vocabulary with the pre-tokenizer `joyai-llm`, the
/// special tokens as control tokens, ids not in the tokenizer as unused ones), so that the file
/// chats. The vision tower is not part of it: [`write_mmproj`] writes the projector file.
pub fn write_gguf(dir: &Path, path: &Path) -> Result<()> {
    const A: &str = "deepseek41";
    let c = DeepSeek4Config::load(dir)?;
    if !c.v41 {
        bail!("write_gguf: a V4.1 checkpoint");
    }
    // The checkpoint under its own names (a loader's `ModelFiles` renames some).
    let raw = crate::safetensors::SafeTensors::open(&dir.join("model.safetensors"), true)?;
    struct Raw(crate::safetensors::SafeTensors);
    impl Raw {
        fn f32(&self, name: &str) -> Result<Vec<f32>> {
            let b = self.0.bytes(name)?;
            Ok(b.as_chunks::<4>().0.iter().map(|x| f32::from_le_bytes(*x)).collect())
        }
    }
    let files = Raw(raw);
    let layer = |rest: &str| -> Option<&'static str> {
        Some(match rest {
            "attn_norm.weight" => "attn_norm.weight",
            "ffn_norm.weight" => "ffn_norm.weight",
            "hc_attn_fn" => "hc_attn_fn.weight",
            "hc_attn_base" => "hc_attn_base.weight",
            "hc_attn_scale" => "hc_attn_scale.weight",
            "hc_ffn_fn" => "hc_ffn_fn.weight",
            "hc_ffn_base" => "hc_ffn_base.weight",
            "hc_ffn_scale" => "hc_ffn_scale.weight",
            "attn.attn_sink" => "attn_sinks.weight",
            "attn.wq_a.weight" => "attn_q_a.weight",
            "attn.q_norm.weight" => "attn_q_a_norm.weight",
            "attn.wq_b.weight" => "attn_q_b.weight",
            "attn.wkv.weight" => "attn_kv.weight",
            "attn.kv_norm.weight" => "attn_kv_a_norm.weight",
            "attn.wo_a.weight" => "attn_output_a.weight",
            "attn.wo_b.weight" => "attn_output_b.weight",
            "attn.compressor.wkv.weight" => "attn_compressor_kv.weight",
            "attn.compressor.wgate.weight" => "attn_compressor_gate.weight",
            "attn.compressor.norm.weight" => "attn_compressor_norm.weight",
            "attn.indexer.wq_b.weight" => "indexer.attn_q_b.weight",
            "attn.indexer.weights_proj.weight" => "indexer.proj.weight",
            "attn.indexer.wk.weight" => "indexer.attn_k.weight",
            "attn.indexer.k_norm.weight" => "indexer.k_norm.weight",
            "ffn.gate.weight" => "ffn_gate_inp.weight",
            "ffn.gate.bias" => "exp_probs_b.bias",
            "ffn.gate.bias_vl" => "exp_probs_b_vl.bias",
            "ffn.shared_experts.w1.weight" => "ffn_gate_shexp.weight",
            "ffn.shared_experts.w3.weight" => "ffn_up_shexp.weight",
            "ffn.shared_experts.w2.weight" => "ffn_down_shexp.weight",
            "engram.wkv.weight" => "engram_kv.weight",
            _ => return None,
        })
    };
    let shape = |name: &str| {
        files
            .0
            .info(name)
            .map(|i| i.shape.clone())
            .with_context(|| format!("missing tensor {name}"))
    };
    let mut tensors: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
    for (to, from) in [
        ("token_embd.weight", "embed.weight"),
        ("output.weight", "head.weight"),
        ("output_norm.weight", "norm.weight"),
    ] {
        tensors.push((to.into(), shape(from)?, files.f32(from)?));
    }
    let mut names: Vec<&String> = files.0.names().collect();
    names.sort();
    let mut table = (Vec::new(), 0);
    for l in 0..c.num_hidden_layers {
        let p = format!("layers.{l}.");
        for name in names.iter().filter(|n| n.starts_with(&p)) {
            let rest = &name[p.len()..];
            if rest.starts_with("ffn.experts.") || matches!(rest, "engram.embed.weight" | "engram.q_weight" | "engram.k_weight") {
                continue;
            }
            let to = layer(rest).with_context(|| format!("write_gguf: no GGUF name for {name}"))?;
            tensors.push((format!("blk.{l}.{to}"), shape(name)?, files.f32(name)?));
        }
        for (w, to) in [("w1", "ffn_gate_exps"), ("w3", "ffn_up_exps"), ("w2", "ffn_down_exps")] {
            let first = format!("{p}ffn.experts.0.{w}.weight");
            let mut all = vec![c.n_routed_experts];
            all.extend(shape(&first)?);
            let mut values = Vec::new();
            for e in 0..c.n_routed_experts {
                values.extend(files.f32(&format!("{p}ffn.experts.{e}.{w}.weight"))?);
            }
            tensors.push((format!("blk.{l}.{to}.weight"), all, values));
        }
        if c.engram_layer_ids.contains(&l) {
            let (q, k) = (
                files.f32(&format!("{p}engram.q_weight"))?,
                files.f32(&format!("{p}engram.k_weight"))?,
            );
            let gate = q.iter().zip(&k).map(|(a, b)| a * b).collect();
            tensors.push((format!("blk.{l}.engram_gate.weight"), shape(&format!("{p}engram.q_weight"))?, gate));
            let name = format!("{p}engram.embed.weight");
            table.0.extend(files.f32(&name)?);
            table.1 += shape(&name)?[0];
        }
    }
    let u = |x: usize| Meta::U32(x as u32);
    let us = |x: &[usize]| Meta::U32s(x.iter().map(|&v| v as u32).collect());
    let n = c.num_hidden_layers;
    let mut meta: Vec<(String, Meta)> = vec![
        ("general.architecture".into(), Meta::Str(A)),
        ("general.name".into(), Meta::Str("tiny DeepSeek V4.1")),
    ];
    let mut arch = |k: &str, v: Meta| meta.push((format!("{A}.{k}"), v));
    arch("block_count", u(n));
    arch("embedding_length", u(c.hidden_size));
    arch("attention.head_count", u(c.num_attention_heads));
    arch("attention.head_count_kv", u(1));
    arch("rope.freq_base", Meta::F32(c.rope_theta as f32));
    arch("attention.layer_norm_rms_epsilon", Meta::F32(c.rms_norm_eps as f32));
    arch("expert_count", u(c.n_routed_experts));
    arch("expert_used_count", u(c.num_experts_per_tok));
    arch("expert_gating_func", u(4));
    arch("attention.key_length", u(c.head_dim));
    arch("attention.value_length", u(c.head_dim));
    arch("rope.dimension_count", u(c.qk_rope_head_dim));
    arch("attention.q_lora_rank", u(c.q_lora_rank));
    arch("attention.sliding_window", u(c.sliding_window));
    arch("expert_feed_forward_length", u(c.moe_intermediate_size));
    arch("expert_shared_count", u(c.n_shared_experts));
    arch("expert_weights_scale", Meta::F32(c.routed_scaling_factor as f32));
    arch("expert_weights_norm", Meta::Bool(c.norm_topk_prob));
    arch("swiglu_clamp_exp", Meta::F32s(vec![c.swiglu_limit as f32; n]));
    arch("swiglu_clamp_shexp", Meta::F32s(vec![c.swiglu_limit as f32; n]));
    arch("attention.indexer.head_count", u(c.index_n_heads));
    arch("attention.indexer.key_length", u(c.index_head_dim));
    arch("attention.indexer.top_k", u(c.index_topk));
    arch("attention.output_group_count", u(c.o_groups));
    arch("attention.output_lora_rank", u(c.o_lora_rank));
    arch("attention.compress_ratios", us(&c.compress_ratios));
    arch("attention.compress_rope_freq_base", Meta::F32(c.compress_rope_theta as f32));
    arch("hyper_connection.count", u(c.hc_mult));
    arch("hyper_connection.sinkhorn_iterations", u(c.hc_sinkhorn_iters));
    arch("hyper_connection.epsilon", Meta::F32(c.hc_eps as f32));
    arch("hash_layer_count", u(0));
    arch("attention.kv_source_layers", us(&c.kv_source_layer_ids));
    arch("attention.indexer.source_layers", us(&c.index_source_layer_ids));
    if let Some(l) = c.candidate_source_layer_id {
        arch("attention.indexer.candidate_source_layer", Meta::I32(l as i32));
    }
    arch("attention.indexer.candidate_top_k_blocks", u(c.candidate_topk_blocks));
    arch("attention.indexer.candidate_block_size", u(c.candidate_block_size));
    if !c.engram_layer_ids.is_empty() {
        let (ngram, heads) = (c.engram_max_ngram_size, c.engram_n_heads);
        // The bucket counts as the reference draws them: per layer and n-gram size, the next
        // unused primes above `engram_vocab_size - 1`.
        let is_prime = |n: u64| n >= 2 && (2..).take_while(|d| d * d <= n).all(|d| !n.is_multiple_of(d));
        let (mut primes, mut cur) = (Vec::new(), Vec::new());
        for _ in &c.engram_layer_ids {
            for _ in 0..ngram - 1 {
                let mut p = c.engram_vocab_size as u64 - 1;
                for _ in 0..heads {
                    p += 1;
                    while !is_prime(p) || cur.contains(&p) {
                        p += 1;
                    }
                    cur.push(p);
                    primes.push(p);
                }
            }
        }
        let offsets: Vec<u64> = primes
            .iter()
            .scan(0, |at, p| {
                *at += p;
                Some(*at - p)
            })
            .collect();
        if primes.iter().sum::<u64>() != table.1 as u64 {
            bail!("write_gguf: engram tables of {} rows for {primes:?}", table.1);
        }
        let mult = c
            .engram_multipliers
            .as_ref()
            .context("write_gguf: engram_multipliers in the config")?;
        let map = c.engram_token_map.as_ref().context("write_gguf: engram_token_map in the config")?;
        arch("ple.layers", us(&c.engram_layer_ids));
        arch("ple.ngram_size", u(ngram));
        arch("ple.heads_per_ngram", u(heads));
        arch("embedding_length_per_layer_input", u(c.engram_head_dim));
        arch(
            "ple.layer_multipliers",
            Meta::U64s(mult.iter().flatten().map(|&m| m as u64).collect()),
        );
        arch("ple.head_offsets", Meta::U64s(offsets));
        arch("ple.head_vocab_sizes", Meta::U64s(primes));
        arch("engram.vocab_size", u(c.engram_vocab_size));
        arch("engram.pad_token_id", Meta::U32(c.engram_pad_token_id));
        arch("engram.token_map", Meta::I32s(map.clone()));
        tensors.push(("per_layer_token_embd.weight".into(), vec![table.1, c.engram_head_dim], table.0));
    }
    // The tokenizer: the model vocabulary by id (the 256 byte symbols), the added tokens as
    // control tokens.
    let tok: Value = serde_json::from_slice(&std::fs::read(dir.join("tokenizer.json"))?)?;
    let mut tokens: Vec<String> = (0..c.vocab_size).map(|i| format!("<unused{i}>")).collect();
    let mut types = vec![5i32; c.vocab_size];
    let mut set = |id: &Value, text: &str, ty: i32| -> Result<()> {
        let id = id.as_u64().context("write_gguf: token id")? as usize;
        *tokens.get_mut(id).context("write_gguf: a token id past the vocabulary")? = text.to_string();
        types[id] = ty;
        Ok(())
    };
    for (text, id) in tok["model"]["vocab"].as_object().context("write_gguf: tokenizer vocabulary")? {
        set(id, text, 1)?;
    }
    for t in tok["added_tokens"].as_array().context("write_gguf: added tokens")? {
        set(&t["id"], t["content"].as_str().unwrap_or_default(), 3)?;
    }
    let id = |text: &str| tokens.iter().position(|t| t == text).map(|i| i as u32);
    let (bos, eos) = (id("<｜begin▁of▁sentence｜>"), id("<｜end▁of▁sentence｜>"));
    meta.push(("tokenizer.ggml.model".into(), Meta::Str("gpt2")));
    meta.push(("tokenizer.ggml.pre".into(), Meta::Str("joyai-llm")));
    meta.push(("tokenizer.ggml.tokens".into(), Meta::Strs(tokens)));
    meta.push(("tokenizer.ggml.token_type".into(), Meta::I32s(types)));
    meta.push(("tokenizer.ggml.merges".into(), Meta::Strs(Vec::new())));
    meta.push((
        "tokenizer.ggml.bos_token_id".into(),
        Meta::U32(bos.context("write_gguf: no BOS token")?),
    ));
    meta.push((
        "tokenizer.ggml.eos_token_id".into(),
        Meta::U32(eos.context("write_gguf: no EOS token")?),
    ));
    meta.push(("tokenizer.ggml.add_bos_token".into(), Meta::Bool(false)));
    let meta: Vec<(&str, Meta)> = meta
        .iter_mut()
        .map(|(k, v)| (k.as_str(), std::mem::replace(v, Meta::Bool(false))))
        .collect();
    std::fs::write(path, gguf_bytes(&meta, &tensors)).with_context(|| path.display().to_string())
}

/// A GGUF file of float32 tensors: `(name, shape as the loader sees it (the file's dimensions
/// reversed), values)`.
pub(crate) fn gguf_bytes(meta: &[(&str, Meta)], tensors: &[(String, Vec<usize>, Vec<f32>)]) -> Vec<u8> {
    gguf_bytes_as(meta, tensors, &|_, _| None)
}

/// [`gguf_bytes`] with the tensors `kind` names a ggml format for (by name and shape)
/// quantized to it, their last dimension the rows' length.
pub(crate) fn gguf_bytes_as(
    meta: &[(&str, Meta)],
    tensors: &[(String, Vec<usize>, Vec<f32>)],
    kind: &dyn Fn(&str, &[usize]) -> Option<crate::ggml::GgmlType>,
) -> Vec<u8> {
    gguf_bytes_with(meta, tensors, |name, shape, values| match kind(name, shape) {
        Some(k) => (
            k.id(),
            crate::ggml_quant::quantize_matrix(k, values, *shape.last().expect("a matrix"), None),
        ),
        None => (0, values.iter().flat_map(|x| x.to_le_bytes()).collect()),
    })
}

/// Also accepts ggml blocks that the test quantizer does not produce.
pub(crate) fn gguf_bytes_with(
    meta: &[(&str, Meta)],
    tensors: &[(String, Vec<usize>, Vec<f32>)],
    encode: impl Fn(&str, &[usize], &[f32]) -> (u32, Vec<u8>),
) -> Vec<u8> {
    let put_str = |b: &mut Vec<u8>, s: &str| {
        b.extend((s.len() as u64).to_le_bytes());
        b.extend(s.as_bytes());
    };
    let mut b = b"GGUF".to_vec();
    b.extend(3u32.to_le_bytes());
    b.extend((tensors.len() as u64).to_le_bytes());
    b.extend((meta.len() as u64).to_le_bytes());
    for (k, v) in meta {
        put_str(&mut b, k);
        match v {
            Meta::U32(x) => {
                b.extend(4u32.to_le_bytes());
                b.extend(x.to_le_bytes());
            }
            Meta::F32(x) => {
                b.extend(6u32.to_le_bytes());
                b.extend(x.to_le_bytes());
            }
            Meta::Str(s) => {
                b.extend(8u32.to_le_bytes());
                put_str(&mut b, s);
            }
            Meta::Bool(x) => {
                b.extend(7u32.to_le_bytes());
                b.push(*x as u8);
            }
            Meta::U32s(a) => {
                b.extend(9u32.to_le_bytes());
                b.extend(4u32.to_le_bytes());
                b.extend((a.len() as u64).to_le_bytes());
                for x in a {
                    b.extend(x.to_le_bytes());
                }
            }
            Meta::Bools(a) => {
                b.extend(9u32.to_le_bytes());
                b.extend(7u32.to_le_bytes());
                b.extend((a.len() as u64).to_le_bytes());
                b.extend(a.iter().map(|x| *x as u8));
            }
            Meta::I32(x) => {
                b.extend(5u32.to_le_bytes());
                b.extend(x.to_le_bytes());
            }
            Meta::I32s(a) => {
                b.extend(9u32.to_le_bytes());
                b.extend(5u32.to_le_bytes());
                b.extend((a.len() as u64).to_le_bytes());
                for x in a {
                    b.extend(x.to_le_bytes());
                }
            }
            Meta::U64s(a) => {
                b.extend(9u32.to_le_bytes());
                b.extend(10u32.to_le_bytes());
                b.extend((a.len() as u64).to_le_bytes());
                for x in a {
                    b.extend(x.to_le_bytes());
                }
            }
            Meta::F32s(a) => {
                b.extend(9u32.to_le_bytes());
                b.extend(6u32.to_le_bytes());
                b.extend((a.len() as u64).to_le_bytes());
                for x in a {
                    b.extend(x.to_le_bytes());
                }
            }
            Meta::Strs(a) => {
                b.extend(9u32.to_le_bytes());
                b.extend(8u32.to_le_bytes());
                b.extend((a.len() as u64).to_le_bytes());
                for x in a {
                    put_str(&mut b, x);
                }
            }
        }
    }
    let mut off = 0u64;
    let mut blocks = Vec::with_capacity(tensors.len());
    for (name, shape, values) in tensors {
        let (id, bytes) = encode(name, shape, values);
        put_str(&mut b, name);
        b.extend((shape.len() as u32).to_le_bytes());
        for &d in shape.iter().rev() {
            b.extend((d as u64).to_le_bytes());
        }
        b.extend(id.to_le_bytes());
        b.extend(off.to_le_bytes());
        off += (bytes.len() as u64).next_multiple_of(32);
        blocks.push(bytes);
    }
    b.resize(b.len().next_multiple_of(32), 0);
    for bytes in blocks {
        let start = b.len();
        b.extend(bytes);
        b.resize(start + (b.len() - start).next_multiple_of(32), 0);
    }
    b
}

/// Writes a tiny V4 (or with `v41`, V4.1) model the engine loads: the model of [`write_v4`] /
/// [`write_v41`] over a vocabulary of [`CHAT_VOCAB`] (plus the keys of `over`), beside a
/// byte-level `tokenizer.json` (one token per byte) with [`SPECIAL`] then [`MARKED`] from
/// [`SPECIAL_BASE`].
pub fn write_chat(dir: &Path, v41: bool, over: Value) -> Result<DeepSeek4Config> {
    let mut o = json!({"vocab_size": CHAT_VOCAB});
    if v41 {
        o["engram_token_map"] = json!((0..CHAT_VOCAB).map(|i| (i % 20) as i32).collect::<Vec<i32>>());
    }
    for (k, v) in over.as_object().into_iter().flatten() {
        o[k] = v.clone();
    }
    let c = if v41 { write_v41(dir, o)? } else { write_v4(dir, o)? };
    let special: Vec<&str> = SPECIAL.iter().chain(&MARKED).copied().collect();
    let tok = crate::inkling::tiny::byte_tokenizer(&special, SPECIAL_BASE);
    std::fs::write(dir.join("tokenizer.json"), serde_json::to_vec(&tok)?)?;
    Ok(c)
}

/// [`write_chat`]'s model (with `vision`, [`write_chat_vision`]'s: V4.1 with its tower) whose
/// tokenizer also has the tokens of the encoder's reminders and tasks, after the others:
/// `<｜latest_reminder｜>` then the token of each of [`crate::chat::Task::ALL`]. The vocabulary
/// is that many tokens larger, so the weights are not those of [`write_chat`].
pub fn write_chat_tasks(dir: &Path, v41: bool, vision: bool, over: Value) -> Result<DeepSeek4Config> {
    let mut special: Vec<&str> = SPECIAL.iter().chain(&MARKED).copied().collect();
    if vision {
        special.push(crate::deepseek41_vision::IMAGE_PLACEHOLDER);
    }
    special.push("<｜latest_reminder｜>");
    special.extend(crate::chat::Task::ALL.iter().map(|t| t.token()));
    let vocab = 256 + special.len();
    let mut o = json!({"vocab_size": vocab});
    if v41 {
        o["engram_token_map"] = json!((0..vocab).map(|i| (i % 20) as i32).collect::<Vec<i32>>());
    }
    for (k, v) in over.as_object().into_iter().flatten() {
        o[k] = v.clone();
    }
    let c = if vision {
        write_chat_vision(dir, o)?
    } else {
        write_chat(dir, v41, o)?
    };
    let tok = crate::inkling::tiny::byte_tokenizer(&special, SPECIAL_BASE);
    std::fs::write(dir.join("tokenizer.json"), serde_json::to_vec(&tok)?)?;
    Ok(c)
}

/// Writes to `path` the header of a Mistral Large 4 style DSpark draft (`dflash` metadata with
/// dense MLA layers of width `hidden`) that holds its feature projection alone: draft discovery
/// reads it as that family's draft, and no loader can load it. For the tests of what a model
/// does with an unusable draft beside it.
pub fn write_mla_draft_stub(path: &Path, hidden: usize) -> Result<()> {
    let meta: Vec<(&str, Meta)> = vec![
        ("general.architecture", Meta::Str("dflash")),
        ("dflash.block_count", Meta::U32(1)),
        ("dflash.embedding_length", Meta::U32(hidden as u32)),
        ("dflash.feed_forward_length", Meta::U32(2 * hidden as u32)),
        ("dflash.attention.head_count", Meta::U32(2)),
        ("dflash.attention.kv_lora_rank", Meta::U32(8)),
        ("dflash.attention.key_length_mla", Meta::U32(12)),
        ("dflash.attention.value_length_mla", Meta::U32(8)),
        ("dflash.rope.dimension_count", Meta::U32(4)),
        ("dflash.block_size", Meta::U32(4)),
        ("dflash.target_layers", Meta::U32s(vec![1, 2])),
    ];
    let tensors = vec![(
        "fc.weight".to_string(),
        vec![hidden, 2 * hidden],
        vec![0.01f32; 2 * hidden * hidden],
    )];
    std::fs::write(path, gguf_bytes(&meta, &tensors)).with_context(|| path.display().to_string())
}

/// Writes a llama.cpp LoRA adapter for the GGUF file `model` ([`write_gguf`]) in the layout of
/// AtomicChat's DeepSeek V4.1 "Uncensored" adapter: rank 1 on every layer's `attn_output_b`,
/// `ffn_down_shexp` and the stack `ffn_down_exps` (a pair an expert) and on the engram layers'
/// `engram_kv`, the alpha spelled `adapter.lora_alpha` (a key llama.cpp does not read); and a
/// pair on the token embedding, which that adapter does not have. `arch` is the header's
/// `general.architecture` (`deepseek41` for one the model takes). Returns the number of updates
/// (the stacks counted an expert).
pub fn write_lora(model: &Path, path: &Path, arch: &'static str) -> Result<usize> {
    let c = DeepSeek4Config::load(model)?;
    let mut seed = 5u64;
    let mut rnd = |n: usize, amp: f32| -> Vec<f32> {
        (0..n)
            .map(|_| {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                ((seed >> 40) as f32 / (1u64 << 23) as f32 - 1.0) * amp
            })
            .collect()
    };
    let (h, mi, ne) = (c.hidden_size, c.moe_intermediate_size, c.n_routed_experts);
    let (gr, n) = (c.o_groups * c.o_lora_rank, c.hc_mult);
    let cols = (c.engram_max_ngram_size - 1) * c.engram_n_heads * c.engram_head_dim;
    // ([`gguf_bytes`] takes a tensor's dimensions reversed: `lora_a` `[r, n_in]`, `lora_b`
    // `[n_out, r]`, a stack with the experts first.)
    let mut tensors: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
    let mut pair = |name: String, a: Vec<usize>, b: Vec<usize>| {
        tensors.push((format!("{name}.weight.lora_a"), a.clone(), rnd(a.iter().product(), 0.5)));
        tensors.push((format!("{name}.weight.lora_b"), b.clone(), rnd(b.iter().product(), 0.3)));
    };
    for l in 0..c.num_hidden_layers {
        pair(format!("blk.{l}.attn_output_b"), vec![1, gr], vec![h, 1]);
        pair(format!("blk.{l}.ffn_down_shexp"), vec![1, mi], vec![h, 1]);
        pair(format!("blk.{l}.ffn_down_exps"), vec![ne, 1, mi], vec![ne, h, 1]);
        if c.engram_layer_ids.contains(&l) {
            pair(format!("blk.{l}.engram_kv"), vec![1, cols], vec![(n + 1) * h, 1]);
        }
    }
    pair("token_embd".into(), vec![c.vocab_size, 1], vec![h, 1]);
    let meta = [
        ("general.architecture", Meta::Str(arch)),
        ("general.type", Meta::Str("adapter")),
        ("adapter.type", Meta::Str("lora")),
        ("adapter.lora_alpha", Meta::F32(1.0)),
    ];
    std::fs::write(path, gguf_bytes(&meta, &tensors)).with_context(|| path.display().to_string())?;
    Ok(c.num_hidden_layers * (2 + ne) + c.engram_layer_ids.len() + 1)
}

/// A GGUF metadata value of [`write_draft`].
pub(crate) enum Meta {
    U32(u32),
    I32(i32),
    F32(f32),
    Str(&'static str),
    U32s(Vec<u32>),
    I32s(Vec<i32>),
    U64s(Vec<u64>),
    F32s(Vec<f32>),
    Strs(Vec<String>),
    Bool(bool),
    Bools(Vec<bool>),
}

/// Writes a tiny random DeepSeek V4 DSpark draft for the target `c` (a V4 model of [`write_v4`]
/// or [`write_chat`]) to the GGUF file `path`, as llama.cpp's `dflash` conversion of the
/// release's draft names it: one DeepSeek V4 stage (window-only attention, the target's shapes
/// and window, 4 experts of which 2 per token), blocks of 4 with `mask` as the noise token,
/// reading the streams entering the target's layers 1 and 2 and the last layer's output.
///
/// For a V4.1 target (`c.v41`: [`write_v41`], [`write_chat`]), a V4.1 draft as llama.cpp
/// converts the release's: two stages with one-pass hyper-connections
/// (`hyper_connection.single_pass`, no `output_hc_*`), no indexer keys in the header, a Markov
/// head of rank 4 and a confidence head, reading the streams entering the last three layers.
pub fn write_draft(path: &Path, c: &DeepSeek4Config, mask: u32, seed: u64) -> Result<()> {
    let (h, nh, hd, ql) = (c.hidden_size, c.num_attention_heads, c.head_dim, c.q_lora_rank);
    let (g, r, hc) = (c.o_groups, c.o_lora_rank, c.hc_mult);
    let (ne, mi) = (c.n_routed_experts, c.moe_intermediate_size);
    let nl = c.num_hidden_layers as u32;
    let targets = if c.v41 { [nl - 3, nl - 2, nl - 1] } else { [1u32, 2, nl] };
    let n_feat = targets.len() * h;
    let stages = if c.v41 { 2 } else { 1 };
    const RANK: usize = 4;
    let mut meta: Vec<(&str, Meta)> = vec![
        ("general.architecture", Meta::Str("dflash")),
        ("dflash.block_count", Meta::U32(stages as u32)),
        ("dflash.vocab_size", Meta::U32(c.vocab_size as u32)),
        ("dflash.embedding_length", Meta::U32(h as u32)),
        ("dflash.attention.head_count", Meta::U32(nh as u32)),
        ("dflash.attention.key_length", Meta::U32(hd as u32)),
        ("dflash.rope.dimension_count", Meta::U32(c.qk_rope_head_dim as u32)),
        ("dflash.attention.q_lora_rank", Meta::U32(ql as u32)),
        ("dflash.attention.output_group_count", Meta::U32(g as u32)),
        ("dflash.attention.output_lora_rank", Meta::U32(r as u32)),
        ("dflash.attention.layer_norm_rms_epsilon", Meta::F32(c.rms_norm_eps as f32)),
        ("dflash.expert_count", Meta::U32(ne as u32)),
        ("dflash.expert_used_count", Meta::U32(c.num_experts_per_tok as u32)),
        ("dflash.expert_feed_forward_length", Meta::U32(mi as u32)),
        ("dflash.expert_weights_scale", Meta::F32(1.5)),
        ("dflash.swiglu_clamp_exp", Meta::F32(1.5)),
        ("dflash.attention.sliding_window", Meta::U32(c.sliding_window as u32)),
        ("dflash.attention.compress_ratios", Meta::U32s(vec![0; stages])),
        ("dflash.hyper_connection.count", Meta::U32(hc as u32)),
        ("dflash.block_size", Meta::U32(4)),
        ("dflash.target_layers", Meta::U32s(targets.to_vec())),
        ("tokenizer.ggml.mask_token_id", Meta::U32(mask)),
    ];
    if c.v41 {
        meta.push(("dflash.hyper_connection.single_pass", Meta::Bool(true)));
        meta.push(("dflash.has_confidence_head", Meta::Bool(true)));
    } else {
        meta.push(("dflash.attention.indexer.head_count", Meta::U32(2)));
        meta.push(("dflash.attention.indexer.key_length", Meta::U32(8)));
        meta.push(("dflash.attention.indexer.top_k", Meta::U32(2)));
    }
    // (name, shape as the loader sees it (the GGUF's dimensions reversed), noise scale, bias)
    let mix = (2 + hc) * hc;
    let mut tensors: Vec<(String, Vec<usize>, f32, f32)> = vec![
        ("fc.weight".into(), vec![h, n_feat], mat(n_feat, 1.0), 0.0),
        ("enc.output_norm.weight".into(), vec![h], 0.2, 1.0),
        ("output_norm.weight".into(), vec![h], 0.2, 1.0),
    ];
    if c.v41 {
        let v = c.vocab_size;
        tensors.push(("markov_w1.weight".into(), vec![v, RANK], 1.0, 0.0));
        tensors.push(("markov_w2.weight".into(), vec![v, RANK], mat(RANK, 2.0), 0.0));
        tensors.push(("conf_proj.weight".into(), vec![1, h + RANK], mat(h + RANK, 1.0), 0.0));
    } else {
        tensors.push(("output_hc_fn.weight".into(), vec![hc, hc * h], mat(hc * h, 4.0), 0.0));
        tensors.push(("output_hc_base.weight".into(), vec![hc], 0.5, 0.0));
        tensors.push(("output_hc_scale.weight".into(), vec![1], 0.25, 0.75));
    }
    for st in 0..stages {
        let p = format!("blk.{st}.");
        for part in ["attn", "ffn"] {
            tensors.push((format!("{p}{part}_norm.weight"), vec![h], 0.2, 1.0));
            tensors.push((format!("{p}hc_{part}_fn.weight"), vec![mix, hc * h], mat(hc * h, 4.0), 0.0));
            tensors.push((format!("{p}hc_{part}_base.weight"), vec![mix], 0.5, 0.0));
            tensors.push((format!("{p}hc_{part}_scale.weight"), vec![3], 0.25, 0.75));
        }
        for (n, shape, scale, bias) in [
            ("attn_q_a.weight", vec![ql, h], mat(h, 2.0), 0.0),
            ("attn_q_a_norm.weight", vec![ql], 0.2, 1.0),
            ("attn_q_b.weight", vec![nh * hd, ql], mat(ql, 2.0), 0.0),
            ("attn_kv.weight", vec![hd, h], mat(h, 2.0), 0.0),
            ("attn_kv_a_norm.weight", vec![hd], 0.2, 1.0),
            ("attn_output_a.weight", vec![g * r, nh * hd / g], mat(nh * hd / g, 1.0), 0.0),
            ("attn_output_b.weight", vec![h, g * r], mat(g * r, 1.0), 0.0),
            ("attn_sinks.weight", vec![nh], 1.0, 0.0),
            ("ffn_gate_inp.weight", vec![ne, h], mat(h, 3.0), 0.0),
            ("exp_probs_b.bias", vec![ne], 0.3, 0.0),
            ("ffn_gate_exps.weight", vec![ne, mi, h], mat(h, 2.0), 0.0),
            ("ffn_up_exps.weight", vec![ne, mi, h], mat(h, 2.0), 0.0),
            ("ffn_down_exps.weight", vec![ne, h, mi], mat(mi, 1.0), 0.0),
            ("ffn_gate_shexp.weight", vec![mi, h], mat(h, 2.0), 0.0),
            ("ffn_up_shexp.weight", vec![mi, h], mat(h, 2.0), 0.0),
            ("ffn_down_shexp.weight", vec![h, mi], mat(mi, 1.0), 0.0),
        ] {
            tensors.push((format!("{p}{n}"), shape, scale, bias));
        }
    }

    let mut rng = Rng(seed ^ 0xd5_9a_4c);
    let tensors: Vec<(String, Vec<usize>, Vec<f32>)> = tensors
        .into_iter()
        .map(|(name, shape, scale, bias)| {
            let values = (0..shape.iter().product::<usize>()).map(|_| bias + scale * rng.next()).collect();
            (name, shape, values)
        })
        .collect();
    std::fs::write(path, gguf_bytes(&meta, &tensors)).with_context(|| path.display().to_string())
}
