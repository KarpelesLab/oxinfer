//! A tiny random Muse Glimmer checkpoint in the release's layout (`config.json`,
//! `model.safetensors` in bf16 with the release's tensor names, `tokenizer.json`,
//! `generation_config.json`: noise from a fixed-seed generator, deterministic, meaningless),
//! for tests that run the model and the engine without a real one and without Python. It only
//! needs to run: nothing here is checked against transformers (`tools/ref_glimmer.py` is the
//! independent reference a real or tiny checkpoint is compared with).
//!
//! [`tiny_config`]: six layers of 64 (`s s f s s f`: sliding layers with a window of 6 and a
//! rotary embedding, global layers without positions), 4 query heads of 64 on 2 key / value
//! heads, an MLP of 128, a vocabulary of [`TINY_VOCAB`] (the bytes, then [`SPECIAL`]), and a
//! perception encoder of 3 layers of 32 (`w f w`: windows of 4 x 4 patches of 2 x 2 pixels).

use anyhow::{Context, Result};
use serde_json::{Value, json};
use std::path::Path;

/// The special tokens of the tiny tokenizer, from id [`SPECIAL_BASE`] (the release has them
/// from 200000, with reserved ones between).
pub const SPECIAL: [&str; 16] = [
    "<|begin_of_text|>",
    "<|end_of_text|>",
    "<|eom|>",
    "<|eot|>",
    "<|finetune_right_pad|>",
    "<|start|>",
    "<|message|>",
    "<|image_start|>",
    "<|image_end|>",
    "<|vid_start|>",
    "<|vid_end|>",
    "<|vid_frame_separator|>",
    "<|image|>",
    "<|video|>",
    "<|patch|>",
    "<|reserved_special_token_1818|>",
];
pub const SPECIAL_BASE: u32 = 256;
/// The size of the tiny vocabulary: the 256 bytes, [`SPECIAL`], and unused ids.
pub const TINY_VOCAB: usize = 288;
/// The sliding layers' window.
pub const WINDOW: usize = 6;

fn id(name: &str) -> u32 {
    SPECIAL_BASE + SPECIAL.iter().position(|s| *s == name).expect("special token") as u32
}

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

/// The vision part of [`tiny_config`].
pub fn tiny_vision() -> Value {
    json!({
        "hidden_act": "gelu", "hidden_size": 64, "intermediate_size": 128, "layer_norm_eps": 1e-5,
        "layer_types": ["window_attention", "full_attention", "window_attention"],
        "max_position_embeddings": 16, "merge_size": 2, "model_type": "muse_glimmer_vision",
        "num_attention_heads": 2, "num_hidden_layers": 3, "patch_size": 2, "patch_temporal": 2,
        "pos_emb_height": 4, "pos_emb_width": 4,
        "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"},
        "use_ij_pos_encoding": true, "video_compression_ratio": 4,
    })
}

/// `config.json` of the tiny model with a vocabulary of `vocab` tokens, as the release writes
/// its own; `over`: keys of `text_config` replaced (a `vision_config` key: that part).
pub fn tiny_config(vocab: usize, over: Value) -> Value {
    let types: Vec<&str> = (0..6)
        .map(|i| if i % 3 == 2 { "full_attention" } else { "sliding_attention" })
        .collect();
    let thetas: Vec<f64> = types.iter().map(|t| if *t == "full_attention" { 0.0 } else { 500000.0 }).collect();
    let mut j = json!({
        "architectures": ["MuseGlimmerForConditionalGeneration"],
        "dtype": "bfloat16",
        "image_token_id": id("<|patch|>"),
        "video_token_id": id("<|video|>"),
        "model_type": "muse_glimmer",
        "out_hidden_size": 256,
        "projector_hidden_act": "gelu",
        "projector_hidden_size": 48,
        "text_config": {
            "attention_bias": false, "attention_dropout": 0.0,
            "bos_token_id": id("<|begin_of_text|>"), "eos_token_id": id("<|end_of_text|>"),
            "pad_token_id": id("<|finetune_right_pad|>"),
            "final_logit_softcapping": 20.0, "head_dim": 64, "hidden_activation": "silu", "hidden_size": 64,
            "intermediate_size": 128, "layer_rope_theta": thetas, "layer_types": types,
            "max_position_embeddings": 1048576, "model_type": "muse_glimmer_text",
            "num_attention_heads": 4, "num_hidden_layers": 6, "num_key_value_heads": 2,
            "output_multiplier": 0.25, "post_norm_eps": 1e-8, "qk_scale_factor": 3.87, "rms_norm_eps": 1e-5,
            "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"},
            "sliding_window": WINDOW, "tie_word_embeddings": false, "use_cache": true, "vocab_size": vocab,
        },
        "vision_config": tiny_vision(),
    });
    for (k, v) in over.as_object().into_iter().flatten() {
        if k == "vision_config" {
            j[k] = v.clone();
        } else {
            j["text_config"][k] = v.clone();
        }
    }
    j
}

/// The tiny tokenizer: one token per byte, then [`SPECIAL`].
pub fn tiny_tokenizer() -> Value {
    crate::inkling::tiny::byte_tokenizer(&SPECIAL, SPECIAL_BASE)
}

enum Data {
    /// Stored as bf16.
    F(Vec<f32>),
    F16(Vec<f32>),
    U8(Vec<u8>),
    I8(Vec<i8>),
    F32(Vec<f32>),
    /// FP8 E4M3 bytes.
    F8(Vec<u8>),
}

type Tensors = Vec<(String, Vec<usize>, Data)>;

/// A tensor as values: its name, shape and float values.
pub type Values = (String, Vec<usize>, Vec<f32>);

fn save(path: &Path, tensors: Tensors, meta: Option<Value>) -> Result<()> {
    let mut head = serde_json::Map::new();
    if let Some(m) = meta {
        head.insert("__metadata__".into(), m);
    }
    let mut data: Vec<u8> = Vec::new();
    for (name, shape, vals) in tensors {
        let (dtype, bytes): (&str, Vec<u8>) = match vals {
            Data::F(x) => ("BF16", x.iter().flat_map(|&x| half::bf16::from_f32(x).to_le_bytes()).collect()),
            Data::F16(x) => ("F16", x.iter().flat_map(|&x| half::f16::from_f32(x).to_le_bytes()).collect()),
            Data::U8(x) => ("U8", x),
            Data::I8(x) => ("I8", x.into_iter().map(|v| v as u8).collect()),
            Data::F32(x) => ("F32", x.iter().flat_map(|v| v.to_le_bytes()).collect()),
            Data::F8(x) => ("F8_E4M3", x),
        };
        anyhow::ensure!(
            bytes.len().is_multiple_of(shape.iter().product::<usize>().max(1)),
            "{name}: shape and values differ"
        );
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
    std::fs::write(path, file).with_context(|| path.display().to_string())
}

/// The tensors of the model of `config` ([`tiny_config`]): name, shape, values.
fn tensors(config: &Value) -> Vec<(String, Vec<usize>, Vec<f32>)> {
    let t = &config["text_config"];
    let n = |k: &str| t[k].as_u64().unwrap() as usize;
    let (h, v, nl, inter) = (n("hidden_size"), n("vocab_size"), n("num_hidden_layers"), n("intermediate_size"));
    let (q, kv) = (n("num_attention_heads") * n("head_dim"), n("num_key_value_heads") * n("head_dim"));
    let mut rng = Rng(0x61d3);
    let mut out: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
    let mat = |fan_in: usize, gain: f32| gain * (3.0 / fan_in as f32).sqrt();
    // `scale` times uniform noise plus `bias`.
    let mut add = |name: String, shape: &[usize], scale: f32, bias: f32| {
        let n: usize = shape.iter().product();
        out.push((name, shape.to_vec(), (0..n).map(|_| bias + scale * rng.next()).collect()));
    };
    let p = "model.language_model.";
    add(format!("{p}embed_tokens.weight"), &[v, h], 1.0, 0.0);
    add("lm_head.weight".into(), &[v, h], mat(h, 4.0), 0.0);
    add(format!("{p}norm.weight"), &[h], 0.2, 1.0);
    for l in 0..nl {
        let lp = format!("{p}layers.{l}.");
        for nm in [
            "input_layernorm",
            "post_attention_layernorm",
            "pre_feedforward_layernorm",
            "post_feedforward_layernorm",
        ] {
            // (Gains are `1 + weight`.)
            add(format!("{lp}{nm}.weight"), &[h], 0.3, 0.0);
        }
        add(format!("{lp}self_attn.q_proj.weight"), &[q, h], mat(h, 3.0), 0.0);
        add(format!("{lp}self_attn.k_proj.weight"), &[kv, h], mat(h, 3.0), 0.0);
        add(format!("{lp}self_attn.v_proj.weight"), &[kv, h], mat(h, 2.0), 0.0);
        add(format!("{lp}self_attn.gate_proj.weight"), &[q, h], mat(h, 3.0), 0.0);
        add(format!("{lp}self_attn.o_proj.weight"), &[h, q], mat(q, 2.0), 0.0);
        add(format!("{lp}mlp.gate_proj.weight"), &[inter, h], mat(h, 2.0), 0.0);
        add(format!("{lp}mlp.up_proj.weight"), &[inter, h], mat(h, 2.0), 0.0);
        add(format!("{lp}mlp.down_proj.weight"), &[h, inter], mat(inter, 2.0), 0.0);
    }
    let vc = &config["vision_config"];
    if vc.is_object() {
        let n = |k: &str| vc[k].as_u64().unwrap() as usize;
        let (d, vi, vl) = (n("hidden_size"), n("intermediate_size"), n("num_hidden_layers"));
        let px = n("patch_temporal") * 3 * n("patch_size") * n("patch_size");
        let p = "model.vision_tower.";
        add(format!("{p}patch_embedder.patch_embedding.weight"), &[d, px], mat(px, 2.0), 0.0);
        add(
            format!("{p}patch_embedder.position_embedding_table.weight"),
            &[n("pos_emb_height") * n("pos_emb_width"), d],
            0.5,
            0.0,
        );
        for nm in ["ln_pre", "ln_post"] {
            add(format!("{p}{nm}.weight"), &[d], 0.2, 1.0);
            add(format!("{p}{nm}.bias"), &[d], 0.1, 0.0);
        }
        for l in 0..vl {
            let lp = format!("{p}layers.{l}.");
            for nm in ["norm1", "norm2"] {
                add(format!("{lp}{nm}.weight"), &[d], 0.2, 1.0);
                add(format!("{lp}{nm}.bias"), &[d], 0.1, 0.0);
            }
            for nm in ["q_proj", "k_proj", "v_proj", "proj"] {
                add(format!("{lp}attn.{nm}.weight"), &[d, d], mat(d, 2.0), 0.0);
                add(format!("{lp}attn.{nm}.bias"), &[d], 0.1, 0.0);
            }
            add(format!("{lp}mlp.fc1.weight"), &[vi, d], mat(d, 2.0), 0.0);
            add(format!("{lp}mlp.fc1.bias"), &[vi], 0.1, 0.0);
            add(format!("{lp}mlp.fc2.weight"), &[d, vi], mat(vi, 2.0), 0.0);
            add(format!("{lp}mlp.fc2.bias"), &[d], 0.1, 0.0);
        }
        let m = n("merge_size");
        let (oh, ph) = (
            config["out_hidden_size"].as_u64().unwrap() as usize,
            config["projector_hidden_size"].as_u64().unwrap() as usize,
        );
        assert_eq!(oh, d * m * m);
        add("model.vision_adapter.fc1.weight".into(), &[ph, oh], mat(oh, 2.0), 0.0);
        add("model.vision_adapter.fc2.weight".into(), &[ph, ph], mat(ph, 2.0), 0.0);
        add("model.vision_projection.weight".into(), &[h, ph], mat(ph, 2.0), 0.0);
    }
    out
}

fn write_side_files(dir: &Path, config: &Value) -> Result<()> {
    std::fs::create_dir_all(dir)?;
    std::fs::write(dir.join("config.json"), config.to_string())?;
    let gen_cfg = json!({
        "bos_token_id": id("<|begin_of_text|>"),
        "eos_token_id": [id("<|end_of_text|>"), id("<|eot|>")],
        "pad_token_id": id("<|finetune_right_pad|>"),
        "do_sample": true, "temperature": 1.0, "top_p": 0.95, "top_k": 64,
    });
    std::fs::write(dir.join("generation_config.json"), gen_cfg.to_string())?;
    if config["text_config"]["vocab_size"] == TINY_VOCAB {
        std::fs::write(dir.join("tokenizer.json"), tiny_tokenizer().to_string())?;
    }
    Ok(())
}

/// Writes the checkpoint of `config` ([`tiny_config`]) into `dir`, as the bf16 release.
pub fn write_tiny(dir: &Path, config: &Value) -> Result<()> {
    write_side_files(dir, config)?;
    let ts: Tensors = tensors(config).into_iter().map(|(n, s, x)| (n, s, Data::F(x))).collect();
    save(&dir.join("model.safetensors"), ts, None)
}

/// [`write_tiny`] with the NVFP4 release's activation scales and nothing else of it: bf16
/// weights whose MLPs read quantized inputs ([`crate::glimmer::nvfp4_act`]). No release is
/// stored so; it puts the quantizer into plans of a device that takes no NVFP4 matrix.
pub fn write_tiny_act(dir: &Path, config: &Value) -> Result<()> {
    write_side_files(dir, config)?;
    let mut ts: Tensors = Vec::new();
    for (n, s, x) in tensors(config) {
        if let Some(base) = n
            .strip_suffix(".weight")
            .filter(|b| b.starts_with("model.language_model.") && b.contains(".mlp."))
        {
            let scale = if base.ends_with("down_proj") { 0.004 } else { 0.0015 };
            ts.push((format!("{base}.input_scale"), vec![], Data::F32(vec![scale])));
        }
        ts.push((n, s, Data::F(x)));
    }
    save(&dir.join("model.safetensors"), ts, None)
}

/// The tiny model with its tokenizer, as the engine loads it.
pub fn write_engine_model(dir: &Path) -> Result<()> {
    write_tiny(dir, &tiny_config(TINY_VOCAB, json!({})))
}

/// The release's 4-bit grid of one group of weights: `scale` and the fractional zero point
/// `offset` (both rounded to float16), and the codes; `(q + offset) * scale` gives the value.
fn fractional_q4(w: &[f32]) -> (f32, f32, Vec<u8>) {
    let (lo, hi) = w.iter().fold((f32::MAX, f32::MIN), |(a, b), &x| (a.min(x), b.max(x)));
    let span = if hi - lo > 0.0 { hi - lo } else { hi.abs() };
    let f16 = |x: f32| half::f16::from_f32(x).to_f32();
    let scale = f16((span / 15.0).max(2f32.powi(-24)));
    let offset = f16(lo / scale);
    let q = w
        .iter()
        .map(|&x| (x / scale - offset).round_ties_even().clamp(0.0, 15.0) as u8)
        .collect();
    (scale, offset, q)
}

/// Two 4-bit codes a byte, the even column in the low nibble.
fn pack_nibbles(q: &[u8]) -> Vec<u8> {
    q.chunks(2).map(|p| p[0] | (p[1] << 4)).collect()
}

/// Writes the checkpoint of `config` into `dir` in the layout of the INT4 release
/// (`quantization_config.quant_method: fractional_q4`): the decoder's matrices, embedding and
/// head as packed 4-bit codes with a float16 scale and fractional zero point per `group`
/// weights of a row; the vision tower's `q`, `k`, output and `fc1` matrices as 4-bit codes with
/// a scale and a minimum per `vgroup`, its `v` and `fc2` as int8 with a scale per `vgroup`;
/// everything else in bf16. (The release's groups are 256 and 32.) Returns the dequantized
/// tensors, as the release's `packed_quant_config.json` defines them (rounded to bf16).
pub fn write_tiny_int4(dir: &Path, config: &Value, group: usize, vgroup: usize) -> Result<Vec<Values>> {
    let mut config = config.clone();
    config["quantization_config"] = json!({
        "quant_method": "fractional_q4", "format": "packed", "bits": 4, "group_size": group,
        "packed_layout": "see packed_quant_config.json",
    });
    write_side_files(dir, &config)?;
    let bf16 = |x: f32| half::bf16::from_f32(x).to_f32();
    let mut ts: Tensors = Vec::new();
    let mut deq = Vec::new();
    for (name, shape, x) in tensors(&config) {
        let vision = name.starts_with("model.vision_tower.layers.");
        let text = name.starts_with("model.language_model.") || name == "lm_head.weight";
        let base = name.trim_end_matches(".weight").to_string();
        if shape.len() != 2 || !(vision || text) || !name.ends_with(".weight") {
            deq.push((name.clone(), shape.clone(), x.iter().map(|&v| bf16(v)).collect()));
            ts.push((name, shape, Data::F(x)));
            continue;
        }
        let (rows, cols) = (shape[0], shape[1]);
        let g = if vision { vgroup } else { group };
        anyhow::ensure!(cols.is_multiple_of(g), "{name}: {cols} columns in groups of {g}");
        let ng = cols / g;
        if vision && (base.ends_with("attn.v_proj") || base.ends_with("mlp.fc2")) {
            // int8, a scale per group.
            let (mut q, mut scales, mut d) = (Vec::new(), Vec::new(), Vec::new());
            for w in x.chunks(g) {
                let amax = w.iter().fold(0f32, |a, v| a.max(v.abs()));
                let s = half::f16::from_f32((amax / 127.0).max(2f32.powi(-24))).to_f32();
                scales.push(s);
                for &v in w {
                    let c = (v / s).round_ties_even().clamp(-127.0, 127.0);
                    q.push(c as i8);
                    d.push(bf16(c * s));
                }
            }
            ts.push((name.clone(), shape.clone(), Data::I8(q)));
            ts.push((format!("{base}.weight_scale"), vec![rows, ng], Data::F16(scales)));
            deq.push((name, shape, d));
            continue;
        }
        let (mut codes, mut scales, mut offs, mut d) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for w in x.chunks(g) {
            let (s, o, q) = fractional_q4(w);
            if vision {
                // `q * scale + min`, the minimum in float16.
                let min = half::f16::from_f32(o * s).to_f32();
                d.extend(q.iter().map(|&c| bf16(c as f32 * s + min)));
                offs.push(min);
            } else {
                d.extend(q.iter().map(|&c| bf16((c as f32 + o) * s)));
                offs.push(o);
            }
            scales.push(s);
            codes.extend(q);
        }
        ts.push((
            format!("{base}.weight_packed"),
            vec![rows, cols / 2],
            Data::U8(pack_nibbles(&codes)),
        ));
        ts.push((format!("{base}.weight_scale"), vec![rows, ng], Data::F16(scales)));
        let off = if vision { "weight_min" } else { "weight_offset" };
        ts.push((format!("{base}.{off}"), vec![rows, ng], Data::F16(offs)));
        deq.push((name, shape, d));
    }
    save(&dir.join("model.safetensors"), ts, None)?;
    Ok(deq)
}

/// One matrix in NVFP4 as ModelOpt stores it: the E2M1 codes two a byte (the even column in
/// the low nibble), an E4M3 scale per 16 weights of a row, and the tensor's factor
/// `max / 2688`; a weight is `code * scale * factor`. Returns them with the values they stand
/// for.
pub fn nvfp4(x: &[f32]) -> (Vec<u8>, Vec<u8>, f32, Vec<f32>) {
    const E2M1: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let amax = x.iter().fold(0f32, |a, v| a.max(v.abs())).max(1e-12);
    let factor = amax / 2688.0;
    let (mut codes, mut scales, mut values) = (Vec::with_capacity(x.len()), Vec::new(), Vec::with_capacity(x.len()));
    for blk in x.chunks(16) {
        let max = blk.iter().fold(0f32, |a, v| a.max(v.abs()));
        let byte = crate::glimmer::e4m3_byte((max / 6.0 / factor).clamp(2f32.powi(-9), 448.0));
        let s = crate::ggml::e4m3_to_f32(byte) * factor;
        scales.push(byte);
        for &v in blk {
            let a = (v / s).abs();
            let code = E2M1
                .iter()
                .enumerate()
                .min_by(|p, q| (p.1 - a).abs().total_cmp(&(q.1 - a).abs()))
                .map_or(0, |(i, _)| i);
            codes.push(code as u8 | if v < 0.0 { 8 } else { 0 });
            values.push((E2M1[code] * crate::ggml::e4m3_to_f32(byte) * factor).copysign(v));
        }
    }
    (pack_nibbles(&codes), scales, factor, values)
}

/// Writes the checkpoint of `config` into `dir` in the layout of the NVFP4 release (ModelOpt's:
/// `quantization_config.quant_method: modelopt`): the decoder's matrices, embedding and head
/// as `weight` (packed E2M1 codes), `weight_scale` (E4M3, one per 16 weights) and
/// `weight_scale_2` (the tensor's factor), the MLP's projections with the scale of their
/// quantized activations (`input_scale`: [`crate::glimmer::nvfp4_act`]); the vision tower's
/// `mlp.fc1` in NVFP4 too and its other matrices in MXFP8 (`weight` in E4M3,
/// `weight_scale_inv`); everything else in bf16. Returns the tensors the codes stand for.
pub fn write_tiny_nvfp4(dir: &Path, config: &Value) -> Result<Vec<Values>> {
    let mut config = config.clone();
    config["quantization_config"] = json!({
        "quant_method": "modelopt", "quant_algo": "MIXED_PRECISION", "kv_cache_quant_algo": null,
        "producer": {"name": "modelopt", "version": "0.39.0"},
    });
    write_side_files(dir, &config)?;
    let mut ts: Tensors = Vec::new();
    let mut deq = Vec::new();
    for (name, shape, x) in tensors(&config) {
        let text = name.starts_with("model.language_model.") || name == "lm_head.weight";
        let base = name.trim_end_matches(".weight").to_string();
        // The tower's layers: `mlp.fc1` in NVFP4 like the decoder's, the others in MXFP8 (E4M3
        // weights, a power of two per 32 of a row as an E8M0 byte).
        let tower = shape.len() == 2 && name.starts_with("model.vision_tower.layers.");
        if tower && !base.ends_with("mlp.fc1") {
            let (rows, cols) = (shape[0], shape[1]);
            anyhow::ensure!(cols.is_multiple_of(32), "{name}: {cols} columns in blocks of 32");
            let (mut w, mut e, mut vals) = (Vec::new(), Vec::new(), Vec::new());
            for blk in x.chunks(32) {
                let amax = blk.iter().fold(0f32, |a, v| a.max(v.abs())).max(1e-30);
                let p = (amax / 448.0).log2().ceil() as i32;
                e.push((p + 127) as u8);
                for &v in blk {
                    let b = crate::glimmer::e4m3_byte((v.abs() * 2f32.powi(-p)).min(448.0));
                    w.push(b | if v < 0.0 { 0x80 } else { 0 });
                    vals.push((crate::ggml::e4m3_to_f32(b) * 2f32.powi(p)).copysign(v));
                }
            }
            ts.push((name.clone(), shape.clone(), Data::F8(w)));
            ts.push((format!("{base}.weight_scale_inv"), vec![rows, cols / 32], Data::U8(e)));
            deq.push((name, shape, vals));
            continue;
        }
        if shape.len() != 2 || !(text || tower) {
            deq.push((
                name.clone(),
                shape.clone(),
                x.iter().map(|&v| half::bf16::from_f32(v).to_f32()).collect(),
            ));
            ts.push((name, shape, Data::F(x)));
            continue;
        }
        let (rows, cols) = (shape[0], shape[1]);
        anyhow::ensure!(cols.is_multiple_of(16), "{name}: {cols} columns in blocks of 16");
        let (codes, scales, factor, values) = nvfp4(&x);
        let mlp = base.contains(".mlp.");
        ts.push((name.clone(), vec![rows, cols / 2], Data::U8(codes)));
        ts.push((format!("{base}.weight_scale"), vec![rows, cols / 16], Data::F8(scales)));
        // (The release has a scalar for the MLP's and one value for the others.)
        let one = if mlp { vec![] } else { vec![1] };
        ts.push((format!("{base}.weight_scale_2"), one, Data::F32(vec![factor])));
        if mlp {
            // A scale that saturates a few of the largest activations, as a calibrated one does.
            let s = if base.ends_with("down_proj") { 0.004 } else { 0.0015 };
            ts.push((format!("{base}.input_scale"), vec![], Data::F32(vec![s])));
        }
        deq.push((name, shape, values));
    }
    save(&dir.join("model.safetensors"), ts, None)?;
    Ok(deq)
}

/// How a tiny drafter's matrices are stored ([`write_tiny_draft`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DraftForm {
    Bf16,
    /// The INT4 drafter's packed codes (groups of 32 here).
    Int4,
    /// The NVFP4 drafter's (ModelOpt, weights only).
    Nvfp4,
}

/// The config of the tiny DFlash-2 drafter of the tiny model ([`tiny_config`]): two layers of
/// its width, blocks of 4, the streams entering layers 2 and 5.
pub fn tiny_draft_config(vocab: usize) -> Value {
    json!({
        "architectures": ["DFlash2DraftModel"], "model_type": "qwen3", "hidden_size": 64, "intermediate_size": 128,
        "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16, "rms_norm_eps": 1e-5,
        "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"}, "vocab_size": vocab,
        "hidden_act": "silu", "attention_bias": false, "tie_word_embeddings": false, "is_causal": false,
        "num_target_layers": 6, "bos_token_id": id("<|begin_of_text|>"),
        "eos_token_id": [id("<|end_of_text|>"), id("<|eot|>")],
        "dflash_config": {
            "block_size": 4, "mask_token_id": id("<|reserved_special_token_1818|>"), "target_layer_ids": [1, 4],
            "conv_kernel_size": 2, "conv_group_size": 16, "selector_rank": 8, "selector_top_k": 4,
        },
        "dtype": "bfloat16", "sliding_window": WINDOW, "use_sliding_window": true,
        "layer_types": ["sliding_attention", "sliding_attention"], "use_cache": false,
    })
}

/// Writes a tiny DFlash-2 drafter ([`tiny_draft_config`]) into `dir` as the release's
/// `-assistant` repositories store theirs (`form`): `config.json` and `model.safetensors`,
/// the projections of the context, of the attention and of the MLP in `form`, everything
/// else (norms, convolutions, the selector) in bf16.
pub fn write_tiny_draft(dir: &Path, config: &Value, form: DraftForm) -> Result<()> {
    let n = |k: &str| config[k].as_u64().unwrap() as usize;
    let d = &config["dflash_config"];
    let dn = |k: &str| d[k].as_u64().unwrap() as usize;
    let (h, v, inter) = (n("hidden_size"), n("vocab_size"), n("intermediate_size"));
    let (q, kv) = (n("num_attention_heads") * n("head_dim"), n("num_key_value_heads") * n("head_dim"));
    let (taps, groups, rank) = (dn("conv_kernel_size"), h / dn("conv_group_size"), dn("selector_rank"));
    let feats = d["target_layer_ids"].as_array().unwrap().len() * h;
    let mut rng = Rng(0xd2f1);
    let mat = |fan_in: usize, gain: f32| gain * (3.0 / fan_in as f32).sqrt();
    let mut ts: Tensors = Vec::new();
    // (name, shape, scale, bias, quantized in `form`).
    let mut add = |name: String, shape: &[usize], scale: f32, bias: f32, quant: bool| -> Result<()> {
        let len: usize = shape.iter().product();
        let x: Vec<f32> = (0..len).map(|_| bias + scale * rng.next()).collect();
        let base = name.trim_end_matches(".weight").to_string();
        match form {
            DraftForm::Nvfp4 if quant => {
                let (codes, scales, factor, _) = nvfp4(&x);
                ts.push((name, vec![shape[0], shape[1] / 2], Data::U8(codes)));
                ts.push((format!("{base}.weight_scale"), vec![shape[0], shape[1] / 16], Data::F8(scales)));
                ts.push((format!("{base}.weight_scale_2"), vec![1], Data::F32(vec![factor])));
            }
            DraftForm::Int4 if quant => {
                let g = 32;
                anyhow::ensure!(shape[1].is_multiple_of(g), "{name}: {} columns in groups of {g}", shape[1]);
                let (mut codes, mut scales, mut offs) = (Vec::new(), Vec::new(), Vec::new());
                for w in x.chunks(g) {
                    let (s, o, c) = fractional_q4(w);
                    scales.push(s);
                    offs.push(o);
                    codes.extend(c);
                }
                ts.push((
                    format!("{base}.weight_packed"),
                    vec![shape[0], shape[1] / 2],
                    Data::U8(pack_nibbles(&codes)),
                ));
                ts.push((format!("{base}.weight_scale"), vec![shape[0], shape[1] / g], Data::F16(scales)));
                ts.push((format!("{base}.weight_offset"), vec![shape[0], shape[1] / g], Data::F16(offs)));
            }
            _ => ts.push((name, shape.to_vec(), Data::F(x))),
        }
        Ok(())
    };
    add("fc.weight".into(), &[h, feats], mat(feats, 2.0), 0.0, true)?;
    add("hidden_norm.weight".into(), &[h], 0.2, 1.0, false)?;
    add("norm.weight".into(), &[h], 0.2, 1.0, false)?;
    for l in 0..n("num_hidden_layers") {
        let lp = format!("layers.{l}.");
        add(format!("{lp}input_layernorm.weight"), &[h], 0.2, 1.0, false)?;
        add(format!("{lp}post_attention_layernorm.weight"), &[h], 0.2, 1.0, false)?;
        add(format!("{lp}self_attn.q_proj.weight"), &[q, h], mat(h, 3.0), 0.0, true)?;
        add(format!("{lp}self_attn.k_proj.weight"), &[kv, h], mat(h, 3.0), 0.0, true)?;
        add(format!("{lp}self_attn.v_proj.weight"), &[kv, h], mat(h, 2.0), 0.0, true)?;
        add(format!("{lp}self_attn.o_proj.weight"), &[h, q], mat(q, 2.0), 0.0, true)?;
        add(format!("{lp}self_attn.q_norm.weight"), &[n("head_dim")], 0.2, 1.0, false)?;
        add(format!("{lp}self_attn.k_norm.weight"), &[n("head_dim")], 0.2, 1.0, false)?;
        add(format!("{lp}mlp.gate_proj.weight"), &[inter, h], mat(h, 2.0), 0.0, true)?;
        add(format!("{lp}mlp.up_proj.weight"), &[inter, h], mat(h, 2.0), 0.0, true)?;
        add(format!("{lp}mlp.down_proj.weight"), &[h, inter], mat(inter, 2.0), 0.0, true)?;
        for cv in ["attention_conv", "mlp_conv"] {
            // (The base kernel of a trained drafter is near the identity: 1 on the row itself.)
            add(format!("{lp}{cv}.base_kernel"), &[2, taps, h], 0.5, 0.5, false)?;
            add(
                format!("{lp}{cv}.kernel_projection.weight"),
                &[2 * taps * groups, h],
                mat(h, 0.5),
                0.0,
                false,
            )?;
        }
    }
    // (The INT4 release names the codebooks without `.weight`.)
    let w = if form == DraftForm::Int4 { "" } else { ".weight" };
    add(format!("candidate_selector.predecessor_codebook{w}"), &[v, rank], 1.0, 0.0, false)?;
    add(format!("candidate_selector.successor_codebook{w}"), &[v, rank], 1.0, 0.0, false)?;
    add(
        "candidate_selector.hidden_projection.weight".into(),
        &[rank, h],
        mat(h, 2.0),
        0.0,
        false,
    )?;
    let mut config = config.clone();
    match form {
        DraftForm::Bf16 => {}
        DraftForm::Int4 => {
            config["quantization_config"] = json!({"quant_method": "fractional_q4", "bits": 4, "group_size": 32, "format": "packed"});
        }
        DraftForm::Nvfp4 => {
            config["quantization_config"] = json!({"quant_method": "modelopt", "quant_algo": "W4A16_NVFP4", "group_size": 16});
        }
    }
    std::fs::create_dir_all(dir)?;
    std::fs::write(dir.join("config.json"), config.to_string())?;
    save(&dir.join("model.safetensors"), ts, None)
}

/// Rows of a query or key projection (`[heads * hd, cols]`) from the release's order (the two
/// halves of a rotary pair `hd / 2` apart) to a GGUF file's (side by side).
pub fn interleave_rows(x: &[f32], hd: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0f32; x.len()];
    for (r, row) in x.chunks(cols).enumerate() {
        let (head, i) = (r / hd, r % hd);
        let to = head * hd + if i < hd / 2 { 2 * i } else { 2 * (i - hd / 2) + 1 };
        out[to * cols..(to + 1) * cols].copy_from_slice(row);
    }
    out
}

/// Writes the decoder of the checkpoint in `dir` ([`write_tiny`]) as the GGUF file `path`, in
/// float32, as the release's `muse-glimmer` files are laid out: query and key rows with their
/// rotary pairs side by side, norm gains with their `1 +`, the query norm's gain
/// `qk_scale_factor`. The tokenizer goes into the header when the vocabulary is the tiny one.
pub fn write_tiny_gguf(dir: &Path, path: &Path) -> Result<()> {
    write_tiny_gguf_as(dir, path, &|_, _| None)
}

/// Like [`write_tiny_gguf`], with selected tensors quantized in the GGUF.
/// The callback receives the GGUF name and shape in row-major order.
pub fn write_tiny_gguf_as(dir: &Path, path: &Path, kind: &dyn Fn(&str, &[usize]) -> Option<crate::ggml::GgmlType>) -> Result<()> {
    use crate::deepseek4::tiny::{Meta, gguf_bytes_as};
    let config: Value = serde_json::from_slice(&std::fs::read(dir.join("config.json"))?)?;
    let t = &config["text_config"];
    let n = |k: &str| t[k].as_u64().unwrap() as usize;
    let (h, v, nl, inter, hd) = (
        n("hidden_size"),
        n("vocab_size"),
        n("num_hidden_layers"),
        n("intermediate_size"),
        n("head_dim"),
    );
    let (nh, nkv) = (n("num_attention_heads"), n("num_key_value_heads"));
    let files = crate::safetensors::ModelFiles::open(dir, true)?;
    let mut tensors: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
    let p = "model.language_model.";
    let get = |name: &str| files.f32(name).with_context(|| name.to_string());
    tensors.push(("token_embd.weight".into(), vec![v, h], get(&format!("{p}embed_tokens.weight"))?));
    tensors.push(("output.weight".into(), vec![v, h], get("lm_head.weight")?));
    tensors.push(("output_norm.weight".into(), vec![h], get(&format!("{p}norm.weight"))?));
    for l in 0..nl {
        let (blk, lp) = (format!("blk.{l}."), format!("{p}layers.{l}."));
        for (to, from) in [
            ("attn_norm", "input_layernorm"),
            ("post_attention_norm", "post_attention_layernorm"),
            ("ffn_norm", "pre_feedforward_layernorm"),
            ("post_ffw_norm", "post_feedforward_layernorm"),
        ] {
            // (The release's files hold these rounded to bf16; here they are exact, so that
            // the file computes what the folder does.)
            let g = get(&format!("{lp}{from}.weight"))?.into_iter().map(|w| w + 1.0).collect();
            tensors.push((format!("{blk}{to}.weight"), vec![h], g));
        }
        let q = interleave_rows(&get(&format!("{lp}self_attn.q_proj.weight"))?, hd, h);
        let k = interleave_rows(&get(&format!("{lp}self_attn.k_proj.weight"))?, hd, h);
        tensors.push((format!("{blk}attn_q.weight"), vec![nh * hd, h], q));
        tensors.push((format!("{blk}attn_k.weight"), vec![nkv * hd, h], k));
        for (to, from, shape) in [
            ("attn_v", "self_attn.v_proj", vec![nkv * hd, h]),
            ("attn_gate", "self_attn.gate_proj", vec![nh * hd, h]),
            ("attn_output", "self_attn.o_proj", vec![h, nh * hd]),
            ("ffn_gate", "mlp.gate_proj", vec![inter, h]),
            ("ffn_up", "mlp.up_proj", vec![inter, h]),
            ("ffn_down", "mlp.down_proj", vec![h, inter]),
        ] {
            tensors.push((format!("{blk}{to}.weight"), shape, get(&format!("{lp}{from}.weight"))?));
        }
        let qs = t["qk_scale_factor"].as_f64().unwrap() as f32;
        tensors.push((format!("{blk}attn_q_norm.weight"), vec![hd], vec![qs; hd]));
        tensors.push((format!("{blk}attn_k_norm.weight"), vec![hd], vec![1.0; hd]));
    }
    let pattern: Vec<bool> = t["layer_types"]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x == "sliding_attention")
        .collect();
    let a = "muse-glimmer";
    let f = |k: &str| t[k].as_f64().unwrap() as f32;
    let mut meta: Vec<(String, Meta)> = vec![
        ("general.architecture".into(), Meta::Str(a)),
        (format!("{a}.block_count"), Meta::U32(nl as u32)),
        (format!("{a}.embedding_length"), Meta::U32(h as u32)),
        (format!("{a}.feed_forward_length"), Meta::U32(inter as u32)),
        (format!("{a}.attention.head_count"), Meta::U32(nh as u32)),
        (format!("{a}.attention.head_count_kv"), Meta::U32(nkv as u32)),
        (format!("{a}.rope.freq_base"), Meta::F32(500000.0)),
        (format!("{a}.rope.freq_base_swa"), Meta::F32(500000.0)),
        (format!("{a}.attention.layer_norm_rms_epsilon"), Meta::F32(f("rms_norm_eps"))),
        (format!("{a}.attention.key_length"), Meta::U32(hd as u32)),
        (format!("{a}.attention.value_length"), Meta::U32(hd as u32)),
        (format!("{a}.final_logit_softcapping"), Meta::F32(f("final_logit_softcapping"))),
        (format!("{a}.logit_scale"), Meta::F32(f("output_multiplier"))),
        (format!("{a}.attention.sliding_window"), Meta::U32(n("sliding_window") as u32)),
        (format!("{a}.attention.sliding_window_pattern"), Meta::Bools(pattern)),
        (format!("{a}.rope.dimension_count"), Meta::U32(hd as u32)),
        (format!("{a}.vocab_size"), Meta::U32(v as u32)),
        (format!("{a}.context_length"), Meta::U32(1048576)),
    ];
    if v == TINY_VOCAB {
        // The model vocabulary by id (the 256 byte symbols), the added tokens as control tokens.
        let tok = tiny_tokenizer();
        let mut tokens: Vec<String> = (0..v).map(|i| format!("<unused{i}>")).collect();
        let mut types = vec![5i32; v];
        for (text, i) in tok["model"]["vocab"].as_object().context("tokenizer vocabulary")? {
            let i = i.as_u64().unwrap() as usize;
            tokens[i] = text.clone();
            types[i] = if i < 256 { 1 } else { 3 };
        }
        meta.push(("tokenizer.ggml.model".into(), Meta::Str("gpt2")));
        meta.push(("tokenizer.ggml.pre".into(), Meta::Str("inkling2")));
        meta.push(("tokenizer.ggml.tokens".into(), Meta::Strs(tokens)));
        meta.push(("tokenizer.ggml.token_type".into(), Meta::I32s(types)));
        meta.push(("tokenizer.ggml.merges".into(), Meta::Strs(Vec::new())));
        meta.push(("tokenizer.ggml.bos_token_id".into(), Meta::U32(id("<|begin_of_text|>"))));
        meta.push(("tokenizer.ggml.eos_token_id".into(), Meta::U32(id("<|end_of_text|>"))));
        meta.push(("tokenizer.ggml.eot_token_id".into(), Meta::U32(id("<|eot|>"))));
        meta.push(("tokenizer.ggml.padding_token_id".into(), Meta::U32(id("<|finetune_right_pad|>"))));
        meta.push(("tokenizer.ggml.add_bos_token".into(), Meta::Bool(true)));
    }
    let meta: Vec<(&str, Meta)> = meta
        .iter_mut()
        .map(|(k, v)| (k.as_str(), std::mem::replace(v, Meta::Bool(false))))
        .collect();
    std::fs::write(path, gguf_bytes_as(&meta, &tensors, kind)).with_context(|| path.display().to_string())
}

/// Writes the vision tower of the checkpoint in `dir` ([`write_tiny`]) as the `mmproj` file
/// `path`, in float32, as the release's is laid out: llama.cpp's `clip` names, one patch
/// embedding per frame, query and key rows (and biases) with their rotary pairs side by side.
pub fn write_tiny_mmproj(dir: &Path, path: &Path) -> Result<()> {
    use crate::deepseek4::tiny::{Meta, gguf_bytes};
    let config: Value = serde_json::from_slice(&std::fs::read(dir.join("config.json"))?)?;
    let vc = &config["vision_config"];
    let n = |k: &str| vc[k].as_u64().unwrap() as usize;
    let (d, vi, vl, nh, ps) = (
        n("hidden_size"),
        n("intermediate_size"),
        n("num_hidden_layers"),
        n("num_attention_heads"),
        n("patch_size"),
    );
    let (frames, positions) = (n("patch_temporal"), n("pos_emb_height") * n("pos_emb_width"));
    let ph = config["projector_hidden_size"].as_u64().unwrap() as usize;
    let h = config["text_config"]["hidden_size"].as_u64().unwrap() as usize;
    let oh = d * n("merge_size") * n("merge_size");
    let files = crate::safetensors::ModelFiles::open(dir, true)?;
    let get = |name: &str| files.f32(name).with_context(|| name.to_string());
    let p = "model.vision_tower.";
    let mut tensors: Vec<Values> = Vec::new();
    let px = 3 * ps * ps;
    let pe = get(&format!("{p}patch_embedder.patch_embedding.weight"))?;
    for t in 0..frames {
        let part: Vec<f32> = pe.chunks(px * frames).flat_map(|r| r[t * px..(t + 1) * px].to_vec()).collect();
        let name = if t == 0 {
            "v.patch_embd.weight".to_string()
        } else {
            format!("v.patch_embd.weight.{t}")
        };
        tensors.push((name, vec![d, 3, ps, ps], part));
    }
    let table = get(&format!("{p}patch_embedder.position_embedding_table.weight"))?;
    tensors.push(("v.position_embd.weight".into(), vec![positions, d], table));
    for (to, from) in [("pre_ln", "ln_pre"), ("post_ln", "ln_post")] {
        for s in ["weight", "bias"] {
            tensors.push((format!("v.{to}.{s}"), vec![d], get(&format!("{p}{from}.{s}"))?));
        }
    }
    let hd = d / nh;
    for l in 0..vl {
        let (blk, lp) = (format!("v.blk.{l}."), format!("{p}layers.{l}."));
        for (to, from, rows, cols) in [
            ("ln1", "norm1", d, 0),
            ("ln2", "norm2", d, 0),
            ("attn_q", "attn.q_proj", d, d),
            ("attn_k", "attn.k_proj", d, d),
            ("attn_v", "attn.v_proj", d, d),
            ("attn_out", "attn.proj", d, d),
            ("ffn_up", "mlp.fc1", vi, d),
            ("ffn_down", "mlp.fc2", d, vi),
        ] {
            let (mut w, mut b) = (get(&format!("{lp}{from}.weight"))?, get(&format!("{lp}{from}.bias"))?);
            if matches!(to, "attn_q" | "attn_k") {
                w = interleave_rows(&w, hd, cols);
                b = interleave_rows(&b, hd, 1);
            }
            let shape = if cols == 0 { vec![rows] } else { vec![rows, cols] };
            tensors.push((format!("{blk}{to}.weight"), shape, w));
            tensors.push((format!("{blk}{to}.bias"), vec![rows], b));
        }
    }
    for (i, (from, shape)) in [
        ("model.vision_adapter.fc1.weight", vec![ph, oh]),
        ("model.vision_adapter.fc2.weight", vec![ph, ph]),
        ("model.vision_projection.weight", vec![h, ph]),
    ]
    .into_iter()
    .enumerate()
    {
        tensors.push((format!("mm.{i}.weight"), shape, get(from)?));
    }
    let eps = vc["layer_norm_eps"].as_f64().unwrap() as f32;
    let meta: Vec<(&str, Meta)> = vec![
        ("general.architecture", Meta::Str("clip")),
        ("general.type", Meta::Str("mmproj")),
        ("clip.has_vision_encoder", Meta::Bool(true)),
        ("clip.vision.projection_dim", Meta::U32(h as u32)),
        ("clip.vision.patch_size", Meta::U32(ps as u32)),
        ("clip.vision.embedding_length", Meta::U32(d as u32)),
        ("clip.vision.feed_forward_length", Meta::U32(vi as u32)),
        ("clip.vision.block_count", Meta::U32(vl as u32)),
        ("clip.vision.attention.head_count", Meta::U32(nh as u32)),
        ("clip.vision.attention.layer_norm_epsilon", Meta::F32(eps)),
        ("clip.vision.spatial_merge_size", Meta::U32(n("merge_size") as u32)),
        ("clip.vision.projector_type", Meta::Str(crate::glimmer_vision::PROJECTOR)),
    ];
    std::fs::write(path, gguf_bytes(&meta, &tensors)).with_context(|| path.display().to_string())
}
