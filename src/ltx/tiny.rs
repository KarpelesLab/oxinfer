//! A tiny random LTX-2.5 release, for tests that run the pipeline end to end (the library, the
//! server's video route) without the real 22B / 12B checkpoints. The weights are noise from a
//! fixed-seed generator scaled so activations stay finite; the outputs are deterministic but
//! meaningless.
//!
//! [`write_tiny_release`] writes a folder in the release's layout, every part with the metadata
//! the loaders read:
//!
//! - `diffusion_models/ltx-2.5-22b-distilled-transformer-bf16.safetensors`: 2 blocks, video
//!   16 wide (2 heads of 8), audio 16 wide (2 heads of 8), 8 latent channels per stream, text
//!   connectors of one block and 4 registers;
//! - `text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors`: a Gemma 4 of 2 layers of 16
//!   (a sliding layer and a full one with `attention_k_eq_v`), a byte-level tokenizer, the two
//!   aggregate projections;
//! - `vae/ltx-2.5-video-vae-conv-bf16.safetensors`: encoder and decoder of three `compress_all`
//!   stages (8x in time, 32x in space with the 4x patch);
//! - `vae/ltx-2.5-audio-vae-bf16.safetensors`: the audio decoder (2 latent channels of 4 bins to
//!   16 mel bins), a vocoder of 160 samples per mel frame and a bandwidth extension (x3);
//! - the spatial upsampler and the duration head.

use anyhow::{Context, Result};
use serde_json::{Value, json};
use std::path::Path;

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 40) as f32 / (1u64 << 23) as f32 - 1.0
    }
}

/// Tensors of one safetensors file, written by hand (float32 unless named otherwise).
struct Tensors {
    list: Vec<(String, &'static str, Vec<usize>, Vec<u8>)>,
    meta: serde_json::Map<String, Value>,
    rng: Rng,
    /// Matrices (`*.weight` of two dimensions) as bfloat16.
    bf16: bool,
    /// The transformer blocks' projections (inputs a multiple of 256, not the gates) as
    /// ComfyUI's int8 ConvRot weights (`int8_tensorwise`, `convrot`: rows rotated over groups of
    /// 256, one scale per row).
    int8_convrot: bool,
    /// The same projections as ComfyUI's scaled FP8 (`float8_e4m3fn` with one float32
    /// `weight_scale` per matrix, LTX-2.3's `-fp8` files' form).
    fp8: bool,
}

impl Tensors {
    fn new(seed: u64) -> Self {
        Self {
            list: Vec::new(),
            meta: serde_json::Map::new(),
            rng: Rng(seed),
            bf16: false,
            int8_convrot: false,
            fp8: false,
        }
    }

    fn put(&mut self, name: &str, shape: &[usize], v: &[f32]) {
        debug_assert_eq!(v.len(), shape.iter().product::<usize>(), "{name}");
        if self.int8_convrot
            && shape.len() == 2
            && shape[1].is_multiple_of(256)
            && name.contains("transformer_blocks.")
            && !name.contains("gate_logits")
            && let Some(base) = name.strip_suffix(".weight")
        {
            let (n, k) = (shape[0], shape[1]);
            let mut q = Vec::with_capacity(n * k);
            let mut sc = Vec::with_capacity(n);
            for row in v.chunks(k) {
                let mut r = row.to_vec();
                r.as_chunks_mut::<256>().0.iter_mut().for_each(|g| crate::hadamard::fwht_regular(g));
                let s = r.iter().fold(0f32, |m, x| m.max(x.abs())).max(1e-12) / 127.0;
                q.extend(r.iter().map(|x| (x / s).round().clamp(-127.0, 127.0) as i8 as u8));
                sc.push(s);
            }
            self.list.push((name.to_string(), "I8", shape.to_vec(), q));
            self.list.push((
                format!("{base}.weight_scale"),
                "F32",
                vec![n, 1],
                sc.iter().flat_map(|x| x.to_le_bytes()).collect(),
            ));
            let conf = br#"{"format": "int8_tensorwise", "convrot": true}"#;
            self.list
                .push((format!("{base}.comfy_quant"), "U8", vec![conf.len()], conf.to_vec()));
            return;
        }
        if self.fp8
            && shape.len() == 2
            && name.contains("transformer_blocks.")
            && !name.contains("gate_logits")
            && let Some(base) = name.strip_suffix(".weight")
        {
            // The scale puts the largest value at 448 (E4M3's largest); each value the nearest code.
            let s = v.iter().fold(0f32, |m, x| m.max(x.abs())).max(1e-12) / 448.0;
            let table: Vec<f32> = (0..=255u8).map(crate::ggml::e4m3_to_f32).collect();
            let q = v
                .iter()
                .map(|&x| {
                    let t = x / s;
                    (0..=255u8)
                        .filter(|&c| table[c as usize].is_finite())
                        .min_by(|&a, &b| (table[a as usize] - t).abs().total_cmp(&(table[b as usize] - t).abs()))
                        .unwrap_or(0)
                })
                .collect();
            self.list.push((name.to_string(), "F8_E4M3", shape.to_vec(), q));
            self.list
                .push((format!("{base}.weight_scale"), "F32", vec![], s.to_le_bytes().to_vec()));
            return;
        }
        if self.bf16 && shape.len() == 2 && name.ends_with(".weight") {
            let b = v.iter().flat_map(|x| half::bf16::from_f32(*x).to_le_bytes()).collect();
            self.list.push((name.to_string(), "BF16", shape.to_vec(), b));
            return;
        }
        self.list.push((
            name.to_string(),
            "F32",
            shape.to_vec(),
            v.iter().flat_map(|x| x.to_le_bytes()).collect(),
        ));
    }

    fn uni(&mut self, name: &str, shape: &[usize], scale: f32, bias: f32) {
        let v: Vec<f32> = (0..shape.iter().product::<usize>())
            .map(|_| bias + scale * self.rng.next())
            .collect();
        self.put(name, shape, &v);
    }

    /// A weight of unit gain over its fan-in (all but the first dimension).
    fn mat(&mut self, name: &str, shape: &[usize], gain: f32) {
        let fan_in: usize = shape[1..].iter().product();
        self.uni(name, shape, gain * (3.0 / fan_in as f32).sqrt(), 0.0);
    }

    fn lin(&mut self, p: &str, o: usize, i: usize, gain: f32, bias: bool) {
        self.mat(&format!("{p}.weight"), &[o, i], gain);
        if bias {
            self.uni(&format!("{p}.bias"), &[o], 0.02, 0.0);
        }
    }

    fn ones(&mut self, name: &str, n: usize) {
        self.uni(name, &[n], 0.1, 1.0);
    }

    fn bytes(&mut self, name: &str, b: &[u8]) {
        self.list.push((name.to_string(), "U8", vec![b.len()], b.to_vec()));
    }

    /// A metadata entry: a string as it is, anything else as its JSON text.
    fn meta(&mut self, k: &str, v: Value) {
        let s = match v {
            Value::String(s) => s,
            v => v.to_string(),
        };
        self.meta.insert(k.to_string(), Value::String(s));
    }

    fn write(mut self, path: &Path) -> Result<()> {
        // Float32 tensors first: every one then starts 4-byte aligned.
        self.list.sort_by_key(|t| t.1 != "F32");
        let mut head = serde_json::Map::new();
        head.insert("__metadata__".into(), Value::Object(std::mem::take(&mut self.meta)));
        let mut data = Vec::new();
        for (name, dtype, shape, bytes) in self.list {
            head.insert(
                name,
                json!({"dtype": dtype, "shape": shape, "data_offsets": [data.len(), data.len() + bytes.len()]}),
            );
            data.extend(bytes);
        }
        let mut head = Value::Object(head).to_string();
        while !head.len().is_multiple_of(8) {
            head.push(' ');
        }
        let mut file = (head.len() as u64).to_le_bytes().to_vec();
        file.extend_from_slice(head.as_bytes());
        file.extend(data);
        if let Some(d) = path.parent() {
            std::fs::create_dir_all(d).with_context(|| d.display().to_string())?;
        }
        std::fs::write(path, file).with_context(|| path.display().to_string())
    }
}

const D: usize = 16;
const HEADS: usize = 2;
const HD: usize = 8;
const AD: usize = 16;
const LAT: usize = 8;
const TEXT_H: usize = 16;
const TEXT_LAYERS: usize = 2;
const VOCAB: usize = 260;
const BOS: usize = 256;

fn attn(t: &mut Tensors, p: &str, q_dim: usize, ctx: usize, heads: usize, hd: usize) {
    let inner = heads * hd;
    t.lin(&format!("{p}.to_q"), inner, q_dim, 1.0, true);
    t.lin(&format!("{p}.to_k"), inner, ctx, 1.0, true);
    t.lin(&format!("{p}.to_v"), inner, ctx, 1.0, true);
    t.lin(&format!("{p}.to_out.0"), q_dim, inner, 0.5, true);
    t.lin(&format!("{p}.to_gate_logits"), heads, q_dim, 0.5, true);
    t.ones(&format!("{p}.q_norm.weight"), inner);
    t.ones(&format!("{p}.k_norm.weight"), inner);
}

fn ff(t: &mut Tensors, p: &str, dim: usize, bias: bool) {
    t.lin(&format!("{p}.net.0.proj"), 4 * dim, dim, 1.0, bias);
    t.lin(&format!("{p}.net.2"), dim, 4 * dim, 0.5, bias);
}

fn ada(t: &mut Tensors, p: &str, dim: usize, coeff: usize) {
    t.lin(&format!("{p}.emb.timestep_embedder.linear_1"), dim, 256, 1.0, true);
    t.lin(&format!("{p}.emb.timestep_embedder.linear_2"), dim, dim, 1.0, true);
    t.lin(&format!("{p}.linear"), coeff * dim, dim, 0.1, true);
}

/// A two-block transformer file of the sizes given (video width, heads, video head width, audio
/// width; LTX-2.3's layout with `v23`), for the device sessions' tests.
pub fn write_dit_sized(path: &Path, v23: bool, sizes: (usize, usize, usize, usize)) -> Result<()> {
    write_dit_sized_as(path, v23, sizes, false)
}

/// [`write_dit_sized`] with the matrices in bfloat16 with `bf16` (a full-size block for timing
/// a device pass).
pub fn write_dit_sized_as(path: &Path, v23: bool, sizes: (usize, usize, usize, usize), bf16: bool) -> Result<()> {
    write_dit_sized_quant(path, v23, sizes, bf16, false)
}

/// [`write_dit_sized_as`], with `int8_convrot` the blocks' projections as ComfyUI's int8
/// ConvRot weights (LTX-2.5's default file's form).
pub fn write_dit_sized_quant(path: &Path, v23: bool, sizes: (usize, usize, usize, usize), bf16: bool, int8_convrot: bool) -> Result<()> {
    let mut t = Tensors::new(11);
    t.bf16 = bf16;
    t.int8_convrot = int8_convrot;
    let config = dit_tensors_sized(&mut t, v23, sizes);
    t.meta("config", config);
    t.meta("model_version", json!(if v23 { "2.3.0" } else { "2.5.0" }));
    t.write(path)
}

/// [`write_dit_sized`] with the blocks' projections as ComfyUI's scaled FP8 (LTX-2.3's `-fp8`
/// files' form).
pub fn write_dit_sized_fp8(path: &Path, v23: bool, sizes: (usize, usize, usize, usize)) -> Result<()> {
    let mut t = Tensors::new(11);
    t.fp8 = true;
    let config = dit_tensors_sized(&mut t, v23, sizes);
    t.meta("config", config);
    t.meta("model_version", json!(if v23 { "2.3.0" } else { "2.5.0" }));
    t.write(path)
}

/// A rank-8 LoRA for [`write_dit_sized`]'s transformer of video width `d` and audio width `ad`:
/// on a video query, feed-forward and audio value layer of both blocks.
pub fn write_lora_sized(path: &Path, d: usize, ad: usize) -> Result<()> {
    let mut t = Tensors::new(21);
    t.meta("lora_alpha", json!(8));
    for b in 0..2 {
        for (m, o, i) in [("attn1.to_q", d, d), ("ff.net.0.proj", 4 * d, d), ("audio_attn1.to_v", ad, ad)] {
            let m = format!("transformer_blocks.{b}.{m}");
            t.uni(&format!("diffusion_model.{m}.lora_A.weight"), &[8, i], 1.0 / (i as f32).sqrt(), 0.0);
            t.uni(&format!("diffusion_model.{m}.lora_B.weight"), &[o, 8], 1.0, 0.0);
        }
    }
    t.write(path)
}

fn write_dit(path: &Path) -> Result<()> {
    let mut t = Tensors::new(11);
    let config = dit_tensors(&mut t, false);
    t.meta("config", config);
    t.meta("model_version", json!("2.5.0"));
    t.write(path)
}

/// The transformer's tensors into `t` and its `config` (LTX-2.3's with `v23`: feed-forward
/// biases, no keyframe embedding).
fn dit_tensors(t: &mut Tensors, v23: bool) -> Value {
    dit_tensors_sized(t, v23, (D, HEADS, HD, AD))
}

/// [`dit_tensors`] with the sizes given: video width, heads (of both streams), video head
/// width, audio width.
fn dit_tensors_sized(t: &mut Tensors, v23: bool, (dv, nh, hdv, adv): (usize, usize, usize, usize)) -> Value {
    let mut config = json!({"transformer": {
        "_class_name": "AVTransformer3DModel", "num_layers": 2, "num_attention_heads": nh, "attention_head_dim": hdv,
        "audio_num_attention_heads": nh, "audio_attention_head_dim": adv / nh, "in_channels": LAT, "out_channels": LAT,
        "audio_in_channels": LAT, "audio_out_channels": LAT, "cross_attention_dim": dv, "audio_cross_attention_dim": adv,
        "norm_eps": 1e-6, "positional_embedding_theta": 10000.0, "positional_embedding_max_pos": [20, 2048, 2048],
        "audio_positional_embedding_max_pos": [20], "timestep_scale_multiplier": 1000, "av_ca_timestep_scale_multiplier": 1000.0,
        "connector_num_layers": 1, "connector_num_attention_heads": nh, "connector_attention_head_dim": hdv,
        "audio_connector_num_attention_heads": nh, "audio_connector_attention_head_dim": adv / nh,
        "connector_num_learnable_registers": 4, "connector_positional_embedding_max_pos": [4096], "rope_type": "split",
        "caption_proj_before_connector": true, "frequencies_precision": "float64"
    }});
    if !v23 {
        config["transformer"]["ff_bias"] = json!(false);
        config["transformer"]["use_keyframes_abs_pos_embedding"] = json!(true);
    }
    let p = "model.diffusion_model.";
    for i in 0..2 {
        let b = format!("{p}transformer_blocks.{i}");
        attn(t, &format!("{b}.attn1"), dv, dv, nh, hdv);
        attn(t, &format!("{b}.attn2"), dv, dv, nh, hdv);
        ff(t, &format!("{b}.ff"), dv, v23);
        attn(t, &format!("{b}.audio_attn1"), adv, adv, nh, adv / nh);
        attn(t, &format!("{b}.audio_attn2"), adv, adv, nh, adv / nh);
        ff(t, &format!("{b}.audio_ff"), adv, v23);
        attn(t, &format!("{b}.audio_to_video_attn"), dv, adv, nh, adv / nh);
        attn(t, &format!("{b}.video_to_audio_attn"), adv, dv, nh, adv / nh);
        t.uni(&format!("{b}.scale_shift_table"), &[9, dv], 0.1, 0.0);
        t.uni(&format!("{b}.audio_scale_shift_table"), &[9, adv], 0.1, 0.0);
        t.uni(&format!("{b}.prompt_scale_shift_table"), &[2, dv], 0.1, 0.0);
        t.uni(&format!("{b}.audio_prompt_scale_shift_table"), &[2, adv], 0.1, 0.0);
        t.uni(&format!("{b}.scale_shift_table_a2v_ca_video"), &[5, dv], 0.1, 0.0);
        t.uni(&format!("{b}.scale_shift_table_a2v_ca_audio"), &[5, adv], 0.1, 0.0);
    }
    t.lin(&format!("{p}patchify_proj"), dv, LAT, 1.0, true);
    t.lin(&format!("{p}audio_patchify_proj"), adv, LAT, 1.0, true);
    t.lin(&format!("{p}proj_out"), LAT, dv, 1.0, true);
    t.lin(&format!("{p}audio_proj_out"), LAT, adv, 1.0, true);
    t.uni(&format!("{p}scale_shift_table"), &[2, dv], 0.1, 0.0);
    t.uni(&format!("{p}audio_scale_shift_table"), &[2, adv], 0.1, 0.0);
    if !v23 {
        t.uni(&format!("{p}keyframes_abs_pos_embedding"), &[1, dv], 0.1, 0.0);
    }
    ada(t, &format!("{p}adaln_single"), dv, 9);
    ada(t, &format!("{p}audio_adaln_single"), adv, 9);
    ada(t, &format!("{p}prompt_adaln_single"), dv, 2);
    ada(t, &format!("{p}audio_prompt_adaln_single"), adv, 2);
    ada(t, &format!("{p}av_ca_video_scale_shift_adaln_single"), dv, 4);
    ada(t, &format!("{p}av_ca_audio_scale_shift_adaln_single"), adv, 4);
    ada(t, &format!("{p}av_ca_a2v_gate_adaln_single"), dv, 1);
    ada(t, &format!("{p}av_ca_v2a_gate_adaln_single"), adv, 1);
    for (name, dim) in [("video_embeddings_connector", dv), ("audio_embeddings_connector", adv)] {
        let c = format!("{p}{name}");
        attn(t, &format!("{c}.transformer_1d_blocks.0.attn1"), dim, dim, nh, dim / nh);
        ff(t, &format!("{c}.transformer_1d_blocks.0.ff"), dim, true);
        t.uni(&format!("{c}.learnable_registers"), &[4, dim], 1.0, 0.0);
    }
    config
}

/// A byte-level BPE `tokenizer.json`: every byte one token (ids 0 to 255), no merges, `<bos>`
/// at 256.
fn tokenizer_json() -> Value {
    let printable = |b: u32| (0x21..=0x7e).contains(&b) || (0xa1..=0xac).contains(&b) || (0xae..=0xff).contains(&b);
    let mut vocab = serde_json::Map::new();
    let mut extra = 0;
    for b in 0..256u32 {
        let c = if printable(b) {
            char::from_u32(b).unwrap()
        } else {
            extra += 1;
            char::from_u32(255 + extra).unwrap()
        };
        vocab.insert(c.to_string(), json!(b));
    }
    vocab.insert("<bos>".into(), json!(BOS));
    let added = vec![
        json!({"id": BOS, "content": "<bos>", "single_word": false, "lstrip": false, "rstrip": false,
                            "normalized": false, "special": true}),
    ];
    let byte_level = json!({"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false});
    json!({
        "version": "1.0", "truncation": null, "padding": null, "added_tokens": added,
        "normalizer": null, "pre_tokenizer": byte_level, "post_processor": byte_level, "decoder": byte_level,
        "model": {
            "type": "BPE", "dropout": null, "unk_token": null, "continuing_subword_prefix": "", "end_of_word_suffix": "",
            "fuse_unk": false, "byte_fallback": false, "ignore_merges": false, "vocab": vocab, "merges": [],
        },
    })
}

fn write_text_encoder(path: &Path) -> Result<()> {
    let mut t = Tensors::new(12);
    let (h, heads, hd, ghd) = (TEXT_H, 2, 8, 16);
    let gc = json!({"model_type": "gemma4_unified", "text_config": {
        "model_type": "gemma4_unified_text", "hidden_size": h, "intermediate_size": 32, "num_hidden_layers": TEXT_LAYERS,
        "num_attention_heads": heads, "num_key_value_heads": 1, "head_dim": hd, "global_head_dim": ghd,
        "num_global_key_value_heads": 1, "attention_k_eq_v": true, "vocab_size": VOCAB, "hidden_size_per_layer_input": 0,
        "sliding_window": 16, "final_logit_softcapping": 30.0, "rms_norm_eps": 1e-6, "bos_token_id": BOS,
        "layer_types": ["sliding_attention", "full_attention"], "tie_word_embeddings": true,
        "hidden_activation": "gelu_pytorch_tanh", "use_bidirectional_attention": "vision", "num_kv_shared_layers": 0,
        "rope_parameters": {"full_attention": {"partial_rotary_factor": 0.25, "rope_theta": 1000000.0, "rope_type": "proportional"},
                            "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"}}
    }});
    t.meta("gemma_config", gc);
    t.uni("model.embed_tokens.weight", &[VOCAB, h], 1.0, 0.0);
    t.ones("model.norm.weight", h);
    for l in 0..TEXT_LAYERS {
        let lp = format!("model.layers.{l}.");
        let full = l == 1;
        let d = if full { ghd } else { hd };
        for n in [
            "input_layernorm",
            "post_attention_layernorm",
            "pre_feedforward_layernorm",
            "post_feedforward_layernorm",
        ] {
            t.ones(&format!("{lp}{n}.weight"), h);
        }
        t.uni(&format!("{lp}layer_scalar"), &[1], 0.0, 1.0);
        t.lin(&format!("{lp}self_attn.q_proj"), heads * d, h, 1.0, false);
        t.lin(&format!("{lp}self_attn.k_proj"), d, h, 1.0, false);
        if !full {
            t.lin(&format!("{lp}self_attn.v_proj"), d, h, 1.0, false);
        }
        t.lin(&format!("{lp}self_attn.o_proj"), h, heads * d, 0.5, false);
        t.ones(&format!("{lp}self_attn.q_norm.weight"), d);
        t.ones(&format!("{lp}self_attn.k_norm.weight"), d);
        t.lin(&format!("{lp}mlp.gate_proj"), 32, h, 1.0, false);
        t.lin(&format!("{lp}mlp.up_proj"), 32, h, 1.0, false);
        t.lin(&format!("{lp}mlp.down_proj"), h, 32, 0.5, false);
    }
    let flat = h * (TEXT_LAYERS + 1);
    t.lin("text_embedding_projection.video_aggregate_embed", D, flat, 1.0, true);
    t.lin("text_embedding_projection.audio_aggregate_embed", AD, flat, 1.0, true);
    t.bytes("tokenizer_json", tokenizer_json().to_string().as_bytes());
    t.write(path)
}

fn conv3(t: &mut Tensors, p: &str, o: usize, i: usize, gain: f32) {
    t.mat(&format!("{p}.weight"), &[o, i, 3, 3, 3], gain);
    t.uni(&format!("{p}.bias"), &[o], 0.02, 0.0);
}

fn write_video_vae(path: &Path) -> Result<()> {
    let mut t = Tensors::new(13);
    let config = video_vae_tensors(&mut t, "");
    t.meta("config", config);
    t.write(path)
}

/// The video VAE's tensors (names after `pfx`: `vae.` in a monolith) and its `config`.
fn video_vae_tensors(t: &mut Tensors, pfx: &str) -> Value {
    let c = 8;
    let blocks = json!([["compress_all", {"multiplier": 1}], ["compress_all", {"multiplier": 1}], ["compress_all", {"multiplier": 1}]]);
    let enc_blocks = json!([["compress_all_res", {"multiplier": 1}], ["res_x", {"num_layers": 1}], ["compress_all_res", {"multiplier": 1}], ["compress_all_res", {"multiplier": 1}]]);
    let config = json!({"vae": {"_class_name": "CausalVideoAutoencoder", "latent_channels": LAT, "patch_size": 4, "norm_layer": "pixel_norm",
        "causal_decoder": false, "timestep_conditioning": false, "encoder_blocks": enc_blocks, "decoder_blocks": blocks,
        "decoder_base_channels": c, "latent_log_var": "uniform", "spatial_padding_mode": "zeros"}});
    t.uni(&format!("{pfx}per_channel_statistics.mean-of-means"), &[LAT], 0.1, 0.0);
    t.uni(&format!("{pfx}per_channel_statistics.std-of-means"), &[LAT], 0.1, 1.0);
    conv3(t, &format!("{pfx}decoder.conv_in.conv"), c, LAT, 1.0);
    for i in 0..3 {
        conv3(t, &format!("{pfx}decoder.up_blocks.{i}.conv.conv"), 8 * c, c, 1.0);
    }
    conv3(t, &format!("{pfx}decoder.conv_out.conv"), 48, c, 1.0);
    conv3(t, &format!("{pfx}encoder.conv_in.conv"), c, 48, 1.0);
    for i in [0, 2, 3] {
        conv3(t, &format!("{pfx}encoder.down_blocks.{i}.conv.conv"), c / 8, c, 1.0);
    }
    for n in ["conv1", "conv2"] {
        conv3(t, &format!("{pfx}encoder.down_blocks.1.res_blocks.0.{n}.conv"), c, c, 0.5);
    }
    conv3(t, &format!("{pfx}encoder.conv_out.conv"), LAT + 1, c, 1.0);
    config
}

fn conv2(t: &mut Tensors, p: &str, o: usize, i: usize, k: usize) {
    t.mat(&format!("{p}.weight"), &[o, i, k, k], 1.0);
    t.uni(&format!("{p}.bias"), &[o], 0.02, 0.0);
}

fn lowpass() -> Vec<f32> {
    // A symmetric 12-tap low-pass (any normalized filter keeps the test finite).
    let v: Vec<f32> = (0..12).map(|i| 1.0 - ((i as f32 - 5.5) / 6.0).abs()).collect();
    let s: f32 = v.iter().sum();
    v.iter().map(|x| x / s).collect()
}

fn generator(t: &mut Tensors, p: &str, c0: usize, rates: &[usize], kernels: &[usize], cin: usize, bias_post: bool) {
    t.mat(&format!("{p}.conv_pre.weight"), &[c0, cin, 7], 1.0);
    t.uni(&format!("{p}.conv_pre.bias"), &[c0], 0.02, 0.0);
    let act = |t: &mut Tensors, ap: &str, c: usize| {
        t.uni(&format!("{ap}.act.alpha"), &[c], 0.1, 0.0);
        t.uni(&format!("{ap}.act.beta"), &[c], 0.1, 0.0);
        let f = lowpass();
        t.put(&format!("{ap}.upsample.filter"), &[1, 1, 12], &f);
        t.put(&format!("{ap}.downsample.lowpass.filter"), &[1, 1, 12], &f);
    };
    let mut c = c0;
    for (i, (&r, &k)) in rates.iter().zip(kernels).enumerate() {
        t.mat(&format!("{p}.ups.{i}.weight"), &[c, c / 2, k], 0.5);
        t.uni(&format!("{p}.ups.{i}.bias"), &[c / 2], 0.02, 0.0);
        let _ = r;
        c /= 2;
        for j in 0..3 {
            let rb = format!("{p}.resblocks.{}", i * 3 + j);
            let ks = [3, 5, 7][j];
            for d in 0..3 {
                act(t, &format!("{rb}.acts1.{d}"), c);
                act(t, &format!("{rb}.acts2.{d}"), c);
                t.mat(&format!("{rb}.convs1.{d}.weight"), &[c, c, ks], 0.3);
                t.uni(&format!("{rb}.convs1.{d}.bias"), &[c], 0.02, 0.0);
                t.mat(&format!("{rb}.convs2.{d}.weight"), &[c, c, ks], 0.3);
                t.uni(&format!("{rb}.convs2.{d}.bias"), &[c], 0.02, 0.0);
            }
        }
    }
    act(t, &format!("{p}.act_post"), c);
    t.mat(&format!("{p}.conv_post.weight"), &[2, c, 7], 0.5);
    if bias_post {
        t.uni(&format!("{p}.conv_post.bias"), &[2], 0.02, 0.0);
    }
}

fn write_audio_vae(path: &Path) -> Result<()> {
    let mut t = Tensors::new(14);
    let config = audio_vae_tensors(&mut t);
    t.meta("config", config);
    t.write(path)
}

/// The audio VAE's, vocoder's and bandwidth extension's tensors and their `config`.
fn audio_vae_tensors(t: &mut Tensors) -> Value {
    let mels = 16;
    let (n_fft, hop) = (32, 8);
    let gen_cfg = |rates: &[usize], kernels: &[usize], c0: usize| {
        json!({"upsample_initial_channel": c0, "resblock": "AMP1", "upsample_rates": rates, "resblock_kernel_sizes": [3, 5, 7],
               "upsample_kernel_sizes": kernels, "resblock_dilation_sizes": [[1, 3, 5], [1, 3, 5], [1, 3, 5]], "stereo": true,
               "use_tanh_at_final": false, "activation": "snakebeta", "use_bias_at_final": false})
    };
    let mut bwe = gen_cfg(&[3, 8], &[7, 16], 16);
    let o = bwe.as_object_mut().unwrap();
    o.insert("apply_final_activation".into(), json!(false));
    o.insert("input_sampling_rate".into(), json!(16000));
    o.insert("output_sampling_rate".into(), json!(48000));
    o.insert("hop_length".into(), json!(hop));
    o.insert("n_fft".into(), json!(n_fft));
    o.insert("num_mels".into(), json!(mels));
    let config = json!({"audio_vae": {"model": {"params": {"ddconfig": {"mel_bins": mels, "z_channels": 2, "ch": 8, "ch_mult": [1, 2, 4],
        "num_res_blocks": 1, "out_ch": 2, "norm_type": "pixel", "causality_axis": "height"}}}},
        "vocoder": {"vocoder": gen_cfg(&[5, 4, 8], &[11, 8, 16], 32), "bwe": bwe}});
    let p = "audio_vae.decoder";
    t.uni("audio_vae.per_channel_statistics.mean-of-means", &[LAT], 0.1, 0.0);
    t.uni("audio_vae.per_channel_statistics.std-of-means", &[LAT], 0.1, 1.0);
    conv2(t, &format!("{p}.conv_in.conv"), 32, 2, 3);
    for b in ["block_1", "block_2"] {
        conv2(t, &format!("{p}.mid.{b}.conv1.conv"), 32, 32, 3);
        conv2(t, &format!("{p}.mid.{b}.conv2.conv"), 32, 32, 3);
    }
    let mut cin = 32;
    for level in (0..3).rev() {
        let co = 8 << level;
        for i in 0..2 {
            let bp = format!("{p}.up.{level}.block.{i}");
            conv2(t, &format!("{bp}.conv1.conv"), co, cin, 3);
            conv2(t, &format!("{bp}.conv2.conv"), co, co, 3);
            if cin != co {
                conv2(t, &format!("{bp}.nin_shortcut.conv"), co, cin, 1);
            }
            cin = co;
        }
        if level != 0 {
            conv2(t, &format!("{p}.up.{level}.upsample.conv.conv"), co, co, 3);
        }
    }
    conv2(t, &format!("{p}.conv_out.conv"), 2, 8, 3);
    // The encoder (audio to video, IC-LoRA's source audio): the stereo mel at 8, 16, 32 channels,
    // halved twice along the mel bins and time, to 2 z channels (and as many log-variances) of 4
    // bins. Its own generator: the other tensors keep their values.
    let rng = std::mem::replace(&mut t.rng, Rng(77));
    let p = "audio_vae.encoder";
    conv2(t, &format!("{p}.conv_in.conv"), 8, 2, 3);
    let mut cin = 8;
    for level in 0..3 {
        let co = 8 << level;
        let bp = format!("{p}.down.{level}.block.0");
        conv2(t, &format!("{bp}.conv1.conv"), co, cin, 3);
        conv2(t, &format!("{bp}.conv2.conv"), co, co, 3);
        if cin != co {
            conv2(t, &format!("{bp}.nin_shortcut.conv"), co, cin, 1);
        }
        cin = co;
        if level != 2 {
            conv2(t, &format!("{p}.down.{level}.downsample.conv"), co, co, 3);
        }
    }
    for b in ["block_1", "block_2"] {
        conv2(t, &format!("{p}.mid.{b}.conv1.conv"), 32, 32, 3);
        conv2(t, &format!("{p}.mid.{b}.conv2.conv"), 32, 32, 3);
    }
    conv2(t, &format!("{p}.conv_out.conv"), 4, 32, 3);
    t.rng = rng;
    generator(t, "vocoder.vocoder", 32, &[5, 4, 8], &[11, 8, 16], 2 * mels, false);
    generator(t, "vocoder.bwe_generator", 16, &[3, 8], &[7, 16], 2 * mels, false);
    let nf = n_fft / 2 + 1;
    let mut basis = vec![0f32; 2 * nf * n_fft];
    for k in 0..nf {
        for j in 0..n_fft {
            let w = 0.5 - 0.5 * (2.0 * std::f32::consts::PI * j as f32 / n_fft as f32).cos();
            let a = 2.0 * std::f32::consts::PI * (k * j) as f32 / n_fft as f32;
            basis[k * n_fft + j] = w * a.cos();
            basis[(nf + k) * n_fft + j] = -w * a.sin();
        }
    }
    t.put("vocoder.mel_stft.stft_fn.forward_basis", &[2 * nf, 1, n_fft], &basis);
    t.put("vocoder.mel_stft.stft_fn.inverse_basis", &[2 * nf, 1, n_fft], &basis);
    t.uni("vocoder.mel_stft.mel_basis", &[mels, nf], 0.05, 0.05);
    config
}

fn write_upsampler(path: &Path) -> Result<()> {
    write_upsampler_scaled(path, false)
}

/// LTX-2.3's tiny x1.5 spatial upsampler (the rational resampler) alone, for the device
/// sessions' tests.
pub fn write_upsampler_x1_5(path: &Path) -> Result<()> {
    write_upsampler_scaled(path, true)
}

/// The spatial upsampler: x2, or with `x1_5` LTX-2.3's x1.5 rational resampler.
fn write_upsampler_scaled(path: &Path, x1_5: bool) -> Result<()> {
    let mut t = Tensors::new(if x1_5 { 17 } else { 15 });
    let mid = 32;
    t.meta(
        "config",
        json!({"_class_name": "LatentUpsampler", "in_channels": LAT, "mid_channels": mid, "num_blocks_per_stage": 1, "dims": 3,
               "spatial_upsample": true, "temporal_upsample": false, "spatial_scale": if x1_5 { 1.5 } else { 2.0 },
               "rational_resampler": x1_5}),
    );
    conv3(&mut t, "initial_conv", mid, LAT, 1.0);
    t.ones("initial_norm.weight", mid);
    t.uni("initial_norm.bias", &[mid], 0.02, 0.0);
    for s in ["res_blocks.0", "post_upsample_res_blocks.0"] {
        conv3(&mut t, &format!("{s}.conv1"), mid, mid, 0.5);
        conv3(&mut t, &format!("{s}.conv2"), mid, mid, 0.5);
        for n in ["norm1", "norm2"] {
            t.ones(&format!("{s}.{n}.weight"), mid);
            t.uni(&format!("{s}.{n}.bias"), &[mid], 0.02, 0.0);
        }
    }
    if x1_5 {
        t.mat("upsampler.conv.weight", &[9 * mid, mid, 3, 3], 1.0);
        t.uni("upsampler.conv.bias", &[9 * mid], 0.02, 0.0);
        let row = [1f32, 4.0, 6.0, 4.0, 1.0];
        let k: Vec<f32> = (0..25).map(|i| row[i / 5] * row[i % 5] / 256.0).collect();
        t.put("upsampler.blur_down.kernel", &[1, 1, 5, 5], &k);
    } else {
        t.mat("upsampler.0.weight", &[4 * mid, mid, 3, 3], 1.0);
        t.uni("upsampler.0.bias", &[4 * mid], 0.02, 0.0);
    }
    conv3(&mut t, "final_conv", LAT, mid, 1.0);
    t.write(path)
}

fn write_duration_head(path: &Path) -> Result<()> {
    let mut t = Tensors::new(16);
    let h = 16;
    t.meta("config", json!({"duration_head": {}}));
    let p = "duration_head";
    t.lin(&format!("{p}.video_input_proj"), h, D, 1.0, true);
    t.lin(&format!("{p}.audio_input_proj"), h, AD, 1.0, true);
    t.uni(&format!("{p}.video_modality_emb"), &[h], 0.1, 0.0);
    t.uni(&format!("{p}.audio_modality_emb"), &[h], 0.1, 0.0);
    t.uni(&format!("{p}.attention_pooler.query_tokens"), &[1, h], 0.1, 0.0);
    t.mat(&format!("{p}.attention_pooler.cross_attn.in_proj_weight"), &[3 * h, h], 1.0);
    t.uni(&format!("{p}.attention_pooler.cross_attn.in_proj_bias"), &[3 * h], 0.02, 0.0);
    t.lin(&format!("{p}.attention_pooler.cross_attn.out_proj"), h, h, 1.0, true);
    t.lin(&format!("{p}.mlp_hidden"), h, h, 1.0, true);
    // A log-duration near ln 1.9: clips of 44 to 47 frames at 24 fps, snapped to 41.
    t.mat(&format!("{p}.mlp_out.weight"), &[1, h], 0.01);
    t.put(&format!("{p}.mlp_out.bias"), &[1], &[1.9f32.ln()]);
    t.write(path)
}

/// Writes the tiny release (see the module docs) into `dir`.
pub fn write_tiny_release(dir: &Path) -> Result<()> {
    use super::files;
    write_dit(&dir.join(files::DISTILLED_BF16))?;
    write_text_encoder(&dir.join(files::TEXT_BF16))?;
    write_video_vae(&dir.join(files::VIDEO_VAE))?;
    write_audio_vae(&dir.join(files::AUDIO_VAE))?;
    write_upsampler(&dir.join(files::SPATIAL_UPSAMPLER))?;
    write_duration_head(&dir.join(files::DURATION_HEAD))
}

/// The tiny Gemma 3 text model's layers (the projections take `(layers + 1) hidden` features).
const GEMMA3_LAYERS: usize = 2;

/// Writes a tiny random LTX-2.3 release into `dir` in its layout: the distilled 1.1 checkpoint
/// (`ltx-2.3-22b-distilled-1.1.safetensors`: the transformer of [`write_tiny_release`]'s sizes
/// with feed-forward biases and no keyframe embedding, the video VAE under `vae.`, the audio
/// VAE and vocoder, the two text projections; `model_version` 2.3.0), the same transformer under
/// the dev name, the x2 and x1.5 spatial upsamplers, and the text encoder
/// (`gemma-3-12b-it-qat-q4_0-unquantized/`: [`crate::gemma3_tiny`]'s Gemma 3 of 2 layers with
/// its tokenizer, in Google's layout).
pub fn write_tiny_release_23(dir: &Path) -> Result<()> {
    use super::v23::files;
    let gemma = dir.join(super::v23::GEMMA_DIR);
    let gc = crate::gemma3_tiny::config_mm(json!({"num_hidden_layers": GEMMA3_LAYERS}));
    crate::gemma3_tiny::write_mm(&gemma, &gc, crate::gemma3_tiny::Layout::Google)?;
    let h = gc["text_config"]["hidden_size"].as_u64().context("hidden_size")? as usize;
    let mut t = Tensors::new(31);
    let mut config = dit_tensors(&mut t, true);
    let vc = video_vae_tensors(&mut t, "vae.");
    let ac = audio_vae_tensors(&mut t);
    let o = config.as_object_mut().context("config")?;
    o.insert("vae".into(), vc["vae"].clone());
    for k in ["audio_vae", "vocoder"] {
        o.insert(k.into(), ac[k].clone());
    }
    let flat = h * (GEMMA3_LAYERS + 1);
    t.lin("text_embedding_projection.video_aggregate_embed", D, flat, 1.0, true);
    t.lin("text_embedding_projection.audio_aggregate_embed", AD, flat, 1.0, true);
    t.meta("config", config);
    t.meta("model_version", json!("2.3.0"));
    let ckpt = dir.join(files::DISTILLED_11);
    t.write(&ckpt)?;
    std::fs::copy(&ckpt, dir.join(files::DEV))?;
    write_upsampler_scaled(&dir.join(files::SPATIAL_X2), false)?;
    write_upsampler_scaled(&dir.join(files::SPATIAL_X1_5), true)
}

#[cfg(test)]
mod tests {
    use super::super::{ImageCond, Params, Paths, Pipeline};
    use super::*;

    struct TempDir(std::path::PathBuf);
    impl TempDir {
        fn new(tag: &str) -> Self {
            let d = crate::testdir::path(&format!("ltx-{tag}"));
            let _ = std::fs::remove_dir_all(&d);
            Self(d)
        }
    }
    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    /// `--profile`'s record of the parts (`ltx::prof`): a two-stage run on the CPU names each
    /// part, the prompt's encoders, both stages, the video and audio decoders, on the host.
    #[test]
    fn profile_names_the_parts() {
        let d = TempDir::new("profile");
        write_tiny_release(&d.0).unwrap();
        let pipe = Pipeline::load(Paths::resolve(&d.0).unwrap()).unwrap();
        let mut p = Params::new("a test prompt");
        (p.width, p.height, p.frames) = (64, 128, Some(9));
        super::super::prof::set(true);
        let v = crate::gpu::on_cpu(|| pipe.generate(&p, &mut |_: &str, _: usize, _: usize| {}));
        let report = super::super::prof::report();
        super::super::prof::set(false);
        v.unwrap();
        let lines: Vec<&str> = report.lines().collect();
        let names = [
            "prompt (text encoder, connectors)",
            "stage 1 (transformer)",
            "stage 2 (upsampler, transformer)",
            "video VAE",
            "audio VAE, vocoder",
        ];
        assert_eq!(lines.len(), names.len(), "{report}");
        for (l, n) in lines.iter().zip(names) {
            assert!(
                l.trim_start().starts_with(n) && l.contains(" s  on the host"),
                "{l:?} for {n}: {report}"
            );
        }
        // The stages' transformer passes are counted, each on the host here.
        assert!(lines[1].contains("passes)"), "{report}");
        assert_eq!(super::super::prof::report(), "", "the record is forgotten once reported");
    }

    #[test]
    fn tiny_release() {
        let d = TempDir::new("release");
        write_tiny_release(&d.0).unwrap();
        assert!(super::super::is_ltx(&d.0));
        let paths = Paths::resolve(&d.0).unwrap();
        assert!(paths.duration_head.is_some() && paths.spatial_upsampler.is_some());
        let pipe = Pipeline::load(paths).unwrap();
        let mut progress = |_: &str, _: usize, _: usize| {};
        // Two stages, the frame count from the duration head (about two seconds).
        let mut p = Params::new("a test prompt");
        p.width = 64;
        p.height = 128;
        let v = pipe.generate(&p, &mut progress).unwrap();
        assert_eq!((v.width, v.height), (64, 128));
        assert_eq!(v.frames.len(), 41, "2 s at 24 fps, snapped to 8 k + 1");
        let a = v.audio.as_ref().expect("a soundtrack");
        assert_eq!(a.sample_rate, 48000);
        assert_eq!(a.channels.len(), 2);
        // 43 audio latents: 169 mel frames of 160 samples at 16 kHz, times 3 (a little shorter
        // than the video, as in the reference).
        let na = super::super::audio_latents(41, 24.0);
        assert_eq!(a.len(), ((4 * na - 3) * 160 * 3).min((41.0f64 / 24.0 * 48000.0).round() as usize));
        assert!(a.channels.iter().flatten().all(|s| s.is_finite() && s.abs() <= 1.0));
        // One stage with a first frame, a fixed frame count and the same seed twice: the same
        // video.
        let img = crate::sd::Image {
            width: 40,
            height: 30,
            rgb: (0..40 * 30 * 3).map(|i| (i * 7 % 256) as u8).collect(),
        };
        let mut p = Params::new("another prompt");
        p.width = 64;
        p.height = 32;
        p.frames = Some(12);
        p.two_stage = false;
        p.images.push(ImageCond {
            image: img,
            frame: 0,
            strength: 1.0,
        });
        let v1 = pipe.generate(&p, &mut progress).unwrap();
        assert_eq!(v1.frames.len(), 9);
        let v2 = pipe.generate(&p, &mut progress).unwrap();
        assert_eq!(v1.frames, v2.frames);
        // A size the two-stage pipeline cannot take.
        let mut p = Params::new("x");
        p.width = 96;
        assert!(pipe.generate(&p, &mut progress).is_err());
        drop(pipe);

        // A LoRA on two layers changes the video; one on a module the transformer lacks fails.
        let lora = d.0.join("lora.safetensors");
        let mut t = Tensors::new(21);
        t.meta("lora_alpha", json!(4));
        for m in ["transformer_blocks.0.attn1.to_q", "transformer_blocks.1.ff.net.2"] {
            let (o, i) = if m.ends_with("to_q") { (D, D) } else { (D, 4 * D) };
            t.uni(&format!("diffusion_model.{m}.lora_A.weight"), &[4, i], 0.5, 0.0);
            t.uni(&format!("diffusion_model.{m}.lora_B.weight"), &[o, 4], 0.5, 0.0);
        }
        t.write(&lora).unwrap();
        let mut paths = Paths::resolve(&d.0).unwrap();
        paths.loras.push((lora.clone(), 1.0));
        let pipe = Pipeline::load(paths).unwrap();
        let p = {
            let mut p = Params::new("another prompt");
            (p.width, p.height, p.frames, p.two_stage) = (64, 32, Some(9), false);
            p
        };
        let base = {
            let paths = Paths::resolve(&d.0).unwrap();
            Pipeline::load(paths).unwrap().generate(&p, &mut progress).unwrap()
        };
        let with = pipe.generate(&p, &mut progress).unwrap();
        assert_ne!(base.frames, with.frames);
        let mut t = Tensors::new(22);
        t.uni("diffusion_model.no_such_module.lora_A.weight", &[4, D], 0.5, 0.0);
        t.uni("diffusion_model.no_such_module.lora_B.weight", &[D, 4], 0.5, 0.0);
        let bad = d.0.join("bad.safetensors");
        t.write(&bad).unwrap();
        let mut paths = Paths::resolve(&d.0).unwrap();
        paths.loras.push((bad, 1.0));
        assert!(Pipeline::load(paths).is_err());
    }

    #[test]
    fn guided_dev() {
        use super::super::{Guidance, GuidanceMode};
        let d = TempDir::new("guided");
        write_tiny_release(&d.0).unwrap();
        // The tiny transformer under a dev name: guided by default.
        let dev = d.0.join(super::super::files::DEV_BF16);
        std::fs::copy(d.0.join(super::super::files::DISTILLED_BF16), &dev).unwrap();
        let mut paths = Paths::resolve(&d.0).unwrap();
        paths.transformer = dev;
        let pipe = Pipeline::load(paths.clone()).unwrap();
        assert!(pipe.dev);
        let mut progress = |_: &str, _: usize, _: usize| {};
        let mut p = Params::new("a test prompt");
        (p.width, p.height, p.frames) = (64, 64, Some(9));
        p.guidance.steps = 4;
        assert!(pipe.guidance_of(&p).is_some());
        // No distilled LoRA: one stage at the full size.
        let guided = pipe.generate(&p, &mut progress).unwrap();
        assert_eq!((guided.width, guided.height, guided.frames.len()), (64, 64, 9));
        // The same schedule without the guidance passes differs.
        p.guidance = Guidance {
            steps: 4,
            ..Guidance::off()
        };
        p.guidance_mode = GuidanceMode::On;
        let plain = pipe.generate(&p, &mut progress).unwrap();
        assert_ne!(guided.frames, plain.frames);
        drop(pipe);
        // With a LoRA as the distilled one: two stages, the LoRA off in the first.
        let lora = d.0.join("distilled.safetensors");
        let mut t = Tensors::new(23);
        t.meta("lora_alpha", json!(4));
        t.uni("diffusion_model.transformer_blocks.0.attn1.to_q.lora_A.weight", &[4, D], 0.5, 0.0);
        t.uni("diffusion_model.transformer_blocks.0.attn1.to_q.lora_B.weight", &[D, 4], 0.5, 0.0);
        t.write(&lora).unwrap();
        paths.distilled_lora = Some(lora);
        let pipe = Pipeline::load(paths).unwrap();
        let mut p = Params::new("a test prompt");
        (p.width, p.height, p.frames) = (64, 64, Some(9));
        p.guidance.steps = 3;
        let v = pipe.generate(&p, &mut progress).unwrap();
        assert_eq!((v.width, v.height), (64, 64));
        // One stage with the distilled LoRA: the distilled schedule, no guidance.
        p.two_stage = false;
        assert!(pipe.guidance_of(&p).is_none());
    }

    #[test]
    fn monolith_mapping_follows_connectors_and_device_views() {
        use std::sync::Arc;
        let d = TempDir::new("mapped23");
        write_tiny_release_23(&d.0).unwrap();
        for keep_views in [false, true] {
            let (owner, connector, views) = {
                let paths = super::super::locate(&d.0.to_string_lossy(), None, &Default::default(), Some(&d.0)).unwrap();
                let pipe = Pipeline::load(paths).unwrap();
                let files = pipe.vae_files.as_ref().unwrap();
                assert!(Arc::ptr_eq(files, pipe.dit.video_connector.source.as_ref().unwrap()));
                let views = keep_views.then(|| super::super::device::Twins::build(&pipe.dit));
                (Arc::downgrade(files), pipe.dit.video_connector, views)
            };
            assert!(owner.upgrade().is_some());
            drop(connector);
            assert_eq!(owner.upgrade().is_some(), keep_views);
            drop(views);
            assert!(owner.upgrade().is_none());
        }
    }

    #[test]
    fn tiny_release_23() {
        use super::super::{FetchOptions, Variant, v23};
        let d = TempDir::new("release23");
        write_tiny_release_23(&d.0).unwrap();
        assert!(super::super::is_ltx(&d.0) && v23::is_release_dir(&d.0));
        let ckpt = d.0.join(v23::files::DISTILLED_11);
        assert!(super::super::is_ltx(&ckpt) && v23::is_monolith_file(&ckpt));
        // The folder: distilled 1.1 first, every part from the checkpoint, the Gemma 3 folder.
        let o = FetchOptions::default();
        let paths = super::super::locate(&d.0.to_string_lossy(), None, &o, Some(&d.0)).unwrap();
        assert_eq!(paths.transformer, ckpt);
        assert_eq!(paths.video_vae.as_deref(), Some(ckpt.as_path()));
        assert_eq!(paths.text_projection.as_deref(), Some(ckpt.as_path()));
        assert_eq!(paths.text_encoder.as_deref(), Some(d.0.join(v23::GEMMA_DIR).as_path()));
        assert_eq!(paths.spatial_upsampler.as_deref(), Some(d.0.join(v23::files::SPATIAL_X2).as_path()));
        assert!(paths.duration_head.is_none());
        // The checkpoint file alone: the same parts.
        let alone = super::super::locate(&ckpt.to_string_lossy(), None, &o, Some(&d.0)).unwrap();
        assert_eq!(alone.text_encoder, paths.text_encoder);
        // `distilled` is the release's default distilled file (here 1.1, LTX-2.5's int8 one).
        let named = super::super::locate(&d.0.to_string_lossy(), Variant::parse("distilled"), &o, Some(&d.0)).unwrap();
        assert_eq!(named.transformer, ckpt);
        assert_eq!(Variant::parse("distilled").unwrap().file(), super::super::files::DISTILLED_INT8);
        // Variants the release lacks, and LTX-2.5's DiffVAE, are refused.
        assert!(super::super::locate(&d.0.to_string_lossy(), Some(Variant::DistilledInt8), &o, None).is_err());
        let diff = FetchOptions {
            vae: super::super::VideoVae::Diff,
            ..Default::default()
        };
        assert!(super::super::locate(&d.0.to_string_lossy(), None, &diff, None).is_err());

        let pipe = Pipeline::load(paths.clone()).unwrap();
        assert_eq!(pipe.name(), "LTX-2.3");
        assert!(!pipe.ancestral() && !pipe.dev && !pipe.dit.has_keyframe_embedding());
        assert_eq!(pipe.image_crf(), 33);
        let mut progress = |_: &str, _: usize, _: usize| {};
        // Two stages (x2) at the default 121 frames' grid: no duration head.
        let mut p = Params::new("a test prompt");
        (p.width, p.height) = (64, 128);
        let v = pipe.generate(&p, &mut progress).unwrap();
        assert_eq!((v.width, v.height, v.frames.len()), (64, 128, 121));
        assert!(v.audio.as_ref().is_some_and(|a| a.sample_rate == 48000 && a.channels.len() == 2));
        // The same seed twice: the same video (plain Euler steps, no ancestral noise); eta 1
        // (LTX-2.5's sampler) differs.
        let mut p = Params::new("another prompt");
        (p.width, p.height, p.frames) = (64, 64, Some(9));
        let a = pipe.generate(&p, &mut progress).unwrap();
        assert_eq!(a.frames, pipe.generate(&p, &mut progress).unwrap().frames);
        p.eta = Some(1.0);
        assert_ne!(a.frames, pipe.generate(&p, &mut progress).unwrap().frames);
        // An image for the first frame (re-compressed at CRF 33).
        let img = crate::sd::Image {
            width: 40,
            height: 30,
            rgb: (0..40 * 30 * 3).map(|i| (i * 7 % 256) as u8).collect(),
        };
        let mut p = Params::new("an image");
        (p.width, p.height, p.frames, p.two_stage) = (64, 32, Some(9), false);
        p.images.push(ImageCond::new(img, 0, 1.0));
        assert_eq!(pipe.generate(&p, &mut progress).unwrap().frames.len(), 9);
        // No temporal rounds without the keyframe embedding.
        let mut p = Params::new("x");
        (p.width, p.height, p.frames, p.temporal_upscale) = (64, 64, Some(9), 1);
        assert!(pipe.generate(&p, &mut progress).is_err());
        drop(pipe);

        // The x1.5 upsampler: the first stage at two thirds, sides multiples of 96.
        let x15 = FetchOptions {
            spatial: v23::Spatial::X1_5,
            ..Default::default()
        };
        let paths = super::super::locate(&d.0.to_string_lossy(), None, &x15, Some(&d.0)).unwrap();
        assert_eq!(
            paths.spatial_upsampler.as_deref(),
            Some(d.0.join(v23::files::SPATIAL_X1_5).as_path())
        );
        let pipe = Pipeline::load(paths).unwrap();
        assert_eq!(pipe.spatial_ratio().unwrap(), (3, 2));
        let mut p = Params::new("a wider clip");
        (p.width, p.height, p.frames) = (192, 96, Some(9));
        let v = pipe.generate(&p, &mut progress).unwrap();
        assert_eq!((v.width, v.height, v.frames.len()), (192, 96, 9));
        p.width = 128;
        assert!(pipe.generate(&p, &mut progress).is_err(), "128 is not a multiple of 96");
        drop(pipe);

        // The dev checkpoint: guided (one stage without the distilled LoRA).
        let paths = super::super::locate(&d.0.to_string_lossy(), Some(Variant::DevBf16), &o, Some(&d.0)).unwrap();
        assert!(paths.transformer.ends_with(v23::files::DEV));
        let pipe = Pipeline::load(paths).unwrap();
        assert!(pipe.dev);
        let mut p = Params::new("a guided prompt");
        (p.width, p.height, p.frames) = (64, 64, Some(9));
        p.guidance.steps = 2;
        assert!(pipe.guidance_of(&p).is_some());
        assert_eq!(pipe.generate(&p, &mut progress).unwrap().frames.len(), 9);
        // Text to audio.
        let mut p = Params::new("rain");
        (p.frames, p.audio_only) = (Some(9), true);
        p.guidance.steps = 2;
        let a = pipe.generate(&p, &mut progress).unwrap();
        assert!(a.frames.is_empty() && a.audio.is_some());
        drop(pipe);

        // IC-LoRA: a LoRA with `reference_downscale_factor` 2 and a reference video (its rows
        // at half the first stage's size, the LoRA off in the second stage).
        let lora = d.0.join("ic.safetensors");
        let mut t = Tensors::new(23);
        t.meta("reference_downscale_factor", json!("2"));
        let m = "transformer_blocks.0.attn1.to_q";
        t.uni(&format!("diffusion_model.{m}.lora_A.weight"), &[4, D], 0.5, 0.0);
        t.uni(&format!("diffusion_model.{m}.lora_B.weight"), &[D, 4], 0.5, 0.0);
        t.write(&lora).unwrap();
        let mut paths = super::super::locate(&d.0.to_string_lossy(), None, &o, Some(&d.0)).unwrap();
        let bare = Pipeline::load(paths.clone()).unwrap();
        paths.loras.push((lora, 1.0));
        let pipe = Pipeline::load(paths).unwrap();
        assert_eq!(pipe.reference_factors, (2, 1));
        let video = super::super::VideoInput {
            frames: (0..12)
                .map(|f| (0..48 * 40 * 3).map(|i| ((i * 5 + f * 11) % 256) as u8).collect())
                .collect(),
            width: 48,
            height: 40,
            fps: 24.0,
            ..Default::default()
        };
        let mut p = Params::new("a depth map");
        (p.width, p.height, p.frames) = (256, 128, Some(9));
        let plain = pipe.generate(&p, &mut progress).unwrap();
        p.references.push(super::super::ic_lora::Reference::new(video.clone(), 1.0));
        let ic = pipe.generate(&p, &mut progress).unwrap();
        assert_eq!((ic.width, ic.height, ic.frames.len()), (256, 128, 9));
        assert_ne!(plain.frames, ic.frames);
        // The switch is back on after the run: the same run again gives the same video.
        assert_eq!(ic.frames, pipe.generate(&p, &mut progress).unwrap().frames);
        p.stage2_ic_lora = true;
        assert_ne!(ic.frames, pipe.generate(&p, &mut progress).unwrap().frames);
        p.stage2_ic_lora = false;
        // The references' attention: a strength below 1 changes the video; a mask video of
        // zeros is strength 0 (the same mask), a constant mask the strength's own value.
        p.ic_attention_strength = 0.5;
        let half = pipe.generate(&p, &mut progress).unwrap();
        assert_ne!(half.frames, ic.frames);
        p.ic_attention_strength = 0.0;
        let none = pipe.generate(&p, &mut progress).unwrap();
        assert_ne!(none.frames, half.frames);
        let mask = |v: u8| super::super::VideoInput {
            frames: vec![vec![v; 32 * 32 * 3]; 9],
            width: 32,
            height: 32,
            fps: 24.0,
            ..Default::default()
        };
        p.ic_attention_strength = 1.0;
        p.ic_attention_mask = Some(mask(0));
        assert_eq!(pipe.generate(&p, &mut progress).unwrap().frames, none.frames);
        p.ic_attention_mask = Some(mask(255));
        p.ic_attention_strength = 0.5;
        assert_eq!(pipe.generate(&p, &mut progress).unwrap().frames, half.frames);
        p.ic_attention_mask = None;
        p.ic_attention_strength = 1.0;
        // Source audio: stage 1's frozen target; refined in stage 2 (decoded), or kept as it is
        // (`ic_keep_audio`: the source's waveform itself).
        let rate = 48000;
        let src = super::super::AudioInput {
            channels: vec![(0..rate).map(|i| ((i as f32) * 0.01).sin() * 0.3).collect(); 2],
            rate: rate as u32,
        };
        p.audio_input = Some(src.clone());
        let refined = pipe.generate(&p, &mut progress).unwrap();
        let a = refined.audio.as_ref().unwrap();
        assert_ne!(a.channels[0][..100], src.channels[0][..100]);
        p.ic_keep_audio = true;
        let kept = pipe.generate(&p, &mut progress).unwrap();
        let k = kept.audio.as_ref().unwrap();
        assert_eq!(k.channels[0], src.channels[0][..k.channels[0].len()]);
        assert_eq!(k.channels[0].len(), 9 * rate / 24);
        // Too short a source is refused.
        p.audio_input = Some(src.window(0.0, Some(0.1)));
        assert!(pipe.generate(&p, &mut progress).is_err());
        p.audio_input = None;
        p.ic_keep_audio = false;
        // Tiles: windows of 64 pixels over the full-size stage (two by four), the LoRA and the
        // references there too; one window is the untiled run; a split stage without the LoRA is refused.
        p.stage2_ic_lora = true;
        let whole = pipe.generate(&p, &mut progress).unwrap();
        p.ic_tiling = Some(super::super::ic_lora::Tiling { height: 128, width: 256 });
        assert_eq!(pipe.generate(&p, &mut progress).unwrap().frames, whole.frames);
        p.ic_tiling = Some(super::super::ic_lora::Tiling { height: 64, width: 64 });
        let tiled = pipe.generate(&p, &mut progress).unwrap();
        assert_eq!((tiled.width, tiled.height, tiled.frames.len()), (256, 128, 9));
        assert_ne!(tiled.frames, whole.frames);
        p.stage2_ic_lora = false;
        assert!(pipe.generate(&p, &mut progress).is_err());
        p.ic_tiling = Some(super::super::ic_lora::Tiling { height: 48, width: 64 });
        assert!(pipe.generate(&p, &mut progress).is_err());
        p.ic_tiling = None;
        // DubIt: the video's frames and rate, its soundtrack as the audio reference; refused
        // without a soundtrack or with other references.
        let mut dub = video.clone();
        dub.fps = 25.0;
        dub.audio = Some(src.clone());
        let mut q = Params::new("dub it");
        (q.width, q.height) = (256, 128);
        q.dubit = Some(super::super::ic_lora::DubIt::new(dub.clone(), 1.0));
        let d = pipe.generate(&q, &mut progress).unwrap();
        assert_eq!((d.width, d.height, d.frames.len(), d.fps), (256, 128, 9, 25));
        let a = d.audio.as_ref().unwrap();
        assert!(a.channels[0].len() <= (9.0 * 48000.0 / 25.0f64).round() as usize && a.channels[0].len() > 100);
        assert_ne!(a.channels[0][..100], src.channels[0][..100]);
        assert_eq!(d.frames, pipe.generate(&q, &mut progress).unwrap().frames);
        q.references = p.references.clone();
        assert!(pipe.generate(&q, &mut progress).is_err());
        q.references.clear();
        dub.audio = None;
        q.dubit = Some(super::super::ic_lora::DubIt::new(dub, 1.0));
        assert!(pipe.generate(&q, &mut progress).is_err());
        // Without the IC-LoRA, or at a size the downscale factor does not divide: refused.
        assert!(bare.generate(&p, &mut progress).is_err());
        (p.width, p.height) = (192, 128);
        assert!(pipe.generate(&p, &mut progress).is_err());
    }

    /// LTX-2.3's text path: the Gemma 3 folder's hidden states and the checkpoint's projections.
    #[test]
    fn text_encoder_23() {
        let d = TempDir::new("text23");
        write_tiny_release_23(&d.0).unwrap();
        let gemma = d.0.join(super::super::v23::GEMMA_DIR);
        let files = crate::safetensors::ModelFiles::open(&gemma, false).unwrap();
        let proj = crate::safetensors::ModelFiles::open_file(&d.0.join(super::super::v23::files::DISTILLED_11), false).unwrap();
        let enc = super::super::text::TextEncoder::load_split(&files, &gemma, &proj).unwrap();
        let ids = enc.tokens("  the tea  ").unwrap();
        assert_eq!(ids[0], 2, "<bos> first");
        let f = enc.encode("the tea").unwrap();
        assert_eq!(f.tokens, ids.len());
        assert_eq!((f.video.len(), f.audio.len()), (ids.len() * D, ids.len() * AD));
        assert!(f.video.iter().chain(&f.audio).all(|v| v.is_finite()));
        // Every hidden state: the embeddings, the layers, the last after the final norm.
        let states = enc.hidden_states(&ids);
        assert_eq!(states.len(), GEMMA3_LAYERS + 1);
    }

    #[test]
    fn frames_and_positions() {
        assert_eq!(super::super::snap_frames(121), 121);
        assert_eq!(super::super::snap_frames(128), 121);
        assert_eq!(super::super::snap_frames(1), 1);
        assert_eq!(super::super::latent_index(0), 0);
        assert_eq!(super::super::latent_index(1), 1);
        assert_eq!(super::super::latent_index(8), 1);
        assert_eq!(super::super::latent_index(9), 2);
        assert_eq!(super::super::audio_latents(121, 24.0), 126);
        assert_eq!(super::super::duration::frames_for(5.0, 24.0), 113);
        assert_eq!(super::super::duration::frames_for(0.1, 24.0), 25);
        assert_eq!(super::super::duration::frames_for(100.0, 24.0), 473);
        // The first latent frame covers the first frame alone: time (0 + 1/24) / 2.
        let p = super::super::video_positions(2, 1, 1, 24.0);
        assert!((p[0] - 0.5 / 24.0).abs() < 1e-7 && (p[3] - 5.0 / 24.0).abs() < 1e-6);
        assert_eq!((p[1], p[2]), (16.0, 16.0));
        let a = super::super::audio_positions(2);
        assert!((a[0] - 0.005).abs() < 1e-7 && (a[1] - 0.03).abs() < 1e-7);
    }
}
