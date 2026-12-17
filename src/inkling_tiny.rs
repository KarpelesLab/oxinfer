//! A tiny random Inkling-2-Mini (`inkling2_loop`) checkpoint, for tests that run the model end
//! to end (sessions going back to checkpoints, snapshots, the server's prompt reuse) without a
//! real one and without Python: 12 layers of 64 in blocks of 3, layers 3-8 looped three times
//! (24 cache slots), sliding layers (4 heads of 8 on 2 key/value heads, a window of 16) and full
//! ones (8 heads of 16, dynamic key / value convolutions, log scaling from position 32), 8
//! experts of which 2 per token, a vocabulary of 512 rows (500 tokens). The weights are noise
//! from a fixed-seed generator (deterministic, meaningless), in float32 with the release's tensor
//! names, beside a byte-level `tokenizer.json` (one token per byte) with Inkling-2's message
//! tokens from id 256 ([`write_tiny`]). `tools/inkling2_tiny.py` makes checkpoints checked
//! against transformers; this one only needs to run.

use anyhow::{Context, Result};
use serde_json::{Value, json};
use std::path::Path;

/// Rows of the embedding and unembedding, and of them the tokens.
pub const VOCAB: usize = 512;
pub const UNPADDED: usize = 500;
/// The sliding window.
pub const WINDOW: usize = 16;
/// Inkling-2's special tokens at their ids here.
pub const SPECIAL: [&str; 13] = [
    "<|message_system|>",
    "<|message_user|>",
    "<|message_model|>",
    "<|content_text|>",
    "<|content_thinking|>",
    "<|end_message|>",
    "<|content_model_end_sampling|>",
    "<|content_invoke_tool_json|>",
    "<|content_invoke_tool_text|>",
    "<|content_xml|>",
    "<|content_tool_error|>",
    "<|content_image|>",
    "<|unused_200054|>",
];
/// The id of the first special token.
pub const SPECIAL_BASE: u32 = 256;

const H: usize = 64;
const LAYERS: usize = 12;
const BLOCK: usize = 3;
const LOOP: (usize, usize) = (3, 9);
const RANK: usize = 8;
const FULL: (usize, usize, usize) = (8, 2, 16);
const SWA: (usize, usize, usize) = (4, 2, 8);
const D_REL: usize = 8;
const EXTENT: usize = 24;
const KERNEL: usize = 4;
const EXPERTS: usize = 8;
const INTER: usize = 32;

struct Rng(u64);

impl Rng {
    /// Uniform in `[-1, 1)`.
    fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 40) as f32 / (1u64 << 23) as f32 - 1.0
    }
}

struct Tensors {
    list: Vec<(String, Vec<usize>, Vec<f32>)>,
    rng: Rng,
}

impl Tensors {
    /// `bias + scale * U(-1, 1)`.
    fn uni(&mut self, name: &str, shape: &[usize], scale: f32, bias: f32) {
        self.raw(&format!("model.llm.{name}"), shape, scale, bias);
    }
    /// [`Self::uni`] under the name as given.
    fn raw(&mut self, name: &str, shape: &[usize], scale: f32, bias: f32) {
        let v = (0..shape.iter().product::<usize>())
            .map(|_| bias + scale * self.rng.next())
            .collect();
        self.list.push((name.to_string(), shape.to_vec(), v));
    }
    /// A matrix of unit-variance outputs for unit-variance inputs, times `gain`.
    fn mat(&mut self, name: &str, shape: &[usize], gain: f32) {
        let fan_in = *shape.last().unwrap();
        self.uni(name, shape, gain * (3.0 / fan_in as f32).sqrt(), 0.0);
    }
    fn ones(&mut self, name: &str, n: usize) {
        self.uni(name, &[n], 0.2, 1.0);
    }
    fn write(self, path: &Path) -> Result<()> {
        self.write_as(path, false)
    }
    /// [`Self::write`]; with `bf16`, the matrices (two dimensions and more) as bf16, which the
    /// loader quantizes when asked to (it keeps float32 tensors as they are).
    fn write_as(self, path: &Path, bf16: bool) -> Result<()> {
        let mut head = serde_json::Map::new();
        let mut data = Vec::new();
        for (name, shape, v) in &self.list {
            let n = data.len();
            let half = bf16 && shape.len() >= 2;
            if half {
                // (Rounded to nearest, ties to even.)
                data.extend(v.iter().flat_map(|x| {
                    let b = x.to_bits();
                    (((b + 0x7fff + ((b >> 16) & 1)) >> 16) as u16).to_le_bytes()
                }));
            } else {
                data.extend(v.iter().flat_map(|x| x.to_le_bytes()));
            }
            head.insert(
                name.clone(),
                json!({"dtype": if half { "BF16" } else { "F32" }, "shape": shape, "data_offsets": [n, data.len()]}),
            );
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
}

fn sliding(l: usize) -> bool {
    l % BLOCK != BLOCK - 1
}

/// A byte-level BPE `tokenizer.json`: every byte one token (GPT-2's byte-to-character map, ids
/// 0 to 255), no merges, and [`SPECIAL`] from [`SPECIAL_BASE`].
fn tokenizer_json() -> Value {
    byte_tokenizer(&SPECIAL, SPECIAL_BASE)
}

/// A byte-level BPE `tokenizer.json`: every byte one token (GPT-2's byte-to-character map, ids
/// 0 to 255), no merges, and the special tokens `special` from id `base` (also for the other
/// tiny test models).
pub(crate) fn byte_tokenizer(special: &[&str], base: u32) -> Value {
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
    let mut added = Vec::new();
    for (i, s) in special.iter().enumerate() {
        let id = base + i as u32;
        vocab.insert(s.to_string(), json!(id));
        added.push(
            json!({"id": id, "content": s, "single_word": false, "lstrip": false, "rstrip": false,
                          "normalized": false, "special": true}),
        );
    }
    let byte_level = json!({"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false});
    json!({
        "version": "1.0", "truncation": null, "padding": null, "added_tokens": added,
        "normalizer": {"type": "NFC"},
        "pre_tokenizer": byte_level, "post_processor": byte_level, "decoder": byte_level,
        "model": {
            "type": "BPE", "dropout": null, "unk_token": null, "continuing_subword_prefix": "", "end_of_word_suffix": "",
            "fuse_unk": false, "byte_fallback": false, "ignore_merges": false, "vocab": vocab, "merges": [],
        },
    })
}

/// Writes the checkpoint folder `dir` (`config.json`, `model.safetensors`, `tokenizer.json`);
/// the weights depend on `seed` only.
pub fn write_tiny(dir: &Path, seed: u64) -> Result<()> {
    write_tiny_with(dir, seed, false, &TINY)
}

/// Writes a random PEFT LoRA adapter for [`write_tiny`]'s model into the folder `dir`
/// (`adapter_config.json`, `adapter_model.safetensors`): rank 4, alpha 8, on the attention output
/// projection (`wo_ud`) of every layer, `A` and `B` noise of width `scale` from `seed`.
pub fn write_adapter(dir: &Path, seed: u64, scale: f32) -> Result<()> {
    write_adapter_with(dir, seed, scale, &TINY, &["attn.wo_ud"])
}

/// [`write_adapter`] for [`write_tiny_metal`]'s model, on the modules `targets` of every layer
/// that has them: the attention's projections (`attn.wq_du`, `attn.wk_dv`, `attn.wv_dv`,
/// `attn.wr_du`, `attn.gate_attn`, `attn.attn_sink_proj`, `attn.wo_ud`), the dynamic
/// convolutions' (`attn.k_sconv.weight_proj`, `attn.v_sconv.weight_proj`: the full layers), the
/// message gates' (`controllers.KIND.down_weight` / `forget_weight` / `gain_weight`, `KIND` one
/// of `attn`, `k`, `v`, `mlp`: the looped layers), the experts' down projections
/// (`mlp.experts`), and `lm_head`.
pub fn write_adapter_metal(dir: &Path, seed: u64, scale: f32, targets: &[&str]) -> Result<()> {
    write_adapter_with(dir, seed, scale, &METAL, targets)
}

fn write_adapter_with(dir: &Path, seed: u64, scale: f32, d: &Dims, targets: &[&str]) -> Result<()> {
    std::fs::create_dir_all(dir).with_context(|| dir.display().to_string())?;
    let r = 4usize;
    let h = d.h;
    let mut t = Tensors {
        list: Vec::new(),
        rng: Rng(seed),
    };
    let pair = |t: &mut Tensors, p: &str, n_out: usize, n_in: usize| {
        t.raw(&format!("{p}.lora_A.weight"), &[r, n_in], scale, 0.0);
        t.raw(&format!("{p}.lora_B.weight"), &[n_out, r], scale, 0.0);
    };
    for l in 0..LAYERS {
        let full = (l + 1).is_multiple_of(BLOCK);
        let (heads, kv, hd) = if full { d.full } else { d.swa };
        let looped = (LOOP.0..LOOP.1).contains(&l);
        for &name in targets {
            let p = format!("base_model.model.model.llm.layers.{l}.{name}");
            let (n_out, n_in) = match name {
                "attn.wq_du" | "attn.gate_attn" => (heads * hd, h),
                "attn.wk_dv" | "attn.wv_dv" => (kv * hd, h),
                "attn.wr_du" => (heads * d.d_rel, h),
                "attn.attn_sink_proj" => (heads, h),
                "attn.wo_ud" => (h, heads * hd),
                "attn.k_sconv.weight_proj" | "attn.v_sconv.weight_proj" if full => (kv * KERNEL, h),
                "mlp.experts" => {
                    // (PEFT's layout for stacked experts: `lora_A` [experts * r, in], `lora_B`
                    // [out, r * experts].)
                    t.raw(&format!("{p}.lora_A.weight"), &[d.experts * r, d.inter], scale, 0.0);
                    t.raw(&format!("{p}.lora_B.weight"), &[h, r * d.experts], scale, 0.0);
                    continue;
                }
                n if n.starts_with("controllers.") && looped => match n.rsplit('.').next() {
                    Some("down_weight") => (d.rank, 2 * h),
                    _ => (h, d.rank),
                },
                _ => continue,
            };
            pair(&mut t, &p, n_out, n_in);
        }
    }
    if targets.contains(&"lm_head") {
        pair(&mut t, "base_model.model.model.llm.lm_head", VOCAB, h);
    }
    t.write(&dir.join("adapter_model.safetensors"))?;
    let config = json!({"peft_type": "LORA", "r": r, "lora_alpha": 2 * r, "target_modules": ["wo_ud"]});
    let path = dir.join("adapter_config.json");
    std::fs::write(&path, config.to_string()).with_context(|| path.display().to_string())
}

/// [`write_tiny`] in the shapes the Metal engine takes (heads of 128 channels, 256 wide, a
/// relative bias of 16), for tests of the GPU passes.
pub fn write_tiny_metal(dir: &Path, seed: u64) -> Result<()> {
    write_tiny_with(dir, seed, false, &METAL)
}

const METAL: Dims = Dims {
    h: 256,
    full: (4, 2, 128),
    swa: (4, 2, 128),
    d_rel: 16,
    extent: 24,
    inter: 128,
    experts: 8,
    topk: 2,
    rank: 64,
    bf16: false,
};

/// [`write_tiny_metal`] with 8 heads of 128 channels a layer and its matrices in bf16, which a
/// load quantizes when asked to (`Quant::Q8`; float32 tensors stay as they are): output
/// projections of rows of 1024 values, more than a block per lane of the one-row matvec kernels
/// (64 blocks of 16 for int8 rows), so that how a kernel adds a row's blocks shows in its results.
pub fn write_tiny_metal_wide(dir: &Path, seed: u64) -> Result<()> {
    write_tiny_with(dir, seed, false, &METAL_WIDE)
}

const METAL_WIDE: Dims = Dims {
    full: (8, 2, 128),
    swa: (8, 2, 128),
    bf16: true,
    ..METAL
};

/// [`write_tiny_metal_wide`] with every expert chosen for every token (8 of 8): the router then
/// only weighs the experts, and nothing in a pass is a choice between two of them. The model is
/// the same function of its inputs but for that choice, which is the one place where rounding
/// of 1e-4 becomes another stream (two scores of a random router nearly tie for a token in some
/// hundreds), so what a device's rounding alone does to a reply shows on any prompt
/// (`tests/inkling_prompt_metal.rs`).
pub fn write_tiny_metal_unrouted(dir: &Path, seed: u64) -> Result<()> {
    write_tiny_with(
        dir,
        seed,
        false,
        &Dims {
            topk: METAL_WIDE.experts,
            ..METAL_WIDE
        },
    )
}

/// The text model's widths: hidden size, (heads, key / value heads, head size) of the full and
/// of the sliding layers, relative bias rank and extent, expert width and count.
struct Dims {
    h: usize,
    full: (usize, usize, usize),
    swa: (usize, usize, usize),
    d_rel: usize,
    extent: usize,
    inter: usize,
    experts: usize,
    /// Experts per token.
    topk: usize,
    rank: usize,
    /// The matrices stored as bf16 (else everything float32).
    bf16: bool,
}

const TINY: Dims = Dims {
    h: H,
    full: FULL,
    swa: SWA,
    d_rel: D_REL,
    extent: EXTENT,
    inter: INTER,
    experts: EXPERTS,
    topk: 2,
    rank: RANK,
    bf16: false,
};

/// [`write_tiny`] with a vision tower (`model.visual.*`: a ViT of one layer, 32 wide, on native
/// patches of 4 pixels merged 2 x 2, so one soft token per 8 x 8 tile of an image).
pub fn write_tiny_vision(dir: &Path, seed: u64) -> Result<()> {
    write_tiny_with(dir, seed, true, &TINY)
}

/// The vision tower's width, layers' hidden size, patch, merge, position grid and projection.
const VIS: (usize, usize, usize, usize, usize, usize) = (32, 64, 4, 2, 4, 32);

fn write_tiny_with(dir: &Path, seed: u64, vision: bool, d: &Dims) -> Result<()> {
    let (hs, full, swa, d_rel, extent_full, inter, experts) = (d.h, d.full, d.swa, d.d_rel, d.extent, d.inter, d.experts);
    let rank = d.rank;
    std::fs::create_dir_all(dir).with_context(|| dir.display().to_string())?;
    let end_turn = SPECIAL_BASE + SPECIAL.iter().position(|s| *s == "<|content_model_end_sampling|>").unwrap() as u32;
    let image = SPECIAL_BASE + SPECIAL.len() as u32 - 1;
    let layer_types: Vec<&str> = (0..LAYERS).map(|l| if sliding(l) { "hybrid_sliding" } else { "hybrid" }).collect();
    let mut config = json!({
        "model_type": "inkling2_loop",
        "architectures": ["Inkling2LoopForConditionalGeneration"],
        "image_token_id": image,
        "eos_token_id": end_turn,
        "text_config": {
            "vocab_size": VOCAB, "unpadded_vocab_size": UNPADDED, "hidden_size": hs, "num_hidden_layers": LAYERS,
            "num_attention_heads": full.0, "num_key_value_heads": full.1, "head_dim": full.2,
            "swa_num_attention_heads": swa.0, "swa_num_key_value_heads": swa.1, "swa_head_dim": swa.2,
            "sliding_window_size": WINDOW, "d_rel": d_rel, "rel_extent": extent_full,
            "log_scaling_n_floor": 32, "log_scaling_alpha": 0.3, "conv_kernel_size": KERNEL,
            "moe_intermediate_size": inter, "n_routed_experts": experts, "num_experts_per_tok": d.topk,
            "route_scale": 2.0, "qk_l2_clip_threshold": 4.0, "rel_l2_clip_threshold": 4.0,
            "n_layers_per_attn_res_block": BLOCK, "mlp_gate_softcap": 0.8, "mlp_up_softcap": 1.5,
            "final_logit_softcapping": 10.0, "rms_norm_eps": 1e-6, "eos_token_id": end_turn,
            "loop_layer_index_start": LOOP.0, "loop_layer_index_end": LOOP.1, "loop_num_passes": 3,
            "loop_gate_rank": rank, "layer_types": layer_types,
        },
    });
    let (vh, vinter, patch, merge, grid, proj) = VIS;
    if vision {
        config["vision_config"] = json!({
            "model_type": "inkling2_vision", "hidden_size": vh, "num_hidden_layers": 1, "num_attention_heads": 4,
            "intermediate_size": vinter, "patch_size": patch, "spatial_merge_size": merge, "posemb_grid_size": grid,
            "projection_hidden_dim": proj, "layer_norm_eps": 1e-5, "text_hidden_size": hs,
        });
    }
    std::fs::write(dir.join("config.json"), serde_json::to_vec_pretty(&config)?)?;
    std::fs::write(dir.join("tokenizer.json"), serde_json::to_vec(&tokenizer_json())?)?;

    let mut t = Tensors {
        list: Vec::new(),
        rng: Rng(seed ^ 0x1234_5678_9abc_def0),
    };
    t.uni("embed.weight", &[VOCAB, hs], 1.0, 0.0);
    t.mat("unembed.weight", &[VOCAB, hs], 1.0);
    t.ones("embed_norm.weight", hs);
    t.ones("norm.weight", hs);
    t.uni("attn_res.output_query", &[hs], 1.0, 0.0);
    for l in 0..LAYERS {
        let (nh, nkv, d) = if sliding(l) { swa } else { full };
        let (w, kw) = (nh * d, nkv * d);
        let a = format!("layers.{l}.attn.");
        t.mat(&format!("{a}wq_du.weight"), &[w, hs], 1.0);
        t.mat(&format!("{a}wk_dv.weight"), &[kw, hs], 1.0);
        t.mat(&format!("{a}wv_dv.weight"), &[kw, hs], 1.0);
        t.mat(&format!("{a}wr_du.weight"), &[nh * d_rel, hs], 1.0);
        t.mat(&format!("{a}gate_attn.weight"), &[w, hs], 1.0);
        t.mat(&format!("{a}attn_sink_proj.weight"), &[nh, hs], 0.5);
        t.mat(&format!("{a}wo_ud.weight"), &[hs, w], 0.7);
        t.ones(&format!("{a}q_l2_clip.scale"), w);
        t.ones(&format!("{a}rel_l2_clip.scale"), nh * d_rel);
        let extent = if sliding(l) { WINDOW } else { extent_full };
        t.uni(&format!("{a}rel_logits_proj.proj"), &[d_rel, extent], 0.5, 0.0);
        for kv in ["k_sconv", "v_sconv"] {
            t.uni(&format!("{a}{kv}.weight"), &[kw, 1, KERNEL], 0.3, 0.0);
            if !sliding(l) {
                t.mat(&format!("{a}{kv}.weight_proj"), &[nkv * KERNEL, hs], 0.3);
            }
        }
        let p = format!("layers.{l}.");
        if sliding(l) {
            t.ones(&format!("{p}attn_norm.weight"), hs);
        } else {
            for n in ["q_input_norm", "k_input_norm", "v_input_norm"] {
                t.ones(&format!("{p}{n}.weight"), hs);
            }
        }
        if l > 0 {
            let shape: &[usize] = if sliding(l) { &[hs] } else { &[3, hs] };
            t.uni(&format!("attn_res.attn_queries.{}", l - 1), shape, 1.0, 0.0);
        }
        t.uni(&format!("attn_res.mlp_queries.{l}"), &[hs], 1.0, 0.0);
        t.ones(&format!("{p}mlp_norm.weight"), hs);
        t.uni(&format!("{p}attn_sconv.weight"), &[hs, 1, KERNEL], 0.3, 0.0);
        t.uni(&format!("{p}mlp_sconv.weight"), &[hs, 1, KERNEL], 0.3, 0.0);
        t.mat(&format!("{p}mlp.gate.weight"), &[experts, hs], 1.0);
        t.uni(&format!("{p}mlp.gate.bias"), &[experts], 0.1, 0.0);
        t.mat(&format!("{p}mlp.experts.w13_weight"), &[experts, 2 * inter, hs], 1.0);
        t.mat(&format!("{p}mlp.experts.w2_weight"), &[experts, hs, inter], 0.7);
        if (LOOP.0..LOOP.1).contains(&l) {
            for kind in ["attn", "k", "v", "mlp"] {
                let c = format!("{p}controllers.{kind}.");
                t.mat(&format!("{c}down_weight"), &[rank, 2 * hs], 1.0);
                t.mat(&format!("{c}forget_weight"), &[hs, rank], 0.5);
                t.mat(&format!("{c}gain_weight"), &[hs, rank], 0.5);
            }
            t.uni(&format!("{p}loop_msg_query"), &[4, hs], 1.0, 0.0);
        }
    }
    if vision {
        let v = "model.visual.";
        let e = format!("{v}backbone.embeddings.");
        let d = 3 * patch * patch;
        t.raw(&format!("{e}patch_embedding.weight"), &[vh, d], (3.0 / d as f32).sqrt(), 0.0);
        t.raw(&format!("{e}class_embedding"), &[vh], 1.0, 0.0);
        t.raw(&format!("{e}cls_position_embedding"), &[vh], 0.3, 0.0);
        t.raw(&format!("{e}position_embedding"), &[grid * grid, vh], 0.3, 0.0);
        for n in ["backbone.ln_pre", "backbone.layers.0.ln_1", "backbone.layers.0.ln_2"] {
            t.raw(&format!("{v}{n}.weight"), &[vh], 0.2, 1.0);
            t.raw(&format!("{v}{n}.bias"), &[vh], 0.1, 0.0);
        }
        let l = format!("{v}backbone.layers.0.");
        for (n, o, i) in [
            ("self_attn.q_proj", vh, vh),
            ("self_attn.k_proj", vh, vh),
            ("self_attn.v_proj", vh, vh),
            ("self_attn.out_proj", vh, vh),
            ("mlp.c_fc", vinter, vh),
            ("mlp.c_proj", vh, vinter),
        ] {
            t.raw(&format!("{l}{n}.weight"), &[o, i], (3.0 / i as f32).sqrt(), 0.0);
            t.raw(&format!("{l}{n}.bias"), &[o], 0.1, 0.0);
        }
        t.raw(&format!("{l}ls_1.gamma"), &[vh], 0.1, 0.5);
        t.raw(&format!("{l}ls_2.gamma"), &[vh], 0.1, 0.5);
        let m2 = merge * merge * vh;
        t.raw(&format!("{v}proj_in.weight"), &[proj, m2], (3.0 / m2 as f32).sqrt(), 0.0);
        t.raw(&format!("{v}proj_out.weight"), &[hs, proj], (3.0 / proj as f32).sqrt(), 0.0);
    }
    t.write_as(&dir.join("model.safetensors"), d.bf16)
}

/// Layer applications of a pass of the tiny model (the looped layers run three times).
const STEPS: usize = LAYERS + (LOOP.1 - LOOP.0) * 2;

/// Adds a tiny random block drafter to the checkpoint folder `dir` of [`write_tiny`], as the
/// release's MTP head (`mtp.safetensors` and `config.json`'s `mtp_config`; a DSpark GGUF of it
/// is the same drafter): 3 layers of 64 (4 heads of 16 on 2 key / value heads), the layers of
/// `local` attending to the 8 positions before the anchor (the others to all), blocks of 4, a
/// Markov head of rank 8, reading the streams entering layer applications 2, 10 and 18 and the
/// final-normed output.
pub fn write_tiny_mtp(dir: &Path, seed: u64, local: &[usize]) -> Result<()> {
    write_tiny_mtp_with(dir, seed, local, H, (4, 2, 16), (96, 8))
}

/// [`write_tiny_mtp`] for [`write_tiny_metal`]'s model, in the shapes the Metal drafter takes
/// (`crate::metal::inkling_draft`: heads of 128 channels, here 2 on 1 key / value head; an MLP
/// 128 wide and a Markov head of rank 64, widths its matrix-vector kernels take), for
/// tests of the draft pass on the GPU.
pub fn write_tiny_mtp_metal(dir: &Path, seed: u64, local: &[usize]) -> Result<()> {
    write_tiny_mtp_with(dir, seed, local, METAL.h, (2, 1, 128), (128, 64))
}

/// [`write_tiny_mtp`] for a target `h` wide, with (heads, key / value heads, head size) `attn`
/// and (MLP width, Markov rank) `widths`.
fn write_tiny_mtp_with(
    dir: &Path,
    seed: u64,
    local: &[usize],
    h: usize,
    attn: (usize, usize, usize),
    widths: (usize, usize),
) -> Result<()> {
    const DL: usize = 3;
    let (nh, nkv, hd) = attn;
    let (di, dr) = widths;
    let cfg_path = dir.join("config.json");
    let raw = std::fs::read(&cfg_path).with_context(|| cfg_path.display().to_string())?;
    let mut config: Value = serde_json::from_slice(&raw)?;
    let targets = [2, 10, 18, STEPS];
    config["mtp_config"] = json!({
        "hidden_size": h, "num_hidden_layers": DL, "num_attention_heads": nh, "num_key_value_heads": nkv,
        "head_dim": hd, "intermediate_size": di, "sliding_window_size": 8, "local_layer_ids": local,
        "block_size": 4, "target_layer_ids": targets, "markov_head_type": "rnn_hidden", "rope_theta": 10000.0,
        "rms_norm_eps": 1e-6,
    });
    std::fs::write(&cfg_path, serde_json::to_vec_pretty(&config)?)?;
    let mut t = Tensors {
        list: Vec::new(),
        rng: Rng(seed ^ 0x0fed_cba9_8765_4321),
    };
    let (qw, kw) = (nh * hd, nkv * hd);
    for l in 0..DL {
        let p = format!("layers.{l}.");
        for n in ["input_layernorm", "post_attention_layernorm", "dflare_norm"] {
            t.ones(&format!("{p}{n}.weight"), h);
        }
        t.mat(&format!("{p}self_attn.q_proj.weight"), &[qw, h], 1.0);
        for n in ["k_proj", "v_proj", "k_proj_ctx", "v_proj_ctx"] {
            t.mat(&format!("{p}self_attn.{n}.weight"), &[kw, h], 1.0);
        }
        t.mat(&format!("{p}self_attn.o_proj.weight"), &[h, qw], 0.7);
        for n in ["q_norm", "k_norm", "k_norm_ctx"] {
            t.ones(&format!("{p}self_attn.{n}.weight"), hd);
        }
        t.mat(&format!("{p}mlp.gate_proj.weight"), &[di, h], 1.0);
        t.mat(&format!("{p}mlp.up_proj.weight"), &[di, h], 1.0);
        t.mat(&format!("{p}mlp.down_proj.weight"), &[h, di], 0.7);
    }
    t.uni("fuse_weight", &[DL + 1, targets.len()], 1.0, 0.0);
    t.ones("markov_head.dflare_norm.weight", h);
    t.ones("norm.weight", h);
    t.uni("mask_embed", &[h], 1.0, 0.0);
    t.uni("markov_head.markov_w1.weight", &[VOCAB, dr], 1.0, 0.0);
    t.mat("markov_head.hidden_out.weight", &[h, dr], 1.0);
    t.uni("markov_head.hidden_out.bias", &[h], 0.1, 0.0);
    t.mat("markov_head.rnn_proj.weight", &[3 * dr, 2 * dr + 2 * h], 1.0);
    t.uni("markov_head.rnn_proj.bias", &[3 * dr], 0.1, 0.0);
    // The drafter's tensors have no prefix.
    for e in &mut t.list {
        e.0 = e.0.trim_start_matches("model.llm.").to_string();
    }
    t.write(&dir.join("mtp.safetensors"))
}

/// Writes the drafter [`write_tiny_mtp`] added to the checkpoint folder `dir` as the GGUF draft
/// `out`, as llama.cpp converts the release's (`crate::inkling_draft`): in the layout of its
/// pull request, or with `merged` in the merged converter's (the mix rows softmaxed and split
/// per layer, the head's output folded into the target's unembedding over the tokens alone, a
/// mask row per slot, the window plus one, the target's embedding norm).
pub fn write_tiny_draft_gguf(dir: &Path, out: &Path, merged: bool) -> Result<()> {
    use crate::deepseek4::tiny::{Meta, gguf_bytes};
    use crate::safetensors::ModelFiles;
    let config: Value = serde_json::from_slice(&std::fs::read(dir.join("config.json"))?)?;
    let m = &config["mtp_config"];
    let int = |k: &str| m[k].as_u64().with_context(|| format!("mtp_config.{k}")).map(|v| v as usize);
    let ints = |k: &str| -> Vec<u32> {
        m[k].as_array()
            .into_iter()
            .flatten()
            .filter_map(|v| v.as_u64().map(|v| v as u32))
            .collect()
    };
    let (h, nl, block) = (int("hidden_size")?, int("num_hidden_layers")?, int("block_size")?);
    let (local, targets) = (ints("local_layer_ids"), ints("target_layer_ids"));
    let window = int("sliding_window_size")? + usize::from(merged);
    let meta: Vec<(&str, Meta)> = vec![
        ("general.architecture", Meta::Str("dflash")),
        ("dflash.block_count", Meta::U32(nl as u32)),
        ("dflash.embedding_length", Meta::U32(h as u32)),
        ("dflash.feed_forward_length", Meta::U32(int("intermediate_size")? as u32)),
        ("dflash.attention.head_count", Meta::U32(int("num_attention_heads")? as u32)),
        ("dflash.attention.head_count_kv", Meta::U32(int("num_key_value_heads")? as u32)),
        ("dflash.attention.key_length", Meta::U32(int("head_dim")? as u32)),
        (
            "dflash.attention.layer_norm_rms_epsilon",
            Meta::F32(m["rms_norm_eps"].as_f64().unwrap_or(1e-6) as f32),
        ),
        ("dflash.rope.freq_base", Meta::F32(m["rope_theta"].as_f64().unwrap_or(1e6) as f32)),
        ("dflash.attention.sliding_window", Meta::U32(window as u32)),
        (
            "dflash.attention.sliding_window_pattern",
            Meta::Bools((0..nl as u32).map(|l| local.contains(&l)).collect()),
        ),
        ("dflash.block_size", Meta::U32(block as u32)),
        ("dflash.target_layers", Meta::U32s(targets.clone())),
        ("dflash.sample_from_anchor", Meta::Bool(false)),
        ("dflash.has_markov_context", Meta::Bool(true)),
    ];
    let mtp = ModelFiles::open(&dir.join("mtp.safetensors"), true)?;
    let get = |n: &str| -> Result<(Vec<usize>, Vec<f32>)> {
        let shape = mtp.info(n).with_context(|| format!("mtp.safetensors: no {n}"))?.shape.clone();
        Ok((shape, mtp.f32(n)?))
    };
    let mut tensors: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
    let mut put = |name: String, t: (Vec<usize>, Vec<f32>)| tensors.push((name, t.0, t.1));
    for l in 0..nl {
        for (hf, g) in [
            ("input_layernorm.weight", "attn_norm.weight"),
            ("post_attention_layernorm.weight", "ffn_norm.weight"),
            ("dflare_norm.weight", if merged { "ctx_norm.weight" } else { "dflare_norm.weight" }),
            ("self_attn.q_proj.weight", "attn_q.weight"),
            ("self_attn.k_proj.weight", "attn_k.weight"),
            ("self_attn.v_proj.weight", "attn_v.weight"),
            ("self_attn.o_proj.weight", "attn_output.weight"),
            ("self_attn.k_proj_ctx.weight", "attn_k_ctx.weight"),
            ("self_attn.v_proj_ctx.weight", "attn_v_ctx.weight"),
            ("self_attn.q_norm.weight", "attn_q_norm.weight"),
            ("self_attn.k_norm.weight", "attn_k_norm.weight"),
            ("self_attn.k_norm_ctx.weight", "attn_k_ctx_norm.weight"),
            ("mlp.gate_proj.weight", "ffn_gate.weight"),
            ("mlp.up_proj.weight", "ffn_up.weight"),
            ("mlp.down_proj.weight", "ffn_down.weight"),
        ] {
            put(format!("blk.{l}.{g}"), get(&format!("layers.{l}.{hf}"))?);
        }
    }
    put("output_norm.weight".into(), get("norm.weight")?);
    put("joint_proj.weight".into(), get("markov_head.rnn_proj.weight")?);
    put("joint_proj.bias".into(), get("markov_head.rnn_proj.bias")?);
    let (w1s, w1) = get("markov_head.markov_w1.weight")?;
    let (fs, fuse) = get("fuse_weight")?;
    let (_, mask) = get("mask_embed")?;
    let (hs, hid) = get("markov_head.hidden_out.weight")?;
    let (_, hid_b) = get("markov_head.hidden_out.bias")?;
    let rnn_norm = get("markov_head.dflare_norm.weight")?;
    if !merged {
        put("markov_w1.weight".into(), (w1s, w1));
        put("dspark_fuse.weight".into(), (fs, fuse));
        put("mask_embd.weight".into(), (vec![h], mask));
        put("dspark_hidden_out.weight".into(), (hs, hid));
        put("dspark_hidden_out.bias".into(), (vec![h], hid_b));
        put("dspark_norm.weight".into(), rnn_norm);
    } else {
        let (rank, nt) = (w1s[1], fs[1]);
        put("markov_w1.weight".into(), (vec![UNPADDED, rank], w1[..UNPADDED * rank].to_vec()));
        for (l, row) in fuse.chunks(nt).enumerate() {
            let top = row.iter().fold(f32::NEG_INFINITY, |a, &x| a.max(x));
            let e: Vec<f32> = row.iter().map(|x| (x - top).exp()).collect();
            let sum: f32 = e.iter().sum();
            let name = if l < nl {
                format!("blk.{l}.ctx_mix.weight")
            } else {
                "markov_ctx_mix.weight".into()
            };
            put(name, (vec![nt], e.iter().map(|x| x / sum).collect()));
        }
        put("mask_embd.weight".into(), (vec![block - 1, h], mask.repeat(block - 1)));
        put("markov_ctx_norm.weight".into(), rnn_norm);
        // markov_w2 = unembed @ hidden_out and its bias, over the tokens.
        let model = ModelFiles::open(dir, true)?;
        let find = |sfx: &str| {
            model
                .names()
                .find(|n| n.ends_with(sfx))
                .cloned()
                .with_context(|| format!("the model has no {sfx}"))
        };
        let unembed = model.f32(&find("unembed.weight")?)?;
        let (mut w2, mut b2) = (vec![0f32; UNPADDED * rank], vec![0f32; UNPADDED]);
        for t in 0..UNPADDED {
            let u = &unembed[t * h..(t + 1) * h];
            for (i, &ui) in u.iter().enumerate() {
                b2[t] += ui * hid_b[i];
                for r in 0..rank {
                    w2[t * rank + r] += ui * hid[i * rank + r];
                }
            }
        }
        put("markov_w2.weight".into(), (vec![UNPADDED, rank], w2));
        put("markov_w2.bias".into(), (vec![UNPADDED], b2));
        put("token_embd_norm.weight".into(), (vec![h], model.f32(&find("embed_norm.weight")?)?));
    }
    std::fs::write(out, gguf_bytes(&meta, &tensors)).with_context(|| out.display().to_string())
}
