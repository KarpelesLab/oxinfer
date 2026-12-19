//! A tiny random Mistral 5 checkpoint in Mistral's layout (`params.json`, `tekken.json`,
//! `consolidated.safetensors`: noise from a fixed-seed generator, deterministic, meaningless),
//! for tests that run the model and the engine without a real one and without Python
//! ([`write_tiny`]). It only needs to run: nothing here is checked against Mistral's code
//! (`tools/ref_mistral5.py` is the independent reference a real or tiny checkpoint is compared
//! with).
//!
//! [`tiny_params`]: six blocks of 32 over three streams (`M-M*EMEM*E`: a recurrent block with a
//! dense feed-forward, one without any, attention with a mixture, a recurrent block with a
//! mixture, a bare recurrent block, attention with a mixture). Recurrent blocks have 2 heads
//! (keys of 8, values of 16, three updates); attention 4 heads of 8 over one key / value head,
//! with indexers of 2 heads of 8 (`topk` 6: a query past six positions attends to the six
//! chosen); mixtures 4 experts (two per token, hidden 64, latent 32) stored as MXFP4, as the
//! release stores them, and a shared expert.

use super::*;
use serde_json::json;

/// Adds a random tensor: its name, shape, mean and spread.
type Add<'a> = dyn FnMut(String, &[usize], f32, f32) + 'a;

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

/// The pre-tokenizer pattern of the released `tekken.json` files (tokenizer version `v15`).
pub const TEKKEN_PATTERN: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// The size of [`tiny_tekken`]'s vocabulary: 40 special tokens, the 256 bytes and 8 longer
/// tokens.
pub const TINY_VOCAB: usize = 304;

/// A small `tekken.json` in the released files' layout: the special tokens of version `v15`
/// with their ids (`[THINK]` and `[/THINK]` are no control tokens), the bytes and a few longer
/// tokens, the released pattern.
pub fn tiny_tekken() -> Value {
    const NAMED: [(usize, &str); 26] = [
        (0, "<unk>"),
        (1, "<s>"),
        (2, "</s>"),
        (3, "[INST]"),
        (4, "[/INST]"),
        (5, "[AVAILABLE_TOOLS]"),
        (6, "[/AVAILABLE_TOOLS]"),
        (7, "[TOOL_RESULTS]"),
        (8, "[/TOOL_RESULTS]"),
        (9, "[TOOL_CALLS]"),
        (10, "[IMG]"),
        (11, "<pad>"),
        (12, "[IMG_BREAK]"),
        (13, "[IMG_END]"),
        (14, "[PREFIX]"),
        (15, "[MIDDLE]"),
        (16, "[SUFFIX]"),
        (17, "[SYSTEM_PROMPT]"),
        (18, "[/SYSTEM_PROMPT]"),
        (19, "[TOOL_CONTENT]"),
        (32, "[ARGS]"),
        (33, "[CALL_ID]"),
        (34, "[THINK]"),
        (35, "[/THINK]"),
        (36, "[MODEL_SETTINGS]"),
        (37, "[/MODEL_SETTINGS]"),
    ];
    let special: Vec<Value> = NAMED
        .iter()
        .map(|&(rank, name)| json!({"rank": rank, "token_str": name, "is_control": !matches!(rank, 34 | 35)}))
        .collect();
    let mut tokens: Vec<Vec<u8>> = (0..=255u8).map(|b| vec![b]).collect();
    tokens.extend(
        ["th", "he", " t", "the", " the", "in", "ing", ": "]
            .iter()
            .map(|t| t.as_bytes().to_vec()),
    );
    assert_eq!(tokens.len() + 40, TINY_VOCAB);
    let vocab: Vec<Value> = tokens
        .iter()
        .enumerate()
        .map(|(rank, t)| json!({"rank": rank, "token_bytes": crate::b64::encode(t), "token_str": String::from_utf8_lossy(t)}))
        .collect();
    json!({
        "config": {
            "pattern": TEKKEN_PATTERN, "num_vocab_tokens": TINY_VOCAB, "default_vocab_size": TINY_VOCAB,
            "default_num_special_tokens": 40, "version": "v15",
        },
        "vocab": vocab,
        "special_tokens": special,
        "image": {"image_patch_size": 14, "max_image_size": 1540, "spatial_merge_size": 2},
        "model_settings_builder": {
            "reasoning_effort": {"type": "enum", "accepts_none": true, "default": "high", "values": ["low", "high", "max"]},
            "json_schema": {"type": "json_schema", "accepts_none": false, "default": null},
        },
    })
}

/// `params.json` of the tiny model with a vocabulary of `vocab` tokens; `over`: keys replaced.
pub fn tiny_params(vocab: usize, over: Value) -> Value {
    let pattern = "M-M*EMEM*E";
    let sharing: Vec<&str> = pattern.chars().map(|c| if c == '*' { "full" } else { "off" }).collect();
    let dsa = json!({"topk": 6, "n_heads": 2, "head_dim": 8, "rope_head_dim": 0, "norm_eps": 1e-6});
    let mut main_dsa = dsa.clone();
    main_dsa["sharing"] = json!(sharing.join(","));
    let mut j = json!({
        "dim": 32, "n_layers": pattern.len(), "head_dim": 8, "hidden_dim": 64, "n_heads": 4, "n_kv_heads": 1,
        "norm_eps": 1e-5, "vocab_size": vocab, "tied_embeddings": false, "max_position_embeddings": 4096,
        "nope": "nope",
        "dsa": main_dsa,
        "moe": {
            "num_experts": 4, "num_experts_per_tok": 2, "num_expert_groups": 1, "routed_scale": 3.16,
            "expert_hidden_dim": 64, "num_shared_experts": 1, "expert_latent_dim": 32, "expert_latent_rms_norm": true,
            "shortcut_moe_pos1": true, "experts_fake_quant": "mxfp4", "renorm_strategy": "NORMALIZED_SIGMOID",
            "router_bias_space": "score",
        },
        "mtp": {
            "n_layers": 1, "depth": 3, "norm_strategy": "megatron", "dspark": null, "is_moe": true, "nope": "nope",
            "shortcut_moe": true, "dsa": dsa,
        },
        "hybrid_layer_pattern": pattern,
        "layer_naming_convention": "megatron",
        "ffn_type": "squared_relu",
        "squared_relu_tanh_clamp_scale": 16.0,
        "gdp": {
            "n_qk_heads": 2, "n_v_heads": 2, "qk_head_dim": 8, "v_head_dim": 16, "conv_kernel_size": 4,
            "output_gate": "mamba2", "decay": {"activation": "softplus", "lower_bound": null}, "num_householder": 3,
        },
        "residual": {"residual_discount": null, "wide_residual": {
            "num_residuals": 3, "wide_embedding": false, "retention": {"init": 0.999, "max_forget": 0.1},
        }},
    });
    for (k, v) in over.as_object().into_iter().flatten() {
        j[k] = v.clone();
    }
    j
}

/// `vision_encoder` of a tiny Pixtral tower: patches of 2 pixels merged 2 x 2, images of at
/// most 24 pixels a side, the image tokens of [`tiny_tekken`].
pub fn tiny_vision() -> Value {
    json!({
        "image_token_id": 10, "image_break_token_id": 12, "image_end_token_id": 13,
        "intermediate_size": 32, "num_hidden_layers": 2, "num_attention_heads": 2,
        "mm_projector_id": "patch_merge", "spatial_merge_size": 2, "hidden_size": 16, "num_channels": 3,
        "image_size": 24, "max_image_size": 24, "patch_size": 2, "rope_theta": 10000.0,
        "add_pre_mm_projector_layer_norm": true, "adapter_bias": false, "projector_gelu_tanh_approximate": true,
    })
}

/// [`write_engine_model`] with the tower of [`tiny_vision`].
pub fn write_engine_model_vision(dir: &Path) -> Result<Mistral5Config> {
    write_tiny(dir, &tiny_params(TINY_VOCAB, json!({"vision_encoder": tiny_vision()})))
}

/// The tower of the checkpoint in `dir` ([`write_engine_model_vision`]) as llama.cpp's
/// `mmproj` file `path` (`clip` / `pixtral`, float32).
pub fn write_tiny_mmproj(dir: &Path, path: &Path) -> Result<()> {
    use crate::deepseek4::tiny::{Meta, gguf_bytes};
    let pc = crate::pixtral::PixtralConfig::load(dir)?.context("no vision tower")?;
    let files = crate::safetensors::ModelFiles::open(dir, true)?;
    let h = Mistral5Config::load(dir)?.dim;
    let (vh, inter, p, mm) = (pc.hidden_size, pc.intermediate_size, pc.patch_size, pc.spatial_merge_size.pow(2));
    let mut tensors: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
    let mut put = |to: String, from: String, shape: Vec<usize>| -> Result<()> {
        tensors.push((to, shape, files.f32(&from).with_context(|| from.clone())?));
        Ok(())
    };
    let (t, mp) = ("model.vision_tower.", "model.multi_modal_projector.");
    put("v.patch_embd.weight".into(), format!("{t}patch_conv.weight"), vec![vh, 3 * p * p])?;
    put("v.pre_ln.weight".into(), format!("{t}ln_pre.weight"), vec![vh])?;
    for l in 0..pc.num_hidden_layers {
        let (b, g) = (format!("{t}transformer.layers.{l}."), format!("v.blk.{l}."));
        put(format!("{g}ln1.weight"), format!("{b}attention_norm.weight"), vec![vh])?;
        put(format!("{g}ln2.weight"), format!("{b}ffn_norm.weight"), vec![vh])?;
        for (to, from) in [
            ("attn_q", "q_proj"),
            ("attn_k", "k_proj"),
            ("attn_v", "v_proj"),
            ("attn_out", "o_proj"),
        ] {
            put(format!("{g}{to}.weight"), format!("{b}attention.{from}.weight"), vec![vh, vh])?;
        }
        put(
            format!("{g}ffn_gate.weight"),
            format!("{b}feed_forward.gate_proj.weight"),
            vec![inter, vh],
        )?;
        put(
            format!("{g}ffn_up.weight"),
            format!("{b}feed_forward.up_proj.weight"),
            vec![inter, vh],
        )?;
        put(
            format!("{g}ffn_down.weight"),
            format!("{b}feed_forward.down_proj.weight"),
            vec![vh, inter],
        )?;
    }
    put("mm.input_norm.weight".into(), format!("{mp}norm.weight"), vec![vh])?;
    put(
        "mm.patch_merger.weight".into(),
        format!("{mp}patch_merger.merging_layer.weight"),
        vec![vh, vh * mm],
    )?;
    put("mm.1.weight".into(), format!("{mp}linear_1.weight"), vec![h, vh])?;
    put("mm.2.weight".into(), format!("{mp}linear_2.weight"), vec![h, h])?;
    let meta: Vec<(&str, Meta)> = vec![
        ("general.architecture", Meta::Str("clip")),
        ("general.type", Meta::Str("mmproj")),
        ("clip.has_vision_encoder", Meta::Bool(true)),
        ("clip.projector_type", Meta::Str("pixtral")),
        ("clip.vision.projection_dim", Meta::U32(h as u32)),
        ("clip.vision.image_size", Meta::U32(pc.image_size as u32)),
        ("clip.vision.patch_size", Meta::U32(p as u32)),
        ("clip.vision.embedding_length", Meta::U32(vh as u32)),
        ("clip.vision.feed_forward_length", Meta::U32(inter as u32)),
        ("clip.vision.block_count", Meta::U32(pc.num_hidden_layers as u32)),
        ("clip.vision.attention.head_count", Meta::U32(pc.num_attention_heads as u32)),
        ("clip.vision.spatial_merge_size", Meta::U32(pc.spatial_merge_size as u32)),
        ("clip.rope.freq_base", Meta::F32(pc.rope_theta as f32)),
        ("clip.vision.image_mean", Meta::F32s(pc.image_mean.to_vec())),
        ("clip.vision.image_std", Meta::F32s(pc.image_std.to_vec())),
    ];
    std::fs::write(path, gguf_bytes(&meta, &tensors)).with_context(|| path.display().to_string())
}

/// The multi-token prediction head of the checkpoint in `dir` (bf16 experts) as a GGUF file of
/// its own, as llama.cpp's conversions keep it (`mtp-*.gguf`): the block after the model's
/// last, with the `nextn.*` tensors, in float32.
pub fn write_tiny_mtp_gguf(dir: &Path, path: &Path) -> Result<()> {
    use crate::deepseek4::tiny::{Meta, gguf_bytes};
    let c = Mistral5Config::load(dir)?;
    let m = c.mtp.as_ref().context("no MTP head")?;
    let files = crate::safetensors::ModelFiles::open(dir, true)?;
    let (h, n) = (c.dim, c.blocks.len());
    let (ne, f, l) = (c.moe.experts, c.moe.hidden, c.moe.latent);
    let (q, kv, ic) = (c.n_heads * c.head_dim, c.n_kv_heads * c.head_dim, &m.indexer);
    let blk = format!("blk.{n}.");
    let p = "mtp_layers.0.";
    let mut tensors: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
    let mut names: Vec<(&str, String, Vec<usize>)> = vec![
        ("nextn.eh_proj.weight", "mtp_linear.weight".into(), vec![h, 2 * h]),
        ("nextn.enorm.weight", "mtp_norm_e.weight".into(), vec![h]),
        ("nextn.hnorm.weight", "mtp_norm_h.weight".into(), vec![h]),
        ("nextn.shared_head_norm.weight", "mtp_norm.weight".into(), vec![h]),
    ];
    for (to, from, shape) in [
        ("attn_norm.weight", "attention_norm.weight", vec![h]),
        ("ffn_norm.weight", "ffn_norm.weight", vec![h]),
        ("attn_q.weight", "attention.wq.weight", vec![q, h]),
        ("attn_k.weight", "attention.wk.weight", vec![kv, h]),
        ("attn_v.weight", "attention.wv.weight", vec![kv, h]),
        ("attn_output.weight", "attention.wo.weight", vec![h, q]),
        ("indexer.q_norm.weight", "attention.indexer.q_input_norm.weight", vec![h]),
        ("indexer.q_norm.bias", "attention.indexer.q_input_norm.bias", vec![h]),
        (
            "indexer.attn_q_b.weight",
            "attention.indexer.wq_b.weight",
            vec![ic.heads * ic.dim, h],
        ),
        ("indexer.attn_k.weight", "attention.indexer.wk.weight", vec![ic.dim, h]),
        ("indexer.k_norm.weight", "attention.indexer.k_norm.weight", vec![ic.dim]),
        ("indexer.k_norm.bias", "attention.indexer.k_norm.bias", vec![ic.dim]),
        ("indexer.proj.weight", "attention.indexer.weights_proj.weight", vec![ic.heads, h]),
        ("ffn_latent_down.weight", "routed_expert_down_proj.weight", vec![l, h]),
        ("ffn_latent_up.weight", "routed_expert_up_proj.weight", vec![h, l]),
        ("ffn_routed_norm.weight", "routed_expert_norm.weight", vec![l]),
        ("ffn_gate_inp.weight", "gate.weight", vec![ne, h]),
        ("ffn_up_shexp.weight", "shared_experts.w1.weight", vec![f, h]),
        ("ffn_down_shexp.weight", "shared_experts.w2.weight", vec![h, f]),
        ("exp_probs_b.bias", "router_biases", vec![ne]),
    ] {
        names.push((to, format!("{p}{from}"), shape));
    }
    if m.shortcut {
        names.push(("ffn_pre_exp_norm.weight", format!("{p}shortcut_moe_pre_norm.weight"), vec![h]));
    }
    for (to, from, shape) in names {
        tensors.push((format!("{blk}{to}"), shape, files.f32(&from).with_context(|| from.clone())?));
    }
    for (to, w, shape) in [("ffn_up_exps", "w1", vec![ne, f, l]), ("ffn_down_exps", "w2", vec![ne, l, f])] {
        let mut all = Vec::new();
        for e in 0..ne {
            all.extend(files.f32(&format!("{p}experts.{e}.{w}.weight"))?);
        }
        tensors.push((format!("{blk}{to}.weight"), shape, all));
    }
    let meta: Vec<(&str, Meta)> = vec![
        ("general.architecture", Meta::Str("nemochonk")),
        ("nemochonk.block_count", Meta::U32(n as u32 + 1)),
        ("nemochonk.nextn_predict_layers", Meta::U32(1)),
        ("nemochonk.embedding_length", Meta::U32(h as u32)),
    ];
    std::fs::write(path, gguf_bytes(&meta, &tensors)).with_context(|| path.display().to_string())
}

/// The tiny model with the tokenizer of [`tiny_tekken`], as the engine loads it.
pub fn write_engine_model(dir: &Path) -> Result<Mistral5Config> {
    write_tiny(dir, &tiny_params(TINY_VOCAB, json!({})))
}

enum Data {
    /// Stored as bf16.
    F(Vec<f32>),
    /// Stored as float32 (`router_biases`).
    F32(Vec<f32>),
    U8(Vec<u8>),
}

/// Writes `params.json` and `consolidated.safetensors` of the model of `params`
/// ([`tiny_params`]) into `dir`.
pub fn write_tiny(dir: &Path, params: &Value) -> Result<Mistral5Config> {
    let c = Mistral5Config::from_json(params)?;
    let (h, v) = (c.dim, c.vocab_size);
    let mut rng = Rng(0x35a1);
    let mut tensors: Vec<(String, Vec<usize>, Data)> = Vec::new();
    let mat = |fan_in: usize, gain: f32| gain * (3.0 / fan_in as f32).sqrt();
    {
        // `scale` times uniform noise plus `bias`.
        let mut add = |name: String, shape: &[usize], scale: f32, bias: f32| {
            let n: usize = shape.iter().product();
            tensors.push((name, shape.to_vec(), Data::F((0..n).map(|_| bias + scale * rng.next()).collect())));
        };
        add("tok_embeddings.weight".into(), &[v, h], 1.5, 0.0);
        add("output.weight".into(), &[v, h], mat(h, 4.0), 0.0);
        add("norm.weight".into(), &[h], 0.2, 1.0);
        add("wide_residual_readout.read_logit".into(), &[c.streams], 1.5, 0.0);
        let conn = |add: &mut Add<'_>, p: String| {
            add(format!("{p}reader.read_logit"), &[c.streams], 1.5, 0.0);
            add(format!("{p}writer.write_logit"), &[c.streams], 1.5, -1.0);
            add(format!("{p}writer.discount.retention_logit"), &[c.streams], 2.0, 2.0);
        };
        let attention = |add: &mut Add<'_>, p: String, ic: &IndexerConfig| {
            let (q, kv) = (c.n_heads * c.head_dim, c.n_kv_heads * c.head_dim);
            add(format!("{p}wq.weight"), &[q, h], mat(h, 3.0), 0.0);
            add(format!("{p}wk.weight"), &[kv, h], mat(h, 3.0), 0.0);
            add(format!("{p}wv.weight"), &[kv, h], mat(h, 2.0), 0.0);
            add(format!("{p}wo.weight"), &[h, q], mat(q, 2.0), 0.0);
            add(format!("{p}indexer.q_input_norm.weight"), &[h], 0.2, 1.0);
            add(format!("{p}indexer.q_input_norm.bias"), &[h], 0.2, 0.0);
            add(format!("{p}indexer.wq_b.weight"), &[ic.heads * ic.dim, h], mat(h, 2.0), 0.0);
            add(format!("{p}indexer.wk.weight"), &[ic.dim, h], mat(h, 2.0), 0.0);
            add(format!("{p}indexer.k_norm.weight"), &[ic.dim], 0.2, 1.0);
            add(format!("{p}indexer.k_norm.bias"), &[ic.dim], 0.2, 0.0);
            add(format!("{p}indexer.weights_proj.weight"), &[ic.heads, h], mat(h, 2.0), 0.0);
        };
        let moe = |add: &mut Add<'_>, p: String| {
            let (f, l) = (c.moe.hidden, c.moe.latent);
            add(format!("{p}gate.weight"), &[c.moe.experts, h], mat(h, 3.0), 0.0);
            add(format!("{p}routed_expert_down_proj.weight"), &[l, h], mat(h, 2.0), 0.0);
            add(format!("{p}routed_expert_up_proj.weight"), &[h, l], mat(l, 2.0), 0.0);
            add(format!("{p}routed_expert_norm.weight"), &[l], 0.2, 1.0);
            add(format!("{p}shared_experts.w1.weight"), &[f, h], mat(h, 2.0), 0.0);
            add(format!("{p}shared_experts.w2.weight"), &[h, f], mat(f, 2.0), 0.0);
        };
        for b in &c.blocks {
            let lp = format!("layers.{}.", b.layer);
            let p = format!("{lp}attention.");
            add(format!("{lp}attention_norm.weight"), &[h], 0.2, 1.0);
            conn(&mut add, format!("{lp}attention_connection."));
            match b.mixer {
                MixerKind::Gdp => {
                    let g = &c.gdp;
                    let (nh, r, dk, dv, kn) = (g.heads, g.householder, g.qk_dim, g.v_dim, g.kernel);
                    add(format!("{p}wq.weight"), &[nh * dk, h], mat(h, 2.0), 0.0);
                    add(format!("{p}wk.weight"), &[nh * r * dk, h], mat(h, 2.0), 0.0);
                    add(format!("{p}wv.weight"), &[nh * r * dv, h], mat(h, 2.0), 0.0);
                    add(format!("{p}wo_gate.weight"), &[nh * dv, h], mat(h, 2.0), 0.0);
                    add(format!("{p}w_decay.weight"), &[nh, h], mat(h, 2.0), 0.0);
                    add(format!("{p}w_beta.weight"), &[nh * r, h], mat(h, 2.0), 0.0);
                    add(format!("{p}q_conv1d.weight"), &[nh * dk, kn], 0.6, 0.0);
                    add(format!("{p}k_conv1d.weight"), &[nh * r * dk, kn], 0.6, 0.0);
                    add(format!("{p}v_conv1d.weight"), &[nh * r * dv, kn], 0.6, 0.0);
                    add(format!("{p}decay.A_log"), &[nh], 1.0, -1.0);
                    add(format!("{p}decay.dt_bias"), &[nh], 2.0, -1.0);
                    add(format!("{p}o_norm.weight"), &[nh * dv], 0.2, 1.0);
                    add(format!("{p}wo.weight"), &[h, nh * dv], mat(nh * dv, 2.0), 0.0);
                }
                MixerKind::Attention => attention(&mut add, p, &c.indexer),
            }
            let fp = format!("layers.{}.", b.ffn_layer);
            if b.ffn != FfnKind::None {
                add(format!("{fp}ffn_norm.weight"), &[h], 0.2, 1.0);
                conn(&mut add, format!("{fp}ffn_connection."));
            }
            match b.ffn {
                FfnKind::None => {}
                FfnKind::Dense => {
                    add(format!("{fp}ffn.ffn.w1.weight"), &[c.hidden_dim, h], mat(h, 2.0), 0.0);
                    add(format!("{fp}ffn.ffn.w2.weight"), &[h, c.hidden_dim], mat(c.hidden_dim, 2.0), 0.0);
                }
                FfnKind::Moe => {
                    add(format!("{fp}shortcut_moe_reader.read_logit"), &[c.streams], 1.5, 0.0);
                    add(format!("{fp}shortcut_moe_pre_norm.weight"), &[h], 0.2, 1.0);
                    moe(&mut add, fp);
                }
            }
        }
        // The Pixtral tower and its projector, when the params have one.
        let ve = &params["vision_encoder"];
        if ve.is_object() {
            let u = |k: &str| ve[k].as_u64().unwrap_or(0) as usize;
            let (vh, inter, p, m) = (u("hidden_size"), u("intermediate_size"), u("patch_size"), u("spatial_merge_size"));
            add("vision_encoder.patch_conv.weight".into(), &[vh, 3, p, p], mat(3 * p * p, 2.0), 0.0);
            add("vision_encoder.ln_pre.weight".into(), &[vh], 0.2, 1.0);
            for l in 0..u("num_hidden_layers") {
                let b = format!("vision_encoder.transformer.layers.{l}.");
                add(format!("{b}attention_norm.weight"), &[vh], 0.2, 1.0);
                add(format!("{b}ffn_norm.weight"), &[vh], 0.2, 1.0);
                for w in ["wq", "wk", "wv", "wo"] {
                    add(format!("{b}attention.{w}.weight"), &[vh, vh], mat(vh, 2.0), 0.0);
                }
                add(format!("{b}feed_forward.w1.weight"), &[inter, vh], mat(vh, 2.0), 0.0);
                add(format!("{b}feed_forward.w2.weight"), &[vh, inter], mat(inter, 2.0), 0.0);
                add(format!("{b}feed_forward.w3.weight"), &[inter, vh], mat(vh, 2.0), 0.0);
            }
            add("pre_mm_projector_norm.weight".into(), &[vh], 0.2, 1.0);
            add(
                "patch_merger.merging_layer.weight".into(),
                &[vh, vh * m * m],
                mat(vh * m * m, 2.0),
                0.0,
            );
            add("vision_language_adapter.w_in.weight".into(), &[h, vh], mat(vh, 3.0), 0.0);
            add("vision_language_adapter.w_out.weight".into(), &[h, h], mat(h, 3.0), 0.0);
        }
        if let Some(m) = &c.mtp {
            let p = "mtp_layers.0.".to_string();
            add("mtp_linear.weight".into(), &[h, 2 * h], mat(2 * h, 2.0), 0.0);
            for n in ["mtp_norm_e", "mtp_norm_h", "mtp_norm"] {
                add(format!("{n}.weight"), &[h], 0.2, 1.0);
            }
            add(format!("{p}attention_norm.weight"), &[h], 0.2, 1.0);
            add(format!("{p}ffn_norm.weight"), &[h], 0.2, 1.0);
            if m.shortcut {
                add(format!("{p}shortcut_moe_pre_norm.weight"), &[h], 0.2, 1.0);
            }
            attention(&mut add, format!("{p}attention."), &m.indexer);
            moe(&mut add, p);
        }
    }
    // The routed experts as MXFP4: two E2M1 codes a byte (the low nibble first), an E8M0
    // exponent per 32 values. Random codes; exponents that keep the values near a unit fan-in.
    // (`"experts_fake_quant": null`: plain bf16 experts instead.)
    let mxfp4 = params["moe"]["experts_fake_quant"] == "mxfp4";
    let (f, l, ne) = (c.moe.hidden, c.moe.latent, c.moe.experts);
    let mut prefixes: Vec<String> = c
        .blocks
        .iter()
        .filter(|b| b.ffn == FfnKind::Moe)
        .map(|b| format!("layers.{}.", b.ffn_layer))
        .collect();
    if c.mtp.is_some() {
        prefixes.push("mtp_layers.0.".into());
    }
    for p in prefixes {
        tensors.push((
            format!("{p}router_biases"),
            vec![ne],
            Data::F32((0..ne).map(|_| 0.3 * rng.next()).collect()),
        ));
        for e in 0..ne {
            for (w, n_out, n_in) in [("w1", f, l), ("w2", l, f)] {
                if !mxfp4 {
                    let s = mat(n_in, 2.0);
                    let vals = (0..n_out * n_in).map(|_| s * rng.next()).collect();
                    tensors.push((format!("{p}experts.{e}.{w}.weight"), vec![n_out, n_in], Data::F(vals)));
                    continue;
                }
                let codes: Vec<u8> = (0..n_out * n_in / 2).map(|_| (rng.bits() & 0xFF) as u8).collect();
                let scales: Vec<u8> = (0..n_out * n_in / 32).map(|_| 122 + (rng.bits() % 3) as u8).collect();
                tensors.push((format!("{p}experts.{e}.{w}.weight"), vec![n_out, n_in / 2], Data::U8(codes)));
                tensors.push((format!("{p}experts.{e}.{w}.weight_scale"), vec![n_out, n_in / 32], Data::U8(scales)));
            }
        }
    }
    // `"quantization": {"qformat_weight": "fp8_e4m3"}`: the block scales the releases store
    // beside the matrices their serving code holds as FP8 (attention and its indexer's
    // queries, the dense feed-forwards, the shared experts, the head's input projection; not
    // the recurrent blocks nor the latent projections): per row and 32 inputs, the smallest
    // power of two that brings the block within E4M3's 448.
    if params["quantization"]["qformat_weight"] == "fp8_e4m3" {
        let names: std::collections::HashSet<String> = tensors.iter().map(|t| t.0.clone()).collect();
        let scaled = |n: &str| {
            let attn = ["wq", "wk", "wv", "wo"].iter().any(|w| {
                n.strip_suffix(&format!("attention.{w}.weight"))
                    .is_some_and(|p| names.contains(&format!("{p}attention.indexer.wk.weight")))
            });
            attn || n.ends_with("indexer.wq_b.weight")
                || n.contains("shared_experts.")
                || n.contains("ffn.ffn.")
                || n == "mtp_linear.weight"
        };
        let mut scales = Vec::new();
        for (name, shape, vals) in &tensors {
            let Data::F(x) = vals else { continue };
            if shape.len() != 2 || !shape[1].is_multiple_of(32) || !scaled(name) {
                continue;
            }
            let sc: Vec<f32> = x
                .chunks(32)
                .map(|b| {
                    let top = b.iter().fold(0f32, |m, &v| m.max(half::bf16::from_f32(v).to_f32().abs()));
                    let mut s = 2f32.powi(-20);
                    while top / s > 448.0 {
                        s *= 2.0;
                    }
                    s
                })
                .collect();
            scales.push((
                name.replace(".weight", ".qscale_weight"),
                vec![shape[0], shape[1] / 32],
                Data::F32(sc),
            ));
        }
        tensors.extend(scales);
    }
    let mut head = serde_json::Map::new();
    let mut data: Vec<u8> = Vec::new();
    for (name, shape, vals) in tensors {
        let (dtype, bytes): (&str, Vec<u8>) = match vals {
            Data::F(x) => ("BF16", x.iter().flat_map(|&x| half::bf16::from_f32(x).to_le_bytes()).collect()),
            Data::F32(x) => ("F32", x.iter().flat_map(|x| x.to_le_bytes()).collect()),
            Data::U8(x) => ("U8", x),
        };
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
    std::fs::create_dir_all(dir)?;
    std::fs::write(dir.join("consolidated.safetensors"), file)?;
    std::fs::write(dir.join("params.json"), params.to_string())?;
    // (The tokenizer, when the vocabulary is its size.)
    if c.vocab_size == TINY_VOCAB {
        std::fs::write(dir.join("tekken.json"), tiny_tekken().to_string())?;
    }
    Ok(c)
}

/// Writes the checkpoint of `dir` ([`write_tiny`] with bf16 experts) as the GGUF file `path`,
/// in float32, as llama.cpp converts the release: its `nemochonk` files (the stream weights
/// after their sigmoids, a recurrent block's keys, values and strengths update first), or with
/// `fork` the `mistral5` files of the `nemochonk` branch of fakerybakery/llama.cpp (the stream
/// logits as stored, Mistral's row order, other names). Both fold `-exp(A_log)`, join the three
/// convolution kernels and stack a block's experts. The tokenizer of [`tiny_tekken`] goes into
/// the header when the vocabulary is its size.
pub fn write_tiny_gguf(dir: &Path, path: &Path, fork: bool) -> Result<()> {
    write_tiny_gguf_as(dir, path, fork, None)
}

/// [`write_tiny_gguf`] with the routed experts' matrices in the ggml format `experts` (None:
/// float32, as every other tensor), as a quantized conversion stores them.
pub fn write_tiny_gguf_as(dir: &Path, path: &Path, fork: bool, experts: Option<crate::ggml::GgmlType>) -> Result<()> {
    write_tiny_gguf_experts(dir, path, fork, experts, false)
}

/// [`write_tiny_gguf_as`] with the experts stored in float32 again, as the values the format
/// `experts` holds for them: the model a quantized file's experts are, without the format
/// (what a device that reads the format is held against, on kernels that round nothing).
pub fn write_tiny_gguf_dequantized(dir: &Path, path: &Path, fork: bool, experts: crate::ggml::GgmlType) -> Result<()> {
    write_tiny_gguf_experts(dir, path, fork, Some(experts), true)
}

fn write_tiny_gguf_experts(dir: &Path, path: &Path, fork: bool, experts: Option<crate::ggml::GgmlType>, dequantized: bool) -> Result<()> {
    use crate::deepseek4::tiny::{Meta, gguf_bytes_as};
    let c = Mistral5Config::load(dir)?;
    let files = crate::safetensors::ModelFiles::open(dir, true)?;
    let (h, v, ns) = (c.dim, c.vocab_size, c.streams);
    let sig = |x: f32| 1.0 / (1.0 + (-x).exp());
    let mut tensors: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
    let mut put = |to: String, from: &str, shape: Vec<usize>| -> Result<()> {
        let x = files.f32(from).with_context(|| from.to_string())?;
        anyhow::ensure!(
            x.len() == shape.iter().product::<usize>(),
            "{from}: {} values for {shape:?}",
            x.len()
        );
        tensors.push((to, shape, x));
        Ok(())
    };
    put("token_embd.weight".into(), "tok_embeddings.weight", vec![v, h])?;
    put("output.weight".into(), "output.weight", vec![v, h])?;
    put("output_norm.weight".into(), "norm.weight", vec![h])?;
    let mut extra: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
    // A reader's weights, and a writer's.
    let read = |extra: &mut Vec<(String, Vec<usize>, Vec<f32>)>, to: String, from: &str| -> Result<()> {
        let x = files.f32(from)?;
        extra.push((to, vec![ns], if fork { x } else { x.into_iter().map(sig).collect() }));
        Ok(())
    };
    let conn = |extra: &mut Vec<(String, Vec<usize>, Vec<f32>)>, blk: &str, kind: &str, from: &str| -> Result<()> {
        let w = files.f32(&format!("{from}writer.write_logit"))?;
        let r = files.f32(&format!("{from}writer.discount.retention_logit"))?;
        if fork {
            read(
                extra,
                format!("{blk}{kind}_wide_res_read.weight"),
                &format!("{from}reader.read_logit"),
            )?;
            extra.push((format!("{blk}{kind}_wide_res_write.weight"), vec![ns], w));
            extra.push((format!("{blk}{kind}_wide_res_retention.weight"), vec![ns], r));
        } else {
            read(extra, format!("{blk}hc_{kind}_read.weight"), &format!("{from}reader.read_logit"))?;
            extra.push((
                format!("{blk}hc_{kind}_write.weight"),
                vec![ns],
                w.into_iter().map(|x| 2.0 * sig(x)).collect(),
            ));
            let mut mix = vec![0f32; ns * ns];
            for (s, x) in r.into_iter().enumerate() {
                mix[s * ns + s] = 1.0 - c.max_forget * sig(-x);
            }
            extra.push((format!("{blk}hc_{kind}_mix.weight"), vec![ns, ns], mix));
        }
        Ok(())
    };
    read(
        &mut extra,
        if fork { "wide_res_readout.weight" } else { "hc_head_read.weight" }.into(),
        "wide_residual_readout.read_logit",
    )?;
    let g = &c.gdp;
    let (nh, r, dk, dv, kn) = (g.heads, g.householder, g.qk_dim, g.v_dim, g.kernel);
    // Rows `[head][update][d]` of `[.., h]` as `[update][head][d]`.
    let update_first = |x: Vec<f32>, d: usize, cols: usize| -> Vec<f32> {
        if fork {
            return x;
        }
        let mut out = vec![0f32; x.len()];
        for hh in 0..nh {
            for j in 0..r {
                let (from, to) = ((hh * r + j) * d * cols, (j * nh + hh) * d * cols);
                out[to..to + d * cols].copy_from_slice(&x[from..from + d * cols]);
            }
        }
        out
    };
    for (i, b) in c.blocks.iter().enumerate() {
        let (blk, lp) = (format!("blk.{i}."), format!("layers.{}.", b.layer));
        let p = format!("{lp}attention.");
        put(format!("{blk}attn_norm.weight"), &format!("{lp}attention_norm.weight"), vec![h])?;
        conn(&mut extra, &blk, "attn", &format!("{lp}attention_connection."))?;
        match b.mixer {
            MixerKind::Gdp => {
                put(format!("{blk}attn_q.weight"), &format!("{p}wq.weight"), vec![nh * dk, h])?;
                put(format!("{blk}attn_gate.weight"), &format!("{p}wo_gate.weight"), vec![nh * dv, h])?;
                put(format!("{blk}ssm_alpha.weight"), &format!("{p}w_decay.weight"), vec![nh, h])?;
                put(format!("{blk}ssm_dt.bias"), &format!("{p}decay.dt_bias"), vec![nh])?;
                put(format!("{blk}ssm_norm.weight"), &format!("{p}o_norm.weight"), vec![nh * dv])?;
                let out = if fork { "ssm_out.weight" } else { "attn_output.weight" };
                put(format!("{blk}{out}"), &format!("{p}wo.weight"), vec![h, nh * dv])?;
                let k = update_first(files.f32(&format!("{p}wk.weight"))?, dk, h);
                let vv = update_first(files.f32(&format!("{p}wv.weight"))?, dv, h);
                let beta = update_first(files.f32(&format!("{p}w_beta.weight"))?, 1, h);
                let a: Vec<f32> = files.f32(&format!("{p}decay.A_log"))?.iter().map(|a| -a.exp()).collect();
                let mut conv = files.f32(&format!("{p}q_conv1d.weight"))?;
                conv.extend(update_first(files.f32(&format!("{p}k_conv1d.weight"))?, dk, kn));
                conv.extend(update_first(files.f32(&format!("{p}v_conv1d.weight"))?, dv, kn));
                extra.push((format!("{blk}attn_k.weight"), vec![nh * r * dk, h], k));
                extra.push((format!("{blk}attn_v.weight"), vec![nh * r * dv, h], vv));
                extra.push((format!("{blk}ssm_beta.weight"), vec![nh * r, h], beta));
                extra.push((format!("{blk}{}", if fork { "ssm_a" } else { "ssm_a.weight" }), vec![nh], a));
                extra.push((format!("{blk}ssm_conv1d.weight"), vec![g.channels(), kn], conv));
            }
            MixerKind::Attention => {
                let (q, kv, ic) = (c.n_heads * c.head_dim, c.n_kv_heads * c.head_dim, &c.indexer);
                for (to, from, shape) in [
                    ("attn_q.weight", "wq.weight", vec![q, h]),
                    ("attn_k.weight", "wk.weight", vec![kv, h]),
                    ("attn_v.weight", "wv.weight", vec![kv, h]),
                    ("attn_output.weight", "wo.weight", vec![h, q]),
                    ("indexer.q_norm.weight", "indexer.q_input_norm.weight", vec![h]),
                    ("indexer.q_norm.bias", "indexer.q_input_norm.bias", vec![h]),
                    ("indexer.attn_q_b.weight", "indexer.wq_b.weight", vec![ic.heads * ic.dim, h]),
                    ("indexer.attn_k.weight", "indexer.wk.weight", vec![ic.dim, h]),
                    ("indexer.k_norm.weight", "indexer.k_norm.weight", vec![ic.dim]),
                    ("indexer.k_norm.bias", "indexer.k_norm.bias", vec![ic.dim]),
                    ("indexer.proj.weight", "indexer.weights_proj.weight", vec![ic.heads, h]),
                ] {
                    put(format!("{blk}{to}"), &format!("{p}{from}"), shape)?;
                }
            }
        }
        let fp = format!("layers.{}.", b.ffn_layer);
        if b.ffn != FfnKind::None {
            put(format!("{blk}ffn_norm.weight"), &format!("{fp}ffn_norm.weight"), vec![h])?;
            conn(&mut extra, &blk, "ffn", &format!("{fp}ffn_connection."))?;
        }
        match b.ffn {
            FfnKind::None => {}
            FfnKind::Dense => {
                put(
                    format!("{blk}ffn_up.weight"),
                    &format!("{fp}ffn.ffn.w1.weight"),
                    vec![c.hidden_dim, h],
                )?;
                put(
                    format!("{blk}ffn_down.weight"),
                    &format!("{fp}ffn.ffn.w2.weight"),
                    vec![h, c.hidden_dim],
                )?;
            }
            FfnKind::Moe => {
                let (ne, f, l) = (c.moe.experts, c.moe.hidden, c.moe.latent);
                let names = if fork {
                    [
                        "ffn_shortcut_wide_res_read",
                        "ffn_shortcut_norm",
                        "ffn_routed_down",
                        "ffn_routed_up",
                    ]
                } else {
                    ["hc_moe_read", "ffn_pre_exp_norm", "ffn_latent_down", "ffn_latent_up"]
                };
                read(
                    &mut extra,
                    format!("{blk}{}.weight", names[0]),
                    &format!("{fp}shortcut_moe_reader.read_logit"),
                )?;
                for (to, from, shape) in [
                    (names[1], "shortcut_moe_pre_norm.weight", vec![h]),
                    (names[2], "routed_expert_down_proj.weight", vec![l, h]),
                    (names[3], "routed_expert_up_proj.weight", vec![h, l]),
                    ("ffn_routed_norm", "routed_expert_norm.weight", vec![l]),
                    ("ffn_gate_inp", "gate.weight", vec![ne, h]),
                    ("ffn_up_shexp", "shared_experts.w1.weight", vec![f, h]),
                    ("ffn_down_shexp", "shared_experts.w2.weight", vec![h, f]),
                ] {
                    put(format!("{blk}{to}.weight"), &format!("{fp}{from}"), shape)?;
                }
                put(format!("{blk}exp_probs_b.bias"), &format!("{fp}router_biases"), vec![ne])?;
                for (to, w, shape) in [("ffn_up_exps", "w1", vec![ne, f, l]), ("ffn_down_exps", "w2", vec![ne, l, f])] {
                    let mut all = Vec::new();
                    for e in 0..ne {
                        all.extend(files.f32(&format!("{fp}experts.{e}.{w}.weight"))?);
                    }
                    extra.push((format!("{blk}{to}.weight"), shape, all));
                }
            }
        }
    }
    tensors.extend(extra);
    // (The fork's converter writes every tensor with four dimensions, the last ones of 1.)
    if fork {
        for t in &mut tensors {
            while t.1.len() < 4 {
                t.1.insert(0, 1);
            }
        }
    }
    let per_block = |f: &dyn Fn(&Block) -> usize| Meta::U32s(c.blocks.iter().map(|b| f(b) as u32).collect());
    let arch: &'static str = if fork { "mistral5" } else { "nemochonk" };
    let key = |k: &str| -> &'static str { Box::leak(format!("{arch}.{k}").into_boxed_str()) };
    let mut meta: Vec<(&str, Meta)> = vec![
        ("general.architecture", Meta::Str(arch)),
        (key("block_count"), Meta::U32(c.blocks.len() as u32)),
        (key("context_length"), Meta::U32(c.context as u32)),
        (key("embedding_length"), Meta::U32(h as u32)),
        (key("vocab_size"), Meta::U32(v as u32)),
        (key("attention.head_count"), Meta::U32(c.n_heads as u32)),
        (
            key("attention.head_count_kv"),
            per_block(&|b| if b.mixer == MixerKind::Attention { c.n_kv_heads } else { 0 }),
        ),
        (key("attention.key_length"), Meta::U32(c.head_dim as u32)),
        (
            key("feed_forward_length"),
            per_block(&|b| if b.ffn == FfnKind::Dense { c.hidden_dim } else { 0 }),
        ),
        (
            key("expert_feed_forward_length"),
            per_block(&|b| if b.ffn == FfnKind::Moe { c.moe.hidden } else { 0 }),
        ),
        (key("attention.layer_norm_rms_epsilon"), Meta::F32(c.norm_eps)),
        (key("attention.layer_norm_epsilon"), Meta::F32(c.indexer.eps)),
        (key("attention.indexer.head_count"), Meta::U32(c.indexer.heads as u32)),
        (key("attention.indexer.key_length"), Meta::U32(c.indexer.dim as u32)),
        (key("attention.indexer.top_k"), Meta::U32(c.indexer.topk as u32)),
        (key("expert_count"), Meta::U32(c.moe.experts as u32)),
        (key("expert_used_count"), Meta::U32(c.moe.top_k as u32)),
        (key("expert_shared_count"), Meta::U32(1)),
        (key("expert_weights_scale"), Meta::F32(c.moe.scale)),
        (key("expert_weights_norm"), Meta::Bool(true)),
        (key("ssm.conv_kernel"), Meta::U32(kn as u32)),
        (key("ssm.group_count"), Meta::U32(nh as u32)),
        (key("ssm.time_step_rank"), Meta::U32(nh as u32)),
        (key("ssm.state_size"), Meta::U32(dk as u32)),
        (key("ssm.inner_size"), Meta::U32((nh * dv) as u32)),
    ];
    if fork {
        meta.push((key("expert_latent_length"), Meta::U32(c.moe.latent as u32)));
        meta.push((key("expert_bias_in_logits"), Meta::Bool(c.moe.bias_on_logits)));
        meta.push((key("gdp.householder_count"), Meta::U32(r as u32)));
        meta.push((key("wide_residual.stream_count"), Meta::U32(ns as u32)));
        meta.push((key("wide_residual.max_forget"), Meta::F32(c.max_forget)));
        meta.push((key("activation.relu_sqr_clamp"), Meta::F32(c.clamp)));
        if let Some(lb) = g.decay_min {
            meta.push((key("gdp.decay_lower_bound"), Meta::F32(lb)));
        }
    } else {
        meta.push((key("moe_latent_size"), Meta::U32(c.moe.latent as u32)));
        meta.push((
            key("router_bias_space"),
            Meta::Str(if c.moe.bias_on_logits { "logit" } else { "score" }),
        ));
        meta.push((key("hyper_connection.count"), Meta::U32(ns as u32)));
        if let Some(lb) = g.decay_min {
            meta.push((key("ssm.decay_min"), Meta::F32(lb)));
        }
    }
    if v == TINY_VOCAB {
        let t = tiny_tekken();
        let chars = crate::kimi::byte_chars();
        let mut tokens: Vec<String> = (0..40).map(|i| format!("<SPECIAL_{i}>")).collect();
        for s in t["special_tokens"].as_array().into_iter().flatten() {
            tokens[s["rank"].as_u64().unwrap_or(0) as usize] = s["token_str"].as_str().unwrap_or_default().to_string();
        }
        for e in t["vocab"].as_array().into_iter().flatten() {
            let bytes = crate::b64::decode(e["token_bytes"].as_str().unwrap_or_default()).context("token bytes")?;
            tokens.push(bytes.iter().map(|&b| chars[b as usize]).collect());
        }
        let types: Vec<i32> = (0..tokens.len()).map(|i| if i < 40 { 3 } else { 1 }).collect();
        meta.push(("tokenizer.ggml.model", Meta::Str("gpt2")));
        meta.push(("tokenizer.ggml.pre", Meta::Str("tekken-num3")));
        meta.push(("tokenizer.ggml.tokens", Meta::Strs(tokens)));
        meta.push(("tokenizer.ggml.token_type", Meta::I32s(types)));
        meta.push(("tokenizer.ggml.bos_token_id", Meta::U32(1)));
        meta.push(("tokenizer.ggml.eos_token_id", Meta::U32(2)));
        meta.push(("tokenizer.ggml.add_bos_token", Meta::Bool(false)));
    }
    let is_expert = |name: &str| name.ends_with("_exps.weight");
    if let (Some(k), true) = (experts, dequantized) {
        for (_, shape, values) in tensors.iter_mut().filter(|t| is_expert(&t.0)) {
            let n_in = *shape.last().context("an expert's shape")?;
            let bytes = crate::ggml_quant::quantize_matrix(k, values, n_in, None);
            for (row, src) in values.chunks_mut(n_in).zip(bytes.chunks(k.row_bytes(n_in))) {
                crate::ggml::dequantize_row(k, src, row);
            }
        }
    }
    let kind = |name: &str, _: &[usize]| experts.filter(|_| !dequantized && is_expert(name));
    std::fs::write(path, gguf_bytes_as(&meta, &tensors, &kind)).with_context(|| path.display().to_string())
}
