//! Meta's Muse Glimmer (`muse_glimmer`, transformers' `MuseGlimmerForConditionalGeneration`:
//! meta-models/Muse-Glimmer-1.5-30B and its INT4 / GGUF forms), a dense decoder with a
//! perception encoder for images.
//!
//! The decoder is Gemma 3's layer with a few changes, so it runs on the Gemma engine
//! ([`crate::model::Model`], with [`crate::config::TextConfig::glimmer`] set): sandwich norms
//! scaling by `1 + weight`, sliding and global layers in turn (three sliding of 2048, one
//! global), a soft cap on the logits. What differs:
//!
//! - the token embedding goes through an RMS norm without a gain instead of a scale (and so do
//!   the soft tokens of an image);
//! - the two norms after a sublayer have their own eps (`post_norm_eps`);
//! - queries and keys are RMS-normed per head without a gain, queries then times
//!   `qk_scale_factor`; values are not normed; scores are scaled by `head_dim^-0.5`;
//! - a rotary embedding on the sliding layers only: nothing tells a global layer a position
//!   (`layer_rope_theta` is 0 there);
//! - the attended values of every query head are gated per channel, `sigmoid(gate_proj(x))` of
//!   the layer's normed input, before the output projection;
//! - the MLP is SwiGLU with SiLU; the final norm has a plain gain; the head is not tied to the
//!   embedding, and its logits are times `output_multiplier` before the soft cap.
//!
//! Checkpoints: the release's safetensors (bf16), the INT4 release's packed 4-bit codes (see
//! [`crate::safetensors`]), and llama.cpp's `muse-glimmer` GGUF files, whose query and key rows
//! are in the order of a rotary embedding over adjacent pairs and whose norm gains are stored
//! with their `1 +` and `qk_scale_factor` ([`crate::config::TextConfig::glimmer_gguf`]).
//!
//! The reference this was written from is transformers' `modeling_muse_glimmer.py`;
//! `tools/ref_glimmer.py` is an independent numpy implementation the tests compare with.

#[doc(hidden)]
#[path = "glimmer_tiny.rs"]
pub mod tiny;

use anyhow::{Result, bail};
use serde_json::{Map, Value, json};

/// `model_type` of the release's `config.json`.
pub const MODEL_TYPE: &str = "muse_glimmer";

pub fn is_model_type(mt: &str) -> bool {
    matches!(mt, "muse_glimmer" | "muse_glimmer_text")
}

/// Rewrites a Muse Glimmer `text_config` into the fields [`crate::config::TextConfig`] reads:
/// one head shape for every layer, no per-layer embeddings, the score scale, and the rotary
/// parameters per layer type (none on the global layers when `layer_rope_theta` says so).
pub fn text_config(o: &mut Map<String, Value>) -> Result<()> {
    let n = o.get("num_hidden_layers").and_then(Value::as_u64).unwrap_or(0) as usize;
    let hd = o.get("head_dim").and_then(Value::as_u64).unwrap_or(0);
    if hd == 0 {
        bail!("Muse Glimmer config without head_dim");
    }
    for (key, want) in [("attention_bias", false), ("tie_word_embeddings", false)] {
        if o.get(key).and_then(Value::as_bool).unwrap_or(false) != want {
            bail!("Muse Glimmer config with {key}: {} is not supported", !want);
        }
    }
    if let Some(a) = o.get("hidden_activation").and_then(Value::as_str)
        && a != "silu"
    {
        bail!("Muse Glimmer config with hidden_activation {a:?} is not supported (silu is)");
    }
    let types: Vec<String> = match o.get("layer_types").and_then(Value::as_array) {
        Some(t) => t.iter().map(|v| v.as_str().unwrap_or_default().to_string()).collect(),
        None => bail!("Muse Glimmer config without layer_types"),
    };
    if types.len() != n {
        bail!("layer_types has {} entries, expected {n}", types.len());
    }
    // The rotary base, as `rope_parameters: {rope_theta}` (a converted GGUF header gives the
    // per-type map already).
    let rp = o.get("rope_parameters").cloned().unwrap_or(Value::Null);
    if rp.get("sliding_attention").is_none() {
        let theta = rp.get("rope_theta").and_then(Value::as_f64).unwrap_or(500_000.0);
        if let Some(t) = rp.get("rope_type").and_then(Value::as_str)
            && t != "default"
        {
            bail!("Muse Glimmer config with rope_type {t:?} is not supported");
        }
        // Which layers rotate: every sliding layer must, and the global ones all or none.
        let rot: Vec<bool> = match o.get("layer_rope_theta").and_then(Value::as_array) {
            Some(a) if a.len() == n => a.iter().map(|v| v.as_f64().unwrap_or(0.0) != 0.0).collect(),
            Some(a) => bail!("layer_rope_theta has {} entries, expected {n}", a.len()),
            None => types.iter().map(|t| t == "sliding_attention").collect(),
        };
        let sliding = |i: usize| types[i] == "sliding_attention";
        if (0..n).any(|i| sliding(i) && !rot[i]) {
            bail!("Muse Glimmer config with a sliding layer without rotary positions is not supported");
        }
        let global: Vec<bool> = (0..n).filter(|&i| !sliding(i)).map(|i| rot[i]).collect();
        if global.iter().any(|&r| r) && !global.iter().all(|&r| r) {
            bail!("Muse Glimmer config with rotary positions on some global layers only is not supported");
        }
        let full = if global.first().copied().unwrap_or(false) {
            json!({"rope_theta": theta})
        } else {
            // No rotation at all: zero frequencies.
            json!({"rope_theta": theta, "rope_type": "proportional", "partial_rotary_factor": 0.0})
        };
        o.insert(
            "rope_parameters".into(),
            json!({"sliding_attention": {"rope_theta": theta}, "full_attention": full}),
        );
    }
    o.insert("global_head_dim".into(), hd.into());
    o.insert("hidden_size_per_layer_input".into(), 0.into());
    o.insert("query_pre_attn_scalar".into(), hd.into());
    o.remove("num_global_key_value_heads");
    o.insert("attention_k_eq_v".into(), false.into());
    o.insert("num_kv_shared_layers".into(), 0.into());
    Ok(())
}

/// The `config.json` of a llama.cpp `muse-glimmer` GGUF file (the fields
/// [`crate::config::TextConfig`] reads).
pub fn gguf_config(h: &crate::gguf::Header) -> Result<Value> {
    use crate::gguf::Value as G;
    let a = h.arch();
    let u = |k: &str| h.get(&format!("{a}.{k}")).and_then(G::as_u64);
    let f = |k: &str| h.get(&format!("{a}.{k}")).and_then(G::as_f64);
    let need = |k: &str| u(k).ok_or_else(|| anyhow::anyhow!("GGUF metadata has no {a}.{k}"));
    let n = need("block_count")? as usize;
    let vocab = match h.tensors.iter().find(|t| t.name == "token_embd.weight") {
        Some(t) => t.ne[1],
        None => bail!("GGUF has no token_embd.weight"),
    };
    let sliding: Vec<bool> = match h.get(&format!("{a}.attention.sliding_window_pattern")) {
        Some(G::Array(v)) if v.len() == n => v.iter().map(|x| matches!(x, G::Bool(true))).collect(),
        Some(G::Array(v)) => bail!("{a}.attention.sliding_window_pattern has {} entries, expected {n}", v.len()),
        _ => (0..n).map(|i| (i + 1) % 4 != 0).collect(),
    };
    let hd = need("attention.key_length")?;
    let theta = f("rope.freq_base_swa").or(f("rope.freq_base")).unwrap_or(500_000.0);
    let types: Vec<&str> = sliding
        .iter()
        .map(|&s| if s { "sliding_attention" } else { "full_attention" })
        .collect();
    // The norm after a sublayer has an eps the header does not carry: the release's.
    Ok(json!({
        "model_type": MODEL_TYPE,
        "glimmer_gguf": true,
        "hidden_size": need("embedding_length")?,
        "intermediate_size": need("feed_forward_length")?,
        "num_hidden_layers": n,
        "num_attention_heads": need("attention.head_count")?,
        "num_key_value_heads": need("attention.head_count_kv")?,
        "head_dim": hd,
        "rms_norm_eps": f("attention.layer_norm_rms_epsilon").unwrap_or(1e-5),
        "post_norm_eps": f("attention.post_norm_rms_epsilon").unwrap_or(1e-8),
        "vocab_size": vocab,
        "sliding_window": need("attention.sliding_window")?,
        "final_logit_softcapping": f("final_logit_softcapping"),
        "output_multiplier": f("logit_scale").unwrap_or(1.0),
        "layer_types": types,
        // (llama.cpp's graph rotates the sliding layers only.)
        "layer_rope_theta": sliding.iter().map(|&s| if s { theta } else { 0.0 }).collect::<Vec<_>>(),
        "rope_parameters": {"rope_theta": theta, "rope_type": "default"},
        "max_position_embeddings": u("context_length").unwrap_or(1 << 20),
        "hidden_activation": "silu",
        "eos_token_id": h.eos_ids(),
    }))
}

/// The release's name and shape of a `muse-glimmer` GGUF tensor (`ne`: its dimensions, the
/// innermost first).
pub fn gguf_name(name: &str, ne: &[usize]) -> Option<(String, Vec<usize>)> {
    let shape: Vec<usize> = ne.iter().rev().copied().collect();
    let p = "model.language_model.";
    let to = match name {
        "token_embd.weight" => format!("{p}embed_tokens.weight"),
        "output.weight" => "lm_head.weight".to_string(),
        "output_norm.weight" => format!("{p}norm.weight"),
        n => {
            let (l, rest) = n.strip_prefix("blk.")?.split_once('.')?;
            let l: usize = l.parse().ok()?;
            let to = match rest {
                "attn_q.weight" => "self_attn.q_proj.weight",
                "attn_k.weight" => "self_attn.k_proj.weight",
                "attn_v.weight" => "self_attn.v_proj.weight",
                "attn_gate.weight" => "self_attn.gate_proj.weight",
                "attn_output.weight" => "self_attn.o_proj.weight",
                "attn_q_norm.weight" => "self_attn.q_norm.weight",
                "attn_k_norm.weight" => "self_attn.k_norm.weight",
                "attn_norm.weight" => "input_layernorm.weight",
                "post_attention_norm.weight" => "post_attention_layernorm.weight",
                "ffn_norm.weight" => "pre_feedforward_layernorm.weight",
                "post_ffw_norm.weight" => "post_feedforward_layernorm.weight",
                "ffn_gate.weight" => "mlp.gate_proj.weight",
                "ffn_up.weight" => "mlp.up_proj.weight",
                "ffn_down.weight" => "mlp.down_proj.weight",
                _ => return None,
            };
            format!("{p}layers.{l}.{to}")
        }
    };
    Some((to, shape))
}

/// The matrix `full` (`[n_out, n_in]`) of the INT4 release, whose quantized matrices are
/// `<name>_packed` (two 4-bit codes a byte, the even column in the low nibble), `<name>_scale`
/// and `<name>_offset` (float16, one per `n_in / columns` weights of a row; a weight is
/// `(code + offset) * scale`), as affine Q4; None when `full` is not stored that way.
pub fn packed_q4(files: &crate::safetensors::ModelFiles, full: &str, n_out: usize, n_in: usize) -> Result<Option<crate::quant::Q4Matrix>> {
    let (pn, sn, on) = (format!("{full}_packed"), format!("{full}_scale"), format!("{full}_offset"));
    let (Some(pi), Some(si), Some(oi)) = (files.info(&pn), files.info(&sn), files.info(&on)) else {
        return Ok(None);
    };
    if pi.dtype != "U8" || si.dtype != "F16" || oi.dtype != "F16" {
        bail!("{pn}: packed 4-bit parts of types {} / {} / {}", pi.dtype, si.dtype, oi.dtype);
    }
    let groups = si.shape.last().copied().unwrap_or(0);
    if pi.shape != [n_out, n_in / 2] || si.shape != [n_out, groups] || oi.shape != si.shape || groups == 0 {
        bail!(
            "{pn}: shapes {:?} / {:?} / {:?} for [{n_out}, {n_in}]",
            pi.shape,
            si.shape,
            oi.shape
        );
    }
    let group = n_in / groups;
    if group * groups != n_in || !group.is_multiple_of(crate::quant::QBLOCK) {
        bail!("{pn}: {groups} groups in rows of {n_in}");
    }
    let words = |b: &[u8]| -> Vec<u16> { b.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect() };
    for n in [&pn, &sn, &on] {
        files.note_use(n, true, false);
    }
    let (s, o) = (words(files.bytes(&sn)?), words(files.bytes(&on)?));
    Ok(Some(crate::quant::from_packed_q4(files.bytes(&pn)?, &s, &o, n_out, n_in, group)))
}
