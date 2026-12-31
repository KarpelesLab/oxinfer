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

#[path = "glimmer_ora.rs"]
pub mod ora;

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

/// ModelOpt's NVFP4 release, including a copy with the codes and scales already interleaved.
pub fn is_nvfp4_release(files: &crate::safetensors::ModelFiles) -> bool {
    files.has("model.language_model.embed_tokens.weight_scale_2") && files.has("lm_head.weight_scale_2")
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
        Some(t) => *t
            .ne
            .get(1)
            .ok_or_else(|| anyhow::anyhow!("GGUF token_embd.weight is not a matrix"))?,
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
    let (base, suffix) = name.rsplit_once('.')?;
    let to = match (base, suffix) {
        ("token_embd", "weight") => format!("{p}embed_tokens.weight"),
        ("output_norm", "weight") => format!("{p}norm.weight"),
        ("output", "weight") => "lm_head.weight".to_string(),
        ("output", "scale") => "lm_head.weight.gguf_scale".to_string(),
        _ => {
            let (l, part) = base.strip_prefix("blk.")?.split_once('.')?;
            let l: usize = l.parse().ok()?;
            let to = match part {
                "attn_q" => "self_attn.q_proj",
                "attn_k" => "self_attn.k_proj",
                "attn_v" => "self_attn.v_proj",
                "attn_gate" => "self_attn.gate_proj",
                "attn_output" => "self_attn.o_proj",
                "ffn_gate" => "mlp.gate_proj",
                "ffn_up" => "mlp.up_proj",
                "ffn_down" => "mlp.down_proj",
                "attn_q_norm" if suffix == "weight" => "self_attn.q_norm",
                "attn_k_norm" if suffix == "weight" => "self_attn.k_norm",
                "attn_norm" if suffix == "weight" => "input_layernorm",
                "post_attention_norm" if suffix == "weight" => "post_attention_layernorm",
                "ffn_norm" if suffix == "weight" => "pre_feedforward_layernorm",
                "post_ffw_norm" if suffix == "weight" => "post_feedforward_layernorm",
                _ => return None,
            };
            // GGUF stores the NVFP4 multiplier next to the raw ggml blocks.
            // Its MLP input scales use the same convention as ModelOpt.
            let suffix = match suffix {
                "weight" => "weight",
                "scale" => "weight.gguf_scale",
                "input_scale" if to.starts_with("mlp.") => "input_scale",
                _ => return None,
            };
            format!("{p}layers.{l}.{to}.{suffix}")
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
    let words = |b: &[u8]| -> Vec<u16> { b.as_chunks::<2>().0.iter().map(|c| u16::from_le_bytes(*c)).collect() };
    for n in [&pn, &sn, &on] {
        files.note_use(n, true, false);
    }
    let (s, o) = (words(files.bytes(&sn)?), words(files.bytes(&on)?));
    Ok(Some(crate::quant::from_packed_q4(files.bytes(&pn)?, &s, &o, n_out, n_in, group)))
}

/// The byte of the E4M3 value nearest to `x` (ties to the even mantissa), for `x` from 0 to 448.
pub fn e4m3_byte(x: f32) -> u8 {
    // (The positive values are in the order of their bytes; 0x7f is NaN.)
    let v = crate::ggml::e4m3_to_f32;
    let (mut lo, mut hi) = (0u8, 0x7eu8);
    while lo < hi {
        let mid = lo + (hi - lo).div_ceil(2);
        if v(mid) <= x {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    if lo == 0x7e {
        return lo;
    }
    let (below, above) = (x - v(lo), v(lo + 1) - x);
    if above < below || (above == below && lo & 1 == 1) {
        lo + 1
    } else {
        lo
    }
}

/// The magnitudes of the E2M1 codes.
const E2M1: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

/// Rows of `n` activations (`n` a multiple of 16) replaced by what an NVFP4 kernel reads of
/// them, as the NVFP4 release's MLPs take their inputs (ModelOpt's `input_scale`, here
/// `act_scale`; ExecuTorch's `nvfp4_folded_activation_reference` with a static scale): the
/// values rounded to bf16, then per 16 of them a block scale
/// `e4m3(min((max * (1/6)) * gs, 448))` with `gs = 1 / act_scale`, each value the E2M1 code
/// nearest to `x * (gs / scale)` (ties to the even code, at most 6) times `scale / gs`, and
/// the result rounded to bf16.
pub fn nvfp4_act(x: &mut [f32], n: usize, act_scale: f32) {
    debug_assert!(n.is_multiple_of(16));
    let bf16 = |v: f32| half::bf16::from_f32(v).to_f32();
    let gs = 1.0f32 / act_scale;
    let sixth = 1.0f32 / 6.0;
    let body = |_: usize, row: &mut [f32]| {
        for blk in row.chunks_mut(16) {
            let mut max = 0f32;
            for v in blk.iter_mut() {
                *v = if v.is_nan() { 0.0 } else { bf16(*v) };
                max = max.max(v.abs());
            }
            let sf = crate::ggml::e4m3_to_f32(e4m3_byte(((max * sixth) * gs).clamp(0.0, 448.0)));
            if sf == 0.0 {
                blk.fill(0.0);
                continue;
            }
            let (mul, back) = (gs / sf, sf / gs);
            for v in blk.iter_mut() {
                let a = (*v * mul).abs();
                // (Round to the nearest code, a tie to the one with an even mantissa.)
                let code = (a > 0.25) as usize
                    + (a >= 0.75) as usize
                    + (a > 1.25) as usize
                    + (a >= 1.75) as usize
                    + (a > 2.5) as usize
                    + (a >= 3.5) as usize
                    + (a > 5.0) as usize;
                *v = bf16((E2M1[code] * back).copysign(*v));
            }
        }
    };
    crate::kernels::for_chunks(x, n, x.len() > 4 * n, body);
}

/// The activation scales of the MLP of the layer named `lp` (`model.language_model.layers.N.`)
/// in the NVFP4 release ([`nvfp4_act`]): of the gate and up projections' input (one scale: the
/// release's kernels fuse the two) and of the down projection's. None without them.
pub fn act_scales(files: &crate::safetensors::ModelFiles, lp: &str, h: usize, inter: usize) -> Result<Option<(f32, f32)>> {
    act_scales_with(files, lp, h, inter, std::env::var("OXINFER_GLIMMER_ACT").ok().as_deref())
}

fn act_scales_with(
    files: &crate::safetensors::ModelFiles,
    lp: &str,
    h: usize,
    inter: usize,
    mode: Option<&str>,
) -> Result<Option<(f32, f32)>> {
    let get = |name: &str| -> Result<Option<f32>> {
        let full = format!("{lp}mlp.{name}.input_scale");
        if !files.has(&full) {
            return Ok(None);
        }
        let v = files.f32(&full)?;
        match v.first() {
            Some(&s) if v.len() == 1 && s.is_finite() && s >= f32::MIN_POSITIVE => Ok(Some(s)),
            _ => bail!("{full}: not one positive scale"),
        }
    };
    match (get("gate_proj")?, get("up_proj")?, get("down_proj")?) {
        (None, None, None) => Ok(None),
        (Some(g), Some(u), Some(d)) => {
            if g != u {
                bail!("{lp}mlp: the gate and up projections have different activation scales ({g}, {u})");
            }
            if !h.is_multiple_of(16) || !inter.is_multiple_of(16) {
                bail!("{lp}mlp: NVFP4 activations of {h} and {inter} values are not whole blocks of 16");
            }
            // ModelOpt rounds MLP inputs to NVFP4. The GGUF reference
            // applies the tensor multipliers without this extra rounding.
            let enabled = match mode {
                Some("bf16") => false,
                Some("nvfp4") => true,
                _ => files.metadata("general.architecture") != Some("muse-glimmer"),
            };
            Ok(enabled.then_some((g, d)))
        }
        _ => bail!("{lp}mlp: activation scales on some of its projections only"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::generate::TextLm;
    use crate::model::{Model, Quant};
    use crate::safetensors::ModelFiles;
    use serde_json::json;

    #[test]
    fn e4m3_bytes_are_the_nearest_values() {
        let v = crate::ggml::e4m3_to_f32;
        for b in 0..0x7fu8 {
            assert_eq!(e4m3_byte(v(b)), b);
        }
        // Between two values: the nearer one, and of a tie the even mantissa.
        for b in 0..0x7eu8 {
            let (lo, hi) = (v(b), v(b + 1));
            let even = if b & 1 == 0 { b } else { b + 1 };
            assert_eq!(e4m3_byte(lo + (hi - lo) * 0.5), even, "the tie above byte {b}");
            assert_eq!(e4m3_byte(lo + (hi - lo) * 0.25), b);
            assert_eq!(e4m3_byte(lo + (hi - lo) * 0.75), b + 1);
        }
        assert_eq!(e4m3_byte(448.0), 0x7e);
        assert_eq!(e4m3_byte(0.0), 0);
    }

    /// [`nvfp4_act`] against the definition written out value by value: the scale through the
    /// table of E4M3 values, the code by a search of the grid.
    #[test]
    fn quantized_inputs_follow_the_definition() {
        let bf16 = |v: f32| half::bf16::from_f32(v).to_f32();
        let mut rng = 0x9e3779b97f4a7c15u64;
        let mut next = || {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((rng >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        };
        for scale in [0.0015f32, 0.004, 1.0, 37.5] {
            let mut x: Vec<f32> = (0..64 * 16)
                .map(|i| next() * [0.01f32, 1.0, 40.0, 3000.0][i / 16 % 4] * scale)
                .collect();
            // A block of zeros, a NaN, values on a tie between two codes, a huge value.
            x[32..48].fill(0.0);
            x[5] = f32::NAN;
            x[7] = -0.0;
            x[100] = 1e30;
            let gs = 1.0f32 / scale;
            let mut want = Vec::new();
            for blk in x.chunks(16) {
                let b: Vec<f32> = blk.iter().map(|v| if v.is_nan() { 0.0 } else { bf16(*v) }).collect();
                let max = b.iter().fold(0f32, |a, v| a.max(v.abs()));
                let t = (max * (1.0f32 / 6.0)) * gs;
                let sf = crate::ggml::e4m3_to_f32(e4m3_byte(t.clamp(0.0, 448.0)));
                for &v in &b {
                    if sf == 0.0 {
                        want.push(0.0);
                        continue;
                    }
                    // (Beyond the grid: its largest value.)
                    let a = (v * (gs / sf)).abs().min(6.0);
                    // The nearest of the grid, a tie to the even code.
                    let mut best = 0;
                    for c in 1..8 {
                        let (d, e) = ((E2M1[c] - a).abs(), (E2M1[best] - a).abs());
                        if d < e || (d == e && c.is_multiple_of(2)) {
                            best = c;
                        }
                    }
                    want.push(bf16(E2M1[best] * (sf / gs)).copysign(v));
                }
            }
            let mut got = x.clone();
            nvfp4_act(&mut got, 64, scale);
            for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                assert_eq!(
                    g.to_bits(),
                    w.to_bits(),
                    "scale {scale}, value {i}: {} gives {g}, the definition {w}",
                    x[i]
                );
            }
            // Values on the grid stay (a block whose largest is 6 scales by one).
            if scale == 1.0 {
                let mut y: Vec<f32> = E2M1.iter().flat_map(|&v| [v, -v]).collect();
                let before = y.clone();
                nvfp4_act(&mut y, 16, 1.0);
                assert_eq!(y, before);
            }
        }
    }

    /// The three layouts of the tiny model: logits of a prompt in one pass, in passes of 7 and
    /// of its last tokens as one-token steps. On the CPU whatever backend the process has (the
    /// opt-in LTX and LAMQ CUDA tests install one for the test binary): the device's fast
    /// prompt plan and half caches round the NVFP4 layout's quantizer inputs into other codes
    /// (`tests/cuda_glimmer.rs`), its one pass on CUDA was 1.78 of 3.96 from its passes of 7
    /// on the CPU.
    fn runs(dir: &std::path::Path) -> (Model<'static>, [Vec<f32>; 3]) {
        crate::gpu::on_cpu(|| runs_here(dir))
    }

    fn runs_here(dir: &std::path::Path) -> (Model<'static>, [Vec<f32>; 3]) {
        let files: &'static ModelFiles = Box::leak(Box::new(ModelFiles::open(dir, true).unwrap()));
        let m = Model::load(crate::config::TextConfig::load(dir).unwrap(), files, Quant::Bf16).unwrap();
        let h = m.cfg.hidden_size;
        let ids: Vec<u32> = (0..40u32).map(|i| (i * 37 + 5) % 250).collect();
        let pass = |chunk: usize, steps: usize| {
            let mut s = m.new_session();
            let mut out = Vec::new();
            for c in ids[..40 - steps].chunks(chunk) {
                let hs = TextLm::forward_hidden_mm(&m, &mut s, c, &[]);
                out.extend(TextLm::logits(&m, &hs, hs.len() / h));
            }
            for &t in &ids[40 - steps..] {
                out.extend(TextLm::forward(&m, &mut s, &[t]));
            }
            out
        };
        let r = [pass(40, 0), pass(7, 0), pass(40, 12)];
        (m, r)
    }

    fn worst(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max)
    }

    #[test]
    #[cfg(not(target_arch = "wasm32"))]
    fn saved_nvfp4_maps_blocks_and_preserves_vision() {
        use crate::glimmer_vision::{GlimmerVision, GlimmerVisionConfig};
        let dir = crate::testdir::path("glimmer-nvfp4-save");
        let saved = dir.join("mapped");
        let config = tiny::tiny_config(tiny::TINY_VOCAB, json!({}));
        tiny::write_tiny_nvfp4(&dir, &config).unwrap();
        crate::gpu::on_cpu(|| {
            let original = ModelFiles::open(&dir, false).unwrap();
            // No model has been loaded yet. No save-time tensor selection can
            // discard an activation scale or the optional vision tower.
            crate::engine::save_quantized(&dir, &saved, &original, Quant::Q4).unwrap();
            let mapped = ModelFiles::open(&saved, false).unwrap();
            assert_eq!(mapped.metadata("oxinfer_nvfp4"), Some("ggml"));
            assert_eq!(mapped.info("lm_head.weight").unwrap().shape[2], 36);
            assert!(!mapped.has("lm_head.weight_scale"));
            for n in original.names() {
                if !n.ends_with(".weight_scale") && !original.has(&format!("{n}_scale_2")) {
                    assert_eq!(original.bytes(n).unwrap(), mapped.bytes(n).unwrap(), "{n}");
                }
            }
            let probe = |files: &ModelFiles, stream| {
                let cfg = crate::config::TextConfig::load(&dir).unwrap();
                let vc = GlimmerVisionConfig::load(&dir).unwrap().unwrap();
                let tower = GlimmerVision::load(vc, files, cfg.hidden_size).unwrap();
                let pic = tower.preprocess(&vec![127; 24 * 16 * 3], 24, 16, 128).unwrap();
                let vision = tower.encode(&pic);
                let mut model = Model::load(cfg, files, Quant::Bf16).unwrap();
                if stream {
                    let s = crate::stream::attach_gemma(&mut model, files, Default::default()).unwrap();
                    assert!(s.plan().streamed_bytes > 0);
                    assert_eq!(s.plan().unmapped_bytes, 0);
                }
                let mut sess = model.new_session();
                let prompt = TextLm::forward(&model, &mut sess, &[2, 7, 14, 3, 56, 213]);
                let step = TextLm::forward(&model, &mut sess, &[10]);
                (vision, prompt, step)
            };
            let want = probe(&original, false);
            assert_eq!(want, probe(&mapped, false));
            assert_eq!(want, probe(&mapped, true));
            let err = crate::engine::save_quantized(&saved, &dir.join("again"), &mapped, Quant::Q4).unwrap_err();
            assert!(err.to_string().contains("already contains mapped"));
        });
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// The NVFP4 layout: the matrices stay NVFP4 blocks, the MLPs carry their activation
    /// scales, and a pass, passes of 7 and one-token steps give the same logits. (The steps'
    /// kernels with one int8 plane of activations were 1.9 away: a rounding before the
    /// quantizer is another code, hence the three planes `Model::load` chooses.)
    #[test]
    fn the_nvfp4_layout_reads_as_stored() {
        nvfp4_layout("glimmer-nvfp4-layout");
    }

    /// [`the_nvfp4_layout_reads_as_stored`] after `cuda::fp8_tests`' tiny models in this
    /// process (with `OXINFER_FP8_CUDA_TEST` and an NVIDIA GPU; elsewhere the check alone),
    /// the pair that failed when the two ran together: they once left the CUDA backend
    /// installed. Its passes run on whatever backend the process has (not [`runs`]), so
    /// this fails if that test leaves one again. (Not beside the opt-in tests that install a
    /// backend for the process by design: `OXINFER_LTX_CUDA_TEST`, `OXINFER_LAMQ_CUDA_TEST`.)
    #[test]
    fn the_nvfp4_layout_reads_as_stored_after_the_fp8_models() {
        #[cfg(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32"))))]
        crate::cuda::fp8_tests::fp8_tiny_models_match_cpu();
        assert!(crate::gpu::installed().is_none(), "a backend is installed for the process");
        nvfp4_layout_with("glimmer-nvfp4-layout-after", runs_here);
    }

    fn nvfp4_layout(name: &str) {
        nvfp4_layout_with(name, runs);
    }

    fn nvfp4_layout_with(name: &str, runs: fn(&std::path::Path) -> (Model<'static>, [Vec<f32>; 3])) {
        let dir = crate::testdir::path(name);
        let config = tiny::tiny_config(tiny::TINY_VOCAB, json!({}));
        let deq = tiny::write_tiny_nvfp4(&dir, &config).unwrap();
        let (m, [whole, parts, steps]) = runs(&dir);
        assert!(m.layers.iter().all(|l| l.act_scale == Some((0.0015, 0.004))));
        // The embedding's rows are the values the stored codes stand for.
        let (_, _, emb) = deq.iter().find(|t| t.0 == "model.language_model.embed_tokens.weight").unwrap();
        let h = m.cfg.hidden_size;
        for tok in [0u32, 7, 255] {
            let row = m.embed_scaled(tok);
            assert_eq!(row, emb[tok as usize * h..(tok as usize + 1) * h], "token {tok}");
        }
        let top = whole.iter().fold(0f32, |a, b| a.max(b.abs()));
        let (p, s) = (worst(&whole, &parts), worst(&whole, &steps));
        assert!(p < 1e-4 * top, "passes of 7: {p} of {top}");
        assert!(s < 1e-4 * top, "one-token steps: {s} of {top}");
    }

    #[test]
    fn gguf_nvfp4_reads_multipliers_and_mlp_input_scales() {
        use crate::deepseek4::tiny::{Meta, gguf_bytes_with};
        let dir = crate::testdir::TestDir::new("glimmer-nvfp4-gguf");
        let path = dir.path().join("weights.gguf");
        let meta = [
            ("general.architecture", Meta::Str("muse-glimmer")),
            ("muse-glimmer.block_count", Meta::U32(1)),
        ];
        // E4M3 byte 56 = 1 and E2M1 code 4 = 2. Every matrix
        // contains the same codes but has its own tensor multiplier.
        let mut block = [0x44u8; 36];
        block[..4].fill(56);
        let linear = [
            ("output", "lm_head", 0.125),
            ("blk.0.attn_q", "model.language_model.layers.0.self_attn.q_proj", 0.25),
            ("blk.0.ffn_gate", "model.language_model.layers.0.mlp.gate_proj", 0.5),
        ];
        let write = |factor: Option<f32>| {
            let mut tensors = vec![];
            let scalar = |key: String, v: f32| (key, vec![1usize], vec![v]);
            for (base, _, multiplier) in linear {
                tensors.push((format!("{base}.weight"), vec![2, 64], vec![]));
                if let Some(f) = factor {
                    let value = f * multiplier;
                    tensors.push(scalar(format!("{base}.scale"), value));
                }
            }
            for (part, value) in [("gate", 0.015625f32), ("up", 0.015625), ("down", 0.0625)] {
                tensors.push(scalar(format!("blk.0.ffn_{part}.input_scale"), value));
            }
            let file = gguf_bytes_with(&meta, &tensors, |name, _, values| {
                if name.ends_with(".weight") {
                    (40, block.repeat(2))
                } else {
                    (0, values[0].to_le_bytes().to_vec())
                }
            });
            std::fs::write(&path, file).unwrap();
        };
        write(Some(1.0));
        for in_memory in [false, true] {
            let files = ModelFiles::open_file(&path, in_memory).unwrap();
            for (_, full, factor) in linear {
                let name = format!("{full}.weight");
                assert_eq!(files.f32(&name).unwrap(), vec![2.0 * factor; 128]);
                let w = crate::model::load_lin(&files, &name, 2, 64, Quant::Q4).unwrap();
                let mut row = [0.0; 64];
                assert!(w.rows(&[1], 64, &mut row));
                assert_eq!(row, [2.0 * factor; 64]);
            }
            let read = |mode| act_scales_with(&files, "model.language_model.layers.0.", 64, 64, mode).unwrap();
            assert_eq!(read(None), None);
            assert_eq!(read(Some("bf16")), None);
            assert_eq!(read(Some("nvfp4")), Some((0.015625, 0.0625)));
        }
        for bad in [None, Some(0.0), Some(f32::NAN)] {
            write(bad);
            let files = ModelFiles::open_file(&path, false).unwrap();
            assert!(crate::model::load_lin(&files, "lm_head.weight", 2, 64, Quant::Bf16).is_err());
        }
        assert!(gguf_name("blk.0.attn_norm.scale", &[1]).is_none());
        assert!(gguf_name("blk.0.attn_q.input_scale", &[1]).is_none());
    }

    /// The bf16 layout, llama.cpp's GGUF dialect of it and the INT4 release's packed codes.
    #[test]
    fn the_other_layouts_agree() {
        let dir = crate::testdir::path("glimmer-layouts");
        let config = tiny::tiny_config(tiny::TINY_VOCAB, json!({}));
        tiny::write_tiny(&dir, &config).unwrap();
        let (_, [whole, parts, steps]) = runs(&dir);
        let top = whole.iter().fold(0f32, |a, b| a.max(b.abs()));
        assert!(worst(&whole, &parts) < 1e-4 * top && worst(&whole, &steps) < 1e-4 * top);
        // The same float weights with the NVFP4 release's activation scales: the quantizer is
        // in the pass (other logits), in a pass and in steps alike.
        let act = crate::testdir::path("glimmer-layouts-act");
        tiny::write_tiny_act(&act, &config).unwrap();
        let (_, [wa, pa, sa]) = runs(&act);
        assert!(worst(&wa, &whole) > 0.02 * top, "the scales change nothing: {}", worst(&wa, &whole));
        assert!(worst(&wa, &pa) < 1e-4 * top && worst(&wa, &sa) < 1e-4 * top);
        let gguf = dir.join("tiny.gguf");
        tiny::write_tiny_gguf(&dir, &gguf).unwrap();
        let (_, [g, ..]) = runs(&gguf);
        assert!(worst(&whole, &g) < 1e-4 * top, "the GGUF dialect: {}", worst(&whole, &g));
        // The packed 4-bit codes: other weights (a 4-bit grid), read by the 4-bit kernels.
        let int4 = crate::testdir::path("glimmer-layouts-int4");
        tiny::write_tiny_int4(&int4, &config, 32, 32).unwrap();
        let (m4, [w4, p4, s4]) = runs(&int4);
        assert_eq!(m4.quant, Quant::Q4);
        // (Other weights: the tiny model's random matrices on a grid of 16 values.)
        assert!(worst(&w4, &whole) > 1e-3 * top);
        let (p, s) = (worst(&w4, &p4), worst(&w4, &s4));
        eprintln!("the 4-bit layout: passes of 7 within {p:.2e}, steps within {s:.2e} of one pass (up to {top:.1})");
        assert!(p < 0.2 * top && s < 0.2 * top, "{p} {s} of {top}");
    }
}
