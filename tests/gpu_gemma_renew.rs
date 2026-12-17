//! A Gemma session started over in its own buffers (`Model::renew_session`, what a request
//! that shares nothing with its session's does: `Engine::start_over`) against a new session,
//! on a tiny random Gemma 4 with per-layer embeddings: the logits of a prompt and of the steps
//! after it must be the new session's bit for bit, on the host and on a GPU, after a longer
//! conversation whose caches (and their copies on the device) the session keeps.
//!
//! A new session's caches are memory nothing wrote yet: Gemma 4 26B-A4B UD-IQ2_XXS on an RTX
//! 5080, a 4,000-token prompt, 1,277 to 1,414 tok/s in a new session (2.0 of its 2.5 s were
//! the first writes to the caches' pages) and 7,888 to 7,897 in a renewed one
//! (docs/gemma-4-26b.md).
//!
//! Its own test binary: it installs the process-wide GPU backend.

#![cfg(all(feature = "gpu", not(target_arch = "wasm32")))]

mod isolate;

use oxinfer::generate::TextLm;
use oxinfer::model::Quant;
use oxinfer::safetensors::ModelFiles;
use std::path::{Path, PathBuf};

const H: usize = 256;
const VOCAB: usize = 1500;

fn lcg(s: &mut u64) -> f32 {
    *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    ((*s >> 40) as f32 / (1u64 << 24) as f32) - 0.5
}

/// `tensors` (name, shape, values) as one bf16 safetensors file.
fn write_safetensors(path: &Path, tensors: &[(String, Vec<usize>, Vec<f32>)]) {
    let mut header = serde_json::Map::new();
    let mut data = Vec::new();
    for (name, shape, vals) in tensors {
        assert_eq!(vals.len(), shape.iter().product::<usize>(), "{name}");
        let start = data.len();
        for &v in vals {
            data.extend_from_slice(&((v.to_bits() + 0x8000) >> 16).to_le_bytes()[..2]);
        }
        header.insert(
            name.clone(),
            serde_json::json!({ "dtype": "BF16", "shape": shape, "data_offsets": [start, data.len()] }),
        );
    }
    let mut json = serde_json::to_vec(&header).unwrap();
    while !json.len().is_multiple_of(8) {
        json.push(b' ');
    }
    let mut out = (json.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(&json);
    out.extend_from_slice(&data);
    std::fs::write(path, out).unwrap();
}

/// One test at a time: `check` turns the chains off for a moment.

/// Not a multiple of the argmax's 1024-value blocks.
fn tmp(tag: &str, cfg: serde_json::Value) -> PathBuf {
    let dir = oxinfer::testdir::path(&format!("gemma-renew-{tag}"));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("config.json"), serde_json::to_vec(&cfg).unwrap()).unwrap();
    dir
}

type Tensors = Vec<(String, Vec<usize>, Vec<f32>)>;

fn rnd(s: &mut u64, n: usize, scale: f32) -> Vec<f32> {
    (0..n).map(|_| lcg(s) * scale).collect()
}

fn norm(s: &mut u64, t: &mut Tensors, name: String, n: usize, offset: f32) {
    let v = rnd(s, n, 0.4).iter().map(|v| offset + v).collect();
    t.push((name, vec![n], v));
}

/// A random Gemma 4 (two sliding layers and a global one, per-layer embeddings).
fn tiny_gemma() -> PathBuf {
    let (heads, kv, hd, ghd, inter, p) = (2usize, 1usize, 256usize, 512usize, 512usize, 64usize);
    let types = ["sliding_attention", "sliding_attention", "full_attention"];
    let nl = types.len();
    let dir = tmp(
        "gemma",
        serde_json::json!({
            "model_type": "gemma4_text", "hidden_size": H, "intermediate_size": inter, "num_hidden_layers": nl,
            "num_attention_heads": heads, "num_key_value_heads": kv, "num_global_key_value_heads": kv,
            "head_dim": hd, "global_head_dim": ghd, "vocab_size": VOCAB, "vocab_size_per_layer_input": VOCAB,
            "hidden_size_per_layer_input": p, "sliding_window": 16, "final_logit_softcapping": 30.0,
            "rms_norm_eps": 1e-6, "layer_types": types,
        }),
    );
    let mut s = 5u64;
    let si = 2.0 / (H as f32).sqrt();
    let mut t: Tensors = vec![("model.embed_tokens.weight".into(), vec![VOCAB, H], rnd(&mut s, VOCAB * H, 0.02))];
    t.push((
        "model.embed_tokens_per_layer.weight".into(),
        vec![VOCAB, nl * p],
        rnd(&mut s, VOCAB * nl * p, 2.0),
    ));
    t.push((
        "model.per_layer_model_projection.weight".into(),
        vec![nl * p, H],
        rnd(&mut s, nl * p * H, si),
    ));
    norm(&mut s, &mut t, "model.per_layer_projection_norm.weight".into(), p, 1.0);
    norm(&mut s, &mut t, "model.norm.weight".into(), H, 1.0);
    for (l, ty) in types.iter().enumerate() {
        let pf = format!("model.layers.{l}.");
        let d = if *ty == "sliding_attention" { hd } else { ghd };
        t.push((
            format!("{pf}self_attn.q_proj.weight"),
            vec![heads * d, H],
            rnd(&mut s, heads * d * H, si),
        ));
        t.push((format!("{pf}self_attn.k_proj.weight"), vec![kv * d, H], rnd(&mut s, kv * d * H, si)));
        t.push((format!("{pf}self_attn.v_proj.weight"), vec![kv * d, H], rnd(&mut s, kv * d * H, si)));
        t.push((
            format!("{pf}self_attn.o_proj.weight"),
            vec![H, heads * d],
            rnd(&mut s, H * heads * d, 1.0),
        ));
        // Small attention logits (Gemma 4 does not scale them).
        let q: Vec<f32> = rnd(&mut s, d, 0.4).iter().map(|v| 0.1 * (1.0 + v)).collect();
        t.push((format!("{pf}self_attn.q_norm.weight"), vec![d], q));
        norm(&mut s, &mut t, format!("{pf}self_attn.k_norm.weight"), d, 1.0);
        for n in [
            "input_layernorm",
            "post_attention_layernorm",
            "pre_feedforward_layernorm",
            "post_feedforward_layernorm",
            "post_per_layer_input_norm",
        ] {
            norm(&mut s, &mut t, format!("{pf}{n}.weight"), H, 1.0);
        }
        for (n, o, i) in [("gate", inter, H), ("up", inter, H), ("down", H, inter)] {
            t.push((format!("{pf}mlp.{n}_proj.weight"), vec![o, i], rnd(&mut s, o * i, si)));
        }
        t.push((format!("{pf}per_layer_input_gate.weight"), vec![p, H], rnd(&mut s, p * H, si)));
        t.push((format!("{pf}per_layer_projection.weight"), vec![H, p], rnd(&mut s, H * p, 0.2)));
    }
    write_safetensors(&dir.join("model.safetensors"), &t);
    dir
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// The logits of `prompt` and of six greedy steps after it, in `sess`.
fn run(model: &oxinfer::model::Model, sess: &mut oxinfer::model::Session, prompt: &[u32]) -> Vec<Vec<u32>> {
    let mut l = model.forward(sess, prompt);
    let mut out = vec![bits(&l)];
    for _ in 0..6 {
        let tok = oxinfer::sampler::argmax(&l);
        l = model.forward(sess, &[tok]);
        out.push(bits(&l));
    }
    out
}

/// Bytes of the sessions' copies of their caches on a CUDA device (None elsewhere).
fn device_copies() -> Option<usize> {
    #[cfg(not(any(target_os = "macos", target_os = "ios")))]
    return Some(oxinfer::cuda::kv_copies_bytes());
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    None
}

/// Returns the bytes of the renewed session's copies on a CUDA device.
fn check(name: &str, model: &oxinfer::model::Model) -> Option<usize> {
    // (Past the sliding window of 16.)
    let a: Vec<u32> = (0..40u32).map(|i| (i * 211 + 17) % VOCAB as u32).collect();
    let b: Vec<u32> = (0..70u32).map(|i| (i * 97 + 5) % VOCAB as u32).collect();
    let want = run(model, &mut model.new_session(), &a);
    let distinct = want.iter().collect::<std::collections::BTreeSet<_>>().len();
    assert!(distinct > 3, "{name}: degenerate reference");
    // A longer conversation first, then the prompt in the same buffers.
    let mut sess = model.new_session();
    run(model, &mut sess, &b);
    let held = sess.cache_bytes();
    assert!(held > 0);
    model.renew_session(&mut sess);
    assert_eq!(model.session_len(&sess), 0, "{name}: a renewed session holds positions");
    assert_eq!(sess.cache_bytes(), held, "{name}: a renewed session's buffers were not kept");
    let copies = device_copies();
    assert!(
        run(model, &mut sess, &a) == want,
        "{name}: a renewed session's logits are not a new one's"
    );
    // Again, and after a shorter conversation.
    model.renew_session(&mut sess);
    assert!(
        run(model, &mut sess, &b[..9]) == run(model, &mut model.new_session(), &b[..9]),
        "{name}: twice"
    );
    model.renew_session(&mut sess);
    assert!(run(model, &mut sess, &a) == want, "{name}: after a shorter conversation");
    copies
}

#[test]
fn a_renewed_session_is_a_new_one() {
    let dir = tiny_gemma();
    let files = ModelFiles::open(&dir, true).unwrap();
    let load = |quant| {
        let cfg = oxinfer::config::TextConfig::load(&dir).unwrap();
        oxinfer::model::Model::load(cfg, &files, quant).unwrap()
    };
    for quant in [Quant::Bf16, Quant::Q8] {
        assert!(check(&format!("host {quant:?}"), &load(quant)).is_none_or(|b| b == 0));
    }
    let plat = oxinfer::platform::detect();
    if let Ok(Some(_)) = oxinfer::gpu::init(&plat, oxinfer::platform::DevicePref::Auto) {
        for quant in [Quant::Bf16, Quant::Q8] {
            // (The session's copies on the device are kept with its caches.)
            let copies = check(&format!("device {quant:?}"), &load(quant));
            assert!(
                copies.is_none_or(|b| b > 0),
                "{quant:?}: the device ran none of the session's passes"
            );
        }
    } else {
        eprintln!("no GPU: the host only");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}
