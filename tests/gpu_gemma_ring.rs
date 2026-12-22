//! The device copies of a Gemma session's sliding-window caches are rings of the window and a
//! few rows more (`kv_rings` in `cuda_decode.rs`), the host caches keeping every position: a
//! long session cut back across what the rings still hold (the prompt cache's common prefix,
//! an edited message, a rejected draft) must go on bit for bit as a new session that ran the
//! same passes, and as the same passes over copies of every position. A tiny random Gemma 4
//! with a window of 16, rings of 16 + 64 rows (`OXINFER_KV_RING=64`), per-layer embeddings and
//! KV-sharing layers (a sliding one and a full one read the caches of earlier layers); and a tiny
//! random Gemma 3 as llama.cpp's `gemma3` GGUF file in Q4_K_M's formats (`gemma3_tiny`: the 5:1
//! pattern, a window of 16).
//!
//! Its own test binary: it installs the process-wide GPU backend and sets the environment.

#![cfg(all(feature = "gpu", not(target_arch = "wasm32")))]

mod isolate;

use oxinfer::generate::Chain;
use oxinfer::model::{Model, Quant, Session};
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

type Tensors = Vec<(String, Vec<usize>, Vec<f32>)>;

fn rnd(s: &mut u64, n: usize, scale: f32) -> Vec<f32> {
    (0..n).map(|_| lcg(s) * scale).collect()
}

fn norm(s: &mut u64, t: &mut Tensors, name: String, n: usize, offset: f32) {
    let v = rnd(s, n, 0.4).iter().map(|v| offset + v).collect();
    t.push((name, vec![n], v));
}

/// A random Gemma 4: sliding, full, sliding layers, then a sliding and a full one that read the
/// caches of layers 2 and 1; per-layer embeddings.
fn tiny_gemma() -> PathBuf {
    let (heads, kv, hd, ghd, inter, p) = (2usize, 1usize, 256usize, 512usize, 512usize, 64usize);
    let types = [
        "sliding_attention",
        "full_attention",
        "sliding_attention",
        "sliding_attention",
        "full_attention",
    ];
    let nl = types.len();
    let dir = oxinfer::testdir::path("gemma-ring");
    std::fs::create_dir_all(&dir).unwrap();
    let cfg = serde_json::json!({
        "model_type": "gemma4_text", "hidden_size": H, "intermediate_size": inter, "num_hidden_layers": nl,
        "num_attention_heads": heads, "num_key_value_heads": kv, "num_global_key_value_heads": kv,
        "head_dim": hd, "global_head_dim": ghd, "vocab_size": VOCAB, "vocab_size_per_layer_input": VOCAB,
        "hidden_size_per_layer_input": p, "sliding_window": 16, "final_logit_softcapping": 30.0,
        "rms_norm_eps": 1e-6, "layer_types": types, "num_kv_shared_layers": 2,
    });
    std::fs::write(dir.join("config.json"), serde_json::to_vec(&cfg).unwrap()).unwrap();
    let mut s = 11u64;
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

/// The tiny Gemma 3 of `gemma3_tiny` as a GGUF file with Q4_K_M's formats: Q6_K embedding and
/// down projections, Q8_0 values, Q4_K the rest.
fn tiny_gemma3_gguf() -> PathBuf {
    use oxinfer::ggml::GgmlType;
    let dir = oxinfer::testdir::path("gemma3-gguf-ring");
    oxinfer::gemma3_tiny::write(&dir, &oxinfer::gemma3_tiny::config(serde_json::json!({}))).unwrap();
    let f = dir.join("gguf").join("tiny-Q4_K_M.gguf");
    std::fs::create_dir_all(f.parent().unwrap()).unwrap();
    oxinfer::gemma3_tiny::write_gguf(&dir, &f, &|name, _| {
        Some(if name == "token_embd.weight" || name.ends_with("ffn_down.weight") {
            GgmlType::Q6_K
        } else if name.ends_with("attn_v.weight") {
            GgmlType::Q8_0
        } else {
            GgmlType::Q4_K
        })
    })
    .unwrap();
    f
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn toks(n: usize, a: u32, b: u32) -> Vec<u32> {
    (0..n as u32).map(|i| (i * a + b) % VOCAB as u32).collect()
}

/// Greedy steps from logits `l`: every step's logits.
fn steps(model: &Model, sess: &mut Session, mut l: Vec<f32>, n: usize) -> Vec<Vec<u32>> {
    let mut out = vec![bits(&l)];
    for _ in 0..n {
        let tok = oxinfer::sampler::argmax(&l);
        l = model.forward(sess, &[tok]);
        out.push(bits(&l));
    }
    out
}

/// A verification pass of `draft` whose last `reject` tokens are cut back, then greedy steps.
fn verify_then_steps(model: &Model, sess: &mut Session, draft: &[u32], reject: usize, n: usize) -> Vec<Vec<u32>> {
    let at = sess.pos;
    let (_, logits) = model.verify_hidden(sess, draft);
    let keep = draft.len() - reject;
    sess.truncate(at + keep);
    let l = logits[(keep - 1) * VOCAB..keep * VOCAB].to_vec();
    let mut out = vec![bits(&l)];
    out.extend(steps(model, sess, l, n));
    out
}

/// Per session, its name and the bits of the logits of its passes.
type Runs = Vec<(&'static str, Vec<Vec<u32>>)>;

/// What the sessions give after their prefix `p1`: `(name, logits of every pass)`; and the
/// tokens of a greedy chain on the device (`Model::decode_greedy`) past the rings' spare rows.
fn scenarios(model: &Model) -> (Runs, Vec<u32>) {
    let p1 = toks(150, 211, 17);
    let p2 = toks(200, 97, 5);
    let x = toks(30, 53, 9);
    let s = toks(40, 131, 3);
    let draft = toks(8, 71, 1);
    let mut all = Vec::new();
    // A new session: the prefix, then the suffix, verification, greedy steps.
    let fresh = |sess: &mut Session| {
        let mut out = vec![bits(&model.forward(sess, &s))];
        out.extend(verify_then_steps(model, sess, &draft, 5, 20));
        out
    };
    let mut a = model.new_session();
    model.forward(&mut a, &p1);
    all.push(("new session", fresh(&mut a)));
    // Far past the prefix (the rings wrap a few times), then cut back to it: the window's rows
    // are copied up again.
    let mut b = model.new_session();
    model.forward(&mut b, &p1);
    let l = model.forward(&mut b, &p2);
    steps(model, &mut b, l, 30);
    b.truncate(p1.len());
    all.push(("cut back past the rings", fresh(&mut b)));
    // A little past it, then cut back: within the rings' spare rows.
    let mut c = model.new_session();
    model.forward(&mut c, &p1);
    model.forward(&mut c, &x);
    c.truncate(p1.len());
    all.push(("cut back within the rings", fresh(&mut c)));
    // The same session cut back again, after its rows were copied up.
    c.truncate(p1.len());
    all.push(("cut back twice", fresh(&mut c)));
    // A greedy chain of 300 passes (the rings wrap in it, past the room a chain takes at a
    // time), then cut back.
    let mut d = model.new_session();
    model.forward(&mut d, &p1);
    let l = model.forward(&mut d, &p2);
    let mut chained = Vec::new();
    let first = oxinfer::sampler::argmax(&l);
    let kept = model.decode_greedy(&mut d, first, 300, &mut |t| {
        chained.push(t);
        Chain::Go
    });
    // (None: no chain on this device; the host's steps then.)
    eprintln!("chain: {kept:?} passes kept");
    if kept.is_some() {
        assert_eq!(chained.len(), 300);
    }
    d.truncate(p1.len());
    all.push(("cut back after a chain", fresh(&mut d)));
    (all, chained)
}

/// Steps that cross the rings' wrap (every 80 positions: the window of 16 and 64 rows more)
/// within one step's rows: verification passes of 7 tokens from position 150 (rows 157-163,
/// 234-240, 318-324 straddle a wrap), each the logits one-token steps of a twin session give;
/// and batched steps of three sessions (`Model::forward_batch`, rows of one plan step) at
/// positions 150, 155 and 158 for 100 steps, each row the logits of its session's one-token
/// steps. Every pass's logits.
fn wraps(model: &Model) -> Vec<Vec<u32>> {
    let p1 = toks(150, 211, 17);
    let mut out = Vec::new();
    let (mut v, mut one) = (model.new_session(), model.new_session());
    model.forward(&mut v, &p1);
    model.forward(&mut one, &p1);
    for (i, chunk) in toks(196, 29, 7).chunks(7).enumerate() {
        let at = v.pos;
        let (_, logits) = model.verify_hidden(&mut v, chunk);
        assert_eq!(v.pos, at + chunk.len());
        for (j, &t) in chunk.iter().enumerate() {
            let l = bits(&model.forward(&mut one, &[t]));
            let r = bits(&logits[j * VOCAB..(j + 1) * VOCAB]);
            assert!(r == l, "verification pass {i} at {at}, row {j}: not the one-token step's logits");
            out.push(r);
        }
    }
    let starts = [150, 155, 158];
    let mut rows: Vec<Session> = starts.iter().map(|_| model.new_session()).collect();
    let mut alone: Vec<Session> = starts.iter().map(|_| model.new_session()).collect();
    let mut next = Vec::new();
    for ((r, a), &n) in rows.iter_mut().zip(&mut alone).zip(&starts) {
        let p = toks(n, 113, n as u32);
        let l = model.forward(r, &p);
        model.forward(a, &p);
        next.push(oxinfer::sampler::argmax(&l));
    }
    for step in 0..100 {
        let mut refs: Vec<&mut Session> = rows.iter_mut().collect();
        let batch = model.forward_batch(&mut refs, &next);
        for (k, (a, l)) in alone.iter_mut().zip(&batch).enumerate() {
            let want = bits(&model.forward(a, &[next[k]]));
            assert!(bits(l) == want, "batched step {step}, session {k}: not its one-token step's logits");
            out.push(want);
        }
        next = batch.iter().map(|l| oxinfer::sampler::argmax(l)).collect();
    }
    out
}

/// The bytes of the sessions' device copies of their caches (CUDA).
fn device_copies() -> Option<usize> {
    #[cfg(not(any(target_os = "macos", target_os = "ios")))]
    return Some(oxinfer::cuda::kv_copies_bytes());
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    None
}

/// The bytes a session of 381 positions holds on a CUDA device (its copies of the caches).
fn long_session_copies(model: &Model) -> Option<usize> {
    let before = device_copies()?;
    let mut sess = model.new_session();
    model.forward(&mut sess, &toks(381, 7, 3));
    Some(device_copies()?.saturating_sub(before))
}

#[test]
fn cut_back_across_the_rings_is_a_new_session() {
    // SAFETY: before any thread of the test reads the environment.
    unsafe {
        std::env::set_var("OXINFER_PREFILL_TOKENS", "64");
        std::env::set_var("OXINFER_KV_RING", "64");
        // Half caches also on GPUs without matrix units (Metal: their decode, rows and
        // verification plans; no prefill plan then).
        std::env::set_var("OXINFER_GPU_KV_ANY", "1");
    }
    let plat = oxinfer::platform::detect();
    let Ok(Some(_)) = oxinfer::gpu::init(&plat, oxinfer::platform::DevicePref::Auto) else {
        eprintln!("no GPU: skipped");
        return;
    };
    let (gemma4, gemma3) = (tiny_gemma(), tiny_gemma3_gguf());
    // (A GGUF file's matrices are read in their formats whatever the quantization asked for.)
    for (dir, quants) in [(&gemma4, &[Quant::Bf16, Quant::Q8][..]), (&gemma3, &[Quant::Bf16][..])] {
        eprintln!("{}", dir.display());
        let files = ModelFiles::open(dir, true).unwrap();
        let load = |quant| {
            let cfg = oxinfer::config::TextConfig::load(dir).unwrap();
            Model::load(cfg, &files, quant).unwrap()
        };
        for &quant in quants {
            // The device's copies of the caches as f32 rows, then as half rows (`gpu_kv`), and on
            // CUDA as q8 rows (`gpu_kv=q8`; Metal has no q8 copies): the logits of the wrapping
            // steps of each.
            let (mut by_kv, mut bytes_by_kv) = (Vec::new(), Vec::new());
            use oxinfer::inkling::KvCache;
            let fmts: &[KvCache] = if cfg!(any(target_os = "macos", target_os = "ios")) {
                &[KvCache::F32, KvCache::F16]
            } else {
                &[KvCache::F32, KvCache::F16, KvCache::Q8]
            };
            for &fmt in fmts {
                oxinfer::gpu::set_kv_fmt(Some(fmt));
                let kv = fmt.name();
                // Rings (the plans read the environment when they are made: a model of its own each).
                let model = load(quant);
                let (ring, ring_chain) = scenarios(&model);
                let ring_wraps = wraps(&model);
                let ring_bytes = long_session_copies(&model);
                drop(model);
                // Copies of every position.
                unsafe { std::env::set_var("OXINFER_KV_RING", "0") };
                let model = load(quant);
                let (flat, flat_chain) = scenarios(&model);
                let flat_wraps = wraps(&model);
                let flat_bytes = long_session_copies(&model);
                drop(model);
                unsafe { std::env::set_var("OXINFER_KV_RING", "64") };
                assert!(ring_chain == flat_chain, "{quant:?} {kv}: the chains differ");
                let distinct = ring[0].1.iter().collect::<std::collections::BTreeSet<_>>().len();
                assert!(distinct > 5, "{quant:?} {kv}: degenerate reference");
                for ((name, r), (_, f)) in ring.iter().zip(&flat) {
                    assert!(r == f, "{quant:?} {kv}, {name}: rings and copies of every position differ");
                    assert!(r == &ring[0].1, "{quant:?} {kv}, {name}: not the new session's logits");
                }
                assert!(
                    ring_wraps == flat_wraps,
                    "{quant:?} {kv}: steps across the wrap differ between rings and copies of every position"
                );
                if let (Some(r), Some(f)) = (ring_bytes, flat_bytes) {
                    eprintln!("{quant:?}: device copies of a 381-position session: {r} bytes in rings, {f} with every position");
                    assert!(r > 0, "{quant:?}: the device ran none of the passes");
                    assert!(r < f, "{quant:?}: the rings hold every position");
                }
                by_kv.push(ring_wraps);
                bytes_by_kv.push(ring_bytes);
            }
            oxinfer::gpu::set_kv_half(None);
            // The half rows round the keys and values: other logits, so the half kernels ran (and
            // within each mode the checks above held: rows, chains, verification and cut-backs give
            // the one-token steps' bits). On CUDA the half copies take half the bytes, the q8 ones
            // a little over a quarter.
            assert!(by_kv[0] != by_kv[1], "{quant:?}: the half caches gave the f32 ones' logits");
            if by_kv.len() > 2 {
                assert!(by_kv[2] != by_kv[1], "{quant:?}: the q8 caches gave the half ones' logits");
                if let [Some(f), _, Some(q)] = bytes_by_kv[..] {
                    eprintln!("{quant:?}: device copies of a 381-position session in rings: {q} bytes as q8 rows");
                    assert!(
                        10 * q <= 3 * f + 10 * 256 * 10,
                        "{quant:?}: q8 copies of {q} bytes against {f} of f32"
                    );
                }
            }
            if let [Some(f), Some(h), ..] = bytes_by_kv[..] {
                eprintln!("{quant:?}: device copies of a 381-position session in rings: {f} bytes as f32 rows, {h} as half rows");
                assert!(
                    2 * h <= f + 2 * 256 * 10,
                    "{quant:?}: the half copies are not half the f32 ones ({h} against {f})"
                );
            }
        }
    }
    std::fs::remove_dir_all(&gemma4).unwrap();
    std::fs::remove_dir_all(gemma3.parent().unwrap().parent().unwrap()).unwrap();
}
