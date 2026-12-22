//! A model too large for the card on CUDA (hybrid plans, `crate::gpu::decode::HybridCell`):
//! its first layers on the host's CPU kernels, the others and the head on the device, each
//! pass crossing once. Split by `OXINFER_GPU_SPLIT=2` (the last two layers on the device, as
//! a card with room for two of them would take):
//!
//! - the tiny Qwen3 MoE (`oxinfer::qwen::tiny::write_qwen3_moe`: a dense layer among its MoE
//!   ones) in bf16 and as a `qwen3moe` GGUF with Q4_K experts;
//! - the tiny Qwen3.5 (`oxinfer::qwen::tiny::write`: three Gated DeltaNet layers, then an
//!   attention one), whose recurrent layers keep their states on the side that runs them;
//! - a tiny Gemma 4, dense and with routed experts beside the dense MLP (26B-A4B's layout),
//!   sliding and full attention layers on both sides;
//! - the tiny Nemotron-H (`oxinfer::nemotron::tiny`, blocks `ME*-M*`: Mamba-2, routed experts,
//!   attention, a dense MLP), a Mamba-2 block and an attention block on each side, each
//!   block's states and cache on the side that runs it.
//!
//! For each:
//!
//! - prompt passes (the device's prefill plan after the host's layers) and one-token steps give
//!   the CPU's greedy tokens, their logits within the rounding the whole model's plans have,
//!   and the prompt pass the same bits each time;
//! - a short pass, which the hybrid plans do not take, is the host's and continues the same
//!   conversation on the device;
//! - a verification pass of drafts and batched rows give each token its one-token step's bits
//!   (Qwen3.5: rounds of one token, the others' drafts being the host's; Nemotron-H, which
//!   verifies no drafts: batched rows);
//! - with the card full (`cuda::set_plan_room(false)`), a new session's passes fail on the
//!   device, whose layers then run on the host from the host layers' output: the CPU's tokens
//!   and logits, bit for bit (the CPU's with half caches where the device's KV copies are half,
//!   as the host's caches then are: `gpu::host_kv_half`).
//!
//! Skipped without a CUDA device. Its own test binary: it installs the process-wide backend.

#![cfg(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32"))))]

mod isolate;

use oxinfer::generate::TextLm;
use oxinfer::ggml::GgmlType;
use oxinfer::model::{Model, Quant};
use oxinfer::nemotron::NemotronModel;
use oxinfer::qwen::QwenModel;
use oxinfer::safetensors::ModelFiles;
use oxinfer::sampler::argmax;
use std::path::{Path, PathBuf};

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn prompt(n: usize, seed: u32, vocab: u32) -> Vec<u32> {
    (0..n as u32).map(|i| (i * 37 + seed * 11 + 5) % vocab).collect()
}

/// What the test asks of both families.
trait Hy: TextLm<Sess: Clone> {
    /// The logits of a verification pass of `toks`, when the device's plans took it.
    fn verify(&self, s: &mut Self::Sess, toks: &[u32]) -> Option<Vec<f32>>;
    fn device_layers(&self) -> Option<std::ops::Range<usize>>;
    fn vocab(&self) -> usize;
}

impl Hy for QwenModel<'_> {
    fn verify(&self, s: &mut Self::Sess, toks: &[u32]) -> Option<Vec<f32>> {
        self.gpu_verify_hidden(s, toks, false).map(|r| r.1)
    }
    fn device_layers(&self) -> Option<std::ops::Range<usize>> {
        QwenModel::device_layers(self)
    }
    fn vocab(&self) -> usize {
        self.cfg.vocab_size
    }
}

impl Hy for Model<'_> {
    fn verify(&self, s: &mut Self::Sess, toks: &[u32]) -> Option<Vec<f32>> {
        Some(self.verify_hidden(s, toks).1)
    }
    fn device_layers(&self) -> Option<std::ops::Range<usize>> {
        Model::device_layers(self)
    }
    fn vocab(&self) -> usize {
        self.cfg.vocab_size
    }
}

impl Hy for NemotronModel<'_> {
    fn verify(&self, _: &mut Self::Sess, _: &[u32]) -> Option<Vec<f32>> {
        None
    }
    fn device_layers(&self) -> Option<std::ops::Range<usize>> {
        NemotronModel::device_layers(self)
    }
    fn vocab(&self) -> usize {
        self.cfg.vocab_size
    }
}

fn leak(path: &Path) -> &'static ModelFiles {
    Box::leak(Box::new(ModelFiles::open(path, true).unwrap()))
}

fn load_qwen(path: &Path) -> QwenModel<'static> {
    let cfg = oxinfer::config::QwenConfig::load(path).unwrap();
    QwenModel::load(cfg, leak(path), Quant::Bf16).unwrap()
}

fn load_gemma(path: &Path) -> Model<'static> {
    let cfg = oxinfer::config::TextConfig::load(path).unwrap();
    Model::load(cfg, leak(path), Quant::Bf16).unwrap()
}

fn load_nemotron(path: &Path) -> NemotronModel<'static> {
    let cfg = oxinfer::nemotron::NemotronConfig::load(path).unwrap();
    NemotronModel::load(cfg, leak(path), Quant::Bf16).unwrap()
}

/// The tiny Nemotron-H at sizes the device's kernels take (heads of 64 for the attention and
/// Mamba-2, 128 wide, as `tests/gpu_nemotron_short.rs`), in bf16 as the release, its blocks
/// `ME*-M*`: with the last two on the device, a Mamba-2 block and an attention block there and
/// on the host.
fn tiny_nemotron(dir: &Path) -> PathBuf {
    let dir = dir.join("nemotron");
    std::fs::create_dir_all(&dir).unwrap();
    oxinfer::nemotron::tiny::write_engine_model(
        &dir,
        serde_json::json!({
            "torch_dtype": "bfloat16", "hybrid_override_pattern": "ME*-M*",
            "hidden_size": 128, "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 64,
            "mamba_num_heads": 4, "mamba_head_dim": 64, "n_groups": 2, "ssm_state_size": 64,
            "intermediate_size": 128, "moe_intermediate_size": 64, "moe_shared_expert_intermediate_size": 64,
        }),
    );
    dir
}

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

const GEMMA_VOCAB: usize = 512;

/// A tiny random Gemma 4 (no per-layer embeddings, no KV sharing): sliding layers with heads
/// of 256 and full ones with heads of 512 whose keys are the values; with `moe`, 8 routed GELU
/// experts beside each dense MLP, all of them routed (a top-k of random routers puts tokens on
/// near-ties that rounding flips).
fn tiny_gemma(dir: &Path, moe: bool) -> PathBuf {
    let dir = dir.join(if moe { "gemma-moe" } else { "gemma" });
    std::fs::create_dir_all(&dir).unwrap();
    const H: usize = 256;
    let (n_exp, mi) = (8usize, 128usize);
    let (heads, kv, hd, ghd, inter) = (2usize, 1usize, 256usize, 512usize, 256usize);
    let types = ["sliding_attention", "full_attention", "sliding_attention", "full_attention"];
    let mut cfg = serde_json::json!({
        "model_type": "gemma4_text", "hidden_size": H, "intermediate_size": inter, "num_hidden_layers": types.len(),
        "num_attention_heads": heads, "num_key_value_heads": kv, "num_global_key_value_heads": kv,
        "head_dim": hd, "global_head_dim": ghd, "attention_k_eq_v": true, "vocab_size": GEMMA_VOCAB,
        "hidden_size_per_layer_input": 0, "sliding_window": 24, "final_logit_softcapping": 30.0,
        "rms_norm_eps": 1e-6, "layer_types": types, "num_kv_shared_layers": 0,
    });
    if moe {
        let m = cfg.as_object_mut().unwrap();
        m.insert("enable_moe_block".into(), true.into());
        m.insert("num_experts".into(), n_exp.into());
        m.insert("top_k_experts".into(), n_exp.into());
        m.insert("moe_intermediate_size".into(), mi.into());
    }
    std::fs::write(dir.join("config.json"), serde_json::to_vec(&cfg).unwrap()).unwrap();
    let mut s = 7u64 + moe as u64;
    let mut rnd = |n: usize, scale: f32| -> Vec<f32> { (0..n).map(|_| lcg(&mut s) * scale).collect() };
    let mut t = vec![(
        "model.embed_tokens.weight".to_string(),
        vec![GEMMA_VOCAB, H],
        rnd(GEMMA_VOCAB * H, 0.2),
    )];
    let norm = |rnd: &mut dyn FnMut(usize, f32) -> Vec<f32>, name: String, n: usize| {
        let v = rnd(n, 0.4).iter().map(|v| 1.0 + v).collect();
        (name, vec![n], v)
    };
    t.push(norm(&mut rnd, "model.norm.weight".into(), H));
    for (l, ty) in types.iter().enumerate() {
        let p = format!("model.layers.{l}.");
        let d = if *ty == "sliding_attention" { hd } else { ghd };
        let s_in = (H as f32).powf(-0.5) * 2.0;
        t.push((format!("{p}self_attn.q_proj.weight"), vec![heads * d, H], rnd(heads * d * H, s_in)));
        t.push((format!("{p}self_attn.k_proj.weight"), vec![kv * d, H], rnd(kv * d * H, s_in)));
        if *ty == "sliding_attention" {
            t.push((format!("{p}self_attn.v_proj.weight"), vec![kv * d, H], rnd(kv * d * H, s_in)));
        }
        t.push((format!("{p}self_attn.o_proj.weight"), vec![H, heads * d], rnd(H * heads * d, 0.1)));
        // (Attention logits of a few units: random queries and keys of norm sqrt(d) would make
        // every softmax nearly one-hot, flipped by rounding.)
        let (name, shape, q_norm) = norm(&mut rnd, format!("{p}self_attn.q_norm.weight"), d);
        t.push((name, shape, q_norm.iter().map(|v| v * 0.1).collect()));
        t.push(norm(&mut rnd, format!("{p}self_attn.k_norm.weight"), d));
        let mut norms = vec![
            "input_layernorm",
            "post_attention_layernorm",
            "pre_feedforward_layernorm",
            "post_feedforward_layernorm",
        ];
        if moe {
            norms.extend([
                "post_feedforward_layernorm_1",
                "pre_feedforward_layernorm_2",
                "post_feedforward_layernorm_2",
            ]);
        }
        for n in norms {
            t.push(norm(&mut rnd, format!("{p}{n}.weight"), H));
        }
        t.push((format!("{p}mlp.gate_proj.weight"), vec![inter, H], rnd(inter * H, s_in)));
        t.push((format!("{p}mlp.up_proj.weight"), vec![inter, H], rnd(inter * H, s_in)));
        t.push((format!("{p}mlp.down_proj.weight"), vec![H, inter], rnd(H * inter, 0.1)));
        if moe {
            t.push((format!("{p}router.proj.weight"), vec![n_exp, H], rnd(n_exp * H, 4.0)));
            t.push(norm(&mut rnd, format!("{p}router.scale"), H));
            t.push(norm(&mut rnd, format!("{p}router.per_expert_scale"), n_exp));
            t.push((
                format!("{p}experts.gate_up_proj"),
                vec![n_exp, 2 * mi, H],
                rnd(n_exp * 2 * mi * H, s_in),
            ));
            t.push((format!("{p}experts.down_proj"), vec![n_exp, H, mi], rnd(n_exp * H * mi, 0.1)));
        }
    }
    write_safetensors(&dir.join("model.safetensors"), &t);
    dir
}

/// A prompt pass then `n` one-token steps: the greedy tokens and the logits of each.
fn greedy<M: Hy>(m: &M, p: &[u32], n: usize) -> (Vec<u32>, Vec<Vec<f32>>) {
    let mut s = m.new_session();
    let mut l = m.forward(&mut s, p);
    let (mut toks, mut all) = (Vec::new(), Vec::new());
    for _ in 0..n {
        let t = argmax(&l);
        toks.push(t);
        all.push(l);
        l = m.forward(&mut s, &[t]);
    }
    (toks, all)
}

fn close(name: &str, what: &str, got: &[f32], want: &[f32], tol: f32) {
    let scale = want.iter().fold(1f32, |a, b| a.max(b.abs()));
    let d = got.iter().zip(want).fold(0f32, |a, (x, y)| a.max((x - y).abs()));
    assert!(d <= tol * scale, "{name} {what}: max diff {d} (logits up to {scale})");
}

/// What the host alone gives for the checks of [`check`]: the greedy run, and a short pass
/// with the step after it.
struct Host {
    greedy: (Vec<u32>, Vec<Vec<f32>>),
    short: (Vec<f32>, Vec<f32>),
}

fn host<M: Hy>(m: &M, p: &[u32]) -> Host {
    let mut s = m.new_session();
    m.forward(&mut s, p);
    let a = m.forward(&mut s, &p[..5]);
    let b = m.forward(&mut s, &[argmax(&a)]);
    Host {
        greedy: greedy(m, p, 16),
        short: (a, b),
    }
}

/// `k`: the drafts a verification pass takes (one token for models with recurrent layers, none
/// for a model that verifies none).
fn check<M: Hy>(name: &str, m: &M, p: &[u32], host: &Host, tol: f32, k: usize) {
    let (want_toks, want) = &host.greedy;
    let (toks, got) = greedy(m, p, 16);
    let nl = m.n_layers();
    assert_eq!(m.device_layers(), Some(nl - 2..nl), "{name}: the device's layers");
    assert_eq!(&toks, want_toks, "{name}: greedy tokens");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        close(name, &format!("step {i}"), g, w, tol);
    }
    // (The device's kernels round otherwise than the CPU's: passes that all fell back to the
    // host would give the CPU's bits.)
    assert!(
        got.iter().zip(want).any(|(g, w)| bits(g) != bits(w)),
        "{name}: every pass has the CPU's bits: none ran on the device"
    );
    // With the card full, a new session's passes fail on the device (no room for its copies):
    // its layers on the host, from the host layers' output, as the CPU computes them.
    oxinfer::cuda::set_plan_room(false);
    let (ftoks, fgot) = greedy(m, p, 4);
    oxinfer::cuda::set_plan_room(true);
    assert_eq!(&ftoks[..], &want_toks[..4], "{name}: greedy tokens, the device failing");
    for (i, (g, w)) in fgot.iter().zip(want).enumerate() {
        assert_eq!(bits(g), bits(w), "{name}: step {i}, the device failing");
    }
    let again = m.forward(&mut m.new_session(), p);
    assert_eq!(bits(&again), bits(&got[0]), "{name}: the prompt pass again");
    // Verification of drafts: the host's layers as columns of the CPU's decode kernels, the
    // device's as rows of its multi-token plan, each token its step's bits.
    if k > 0 {
        let mut sv = m.new_session();
        m.forward(&mut sv, p);
        let mut ss = sv.clone();
        let lv = m.verify(&mut sv, &toks[..k]).expect("a hybrid verification pass");
        let v = m.vocab();
        for j in 0..k {
            let l = m.forward(&mut ss, &[toks[j]]);
            assert_eq!(bits(&lv[j * v..(j + 1) * v]), bits(&l), "{name}: verified token {j}");
        }
    }
    // A short pass (the host's) and a step after it (the device's again).
    let mut s = m.new_session();
    m.forward(&mut s, p);
    let a = m.forward(&mut s, &p[..5]);
    close(name, "short pass", &a, &host.short.0, tol);
    let b = m.forward(&mut s, &[argmax(&a)]);
    close(name, "step after the short pass", &b, &host.short.1, tol);
    assert_eq!(m.session_len(&s), p.len() + 6, "{name}: session length");
    // Batched rows against one-token steps.
    let lens = [3usize, 9, 33, 40, 66];
    let mut alone = Vec::new();
    let mut next = Vec::new();
    let vocab = p.iter().max().copied().unwrap_or(0) + 1;
    for (i, &n) in lens.iter().enumerate() {
        let mut s = m.new_session();
        next.push(argmax(&m.forward(&mut s, &prompt(n, i as u32 + 7, vocab))));
        alone.push(s);
    }
    let mut rows = alone.clone();
    for step in 0..8usize {
        let live: Vec<usize> = (0..lens.len()).filter(|j| step < 2 || (step * 5 + j * 3) % 7 < 4).collect();
        let ts: Vec<u32> = live.iter().map(|&j| next[j]).collect();
        let want: Vec<Vec<f32>> = live.iter().map(|&j| m.forward(&mut alone[j], &[next[j]])).collect();
        let mut refs: Vec<_> = rows
            .iter_mut()
            .enumerate()
            .filter(|(j, _)| live.contains(j))
            .map(|(_, s)| s)
            .collect();
        let got = m.forward_batch(&mut refs, &ts);
        for (k, &j) in live.iter().enumerate() {
            assert_eq!(bits(&got[k]), bits(&want[k]), "{name} step {step}, session {j}: rows");
            next[j] = argmax(&want[k]);
        }
    }
}

#[test]
fn hybrid_layers_on_host_and_device() {
    // SAFETY: first thing in the process's only test, before any other thread reads it.
    unsafe { std::env::set_var("OXINFER_GPU_SPLIT", "2") };
    let dir = oxinfer::testdir::path("cuda-hybrid");
    let qv = oxinfer::qwen::tiny::SPECIAL_BASE;
    // Qwen3 MoE, bf16 and GGUF.
    oxinfer::qwen::tiny::write_qwen3_moe(&dir).unwrap();
    let gguf = dir.join("tiny-qwen3moe-q4k.gguf");
    oxinfer::qwen::tiny::write_qwen3_moe_gguf(&dir, &gguf, &|name, _| {
        if name.contains("_exps") && !name.contains("down") {
            Some(GgmlType::Q4_K)
        } else if name.starts_with("blk.") && !name.contains("norm") && !name.contains("gate_inp") {
            Some(GgmlType::Q8_0)
        } else {
            None
        }
    })
    .unwrap();
    let q35 = dir.join("qwen35");
    oxinfer::qwen::tiny::write(&q35, false, false).unwrap();
    let qwens = [
        ("qwen3moe bf16", dir.clone(), 2e-2, 5),
        ("qwen3moe gguf q4_k", gguf, 0.15, 5),
        ("qwen3.5", q35, 2e-2, 1),
    ];
    let gemmas = [
        ("gemma4", tiny_gemma(&dir, false), 2e-2, 5),
        ("gemma4 moe", tiny_gemma(&dir, true), 2e-2, 5),
    ];
    // (Past the prompt plan's 32 tokens: the device's prefill plan takes it.)
    let pq = prompt(45, 3, qv);
    let pg = prompt(45, 3, GEMMA_VOCAB as u32);
    // (The host's caches as the device's copies will be: half unless `OXINFER_GPU_KV=f32`.)
    let half = std::env::var("OXINFER_GPU_KV").map_or(true, |v| v != "f32");
    let host_q: Vec<Host> = qwens
        .iter()
        .map(|(_, path, ..)| {
            let mut m = load_qwen(path);
            m.set_kv_half(half).unwrap();
            host(&m, &pq)
        })
        .collect();
    let host_g: Vec<Host> = gemmas
        .iter()
        .map(|(_, path, ..)| {
            let mut m = load_gemma(path);
            m.set_kv_half(half).unwrap();
            host(&m, &pg)
        })
        .collect();
    let nemo = tiny_nemotron(&dir);
    let host_n = {
        let mut m = load_nemotron(&nemo);
        m.kv_half = Some(half);
        host(&m, &pq)
    };
    let plat = oxinfer::platform::detect();
    let Ok(Some(be)) = oxinfer::gpu::init(&plat, oxinfer::platform::DevicePref::Auto) else {
        eprintln!("[no GPU backend: skipped]");
        return;
    };
    if !be.name().starts_with("cuda") {
        eprintln!("[not a CUDA device: skipped]");
        return;
    }
    assert_eq!(oxinfer::gpu::host_kv_half(), half, "the host's caches as the device's copies");
    for ((name, path, tol, k), want) in qwens.iter().zip(&host_q) {
        check(name, &load_qwen(path), &pq, want, *tol, *k);
    }
    for ((name, path, tol, k), want) in gemmas.iter().zip(&host_g) {
        check(name, &load_gemma(path), &pg, want, *tol, *k);
    }
    check("nemotron-h", &load_nemotron(&nemo), &pq, &host_n, 2e-2, 0);
    std::fs::remove_dir_all(&dir).ok();
}
