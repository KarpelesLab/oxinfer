//! Qwen3 MoE (`qwen3_moe`: Qwen3's attention, softmax-routed experts without a shared expert)
//! decoding on the GPU (CUDA or Metal), on the tiny random checkpoint
//! (`oxinfer::qwen::tiny::write_qwen3_moe`, a dense middle layer; also with `norm_topk_prob`
//! false, the top k's weights not renormalized) in bf16, and as a `qwen3moe`
//! GGUF with Q4_K experts (their down projections Q8_0) and Q8_0 attention
//! (`write_qwen3_moe_gguf`):
//!
//! - the device's decode plan takes the model, and its prompt pass and one-token steps give the
//!   CPU's greedy tokens, their logits within float rounding of the CPU's (bf16; the GGUF within
//!   the CPU decode kernels' int8 rounding of the activations), and the prompt pass the same
//!   bits each time;
//! - batched rows (`forward_batch`, the server's concurrent requests) of sessions at different
//!   positions give each session's own one-token steps bit for bit, and the device ran them as
//!   rows of one step;
//! - a greedy chain on the device (`TextLm::decode_greedy`) gives the host steps' tokens, and the
//!   step after it their logits bit for bit (where the backend chains: a stop in the middle too).
//!
//! Skipped without a GPU. Its own test binary: it installs the process-wide GPU backend.

#![cfg(any(
    all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32"))),
    all(target_os = "macos", target_arch = "aarch64")
))]

mod isolate;

use oxinfer::generate::{Chain, TextLm};
use oxinfer::ggml::GgmlType;
use oxinfer::model::Quant;
use oxinfer::qwen::QwenModel;
use oxinfer::safetensors::ModelFiles;
use oxinfer::sampler::argmax;
use std::path::{Path, PathBuf};

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn prompt(n: usize, seed: u32) -> Vec<u32> {
    (0..n as u32)
        .map(|i| (i * 37 + seed * 11 + 5) % oxinfer::qwen::tiny::SPECIAL_BASE)
        .collect()
}

/// The two forms of the tiny model, its top k renormalized (the releases) and not
/// (`norm_topk_prob` false): (name, the path the loader opens).
fn models(dir: &Path) -> Vec<(&'static str, PathBuf)> {
    let mut v = Vec::new();
    for (norm, names) in [
        (true, ["bf16", "gguf q4_k"]),
        (false, ["bf16 unnormalized", "gguf q4_k unnormalized"]),
    ] {
        let d = dir.join(if norm { "renorm" } else { "all" });
        let gguf = form(&d, norm);
        v.push((names[0], d));
        v.push((names[1], gguf));
    }
    v
}

/// Writes the tiny model into `dir` and its GGUF form, whose path it returns.
fn form(dir: &Path, norm: bool) -> PathBuf {
    oxinfer::qwen::tiny::write_qwen3_moe_routed(dir, norm).unwrap();
    let gguf = dir.join("tiny-qwen3moe-q4k.gguf");
    oxinfer::qwen::tiny::write_qwen3_moe_gguf(dir, &gguf, &|name, _| {
        // (The experts' down rows are 128 long: not whole Q4_K blocks.)
        if name.contains("_exps") && !name.contains("down") {
            Some(GgmlType::Q4_K)
        } else if name.starts_with("blk.") && !name.contains("norm") && !name.contains("gate_inp") {
            Some(GgmlType::Q8_0)
        } else {
            None
        }
    })
    .unwrap();
    gguf
}

fn load(path: &Path) -> (&'static ModelFiles, QwenModel<'static>) {
    let files: &'static ModelFiles = Box::leak(Box::new(ModelFiles::open(path, true).unwrap()));
    let cfg = oxinfer::config::QwenConfig::load(path).unwrap();
    (files, QwenModel::load(cfg, files, Quant::Bf16).unwrap())
}

/// The greedy tokens of a prompt pass then `n` one-token steps, and the logits of each.
fn greedy(m: &QwenModel, p: &[u32], n: usize) -> (Vec<u32>, Vec<Vec<f32>>) {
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

#[test]
fn qwen3_moe_on_the_device() {
    let dir = oxinfer::testdir::path("gpu-qwen3-moe");
    let forms = models(&dir);
    let p = prompt(29, 3);
    // The CPU's, before the backend is installed.
    let host: Vec<_> = forms
        .iter()
        .map(|(_, path)| {
            let (_, mut m) = load(path);
            // (With q8 device copies, `gpu_kv=q8`, q8 host caches here too: the same rounded
            // keys and values, as the device's half copies' are within the f32 caches' reach.)
            if oxinfer::gpu::kv_q8_enabled() {
                m.set_kv_cache(oxinfer::inkling::KvCache::Q8).unwrap();
            }
            greedy(&m, &p, 16)
        })
        .collect();
    let plat = oxinfer::platform::detect();
    let Ok(Some(_)) = oxinfer::gpu::init(&plat, oxinfer::platform::DevicePref::Auto) else {
        eprintln!("[no GPU backend: skipped]");
        return;
    };
    for ((name, path), (want_toks, want)) in forms.iter().zip(&host) {
        let (_, m) = load(path);
        assert!(m.gpu_decode_available(), "{name}: no decode plan on the device");
        // Against the CPU. (Whose decode kernels round the activations of K-quant products to
        // int8, which Metal's do not: a few percent of the logits on this random model.)
        // (q8 copies, `gpu_kv=q8`: a key computed in another order may round to another code,
        // a step of 1/254 of its block's largest; on this random model's near ties the greedy
        // tokens then part, so the prompt pass's logits alone are compared.)
        let q8 = oxinfer::gpu::kv_q8_enabled();
        let (toks, got) = greedy(&m, &p, 16);
        if !q8 {
            assert_eq!(&toks, want_toks, "{name}: greedy tokens");
        }
        let tol = if name.starts_with("bf16") { 2e-2 } else { 0.15 };
        for (i, (g, w)) in got.iter().zip(want).enumerate().take(if q8 { 1 } else { usize::MAX }) {
            let scale = w.iter().fold(1f32, |a, b| a.max(b.abs()));
            let d = g.iter().zip(w).fold(0f32, |a, (x, y)| a.max((x - y).abs()));
            assert!(d <= tol * scale, "{name} step {i}: max diff {d} (logits up to {scale})");
        }
        // The prompt pass (the device's prefill plan) gives the same bits each time.
        let again = m.forward(&mut m.new_session(), &p);
        assert_eq!(bits(&again), bits(&got[0]), "{name}: the prompt pass again");
        // Batched rows against one-token steps.
        let lens = [3usize, 9, 17, 40, 66];
        let mut alone = Vec::new();
        let mut next = Vec::new();
        for (i, &n) in lens.iter().enumerate() {
            let mut s = m.new_session();
            next.push(argmax(&m.forward(&mut s, &prompt(n, i as u32 + 7))));
            alone.push(s);
        }
        let mut rows = alone.clone();
        let before = QwenModel::gpu_row_steps();
        for step in 0..12usize {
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
        assert!(
            QwenModel::gpu_row_steps() > before,
            "{name}: no batched step ran as rows on the device"
        );
        // Greedy chains against host steps.
        let mut base = m.new_session();
        let first = argmax(&m.forward(&mut base, &p));
        let mut hs = base.clone();
        let (mut toks, mut after) = (vec![first], Vec::new());
        for i in 0..=24 {
            let l = m.forward(&mut hs, &[toks[i]]);
            toks.push(argmax(&l));
            after.push(l);
        }
        for stop in [None, Some(7), Some(1)] {
            let mut sess = base.clone();
            let mut got = Vec::new();
            let mut on = |t: u32| {
                got.push(t);
                if Some(got.len()) == stop { Chain::Stop } else { Chain::Go }
            };
            let Some(kept) = TextLm::decode_greedy(&m, &mut sess, first, 24, &mut on) else {
                eprintln!("[{name}: no chain on this device]");
                break;
            };
            assert_eq!(got.len(), kept, "{name} {stop:?}: tokens given");
            assert_eq!(got[..], toks[1..=kept], "{name} {stop:?}: chained tokens");
            assert_eq!(m.session_len(&sess), p.len() + kept, "{name} {stop:?}: session length");
            let l = m.forward(&mut sess, &[got[kept - 1]]);
            assert_eq!(bits(&l), bits(&after[kept]), "{name} {stop:?}: logits after {kept} passes");
        }
    }
    std::fs::remove_dir_all(&dir).ok();
}
