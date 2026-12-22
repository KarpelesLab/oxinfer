//! A model too large for the card on CUDA (`QwenModel`'s hybrid plans): its first layers on the
//! host's CPU kernels, the others and the head on the device, each pass crossing once. The tiny
//! Qwen3 MoE (`oxinfer::qwen::tiny::write_qwen3_moe`: a dense layer among its MoE ones) in bf16
//! and as a `qwen3moe` GGUF with Q4_K experts, split by `OXINFER_GPU_SPLIT=2` (the last two
//! layers on the device, as a card with room for two of them would take):
//!
//! - prompt passes (the device's prefill plan after the host's layers) and one-token steps give
//!   the CPU's greedy tokens, their logits within the rounding the whole model's plans have
//!   (`tests/gpu_qwen3_moe.rs`), and the prompt pass the same bits each time;
//! - a short pass, which the hybrid plans do not take, is the host's and continues the same
//!   conversation on the device;
//! - a verification pass of drafts (`gpu_verify_hidden`) and batched rows (`forward_batch`)
//!   give each token its one-token step's bits.
//!
//! Skipped without a CUDA device. Its own test binary: it installs the process-wide backend.

#![cfg(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32"))))]

mod isolate;

use oxinfer::generate::TextLm;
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

fn models(dir: &Path) -> Vec<(&'static str, PathBuf)> {
    oxinfer::qwen::tiny::write_qwen3_moe(dir).unwrap();
    let gguf = dir.join("tiny-qwen3moe-q4k.gguf");
    oxinfer::qwen::tiny::write_qwen3_moe_gguf(dir, &gguf, &|name, _| {
        if name.contains("_exps") && !name.contains("down") {
            Some(GgmlType::Q4_K)
        } else if name.starts_with("blk.") && !name.contains("norm") && !name.contains("gate_inp") {
            Some(GgmlType::Q8_0)
        } else {
            None
        }
    })
    .unwrap();
    vec![("bf16", dir.to_path_buf()), ("gguf q4_k", gguf)]
}

fn load(path: &Path) -> QwenModel<'static> {
    let files: &'static ModelFiles = Box::leak(Box::new(ModelFiles::open(path, true).unwrap()));
    let cfg = oxinfer::config::QwenConfig::load(path).unwrap();
    QwenModel::load(cfg, files, Quant::Bf16).unwrap()
}

/// A prompt pass then `n` one-token steps: the greedy tokens and the logits of each.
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

fn close(name: &str, what: &str, got: &[f32], want: &[f32], tol: f32) {
    let scale = want.iter().fold(1f32, |a, b| a.max(b.abs()));
    let d = got.iter().zip(want).fold(0f32, |a, (x, y)| a.max((x - y).abs()));
    assert!(d <= tol * scale, "{name} {what}: max diff {d} (logits up to {scale})");
}

#[test]
fn hybrid_layers_on_host_and_device() {
    // SAFETY: first thing in the process's only test, before any other thread reads it.
    unsafe { std::env::set_var("OXINFER_GPU_SPLIT", "2") };
    let dir = oxinfer::testdir::path("cuda-hybrid");
    let forms = models(&dir);
    // (Past the prompt plan's 32 tokens: the device's prefill plan takes it.)
    let p = prompt(45, 3);
    let host: Vec<_> = forms.iter().map(|(_, path)| greedy(&load(path), &p, 16)).collect();
    let short: Vec<_> = forms
        .iter()
        .map(|(_, path)| {
            let m = load(path);
            let mut s = m.new_session();
            m.forward(&mut s, &p);
            let a = m.forward(&mut s, &p[..5]);
            let b = m.forward(&mut s, &[argmax(&a)]);
            (a, b)
        })
        .collect();
    let plat = oxinfer::platform::detect();
    let Ok(Some(be)) = oxinfer::gpu::init(&plat, oxinfer::platform::DevicePref::Auto) else {
        eprintln!("[no GPU backend: skipped]");
        return;
    };
    if !be.name().starts_with("cuda") {
        eprintln!("[not a CUDA device: skipped]");
        return;
    }
    for (((name, path), (want_toks, want)), (sa, sb)) in forms.iter().zip(&host).zip(&short) {
        let m = load(path);
        let tol = if *name == "bf16" { 2e-2 } else { 0.15 };
        let (toks, got) = greedy(&m, &p, 16);
        let nl = m.cfg.num_hidden_layers;
        assert_eq!(m.device_layers(), Some(nl - 2..nl), "{name}: the device's layers");
        assert_eq!(&toks, want_toks, "{name}: greedy tokens");
        for (i, (g, w)) in got.iter().zip(want).enumerate() {
            close(name, &format!("step {i}"), g, w, tol);
        }
        let again = m.forward(&mut m.new_session(), &p);
        assert_eq!(bits(&again), bits(&got[0]), "{name}: the prompt pass again");
        // Verification of drafts (prompt lookup's): the host's layers as columns of the CPU's
        // decode kernels, the device's as rows of its multi-token plan, each token its step's
        // bits.
        let mut sv = m.new_session();
        m.forward(&mut sv, &p);
        let mut ss = sv.clone();
        let (_, lv) = m.gpu_verify_hidden(&mut sv, &toks[..5], false).expect("a hybrid verification pass");
        let v = m.cfg.vocab_size;
        for j in 0..5 {
            let l = m.forward(&mut ss, &[toks[j]]);
            assert_eq!(bits(&lv[j * v..(j + 1) * v]), bits(&l), "{name}: verified token {j}");
        }
        // A short pass (the host's) and a step after it (the device's again).
        let mut s = m.new_session();
        m.forward(&mut s, &p);
        let a = m.forward(&mut s, &p[..5]);
        close(name, "short pass", &a, sa, tol);
        let b = m.forward(&mut s, &[argmax(&a)]);
        close(name, "step after the short pass", &b, sb, tol);
        assert_eq!(m.session_len(&s), p.len() + 6, "{name}: session length");
        // Batched rows against one-token steps.
        let lens = [3usize, 9, 33, 40, 66];
        let mut alone = Vec::new();
        let mut next = Vec::new();
        for (i, &n) in lens.iter().enumerate() {
            let mut s = m.new_session();
            next.push(argmax(&m.forward(&mut s, &prompt(n, i as u32 + 7))));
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
    std::fs::remove_dir_all(&dir).ok();
}
