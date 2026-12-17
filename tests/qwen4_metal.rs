//! Qwen4 (Qwen4-Exp's graph) on the GPU decode plan, on the tiny random checkpoint in the
//! release's layout (`oxinfer::qwen::tiny::write_qwen4`): a prompt past the QSA budget (so that
//! decoding attends sparsely, the indexer selecting on the device) and across an EOS, then greedy
//! one-token steps, against the same model on the CPU; a multi-token GPU pass (MTP's
//! verification) against the CPU's logits of the same tokens; MTP speculative decoding on the GPU
//! against plain greedy decoding there. The same with a loop adapter (`oxinfer::qwen4_loop`,
//! `qwen::tiny::write_qwen4_loop`: six layers, three of them run three times, LoopCD-Hidden on).
//!
//! Its own test binary: it installs the process-wide GPU backend.

#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

mod isolate;

use oxinfer::config::QwenConfig;
use oxinfer::model::Quant;
use oxinfer::qwen::QwenModel;
use oxinfer::qwen_mtp::{MtpDecoder, MtpOptions};
use oxinfer::safetensors::ModelFiles;
use oxinfer::sampler::{Sampler, argmax};

fn toks(n: usize, seed: u32) -> Vec<u32> {
    (0..n as u32)
        .map(|i| (i * 37 + seed * 11 + 5) % oxinfer::qwen::tiny::SPECIAL_BASE)
        .collect()
}

/// Max |a - b| over the larger of the two rows' largest magnitude.
fn rel(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    let scale = b.iter().fold(0f32, |m, v| m.max(v.abs()));
    a.iter().zip(b).fold(0f32, |m, (x, y)| m.max((x - y).abs())) / scale
}

#[test]
fn qwen4_tiny_gpu_matches_cpu() {
    let plat = oxinfer::platform::detect();
    let Ok(Some(_)) = oxinfer::gpu::init(&plat, oxinfer::platform::DevicePref::Auto) else {
        eprintln!("[no GPU backend: skipped]");
        return;
    };
    let dir = std::env::temp_dir().join(format!("oxinfer-q4-metal-{}", std::process::id()));
    oxinfer::qwen::tiny::write_qwen4(&dir, false).unwrap();
    check(&dir, None, "base");
    std::fs::remove_dir_all(&dir).ok();
    // Looped: Gated DeltaNet, Gated DeltaNet, QSA, Gated DeltaNet, QSA, Gated DeltaNet; layers 2
    // to 4 three times, mixers before 2 and 4.
    let dir = std::env::temp_dir().join(format!("oxinfer-q4-metal-loop-{}", std::process::id()));
    let (g, a) = ("linear_attention", "full_attention");
    oxinfer::qwen::tiny::write_qwen4_layers(&dir, false, &[g, g, a, g, a, g]).unwrap();
    let ck = dir.join("loop").join(oxinfer::qwen4_loop::CKPT);
    oxinfer::qwen::tiny::write_qwen4_loop(&ck, (2, 5), &[2, 4], 0.15).unwrap();
    check(&dir, Some(&ck), "looped");
    std::fs::remove_dir_all(&dir).ok();
}

fn check(dir: &std::path::Path, ck: Option<&std::path::Path>, what: &str) {
    let files: &'static ModelFiles = Box::leak(Box::new(ModelFiles::open(dir, true).unwrap()));
    let load = || -> &'static QwenModel<'static> {
        let mut m = QwenModel::load(QwenConfig::load(dir).unwrap(), files, Quant::Bf16).unwrap();
        if let Some(ck) = ck {
            m.attach_loop(ck, &Default::default()).unwrap();
        }
        Box::leak(Box::new(m))
    };
    // The CPU's reference: a model that only ever runs without the backend (a model's GPU decode
    // plan is built at its first step and kept).
    let (m, mc) = (load(), oxinfer::gpu::on_cpu(load));
    let mut a = toks(40, 7);
    a[9] = oxinfer::qwen::tiny::SPECIAL_BASE;
    let n = 24;
    // Greedy steps, on the device and on the CPU (each from its own argmax; the tokens must agree).
    let greedy = |m: &'static QwenModel<'static>| -> (Vec<u32>, Vec<Vec<f32>>) {
        let mut s = m.new_session();
        let mut l = m.forward(&mut s, &a);
        let (mut out, mut rows) = (Vec::new(), Vec::new());
        for _ in 0..n {
            let t = argmax(&l);
            out.push(t);
            rows.push(l);
            l = m.forward(&mut s, &[t]);
        }
        (out, rows)
    };
    let (gt, gl) = greedy(m);
    let (ct, cl) = oxinfer::gpu::on_cpu(|| greedy(mc));
    let worst = gl.iter().zip(&cl).map(|(g, c)| rel(g, c)).fold(0f32, f32::max);
    eprintln!("[Qwen4 tiny, {what}: GPU against CPU over the prompt and {n} steps: {worst:.1e} of the logits' scale]");
    assert_eq!(gt, ct, "{what}");
    assert!(
        worst > 0.0,
        "{what}: the GPU's logits are the CPU's bit for bit: did the device run?"
    );
    assert!(worst < 1e-3, "{what}: {worst}");

    // A multi-token GPU pass (as MTP verifies drafts) gives the CPU's logits of the same tokens.
    let block = &ct[..4];
    let mut s = m.new_session();
    m.forward(&mut s, &a);
    let (_, pass) = m.gpu_verify_hidden(&mut s, block, false).expect("Qwen4's multi-token GPU pass");
    let want: Vec<f32> = oxinfer::gpu::on_cpu(|| {
        let mut s = mc.new_session();
        mc.forward(&mut s, &a);
        block.iter().flat_map(|&t| mc.forward(&mut s, &[t])).collect()
    });
    let r = rel(&pass, &want);
    eprintln!("[Qwen4 tiny, {what}: a 4-token GPU pass against the CPU: {r:.1e}]");
    assert!(r < 1e-3, "{what}: {r}");

    // MTP speculative decoding on the device: the plain greedy tokens.
    let mtp = Box::leak(Box::new(m.load_mtp(files).unwrap()));
    let mut opts = MtpOptions::default();
    opts.draft_tokens = 3;
    let mut d = MtpDecoder::new(m, mtp, opts);
    let l = d.prefill(&a, 512);
    let mut g = Sampler::new(0.0, 0, 1.0, 1);
    let mut out = vec![argmax(&l)];
    d.push(out[0]);
    while out.len() < gt.len() {
        out.extend(d.step(&mut g, gt.len() - out.len()));
    }
    assert_eq!(out, gt, "{what}: MTP");
}
