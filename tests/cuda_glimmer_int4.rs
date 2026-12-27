//! Muse Glimmer's INT4 layout (affine Q4: codes with an offset per group) on CUDA, on its tiny
//! checkpoint (`oxinfer::glimmer::tiny::write_tiny_int4`): a prompt of 96 tokens in one pass
//! runs on the device's prefill plan, whose GEMMs take the codes as plain Q4's and then add the
//! offsets' part (`COp::QaFix`), and its logits are the CPU's within the fast plan's rounding
//! (f16 GEMM operands); so are a prompt in passes of 40 and the steps after it. Decode steps
//! alone (a sequence fed a token at a time, f32 caches on both sides) take the codes on int8
//! rows of x and the offsets on x's sums (`COp::Mq4a`), as the CPU's decode kernels do (two
//! planes of x for this dense model, the CPU's): their logits are the CPU's within 1e-3 of the
//! largest (RTX 5080: 1.9e-3 of 3.7; the f32 matvec gave 1.5e-3, one plane 0.44).
//!
//! Skipped without an NVIDIA GPU. Its own test binary: it installs the process-wide GPU
//! backend.

#![cfg(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32"))))]

mod isolate;

use oxinfer::generate::TextLm;
use oxinfer::glimmer::tiny;
use oxinfer::model::{Model, Quant};
use oxinfer::safetensors::ModelFiles;
use serde_json::json;

#[test]
fn glimmer_int4_prompt_on_the_device_plan() {
    let pref = oxinfer::platform::DevicePref::Gpu(oxinfer::platform::GpuKind::Cuda);
    let Ok(Some(_)) = oxinfer::gpu::init(&oxinfer::platform::detect(), pref) else {
        eprintln!("no CUDA device: skipped");
        return;
    };
    let dir = oxinfer::testdir::path("cuda-glimmer-int4");
    let config = tiny::tiny_config(tiny::TINY_VOCAB, json!({}));
    // (Groups of 32: two and more a row of the tiny model's matrices.)
    tiny::write_tiny_int4(&dir, &config, 32, 32).unwrap();
    let files = ModelFiles::open(&dir, true).unwrap();
    let m = Model::load(oxinfer::config::TextConfig::load(&dir).unwrap(), &files, Quant::Bf16).unwrap();
    let (h, v) = (m.cfg.hidden_size, m.cfg.vocab_size);
    let ids: Vec<u32> = (0..104u32).map(|i| (i * 37 + 5) % 250).collect();
    let pass = |chunk: usize| {
        let mut s = m.new_session();
        let mut out = Vec::new();
        for c in ids[..96].chunks(chunk) {
            let hs = TextLm::forward_hidden_mm(&m, &mut s, c, &[]);
            out.extend(TextLm::logits(&m, &hs, hs.len() / h));
        }
        for &t in &ids[96..] {
            out.extend(TextLm::forward(&m, &mut s, &[t]));
        }
        out
    };
    // Steps alone, on f32 caches (the CPU's take the device's precision).
    oxinfer::gpu::set_kv_half(Some(false));
    let mut ms = Model::load(oxinfer::config::TextConfig::load(&dir).unwrap(), &files, Quant::Bf16).unwrap();
    let half = ms.kv_half();
    ms.set_kv_half(half).unwrap();
    let steps = || {
        let mut s = ms.new_session();
        ids[..48]
            .iter()
            .flat_map(|&t| TextLm::forward(&ms, &mut s, &[t]))
            .collect::<Vec<f32>>()
    };
    let cpu = oxinfer::gpu::on_cpu(steps);
    let before = oxinfer::gpu::device_passes();
    let dev = steps();
    let ran = oxinfer::gpu::device_passes().zip(before).map(|(a, b)| a - b);
    let scale = cpu.iter().fold(0f32, |a, b| a.max(b.abs()));
    let worst = dev.iter().zip(&cpu).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    eprintln!("int4, 48 steps: logits within {worst:.2e} of the CPU's (up to {scale:.1}), {ran:?} plan passes");
    assert!(worst <= 1e-3 * scale, "steps: logits differ by {worst} (up to {scale})");
    if let Some(n) = ran {
        assert!(n >= 48, "the steps did not run as plans on the device ({n} passes)");
    }
    oxinfer::gpu::set_kv_half(None);
    drop(ms);
    for chunk in [96usize, 40] {
        let cpu = oxinfer::gpu::on_cpu(|| pass(chunk));
        let before = oxinfer::gpu::device_passes();
        let dev = pass(chunk);
        let ran = oxinfer::gpu::device_passes().zip(before).map(|(a, b)| a - b);
        assert_eq!(dev.len(), cpu.len());
        let scale = cpu.iter().fold(0f32, |a, b| a.max(b.abs()));
        let worst = dev.iter().zip(&cpu).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        let top = |x: &[f32]| -> Vec<u32> { x.chunks(v).map(oxinfer::sampler::argmax).collect() };
        let same = top(&dev).iter().zip(top(&cpu)).filter(|(a, b)| *a == b).count();
        eprintln!(
            "int4, passes of {chunk}: logits within {worst:.2e} of the CPU's (up to {scale:.1}), {same}/{} best tokens, {ran:?} plan passes",
            dev.len() / v
        );
        assert!(worst <= 3e-2 * scale, "passes of {chunk}: logits differ by {worst} (up to {scale})");
        if let Some(n) = ran {
            // (The prompt's passes and the 8 steps.)
            assert!(
                n > 8,
                "passes of {chunk}: the prompt did not run as a plan on the device ({n} passes)"
            );
        }
    }
}
