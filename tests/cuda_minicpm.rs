//! MiniCPM5 MoE decoding on CUDA, on a tiny random checkpoint (`oxinfer::minicpm::tiny`): the
//! decode plan (gated attention, sigmoid routing with the selection bias, the ungated shared
//! expert, the dense first layer) and the prefill plan run on the device, and their logits match
//! the definition computed in f64. Skipped without an NVIDIA GPU.
//!
//! Its own test binary: it installs the process-wide GPU backend.

#![cfg(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32"))))]

mod isolate;

use oxinfer::minicpm::tiny;
use oxinfer::model::Quant;
use oxinfer::qwen::QwenModel;
use oxinfer::safetensors::ModelFiles;

#[test]
fn minicpm5_decodes_on_the_device() {
    let plat = oxinfer::platform::detect();
    let pref = oxinfer::platform::DevicePref::Gpu(oxinfer::platform::GpuKind::Cuda);
    let Ok(Some(_)) = oxinfer::gpu::init(&plat, pref) else {
        eprintln!("no CUDA device: skipped");
        return;
    };
    let dir = std::env::temp_dir().join(format!("oxinfer-cuda-minicpm5-{}", std::process::id()));
    tiny::write(&dir).unwrap();
    let files = ModelFiles::open(&dir, true).unwrap();
    let cfg = oxinfer::config::QwenConfig::load(&dir).unwrap();
    let m = QwenModel::load(cfg, &files, Quant::Bf16).unwrap();
    assert!(m.gpu_decode_available(), "no CUDA decode plan for MiniCPM5");
    let ids: Vec<u32> = (0..40u32).map(|i| (i * 53 + 7) % tiny::VOCAB as u32).collect();
    let want = tiny::reference(&ids);
    let v = tiny::VOCAB;
    let scale = want.iter().fold(0f32, |a, b| a.max(b.abs()));
    let diff = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
    let tol = 5e-3 * scale;
    let mut s = m.new_session();
    let l = m.forward(&mut s, &ids[..24]);
    let d = diff(&l, &want[23 * v..24 * v]);
    assert!(d <= tol, "prompt: max diff {d} (logits up to {scale})");
    for (i, &t) in ids.iter().enumerate().skip(24) {
        let l = m.forward(&mut s, &[t]);
        let d = diff(&l, &want[i * v..(i + 1) * v]);
        assert!(d <= tol, "step {i}: max diff {d} (logits up to {scale})");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}
