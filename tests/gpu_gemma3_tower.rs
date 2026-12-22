//! Gemma 3's SigLIP tower layer by layer on the device against the CPU: a tiny random tower
//! (`gemma3_tiny`'s, made wide enough that every product goes to the device: 3 layers of 512,
//! an MLP of 1536, 8 heads of 64, 32 x 32 patches) through `Gemma3Vision::trace`, each layer's
//! hidden state compared, relative to its largest value. Where the tower takes float32
//! products (by default on a Metal GPU without matrix units, `OXINFER_GEMMA3_TOWER_EXACT`) every
//! state is the CPU's to 2e-5 of its values (measured on an M3 Ultra: 1e-6 at most);
//! half-precision operands are 1.7e-4 to 2.4e-4 off from the first layer on and fail it. Elsewhere (half operands on
//! purpose, CUDA's split products) the states stay within 2e-2.
//!
//! Its own test binary: it installs the process-wide GPU backend.

#![cfg(all(feature = "gpu", not(target_arch = "wasm32")))]

mod isolate;

use oxinfer::gemma3_tiny as tiny;
use oxinfer::gemma3_vision::{Gemma3Vision, Gemma3VisionConfig};
use oxinfer::safetensors::ModelFiles;
use serde_json::json;

/// Device work done so far (Metal's products and passes, CUDA's products).
fn device_work() -> u64 {
    oxinfer::gpu::metal_passes() + oxinfer::gpu::device_products().unwrap_or(0)
}

#[test]
fn tower_layers_match_the_cpu() {
    let plat = oxinfer::platform::detect();
    let Ok(Some(be)) = oxinfer::gpu::init(&plat, oxinfer::platform::DevicePref::Auto) else {
        eprintln!("no GPU: skipped");
        return;
    };
    let dir = oxinfer::testdir::path("gemma3-tower-device");
    let mut c = tiny::config_mm(json!({}));
    c["vision_config"] = json!({
        "model_type": "siglip_vision_model", "hidden_size": 512, "intermediate_size": 1536,
        "num_hidden_layers": 3, "num_attention_heads": 8, "num_channels": 3,
        "image_size": 448, "patch_size": 14, "layer_norm_eps": 1e-6,
        "hidden_act": "gelu_pytorch_tanh", "attention_dropout": 0.0, "vision_use_head": false,
    });
    tiny::write_mm(&dir, &c, tiny::Layout::Hf).unwrap();
    let files = ModelFiles::open(&dir, true).unwrap();
    let vc = Gemma3VisionConfig::load(&dir).unwrap().unwrap();
    let tower = Gemma3Vision::load(vc, &files, tiny::HIDDEN).unwrap();
    let (w, h) = (300, 200);
    let rgb: Vec<u8> = (0..w * h * 3).map(|i| ((i * 7 + (i / (w * 3)) * 13) % 251) as u8).collect();
    let px = tower.preprocess(&rgb, w, h).unwrap();
    let cpu = oxinfer::gpu::on_cpu(|| tower.trace(&px));
    let before = device_work();
    let dev = tower.trace(&px);
    let took = device_work() - before;
    assert!(took > 0, "{}: the tower's products stayed on the host", be.name());
    let exact = match std::env::var("OXINFER_GEMMA3_TOWER_EXACT") {
        Ok(v) => v.trim() != "0",
        Err(_) => oxinfer::gpu::metal_half_gemms_without_units(),
    };
    let bound = if exact { 2e-5 } else { 2e-2 };
    for (i, (c, d)) in cpu.iter().zip(&dev).enumerate() {
        let top = c.iter().fold(0f32, |m, v| m.max(v.abs()));
        let diff = c.iter().zip(d).fold(0f32, |m, (a, b)| m.max((a - b).abs()));
        let rel = diff / top;
        eprintln!("state {i}: values up to {top:.3}, largest difference {diff:.3e} ({rel:.2e} of it)");
        assert!(
            rel < bound,
            "{} (float32 products: {exact}): state {i} is {rel:.2e} of its values off the CPU's (bound {bound:e})",
            be.name()
        );
    }
}
