//! A cap below one MXFP4 matrix must leave a prompt's experts on the
//! grouped host path. The backend must remain available. The cap
//! is read once, so this runs in its own test binary.

#![cfg(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32"))))]

mod isolate;

use oxinfer::mistral5::{Mistral5Model, tiny};
use oxinfer::model::Quant;
use oxinfer::safetensors::ModelFiles;
use serde_json::json;

#[test]
fn expert_larger_than_cap_uses_grouped_host_prompt() {
    // Keep the trunk on the CPU so the reference differs only in
    // whether it can ask the device for the packed experts.
    // SAFETY: the only test of the binary, before any workers start.
    unsafe {
        std::env::set_var("OXINFER_CUDA_LOCK_MAX_GB", "0.000001");
        std::env::set_var("OXINFER_CUDA_MIN_T", "8192");
        std::env::set_var("OXINFER_MISTRAL5_DEVICE_STEPS", "1");
        std::env::set_var("OXINFER_MISTRAL5_DEVICE_EXPERTS", "steps");
        std::env::set_var("OXINFER_MISTRAL5_DEVICE_INDEX", "0");
        std::env::set_var("OXINFER_DEVICE_ROUTER", "0");
    }
    let pref = oxinfer::platform::DevicePref::Gpu(oxinfer::platform::GpuKind::Cuda);
    let Ok(Some(be)) = oxinfer::gpu::init(&oxinfer::platform::detect(), pref) else {
        return;
    };
    if !be.takes_packed() {
        return;
    }
    let dir = oxinfer::testdir::path("cuda-mistral5-lock-cap");
    let mut p = tiny::tiny_params(tiny::TINY_VOCAB, json!({"dim": 64, "head_dim": 16, "hidden_dim": 128}));
    p["moe"]["expert_hidden_dim"] = json!(128);
    p["moe"]["expert_latent_dim"] = json!(64);
    p["gdp"]["qk_head_dim"] = json!(32);
    p["gdp"]["v_head_dim"] = json!(32);
    let cfg = tiny::write_tiny(&dir, &p).unwrap();
    let files = ModelFiles::open(&dir, true).unwrap();
    let m = Mistral5Model::load(cfg, &files, Quant::Bf16).unwrap();
    let ids: Vec<u32> = (0..128).map(|i| 40 + (i * 37 + 5) % 250).collect();
    let run = || m.forward_hidden(&mut m.new_session(), &ids);
    let expected = oxinfer::gpu::on_cpu(run);
    let before = oxinfer::batch::host_fallbacks().0;
    for i in 1..=2 {
        let got = run();
        assert_eq!(got.len(), expected.len());
        assert!(got.iter().zip(&expected).all(|(a, b)| a.to_bits() == b.to_bits()));
        assert_eq!(be.locked_inplace(), 0);
        assert_eq!(oxinfer::batch::host_fallbacks().0, before + i);
        assert!(oxinfer::batch::take_on_host().unwrap().contains("OXINFER_CUDA_LOCK_MAX_GB"));
        assert!(be.takes_packed(), "the whole backend was disabled");
    }
}
