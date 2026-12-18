//! The load's device self-check of Mistral 5 on CUDA, on its tiny checkpoint
//! (`oxinfer::mistral5::tiny`, 64 wide): the family has no decode plan, so the check's
//! decode steps run on the host and compare nothing. Its prompt's long passes send float32
//! matrix products to the device, and those are what the check now compares
//! (`TextLm::products_checked`, `oxinfer::devcheck::How::LoadSteps`): a prompt pass long
//! enough for the device to take its products, on the device and on the CPU.
//!
//! - a sound device is kept, by a comparison that ran products on it
//!   (`oxinfer::gpu::device_products`), and the doctor's report agrees;
//! - a device whose products come back wrong (`oxinfer::gpu::inject_wrong`,
//!   `OXINFER_CUDA_WRONG=1`) is caught at the load and taken out of use, and the model then
//!   computes what a load on the CPU computes, bit for bit.
//!
//! (`tests/metal_products_check.rs` is the same on Metal, where every family without a
//! decode plan is checked so.)
//!
//! Skipped without an NVIDIA GPU. Its own test binary: it installs the process-wide GPU
//! backend, takes it out of use and sets its floor for a product (`OXINFER_CUDA_MIN_T`,
//! `OXINFER_CUDA_MIN_FLOPS`).

#![cfg(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32"))))]

mod isolate;

use oxinfer::devcheck;
use oxinfer::engine::{Engine, EngineOptions};
use serde_json::json;

/// The floor of this binary's device products, in rows: above the tiny tokenizer's count of
/// the check's sentence (asserted), so that its prompt pass would be the host's as a real
/// model's 13 tokens are under the device's floor, and within the check's longest pass.
const MIN_T: usize = 125;

#[test]
fn mistral5_is_checked_by_its_prompt_products() {
    // Before any thread of the test reads the environment.
    // SAFETY: the only test of this binary, nothing else runs yet.
    unsafe {
        std::env::set_var("OXINFER_CUDA_MIN_T", MIN_T.to_string());
        std::env::set_var("OXINFER_CUDA_MIN_FLOPS", "0");
    }
    let pref = oxinfer::platform::DevicePref::Gpu(oxinfer::platform::GpuKind::Cuda);
    let Ok(Some(b)) = oxinfer::gpu::init(&oxinfer::platform::detect(), pref) else {
        eprintln!("no CUDA device: skipped");
        return;
    };
    assert_eq!(devcheck::mode(b.name()), devcheck::Mode::Enforce);
    let dir = oxinfer::testdir::path("cuda-products-check");
    // Widths in multiples of the device's tiles of 64 outputs and 32 inputs
    // (`tests/cuda_mistral5.rs`).
    let mut p = oxinfer::mistral5::tiny::tiny_params(
        oxinfer::mistral5::tiny::TINY_VOCAB,
        json!({"dim": 64, "head_dim": 16, "hidden_dim": 128, "max_position_embeddings": 4096}),
    );
    p["moe"]["expert_hidden_dim"] = json!(128);
    p["moe"]["expert_latent_dim"] = json!(64);
    p["gdp"]["qk_head_dim"] = json!(32);
    p["gdp"]["v_head_dim"] = json!(32);
    oxinfer::mistral5::tiny::write_tiny(&dir, &p).unwrap();
    let load = || {
        let mut o = EngineOptions::default();
        o.set("device", "auto").unwrap();
        o.set("lookup", "0").unwrap();
        o.prompt_cache = None;
        Engine::load(dir.to_str().unwrap(), &o).unwrap()
    };
    let products = || oxinfer::gpu::device_products().expect("CUDA counts its products");
    let passes = || oxinfer::gpu::device_passes().expect("CUDA counts its passes");

    // A sound device: the load's check ran products on it, and kept it.
    let (before, plans) = (products(), passes());
    let mut sound = load();
    assert!(products() > before, "the load's check ran no product on the device");
    assert_eq!(passes(), plans, "a decode plan ran for a family that has none");
    assert!(!oxinfer::gpu::distrusted(), "a sound device failed the load's check");
    assert!(sound.info().device.starts_with("cuda"), "{}", sound.info().device);
    let sentence = sound.check_ids(devcheck::PROMPT).unwrap();
    assert!((4..MIN_T).contains(&sentence.len()), "{} tokens", sentence.len());
    // The comparison: one row, of the long prompt pass, and none of what the host computed
    // on both sides.
    let rows = sound.device_check(&sentence, 2).unwrap();
    assert!(
        rows.len() == 1 && rows[0].pass == "prefill" && rows[0].ok(),
        "the comparison's rows: {rows:?}"
    );
    eprintln!(
        "[sound: after {} tokens {:.5} nats from the CPU's, logits within {:.2e}]",
        rows[0].pos + 1,
        rows[0].kl,
        rows[0].max_abs
    );
    let report = devcheck::report(&sound).unwrap();
    assert!(report.1 && report.0.contains("agrees with the CPU"), "{}", report.0);
    let below = sound.info().vocab_size.min(200) as u32;
    let ids: Vec<u32> = (0..MIN_T as u32 + 28).map(|i| 3 + (i * 37 + 9) % (below - 3)).collect();
    let before = products();
    sound.next_logits_ids(std::slice::from_ref(&ids)).unwrap();
    assert!(products() > before, "a prompt of {} tokens ran no product on the device", ids.len());
    let want = oxinfer::gpu::on_cpu(|| load().next_logits_ids(std::slice::from_ref(&ids)).unwrap());

    // A device whose products come back wrong: the doctor's report says so, the load's check
    // takes it out of use, and the engine computes on the CPU, bit for bit.
    oxinfer::gpu::inject_wrong(true);
    let rows = sound.device_check(&sentence, 2).unwrap();
    assert!(rows.len() == 1 && !rows[0].ok(), "a wrong device's rows: {rows:?}");
    eprintln!("[wrong: {:.2} nats from the CPU's]", rows[0].kl);
    let report = devcheck::report(&sound).unwrap();
    assert!(
        !report.1 && report.0.contains("DIFFERENT") && report.0.contains("does NOT compute"),
        "{}",
        report.0
    );
    let mut e = load();
    assert!(oxinfer::gpu::distrusted(), "the load's check did not catch the device");
    assert!(e.info().device.starts_with("cpu (cuda"), "{}", e.info().device);
    let w = oxinfer::gpu::warnings();
    assert!(
        w.iter().any(|w| w.contains("does not compute") && w.contains("self-check")),
        "{w:?}"
    );
    assert!(e.next_logits_ids(std::slice::from_ref(&ids)).unwrap() == want);
    // (So does a model loaded before it was found out.)
    assert!(sound.next_logits_ids(std::slice::from_ref(&ids)).unwrap() == want);
    drop((e, sound));
    oxinfer::gpu::inject_wrong(false);
    oxinfer::gpu::trust_again();
    std::fs::remove_dir_all(&dir).ok();
}
