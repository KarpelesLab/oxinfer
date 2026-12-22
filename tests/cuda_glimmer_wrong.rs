//! A CUDA device that computes something else than the CPU, on Muse Glimmer's tiny NVFP4
//! checkpoint (`oxinfer::glimmer::tiny::write_tiny_nvfp4`: the device's NVFP4 matrix kernels
//! and the quantizer of the MLPs' inputs in its plans): the load's self-check
//! (`oxinfer::devcheck`) passes on a sound device and says so in the doctor's report, and
//! with `oxinfer::gpu::inject_wrong` (`OXINFER_CUDA_WRONG=1`) it takes the device out of use,
//! so that the engine gives the CPU's logits. (`tests/cuda_wrong_device.rs` is the same on
//! the tiny Qwen4, with the cases of a card without room.)
//!
//! Skipped without an NVIDIA GPU. Its own test binary: it installs the process-wide GPU
//! backend and takes it out of use.

#![cfg(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32"))))]

mod isolate;

use oxinfer::engine::{Engine, EngineOptions};
use oxinfer::glimmer::tiny;

#[test]
fn a_wrong_cuda_device_is_caught_at_a_glimmer_load() {
    // (The precise prompt plan: the tiny random model's quantizers turn the fast one's
    // rounding into other codes.)
    // SAFETY: the only test of this binary, nothing else runs yet.
    unsafe { std::env::set_var("OXINFER_CUDA_PREFILL_PLANES", "3") };
    let pref = oxinfer::platform::DevicePref::Gpu(oxinfer::platform::GpuKind::Cuda);
    let Ok(Some(_)) = oxinfer::gpu::init(&oxinfer::platform::detect(), pref) else {
        eprintln!("no CUDA device: skipped");
        return;
    };
    // (f32 device copies of the caches, `gpu_kv=f32`: the default half rows round each key
    // and value, and a row near a rounding boundary rounds another way on the CPU, which the
    // quantizer turns into other codes: 0.66 of 3.9 from the CPU's logits below, where the CPU's
    // own passes of other lengths are as far apart on half caches. `tests/glimmer_device`.)
    oxinfer::gpu::set_kv_half(Some(false));
    let dir = oxinfer::testdir::path("cuda-glimmer-wrong");
    tiny::write_tiny_nvfp4(&dir, &tiny::tiny_config(tiny::TINY_VOCAB, serde_json::json!({}))).unwrap();
    let load = |device: &str| {
        let mut o = EngineOptions::default();
        o.set("device", device).unwrap();
        o.prompt_cache = None;
        Engine::load(dir.to_str().unwrap(), &o).unwrap()
    };
    let ids: Vec<u32> = (0..48u32).map(|i| (i * 37 + 104) % 250).collect();
    let passes = || oxinfer::gpu::device_passes().expect("CUDA counts its passes");

    let before = passes();
    let mut sound = load("auto");
    assert!(passes() > before, "the load's check ran no pass of the NVFP4 model on the device");
    assert!(!oxinfer::gpu::distrusted(), "{:?}", oxinfer::gpu::warnings());
    assert!(sound.info().device.starts_with("cuda"), "{}", sound.info().device);
    let report = oxinfer::devcheck::report(&sound).unwrap();
    eprintln!("{}", report.0);
    assert!(report.1 && report.0.contains("agrees with the CPU"), "{}", report.0);
    let on_device = sound.next_logits_ids(std::slice::from_ref(&ids)).unwrap();
    let want = oxinfer::gpu::on_cpu(|| load("auto").next_logits_ids(std::slice::from_ref(&ids)).unwrap());
    let worst = on_device[0].iter().zip(&want[0]).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    eprintln!("the device's logits within {worst:.2e} of the CPU's");
    assert!(worst < 1e-3, "{worst}");

    oxinfer::gpu::inject_wrong(true);
    let report = oxinfer::devcheck::report(&sound).unwrap();
    assert!(
        !report.1 && report.0.contains("DIFFERENT") && report.0.contains("does NOT compute"),
        "{}",
        report.0
    );
    let mut e = load("auto");
    assert!(oxinfer::gpu::distrusted());
    assert!(e.info().device.starts_with("cpu (cuda"), "{}", e.info().device);
    let w = oxinfer::gpu::warnings();
    assert!(
        w.iter().any(|w| w.contains("does not compute") && w.contains("self-check")),
        "{w:?}"
    );
    assert!(e.next_logits_ids(std::slice::from_ref(&ids)).unwrap() == want);
    assert!(sound.next_logits_ids(std::slice::from_ref(&ids)).unwrap() == want);
    oxinfer::gpu::inject_wrong(false);
    oxinfer::gpu::trust_again();
}
