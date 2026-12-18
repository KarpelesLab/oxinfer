//! The load's device self-check of Mistral 5 on CUDA when its decode steps send the trunk's
//! matrix products to the device (`mistral5::device_steps`; on a real model by default, on
//! the tiny one with `OXINFER_MISTRAL5_DEVICE_STEP_MIN=0`). A prompt pass's products are the
//! device's GEMMs and a step's its matrix-vector kernels, so the check compares both: the
//! prompt pass long enough for the device (`prefill`), then two one-token steps (`step`).
//!
//! - a sound device is kept, by a comparison of both kinds of pass;
//! - a device whose steps alone come back wrong (`devcheck::wrong_in(Some("step"))`: the
//!   prompt pass sound) is caught at the load by the step's row and taken out of use;
//! - a device whose every product is wrong (`OXINFER_CUDA_WRONG=1`) is caught, and the model
//!   then computes what a load on the CPU computes, bit for bit: the steps too.
//!
//! Skipped without an NVIDIA GPU. Its own test binary: it installs the process-wide GPU
//! backend, takes it out of use and sets the floors of a product.

#![cfg(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32"))))]

mod isolate;

use oxinfer::devcheck;
use oxinfer::engine::{Engine, EngineOptions};
use serde_json::json;
use std::path::Path;

/// The floor of this binary's GEMM products, in rows: above the check's sentence, as a real
/// model's 13 tokens are under the device's floor.
const MIN_T: usize = 125;

fn load(dir: &Path) -> Engine {
    let mut o = EngineOptions::default();
    o.set("device", "auto").unwrap();
    o.set("lookup", "0").unwrap();
    o.prompt_cache = None;
    Engine::load(dir.to_str().unwrap(), &o).unwrap_or_else(|e| panic!("{}: {e:#}", dir.display()))
}

fn products() -> u64 {
    oxinfer::gpu::device_products().expect("CUDA counts its products")
}

#[test]
fn mistral5_steps_on_the_device_are_checked_at_the_load() {
    // Before any thread of the test reads the environment.
    // SAFETY: the only test of this binary, nothing else runs yet.
    unsafe {
        std::env::set_var("OXINFER_CUDA_MIN_T", MIN_T.to_string());
        std::env::set_var("OXINFER_CUDA_MIN_FLOPS", "0");
        std::env::set_var("OXINFER_MISTRAL5_DEVICE_STEP_MIN", "0");
    }
    let pref = oxinfer::platform::DevicePref::Gpu(oxinfer::platform::GpuKind::Cuda);
    let Ok(Some(b)) = oxinfer::gpu::init(&oxinfer::platform::detect(), pref) else {
        eprintln!("no CUDA device: skipped");
        return;
    };
    assert_eq!(devcheck::mode(b.name()), devcheck::Mode::Enforce);
    let dir = oxinfer::testdir::path("cuda-mistral5-steps-check");
    let _ = std::fs::remove_dir_all(&dir);
    let mut p = oxinfer::mistral5::tiny::tiny_params(
        oxinfer::mistral5::tiny::TINY_VOCAB,
        json!({"dim": 64, "head_dim": 16, "hidden_dim": 128, "max_position_embeddings": 4096}),
    );
    p["moe"]["expert_hidden_dim"] = json!(128);
    p["moe"]["expert_latent_dim"] = json!(64);
    p["gdp"]["qk_head_dim"] = json!(32);
    p["gdp"]["v_head_dim"] = json!(32);
    oxinfer::mistral5::tiny::write_tiny(&dir, &p).unwrap();

    // A sound device: the load compared a prompt pass and steps, and kept it.
    let before = products();
    let mut sound = load(&dir);
    assert!(products() > before, "the load's check ran no product on the device");
    assert_eq!(
        devcheck::last_passes().iter().map(|k| k.0).collect::<Vec<_>>(),
        ["prefill", "step"],
        "the load's check"
    );
    assert!(!oxinfer::gpu::distrusted(), "a sound device failed the load's check");
    assert!(sound.info().device.starts_with("cuda"), "{}", sound.info().device);
    assert_eq!(sound.info().device_check, None);
    let sentence = sound.check_ids(devcheck::PROMPT).unwrap();
    assert!((4..MIN_T).contains(&sentence.len()), "{} tokens", sentence.len());
    // The doctor's rows: the short prompt's steps are the device's.
    let rows = sound.device_check(&sentence, 2).unwrap();
    assert!(
        rows.iter().filter(|r| r.pass == "step").count() == 2 && rows.iter().all(|r| r.ok()),
        "the comparison's rows: {rows:?}"
    );
    let near = rows.iter().map(|r| r.kl).fold(0f64, f64::max);
    assert!(near < devcheck::TOLERANCE_NATS / 10.0, "a sound device is {near} nats from the CPU");
    let report = devcheck::report(&sound).unwrap();
    assert!(report.1 && report.0.contains("agrees with the CPU"), "{}", report.0);
    assert!(report.0.contains("the last 4 as decode steps"), "{}", report.0);

    // A reply's steps run on the device, and on the CPU inside `on_cpu`.
    let below = sound.info().vocab_size.min(200) as u32;
    let ids: Vec<u32> = (0..9u32).map(|i| 3 + (i * 37 + 9) % (below - 3)).collect();
    let step_logits = |e: &mut Engine| -> Vec<Vec<f32>> {
        // (Prompts of 7 tokens and fewer: passes computed as steps.)
        (1..=3)
            .map(|n| e.next_logits_ids(std::slice::from_ref(&ids[..3 * n].to_vec())).unwrap().remove(0))
            .collect()
    };
    let before = products();
    let dev = step_logits(&mut sound);
    assert!(products() > before, "a short prompt ran no product on the device");
    let want = oxinfer::gpu::on_cpu(|| step_logits(&mut load(&dir)));
    let far = dev
        .iter()
        .zip(&want)
        .flat_map(|(a, b)| a.iter().zip(b))
        .map(|(x, y)| (x - y).abs())
        .fold(0f32, f32::max);
    assert!(far < 1e-3, "the device's steps are {far} from the CPU's");

    // A device whose steps alone are wrong: the prompt pass compares sound, the step's row
    // catches it.
    devcheck::wrong_in(Some("step"));
    let e = load(&dir);
    devcheck::wrong_in(None);
    assert!(oxinfer::gpu::distrusted(), "the load's check did not catch the wrong steps");
    assert!(e.info().device.starts_with("cpu (cuda"), "{}", e.info().device);
    assert_eq!(
        devcheck::last_passes().iter().map(|k| k.0).collect::<Vec<_>>(),
        ["prefill", "step"],
        "the check that caught it"
    );
    drop(e);
    oxinfer::gpu::trust_again();

    // A device whose every product is wrong: caught, and the model computes on the CPU, the
    // one loaded before too.
    oxinfer::gpu::inject_wrong(true);
    let rows = sound.device_check(&sentence, 2).unwrap();
    assert!(rows.iter().any(|r| r.pass == "step" && !r.ok()), "a wrong device's rows: {rows:?}");
    let report = devcheck::report(&sound).unwrap();
    assert!(!report.1 && report.0.contains("DIFFERENT"), "{}", report.0);
    let mut e = load(&dir);
    assert!(oxinfer::gpu::distrusted(), "the load's check did not catch the device");
    assert!(e.info().device.starts_with("cpu (cuda"), "{}", e.info().device);
    assert!(step_logits(&mut e) == want, "not the CPU's bits");
    assert!(step_logits(&mut sound) == want, "the model loaded before is not on the CPU");
    drop((e, sound));
    oxinfer::gpu::inject_wrong(false);
    oxinfer::gpu::trust_again();
    assert!(!oxinfer::gpu::distrusted());
    std::fs::remove_dir_all(&dir).ok();
}
