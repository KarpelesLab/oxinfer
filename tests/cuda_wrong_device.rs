//! A CUDA device that computes something else than the CPU, on the tiny Qwen4 checkpoint
//! (`oxinfer::qwen::tiny::write_qwen4`): the load's self-check (`oxinfer::devcheck`, on by
//! default on CUDA) must catch it and take the device out of use, so that the engine gives the
//! CPU's logits and says so. `oxinfer::gpu::inject_wrong` stands for such a device
//! (`OXINFER_CUDA_WRONG=1`).
//!
//! - A sound device passes, stays in use, and the check leaves nothing of its session on the
//!   card.
//! - A card with no room for the model (`oxinfer::cuda::set_plan_room(false)`): the load's
//!   check is left out (it would take, or wait for, memory that requests hold), and the
//!   doctor's comparison, which does run, finds that the host computed its passes: there is
//!   nothing to compare and the device is not blamed.
//!
//! Skipped without an NVIDIA GPU. Its own test binary: it installs the process-wide GPU
//! backend and takes it out of use.

#![cfg(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32"))))]

mod isolate;

use oxinfer::engine::{Engine, EngineOptions};

fn toks(n: usize, seed: u32) -> Vec<u32> {
    (0..n as u32)
        .map(|i| (i * 37 + seed * 11 + 5) % oxinfer::qwen::tiny::SPECIAL_BASE)
        .collect()
}

#[test]
fn a_wrong_cuda_device_is_caught_at_load() {
    // (A plan without room is this test's third part: it must not wait for room and panic,
    // as `mod isolate` asks of the tests that compare a device's replies. Before any thread
    // of the test reads the environment.)
    // SAFETY: the only test of this binary, nothing else runs yet.
    unsafe { std::env::remove_var("OXINFER_REQUIRE_PLAN_ROOM") };
    let pref = oxinfer::platform::DevicePref::Gpu(oxinfer::platform::GpuKind::Cuda);
    let Ok(Some(b)) = oxinfer::gpu::init(&oxinfer::platform::detect(), pref) else {
        eprintln!("no CUDA device: skipped");
        return;
    };
    assert_eq!(
        oxinfer::devcheck::mode(b.name()),
        oxinfer::devcheck::Mode::Enforce,
        "the load's check is on by default on CUDA"
    );
    let dir = oxinfer::testdir::path("cuda-wrong-device");
    oxinfer::qwen::tiny::write_qwen4(&dir, false).unwrap();
    let load = |device: &str| {
        let mut o = EngineOptions::default();
        o.set("device", device).unwrap();
        o.prompt_cache = None;
        Engine::load(dir.to_str().unwrap(), &o).unwrap()
    };
    let ids = toks(48, 9);
    let passes = || oxinfer::gpu::device_passes().expect("CUDA counts its passes");

    // A sound device passes its check and stays in use; the check's session is gone.
    let before = passes();
    let mut sound = load("auto");
    if passes() == before {
        eprintln!("no decode plan on this device: skipped");
        return;
    }
    assert!(!oxinfer::gpu::distrusted());
    assert!(sound.info().device.starts_with("cuda"), "{}", sound.info().device);
    assert_eq!(
        oxinfer::cuda::kv_copies_bytes(),
        0,
        "the check left a session's copies on the device"
    );
    let on_device = sound.next_logits_ids(std::slice::from_ref(&ids)).unwrap();
    let report = oxinfer::devcheck::report(&sound).unwrap();
    assert!(report.1 && report.0.contains("agrees with the CPU"), "{}", report.0);
    assert!(
        report.0.contains("GPU backend: cuda") && report.0.contains("compute capability"),
        "{}",
        report.0
    );
    let want = oxinfer::gpu::on_cpu(|| load("auto").next_logits_ids(std::slice::from_ref(&ids)).unwrap());

    // A device that returns other values: the doctor's report says where, the load's check
    // takes it out of use, and the engine computes on the CPU, bit for bit.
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
    // (So does a model loaded before it was found out.)
    assert!(sound.next_logits_ids(std::slice::from_ref(&ids)).unwrap() == want);
    drop((e, sound));
    oxinfer::gpu::inject_wrong(false);
    oxinfer::gpu::trust_again();
    let _ = on_device;

    // A card with no room: none of the check's steps run on it, so nothing is compared and
    // the device is not blamed for what the host computed. (Still wrong, were it to run.)
    oxinfer::gpu::inject_wrong(true);
    oxinfer::cuda::set_plan_room(false);
    let warned = oxinfer::gpu::warnings().len();
    let before = passes();
    let mut e = load("auto");
    assert_eq!(passes(), before, "a pass ran on a device without room");
    assert!(!oxinfer::gpu::distrusted(), "the device was blamed for the host's steps");
    assert!(
        !oxinfer::gpu::warnings()[warned..].iter().any(|w| w.contains("does not compute")),
        "{:?}",
        oxinfer::gpu::warnings()
    );
    assert!(e.info().device.starts_with("cuda"), "{}", e.info().device);
    // The doctor's comparison finds the same: the host computed its passes, it says so and
    // blames nothing.
    let report = oxinfer::devcheck::report(&e).unwrap();
    assert!(report.1 && report.0.contains("ran none of this model's passes"), "{}", report.0);
    assert_eq!(passes(), before, "a pass ran on a device without room");
    assert_eq!(e.next_logits_ids(std::slice::from_ref(&ids)).unwrap().len(), want.len());
    // A command-line run holds its model directly and checks it with `devcheck::load_rows`:
    // without room it runs nothing either, on the device or on the CPU. (It asked for no
    // room until December 2026: beside a card another process held, the check of Gemma 4
    // 26B-A4B on an RTX 5080 built what it could of the plan and compared nothing.)
    let files = oxinfer::safetensors::ModelFiles::open(&dir, false).unwrap();
    let cfg = oxinfer::config::QwenConfig::load(&dir).unwrap();
    let held = oxinfer::qwen::QwenModel::load(cfg, &files, oxinfer::model::Quant::Bf16).unwrap();
    assert!(oxinfer::devcheck::weights_on_disk(&dir) > 0);
    assert_eq!(oxinfer::devcheck::weights_on_disk(&dir.join("not-there")), 0);
    assert!(oxinfer::devcheck::load_rows(&held, &ids[..8], 256, &dir, false).is_none());
    assert_eq!(passes(), before, "a command-line check ran a pass on a device without room");
    oxinfer::cuda::set_plan_room(true);
    oxinfer::gpu::inject_wrong(false);
    // With room it compares its steps, and a streamed model's is left out. (A plan that
    // found no room is tried again `PlanCache::RETRY` later.)
    std::thread::sleep(oxinfer::gpu::decode::PlanCache::RETRY + std::time::Duration::from_millis(200));
    let rows = oxinfer::devcheck::load_rows(&held, &ids[..8], 256, &dir, false).expect("rows with room");
    assert!(!rows.is_empty() && rows.iter().all(oxinfer::devcheck::Diff::ok), "{rows:?}");
    assert!(oxinfer::devcheck::load_rows(&held, &ids[..8], 256, &dir, true).is_none());
    drop(held);
    std::fs::remove_dir_all(&dir).ok();
}
