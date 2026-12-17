//! A GPU that fails, and a GPU that computes something else, on the tiny Qwen4 checkpoint
//! (`oxinfer::qwen::tiny::write_qwen4`) on Metal.
//!
//! A pass whose command buffer comes back in error (out of memory, a timeout: here injected,
//! `oxinfer::gpu::inject_failures`) had run a part of the pass: the Gated DeltaNet states the
//! device updates in place hold it, and the KV caches the rows of the parts that completed.
//! The session must come out of it as if the pass had not been tried, whatever the buffer that
//! failed, and go on on the device.
//!
//! A device whose passes return other values than the CPU's (injected: `inject_wrong`) must be
//! caught by the load's self-check (`oxinfer::devcheck`), which takes the device out of use:
//! the engine then gives the CPU's logits, and says so.
//!
//! Its own test binary: it installs the process-wide GPU backend and takes it out of use.

#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

mod isolate;

use oxinfer::config::QwenConfig;
use oxinfer::engine::{Engine, EngineOptions};
use oxinfer::model::Quant;
use oxinfer::qwen::QwenModel;
use oxinfer::safetensors::ModelFiles;

fn toks(n: usize, seed: u32) -> Vec<u32> {
    (0..n as u32)
        .map(|i| (i * 37 + seed * 11 + 5) % oxinfer::qwen::tiny::SPECIAL_BASE)
        .collect()
}

/// Max |a - b| over the second row's largest magnitude.
fn rel(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    let scale = b.iter().fold(0f32, |m, v| m.max(v.abs()));
    a.iter().zip(b).fold(0f32, |m, (x, y)| m.max((x - y).abs())) / scale
}

#[test]
fn a_failed_pass_leaves_the_session_whole_and_a_wrong_device_is_caught() {
    let plat = oxinfer::platform::detect();
    let Ok(Some(_)) = oxinfer::gpu::init(&plat, oxinfer::platform::DevicePref::Auto) else {
        eprintln!("[no GPU backend: skipped]");
        return;
    };
    let dir = oxinfer::testdir::path("q4-metal-fail");
    oxinfer::qwen::tiny::write_qwen4(&dir, false).unwrap();
    failed_passes(&dir);
    wrong_device(&dir);
    std::fs::remove_dir_all(&dir).ok();
}

fn failed_passes(dir: &std::path::Path) {
    let files: &'static ModelFiles = Box::leak(Box::new(ModelFiles::open(dir, true).unwrap()));
    let load = || -> &'static QwenModel<'static> {
        Box::leak(Box::new(
            QwenModel::load(QwenConfig::load(dir).unwrap(), files, Quant::Bf16).unwrap(),
        ))
    };
    let (m, mc) = (load(), oxinfer::gpu::on_cpu(load));
    let a = toks(72, 3);
    // A conversation: a prompt, a checkpoint as the server takes them (or none), a second
    // prompt pass, then one-token steps. The logits after every pass.
    let run = |m: &'static QwenModel<'static>, fail: &[usize], checkpoint: bool| -> Vec<Vec<f32>> {
        let mut s = m.new_session();
        oxinfer::gpu::inject_failures(fail);
        let mut rows = vec![m.forward(&mut s, &a[..40])];
        if checkpoint {
            s.checkpoint(4);
        }
        rows.push(m.forward(&mut s, &a[40..60]));
        for &t in &a[60..] {
            rows.push(m.forward(&mut s, &[t]));
        }
        oxinfer::gpu::inject_failures(&[]);
        rows
    };
    let clean = run(m, &[], false);
    let cpu = oxinfer::gpu::on_cpu(|| run(mc, &[], false));
    let base = clean.iter().zip(&cpu).map(|(g, c)| rel(g, c)).fold(0f32, f32::max);
    assert!(base > 0.0, "the GPU's logits are the CPU's bit for bit: did the device run?");
    assert!(base < 1e-3, "{base}");
    assert!(oxinfer::gpu::warnings().is_empty(), "{:?}", oxinfer::gpu::warnings());
    // Every single command buffer of the conversation failing in turn, and a few at once.
    let mut cases: Vec<Vec<usize>> = (1..=40).map(|k| vec![k]).collect();
    cases.extend([vec![1, 2, 3], vec![2, 7, 19], vec![4, 5, 30, 31], (1..=12).collect()]);
    let mut worst = 0f32;
    for fail in &cases {
        for checkpoint in [false, true] {
            let got = run(m, fail, checkpoint);
            for (i, (g, c)) in got.iter().zip(&clean).enumerate() {
                let r = rel(g, c);
                worst = worst.max(r);
                assert!(
                    r < 1e-3,
                    "buffers {fail:?} failed (checkpoint: {checkpoint}): pass {i} is {r} of the logits' scale from the clean run"
                );
            }
        }
    }
    eprintln!(
        "[Qwen4 tiny: {} sets of failed command buffers, at most {worst:.1e} from the clean run (device against CPU: {base:.1e})]",
        cases.len()
    );
    // Said, once.
    let w = oxinfer::gpu::warnings();
    assert!(w.iter().any(|w| w.contains("the GPU failed a pass")), "{w:?}");
    // And the device is still what computes: a clean run after them is the first one's bits.
    assert!(run(m, &[], false) == clean);
}

fn wrong_device(dir: &std::path::Path) {
    let load = |device: &str| {
        let mut o = EngineOptions::default();
        o.set("device", device).unwrap();
        o.prompt_cache = None;
        Engine::load(dir.to_str().unwrap(), &o).unwrap()
    };
    let ids = toks(48, 9);
    // A sound device passes its check and stays in use.
    let mut sound = load("auto");
    assert!(!oxinfer::gpu::distrusted());
    assert_eq!(sound.info().device, "metal");
    let on_device = sound.next_logits_ids(std::slice::from_ref(&ids)).unwrap();
    let report = oxinfer::devcheck::report(&sound).unwrap();
    assert!(report.1 && report.0.contains("agrees with the CPU"), "{}", report.0);
    let want = oxinfer::gpu::on_cpu(|| load("auto").next_logits_ids(std::slice::from_ref(&ids)).unwrap());
    assert!(on_device != want, "the device's logits are the CPU's bit for bit: did it run?");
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
    assert!(e.info().device.starts_with("cpu (metal failed"), "{}", e.info().device);
    let w = oxinfer::gpu::warnings();
    assert!(
        w.iter().any(|w| w.contains("does not compute") && w.contains("self-check")),
        "{w:?}"
    );
    assert!(e.next_logits_ids(std::slice::from_ref(&ids)).unwrap() == want);
    // (So does a model loaded before it was found out.)
    assert!(sound.next_logits_ids(std::slice::from_ref(&ids)).unwrap() == want);
    oxinfer::gpu::inject_wrong(false);
    oxinfer::gpu::trust_again();
}
