//! The load's device self-check of a checkpoint streamed from storage on CUDA, for the
//! families that have a decode plan there when their weights are held in memory (Qwen3,
//! Llama, Qwen3.5, Gemma, MiniCPM, Inkling-2). Streamed, such a model has no decode plan on a
//! card with memory of its own: its steps are the host's, and the device takes the matrix
//! products of its prompt passes. (On a device that reads the host's pages in place, a DGX
//! Spark's GB10, `oxinfer::cuda::stream_units`, those whose streamed matrices its kernels can
//! read where they lie decode on the device, and the check compares a decode step too.)
//!
//! - By default the check is left out, and the load says so (`ModelInfo::device_check`):
//!   a device whose products come back wrong is then not found out.
//! - With `OXINFER_GPU_CHECK_STREAMED=1` the check compares the prompt pass the device
//!   takes products of (one row, `prefill`): a sound device is kept, well inside the
//!   tolerance; a wrong one (`oxinfer::gpu::inject_wrong`) is caught at the load, and the
//!   model then computes what a load on the CPU computes, bit for bit. Until December 2026
//!   the switch compared nothing of these families: their decode steps, which the device
//!   does not run.
//!
//! Skipped without an NVIDIA GPU. Its own test binary: it installs the process-wide GPU
//! backend, takes it out of use and sets its floor for a product.

#![cfg(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32"))))]

mod isolate;

use oxinfer::devcheck;
use oxinfer::engine::{Engine, EngineOptions};
use std::path::Path;

/// As `tests/cuda_products_check.rs`: above the tiny tokenizers' count of the check's
/// sentence, within the check's longest pass.
const MIN_T: usize = 125;

fn load(dir: &Path, quant: &str, stream: bool) -> Engine {
    let mut o = EngineOptions::default();
    o.set("device", "auto").unwrap();
    o.set("lookup", "0").unwrap();
    o.set("quant", quant).unwrap();
    o.set("stream", if stream { "on" } else { "off" }).unwrap();
    o.set("mtp", "0").unwrap();
    o.prompt_cache = None;
    Engine::load(dir.to_str().unwrap(), &o).unwrap_or_else(|e| panic!("{}: {e:#}", dir.display()))
}

fn products() -> u64 {
    oxinfer::gpu::device_products().expect("CUDA counts its products")
}

/// The family at `dir` as `quant`, streamed: (sound nats, sound at the reference spread,
/// wrong nats, wrong at the reference spread), or None where the device takes no product
/// of the tiny model's prompt pass.
///
/// `pinned`: a model whose next-token distribution does not move with what its layers
/// compute (the sharp tiny Gemma): the wrong device is then found by the logits themselves
/// (`Failed::Logits`), the two criteria of the distribution seeing nothing.
fn family(name: &str, dir: &Path, quant: &str, pinned: bool) -> Option<(f64, f64, f64, f64)> {
    let name = &format!("{name} {quant}");
    // By default: left out, and said.
    devcheck::set_streamed_asked(false);
    let e = load(dir, quant, true);
    assert!(e.info().streamed_bytes > 0, "{name}: not streamed");
    let said = e.info().device_check.clone().unwrap_or_default();
    assert!(
        said.contains("left out") && said.contains("streamed from storage") && said.contains("OXINFER_GPU_CHECK_STREAMED=1"),
        "{name}: a streamed load's check by default: {said:?}"
    );
    assert!(devcheck::last_rows().is_empty(), "{name}: rows of a check left out");
    let below = e.info().vocab_size.min(200) as u32;
    let ids: Vec<u32> = (0..MIN_T as u32 + 28).map(|i| 3 + (i * 37 + 9) % (below - 3)).collect();
    drop(e);

    // Asked for: the prompt pass's products, compared.
    devcheck::set_streamed_asked(true);
    let before = products();
    let passes = oxinfer::gpu::device_passes().unwrap();
    let mut sound = load(dir, quant, true);
    let rows = devcheck::last_rows();
    if rows.is_empty() {
        let said = sound.info().device_check.clone().unwrap_or_default();
        assert!(said.contains("nothing compared"), "{name}: {said:?}");
        eprintln!("[{name}: the device takes no product of this tiny model streamed: {said}]");
        return None;
    }
    // On GB10 a mapped prompt can run as a prefill plan, which counts
    // one device pass per chunk instead of standalone matrix products.
    // Exclude the two decode passes of the optional step comparison.
    let step_passes = if rows.len() == 2 { 2 } else { 0 };
    let planned = oxinfer::cuda::stream_units() && oxinfer::gpu::device_passes().unwrap() > passes + step_passes;
    assert!(products() > before || planned, "{name}: the check ran no prompt work on the device");
    assert!(
        rows[0].pass == "prefill"
            && rows.iter().all(|r| r.ok())
            && (rows.len() == 1 || (oxinfer::cuda::stream_units() && rows.len() == 2 && rows[1].pass == "step")),
        "{name}: the comparison's rows: {rows:?}"
    );
    assert_eq!(
        sound.info().device_check,
        None,
        "{name}: a check that compared says nothing of itself"
    );
    assert!(!oxinfer::gpu::distrusted(), "{name}: a sound device failed the check");
    assert!(sound.info().device.starts_with("cuda"), "{name}: {}", sound.info().device);
    let (near, near_scaled) = (rows[0].kl, rows[0].scaled);
    assert!(
        near_scaled < devcheck::TOLERANCE_NATS / 10.0,
        "{name}: a sound device is {near} nats from the CPU, {near_scaled} at the reference spread"
    );
    // (The third criterion: the pass's reference is the CPU's exact products.)
    let near_logits = rows[0].logits;
    assert!(
        rows[0].exact && near_logits < devcheck::LOGITS_TOLERANCE / 10.0,
        "{name}: a sound device's logits are {near_logits} of their spread from the CPU's: {rows:?}"
    );
    // The doctor's report compares the same pass (until December 2026 it said of a streamed
    // checkpoint that the device ran none of its passes and that the model computed on the
    // CPU, with the fault below as without it).
    let report = devcheck::report(&sound).unwrap();
    // (One prompt pass long enough for the device's products; the tiny MiniCPM sends it
    // some of its 59-token sentence already, and that pass is then the one compared.)
    assert!(
        report.1 && report.0.contains("agrees with the CPU") && !report.0.contains("nothing to compare"),
        "{name}: {}",
        report.0
    );
    let want = oxinfer::gpu::on_cpu(|| load(dir, quant, true).next_logits_ids(std::slice::from_ref(&ids)).unwrap());
    oxinfer::gpu::inject_wrong(true);
    let report = devcheck::report(&sound).unwrap();
    assert!(
        !report.1 && report.0.contains("DIFFERENT") && report.0.contains("does NOT compute"),
        "{name}: a wrong device's report: {}",
        report.0
    );
    oxinfer::gpu::inject_wrong(false);

    // A device whose products come back wrong: caught at the load.
    oxinfer::gpu::inject_wrong(true);
    let mut e = load(dir, quant, true);
    let rows = devcheck::last_rows();
    assert!(!rows.is_empty() && !rows[0].ok(), "{name}: a wrong device's rows: {rows:?}");
    let (far, far_scaled, far_logits) = (rows[0].kl, rows[0].scaled, rows[0].logits);
    if pinned {
        // The distribution is where it was, by both of its criteria, and the logits are
        // not: caught by those, three times their tolerance away at least.
        assert!(
            far < devcheck::TOLERANCE_NATS / 10.0 && far_scaled < devcheck::TOLERANCE_NATS / 10.0,
            "{name}: this model's distribution was to stay where it was: {rows:?}"
        );
        assert_eq!(rows[0].failed(), Some(devcheck::Failed::Logits), "{name}: {rows:?}");
        assert!(
            far_logits > 3.0 * devcheck::LOGITS_TOLERANCE,
            "{name}: a wrong device's logits are only {far_logits} of their spread from the CPU's"
        );
    } else {
        // (Twice the tolerance at least. The tiny Qwen3.5's flat logits are 0.05 nats from a
        // wrong device's as they are, which the first criterion passes, and 0.89 at the
        // reference spread, as unrelated logits are; the others 5 and more.)
        assert!(
            far_scaled > 2.0 * devcheck::TOLERANCE_NATS,
            "{name}: a wrong device is only {far_scaled} nats from the CPU at the reference spread"
        );
    }
    assert!(oxinfer::gpu::distrusted(), "{name}: the load's check did not catch the device");
    assert!(e.info().device.starts_with("cpu (cuda"), "{name}: {}", e.info().device);
    assert!(
        e.next_logits_ids(std::slice::from_ref(&ids)).unwrap() == want,
        "{name}: not the CPU's bits"
    );
    assert!(
        sound.next_logits_ids(std::slice::from_ref(&ids)).unwrap() == want,
        "{name}: the model loaded before is not on the CPU"
    );
    drop((e, sound));
    oxinfer::gpu::inject_wrong(false);
    oxinfer::gpu::trust_again();
    eprintln!(
        "[{name} streamed: sound {near:.5} nats from the CPU's ({near_scaled:.5} at the reference spread, logits {near_logits:.6} of their spread), wrong {far:.5} ({far_scaled:.5}, logits {far_logits:.3})]"
    );
    Some((near, near_scaled, far, far_scaled))
}

#[test]
fn a_streamed_checkpoint_is_checked_by_its_prompt_products_when_asked() {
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
    let base = oxinfer::testdir::path("cuda-streamed-check");
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();
    let only = std::env::var("OXINFER_TEST_FAMILY").ok();
    let (only, format) = match only.as_deref().map(|o| o.split_once(':').unwrap_or((o, ""))) {
        Some((name, format)) => (Some(name), Some(format).filter(|f| !f.is_empty())),
        None => (None, None),
    };
    let wanted = |name: &str| only.is_none_or(|o| o == name);
    let mut compared = 0;
    let mut go = |name: &str, dir: &Path| {
        for q in ["bf16", "q8", "q4"].iter().filter(|q| format.is_none_or(|f| f == **q)) {
            compared += usize::from(family(name, dir, q, name == "gemma-sharp").is_some());
        }
    };
    use oxinfer::{cellgemma, minicpm, qwen};
    if wanted("qwen3") {
        let dir = base.join("qwen3");
        qwen::tiny::write_dense_device(&dir, false).unwrap();
        go("qwen3", &dir);
    }
    if wanted("llama") {
        let dir = base.join("llama");
        qwen::tiny::write_dense_device(&dir, true).unwrap();
        go("llama", &dir);
    }
    if wanted("qwen35") {
        let dir = base.join("qwen35");
        qwen::tiny::write(&dir, false, false).unwrap();
        go("qwen35", &dir);
    }
    if wanted("gemma") {
        let dir = base.join("gemma");
        // (The flat tiny Gemma.)
        cellgemma::tiny::write_tiny(&dir, 3).unwrap();
        go("gemma", &dir);
    }
    if wanted("gemma-sharp") {
        // The sharp one has one token 9 logits above the others whatever its layers
        // compute (the token it was fed, through the residual stream and the tied
        // embeddings): with the products of its prompt pass wrong, logits up to 7.3 from
        // the CPU's on the other tokens, its next-token distribution is 0.00004 nats from
        // the CPU's. Until December 2026 the check did not find that device, by either
        // criterion of the distribution; the pass's reference being the CPU's exact
        // products, the logits themselves are compared since.
        let dir = base.join("gemma-sharp");
        cellgemma::tiny::write_tiny_sharp(&dir, 3).unwrap();
        go("gemma-sharp", &dir);
    }
    if wanted("inkling") {
        // (Inkling-2 has an engine of its own on the device when its weights are held in
        // memory; streamed, its prompt passes' products are what the device takes.)
        let dir = base.join("inkling");
        oxinfer::inkling::tiny::write_tiny_metal_wide(&dir, 6).unwrap();
        go("inkling", &dir);
    }
    if wanted("minicpm") {
        let dir = base.join("minicpm");
        minicpm::tiny::write(&dir).unwrap();
        go("minicpm", &dir);
    }
    std::fs::remove_dir_all(&base).ok();
    assert!(compared > 0, "no streamed model's products were compared");
}
