//! The load's device self-check of the families without a decode plan on CUDA (Mistral 5,
//! Mistral Large 4, GLM-5.3 and GLM-5.3-Flash, LongCat, Kimi, Ripple, Raon, DeepSeek V4 and
//! V4.1), on their tiny checkpoints at widths the device's kernels take (multiples of its
//! tiles of 64 outputs and 32 inputs). Most run their decode steps on the host. Mistral 5
//! can send step products to the device on unified memory. All send matrix products of
//! long prompts to the device. Some also send attention and routed experts. The load
//! checks a prompt long enough for these products to run on the device by comparing
//! its output with the CPU's (`TextLm::products_checked`, `oxinfer::devcheck::How::LoadSteps`).
//!
//! For each family, in each of the formats its weights are loaded in (bf16, `q8`, `q4`):
//!
//! - a sound device is kept, by a comparison that ran products on it
//!   (`oxinfer::gpu::device_products`) and no decode plan. The long prompt pass and any
//!   device steps are well inside the tolerance. The doctor's report agrees and says
//!   what it ran.
//! - a device whose products come back wrong (`oxinfer::gpu::inject_wrong`,
//!   `OXINFER_CUDA_WRONG=1`) is caught at the load and taken out of use, and the model then
//!   computes what a load on the CPU computes, bit for bit.
//!
//! (`tests/metal_products_check.rs` is the same on Metal.)
//!
//! Skipped without an NVIDIA GPU. Its own test binary: it installs the process-wide GPU
//! backend, takes it out of use and sets its floor for a product (`OXINFER_CUDA_MIN_T`,
//! `OXINFER_CUDA_MIN_FLOPS`).

#![cfg(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32"))))]

mod isolate;

use oxinfer::devcheck;
use oxinfer::engine::{Engine, EngineOptions};
use serde_json::json;
use std::path::Path;

/// The floor of this binary's device products, in rows: above the tiny tokenizers' count of
/// the check's sentence (asserted), so that its prompt pass would be the host's as a real
/// model's 13 tokens are under the device's floor, and within the check's longest pass.
const MIN_T: usize = 125;

fn load(dir: &Path, quant: &str) -> Engine {
    let mut o = EngineOptions::default();
    o.set("device", "auto").unwrap();
    o.set("lookup", "0").unwrap();
    o.set("quant", quant).unwrap();
    o.prompt_cache = None;
    Engine::load(dir.to_str().unwrap(), &o).unwrap_or_else(|e| panic!("{}: {e:#}", dir.display()))
}

fn load_streamed(dir: &Path, quant: &str) -> Engine {
    let mut o = EngineOptions::default();
    o.set("device", "auto").unwrap();
    o.set("lookup", "0").unwrap();
    o.set("quant", quant).unwrap();
    o.set("stream", "on").unwrap();
    o.prompt_cache = None;
    Engine::load(dir.to_str().unwrap(), &o).unwrap_or_else(|e| panic!("{}: {e:#}", dir.display()))
}

/// The family at `dir` as `quant`, streamed from storage (`--stream`; what a checkpoint
/// larger than the machine's memory is by default): its check is left out by default, and
/// said; with `OXINFER_GPU_CHECK_STREAMED=1` its prompt pass is compared (a sound device
/// kept, by the three criteria; a wrong one caught, and the model then on the CPU). The
/// sound device's nats and logits, the wrong one's; None where the family's tiny model
/// does not stream or the device takes no product of it streamed.
fn streamed(name: &str, dir: &Path, quant: &str) -> Option<(f64, f64, f64, f64)> {
    let name = &format!("{name} {quant} streamed");
    devcheck::set_streamed_asked(false);
    let before = products();
    let e = load_streamed(dir, quant);
    if e.info().streamed_bytes == 0 {
        eprintln!("[{name}: this family's tiny model is not streamed]");
        return None;
    }
    let why = e.info().device_check.clone().unwrap_or_default();
    assert!(
        why.starts_with("left out") && why.contains("streamed from storage") && why.contains("OXINFER_GPU_CHECK_STREAMED=1"),
        "{name}: a streamed load's check by default: {why:?}"
    );
    assert_eq!(products(), before, "{name}: a check left out ran products on the device");
    assert!(e.info().device.starts_with("cuda"), "{name}: {}", e.info().device);
    drop(e);

    devcheck::set_streamed_asked(true);
    let sound = load_streamed(dir, quant);
    let rows = devcheck::last_rows();
    if rows.is_empty() {
        let said = sound.info().device_check.clone().unwrap_or_default();
        assert!(said.contains("nothing compared"), "{name}: {said:?}");
        eprintln!("[{name}: the device takes no product of this tiny model streamed: {said}]");
        devcheck::set_streamed_asked(false);
        return None;
    }
    assert!(products() > before, "{name}: the check ran no product on the device");
    assert!(
        rows[0].pass == "prefill" && rows[0].exact && rows.iter().all(|d| d.ok()),
        "{name}: the comparison's rows: {rows:?}"
    );
    assert_eq!(sound.info().device_check, None, "{name}");
    assert!(!oxinfer::gpu::distrusted(), "{name}: a sound device failed the check");
    let (near, near_logits) = (rows[0].kl.max(rows[0].scaled), rows[0].logits);
    assert!(
        near < devcheck::TOLERANCE_NATS / 10.0 && near_logits < devcheck::LOGITS_TOLERANCE / 10.0,
        "{name}: a sound device is {near} nats and {near_logits} of the logits' spread from the CPU"
    );
    oxinfer::gpu::inject_wrong(true);
    let e = load_streamed(dir, quant);
    let rows = devcheck::last_rows();
    assert!(rows.len() == 1 && !rows[0].ok(), "{name}: a wrong device's rows: {rows:?}");
    let (far, far_logits) = (rows[0].kl.max(rows[0].scaled), rows[0].logits);
    assert!(
        far > 2.0 * devcheck::TOLERANCE_NATS && far_logits > 3.0 * devcheck::LOGITS_TOLERANCE,
        "{name}: a wrong device is only {far} nats and {far_logits} of the logits' spread from the CPU"
    );
    assert!(oxinfer::gpu::distrusted(), "{name}: the load's check did not catch the device");
    assert!(e.info().device.starts_with("cpu (cuda"), "{name}: {}", e.info().device);
    drop((e, sound));
    oxinfer::gpu::inject_wrong(false);
    oxinfer::gpu::trust_again();
    devcheck::set_streamed_asked(false);
    eprintln!("[{name}: sound {near:.5} nats, logits {near_logits:.6} of their spread; wrong {far:.2}, logits {far_logits:.2}]");
    Some((near, near_logits, far, far_logits))
}

fn products() -> u64 {
    oxinfer::gpu::device_products().expect("CUDA counts its products")
}

fn passes() -> u64 {
    oxinfer::gpu::device_passes().expect("CUDA counts its passes")
}

/// The family at `dir`, loaded as `quant`, on a sound device and on a wrong one: the sound
/// device's distance from the CPU in the check's pass (nats) and the wrong one's, then the
/// same two with the logits brought to the reference spread (the check's second criterion).
fn family(name: &str, dir: &Path, quant: &str) -> (f64, f64, f64, f64) {
    let name = &format!("{name} {quant}");
    // A sound device: the load's check ran products on it, and kept it.
    let (before, plans) = (products(), passes());
    let mut sound = load(dir, quant);
    assert!(products() > before, "{name}: the load's check ran no product on the device");
    // (Mistral 5 has the products of its one-token steps on the device too, since December
    // 2026: its load compares a step after the prompt pass, and a comparison of the short
    // prompt finds its steps on the device, `tests/cuda_mistral5_steps_check.rs`. Until
    // this test knew, it failed on that family.)
    let steps = name.starts_with("mistral5");
    // (On unified memory, that is: a card with memory of its own, an RTX 5080, takes none
    // of the tiny model's steps, and the load's check is the prompt pass alone there.)
    let kinds = devcheck::last_passes().iter().map(|k| k.0).collect::<Vec<_>>();
    assert!(
        kinds == ["prefill"] || (steps && kinds == ["prefill", "step"]),
        "{name}: the load's check: {kinds:?}"
    );
    let load_rows = devcheck::last_rows();
    let load_row = load_rows.first().expect("a row");
    // (The third criterion, of the pass whose reference is the CPU's exact products: the
    // logits themselves, a tenth of their tolerance at most.)
    assert!(
        load_row.pass == "prefill" && load_row.exact && load_row.logits < devcheck::LOGITS_TOLERANCE / 10.0,
        "{name}: a sound device's logits are {} of their spread from the CPU's: {load_row:?}",
        load_row.logits
    );
    assert_eq!(passes(), plans, "{name}: a decode plan ran for a family that has none");
    assert!(!oxinfer::gpu::distrusted(), "{name}: a sound device failed the load's check");
    assert!(sound.info().device.starts_with("cuda"), "{name}: {}", sound.info().device);
    assert_eq!(
        sound.info().device_check,
        None,
        "{name}: a check that compared says nothing of itself"
    );
    let sentence = sound.check_ids(devcheck::PROMPT).unwrap();
    assert!((4..MIN_T).contains(&sentence.len()), "{name}: {} tokens", sentence.len());
    // On unified memory Mistral 5 can run the short prompt's steps on the GPU. Only
    // when the device does no work there does this repeat the load's long prompt pass.
    let rows = sound.device_check(&sentence, 2).unwrap();
    assert!(
        (steps || (rows.len() == 1 && rows[0].pass == "prefill")) && !rows.is_empty() && rows.iter().all(|d| d.ok()),
        "{name}: the comparison's rows: {rows:?}"
    );
    let comparisons = load_rows.iter().chain(&rows);
    let near = comparisons.clone().map(|d| d.kl).fold(0.0, f64::max);
    let near_rel = comparisons.map(|d| d.scaled).fold(0.0, f64::max);
    // (And by the second criterion: 0.00000 too.)
    assert!(
        near_rel < devcheck::TOLERANCE_NATS / 10.0,
        "{name}: a sound device is {near_rel} nats from the CPU at the reference spread"
    );
    // (A tenth of the tolerance at most: 0.00000 on each of them on an RTX 5080.)
    assert!(
        near < devcheck::TOLERANCE_NATS / 10.0,
        "{name}: a sound device is {near} nats from the CPU"
    );
    let report = devcheck::report(&sound).unwrap();
    assert!(report.1 && report.0.contains("agrees with the CPU"), "{name}: {}", report.0);
    // The report describes the long prompt when only that pass ran on the device.
    assert!(
        steps || (report.0.contains("as one prompt pass") && !report.0.contains("the last 4 as decode steps")),
        "{name}: {}",
        report.0
    );
    let below = sound.info().vocab_size.min(200) as u32;
    let ids: Vec<u32> = (0..MIN_T as u32 + 28).map(|i| 3 + (i * 37 + 9) % (below - 3)).collect();
    let before = products();
    sound.next_logits_ids(std::slice::from_ref(&ids)).unwrap();
    assert!(
        products() > before,
        "{name}: a prompt of {} tokens ran no product on the device",
        ids.len()
    );
    let want = oxinfer::gpu::on_cpu(|| load(dir, quant).next_logits_ids(std::slice::from_ref(&ids)).unwrap());

    // A device whose products come back wrong: the doctor's report says so, the load's check
    // takes it out of use, and the engine computes on the CPU, bit for bit.
    oxinfer::gpu::inject_wrong(true);
    let rows = sound.device_check(&sentence, 2).unwrap();
    assert!(
        (steps || rows.len() == 1) && rows.iter().any(|d| !d.ok()),
        "{name}: a wrong device's rows: {rows:?}"
    );
    let report = devcheck::report(&sound).unwrap();
    assert!(
        !report.1 && report.0.contains("DIFFERENT") && report.0.contains("does NOT compute"),
        "{name}: {}",
        report.0
    );
    let mut e = load(dir, quant);
    // Measure the injected fault on the load's actual long prompt. On a Spark the
    // separate short Mistral 5 comparison above catches the fault at 0.34 nats, but
    // never exercises the long pass (over 17 nats on the same device).
    let wrong = devcheck::last_rows();
    let row = wrong.first().expect("a wrong device's prefill");
    assert!(
        row.pass == "prefill" && row.pos == load_row.pos && row.exact && !row.ok(),
        "{name}: a wrong device's load: {wrong:?}"
    );
    let (far, far_rel) = (row.kl, row.scaled);
    assert!(
        far_rel >= far,
        "{name}: {far_rel} nats at the reference spread, {far} as the logits are"
    );
    assert!(
        far > 2.0 * devcheck::TOLERANCE_NATS,
        "{name}: a wrong device is only {far} nats from the CPU"
    );
    assert!(oxinfer::gpu::distrusted(), "{name}: the load's check did not catch the device");
    assert!(e.info().device.starts_with("cpu (cuda"), "{name}: {}", e.info().device);
    let w = oxinfer::gpu::warnings();
    assert!(
        w.iter().any(|w| w.contains("does not compute") && w.contains("self-check")),
        "{name}: {w:?}"
    );
    assert!(
        e.next_logits_ids(std::slice::from_ref(&ids)).unwrap() == want,
        "{name}: not the CPU's bits"
    );
    // (So does a model loaded before it was found out.)
    assert!(
        sound.next_logits_ids(std::slice::from_ref(&ids)).unwrap() == want,
        "{name}: the model loaded before is not on the CPU"
    );
    drop((e, sound));
    oxinfer::gpu::inject_wrong(false);
    oxinfer::gpu::trust_again();
    eprintln!("[{name}: sound {near:.5} nats from the CPU's ({near_rel:.5} at the reference spread), wrong {far:.2} ({far_rel:.2})]");
    (near, far, near_rel, far_rel)
}

#[test]
fn the_families_without_a_decode_plan_are_checked_by_their_prompt_products() {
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
    let base = oxinfer::testdir::path("cuda-products-check");
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();
    // (`OXINFER_TEST_FAMILY=name` or `name:format`: that one alone, to measure with.)
    let only = std::env::var("OXINFER_TEST_FAMILY").ok();
    let (only, format) = match only.as_deref().map(|o| o.split_once(':').unwrap_or((o, ""))) {
        Some((name, format)) => (Some(name), Some(format).filter(|f| !f.is_empty())),
        None => (None, None),
    };
    let wanted = |name: &str| only.is_none_or(|o| o == name);
    let seen = std::cell::RefCell::new(Vec::new());
    // (The loads of each family streamed from storage whose check compared.)
    let streamed_seen = std::cell::Cell::new(0usize);
    let run = |name: &str, dir: &Path, quants: &[&str]| {
        for q in quants.iter().filter(|q| format.is_none_or(|f| f == **q)) {
            let got = family(name, dir, q);
            seen.borrow_mut().push((format!("{name} {q}"), got));
            streamed_seen.set(streamed_seen.get() + usize::from(streamed(name, dir, q).is_some()));
        }
    };
    let all = ["bf16", "q8", "q4"];

    // Mistral 5 (`tests/cuda_mistral5.rs`'s widths): float32 products, the CPU's bits.
    if wanted("mistral5") {
        let dir = base.join("mistral5");
        let mut p = oxinfer::mistral5::tiny::tiny_params(
            oxinfer::mistral5::tiny::TINY_VOCAB,
            json!({"dim": 64, "head_dim": 16, "hidden_dim": 128, "max_position_embeddings": 4096}),
        );
        p["moe"]["expert_hidden_dim"] = json!(128);
        p["moe"]["expert_latent_dim"] = json!(64);
        p["gdp"]["qk_head_dim"] = json!(32);
        p["gdp"]["v_head_dim"] = json!(32);
        oxinfer::mistral5::tiny::write_tiny(&dir, &p).unwrap();
        // A checkpoint streamed from storage: its check is left out, and the load says so
        // on stderr and in what a server reports of the model (`Info::device_check`).
        {
            let before = products();
            let mut o = EngineOptions::default();
            o.set("device", "auto").unwrap();
            o.set("stream", "on").unwrap();
            o.prompt_cache = None;
            let e = Engine::load(dir.to_str().unwrap(), &o).unwrap();
            let why = e.info().device_check.clone().unwrap_or_default();
            assert!(
                why.starts_with("left out") && why.contains("streamed from storage"),
                "a streamed load's check: {why:?}"
            );
            assert_eq!(products(), before, "a check left out ran products on the device");
            assert!(e.info().device.starts_with("cuda"), "{}", e.info().device);
        }
        run("mistral5", &dir, &["bf16"]);
        // (Its steps on the device are float products in another order than the host's:
        // 3e-13 nats on a DGX Spark, where the prompt pass alone was the CPU's bits.)
        assert!(
            seen.borrow().last().unwrap().1.0 < 1e-9,
            "mistral5: not the CPU's products: {seen:?}"
        );
    }
    if wanted("mistral4") {
        let dir = base.join("mistral4");
        oxinfer::mistral4::tiny::write_tiny(
            &dir,
            json!({"hidden_size": 64, "intermediate_size": 128, "moe_intermediate_size": 64, "kv_lora_rank": 32, "v_head_dim": 32}),
        )
        .unwrap();
        run("mistral4", &dir, &all);
    }
    for flash in [true, false] {
        let name = if flash { "glm5-flash" } else { "glm5" };
        if wanted(name) {
            let dir = base.join(name);
            oxinfer::glm5::tiny::write_engine_model_with(
                &dir,
                flash,
                json!({"hidden_size": 64, "intermediate_size": 128, "moe_intermediate_size": 64, "q_lora_rank": 64, "kv_lora_rank": 32}),
            );
            run(name, &dir, &all);
        }
    }
    // GLM-5.4: the loop (two cycles), its damp gates, the second cycle's two banks.
    if wanted("glm54") {
        let dir = base.join("glm54");
        oxinfer::glm5::tiny::write_engine_loop_model_with(
            &dir,
            json!({"hidden_size": 64, "intermediate_size": 128, "moe_intermediate_size": 64, "q_lora_rank": 64, "kv_lora_rank": 32}),
        );
        run("glm54", &dir, &all);
    }
    if wanted("longcat") {
        let dir = base.join("longcat");
        oxinfer::longcat::tiny::write_engine_model_with(
            &dir,
            json!({"hidden_size": 64, "ffn_hidden_size": 128, "expert_ffn_hidden_size": 64, "q_lora_rank": 64, "kv_lora_rank": 32}),
        );
        run("longcat", &dir, &all);
    }
    if wanted("kimi") {
        let dir = base.join("kimi");
        oxinfer::kimi::tiny::write_engine_model_with(
            &dir,
            json!({"hidden_size": 64, "intermediate_size": 128, "moe_intermediate_size": 64, "routed_expert_hidden_size": 64, "q_lora_rank": 64, "kv_lora_rank": 32}),
        );
        run("kimi", &dir, &all);
    }
    if wanted("ripple") {
        let dir = base.join("ripple");
        oxinfer::ripple::tiny::write_engine_model_with(
            &dir,
            json!({"hidden_size": 64, "intermediate_size": 128, "num_attention_heads": 8, "num_key_value_heads": 4, "head_dim": 16}),
        );
        run("ripple", &dir, &all);
    }
    if wanted("raon") {
        let dir = base.join("raon");
        oxinfer::raon::tiny::write_engine_model_with(
            &dir,
            json!({"hidden_size": 64, "intermediate_size": 128, "q_lora_rank": 64, "kv_lora_rank": 32}),
        );
        run("raon", &dir, &all);
    }
    for v41 in [false, true] {
        let name = if v41 { "deepseek-v41" } else { "deepseek-v4" };
        if wanted(name) {
            let dir = base.join(name);
            oxinfer::deepseek4::tiny::write_chat(
                &dir,
                v41,
                json!({"hidden_size": 64, "moe_intermediate_size": 64, "q_lora_rank": 64}),
            )
            .unwrap();
            run(name, &dir, &all);
        }
    }

    assert!(!oxinfer::gpu::distrusted());
    assert!(
        only.is_some() || streamed_seen.get() > 0,
        "no family's streamed check compared anything"
    );
    eprintln!("[{} streamed loads compared]", streamed_seen.get());
    eprintln!(
        "[sound and wrong, nats, then sound and wrong at the reference spread, by family and format: {:.5?}]",
        seen.borrow()
    );
    std::fs::remove_dir_all(&base).ok();
}
