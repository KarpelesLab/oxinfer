//! The load's device self-check on the families without a decode plan on Metal (Mistral
//! Large 4, GLM-5.3 and GLM-5.3-Flash, LongCat, Kimi, Ripple, Raon, DeepSeek V4), on
//! their tiny checkpoints: one-token steps and short prompt passes are
//! the host's there, and the device takes the matrix products of a prompt's longer passes.
//! The check's sentence and its decode steps therefore run nothing on the device, and until
//! December 2026 the check compared the CPU with itself and kept a device it had not used.
//!
//! - the load's check goes on to a prompt pass long enough for the device's products
//!   (`oxinfer::devcheck::PRODUCT_TOKENS`: counted, `oxinfer::gpu::metal_passes`) and
//!   compares that one: a single row of kind `prefill`, and none of a prompt or a step that
//!   the host computed twice;
//! - a sound device is kept and `oxinfer doctor`'s report agrees; a device that computes
//!   something else (`oxinfer::gpu::inject_wrong`, `OXINFER_METAL_WRONG=1`) is caught at
//!   the load, taken out of use, and the model then computes what a load on the CPU does,
//!   bit for bit;
//! - a model whose passes the device takes at no length of the check's is compared with
//!   nothing: no rows, rather than the CPU's against the CPU's.
//!
//! Mistral 5 is here too, with what changed for it on December 19: its steps are command
//! buffers of its own on the device, so its check has steps and its comparison the prompt,
//! the steps and the batched rows, each of them caught on a wrong device.
//!
//! Each family in each of the formats its weights are loaded in (bf16, `q8`, `q4`; Mistral 5
//! in bf16 alone), as `tests/cuda_products_check.rs` on CUDA: the sound device's distance
//! from the CPU in the check's pass and the wrong one's are printed per family and format,
//! and held to a tenth of the tolerance and to twice it.
//!
//! Its own test binary: it installs the process-wide GPU backend, takes it out of use and
//! sets the floor of a product in tokens (`OXINFER_METAL_MIN_T`: the tiny models' products
//! are far below the size a device takes them from).

#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

mod isolate;

use oxinfer::devcheck::{self, probe};
use oxinfer::engine::{Engine, EngineOptions};
use serde_json::json;
use std::path::Path;

/// The floor of this binary's device products, in rows: above the tiny tokenizers' count of
/// the check's sentence (59 bytes for Mistral Large 4's, whose routed experts' products have
/// two rows a token: 114), so that its prompt pass is the host's as a real model's 13 tokens
/// are under Metal's 16, and within the check's longest pass (128 tokens).
const MIN_T: usize = 125;

fn load(dir: &Path, quant: &str) -> Engine {
    let mut o = EngineOptions::default();
    o.set("device", "auto").unwrap();
    o.set("lookup", "0").unwrap();
    o.set("quant", quant).unwrap();
    o.prompt_cache = None;
    Engine::load(dir.to_str().unwrap(), &o).unwrap_or_else(|e| panic!("{}: {e:#}", dir.display()))
}

/// The family at `dir`, loaded as `quant`, on a sound device and on a wrong one: the sound
/// device's distance from the CPU in the check's pass (nats) and the wrong one's. None when
/// the device takes none of its products (said by the probe), after holding the check to an
/// empty comparison.
fn family(family: &str, dir: &Path, quant: &str) -> Option<(f64, f64)> {
    let name = &format!("{family} {quant}");
    let load = |dir: &Path| load(dir, quant);
    let below = load(dir).info().vocab_size.min(200) as u32;
    let sentence = load(dir).check_ids(devcheck::PROMPT).unwrap();
    assert!(
        (4..MIN_T).contains(&sentence.len()),
        "{name}: the check's sentence is {} tokens: not a prompt under the floor of {MIN_T}",
        sentence.len()
    );
    // (More tokens than the floor: the logits the probe reads must be the device's.)
    let ids: Vec<u32> = (0..MIN_T as u32 + 28).map(|i| 3 + (i * 37 + 9) % (below - 3)).collect();
    let Some(w) = probe::wrong_device(name, &|| load(dir), &ids, &[]) else {
        // Nothing of the model goes to the device: nothing is compared, and nothing is
        // reported as compared.
        let e = load(dir);
        let rows = e.device_check(&sentence, 2).unwrap();
        assert!(rows.is_empty(), "{name}: rows of a device that ran nothing: {rows:?}");
        let (report, _) = devcheck::report(&e).unwrap();
        assert!(report.contains("nothing to compare"), "{name}: {report}");
        return None;
    };
    // Mistral 5 has had its steps on the device since December 19 (`mistral5_gpu.rs`): its
    // check is a prompt pass and steps on the device, and the comparison has the prompt, the
    // steps and the batched rows, each caught when wrong.
    let planned = family == "mistral5";
    // The load's check: the long prompt pass alone, on the device (and steps, where the
    // device runs them).
    assert!(
        !w.load.is_empty()
            && w.load[0].0 == "prefill"
            && w.load.iter().all(|x| x.1 > 0 && (x.0 == "prefill" || (planned && x.0 == "step")))
            && (w.load.len() == 1) != planned,
        "{name}: the load's check ran {:?}",
        w.load
    );
    let mut wrong = 0.0;
    for (k, has, caught, far) in &w.kinds {
        if planned {
            // (The check's short prompt is the device's only where it reads the release's
            // routed experts in place: its products are under the floor here as a real
            // model's 13 tokens are under Metal's 16.)
            if matches!(*k, "step" | "rows") {
                assert!(*has && *caught, "{name}: wrong {k} passes are not caught ({far} nats): {w:?}");
                wrong = if *k == "step" { *far } else { wrong };
            }
        } else if *k == "prefill" {
            assert!(*has && *caught, "{name}: a wrong prompt pass is not caught ({far} nats): {w:?}");
            wrong = *far;
        } else {
            // (Rows the host computed on both sides would say "sound" of a device nobody
            // asked.)
            assert!(
                !has,
                "{name}: the comparison has rows of the {k} passes, which are the host's: {w:?}"
            );
        }
    }
    // Logit by logit, where the family's products on this GPU are the float32 ones, the
    // CPU's GEMM (Mistral 5 on a GPU without matrix units: 0 on an M3 Ultra). The
    // half-precision ones (Mistral Large 4: 0.013 there) are held to the check's own
    // tolerance by the probe, as a load holds them.
    let far = w.sound.iter().fold(0f64, |m, x| m.max(x.1));
    if family == "mistral5" && oxinfer::gpu::metal_half_gemms_without_units() {
        assert!(
            far < 1e-3,
            "{name}: the sound device's float32 products are {far} from the CPU's logits in the load's check: {w:?}"
        );
    }
    assert!(w.exact, "{name}: out of use, its logits are not a CPU load's bit for bit");
    // The divergence alone (the probe's figure is the larger of it and of a logit's
    // difference): one row, of the long prompt pass.
    let rows = load(dir).device_check(&sentence, 2).unwrap();
    assert!(
        match planned {
            false => rows.len() == 1 && rows[0].pass == "prefill" && rows[0].ok(),
            true => rows.len() > 1 && rows.iter().all(|r| r.ok()) && rows.iter().any(|r| r.pass == "step"),
        },
        "{name}: the comparison's rows: {rows:?}"
    );
    let sound = rows.iter().fold(0f64, |m, r| m.max(r.kl));
    eprintln!("[{name}: sound {sound:.5} nats from the CPU's, wrong {wrong:.2}]");
    // A tenth of the tolerance at most for a sound device, twice it at least for a wrong
    // one (on an M3 Ultra: 0.00053 at most, Mistral Large 4 in q8, and 0.00001 or less for
    // every other family and format; 1.08 at least, the tiny Kimi's flat distributions in
    // q8, the others 4.65 and more).
    assert!(
        sound < devcheck::TOLERANCE_NATS / 10.0,
        "{name}: a sound device is {sound} nats from the CPU"
    );
    assert!(
        wrong > 2.0 * devcheck::TOLERANCE_NATS,
        "{name}: a wrong device is only {wrong} nats from the CPU"
    );
    Some((sound, wrong))
}

#[test]
fn a_family_without_a_decode_plan_is_checked_by_its_prompt_products() {
    // Before any thread of the test reads the environment.
    // SAFETY: the only test of this binary, nothing else runs yet.
    unsafe {
        std::env::set_var("OXINFER_METAL_MIN_T", MIN_T.to_string());
    }
    let Ok(Some(_)) = oxinfer::gpu::init(&oxinfer::platform::detect(), oxinfer::platform::DevicePref::Auto) else {
        eprintln!("[no GPU backend: skipped]");
        return;
    };
    let base = oxinfer::testdir::path("metal-products-check");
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
    let run = |name: &str, dir: &Path, quants: &[&str]| {
        for q in quants.iter().filter(|q| format.is_none_or(|f| f == **q)) {
            let got = family(name, dir, q).unwrap_or_else(|| panic!("{name} {q}: the device ran none of the check's prompt passes"));
            seen.borrow_mut().push((format!("{name} {q}"), got));
        }
    };
    let all = ["bf16", "q8", "q4"];

    // Mistral 5, at widths in multiples of the device's tiles of 64 outputs and 32 inputs
    // (`tests/metal_mistral5.rs`), in bf16 as it is loaded.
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
        run("mistral5", &dir, &["bf16"]);
    }

    // Mistral Large 4, as wide.
    if wanted("mistral4") {
        let dir = base.join("mistral4");
        oxinfer::mistral4::tiny::write_tiny(
            &dir,
            json!({"hidden_size": 64, "intermediate_size": 128, "moe_intermediate_size": 64, "kv_lora_rank": 32, "v_head_dim": 32}),
        )
        .unwrap();
        run("mistral4", &dir, &all);
    }

    // The other families without a decode plan on Metal, as wide (the widths of
    // `tests/cuda_products_check.rs`): GLM-5.3-Flash and GLM-5.3, LongCat, Kimi, Ripple,
    // Raon, DeepSeek V4 (V4.1 has its plan here: `tests/metal_families.rs`).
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
    if wanted("deepseek-v4") {
        let dir = base.join("deepseek-v4");
        oxinfer::deepseek4::tiny::write_chat(
            &dir,
            false,
            json!({"hidden_size": 64, "moe_intermediate_size": 64, "q_lora_rank": 64}),
        )
        .unwrap();
        run("deepseek-v4", &dir, &all);
    }

    // As it is written for the library's tests (32 wide: no product of it has a kernel on
    // the device): nothing is compared, and nothing is reported as compared.
    if only.is_none() {
        let dir = base.join("mistral4-narrow");
        oxinfer::mistral4::tiny::write_tiny(&dir, json!({})).unwrap();
        assert!(
            family("mistral4-narrow", &dir, "bf16").is_none(),
            "mistral4-narrow: a product without a kernel ran on the device"
        );
    }

    eprintln!("[sound and wrong, nats, by family and format: {:.5?}]", seen.borrow());
    assert!(!oxinfer::gpu::distrusted());
    std::fs::remove_dir_all(&base).ok();
}
