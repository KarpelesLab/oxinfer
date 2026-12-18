//! The load's device self-check on the families without a decode plan on Metal (Mistral 5,
//! Mistral Large 4, GLM-5.3 and GLM-5.3-Flash, LongCat, Kimi, Ripple, Raon, DeepSeek V4), on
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

fn load(dir: &Path) -> Engine {
    let mut o = EngineOptions::default();
    o.set("device", "auto").unwrap();
    o.set("lookup", "0").unwrap();
    o.prompt_cache = None;
    Engine::load(dir.to_str().unwrap(), &o).unwrap_or_else(|e| panic!("{}: {e:#}", dir.display()))
}

/// The family at `dir` on a sound device and on a wrong one. False when the device takes
/// none of its products (said by the probe), after holding the check to an empty comparison.
fn family(name: &str, dir: &Path) -> bool {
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
        return false;
    };
    // The load's check: the long prompt pass alone, on the device.
    assert!(
        w.load.len() == 1 && w.load[0].0 == "prefill" && w.load[0].1 > 0,
        "{name}: the load's check ran {:?}",
        w.load
    );
    for (k, has, caught, far) in &w.kinds {
        if *k == "prefill" {
            assert!(*has && *caught, "{name}: a wrong prompt pass is not caught ({far} nats): {w:?}");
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
    if name == "mistral5" && oxinfer::gpu::metal_half_gemms_without_units() {
        assert!(
            far < 1e-3,
            "{name}: the sound device's float32 products are {far} from the CPU's logits in the load's check: {w:?}"
        );
    }
    assert!(w.exact, "{name}: out of use, its logits are not a CPU load's bit for bit");
    true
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

    // Mistral 5, at widths in multiples of the device's tiles of 64 outputs and 32 inputs
    // (`tests/metal_mistral5.rs`).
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
    assert!(
        family("mistral5", &dir),
        "mistral5: the device ran none of the check's prompt passes"
    );

    // Mistral Large 4, as wide.
    let dir = base.join("mistral4");
    oxinfer::mistral4::tiny::write_tiny(
        &dir,
        json!({"hidden_size": 64, "intermediate_size": 128, "moe_intermediate_size": 64, "kv_lora_rank": 32, "v_head_dim": 32}),
    )
    .unwrap();
    assert!(
        family("mistral4", &dir),
        "mistral4: the device ran none of the check's prompt passes"
    );

    // The other families without a decode plan on Metal, as wide (the widths of
    // `tests/cuda_products_check.rs`): GLM-5.3-Flash and GLM-5.3, LongCat, Kimi, Ripple,
    // Raon, DeepSeek V4 (V4.1 has its plan here: `tests/metal_families.rs`).
    for flash in [true, false] {
        let name = if flash { "glm5-flash" } else { "glm5" };
        let dir = base.join(name);
        oxinfer::glm5::tiny::write_engine_model_with(
            &dir,
            flash,
            json!({"hidden_size": 64, "intermediate_size": 128, "moe_intermediate_size": 64, "q_lora_rank": 64, "kv_lora_rank": 32}),
        );
        assert!(family(name, &dir), "{name}: the device ran none of the check's prompt passes");
    }
    let dir = base.join("longcat");
    oxinfer::longcat::tiny::write_engine_model_with(
        &dir,
        json!({"hidden_size": 64, "ffn_hidden_size": 128, "expert_ffn_hidden_size": 64, "q_lora_rank": 64, "kv_lora_rank": 32}),
    );
    assert!(family("longcat", &dir), "longcat: the device ran none of the check's prompt passes");
    let dir = base.join("kimi");
    oxinfer::kimi::tiny::write_engine_model_with(
        &dir,
        json!({"hidden_size": 64, "intermediate_size": 128, "moe_intermediate_size": 64, "routed_expert_hidden_size": 64, "q_lora_rank": 64, "kv_lora_rank": 32}),
    );
    assert!(family("kimi", &dir), "kimi: the device ran none of the check's prompt passes");
    let dir = base.join("ripple");
    oxinfer::ripple::tiny::write_engine_model_with(
        &dir,
        json!({"hidden_size": 64, "intermediate_size": 128, "num_attention_heads": 8, "num_key_value_heads": 4, "head_dim": 16}),
    );
    assert!(family("ripple", &dir), "ripple: the device ran none of the check's prompt passes");
    let dir = base.join("raon");
    oxinfer::raon::tiny::write_engine_model_with(
        &dir,
        json!({"hidden_size": 64, "intermediate_size": 128, "q_lora_rank": 64, "kv_lora_rank": 32}),
    );
    assert!(family("raon", &dir), "raon: the device ran none of the check's prompt passes");
    let dir = base.join("deepseek-v4");
    oxinfer::deepseek4::tiny::write_chat(
        &dir,
        false,
        json!({"hidden_size": 64, "moe_intermediate_size": 64, "q_lora_rank": 64}),
    )
    .unwrap();
    assert!(
        family("deepseek-v4", &dir),
        "deepseek-v4: the device ran none of the check's prompt passes"
    );

    // As it is written for the library's tests (32 wide: no product of it has a kernel on
    // the device): nothing is compared, and nothing is reported as compared.
    let dir = base.join("mistral4-narrow");
    oxinfer::mistral4::tiny::write_tiny(&dir, json!({})).unwrap();
    assert!(
        !family("mistral4-narrow", &dir),
        "mistral4-narrow: a product without a kernel ran on the device"
    );

    assert!(!oxinfer::gpu::distrusted());
    std::fs::remove_dir_all(&base).ok();
}
