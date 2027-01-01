//! The load's device self-check on CUDA where the device takes a model's products of longer
//! prompt passes only (a floor in multiply-adds a product that the passes of 32 and 64 tokens
//! are under), and the shorter passes, which the host computes whole, take longer than a load
//! gives them to find that out (`devcheck::PRODUCTS_BUDGET`; here a budget of nothing).
//!
//! - A checkpoint streamed from storage whose check was asked for
//!   (`OXINFER_GPU_CHECK_STREAMED=1`) goes on to the pass the device takes products of, and
//!   compares it: a sound device is kept, a wrong one caught. Until December 2026 the load
//!   stopped after its first pass and said that no pass of up to 128 tokens had sent the
//!   device a product: Inkling-2-Mini UD-IQ1_S streamed on a DGX Spark, whose 32 tokens take
//!   the host 1 s and whose products the device takes from 128 tokens on, was loaded
//!   unchecked with the switch on, the injected fault with it.
//! - A load that does stop says how far it went (32 tokens here), not 128.
//!
//! Skipped without an NVIDIA GPU. Its own test binary: it sets the device's floors for a
//! product before the backend reads them.

#![cfg(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32"))))]

mod isolate;

use oxinfer::devcheck;
use oxinfer::engine::{Engine, EngineOptions};
use std::path::Path;

fn load(dir: &Path, stream: bool) -> Engine {
    let mut o = EngineOptions::default();
    o.set("device", "auto").unwrap();
    o.set("lookup", "0").unwrap();
    o.set("stream", if stream { "on" } else { "off" }).unwrap();
    o.set("mtp", "0").unwrap();
    o.prompt_cache = None;
    Engine::load(dir.to_str().unwrap(), &o).unwrap_or_else(|e| panic!("{}: {e:#}", dir.display()))
}

#[test]
fn an_asked_for_streamed_check_reaches_the_pass_the_device_takes() {
    // The tiny dense Qwen3's largest products are 512 by 256: 2 * t * 512 * 256 multiply-adds
    // reach 3e7 from 115 tokens on, so the passes of 32 and 64 tokens are the host's whole
    // and the pass of 128 sends the device its MLPs.
    // SAFETY: the only test of this binary, nothing else runs yet.
    unsafe {
        std::env::set_var("OXINFER_CUDA_MIN_T", "32");
        std::env::set_var("OXINFER_CUDA_MIN_FLOPS", "3e7");
    }
    let pref = oxinfer::platform::DevicePref::Gpu(oxinfer::platform::GpuKind::Cuda);
    let Ok(Some(_)) = oxinfer::gpu::init(&oxinfer::platform::detect(), pref) else {
        eprintln!("no CUDA device: skipped");
        return;
    };
    // Exercise individual products even on integrated GPUs that can run
    // the entire streamed model on the device from the very first pass.
    oxinfer::gpu::set_stream_decode(Some(false));
    let base = oxinfer::testdir::path("cuda-check-reach");
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();
    let dir = base.join("qwen3");
    oxinfer::qwen::tiny::write_dense_device(&dir, false).unwrap();
    let products = || oxinfer::gpu::device_products().expect("CUDA counts its products");

    // With the time a load has: the passes of 32 and 64 tokens find nothing, the pass of
    // 128 is compared.
    devcheck::set_streamed_asked(true);
    let before = products();
    let e = load(&dir, true);
    assert!(e.info().streamed_bytes > 0, "not streamed");
    let rows = devcheck::last_rows();
    assert!(
        rows.len() == 1 && rows[0].pass == "prefill" && rows[0].pos == 127 && rows[0].ok() && products() > before,
        "the comparison's rows: {rows:?}, {:?}",
        e.info().device_check
    );
    drop(e);

    // Without it (the first pass alone is over the budget): the same pass, compared.
    devcheck::set_products_budget(Some(std::time::Duration::ZERO));
    let e = load(&dir, true);
    let rows = devcheck::last_rows();
    assert!(
        rows.len() == 1 && rows[0].pos == 127 && rows[0].ok() && e.info().device_check.is_none(),
        "with no time for the shorter passes: {rows:?}, {:?}",
        e.info().device_check
    );
    assert!(!oxinfer::gpu::distrusted());
    drop(e);
    // And a wrong device is caught there.
    oxinfer::gpu::inject_wrong(true);
    let e = load(&dir, true);
    let rows = devcheck::last_rows();
    assert!(rows.len() == 1 && !rows[0].ok(), "a wrong device's rows: {rows:?}");
    assert!(
        oxinfer::gpu::distrusted() && e.info().device.starts_with("cpu (cuda"),
        "{}",
        e.info().device
    );
    drop(e);
    oxinfer::gpu::inject_wrong(false);
    oxinfer::gpu::trust_again();
    devcheck::set_streamed_asked(false);

    // A family compared by its products whose load does stop (its weights are in memory;
    // the switch is not its matter) says how far it went. The tiny Mistral Large 4's
    // products are under the floor at every length: 128 tokens with the time, 32 without.
    let dir = base.join("mistral4");
    oxinfer::mistral4::tiny::write_tiny(
        &dir,
        serde_json::json!({"hidden_size": 64, "intermediate_size": 128, "moe_intermediate_size": 64, "kv_lora_rank": 32, "v_head_dim": 32}),
    )
    .unwrap();
    for (budget, tokens) in [(Some(std::time::Duration::ZERO), 32), (None, 128)] {
        devcheck::set_products_budget(budget);
        let e = load(&dir, false);
        let said = e.info().device_check.clone().unwrap_or_default();
        assert!(
            devcheck::last_rows().is_empty()
                && said.contains("nothing compared")
                && said.contains(&format!("of up to {tokens} tokens"))
                && said.contains("oxinfer doctor"),
            "a load with a budget of {budget:?}: {said:?}"
        );
    }
    devcheck::set_products_budget(None);
    std::fs::remove_dir_all(&base).ok();
}
