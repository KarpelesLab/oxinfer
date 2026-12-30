//! Muse Glimmer on Metal, on its tiny checkpoints (`tests/glimmer_device`):
//!
//! - bf16: decode plans on the device, the CPU's logits within half precision's rounding
//!   (2.2e-2 of 4.5 on an M3 Ultra, one near tie of 104 best tokens going the other way);
//! - bf16 with the NVFP4 release's activation scales: the plans hold the quantizer of the
//!   MLPs' inputs (`dec_nvfp4_act`, `src/metal_nvfp4_act.metal`; the kernel is the CPU's
//!   function bit for bit, `metal::decode::tests::dec_nvfp4_act_is_the_definition`). With
//!   float32 products in the prompt passes (`OXINFER_METAL_NVFP4_PRODUCTS=float32`, set
//!   here) the tiny model is 2.8e-6 from the CPU. The quantizer is not continuous, and with
//!   the half-precision operands of the device's prompt plan, the default, a tiny random
//!   model is 1.5 to 1.9 of 3.8 away; the released weights are no further from the CPU on
//!   that plan than the CPU is from itself in passes of another length
//!   (`docs/muse-glimmer.md`), which is why it is the default;
//! - the NVFP4 layout as a user loads it: its matrices on the NVFP4 matvec kernels
//!   (`mv_NVFP4_*`, float32 products of the stored codes, scales and factor), the quantizer
//!   in its plans, float32 products in its prompt passes: 6.4e-6 of 3.9 from the CPU. Its
//!   one-token steps are the device's (one pass each, and a device that computes something
//!   else shows in them), and so is a prompt pass too short for the device to take its
//!   products (rows of the decode plan, each a step's arithmetic).
//!   `OXINFER_METAL_NVFP4_MV=0` declines its plans, and its passes are then the host's with
//!   the float32 products: the CPU's logits again. Last, the default: the prompt on the
//!   device's plan (finite logits, passes on the device; no distance is held), and the same
//!   bits from the plan a drafter's prompt runs on.
//!
//! Passes on an M3 Ultra (December 2026). Asked for with `OXINFER_METAL_GLIMMER_TEST=1`
//! until a round has seen it on more Macs. Its own test binary: it installs the
//! process-wide GPU backend.

#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

mod glimmer_device;
mod isolate;

use glimmer_device::Plans;

#[test]
fn glimmer_plans_on_the_device() {
    if !std::env::var("OXINFER_METAL_GLIMMER_TEST").is_ok_and(|v| v == "1") {
        eprintln!("set OXINFER_METAL_GLIMMER_TEST=1 to run it");
        return;
    }
    // The device takes the matrix products of a host pass from 16 tokens on whatever their
    // size, as it does those of the released weights (the tiny model's are below what it
    // asks for): so the float32 products of the NVFP4 layout's prompt passes are the
    // device's here. SAFETY: the only test of this binary, nothing else runs yet.
    unsafe { std::env::set_var("OXINFER_METAL_MIN_T", "16") };
    // (A tiny random model is held to the CPU on float32 products only: see above.)
    unsafe { std::env::set_var("OXINFER_METAL_NVFP4_PRODUCTS", "float32") };
    let pref = oxinfer::platform::DevicePref::Gpu(oxinfer::platform::GpuKind::Metal);
    let Ok(Some(_)) = oxinfer::gpu::init(&oxinfer::platform::detect(), pref) else {
        eprintln!("no Metal device: skipped");
        return;
    };
    let before = oxinfer::gpu::metal_passes();
    glimmer_device::run("metal-glimmer", [Plans::Device; 3], [2.5e-2, 1e-4, 1e-4], serde_json::json!({}));
    assert!(oxinfer::gpu::metal_passes() > before, "nothing ran on the device");
    let said = oxinfer::gpu::warnings();
    assert!(
        !said.iter().any(|w| w.contains("NVFP4") || w.contains("dec_nvfp4_act")),
        "the NVFP4 kernels did not compile: {said:?}"
    );

    // The NVFP4 layout's steps: the device's plan, then (its matvec kernels declined) the host's.
    // On f32 device copies of the caches, the CPU's sessions on the same (`gpu::on_cpu_alike`),
    // as `glimmer_device` holds the checkpoint: half rows round keys and values near a
    // boundary otherwise on each side, which the quantizer turns into other codes (where the
    // copies are half: GPUs with matrix units).
    oxinfer::gpu::set_kv_half(Some(false));
    use oxinfer::generate::TextLm;
    let dir = oxinfer::testdir::path("metal-glimmer").join("nvfp4");
    let files = oxinfer::safetensors::ModelFiles::open(&dir, true).unwrap();
    let ids: Vec<u32> = (0..48u32).map(|i| (i * 41 + 3) % 250).collect();
    let steps = || {
        let cfg = oxinfer::config::TextConfig::load(&dir).unwrap();
        let m = oxinfer::model::Model::load(cfg, &files, oxinfer::model::Quant::Bf16).unwrap();
        let mut s = m.new_session();
        // (12 tokens: fewer than the device takes products of, so rows of the decode plan;
        // then 28, a host pass with the device's float32 products.)
        let before = oxinfer::gpu::metal_passes();
        let _ = TextLm::forward_hidden_mm(&m, &mut s, &ids[..12], &[]);
        let short = oxinfer::gpu::metal_passes() - before;
        let _ = TextLm::forward_hidden_mm(&m, &mut s, &ids[12..40], &[]);
        let before = oxinfer::gpu::metal_passes();
        let l: Vec<f32> = ids[40..].iter().flat_map(|&t| TextLm::forward(&m, &mut s, &[t])).collect();
        (l, oxinfer::gpu::metal_passes() - before, short)
    };
    let far = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    let (cpu, _, _) = oxinfer::gpu::on_cpu_alike(steps);
    let (dev, ran, short) = steps();
    eprintln!(
        "nvfp4, 8 steps: {ran} passes on the device ({short} for a prompt of 12 tokens), within {:.2e} of the CPU's",
        far(&dev, &cpu)
    );
    assert!(ran >= 8, "the NVFP4 layout's steps are not the device's: {ran} passes for 8 steps");
    assert!(short >= 1, "a prompt of 12 tokens of the NVFP4 layout ran on the host");
    assert!(far(&dev, &cpu) < 1e-3);
    oxinfer::gpu::inject_wrong(true);
    let (wrong, _, _) = steps();
    oxinfer::gpu::inject_wrong(false);
    assert!(
        far(&wrong, &cpu) > 0.1,
        "a device that computes something else does not show in the steps"
    );
    // SAFETY: the only test of this binary, and its passes have returned.
    unsafe { std::env::set_var("OXINFER_METAL_NVFP4_MV", "0") };
    let (host, ran, _) = steps();
    unsafe { std::env::remove_var("OXINFER_METAL_NVFP4_MV") };
    eprintln!(
        "nvfp4 without its matvec kernels, 8 steps: {ran} passes on the device, within {:.2e} of the CPU's",
        far(&host, &cpu)
    );
    assert!(far(&host, &cpu) < 1e-3);
    // The default: the prompt on the device's plan.
    unsafe { std::env::remove_var("OXINFER_METAL_NVFP4_PRODUCTS") };
    let before = oxinfer::gpu::metal_passes();
    let (plan, ran, _) = steps();
    eprintln!(
        "nvfp4, the prompt on the device's plan: {} passes on the device, {ran} of them the 8 steps, {:.2} from the CPU's",
        oxinfer::gpu::metal_passes() - before,
        far(&plan, &cpu)
    );
    assert!(ran >= 8 && oxinfer::gpu::metal_passes() - before > ran);
    assert!(plan.iter().all(|v| v.is_finite()));
    // A drafter's prompt (the plan that copies residuals out) is the plain prompt's bits: its
    // plans compute the same norms (`pf_norm_half` is not fused in a graph with quantizers).
    // On a model 1024 wide: at 64 the fused norm's sum is the other's, bit for bit.
    use oxinfer::glimmer::tiny;
    let wide = oxinfer::testdir::path("metal-glimmer").join("nvfp4-wide");
    let over = serde_json::json!({ "hidden_size": 1024, "intermediate_size": 2048 });
    tiny::write_tiny_nvfp4(&wide, &tiny::tiny_config(tiny::TINY_VOCAB, over)).unwrap();
    let files = oxinfer::safetensors::ModelFiles::open(&wide, true).unwrap();
    let cfg = oxinfer::config::TextConfig::load(&wide).unwrap();
    let m = oxinfer::model::Model::load(cfg, &files, oxinfer::model::Quant::Bf16).unwrap();
    let before = oxinfer::gpu::metal_passes();
    let plain = TextLm::forward_hidden_mm(&m, &mut m.new_session(), &ids[..40], &[]);
    let mut feats = Vec::new();
    let drafted = oxinfer::dspark::Target::forward_feats(&m, &mut m.new_session(), &ids[..40], &[], &[1, 3, 5], &mut feats);
    assert!(oxinfer::gpu::metal_passes() - before >= 2, "the prompts did not run on the device");
    assert!(!feats.is_empty() && plain.iter().all(|v| v.is_finite()));
    assert!(
        plain == drafted,
        "a drafter's prompt is not the plain prompt's bits: {:.2e} apart",
        far(&plain, &drafted)
    );
}
