//! Muse Glimmer on Metal, on its tiny checkpoints (`tests/glimmer_device`):
//!
//! - bf16: decode plans on the device, the CPU's logits within half precision's rounding
//!   (2.2e-2 of 4.5 on an M3 Ultra, one near tie of 104 best tokens going the other way);
//! - bf16 with the NVFP4 release's activation scales: the plans hold the quantizer of the
//!   MLPs' inputs (`dec_nvfp4_act`, `src/metal_nvfp4_act.metal`), which this test switches on
//!   (`OXINFER_METAL_NVFP4_ACT=1`), with exact products (`oxinfer::gpu::set_exact`): the
//!   quantizer is not continuous, and with half-precision operands before it the tiny model
//!   is 1.5 of 3.8 away, with exact ones 2e-6 (the kernel itself is the CPU's function bit
//!   for bit: `metal::decode::tests::dec_nvfp4_act_is_the_definition`);
//! - the NVFP4 layout: Metal's plans take no NVFP4 matrix (no matrix-vector kernel), so the
//!   passes are the host's, which ask for exact products themselves; the CPU's logits.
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
    if std::env::var("OXINFER_METAL_GLIMMER_TEST").is_ok_and(|v| v == "1") {
        // SAFETY: the only test of this binary, nothing else runs yet.
        unsafe { std::env::set_var("OXINFER_METAL_NVFP4_ACT", "1") };
    } else {
        eprintln!("set OXINFER_METAL_GLIMMER_TEST=1 to run it");
        return;
    }
    let pref = oxinfer::platform::DevicePref::Gpu(oxinfer::platform::GpuKind::Metal);
    let Ok(Some(_)) = oxinfer::gpu::init(&oxinfer::platform::detect(), pref) else {
        eprintln!("no Metal device: skipped");
        return;
    };
    let before = oxinfer::gpu::metal_passes();
    glimmer_device::run(
        "metal-glimmer",
        [Plans::Device, Plans::Device, Plans::Any],
        [2.5e-2, 1e-4, 1e-4],
        &|i| oxinfer::gpu::set_exact(i == 1),
    );
    assert!(oxinfer::gpu::metal_passes() > before, "nothing ran on the device");
    let said = oxinfer::gpu::warnings();
    assert!(
        !said.iter().any(|w| w.contains("NVFP4ACT") || w.contains("dec_nvfp4_act")),
        "the quantizer's kernels did not compile: {said:?}"
    );
}
