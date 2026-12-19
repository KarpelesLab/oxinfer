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
//! - the NVFP4 layout as a user loads it (the quantizer's switch off): its plans are
//!   declined and its passes are the host's, which send the device nothing; the CPU's
//!   logits. (With the switch on a plan does take it, its matrices as half-precision
//!   values, and is 1.9 of 3.9 away.)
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
        &|i| {
            // The second checkpoint alone with the quantizer in its plans and exact products;
            // the third as a user loads it. SAFETY: the only test of this binary, and its
            // passes have returned when this runs.
            oxinfer::gpu::set_exact(i == 1);
            if i == 1 {
                unsafe { std::env::set_var("OXINFER_METAL_NVFP4_ACT", "1") };
            } else {
                unsafe { std::env::remove_var("OXINFER_METAL_NVFP4_ACT") };
            }
        },
    );
    assert!(oxinfer::gpu::metal_passes() > before, "nothing ran on the device");
    let said = oxinfer::gpu::warnings();
    assert!(
        !said.iter().any(|w| w.contains("NVFP4ACT") || w.contains("dec_nvfp4_act")),
        "the quantizer's kernels did not compile: {said:?}"
    );
}
