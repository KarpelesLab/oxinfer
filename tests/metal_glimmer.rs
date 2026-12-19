//! Muse Glimmer on Metal, on its tiny checkpoints (`tests/glimmer_device`):
//!
//! - bf16: decode plans on the device, the CPU's logits;
//! - bf16 with the NVFP4 release's activation scales: the plans hold the quantizer of the
//!   MLPs' inputs (`dec_nvfp4_act`, `src/metal_nvfp4_act.metal`), which this test switches on
//!   (`OXINFER_METAL_NVFP4_ACT=1`). The quantizer is not continuous: a kernel that is not
//!   `oxinfer::glimmer::nvfp4_act` bit for bit moves the logits far beyond the tolerance;
//! - the NVFP4 layout: Metal's plans take no NVFP4 matrix (no matrix-vector kernel), so the
//!   passes are the host's with the device's products; the reply must still be the CPU's.
//!
//! **Not run on a Mac yet** (written on Linux; it compiles for aarch64-apple-darwin). Until
//! it has passed there it runs only when asked: `OXINFER_METAL_GLIMMER_TEST=1`. Its own
//! test binary: it installs the process-wide GPU backend.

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
        eprintln!("not verified on a Mac yet: set OXINFER_METAL_GLIMMER_TEST=1 to run it");
        return;
    }
    let pref = oxinfer::platform::DevicePref::Gpu(oxinfer::platform::GpuKind::Metal);
    let Ok(Some(_)) = oxinfer::gpu::init(&oxinfer::platform::detect(), pref) else {
        eprintln!("no Metal device: skipped");
        return;
    };
    let before = oxinfer::gpu::metal_passes();
    // (Half-precision operands in the device's products: within 2e-2 of the largest logit.)
    glimmer_device::run("metal-glimmer", [Plans::Device, Plans::Device, Plans::Any], [2e-2; 3]);
    assert!(oxinfer::gpu::metal_passes() > before, "nothing ran on the device");
    let said = oxinfer::gpu::warnings();
    assert!(
        !said.iter().any(|w| w.contains("NVFP4ACT") || w.contains("dec_nvfp4_act")),
        "the quantizer's kernels did not compile: {said:?}"
    );
}
