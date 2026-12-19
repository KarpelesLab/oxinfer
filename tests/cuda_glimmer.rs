//! Muse Glimmer on CUDA, on its tiny checkpoints (`tests/glimmer_device`): the bf16 release's
//! layout, the NVFP4 release's (matrices read by the device's NVFP4 kernels, the MLPs' inputs
//! quantized by `dew` kind 8) and float matrices with the activation scales alone. Each must
//! run as decode plans on the device, the prompt's pass included, and give the CPU's logits
//! within 1e-4 of the largest on the precise prompt plan, which this test asks for
//! (`OXINFER_CUDA_PREFILL_PLANES=3`; the bf16 one has no planes and stays within the fast
//! prompt's rounding, 2.3e-2 of 4.5 on a DGX Spark). The default prompt plan is the fast one: on these tiny
//! random models with a quantizer its rounding becomes other codes (logits 1.8 away, 63 of
//! 104 best tokens), on the real NVFP4 weights it is within the model's own sensitivity to
//! rounding (docs/muse-glimmer.md).
//!
//! Skipped without an NVIDIA GPU. Its own test binary: it installs the process-wide GPU
//! backend.

#![cfg(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32"))))]

mod glimmer_device;
mod isolate;

use glimmer_device::Plans;

#[test]
fn glimmer_plans_on_the_device() {
    // SAFETY: the only test of this binary, nothing else runs yet.
    unsafe { std::env::set_var("OXINFER_CUDA_PREFILL_PLANES", "3") };
    let pref = oxinfer::platform::DevicePref::Gpu(oxinfer::platform::GpuKind::Cuda);
    let Ok(Some(_)) = oxinfer::gpu::init(&oxinfer::platform::detect(), pref) else {
        eprintln!("no CUDA device: skipped");
        return;
    };
    glimmer_device::run("cuda-glimmer", [Plans::Device; 3], [2e-2, 1e-4, 1e-4], &|_| {});
}
