//! Muse Glimmer on CUDA, on its tiny checkpoints (`tests/glimmer_device`): the bf16 release's
//! layout, the NVFP4 release's (matrices read by the device's NVFP4 kernels, the MLPs' inputs
//! quantized by `dew` kind 8) and float matrices with the activation scales alone. Each must
//! run as decode plans on the device, the prompt's pass included, and give the CPU's logits
//! within 1e-4 of the largest on the precise prompt plan, which this test asks for
//! (`OXINFER_CUDA_PREFILL_PLANES=3`; the bf16 one has no planes and stays within the fast
//! prompt's rounding, 2.3e-2 of 4.5 on a DGX Spark). The default prompt plan is the fast one: on these tiny
//! random models with a quantizer its rounding becomes other codes (logits 1.8 away, 63 of
//! 104 best tokens), on the real NVFP4 weights it is within the model's own sensitivity to
//! rounding (docs/muse-glimmer.md). The two held to 1e-4 run on f32 device copies of the
//! attention caches: the default half rows are 0.67 to 1.7 away for the same reason (a row's
//! rounding to half turns 1e-6 into another code; the CPU's own passes of 1 and 96 tokens on
//! half caches are 0.33 and 1.0 apart), `tests/glimmer_device`.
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
    let tol = [2e-2, 1e-4, 1e-4];
    glimmer_device::run("cuda-glimmer", [Plans::Device; 3], tol, serde_json::json!({}));
    // Opposite to the tiny model, the release's MLP activations are wider
    // than QKV and the input quantizer is wider than the attention gate.
    // Exercise both strides of the shared prompt buffers.
    glimmer_device::run(
        "cuda-glimmer-wide",
        [Plans::Device; 3],
        tol,
        serde_json::json!({"hidden_size":128, "intermediate_size":256, "num_attention_heads":1, "num_key_value_heads":1}),
    );
}
