//! A new Stable Diffusion pipeline can occupy the exact addresses a previous one's
//! VAE used. On integrated CUDA, filters stay on the device for the model's lifetime.
//! The test installs the process-wide CUDA backend, so it has its own binary.

#![cfg(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32"))))]

mod isolate;

use oxinfer::platform::{DevicePref, GpuKind};
use oxinfer::sd::vae::{VaeDecoder, VaeEncoder};
use std::fs;

#[test]
fn replacements_use_their_own_filters() {
    if !matches!(oxinfer::gpu::ensure(DevicePref::Gpu(GpuKind::Cuda)), Ok(Some(_))) {
        assert!(!std::env::var("OXINFER_REQUIRE_CUDA").is_ok_and(|v| v == "1"), "CUDA unavailable");
        return;
    }

    let dir = oxinfer::testdir::path("cuda-sd-replace");
    oxinfer::sd::tiny::write_vae(&dir).unwrap();
    let original = dir.join("diffusion_pytorch_model.safetensors");
    let changed = dir.join("changed.safetensors");
    let mut bytes = fs::read(&original).unwrap();
    let start = 8 + u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    let header: serde_json::Value = serde_json::from_slice(&bytes[8..start]).unwrap();
    for name in ["encoder.conv_out.bias", "decoder.conv_out.bias"] {
        assert_eq!(header[name]["dtype"], "F32");
        let at = start + header[name]["data_offsets"][0].as_u64().unwrap() as usize;
        bytes[at..at + 4].copy_from_slice(&2f32.to_le_bytes());
    }
    fs::write(&changed, bytes).unwrap();

    let mut dec = Box::new(VaeDecoder::load(&dir, &original).unwrap());
    let z = vec![0.1; 5 * 7 * dec.latent_channels];
    let before = dec.decode(&z, 5, 7).0;
    *dec = VaeDecoder::load(&dir, &changed).unwrap();
    let after = dec.decode(&z, 5, 7).0;
    assert_ne!(before[0], after[0]);
    assert_eq!(after, VaeDecoder::load(&dir, &changed).unwrap().decode(&z, 5, 7).0);

    let mut enc = Box::new(VaeEncoder::load(&original).unwrap().unwrap());
    let rgb = vec![0.1; 40 * 56 * 3];
    let before = enc.encode(&rgb, 40, 56).mean;
    *enc = VaeEncoder::load(&changed).unwrap().unwrap();
    let after = enc.encode(&rgb, 40, 56).mean;
    assert_ne!(before[0], after[0]);
    assert_eq!(after, VaeEncoder::load(&changed).unwrap().unwrap().encode(&rgb, 40, 56).mean);
    fs::remove_dir_all(dir).unwrap();
}
