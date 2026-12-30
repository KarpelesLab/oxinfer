//! Independent Glimmer sessions sharing CPU projections, both with and
//! without a CUDA suffix. This binary owns its process-wide GPU backend.
mod isolate;

use oxinfer::glimmer::tiny;
use oxinfer::model::{Model, Quant};
use oxinfer::safetensors::ModelFiles;
use std::path::Path;

fn check(path: &Path, split: bool) {
    let files = ModelFiles::open(path, true).unwrap();
    let m = Model::load(oxinfer::config::TextConfig::load(path).unwrap(), &files, Quant::Bf16).unwrap();
    let mut solo = Vec::new();
    // Different positions, including both sides of the sliding window.
    for (i, len) in [1, 3, 5, 8, 12, 21, 33, 40, 66].into_iter().enumerate() {
        let mut s = m.new_session();
        let prompt: Vec<_> = (0..len).map(|j| ((i * 13 + j * 37) % 250) as u32).collect();
        m.forward(&mut s, &prompt);
        solo.push(s);
    }
    if split {
        assert_eq!(m.device_layers(), Some(4..6), "{path:?}");
    }
    let mut batched = solo.clone();
    for (step, n) in [9, 2, 3, 4, 5, 6, 7, 8, 9].into_iter().enumerate() {
        let ids: Vec<_> = (0..n).map(|j| ((j * 19 + step * 11) % 250) as u32).collect();
        let mut refs: Vec<_> = batched[..n].iter_mut().collect();
        let before = oxinfer::gpu::device_passes();
        let got = m.forward_batch(&mut refs, &ids);
        if split {
            let passes = oxinfer::gpu::device_passes().unwrap() - before.unwrap();
            assert_eq!(passes, n.div_ceil(8) as u64, "{path:?}: {n} rows");
        }
        assert_eq!(got.len(), n);
        for (j, &tok) in ids.iter().enumerate() {
            let want = m.forward(&mut solo[j], &[tok]);
            assert_eq!(solo[j].pos, batched[j].pos);
            assert!(
                got[j].iter().map(|v| v.to_bits()).eq(want.iter().map(|v| v.to_bits())),
                "{path:?}, split {split}, row {j} of {n} at position {} differs from its own step",
                solo[j].pos
            );
        }
        solo.rotate_left(1);
        batched.rotate_left(1);
    }
}

#[test]
fn glimmer_cpu_layers_share_projections_and_keep_separate_positions() {
    // SAFETY: the only test in this binary, before starting any workers.
    unsafe { std::env::set_var("OXINFER_GPU_SPLIT", "2") };
    let root = oxinfer::testdir::path("glimmer-host-rows");
    let cfg = tiny::tiny_config(tiny::TINY_VOCAB, serde_json::json!({}));
    let dirs = [root.join("nvfp4"), root.join("bf16"), root.join("int4"), root.join("tiny.gguf")];
    tiny::write_tiny_nvfp4(&dirs[0], &cfg).unwrap();
    tiny::write_tiny(&dirs[1], &cfg).unwrap();
    tiny::write_tiny_int4(&dirs[2], &cfg, 32, 32).unwrap();
    tiny::write_tiny_gguf(&dirs[1], &dirs[3]).unwrap();
    for path in &dirs {
        check(path, false);
    }
    #[cfg(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32"))))]
    {
        use oxinfer::platform::{DevicePref, GpuKind};
        if let Ok(Some(be)) = oxinfer::gpu::init(&oxinfer::platform::detect(), DevicePref::Gpu(GpuKind::Cuda)) {
            if !be.prefers_mapped_weights() {
                for path in &dirs {
                    check(path, true);
                }
            }
        } else {
            assert!(std::env::var_os("OXINFER_REQUIRE_CUDA").is_none(), "no CUDA device");
        }
    }
    std::fs::remove_dir_all(&root).ok();
}
