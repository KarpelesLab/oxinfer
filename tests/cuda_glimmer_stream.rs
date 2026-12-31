//! A mapped Glimmer NVFP4 checkpoint with no resident host weights. The
//! final three layers stay on a discrete card. Where CUDA reads mapped
//! units directly, all six layers and the head stream once per batch.
//! A new test process isolates the device backend and forced split.

#![cfg(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32"))))]

mod isolate;

use oxinfer::generate::TextLm;
use oxinfer::glimmer::tiny;
use oxinfer::model::{Model, Quant};
use oxinfer::safetensors::ModelFiles;
use oxinfer::{gpu, stream};

#[test]
fn glimmer_streams_each_host_layer_once_per_batch() {
    // SAFETY: first thing in this process's only test.
    unsafe {
        std::env::set_var("OXINFER_GPU_SPLIT", "3");
        std::env::set_var("OXINFER_CUDA_PREFILL_PLANES", "3");
    }
    let pref = oxinfer::platform::DevicePref::Gpu(oxinfer::platform::GpuKind::Cuda);
    let Ok(Some(be)) = gpu::init(&oxinfer::platform::detect(), pref) else {
        return;
    };
    let mapped = oxinfer::cuda::stream_units();
    if !mapped && (be.prefers_mapped_weights() || be.steps_bound_by_reads()) {
        return;
    }
    let reads = if mapped { 7 } else { 3 };
    let prompt_on_device = !mapped || std::env::var("OXINFER_STREAM_DEVICE_PROMPT").map_or(true, |v| v != "0");
    gpu::set_kv_half(Some(false));
    let root = oxinfer::testdir::path("glimmer-stream-cuda");
    let dir = root.join("mapped");
    let config = tiny::tiny_config(tiny::TINY_VOCAB, serde_json::json!({}));
    tiny::write_tiny_nvfp4(&root, &config).unwrap();
    let original = ModelFiles::open(&root, false).unwrap();
    oxinfer::engine::save_quantized(&root, &dir, &original, Quant::Q4).unwrap();
    drop(original);
    {
        let files = ModelFiles::open(&dir, false).unwrap();
        let mut model = Model::load(oxinfer::config::TextConfig::load(&dir).unwrap(), &files, Quant::Bf16).unwrap();
        model.set_kv_half(false).unwrap();
        let mut opts = stream::StreamOptions::default();
        opts.resident_bytes = Some(0);
        opts.prefetch_bytes = 0;
        let reader = stream::attach_gemma(&mut model, &files, opts).unwrap();
        assert_eq!(reader.plan().resident_bytes, 0);
        assert!(reader.plan().streamed_bytes > 0);
        let ids: Vec<_> = (0..80u32).map(|i| (i * 37 + 5) % 250).collect();
        let pass = |device: bool| {
            let mut session = model.new_session();
            let before = gpu::device_passes();
            let mut logits = TextLm::forward(&model, &mut session, &ids[..72]);
            if device {
                assert_eq!(model.device_layers(), (!mapped).then_some(3..6));
                assert_eq!(gpu::device_passes() > before, prompt_on_device, "prompt placement");
            }
            for &token in &ids[72..] {
                let before = reader.stats();
                let runs = gpu::device_passes();
                logits.extend(TextLm::forward(&model, &mut session, &[token]));
                if device {
                    assert_eq!(reader.stats().units - before.units, reads);
                    assert!(gpu::device_passes() > runs, "decode ran on host");
                }
            }
            logits
        };
        let want = gpu::on_cpu(|| pass(false));
        let got = pass(true);
        assert_eq!(want.len(), got.len());
        let scale = want.iter().fold(1f32, |m, v| m.max(v.abs()));
        let worst = got.iter().zip(&want).fold(0f32, |m, (a, b)| m.max((a - b).abs()));
        assert!(
            got.iter().all(|v| v.is_finite()) && worst < scale * 1e-4,
            "logits {worst} apart at scale {scale}"
        );
        // Warm the plans with unequal positions, then require a single
        // device pass and a single read of each streamed unit per batch.
        let mut solo: Vec<_> = [1, 4, 8, 15, 23, 37, 48, 72]
            .into_iter()
            .map(|n| {
                let mut session = model.new_session();
                model.forward(&mut session, &ids[..n]);
                session
            })
            .collect();
        let mut batch = solo.clone();
        for width in [2, 7, 8, 3] {
            let tokens = &ids[72..72 + width];
            let mut rows: Vec<_> = batch[..width].iter_mut().collect();
            let before = reader.stats();
            let runs = gpu::device_passes().unwrap();
            let got = model.forward_batch(&mut rows, tokens);
            assert_eq!(reader.stats().units - before.units, reads, "{width} sessions");
            assert_eq!(gpu::device_passes().unwrap() - runs, 1);
            assert_eq!(got.len(), width);
            for (i, &token) in tokens.iter().enumerate() {
                assert_eq!(got[i], model.forward(&mut solo[i], &[token]), "row {i} of {width}");
                assert_eq!(solo[i].pos, batch[i].pos);
            }
        }
        // A pass that needs the CPU after the split must still be able
        // to stream every unit, including the device layers and head.
        assert_eq!(want, gpu::on_cpu(|| pass(false)));
        assert_eq!(got, pass(true));
    }
    let _ = std::fs::remove_dir_all(&root);
}
