//! Exact CUDA and Metal sessions share a plan step up to its row limit.
//! Check the step count at and beyond each limit and compare each row
//! bit for bit with its own one-token step, including a third group.
//! This test has its own binary because the count of row steps belongs
//! to the process.
//!
//! `cargo test --profile ci --test cuda_rows_split` (skipped without a device).
#![cfg(any(
    all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32"))),
    all(target_os = "macos", target_arch = "aarch64")
))]

use oxinfer::model::Quant;
use oxinfer::platform::{DevicePref, GpuKind};
use oxinfer::qwen::QwenModel;
use oxinfer::safetensors::ModelFiles;

mod isolate;

fn argmax(v: &[f32]) -> u32 {
    v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32
}

#[test]
fn batches_split_at_the_models_plan_limit() {
    let plat = oxinfer::platform::detect();
    let metal = cfg!(target_os = "macos");
    let pref = DevicePref::Gpu(if metal { GpuKind::Metal } else { GpuKind::Cuda });
    let Ok(Some(be)) = oxinfer::gpu::init(&plat, pref) else {
        eprintln!("no GPU device: skipped");
        return;
    };
    oxinfer::batch::set_fast(false);
    let dir = oxinfer::testdir::path("cuda-rows-split");
    let limit = if be.wide_qwen4_rows() { 16 } else { 8 };
    let dense = dir.join("qwen3");
    oxinfer::qwen::tiny::write_dense_device(&dense, false).unwrap();
    check(&dense, if metal { limit } else { 8 });
    if !metal {
        use oxinfer::ggml::GgmlType::{IQ4_XS, Q4_K, Q5_K, Q6_K, Q8_0};
        let mixed = |source: &std::path::Path, gate, width| {
            let gguf = source.with_extension("gguf");
            oxinfer::qwen::tiny::write_qwen3_gguf(source, &gguf, &|name, _| {
                if !name.starts_with("blk.") || name.contains("norm") {
                    None
                } else if name.contains("ffn_down") {
                    Some(Q6_K)
                } else if name.contains("ffn") {
                    Some(gate)
                } else {
                    Some(Q5_K)
                }
            })
            .unwrap();
            check(&gguf, width);
        };
        mixed(&dense, IQ4_XS, if be.wide_ggml_rows(IQ4_XS) { limit } else { 8 });
        if be.wide_ggml_rows(Q4_K) {
            let wide = dir.join("qwen3-wide");
            oxinfer::qwen::tiny::write_dense_device_wide(&wide).unwrap();
            mixed(&wide, Q4_K, 32);
            if be.wide_ggml_rows(Q8_0) {
                mixed(&wide, Q8_0, 32);
            }
        }
    }
    let mini = dir.join("minicpm5");
    oxinfer::minicpm::tiny::write(&mini).unwrap();
    check(&mini, limit);
    let plain = dir.join("qwen35");
    oxinfer::qwen::tiny::write(&plain, false, false).unwrap();
    check(&plain, 8);
    let moe = dir.join("qwen35-moe");
    oxinfer::qwen::tiny::write(&moe, true, false).unwrap();
    check(&moe, limit);
    let exp = dir.join("qwen4");
    oxinfer::qwen::tiny::write_qwen4(&exp, false).unwrap();
    check(&exp, if !metal && be.wide_qwen4_rows() { 32 } else { limit });
    std::fs::remove_dir_all(&dir).unwrap();
}

fn check(dir: &std::path::Path, limit: usize) {
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
    let files = ModelFiles::open(dir, true).unwrap();
    let cfg = oxinfer::config::QwenConfig::load(dir).unwrap();
    let m = QwenModel::load(cfg, &files, Quant::Q8).unwrap();
    let mut widths = vec![8usize, 9, 11, 16, 17, 23, 24, 31, 32, 33];
    if limit == 32 {
        widths.extend([63, 64, 65]);
    }
    for n in widths {
        let mut alone = Vec::new();
        let mut toks: Vec<u32> = Vec::new();
        for i in 0..n {
            let prompt: Vec<u32> = (0..(3 + 5 * i) as u32).map(|j| (j * 97 + 13 * i as u32 + 5) % 256).collect();
            let mut s = m.new_session();
            toks.push(argmax(&m.forward(&mut s, &prompt)));
            alone.push(s);
        }
        let mut batch = alone.clone();
        let before = QwenModel::gpu_row_steps();
        let steps = 4;
        for step in 0..steps {
            let want: Vec<Vec<f32>> = (0..n).map(|j| m.forward(&mut alone[j], &[toks[j]])).collect();
            let mut refs: Vec<_> = batch.iter_mut().collect();
            let got = m.forward_batch(&mut refs, &toks);
            assert_eq!(got.len(), n);
            for j in 0..n {
                assert_eq!(bits(&got[j]), bits(&want[j]), "{dir:?}, {n} rows, step {step}, session {j}");
                toks[j] = argmax(&want[j]);
            }
        }
        assert_eq!(
            QwenModel::gpu_row_steps() - before,
            (steps * n.div_ceil(limit)) as u64,
            "{dir:?}, {n} rows with a {limit}-row plan"
        );
    }
}
