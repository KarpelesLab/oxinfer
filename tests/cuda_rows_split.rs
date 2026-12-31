//! Exact CUDA sessions share a plan step up to its row limit. GB10 uses
//! 16 rows for resident Qwen3.5 MoE, 32 for Qwen4 and eight otherwise.
//! Check the plan step count at and beyond each limit, including a third group,
//! and compare each row bit for bit with its own one-token step. This test has
//! its own binary because the count of row steps belongs to the process.
//!
//! `cargo test --profile ci --test cuda_rows_split` (skipped without a CUDA device).
#![cfg(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32"))))]

use oxinfer::model::Quant;
use oxinfer::qwen::QwenModel;
use oxinfer::safetensors::ModelFiles;

mod isolate;

fn argmax(v: &[f32]) -> u32 {
    v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32
}

#[test]
fn batches_split_at_the_models_plan_limit() {
    let plat = oxinfer::platform::detect();
    let pref = oxinfer::platform::DevicePref::Gpu(oxinfer::platform::GpuKind::Cuda);
    let Ok(Some(be)) = oxinfer::gpu::init(&plat, pref) else {
        eprintln!("no CUDA device: skipped");
        return;
    };
    oxinfer::batch::set_fast(false);
    let dir = oxinfer::testdir::path("cuda-rows-split");
    let plain = dir.join("qwen35");
    oxinfer::qwen::tiny::write(&plain, false, false).unwrap();
    check(&plain, 8);
    let moe = dir.join("qwen35-moe");
    oxinfer::qwen::tiny::write(&moe, true, false).unwrap();
    check(&moe, if be.wide_qwen4_rows() { 16 } else { 8 });
    let exp = dir.join("qwen4");
    oxinfer::qwen::tiny::write_qwen4(&exp, false).unwrap();
    check(&exp, if be.wide_qwen4_rows() { 32 } else { 8 });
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
                assert_eq!(bits(&got[j]), bits(&want[j]), "{n} rows, step {step}, session {j}");
                toks[j] = argmax(&want[j]);
            }
        }
        assert_eq!(
            QwenModel::gpu_row_steps() - before,
            (steps * n.div_ceil(limit)) as u64,
            "{n} rows with a {limit}-row plan"
        );
    }
}
