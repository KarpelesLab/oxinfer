//! A batched decode step of more sessions than a plan step has rows (8) on CUDA: the rows are
//! split evenly into steps of at most 8 (11 sessions: 6 and 5) instead of every session taking
//! a step alone, which made 16 concurrent rows as slow as 16 requests in turns. Each row is
//! its session's one-token step bit for bit, and the device took every part as rows. Its own
//! binary: the count of row steps is the process's.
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
fn more_than_8_rows_are_steps_of_at_most_8() {
    let plat = oxinfer::platform::detect();
    let pref = oxinfer::platform::DevicePref::Gpu(oxinfer::platform::GpuKind::Cuda);
    let Ok(Some(_)) = oxinfer::gpu::init(&plat, pref) else {
        eprintln!("no CUDA device: skipped");
        return;
    };
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
    let dir = oxinfer::testdir::path("cuda-rows-split");
    oxinfer::qwen::tiny::write_qwen4(&dir, false).unwrap();
    let files = ModelFiles::open(&dir, true).unwrap();
    let cfg = oxinfer::config::QwenConfig::load(&dir).unwrap();
    let m = QwenModel::load(cfg, &files, Quant::Q8).unwrap();
    for n in [9usize, 11, 16, 17] {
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
            (steps * n.div_ceil(8)) as u64,
            "{n} rows: the parts the device took as rows"
        );
    }
    std::fs::remove_dir_all(&dir).unwrap();
}
