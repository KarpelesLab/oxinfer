//! Muse Glimmer's passes of several rows on Metal against its one-token steps, bit for bit, on
//! tiny checkpoints 1024 wide (`oxinfer::glimmer::tiny`), so that their matrices of 1024 rows
//! and more take the SIMD-group matrix kernels where the device runs them (`MvkKind::Mma`, M3
//! class GPUs) and their packed kernels below the matrices' token counts: the NVFP4 layout and
//! the INT4 layout (oxinfer Q4 with an offset per 256 values, the release's groups).
//!
//! - a verification pass of 2 to 16 tokens (`Target::forward_verify`, what a drafter's round
//!   runs) gives every token the logits of its one-token step;
//! - a batched step of 2 to 24 sessions (`TextLm::forward_batch`, the server's requests at
//!   once) gives every row the logits of its session's own one-token step.
//!
//! Passes on an M3 Ultra (December 2026). Asked for with `OXINFER_METAL_GLIMMER_TEST=1`, as
//! `tests/metal_glimmer.rs`. Its own test binary: it installs the process-wide GPU backend.

#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

mod isolate;

use oxinfer::dspark::Target;
use oxinfer::generate::TextLm;
use oxinfer::glimmer::tiny;
use oxinfer::model::{Model, Quant};
use oxinfer::safetensors::ModelFiles;
use serde_json::json;

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn toks(n: usize, seed: usize) -> Vec<u32> {
    (0..n).map(|i| ((i * 37 + seed * 13 + i / 3) % 250) as u32).collect()
}

#[test]
fn glimmer_rows_are_one_token_steps_bit_for_bit() {
    if !std::env::var("OXINFER_METAL_GLIMMER_TEST").is_ok_and(|v| v == "1") {
        eprintln!("set OXINFER_METAL_GLIMMER_TEST=1 to run it");
        return;
    }
    let pref = oxinfer::platform::DevicePref::Gpu(oxinfer::platform::GpuKind::Metal);
    let Ok(Some(_)) = oxinfer::gpu::init(&oxinfer::platform::detect(), pref) else {
        eprintln!("no Metal device: skipped");
        return;
    };
    let base = oxinfer::testdir::path("metal-glimmer-rows");
    let _ = std::fs::remove_dir_all(&base);
    let config = tiny::tiny_config(tiny::TINY_VOCAB, json!({ "hidden_size": 1024, "intermediate_size": 2048 }));
    let dirs = [base.join("nvfp4"), base.join("int4")];
    tiny::write_tiny_nvfp4(&dirs[0], &config).unwrap();
    tiny::write_tiny_int4(&dirs[1], &config, 256, 32).unwrap();
    for dir in &dirs {
        let what = dir.file_name().unwrap().to_str().unwrap();
        let files = ModelFiles::open(dir, true).unwrap();
        let m = Model::load(oxinfer::config::TextConfig::load(dir).unwrap(), &files, Quant::Bf16).unwrap();
        let before = oxinfer::gpu::metal_passes();
        // Verification passes after a prompt.
        let mut s = m.new_session();
        TextLm::forward(&m, &mut s, &toks(30, 1));
        let mut checked = 0;
        for (round, n) in [2usize, 3, 4, 5, 6, 7, 8, 9, 12, 16].into_iter().enumerate() {
            let at = s.pos;
            let t = toks(n, 2 + round);
            let one: Vec<f32> = t.iter().flat_map(|&x| TextLm::forward(&m, &mut s, &[x])).collect();
            s.truncate(at);
            let all = Target::forward_verify(&m, &mut s, &t, &[], &mut Vec::new(), false);
            assert_eq!(all.len(), one.len());
            let differ = all.iter().zip(&one).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            assert_eq!(
                differ,
                0,
                "{what}: a pass of {n} tokens after {at}: {differ} of {} logits are not the one-token steps'",
                one.len()
            );
            checked += n;
        }
        // Batched steps of several sessions.
        let lens = [
            3usize, 9, 17, 40, 70, 5, 12, 33, 21, 2, 6, 31, 65, 8, 22, 3, 19, 8, 14, 9, 55, 18, 3, 33,
        ];
        let wide = what == "nvfp4" && oxinfer::gpu::active().unwrap().wide_glimmer_rows(oxinfer::ggml::GgmlType::NVFP4);
        let mut alone = Vec::new();
        let mut next = Vec::new();
        for (i, &n) in lens.iter().enumerate() {
            let mut s = m.new_session();
            let l = TextLm::forward(&m, &mut s, &toks(n, 5 + i));
            next.push(oxinfer::sampler::argmax(&l));
            alone.push(s);
        }
        let mut batch = alone.clone();
        let mut rows = 0;
        for (step, k) in [2, 3, 4, 5, 6, 7, 8, 9, 13, 16, 17, 18, 21, 24, 8].into_iter().enumerate() {
            let want: Vec<Vec<f32>> = alone.iter_mut().zip(&next).map(|(s, &t)| TextLm::forward(&m, s, &[t])).collect();
            let mut refs: Vec<&mut _> = batch.iter_mut().take(k).collect();
            let passes = oxinfer::gpu::metal_passes();
            let got = m.forward_batch(&mut refs, &next[..k]);
            if wide && !oxinfer::batch::fast_for(k) {
                assert_eq!(
                    oxinfer::gpu::metal_passes() - passes,
                    k.div_ceil(16) as u64,
                    "{what} step {step}: {k} rows"
                );
            }
            for (j, s) in batch.iter_mut().enumerate().skip(k) {
                TextLm::forward(&m, s, &[next[j]]);
            }
            for (j, g) in got.iter().enumerate() {
                assert!(
                    bits(g) == bits(&want[j]),
                    "{what} step {step}: row {j} of {k} differs from its one-token step"
                );
                rows += 1;
            }
            next = want.iter().map(|l| oxinfer::sampler::argmax(l)).collect();
        }
        let ran = oxinfer::gpu::metal_passes() - before;
        eprintln!("[{what}: {checked} verified tokens and {rows} batched rows are their one-token steps; {ran} passes on the device]");
        assert!(ran > 0, "{what}: nothing ran on the device");
    }
    std::fs::remove_dir_all(&base).ok();
}
