//! Qwen4's concurrent requests on Metal (`QwenModel::forward_batch`, the multi-token plan's
//! `step_rows_capture`): one token of each of several sessions as rows of one device step
//! against each session's own one-token device steps, on the tiny random checkpoint
//! (`oxinfer::qwen::tiny::write_qwen4_layers`) and its looped form. Six sessions at different
//! positions (two short of the indexer's budget, the others attending sparsely; one across an
//! EOS, where the n-grams restart), a set of them that changes from step to step and comes in
//! either order, plus 9 to 17 sessions on the wider plans. Some sessions also take one-token
//! steps between batches and after the last batch. The weights cover bf16, Q8 and Q4. Both the logits
//! and the residual streams the MTP head reads match one-token steps bit for bit. The device
//! takes every batched step.
//! (`tests/cuda_qwen4.rs::qwen4_batched_rows_match_one_token_steps` is the same on CUDA.)
//!
//! On a Mac whose GPU is of the first generations the test runs a second time in a process of
//! its own with the kernels of the later ones (`OXINFER_METAL_TUNE=m5`), as
//! `tests/gpu_qwen4_reuse.rs` does.
//!
//! Its own test binary: it installs the process-wide GPU backend.

#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

mod isolate;

use oxinfer::model::Quant;
use oxinfer::qwen::QwenModel;
use oxinfer::safetensors::ModelFiles;
use oxinfer::sampler::argmax;

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

#[test]
fn qwen4_batched_rows_match_one_token_steps() {
    let plat = oxinfer::platform::detect();
    let Ok(Some(_)) = oxinfer::gpu::init(&plat, oxinfer::platform::DevicePref::Auto) else {
        eprintln!("[no GPU backend: skipped]");
        return;
    };
    let tune = std::env::var("OXINFER_METAL_TUNE").unwrap_or_default();
    let wide = oxinfer::gpu::active().unwrap().wide_qwen4_rows() && !oxinfer::batch::fast_for(17);
    let (g, a) = ("linear_attention", "full_attention");
    for (what, layers, looped) in [
        ("base", oxinfer::qwen::tiny::QWEN4_LAYERS.to_vec(), false),
        ("looped", vec![g, g, a, g, a, g], true),
    ] {
        let dir = oxinfer::testdir::path(&format!("metal-qwen4-rows-{what}-{tune}"));
        oxinfer::qwen::tiny::write_qwen4_layers(&dir, false, &layers).unwrap();
        let ck = dir.join("loop").join(oxinfer::qwen4_loop::CKPT);
        if looped {
            oxinfer::qwen::tiny::write_qwen4_loop(&ck, (2, 5), &[2, 4], 0.15).unwrap();
        }
        let files = ModelFiles::open(&dir, true).unwrap();
        for quant in [Quant::Bf16, Quant::Q8, Quant::Q4] {
            let cfg = oxinfer::config::QwenConfig::load(&dir).unwrap();
            let mut m = QwenModel::load(cfg, &files, quant).unwrap();
            if looped {
                m.attach_loop(&ck, &Default::default()).unwrap();
            }
            let mut lens = vec![3usize, 6, 17, 37, 61, 130];
            if wide {
                lens.extend([1, 7, 11, 23, 5, 64, 18, 2, 25, 13, 4]);
            }
            let mut alone = Vec::new();
            let mut toks: Vec<u32> = Vec::new();
            for (i, &n) in lens.iter().enumerate() {
                let mut prompt: Vec<u32> = (0..n as u32).map(|j| (j * 97 + 13 * i as u32 + 5) % 256).collect();
                if i == 3 {
                    prompt[30] = oxinfer::qwen::tiny::SPECIAL_BASE;
                }
                let mut s = m.new_session();
                let l = m.forward(&mut s, &prompt);
                toks.push(argmax(&l));
                alone.push(s);
            }
            let mut batch = alone.clone();
            let (steps, rows_until, alone_at) = (25usize, 22usize, 19usize);
            let before = QwenModel::gpu_row_steps();
            for step in 0..steps {
                // Move between the 8- and 16-token plans on the same caches.
                // Finish with one-token steps on all the extra sessions too.
                let live: Vec<usize> = match step {
                    5 if wide => (0..16).collect(),
                    5 => (0..lens.len()).collect(),
                    6 if wide => (0..9).collect(),
                    7 if wide => (0..13).collect(),
                    8 if wide => (0..15).collect(),
                    10 if wide => (0..17).collect(),
                    _ if wide && step == rows_until => (0..lens.len()).collect(),
                    9 => vec![1, 4],
                    13..=17 | 20 | 21 => vec![0, 2, 3, 5],
                    18 => vec![1, 4],
                    19 => vec![0, 3],
                    _ => (0..6).filter(|j| (step * 5 + j * 3) % 7 < 4).collect(),
                };
                let ts: Vec<u32> = live.iter().map(|&j| toks[j]).collect();
                let want: Vec<Vec<f32>> = live.iter().map(|&j| m.forward(&mut alone[j], &[toks[j]])).collect();
                let got: Vec<Vec<f32>> = if step < rows_until && step != alone_at {
                    let mut refs: Vec<_> = batch
                        .iter_mut()
                        .enumerate()
                        .filter(|(j, _)| live.contains(j))
                        .map(|(_, s)| s)
                        .collect();
                    // (Every other step with the rows the other way round, as the server's
                    // come in the order their requests asked.)
                    if step % 2 == 1 {
                        refs.reverse();
                        let ts: Vec<u32> = ts.iter().rev().copied().collect();
                        let mut got = m.forward_batch(&mut refs, &ts);
                        got.reverse();
                        got
                    } else {
                        m.forward_batch(&mut refs, &ts)
                    }
                } else {
                    // A session goes from rows back to its own steps.
                    live.iter().map(|&j| m.forward(&mut batch[j], &[toks[j]])).collect()
                };
                for (k, &j) in live.iter().enumerate() {
                    assert_eq!(
                        bits(&got[k]),
                        bits(&want[k]),
                        "{what} {quant:?} {tune}, step {step}, session {j}: logits"
                    );
                    assert_eq!(
                        bits(m.mtp_hidden(&batch[j], &[])),
                        bits(m.mtp_hidden(&alone[j], &[])),
                        "{what} {quant:?} {tune}, step {step}, session {j}: the residual streams"
                    );
                    assert!(!m.mtp_hidden(&batch[j], &[]).is_empty());
                    toks[j] = argmax(&want[k]);
                }
            }
            assert_eq!(
                QwenModel::gpu_row_steps() - before,
                // With the wider plan, 17 sessions split into steps of nine and eight.
                rows_until as u64 - 1 + u64::from(wide),
                "{what} {quant:?} {tune}: batched steps the device took as rows"
            );
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }
    // The later GPUs' kernel choices, where this one is of the first generations.
    let early = plat
        .gpus
        .iter()
        .any(|g| g.kind == oxinfer::platform::GpuKind::Metal && oxinfer::gpu::metal_early_gpu(&g.name));
    if tune.is_empty() && early {
        let exe = std::env::current_exe().unwrap();
        let st = std::process::Command::new(exe)
            .args(["--exact", "qwen4_batched_rows_match_one_token_steps", "--nocapture"])
            .env("OXINFER_METAL_TUNE", "m5")
            .status()
            .unwrap();
        assert!(st.success(), "with OXINFER_METAL_TUNE=m5");
    }
}
