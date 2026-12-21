//! One-token Metal decode steps with each MoE block in three stages (`dec_moe_fuse` in
//! `metal_decode.rs`, the default: the router's top k in the routed experts' pair kernel, the
//! shared expert's pair beside the router and its down rows beside the routed pairs) against the
//! separate stages (`OXINFER_DEC_MOE_FUSE=0`), on the tiny random checkpoints of Qwen3.5 (the
//! routed experts adding after the shared expert) and Qwen4 (the routed experts storing, the
//! gated shared expert adding after them): the logits of a prompt and of greedy steps bit for
//! bit, with bf16, Q8 and Q4 weights.
//!
//! Its own test binary: it installs the process-wide GPU backend and sets the switch, which each
//! model's plans read as they are built.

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
fn moe_stages_keep_the_bits() {
    let plat = oxinfer::platform::detect();
    let Ok(Some(_)) = oxinfer::gpu::init(&plat, oxinfer::platform::DevicePref::Auto) else {
        eprintln!("[no GPU backend: skipped]");
        return;
    };
    for what in ["qwen35", "qwen4"] {
        let dir = oxinfer::testdir::path(&format!("metal-moe-stages-{what}"));
        if what == "qwen35" {
            oxinfer::qwen::tiny::write(&dir, true, false).unwrap();
        } else {
            oxinfer::qwen::tiny::write_qwen4(&dir, false).unwrap();
        }
        let files = ModelFiles::open(&dir, true).unwrap();
        for quant in [Quant::Bf16, Quant::Q8, Quant::Q4] {
            let load = |fuse: &str| {
                // (Read when the model's plans are built: at its first steps below.)
                unsafe { std::env::set_var("OXINFER_DEC_MOE_FUSE", fuse) };
                let cfg = oxinfer::config::QwenConfig::load(&dir).unwrap();
                QwenModel::load(cfg, &files, quant).unwrap()
            };
            let prompt: Vec<u32> = (0..23u32).map(|j| (j * 89 + 7) % 256).collect();
            let run = |fuse: &str| {
                let m = load(fuse);
                let mut s = m.new_session();
                let mut rows = vec![m.forward(&mut s, &prompt)];
                for _ in 0..24 {
                    let t = argmax(rows.last().unwrap());
                    rows.push(m.forward(&mut s, &[t]));
                }
                rows
            };
            let (apart, fused) = (run("0"), run("1"));
            for (i, (a, b)) in apart.iter().zip(&fused).enumerate() {
                assert!(a.iter().all(|v| v.is_finite()), "{what} {quant:?}, row {i}: finite logits");
                assert_eq!(bits(b), bits(a), "{what} {quant:?}, row {i}: logits");
            }
        }
        unsafe { std::env::remove_var("OXINFER_DEC_MOE_FUSE") };
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
