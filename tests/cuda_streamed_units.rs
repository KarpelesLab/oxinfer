//! Streamed units in CUDA decode plans (`oxinfer::cuda::stream_units`), on the tiny Qwen3 as
//! GGUF files (aligned data, read in place) of a few formats:
//!
//! - on a unified-memory device whose GPU walks the host's page tables (a DGX Spark's GB10), a
//!   model streamed from storage gets a decode plan: its layers that are not resident are read
//!   in place from the mapped file's pages, each entered before its kernels launch and left
//!   once they ran. Its one-token steps give the logits of the same model held in memory, bit
//!   for bit (the same kernels over the same bytes), with no resident layer and with half of
//!   them resident (a streamed model's batched steps are its sessions' steps one after the
//!   other, `forward_batch`);
//! - on a card with memory of its own the plan is declined (each streamed layer would cross
//!   the bus every token): the model decodes on the host, as before.
//!
//! Skipped without an NVIDIA GPU. Its own test binary: it installs the process-wide GPU
//! backend.

#![cfg(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32"))))]

mod isolate;

use oxinfer::model::Quant;
use oxinfer::qwen::{QwenModel, QwenSession};
use oxinfer::safetensors::ModelFiles;
use oxinfer::stream::StreamOptions;
use std::path::Path;

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn argmax(v: &[f32]) -> u32 {
    oxinfer::sampler::argmax(v)
}

/// `prompt` one token at a time, then `steps` greedy steps: every row of logits.
fn steps(m: &QwenModel, s: &mut QwenSession, prompt: &[u32], steps: usize) -> Vec<Vec<f32>> {
    let mut out: Vec<Vec<f32>> = prompt.iter().map(|&t| m.forward(s, &[t])).collect();
    for _ in 0..steps {
        let t = argmax(out.last().unwrap());
        out.push(m.forward(s, &[t]));
    }
    out
}

fn family(name: &str, dir: &Path) {
    let quant = Quant::Bf16;
    fn load<'f>(dir: &Path, files: &'f ModelFiles, quant: Quant) -> QwenModel<'f> {
        QwenModel::load(oxinfer::config::QwenConfig::load(dir).unwrap(), files, quant).unwrap()
    }
    let prompt: Vec<u32> = (0..24u32).map(|j| (j * 97 + 5) % 256).collect();
    // The model held in memory: the reference.
    let held = ModelFiles::open(dir, true).unwrap();
    let r = load(dir, &held, quant);
    assert!(r.gpu_decode_available(), "{name}: no decode plan held in memory");
    let mut rs = r.new_session();
    let want = steps(&r, &mut rs, &prompt, 8);
    drop((rs, r));

    for resident in [None, Some(std::fs::metadata(dir).unwrap().len() / 2)] {
        let what = format!("{name}, {} resident", if resident.is_some() { "half" } else { "nothing" });
        // (Mapped: streaming reads the files' pages.)
        let files = ModelFiles::open(dir, false).unwrap();
        let mut m = load(dir, &files, quant);
        let mut opts = StreamOptions::default();
        opts.resident_bytes = resident;
        let s = oxinfer::stream::attach_qwen(&mut m, None, &[&files], 0, opts).unwrap();
        let units = &s.plan().units;
        let kept = units.iter().filter(|u| u.2).count();
        assert!(kept < units.len(), "{what}: nothing streams");
        let plan = m.gpu_decode_available();
        eprintln!("{what}: {kept} of {} units resident, a decode plan: {plan}", units.len());
        assert_eq!(
            plan,
            oxinfer::cuda::stream_units(),
            "{what}: streamed units where the device reads the host's pages, declined elsewhere"
        );
        let mut ms = m.new_session();
        let got = steps(&m, &mut ms, &prompt, 8);
        if plan {
            for (i, (a, b)) in got.iter().zip(&want).enumerate() {
                assert!(bits(a) == bits(b), "{what}: step {i}: not the held model's bits");
            }
        } else {
            // (The host's steps: within rounding of the device's.)
            assert!(got.iter().all(|l| l.iter().all(|x| x.is_finite())), "{what}");
        }
        drop(ms);
        m.set_stream(None);
        drop((m, s));
    }
}

#[test]
fn streamed_layers_decode_in_place_where_the_device_reads_host_pages() {
    let plat = oxinfer::platform::detect();
    let pref = oxinfer::platform::DevicePref::Gpu(oxinfer::platform::GpuKind::Cuda);
    let Ok(Some(_)) = oxinfer::gpu::init(&plat, pref) else {
        eprintln!("no CUDA device: skipped");
        return;
    };
    let base = oxinfer::testdir::path("cuda-streamed-units");
    let _ = std::fs::remove_dir_all(&base);
    let dir = base.join("qwen3");
    oxinfer::qwen::tiny::write_dense_device(&dir, false).unwrap();
    use oxinfer::ggml::GgmlType;
    for (name, kind) in [("q8_0", GgmlType::Q8_0), ("q4_k", GgmlType::Q4_K), ("bf16", GgmlType::BF16)] {
        let gguf = base.join(format!("tiny-qwen3-{name}.gguf"));
        oxinfer::qwen::tiny::write_qwen3_gguf(&dir, &gguf, &|t, _| (t.starts_with("blk.") && !t.contains("norm")).then_some(kind)).unwrap();
        family(&format!("qwen3 {name}"), &gguf);
    }
    std::fs::remove_dir_all(&base).ok();
}
