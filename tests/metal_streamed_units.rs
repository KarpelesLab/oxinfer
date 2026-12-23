//! Streamed units in Metal decode plans, on the tiny Qwen3 as GGUF files of a few formats (every
//! matrix in the format, the head too), as `cuda_streamed_units.rs` on a DGX Spark: a model
//! streamed from storage gets a decode plan whose layers that are not resident are wrapped from the mapped file's pages, each entered
//! before its commands are encoded and left once the GPU ran them. Its one-token steps and its
//! verification passes (the multi-token plan) give the logits of the same model held in memory,
//! bit for bit, with no resident layer and with half of them resident. A session's verification
//! keeps its multi-token plan for a rewind (`GpuRec`): the plan holds the streamer weakly, so
//! dropping the model lets the streamer go while that session still lives.
//!
//! Skipped without a Metal device. Its own test binary: it installs the process-wide GPU backend.

#![cfg(all(feature = "gpu", any(target_os = "macos", target_os = "ios")))]

mod isolate;

use oxinfer::model::Quant;
use oxinfer::qwen::{QwenModel, QwenSession};
use oxinfer::safetensors::ModelFiles;
use oxinfer::stream::StreamOptions;
use std::path::Path;

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// `prompt` one token at a time, `steps` greedy steps, then a verification pass of `draft`:
/// every row of logits.
fn run(m: &QwenModel, s: &mut QwenSession, prompt: &[u32], steps: usize, draft: &[u32]) -> Vec<Vec<u32>> {
    let mut out: Vec<Vec<f32>> = prompt.iter().map(|&t| m.forward(s, &[t])).collect();
    for _ in 0..steps {
        let t = oxinfer::sampler::argmax(out.last().unwrap());
        out.push(m.forward(s, &[t]));
    }
    let (_, logits) = m.gpu_verify_hidden(s, draft, false).expect("a verification pass on the device");
    let v = logits.len() / draft.len();
    out.extend(logits.chunks(v).map(<[f32]>::to_vec));
    out.iter().map(|l| bits(l)).collect()
}

fn family(name: &str, dir: &Path) {
    let quant = Quant::Bf16;
    fn load<'f>(dir: &Path, files: &'f ModelFiles, quant: Quant) -> QwenModel<'f> {
        QwenModel::load(oxinfer::config::QwenConfig::load(dir).unwrap(), files, quant).unwrap()
    }
    let prompt: Vec<u32> = (0..24u32).map(|j| (j * 97 + 5) % 256).collect();
    let draft: Vec<u32> = (0..6u32).map(|j| (j * 31 + 7) % 256).collect();
    // The model held in memory: the reference.
    let held = ModelFiles::open(dir, true).unwrap();
    let r = load(dir, &held, quant);
    assert!(r.gpu_decode_available(), "{name}: no decode plan held in memory");
    let mut rs = r.new_session();
    let want = run(&r, &mut rs, &prompt, 8, &draft);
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
        // (Every matrix in the mapped file: a plan wraps a streamed matrix from its unit's pages,
        // and one the load made in memory, outside the files, would take the host's steps.)
        assert_eq!(s.plan().unmapped_bytes, 0, "{what}");
        assert!(m.gpu_decode_available(), "{what}: no decode plan");
        eprintln!("{what}: {kept} of {} units resident", units.len());
        let mut ms = m.new_session();
        let got = run(&m, &mut ms, &prompt, 8, &draft);
        assert_eq!(got.len(), want.len());
        for (i, (a, b)) in got.iter().zip(&want).enumerate() {
            assert!(a == b, "{what}: row {i}: not the held model's bits");
        }
        // The session (its verification plan) outlives the model's link to the streamer and the
        // streamer itself.
        m.set_stream(None);
        let weak = std::sync::Arc::downgrade(&s);
        drop(s);
        assert!(weak.upgrade().is_none(), "{what}: a plan keeps the streamer alive");
        drop(ms);
        drop(m);
    }
}

#[test]
fn streamed_layers_decode_on_metal() {
    let plat = oxinfer::platform::detect();
    let Ok(Some(_)) = oxinfer::gpu::init(&plat, oxinfer::platform::DevicePref::Auto) else {
        eprintln!("no GPU: skipped");
        return;
    };
    let base = oxinfer::testdir::path("metal-streamed-units");
    let _ = std::fs::remove_dir_all(&base);
    let dir = base.join("qwen3");
    oxinfer::qwen::tiny::write_dense_device(&dir, false).unwrap();
    use oxinfer::ggml::GgmlType;
    for (name, kind) in [("q8_0", GgmlType::Q8_0), ("q4_k", GgmlType::Q4_K), ("bf16", GgmlType::BF16)] {
        let gguf = base.join(format!("tiny-qwen3-{name}.gguf"));
        oxinfer::qwen::tiny::write_qwen3_gguf(&dir, &gguf, &|t, _| (!t.contains("norm")).then_some(kind)).unwrap();
        family(&format!("qwen3 {name}"), &gguf);
    }
    std::fs::remove_dir_all(&base).ok();
}
