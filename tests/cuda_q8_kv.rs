//! q8 KV caches on CUDA (`gpu_kv=q8`: the device's copies and, by default, the host's caches
//! hold int8 head rows with a half scale per 32 values), on the tiny Qwen3 (heads of 64) and
//! Qwen3.5:
//!
//! - the host's caches are q8 by default beside q8 device copies, in about a quarter of the
//!   f32 rows' memory;
//! - prompts (chunked: the earlier chunk's rows come down, quantized on the host from the step's
//!   f32 rows or brought down as the device wrote them) and greedy one-token steps give, bit for
//!   bit, the logits of sessions with f32 host caches (the device's copies hold the same q8 rows
//!   either way);
//! - a q8 session saved and read back into a new one (its rows going up as they are into a new
//!   copy) decodes on with the same bits: the host's rows are the device's, whichever wrote them;
//! - steps on the host (`gpu::on_cpu`) over the q8 caches continue, and the device takes the
//!   session back after them, within rounding of an f32 host session that did the same.
//!
//! Skipped without an NVIDIA GPU unless OXINFER_REQUIRE_CUDA=1. Its own test binary: it sets
//! the process-wide device copies' format and installs the GPU backend.

#![cfg(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32"))))]

mod isolate;

use oxinfer::inkling::KvCache;
use oxinfer::model::Quant;
use oxinfer::qwen::{QwenModel, QwenSession};
use oxinfer::safetensors::ModelFiles;
use oxinfer::snapshot::{SessionState, SnapReader, SnapWriter};

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn argmax(v: &[f32]) -> u32 {
    oxinfer::sampler::argmax(v)
}

/// The largest difference of two logit rows' log-softmax.
fn far(a: &[f32], b: &[f32]) -> f32 {
    let lse = |v: &[f32]| {
        let m = v.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        m + v.iter().map(|&x| (x - m).exp()).sum::<f32>().ln()
    };
    let (la, lb) = (lse(a), lse(b));
    a.iter().zip(b).map(|(&x, &y)| ((x - la) - (y - lb)).abs()).fold(0.0, f32::max)
}

/// A prompt in two chunks, then `steps` greedy one-token steps (on the host for steps in
/// `host`): every row of logits.
fn run(m: &QwenModel, s: &mut QwenSession, prompt: &[u32], steps: usize, host: std::ops::Range<usize>) -> Vec<Vec<f32>> {
    let half = prompt.len() / 2;
    m.forward(s, &prompt[..half]);
    let mut out = vec![m.forward(s, &prompt[half..])];
    for i in 0..steps {
        let t = argmax(out.last().unwrap());
        let l = if host.contains(&i) {
            oxinfer::gpu::on_cpu(|| m.forward(s, &[t]))
        } else {
            m.forward(s, &[t])
        };
        out.push(l);
    }
    out
}

#[test]
fn q8_host_caches_keep_the_device_bits_save_and_fall_back() {
    oxinfer::gpu::set_kv_fmt(Some(KvCache::Q8));
    let plat = oxinfer::platform::detect();
    let pref = oxinfer::platform::DevicePref::Gpu(oxinfer::platform::GpuKind::Cuda);
    let Ok(Some(_)) = oxinfer::gpu::init(&plat, pref) else {
        assert!(
            !std::env::var("OXINFER_REQUIRE_CUDA").is_ok_and(|v| v == "1"),
            "the CUDA release check requires a working NVIDIA device"
        );
        eprintln!("no CUDA device: skipped");
        return;
    };
    if oxinfer::gpu::host_kv_fmt() != KvCache::Q8 {
        eprintln!("the device's KV copies are not q8 here (exact attention): skipped");
        return;
    }
    let tmp = oxinfer::testdir::path("cuda-q8-kv");
    for name in ["dense", "qwen35"] {
        let dir = tmp.join(name);
        match name {
            "dense" => oxinfer::qwen::tiny::write_dense_device(&dir, false).unwrap(),
            _ => oxinfer::qwen::tiny::write(&dir, false, false).unwrap(),
        }
        let files = ModelFiles::open(&dir, true).unwrap();
        let mut m = QwenModel::load(oxinfer::config::QwenConfig::load(&dir).unwrap(), &files, Quant::Bf16).unwrap();
        let hd = m.cfg.head_dim;
        let want = if hd.is_multiple_of(32) { KvCache::Q8 } else { KvCache::F16 };
        assert_eq!(m.kv_fmt(), KvCache::Q8, "{name}: q8 host caches by default beside q8 device copies");
        // (Long enough for a prompt chunk's rows to come down under the step's kernels.)
        let prompt: Vec<u32> = (0..900u32).map(|j| (j * 97 + 5) % 256).collect();
        let steps = 24;

        // On the device: the same bits with f32 and q8 host caches.
        let mut q = m.new_session();
        let q8_rows = run(&m, &mut q, &prompt, steps, 0..0);
        let q8_bytes = q.cache_bytes();
        m.set_kv_cache(KvCache::F32).unwrap();
        let mut f = m.new_session();
        let f32_rows = run(&m, &mut f, &prompt, steps, 0..0);
        let f32_bytes = f.cache_bytes();
        drop(f);
        for (i, (a, b)) in q8_rows.iter().zip(&f32_rows).enumerate() {
            assert!(bits(a) == bits(b), "{name}: row {i}: q8 host caches moved the device's logits");
        }
        eprintln!("{name}: host caches {f32_bytes} bytes as f32 rows, {q8_bytes} as {want:?} rows");
        // (Qwen3.5's recurrent states, f32 either way, are a share of its bytes.)
        let most = if name == "dense" { 3 } else { 8 };
        assert!(q8_bytes * 10 <= f32_bytes * most, "{name}: {q8_bytes} vs {f32_bytes}");

        // Saved and read back (the rows up as they are into a new copy): the same bits after.
        m.set_kv_cache(KvCache::Q8).unwrap();
        let mut snap = SnapWriter::new(Vec::new()).unwrap();
        q.write_state(&mut snap).unwrap();
        let bytes: std::sync::Arc<[u8]> = snap.finish(serde_json::json!({})).unwrap().0.into();
        let mut back = m.new_session();
        let mut r = SnapReader::from_bytes(bytes).unwrap();
        assert_eq!(r.kv_precision(), Some(if want == KvCache::Q8 { "q8" } else { "f16" }));
        back.read_state(&mut r).unwrap();
        r.finish().unwrap();
        let mut t = argmax(q8_rows.last().unwrap());
        for i in 0..8 {
            let (a, b) = (m.forward(&mut q, &[t]), m.forward(&mut back, &[t]));
            assert!(bits(&a) == bits(&b), "{name}: step {i} after a read back: other logits");
            t = argmax(&a);
        }
        drop((q, back));

        // Host steps in between (a fallback), then the device again: within rounding of an f32
        // host session that did the same.
        let host = 6..12;
        let mut q = m.new_session();
        let q8_rows = run(&m, &mut q, &prompt, steps, host.clone());
        drop(q);
        m.set_kv_cache(KvCache::F32).unwrap();
        let mut f = m.new_session();
        let f32_rows = run(&m, &mut f, &prompt, steps, host.clone());
        drop(f);
        m.set_kv_cache(KvCache::Q8).unwrap();
        let mut worst = 0f32;
        for (i, (a, b)) in q8_rows.iter().zip(&f32_rows).enumerate() {
            assert!(a.iter().all(|x| x.is_finite()), "{name}: row {i}: not finite");
            if i <= host.start {
                assert!(bits(a) == bits(b), "{name}: row {i}: before the host's steps");
            }
            worst = worst.max(far(a, b));
        }
        eprintln!("{name}: host steps over q8 caches: log-probabilities within {worst:.2e} of f32 caches'");
        assert!(worst < 5e-2, "{name}: {worst}");
    }
    std::fs::remove_dir_all(&tmp).ok();
}
