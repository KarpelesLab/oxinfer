//! Half host caches beside half device copies on CUDA (`crate::gpu::host_kv_half`: a session's
//! attention caches are half by default where the device's copies are), on the tiny Qwen3 and
//! Qwen3.5:
//!
//! - prompts (chunked, so later chunks upload nothing and earlier ones come down) and greedy
//!   one-token steps on the device give, bit for bit, the logits of sessions with f32 host
//!   caches (the device's copies hold the same half rows either way), in half the host memory;
//! - a half session saved (`SessionState`, its rows written as half) and read back into a new
//!   one decodes on with the same bits, its rows going up as they are;
//! - steps on the host (`gpu::on_cpu`, a host fallback) over the half caches continue, and the
//!   device takes the session back after them: the logits stay within rounding of an f32 host
//!   session that did the same;
//! - a model streamed from storage that decodes on the CPU (`gpu::set_stream_decode(false)`:
//!   no device copies) keeps f32 host caches, as one whose decode plan cannot be built (on a
//!   card with memory of its own, streamed weights); half ones where it decodes on the device
//!   (`gpu::session_kv_half`: a GB10's streamed units, `cuda::stream_units`).
//!
//! Skipped without an NVIDIA GPU unless OXINFER_REQUIRE_CUDA=1. Its own test binary: it
//! installs the process-wide GPU backend.

#![cfg(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32"))))]

mod isolate;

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
/// `host`): every row of logits, and the session.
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
fn half_host_caches_keep_the_device_bits_save_and_fall_back() {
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
    if !oxinfer::gpu::host_kv_half() {
        eprintln!("the device's KV copies are f32 here (gpu_kv=f32 or exact attention): skipped");
        return;
    }
    let tmp = oxinfer::testdir::path("cuda-host-half");
    for name in ["dense", "qwen35"] {
        let dir = tmp.join(name);
        match name {
            "dense" => oxinfer::qwen::tiny::write_dense_device(&dir, false).unwrap(),
            _ => oxinfer::qwen::tiny::write(&dir, false, false).unwrap(),
        }
        let files = ModelFiles::open(&dir, true).unwrap();
        let mut m = QwenModel::load(oxinfer::config::QwenConfig::load(&dir).unwrap(), &files, Quant::Bf16).unwrap();
        assert!(m.kv_half(), "{name}: half host caches by default beside half device copies");
        let prompt: Vec<u32> = (0..300u32).map(|j| (j * 97 + 5) % 256).collect();
        let steps = 24;

        // On the device: the same bits with f32 and half host caches, half the memory.
        let mut h = m.new_session();
        let half_rows = run(&m, &mut h, &prompt, steps, 0..0);
        let half_bytes = h.cache_bytes();
        m.set_kv_half(false).unwrap();
        let mut f = m.new_session();
        let f32_rows = run(&m, &mut f, &prompt, steps, 0..0);
        let f32_bytes = f.cache_bytes();
        drop(f);
        for (i, (a, b)) in half_rows.iter().zip(&f32_rows).enumerate() {
            assert!(bits(a) == bits(b), "{name}: row {i}: half host caches moved the device's logits");
        }
        eprintln!("{name}: host caches {f32_bytes} bytes as f32 rows, {half_bytes} as half rows");
        // (Qwen3.5's recurrent states, f32 either way, are a share of its bytes.)
        let most = if name == "dense" { 6 } else { 9 };
        assert!(half_bytes * 10 <= f32_bytes * most, "{name}: {half_bytes} vs {f32_bytes}");

        // Saved and read back: the same bits after.
        m.set_kv_half(true).unwrap();
        let mut snap = SnapWriter::new(Vec::new()).unwrap();
        h.write_state(&mut snap).unwrap();
        let bytes: std::sync::Arc<[u8]> = snap.finish(serde_json::json!({})).unwrap().0.into();
        let mut back = m.new_session();
        let mut r = SnapReader::from_bytes(bytes).unwrap();
        back.read_state(&mut r).unwrap();
        r.finish().unwrap();
        let mut t = argmax(half_rows.last().unwrap());
        for i in 0..8 {
            let (a, b) = (m.forward(&mut h, &[t]), m.forward(&mut back, &[t]));
            assert!(bits(&a) == bits(&b), "{name}: step {i} after a read back: other logits");
            t = argmax(&a);
        }
        drop((h, back));

        // Host steps in between (a fallback), then the device again: within rounding of an f32
        // host session that did the same.
        let host = 6..12;
        let mut h = m.new_session();
        let half_rows = run(&m, &mut h, &prompt, steps, host.clone());
        drop(h);
        m.set_kv_half(false).unwrap();
        let mut f = m.new_session();
        let f32_rows = run(&m, &mut f, &prompt, steps, host.clone());
        drop(f);
        m.set_kv_half(true).unwrap();
        let mut worst = 0f32;
        for (i, (a, b)) in half_rows.iter().zip(&f32_rows).enumerate() {
            assert!(a.iter().all(|x| x.is_finite()), "{name}: row {i}: not finite");
            // (Before the host's steps, the device's bits.)
            if i <= host.start {
                assert!(bits(a) == bits(b), "{name}: row {i}: before the host's steps");
            }
            worst = worst.max(far(a, b));
        }
        eprintln!("{name}: host steps over half caches: log-probabilities within {worst:.2e} of f32 caches'");
        assert!(worst < 2e-2, "{name}: {worst}");
    }
    std::fs::remove_dir_all(&tmp).ok();
}

#[test]
fn host_caches_stay_f32_where_the_steps_are_the_hosts() {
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
    if !oxinfer::gpu::host_kv_half() {
        eprintln!("the device's KV copies are f32 here (gpu_kv=f32 or exact attention): skipped");
        return;
    }
    let dir = oxinfer::testdir::path("cuda-host-half-streamed");
    oxinfer::qwen::tiny::write_dense_device(&dir, false).unwrap();
    // (Mapped: streaming reads the files' pages.)
    let files = ModelFiles::open(&dir, false).unwrap();
    let mut m = QwenModel::load(oxinfer::config::QwenConfig::load(&dir).unwrap(), &files, Quant::Bf16).unwrap();
    let _s = oxinfer::stream::attach_qwen(&mut m, None, &[&files], 0, oxinfer::stream::StreamOptions::default()).unwrap();
    let prompt: Vec<u32> = (0..40u32).map(|j| (j * 97 + 5) % 256).collect();
    // Decoding on the CPU (`gpu::set_stream_decode(false)`): no device copies, so f32 rows
    // (the host's attention reads them as they are).
    oxinfer::gpu::set_stream_decode(Some(false));
    let host = m.kv_half();
    let mut f = m.new_session();
    let rows = m.forward(&mut f, &prompt);
    let f32_bytes = f.cache_bytes();
    // (Like-for-like with a device that decodes: `on_cpu_alike` keeps the device's half.)
    let alike = oxinfer::gpu::on_cpu_alike(|| m.kv_half());
    oxinfer::gpu::set_stream_decode(None);
    assert!(!host, "a streamed model decoding on the CPU: f32 host caches");
    assert!(alike, "inside on_cpu_alike: the device's precision");
    assert!(rows.iter().all(|x| x.is_finite()));
    // Decoding on the device (the default): half while its plan is not known to be
    // impossible, then as the plan was built. (On a card with memory of its own CUDA's plans
    // decline graphs with streamed weights: a streamed layer would cross the bus every token;
    // docs/performance.md, "Streamed weights and CUDA decode plans". This model, streamed with
    // no resident layer, is all streamed units: its steps are the host's, and so f32 again.
    // On a DGX Spark's GB10, whose GPU reads the host's pages in place, the plans take
    // streamed units (`cuda::stream_units`) where the matrices are aligned for the kernels'
    // 16-byte loads: the GGUF form below.)
    assert!(m.kv_half(), "a streamed model to decode on the device: half host caches");
    let mut h = m.new_session();
    m.forward(&mut h, &prompt);
    assert!(h.cache_bytes() * 10 <= f32_bytes * 6, "{} vs {f32_bytes}", h.cache_bytes());
    let plan = m.gpu_decode_available();
    eprintln!("streamed tiny Qwen3: a decode plan on the device: {plan}");
    assert_eq!(
        m.kv_half(),
        plan,
        "half host caches where the plan is, f32 where it cannot be built"
    );
    if !oxinfer::cuda::stream_units() {
        assert!(!plan, "a card with memory of its own: no streamed units");
    }
    drop((h, f));
    m.set_stream(None);
    drop(m);

    // The same model as a GGUF file (its data 32-byte aligned), streamed: on a GB10 a decode
    // plan with streamed units and half host caches; elsewhere declined, f32.
    let gguf = dir.join("tiny-qwen3-q8_0.gguf");
    oxinfer::qwen::tiny::write_qwen3_gguf(&dir, &gguf, &|t, _| {
        (t.starts_with("blk.") && !t.contains("norm")).then_some(oxinfer::ggml::GgmlType::Q8_0)
    })
    .unwrap();
    let files = ModelFiles::open(&gguf, false).unwrap();
    let mut m = QwenModel::load(oxinfer::config::QwenConfig::load(&gguf).unwrap(), &files, Quant::Bf16).unwrap();
    let _s = oxinfer::stream::attach_qwen(&mut m, None, &[&files], 0, oxinfer::stream::StreamOptions::default()).unwrap();
    let mut h = m.new_session();
    m.forward(&mut h, &prompt);
    let plan = m.gpu_decode_available();
    eprintln!("streamed tiny Qwen3 GGUF: a decode plan on the device: {plan}");
    assert_eq!(
        plan,
        oxinfer::cuda::stream_units(),
        "streamed units where the device reads the host's pages"
    );
    assert_eq!(m.kv_half(), plan, "half host caches where the plan is");
    drop(h);
    m.set_stream(None);
    drop(m);
    std::fs::remove_dir_all(&dir).ok();
}
