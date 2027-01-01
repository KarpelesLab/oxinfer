//! A CUDA step's new keys and values brought down as the device's copies hold them (half or q8
//! head rows, `dkv_pack`) for host caches of the copies' formats, instead of the step's f32 rows
//! rounded (quantized) on the host (`cuda::set_kv_down_half`, `OXINFER_CUDA_KV_DOWN_HALF=0`):
//! the host's rows are the same bytes either way, and so are the logits.
//!
//! For half and q8 copies (`gpu::set_kv_fmt`), on the tiny Qwen3 (heads of 64: q8 rows) and the
//! tiny Qwen3.5 (Gated DeltaNet layers, then an attention one): a prompt, one-token steps, a
//! greedy chain on the device (`TextLm::decode_greedy`) and batched rows of three sessions
//! (`TextLm::forward_batch`), each session saved (`write_state`: its host caches' rows) and
//! compared byte for byte with the same run bringing f32 rows down.
//!
//! Skipped without an NVIDIA GPU. Its own test binary: it sets the process-wide device copies'
//! format and installs the GPU backend.

#![cfg(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32"))))]

mod isolate;

use oxinfer::generate::Chain;
use oxinfer::inkling::KvCache;
use oxinfer::model::Quant;
use oxinfer::qwen::{QwenModel, QwenSession};
use oxinfer::safetensors::ModelFiles;
use oxinfer::sampler::argmax;
use oxinfer::snapshot::{SessionState, SnapWriter};

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn saved(s: &QwenSession) -> Vec<u8> {
    let mut snap = SnapWriter::new(Vec::new()).unwrap();
    s.write_state(&mut snap).unwrap();
    snap.finish(serde_json::json!({})).unwrap().0
}

/// Every logit row of the run, and each of its sessions saved.
fn run(m: &QwenModel) -> (Vec<Vec<f32>>, Vec<Vec<u8>>) {
    let mut out = Vec::new();
    let mut ss: Vec<QwenSession> = (0..3).map(|_| m.new_session()).collect();
    let mut next = Vec::new();
    for (i, s) in ss.iter_mut().enumerate() {
        let p: Vec<u32> = (0..40 + 7 * i as u32).map(|j| (j * 97 + 5 + i as u32) % 256).collect();
        let l = m.forward(s, &p);
        next.push(argmax(&l));
        out.push(l);
    }
    // One-token steps.
    for _ in 0..6 {
        let l = m.forward(&mut ss[0], &[next[0]]);
        next[0] = argmax(&l);
        out.push(l);
    }
    // A greedy chain on the device.
    let mut toks = Vec::new();
    let n = m.decode_greedy(&mut ss[1], next[1], 8, &mut |t| {
        toks.push(t);
        Chain::Go
    });
    assert_eq!(n, Some(8), "a greedy chain on the device");
    next[1] = *toks.last().unwrap();
    out.push(toks.iter().map(|&t| t as f32).collect());
    // Batched rows.
    for _ in 0..5 {
        let mut refs: Vec<&mut QwenSession> = ss.iter_mut().collect();
        let ls = m.forward_batch(&mut refs, &next);
        for (j, l) in ls.into_iter().enumerate() {
            next[j] = argmax(&l);
            out.push(l);
        }
    }
    (out, ss.iter().map(saved).collect())
}

#[test]
fn packed_rows_down_keep_the_host_rows() {
    // Keep the recurrent chain in the comparison on unified-memory GPUs.
    // Their default in-place states decline chains (covered by cuda_chain).
    // SAFETY: the only test of this binary, before backend initialization.
    unsafe { std::env::set_var("OXINFER_CUDA_HOST_STATES", "0") };
    let plat = oxinfer::platform::detect();
    let pref = oxinfer::platform::DevicePref::Gpu(oxinfer::platform::GpuKind::Cuda);
    let Ok(Some(_)) = oxinfer::gpu::init(&plat, pref) else {
        eprintln!("no CUDA device: skipped");
        return;
    };
    let tmp = oxinfer::testdir::path("cuda-kv-down-packed");
    for fmt in [KvCache::F16, KvCache::Q8] {
        oxinfer::gpu::set_kv_fmt(Some(fmt));
        if oxinfer::gpu::host_kv_fmt() != fmt {
            eprintln!("{fmt:?}: the device's KV copies are not so here (exact attention): skipped");
            continue;
        }
        for name in ["dense", "qwen35"] {
            let dir = tmp.join(name);
            if !dir.exists() {
                match name {
                    "dense" => oxinfer::qwen::tiny::write_dense_device(&dir, false).unwrap(),
                    _ => oxinfer::qwen::tiny::write(&dir, false, false).unwrap(),
                }
            }
            let files = ModelFiles::open(&dir, true).unwrap();
            let m = QwenModel::load(oxinfer::config::QwenConfig::load(&dir).unwrap(), &files, Quant::Bf16).unwrap();
            oxinfer::cuda::set_kv_down_half(Some(false));
            let (want, want_saved) = run(&m);
            oxinfer::cuda::set_kv_down_half(Some(true));
            let before = oxinfer::cuda::kv_packed_steps();
            let (got, got_saved) = run(&m);
            let packed = oxinfer::cuda::kv_packed_steps() - before;
            eprintln!("{fmt:?} {name}: {packed} steps brought their keys and values down packed");
            assert!(packed >= 6 + 8 + 5, "{fmt:?} {name}: {packed} packed steps");
            assert_eq!(got.len(), want.len());
            for (i, (a, b)) in got.iter().zip(&want).enumerate() {
                assert!(bits(a) == bits(b), "{fmt:?} {name}: row {i}: other logits");
            }
            for (i, (a, b)) in got_saved.iter().zip(&want_saved).enumerate() {
                assert!(a == b, "{fmt:?} {name}: session {i}: other host rows");
            }
        }
    }
    oxinfer::cuda::set_kv_down_half(None);
    std::fs::remove_dir_all(&tmp).ok();
}
