//! Inkling-2 on CUDA with several conversations at once (`src/inkling_cuda.rs`):
//!
//! - prompt checkpoints taken from and restored into the device session: a session cut back to
//!   one gives the logits of a session that ran the same passes up to there, bit for bit, and
//!   never leaves the device (it used to move to the host and back for each checkpoint, its
//!   whole cache copied twice while the other requests waited).
//!
//! A tiny random checkpoint in the engine's shapes (`tiny::write_tiny_metal_wide`), in bf16 and
//! with int8 matrices, f32, f16 and q8 caches. Skipped without an NVIDIA GPU.
//!
//! Its own test binary: it installs the process-wide GPU backend.

#![cfg(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32"))))]

use oxinfer::inkling::{Inkling2Config, Inkling2Model, KvCache, tiny};
use oxinfer::model::Quant;
use oxinfer::safetensors::ModelFiles;
use std::sync::Mutex;

/// One test at a time: they share the device and the process-wide backend.
static ONE: Mutex<()> = Mutex::new(());

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn toks(n: usize, seed: usize) -> Vec<u32> {
    (0..n).map(|i| ((i * 31 + seed * 13 + i / 3) % 250) as u32).collect()
}

/// The tiny checkpoint's files (kept for the process: the models borrow them), or None without
/// a CUDA device.
fn files(tag: &str) -> Option<(&'static ModelFiles, std::path::PathBuf)> {
    let pref = oxinfer::platform::DevicePref::Gpu(oxinfer::platform::GpuKind::Cuda);
    let Ok(Some(_)) = oxinfer::gpu::init(&oxinfer::platform::detect(), pref) else {
        eprintln!("no CUDA device: skipped");
        return None;
    };
    let dir = std::env::temp_dir().join(format!("oxinfer-cuda-ink-rows-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    tiny::write_tiny_metal_wide(&dir, 6).unwrap();
    let files: &'static ModelFiles = Box::leak(Box::new(ModelFiles::open(&dir, true).unwrap()));
    Some((files, dir))
}

fn load(dir: &std::path::Path, files: &'static ModelFiles, quant: Quant, kv: KvCache) -> Inkling2Model<'static> {
    let mut m = Inkling2Model::load(Inkling2Config::load(dir).unwrap(), files, quant).unwrap();
    m.kv = kv;
    m
}

#[test]
fn checkpoints_stay_on_the_device() {
    let _one = ONE.lock().unwrap_or_else(|p| p.into_inner());
    let Some((files, dir)) = files("ckpt") else { return };
    for (quant, kv) in [(Quant::Bf16, KvCache::F32), (Quant::Bf16, KvCache::F16), (Quant::Q8, KvCache::Q8)] {
        let m = load(&dir, files, quant, kv);
        for pass in [1usize, 16, 64] {
            // A checkpoint at `c`, further than the session goes back by itself and than the
            // sliding window, then a cut back to it.
            let (c, past) = (1100usize, 1300usize);
            let first = toks(c + past, 2);
            let after = toks(40, 5);
            let run = |s: &mut oxinfer::inkling::Inkling2Session, t: &[u32]| -> Vec<f32> {
                let mut l = Vec::new();
                for p in t.chunks(pass) {
                    l = m.forward(s, p);
                }
                l
            };
            let mut a = m.new_session();
            run(&mut a, &first[..c]);
            if !a.on_device() {
                eprintln!("[no Inkling-2 device engine here: skipped]");
                std::fs::remove_dir_all(&dir).ok();
                return;
            }
            m.checkpoint(&mut a, 2);
            assert!(a.on_device(), "a checkpoint moved the session to the host");
            run(&mut a, &first[c..]);
            assert!(a.pos - c > m.rollback_limit());
            m.cut_to(&mut a, c).unwrap();
            assert!(a.on_device(), "going back to a checkpoint moved the session to the host");
            assert_eq!(a.pos, c);
            let got = run(&mut a, &after);
            let mut b = m.new_session();
            run(&mut b, &first[..c]);
            let want = run(&mut b, &after);
            assert!(
                bits(&got) == bits(&want),
                "{quant:?} {kv:?}, passes of {pass}: after the checkpoint the logits differ from a fresh session's"
            );
            // A second time from further on, and a row beside another session after it.
            run(&mut a, &first[c..c + 300]);
            m.cut_to(&mut a, c).unwrap();
            let got = run(&mut a, &after);
            assert!(bits(&got) == bits(&want), "{quant:?} {kv:?}, passes of {pass}: the second cut back");
        }
        eprintln!("[{quant:?} {kv:?}: checkpoints on the device]");
    }
    std::fs::remove_dir_all(&dir).ok();
}
