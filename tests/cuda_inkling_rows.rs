//! Inkling-2 on CUDA with several conversations at once (`src/inkling_cuda.rs`):
//!
//! - the decode steps of several sessions as one pass (`Inkling2Model::forward_rows`, what
//!   `TextLm::forward_batch` runs for the server's concurrent requests): every row's logits are
//!   those of its session's own one-token pass, bit for bit, the sessions where theirs are;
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

mod isolate;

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
fn batched_rows_are_one_token_passes_bit_for_bit() {
    let _one = ONE.lock().unwrap_or_else(|p| p.into_inner());
    let Some((files, dir)) = files("rows") else { return };
    for (quant, kv) in [
        (Quant::Bf16, KvCache::F32),
        (Quant::Q8, KvCache::F32),
        (Quant::Bf16, KvCache::F16),
        (Quant::Bf16, KvCache::Q8),
    ] {
        let m = load(&dir, files, quant, kv);
        // Prompts shorter and longer than the sliding window, one past the first growth of the
        // full layers' caches (4096 positions) on the way; the last one the third's prompt
        // again, so two rows of a pass choose the same experts with the same input (a routed
        // expert is read once for the rows of a pass that chose it).
        let lens = [2usize, 7, 19, 45, 130, 1030, 4090, 19];
        let mut alone = Vec::new();
        let mut next = Vec::new();
        for (i, &n) in lens.iter().enumerate() {
            let mut s = m.new_session();
            let l = m.forward(&mut s, &toks(n, i % 7));
            if !s.on_device() {
                eprintln!("[no Inkling-2 device engine here: skipped]");
                std::fs::remove_dir_all(&dir).ok();
                return;
            }
            next.push(oxinfer::sampler::argmax(&l));
            alone.push(s);
        }
        let mut batch = alone.clone();
        let mut rows = 0;
        for step in 0..14 {
            let want: Vec<Vec<f32>> = alone.iter_mut().zip(&next).map(|(s, &t)| m.forward(s, &[t])).collect();
            // Rows of 2 to all the sessions, a changing set in a changing order (the others
            // step alone).
            let k = 2 + step % (lens.len() - 1);
            let mut order: Vec<usize> = (0..lens.len()).collect();
            order.rotate_left(step % lens.len());
            if step % 3 == 1 {
                order.reverse();
            }
            let (ins, outs) = order.split_at(k);
            let t: Vec<u32> = ins.iter().map(|&j| next[j]).collect();
            // (In `ins` order: the rows' tokens are.)
            let mut each: Vec<Option<&mut _>> = batch.iter_mut().map(Some).collect();
            let mut refs: Vec<&mut _> = ins.iter().map(|&j| each[j].take().unwrap()).collect();
            let got = m.forward_rows(&mut refs, &t).expect("the CUDA engine takes a pass of rows");
            for &j in outs {
                assert!(bits(&m.forward(&mut batch[j], &[next[j]])) == bits(&want[j]));
            }
            for (g, &j) in got.iter().zip(ins) {
                assert_eq!(g.len(), want[j].len());
                assert!(
                    bits(g) == bits(&want[j]),
                    "{quant:?} {kv:?} step {step}: the row of session {j} (of {k} rows) differs from its one-token pass"
                );
                rows += 1;
            }
            for (a, b) in alone.iter().zip(&batch) {
                assert_eq!(a.pos, b.pos);
                assert!(b.on_device());
            }
            next = want.iter().map(|l| oxinfer::sampler::argmax(l)).collect();
        }
        eprintln!("[{quant:?} {kv:?}: {rows} batched rows equal their one-token passes]");
    }
    std::fs::remove_dir_all(&dir).ok();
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
