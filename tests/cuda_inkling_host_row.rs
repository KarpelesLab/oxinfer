//! A batched Inkling-2 step on CUDA with one session on the host (`TextLm::forward_batch`): the
//! sessions the device holds are still one pass of rows, and the one it has no room for runs
//! its own pass on the CPU. Before, a single session on the host made every session of the step
//! run a pass of its own, one after the other. Each session's logits are those of its own
//! one-token passes where it is, bit for bit.
//!
//! `OXINFER_INKLING_SESS_MAX=2` stands for the card's memory (two sessions on the device, the
//! third on the host). A tiny random checkpoint in the engine's shapes. Skipped without an
//! NVIDIA GPU.
//!
//! Its own test binary: it sets the process's environment and installs the GPU backend.

#![cfg(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32"))))]

mod isolate;

use oxinfer::generate::TextLm;
use oxinfer::inkling::{Inkling2Config, Inkling2Model, Inkling2Session, tiny};
use oxinfer::model::Quant;
use oxinfer::safetensors::ModelFiles;

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn toks(n: usize, seed: usize) -> Vec<u32> {
    (0..n).map(|i| ((i * 31 + seed * 13 + i / 3) % 250) as u32).collect()
}

#[test]
fn a_session_on_the_host_leaves_the_others_one_pass() {
    let pref = oxinfer::platform::DevicePref::Gpu(oxinfer::platform::GpuKind::Cuda);
    let Ok(Some(_)) = oxinfer::gpu::init(&oxinfer::platform::detect(), pref) else {
        eprintln!("no CUDA device: skipped");
        return;
    };
    // SAFETY: the only test of this binary, before any other thread reads the environment.
    unsafe { std::env::set_var("OXINFER_INKLING_SESS_MAX", "3") };
    let dir = std::env::temp_dir().join(format!("oxinfer-cuda-ink-host-row-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    tiny::write_tiny_metal_wide(&dir, 6).unwrap();
    let files = ModelFiles::open(&dir, true).unwrap();
    let m = Inkling2Model::load(Inkling2Config::load(&dir).unwrap(), &files, Quant::Bf16).unwrap();
    // Four conversations: the device takes the first three, the last stays on the host.
    let lens = [5usize, 23, 140, 9];
    let mut sess: Vec<Inkling2Session> = Vec::new();
    let mut next = Vec::new();
    for (i, &n) in lens.iter().enumerate() {
        let mut s = m.new_session();
        let l = m.forward(&mut s, &toks(n, i));
        if i == 0 && !s.on_device() {
            eprintln!("[no Inkling-2 device engine here: skipped]");
            std::fs::remove_dir_all(&dir).ok();
            return;
        }
        assert_eq!(s.on_device(), i < 3, "session {i}: three places on the device");
        next.push(oxinfer::sampler::argmax(&l));
        sess.push(s);
    }
    // Each alone: one-token passes of a session where the batch's is. (Device sessions one at
    // a time, each in a place freed for it: the batch's three hold every place.)
    let steps = 10;
    let mut want: Vec<Vec<Vec<u32>>> = Vec::new();
    {
        let held: Vec<Inkling2Session> = std::mem::take(&mut sess);
        let mut back = Vec::new();
        for (i, mut s) in held.into_iter().enumerate() {
            let on = s.on_device();
            let mut a = s.clone();
            if on {
                // (The clone took a place too: the original's goes to the host for now.)
                m.release_device(&mut s);
            }
            assert_eq!(a.on_device(), on);
            let mut t = next[i];
            let mut ls = Vec::new();
            for _ in 0..steps {
                let l = m.forward(&mut a, &[t]);
                t = oxinfer::sampler::argmax(&l);
                ls.push(bits(&l));
            }
            assert_eq!(a.on_device(), on, "session {i} alone stays where it was");
            want.push(ls);
            drop(a);
            back.push(s);
        }
        // The first three back on the device, the fourth not.
        for (i, mut s) in back.into_iter().enumerate() {
            if i < 3 {
                assert_eq!(m.claim_device(&mut s), Some(true), "session {i} has its place again");
            }
            assert_eq!(s.on_device(), i < 3);
            sess.push(s);
        }
    }
    let mut rows = 0;
    #[allow(clippy::needless_range_loop)]
    for step in 0..steps {
        // The host's session at a changing place among the rows.
        let mut order: Vec<usize> = (0..4).collect();
        order.rotate_left(step % 4);
        let t: Vec<u32> = order.iter().map(|&j| next[j]).collect();
        let before = Inkling2Model::row_passes();
        let got = {
            let mut each: Vec<Option<&mut Inkling2Session>> = sess.iter_mut().map(Some).collect();
            let mut refs: Vec<&mut Inkling2Session> = order.iter().map(|&j| each[j].take().unwrap()).collect();
            TextLm::forward_batch(&m, &mut refs, &t)
        };
        assert_eq!(
            Inkling2Model::row_passes(),
            before + 1,
            "step {step}: the three device sessions ran as one pass of rows"
        );
        for (g, &j) in got.iter().zip(&order) {
            assert!(bits(g) == want[j][step], "step {step}: session {j} differs from its one-token pass");
            next[j] = oxinfer::sampler::argmax(g);
            rows += 1;
        }
        for (j, s) in sess.iter().enumerate() {
            assert_eq!(s.on_device(), j < 3, "step {step}: session {j} stays where it was");
        }
    }
    eprintln!("[{rows} rows equal their one-token passes, three of four on the device]");
    drop(sess);
    std::fs::remove_dir_all(&dir).ok();
}
