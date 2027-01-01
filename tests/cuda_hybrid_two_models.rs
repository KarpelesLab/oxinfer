//! Two models in one process, one of them split between host and device (`cuda::set_card`: a
//! card of so many bytes, this process's allocations its used part): the room a growing split
//! leaves for its device layers' KV copies is its own sessions' to take, not the other
//! model's. The tiny Qwen3 at 16 layers, split, beside the same at 4 layers (its whole plans
//! on the device) whose sessions hold more KV copies than the split counts for its own.
//!
//! The split counted the copies of every session of the process as its own made already: a
//! look at it saw the room its copies still take as free once the other model's sessions held
//! that much, and took it for more layers (as `tests/cuda_hybrid_release.rs`'s split did before
//! it counted its copies at all).
//!
//! Skipped without a CUDA device. Its own test binary: it installs the process-wide backend
//! and sets the card.

#![cfg(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32"))))]

mod isolate;

use oxinfer::model::Quant;
use oxinfer::qwen::QwenModel;
use oxinfer::safetensors::ModelFiles;
use std::path::Path;

const LAYERS: usize = 16;
const MB: u64 = 1 << 20;

fn prompt(n: usize, seed: u32) -> Vec<u32> {
    (0..n as u32).map(|i| (i * 37 + seed * 11 + 5) % 256).collect()
}

fn load(dir: &Path) -> QwenModel<'static> {
    let files: &'static ModelFiles = Box::leak(Box::new(ModelFiles::open(dir, true).unwrap()));
    let mut m = QwenModel::load(oxinfer::config::QwenConfig::load(dir).unwrap(), files, Quant::Bf16).unwrap();
    m.set_kv_half(true).unwrap();
    m
}

/// The device's layers of `m` now (0: none).
fn on_device(m: &QwenModel) -> usize {
    m.device_layers().map_or(0, |r| r.len())
}

/// The device layers of a new model of `dir` on a card of `card` bytes after a prompt pass
/// (all of them: not split).
fn layers_on(dir: &Path, p: &[u32], card: u64) -> usize {
    oxinfer::cuda::set_card(Some(card), 0);
    let m = load(dir);
    m.forward(&mut m.new_session(), p);
    let n = match m.device_layers() {
        Some(r) => r.len(),
        None if m.gpu_decode_available() => LAYERS,
        None => 0,
    };
    drop(m);
    n
}

#[test]
fn a_split_counts_its_own_kv_copies_not_another_models() {
    // (The split's room without the host layers' card plan, whose buffers and slots take
    // most of a test's card: `tests/cuda_hybrid_card.rs` checks the split with it.)
    // SAFETY: first thing in the process's only test, before any other thread reads it.
    unsafe {
        // Mapped weights bypass the host/device split on unified-memory GPUs.
        std::env::set_var("OXINFER_CUDA_MAP", "0");
        std::env::set_var("OXINFER_GPU_CARD", "0");
    }
    let root = oxinfer::testdir::path("cuda-hybrid-two-models");
    let (big, small) = (root.join("big"), root.join("small"));
    oxinfer::qwen::tiny::write_dense_device_layers(&big, LAYERS).unwrap();
    oxinfer::qwen::tiny::write_dense_device_layers(&small, 4).unwrap();
    let p = prompt(45, 3);
    let plat = oxinfer::platform::detect();
    let Ok(Some(be)) = oxinfer::gpu::init(&plat, oxinfer::platform::DevicePref::Auto) else {
        eprintln!("[no GPU backend: skipped]");
        return;
    };
    if !be.name().starts_with("cuda") {
        eprintln!("[not a CUDA device: skipped]");
        return;
    }
    oxinfer::gpu::decode::set_hybrid_look(std::time::Duration::ZERO);
    // The smallest card (MB) on which the large model alone takes 12 layers at least.
    let (mut lo, mut hi) = (0u64, 4096u64);
    while hi - lo > 1 {
        let mid = (lo + hi) / 2;
        if layers_on(&big, &p, mid * MB) >= 12 {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    let k = layers_on(&big, &p, hi * MB);
    // The smallest card on which it takes 14: a split of 12 looked at there stays, leaving its
    // copies their room (`tests/cuda_hybrid_release.rs`).
    let (mut lo2, mut to) = (hi, 4096u64);
    while to - lo2 > 1 {
        let mid = (lo2 + to) / 2;
        if layers_on(&big, &p, mid * MB) >= 14 {
            to = mid;
        } else {
            lo2 = mid;
        }
    }
    // (12 layers' copies of 8,192 positions: 48 MB.)
    let planned = 48 * MB;

    // The split decided on that card, its session dropped.
    oxinfer::cuda::set_card(Some(hi * MB), 0);
    let m = load(&big);
    m.forward(&mut m.new_session(), &p);
    assert_eq!(on_device(&m), k, "the split on a card of {hi} MB");
    let mine = oxinfer::cuda::card_held();

    // The small model beside it (a card with room for it too), whole on the device, its
    // sessions holding more KV copies than the split counts for its own.
    oxinfer::cuda::set_card(Some(4096 * MB), 0);
    let other = load(&small);
    let mut sessions = Vec::new();
    while (oxinfer::cuda::kv_copies_bytes() as u64) < planned + planned / 2 {
        let mut s = other.new_session();
        other.forward(&mut s, &prompt(600, sessions.len() as u32));
        sessions.push(s);
        assert!(sessions.len() < 4096, "the small model's sessions hold no KV copies on the device");
    }
    assert!(other.gpu_decode_available(), "the small model's plans on the device");
    let theirs = oxinfer::cuda::card_held() - mine;
    eprintln!(
        "the small model: {} sessions, {} MB of KV copies, {} MB on the card in all",
        sessions.len(),
        oxinfer::cuda::kv_copies_bytes() >> 20,
        theirs >> 20
    );

    // A card on which the large model alone takes 14 layers, and the small model's memory
    // besides: the split looked at again stays (counting the small model's copies as its own,
    // it left its own copies 18 MB instead of 48 and took the rest for more layers).
    oxinfer::gpu::decode::set_hybrid_growth(0);
    oxinfer::cuda::set_card(Some(to * MB + theirs), 0);
    m.forward(&mut m.new_session(), &p);
    let looked = on_device(&m);
    eprintln!("a split of {k} layers beside the small model's sessions, a card of {to} MB and theirs: {looked} after a look");
    assert_eq!(looked, k, "the split looked at again beside another model's KV copies");
    // (The other model's copies are still there.)
    assert!(oxinfer::cuda::kv_copies_bytes() as u64 >= planned + planned / 2);
    drop(m);
    drop(sessions);
    drop(other);
    oxinfer::cuda::set_card(None, 0);
    std::fs::remove_dir_all(&root).ok();
}
