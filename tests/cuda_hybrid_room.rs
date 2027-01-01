//! A split between host and device decided on a card with little room (`cuda::set_card`: a
//! card of so many bytes, this process's allocations its used part, so that what other
//! processes hold of the real card does not move the decisions), the tiny Qwen3 at 16 layers
//! (`oxinfer::qwen::tiny::write_dense_device_layers`):
//!
//! - a card with room for some of the layers splits the model with fewer of them on the
//!   device than a larger card does, and once the card has room again (another process gave
//!   it back: 512 MB more free than after the split was built) the split grows;
//! - a card of which another process took memory between the decision's look and the build
//!   (`hidden`) splits the model as a card with that much less memory does: the build looks
//!   at the free memory again (plans that find no room give the layers their allocation
//!   lacked to the host and are built again: `gpu::decode::hybrid_build`'s unit test; a fixed
//!   step four times, then no split at all, ran such a model on the host for good);
//! - a card without room for a useful split runs the model on the host (the CPU's logits bit
//!   for bit), and splits it once the card has room;
//! - within each split, the prompt pass is the same bits each time, and a verification pass of
//!   drafts and batched rows give each token its one-token step's bits.
//!
//! Skipped without a CUDA device. Its own test binary: it installs the process-wide backend
//! and sets the card.

#![cfg(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32"))))]

mod isolate;

use oxinfer::model::Quant;
use oxinfer::qwen::QwenModel;
use oxinfer::safetensors::ModelFiles;
use oxinfer::sampler::argmax;
use std::path::Path;

const LAYERS: usize = 16;
const MB: u64 = 1 << 20;

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn prompt(n: usize, seed: u32) -> Vec<u32> {
    (0..n as u32).map(|i| (i * 37 + seed * 11 + 5) % 256).collect()
}

fn load(dir: &Path) -> QwenModel<'static> {
    let files: &'static ModelFiles = Box::leak(Box::new(ModelFiles::open(dir, true).unwrap()));
    let mut m = QwenModel::load(oxinfer::config::QwenConfig::load(dir).unwrap(), files, Quant::Bf16).unwrap();
    // (The host's caches as the device's copies are: half.)
    m.set_kv_half(true).unwrap();
    m
}

/// The device's layers of `m` now (0: none).
fn on_device(m: &QwenModel) -> usize {
    m.device_layers().map_or(0, |r| r.len())
}

/// A prompt pass then `n` one-token steps: the logits of each.
fn greedy(m: &QwenModel, p: &[u32], n: usize) -> Vec<Vec<f32>> {
    let mut s = m.new_session();
    let mut out = vec![m.forward(&mut s, p)];
    for _ in 0..n {
        let t = argmax(out.last().unwrap());
        out.push(m.forward(&mut s, &[t]));
    }
    out
}

/// Within the split in use: the prompt pass the same bits twice, a verification pass of 5
/// drafts and batched rows each token its one-token step's bits.
fn within(name: &str, m: &QwenModel, p: &[u32]) {
    let from = m.device_layers();
    let a = m.forward(&mut m.new_session(), p);
    let b = m.forward(&mut m.new_session(), p);
    assert_eq!(bits(&a), bits(&b), "{name}: the prompt pass again");
    let mut sv = m.new_session();
    m.forward(&mut sv, p);
    let mut ss = sv.clone();
    let toks: Vec<u32> = (0..5u32).map(|i| (i * 53 + 7) % 256).collect();
    let (_, lv) = m.gpu_verify_hidden(&mut sv, &toks, false).expect("a hybrid verification pass");
    let v = m.cfg.vocab_size;
    for (j, &t) in toks.iter().enumerate() {
        let l = m.forward(&mut ss, &[t]);
        assert_eq!(bits(&lv[j * v..(j + 1) * v]), bits(&l), "{name}: verified token {j}");
    }
    let lens = [3usize, 9, 33, 40];
    let mut alone = Vec::new();
    let mut next = Vec::new();
    for (i, &n) in lens.iter().enumerate() {
        let mut s = m.new_session();
        next.push(argmax(&m.forward(&mut s, &prompt(n, i as u32 + 7))));
        alone.push(s);
    }
    let mut rows = alone.clone();
    for step in 0..4 {
        let want: Vec<Vec<f32>> = alone.iter_mut().zip(&next).map(|(s, &t)| m.forward(s, &[t])).collect();
        let mut refs: Vec<_> = rows.iter_mut().collect();
        let got = m.forward_batch(&mut refs, &next);
        for (j, (g, w)) in got.iter().zip(&want).enumerate() {
            assert_eq!(bits(g), bits(w), "{name} step {step}, session {j}: rows");
            next[j] = argmax(w);
        }
    }
    assert_eq!(m.device_layers(), from, "{name}: the split moved during the checks");
}

#[test]
fn hybrid_split_finds_room() {
    // (The split's room without the host layers' card plan, whose buffers and slots take
    // most of a test's card: `tests/cuda_hybrid_card.rs` checks the split with it.)
    // SAFETY: first thing in the process's only test, before any other thread reads it.
    unsafe {
        // Mapped weights bypass the host/device split on unified-memory GPUs.
        std::env::set_var("OXINFER_CUDA_MAP", "0");
        std::env::set_var("OXINFER_GPU_CARD", "0");
    }
    let dir = oxinfer::testdir::path("cuda-hybrid-room");
    oxinfer::qwen::tiny::write_dense_device_layers(&dir, LAYERS).unwrap();
    let p = prompt(45, 3);
    let host = greedy(&load(&dir), &p, 4);
    let plat = oxinfer::platform::detect();
    let Ok(Some(be)) = oxinfer::gpu::init(&plat, oxinfer::platform::DevicePref::Auto) else {
        eprintln!("[no GPU backend: skipped]");
        return;
    };
    if !be.name().starts_with("cuda") {
        eprintln!("[not a CUDA device: skipped]");
        return;
    }
    // (Looks at a split, or at a model waiting for one, at every pass.)
    oxinfer::gpu::decode::set_hybrid_look(std::time::Duration::ZERO);
    // The device's layers a new model takes on a card of `card` MB (`hidden` MB of it taken
    // by another process that its free memory does not show): all of them for a model that
    // fits with its plans' margins, which is not split.
    let split_on = |card: u64, hidden: u64| {
        oxinfer::cuda::set_card(Some(card * MB), hidden * MB);
        let m = load(&dir);
        m.forward(&mut m.new_session(), &p);
        let n = match m.device_layers() {
            Some(r) => r.len(),
            None if m.gpu_decode_available() => LAYERS,
            None => 0,
        };
        drop(m);
        assert_eq!(
            oxinfer::cuda::card_held(),
            0,
            "the device memory of a model dropped, on a card of {card} MB"
        );
        n
    };
    // The smallest card (MB) on which a new model takes `n` of the layers at least.
    let card_for = |n: usize| {
        let (mut lo, mut hi) = (0u64, 4096u64);
        while hi - lo > 1 {
            let mid = (lo + hi) / 2;
            if split_on(mid, 0) >= n {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        hi
    };
    // A card with room for all the layers but one (the host keeps one), not for the whole
    // model's plans with their margins, and one with room for a quarter of them.
    let big = card_for(LAYERS - 1);
    assert_eq!(split_on(big, 0), LAYERS - 1, "the split on a card of {big} MB");
    let small = card_for(LAYERS / 4);
    let few = split_on(small, 0);
    assert!(few < LAYERS / 2, "{few} layers on the device on a card of {small} MB");
    eprintln!("a card of {small} MB: {few} layers on the device, {big} MB: {}", LAYERS - 1);

    // Room for few layers, then the room returns: the split grows.
    oxinfer::cuda::set_card(Some(small * MB), 0);
    let m = load(&dir);
    let first = greedy(&m, &p, 4);
    assert_eq!(on_device(&m), few, "a split on the small card");
    within("the small card", &m, &p);
    // (Beside the old split's plans until the new one's are built, and 512 MB more free
    // than after the split was built: `gpu::decode::ROOM_GROWTH_MB`.)
    oxinfer::cuda::set_card(Some((big + 600) * MB), 0);
    let grown = greedy(&m, &p, 4);
    assert!(
        on_device(&m) > few,
        "the split did not grow: {} layers on the device",
        on_device(&m)
    );
    within("the card with room again", &m, &p);
    for (i, (a, b)) in first.iter().zip(&grown).enumerate() {
        assert_eq!(argmax(a), argmax(b), "step {i}: other greedy tokens after the split grew");
    }
    drop(m);

    // Memory taken between the decision's look and the build: the build takes the layers
    // the card now has room for.
    let taken = big - small;
    oxinfer::cuda::set_card(Some(big * MB), taken * MB);
    let m = load(&dir);
    m.forward(&mut m.new_session(), &p);
    let n = on_device(&m);
    assert_eq!(n, few, "{taken} MB taken behind the decision's back: {n} layers on the device");
    within("the card taken from", &m, &p);
    drop(m);

    // No room for a useful split: the host's passes (the CPU's bits), then a split once the
    // card has room.
    oxinfer::cuda::set_card(Some(16 * MB), 0);
    let m = load(&dir);
    let waiting = greedy(&m, &p, 4);
    assert_eq!(on_device(&m), 0, "a split on a card without room");
    for (i, (a, b)) in waiting.iter().zip(&host).enumerate() {
        assert_eq!(bits(a), bits(b), "pass {i} waiting for room: not the CPU's bits");
    }
    oxinfer::cuda::set_card(Some(big * MB), 0);
    let later = greedy(&m, &p, 4);
    assert!(on_device(&m) > 0, "no split once the card had room");
    within("the card with room at last", &m, &p);
    for (i, (a, b)) in later.iter().zip(&host).enumerate() {
        assert_eq!(argmax(a), argmax(b), "step {i}: other greedy tokens on the split");
    }
    drop(m);
    oxinfer::cuda::set_card(None, 0);
    std::fs::remove_dir_all(&dir).ok();
}
