//! What a split between host and device holds on the card (`cuda::set_card`: a card of so
//! many bytes, this process's allocations its used part), the tiny Qwen3 at 16 layers
//! (`oxinfer::qwen::tiny::write_dense_device_layers`):
//!
//! - a model too large for a card without room for a useful split holds none of its layers'
//!   weights there while it waits (the room's probe sent the last one up);
//! - a build of a split's plans that sent up some of its weights and then found no room
//!   (`cuda::card_spike`: another process's passing use of the card) gives layers to the
//!   host, and the card then holds what a split decided with those layers holds, not the
//!   weights of the layers that went to the host as well;
//! - a split that grows (the room returned) counts the room its device layers' KV copies
//!   still take as their sessions grow: it takes no more of the layers than a split decided
//!   on that card does (it took the room left for those copies for more layers).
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

/// What a new model did on a card of `card` MB (`spike`: [`oxinfer::cuda::card_spike`]'s
/// bytes) after a prompt pass, its session dropped: its device layers, the bytes it held on
/// the card (weights and plans' buffers), the bytes it allocated in all.
fn run(dir: &Path, p: &[u32], card: u64, spike: Option<u64>) -> (usize, u64, u64) {
    oxinfer::cuda::set_card(Some(card * MB), 0);
    if let Some(a) = spike {
        oxinfer::cuda::card_spike(a);
    }
    let m = load(dir);
    m.forward(&mut m.new_session(), p);
    let n = match m.device_layers() {
        Some(r) => r.len(),
        None if m.gpu_decode_available() => LAYERS,
        None => 0,
    };
    let r = (n, oxinfer::cuda::card_held(), oxinfer::cuda::card_made());
    drop(m);
    assert_eq!(
        oxinfer::cuda::card_held(),
        0,
        "the device memory of a model dropped, a card of {card} MB"
    );
    r
}

#[test]
fn hybrid_split_holds_what_it_runs() {
    // (The split's room without the host layers' card plan, whose buffers and slots take
    // most of a test's card: `tests/cuda_hybrid_card.rs` checks the split with it.)
    // SAFETY: first thing in the process's only test, before any other thread reads it.
    unsafe {
        // Mapped weights bypass the host/device split on unified-memory GPUs.
        std::env::set_var("OXINFER_CUDA_MAP", "0");
        std::env::set_var("OXINFER_GPU_CARD", "0");
    }
    let dir = oxinfer::testdir::path("cuda-hybrid-release");
    oxinfer::qwen::tiny::write_dense_device_layers(&dir, LAYERS).unwrap();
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
    // The smallest card (MB) on which a new model takes `n` of the layers at least (all of
    // them: a model that fits, not split).
    let card_for = |n: usize| {
        let (mut lo, mut hi) = (0u64, 4096u64);
        while hi - lo > 1 {
            let mid = (lo + hi) / 2;
            if run(&dir, &p, mid, None).0 >= n {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        hi
    };

    // No room for a useful split: the model waits on the host, holding no layer's weights
    // (the probe's last layer freed); what the probe allocated in all.
    let one = card_for(1);
    let (n, waiting, probe) = run(&dir, &p, one - 1, None);
    assert_eq!(n, 0, "a split on a card of {} MB", one - 1);
    // (bf16: q and o 256 x 256, k and v 128 x 256, gate, up and down 512 x 256.)
    let layer_w = 2 * (2 * 256 * 256 + 2 * 128 * 256 + 3 * 512 * 256);
    assert!(
        waiting < layer_w,
        "a model waiting for room holds {waiting} bytes on the card (a layer's weights: {layer_w})"
    );

    // A build that sent up a weight, then found no room (another process held the card for a
    // while): the split gives layers to the host, and holds what a split of that many layers
    // decided on a card with room for them holds.
    let big = card_for(LAYERS - 1);
    let (shrunk, held, _) = run(&dir, &p, big, Some(probe + 1));
    assert!(
        (1..LAYERS - 1).contains(&shrunk),
        "{shrunk} layers on the device after a build without room"
    );
    let fresh = card_for(shrunk);
    let (n, want, _) = run(&dir, &p, fresh, None);
    assert_eq!(n, shrunk, "a card of {fresh} MB");
    eprintln!(
        "a card of {big} MB: {shrunk} layers after a build without room, {held} bytes held; {want} for {shrunk} layers on a card of {fresh} MB"
    );
    assert_eq!(held, want, "the device bytes of a split that gave layers back to the host");

    // A split that grows counts the room its device layers' KV copies still take: looked at
    // again on the card it was decided on, it stays (12 layers' copies of 8,192 positions
    // are 48 MB, which a look while its sessions were short took for 3 layers more: 15 at
    // the first look); no more of the layers than a split decided on the card it grows on;
    // and it grows once the card has room for the copies too.
    // (Cards a new model is decided on before the look waits for no growth: it would grow
    // within a pass on the card's room after the decision.)
    let (from, to) = (card_for(12), card_for(14));
    oxinfer::gpu::decode::set_hybrid_growth(0);
    oxinfer::cuda::set_card(Some(from * MB), 0);
    let m = load(&dir);
    m.forward(&mut m.new_session(), &p);
    assert_eq!(on_device(&m), 12, "a split on a card of {from} MB, looked at again");
    oxinfer::cuda::set_card(Some(to * MB), 0);
    m.forward(&mut m.new_session(), &p);
    let grown = on_device(&m);
    eprintln!("a split of 12 layers on a card of {to} MB (14 for a new model): {grown} after a look");
    assert!(grown <= 14, "{grown} layers on the device on a card where a new model takes 14");
    oxinfer::cuda::set_card(Some((big + 64) * MB), 0);
    m.forward(&mut m.new_session(), &p);
    let grown = on_device(&m);
    eprintln!("on a card of {} MB: {grown}", big + 64);
    assert_eq!(grown, LAYERS - 1, "the split on a card of {} MB", big + 64);
    drop(m);
    oxinfer::cuda::set_card(None, 0);
    std::fs::remove_dir_all(&dir).ok();
}
