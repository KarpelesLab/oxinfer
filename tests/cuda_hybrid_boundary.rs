//! A model whose weights and plans fit the card by a few MB, or miss it by as few: the Qwen
//! path (the tiny Qwen3 at 16 layers), the Gemma path (a tiny Gemma 4 of 16 layers, routed
//! experts beside the dense MLP) and Nemotron-H (16 blocks `ME*-` four times), on a test's
//! card (`cuda::set_card`) from a few MB below the smallest card on which the model is given
//! its whole plans to well past it. On every card the model runs on the device, whole or
//! split, with prompt plans of the default 2,048 tokens: no plan finds no room
//! (`gpu::decode::plan_no_room_count`), and a card a MB larger never has fewer of the layers
//! on the device. (The whole decision was made on the plans of the last layer and the head:
//! the whole model's are larger, and a model past that threshold by a few MB was given whole
//! plans that found no room, running on the host where a split of most of its layers fit.)
//!
//! Skipped without a CUDA device. Its own test binary: it installs the process-wide backend
//! and sets the card.

#![cfg(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32"))))]

mod hybrid_models;
mod isolate;

use hybrid_models::{GEMMA_VOCAB, tiny_gemma, tiny_nemotron};
use oxinfer::generate::TextLm;
use oxinfer::model::{Model, Quant};
use oxinfer::nemotron::NemotronModel;
use oxinfer::qwen::QwenModel;
use oxinfer::safetensors::ModelFiles;
use std::path::Path;

const LAYERS: usize = 16;
const MB: u64 = 1 << 20;

fn prompt(n: usize, seed: u32, vocab: u32) -> Vec<u32> {
    (0..n as u32).map(|i| (i * 37 + seed * 11 + 5) % vocab).collect()
}

/// The files of the model in `path`, opened once (the models borrow them for the process's
/// life: a mapping a load, hundreds of loads, held gigabytes).
fn leak(path: &Path) -> &'static ModelFiles {
    static OPEN: std::sync::Mutex<Vec<(std::path::PathBuf, &'static ModelFiles)>> = std::sync::Mutex::new(Vec::new());
    let mut open = OPEN.lock().unwrap();
    if let Some((_, f)) = open.iter().find(|(p, _)| p == path) {
        return f;
    }
    let f: &'static ModelFiles = Box::leak(Box::new(ModelFiles::open(path, true).unwrap()));
    open.push((path.to_path_buf(), f));
    f
}

trait Split: TextLm {
    fn load(dir: &Path) -> Self;
    fn device_layers(&self) -> Option<std::ops::Range<usize>>;
}

impl Split for QwenModel<'static> {
    fn load(dir: &Path) -> Self {
        let mut m = QwenModel::load(oxinfer::config::QwenConfig::load(dir).unwrap(), leak(dir), Quant::Bf16).unwrap();
        m.set_kv_half(true).unwrap();
        m
    }
    fn device_layers(&self) -> Option<std::ops::Range<usize>> {
        QwenModel::device_layers(self)
    }
}

impl Split for Model<'static> {
    fn load(dir: &Path) -> Self {
        let cfg = oxinfer::config::TextConfig::load(dir).unwrap();
        let mut m = Model::load(cfg, leak(dir), Quant::Bf16).unwrap();
        m.set_kv_half(true).unwrap();
        m
    }
    fn device_layers(&self) -> Option<std::ops::Range<usize>> {
        Model::device_layers(self)
    }
}

impl Split for NemotronModel<'static> {
    fn load(dir: &Path) -> Self {
        let cfg = oxinfer::nemotron::NemotronConfig::load(dir).unwrap();
        let mut m = NemotronModel::load(cfg, leak(dir), Quant::Bf16).unwrap();
        m.kv_half = Some(true);
        m
    }
    fn device_layers(&self) -> Option<std::ops::Range<usize>> {
        NemotronModel::device_layers(self)
    }
}

/// What a new model did on a card.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Ran {
    /// Its whole plans.
    Whole,
    /// Split, this many layers on the device.
    Split(usize),
    /// On the host waiting for room for a useful split (holding the head's weights at most).
    Waits,
    /// On the host: a plan found no room.
    Host,
}

impl Ran {
    /// The layers on the device.
    fn layers(self) -> usize {
        match self {
            Ran::Whole => LAYERS,
            Ran::Split(n) => n,
            Ran::Waits | Ran::Host => 0,
        }
    }
}

/// A model of `dir` on cards of so many MB, with the prompt it runs.
struct Case<'a> {
    name: &'a str,
    dir: &'a Path,
    p: Vec<u32>,
    /// The bytes of the head's weights, all a model waiting for room holds.
    head: u64,
}

impl Case<'_> {
    /// What a new model did on a card of `card` MB after a prompt pass and two steps.
    fn run<M: Split>(&self, card: u64) -> Ran {
        oxinfer::cuda::set_card(Some(card * MB), 0);
        let missed = oxinfer::gpu::decode::plan_no_room_count();
        let m = M::load(self.dir);
        let mut s = m.new_session();
        m.forward(&mut s, &self.p);
        m.forward(&mut s, &self.p[..1]);
        m.forward(&mut s, &self.p[1..2]);
        let held = oxinfer::cuda::card_held();
        let ran = match m.device_layers() {
            _ if oxinfer::gpu::decode::plan_no_room_count() != missed => Ran::Host,
            Some(r) => Ran::Split(r.len()),
            None if held > self.head => Ran::Whole,
            None => Ran::Waits,
        };
        drop(s);
        drop(m);
        assert_eq!(
            oxinfer::cuda::card_held(),
            0,
            "{}: the device memory of a model dropped, a card of {card} MB",
            self.name
        );
        ran
    }

    /// The smallest card (MB) on which a new model is given its whole plans (whether they
    /// then find room or not).
    fn whole_card<M: Split>(&self) -> u64 {
        let (mut lo, mut hi) = (0u64, 8192u64);
        while hi - lo > 1 {
            let mid = (lo + hi) / 2;
            oxinfer::cuda::set_card(Some(mid * MB), 0);
            let m = M::load(self.dir);
            m.forward(&mut m.new_session(), &self.p[..4]);
            let whole = m.device_layers().is_none() && oxinfer::cuda::card_held() > self.head;
            drop(m);
            if whole {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        hi
    }

    fn check<M: Split>(&self) {
        let name = self.name;
        let t = self.whole_card::<M>();
        let mut seen = Vec::new();
        for card in t.saturating_sub(8)..t + 48 {
            let ran = self.run::<M>(card);
            seen.push((card, ran));
            eprintln!("{name}: a card of {card} MB: {ran:?}");
        }
        // (Past it, to where the model fits with the fixed margin and is not measured.)
        for card in (t + 48..t + 2048).step_by(32) {
            let ran = self.run::<M>(card);
            seen.push((card, ran));
            eprintln!("{name}: a card of {card} MB: {ran:?}");
        }
        let host: Vec<_> = seen.iter().filter(|(_, r)| *r == Ran::Host).collect();
        assert!(host.is_empty(), "{name}: on the host on cards {host:?} (whole plans from {t} MB)");
        for w in seen.windows(2) {
            assert!(
                w[1].1.layers() >= w[0].1.layers(),
                "{name}: {:?} on a card of {} MB, {:?} on one of {}",
                w[0].1,
                w[0].0,
                w[1].1,
                w[1].0
            );
        }
        oxinfer::cuda::set_card(None, 0);
    }
}

// Dense Gemma's full-attention projections reach the DFloat11 size floor.
// Find the smallest whole-model budget without depending on a particular
// driver's cache layout. At that boundary the model must hold fewer bytes
// than on a roomy card and still produce the exact native BF16 logits.
fn compressed_boundary(dir: &Path) {
    let model = tiny_gemma(dir, false, 32);
    let case = Case {
        name: "gemma4 dense",
        dir: &model,
        p: prompt(45, 3, GEMMA_VOCAB as u32),
        head: 2 * GEMMA_VOCAB as u64 * 256,
    };
    let whole = case.whole_card::<Model>();
    let trace = |mb| {
        oxinfer::cuda::set_card(Some(mb * MB), 0);
        let missed = oxinfer::gpu::decode::plan_no_room_count();
        let m = <Model as Split>::load(&model);
        let mut s = m.new_session();
        let mut logits = m.forward(&mut s, &case.p);
        logits.extend(m.forward(&mut s, &case.p[..1]));
        logits.extend(m.forward(&mut s, &case.p[1..2]));
        assert!(m.device_layers().is_none());
        assert_eq!(missed, oxinfer::gpu::decode::plan_no_room_count());
        assert!(logits.iter().all(|v| v.is_finite()));
        let held = oxinfer::cuda::card_held();
        assert!(held > case.head);
        drop(s);
        drop(m);
        assert_eq!(oxinfer::cuda::card_held(), 0);
        (held, logits.into_iter().map(f32::to_bits).collect::<Vec<_>>())
    };
    let (native, expected) = trace(whole + 2048);
    let (compressed, actual) = trace(whole);
    assert!(compressed < native, "{whole} MiB: {compressed} bytes vs {native} native");
    assert_eq!(actual, expected);
    assert!(matches!(case.run::<Model>(whole - 1), Ran::Split(_)));
    oxinfer::cuda::set_card(None, 0);
}

#[test]
fn whole_or_split_near_the_threshold() {
    // (A plan without room is counted, not waited for: no other process frees the test's card.)
    // SAFETY: first thing in the process's only test, before any other thread reads it.
    unsafe {
        // Mapped weights bypass the host/device split on unified-memory GPUs.
        std::env::set_var("OXINFER_CUDA_MAP", "0");
        std::env::remove_var("OXINFER_REQUIRE_PLAN_ROOM");
    }
    oxinfer::gpu::decode::set_plan_room_wait(std::time::Duration::ZERO);
    let dir = oxinfer::testdir::path("cuda-hybrid-boundary");
    let qwen = dir.join("qwen3");
    oxinfer::qwen::tiny::write_dense_device_layers(&qwen, LAYERS).unwrap();
    let gemma = tiny_gemma(&dir, true, LAYERS);
    let nemo = tiny_nemotron(&dir, "nemotron", &"ME*-".repeat(LAYERS / 4));
    let plat = oxinfer::platform::detect();
    let Ok(Some(be)) = oxinfer::gpu::init(&plat, oxinfer::platform::DevicePref::Auto) else {
        eprintln!("[no GPU backend: skipped]");
        return;
    };
    if !be.name().starts_with("cuda") {
        eprintln!("[not a CUDA device: skipped]");
        return;
    }
    Case {
        name: "nemotron-h",
        dir: &nemo,
        p: prompt(45, 3, oxinfer::qwen::tiny::SPECIAL_BASE),
        head: 2 * oxinfer::qwen::tiny::VOCAB as u64 * 128,
    }
    .check::<NemotronModel>();
    Case {
        name: "qwen3",
        dir: &qwen,
        p: prompt(45, 3, 256),
        head: 2 * oxinfer::qwen::tiny::VOCAB as u64 * 256,
    }
    .check::<QwenModel>();
    Case {
        name: "gemma4 moe",
        dir: &gemma,
        p: prompt(45, 3, GEMMA_VOCAB as u32),
        head: 2 * GEMMA_VOCAB as u64 * 256,
    }
    .check::<Model>();
    if !plat
        .gpus
        .iter()
        .any(|g| g.kind == oxinfer::platform::GpuKind::Cuda && g.unified_memory)
        && std::env::var("OXINFER_CUDA_DFLOAT11").map_or(true, |v| v == "auto")
    {
        compressed_boundary(&dir);
    }
    std::fs::remove_dir_all(&dir).ok();
}
