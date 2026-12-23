//! What a split between host and device holds on the card, as `tests/cuda_hybrid_release.rs`
//! for the Qwen path, for the Gemma path (a tiny Gemma 4 of 16 layers, sliding and full in
//! turn, with routed experts beside the dense MLP) and Nemotron-H (16 blocks `ME*-` four
//! times: Mamba-2, routed experts, attention, dense MLP), on a test's card (`cuda::set_card`):
//!
//! - a model too large for a card without room for a useful split holds none of its layers'
//!   weights there while it waits (the room's probe sent the last one up);
//! - a build of a split's plans that sent up some of its weights and then found no room
//!   (`cuda::card_spike`) gives layers to the host, and the card then holds what a split
//!   decided with those layers holds, not the weights of the layers that went to the host;
//! - a split that grows counts the room its device layers' KV copies still take as their
//!   sessions grow: looked at again on the card it was decided on, it stays; it takes no
//!   more of the layers than a split decided on the card it grows on, and grows once the
//!   card has room for its copies too.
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
use oxinfer::safetensors::ModelFiles;
use std::path::Path;

const LAYERS: usize = 16;
/// The test's cards are sized in these.
const UNIT: u64 = 64 << 10;

fn prompt(n: usize, seed: u32, vocab: u32) -> Vec<u32> {
    (0..n as u32).map(|i| (i * 37 + seed * 11 + 5) % vocab).collect()
}

fn leak(path: &Path) -> &'static ModelFiles {
    Box::leak(Box::new(ModelFiles::open(path, true).unwrap()))
}

trait Split: TextLm {
    fn load(dir: &Path) -> Self;
    fn device_layers(&self) -> Option<std::ops::Range<usize>>;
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

/// The device's layers of `m` now (0: none).
fn on_device<M: Split>(m: &M) -> usize {
    m.device_layers().map_or(0, |r| r.len())
}

/// A model of `dir` on cards of [`UNIT`]s, with the prompt it runs.
struct Case<'a> {
    name: &'a str,
    dir: &'a Path,
    p: Vec<u32>,
    /// The bytes of the head's weights, all a model waiting for room holds.
    head: u64,
}

impl Case<'_> {
    /// What a new model did on a card of `card` units (`spike`: [`oxinfer::cuda::card_spike`]'s
    /// bytes) after a prompt pass, its session dropped: its device layers (all of them: the
    /// whole model's plans), the bytes it held on the card, the bytes it allocated in all.
    fn run<M: Split>(&self, card: u64, spike: Option<u64>) -> (usize, u64, u64) {
        oxinfer::cuda::set_card(Some(card * UNIT), 0);
        if let Some(a) = spike {
            oxinfer::cuda::card_spike(a);
        }
        let m = M::load(self.dir);
        m.forward(&mut m.new_session(), &self.p);
        let held = oxinfer::cuda::card_held();
        let n = match m.device_layers() {
            Some(r) => r.len(),
            // (Waiting for room for a split: the head alone; else the whole model's weights.)
            None if held > self.head => LAYERS,
            None => 0,
        };
        let r = (n, held, oxinfer::cuda::card_made());
        drop(m);
        assert_eq!(
            oxinfer::cuda::card_held(),
            0,
            "{}: the device memory of a model dropped, a card of {card} units",
            self.name
        );
        r
    }

    /// The smallest card (units) on which a new model takes `n` of the layers at least.
    fn card_for<M: Split>(&self, n: usize) -> u64 {
        let (mut lo, mut hi) = (0u64, (4u64 << 30) / UNIT);
        while hi - lo > 1 {
            let mid = (lo + hi) / 2;
            if self.run::<M>(mid, None).0 >= n {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        hi
    }

    fn check<M: Split>(&self) {
        let name = self.name;
        oxinfer::gpu::decode::set_hybrid_growth(512);
        // No room for a useful split: the model waits on the host, holding no layer's weights.
        let one = self.card_for::<M>(1);
        let (n, waiting, _) = self.run::<M>(one - 1, None);
        assert_eq!(n, 0, "{name}: a split on a card of {} units", one - 1);
        assert!(
            waiting <= self.head,
            "{name}: a model waiting for room holds {waiting} bytes on the card (the head's weights: {})",
            self.head
        );

        // A build that sent up a weight, then found no room: the split gives layers to the
        // host, and holds what a split of that many layers decided directly holds.
        // (The other process takes the card from a point of the model's allocations on that
        // card: the first, in tenths of them, that falls within the build of its plans.)
        let big = self.card_for::<M>(LAYERS - 1);
        let made = self.run::<M>(big, None).2;
        let (shrunk, held) = (1..10u64)
            .map(|k| self.run::<M>(big, Some(made * k / 10)))
            .find(|r| (1..LAYERS - 1).contains(&r.0))
            .map(|r| (r.0, r.1))
            .unwrap_or_else(|| panic!("{name}: no build without room on a card of {big} units gave layers to the host"));
        let fresh = self.card_for::<M>(shrunk);
        let (n, want, _) = self.run::<M>(fresh, None);
        eprintln!(
            "{name}: a card of {big} units: {shrunk} layers after a build without room, {held} bytes held; {want} for {n} layers on a card of {fresh}"
        );
        assert_eq!(n, shrunk, "{name}: a card of {fresh} units");
        assert_eq!(held, want, "{name}: the device bytes of a split that gave layers back to the host");

        // A split that grows counts the room its device layers' KV copies still take.
        let from = self.card_for::<M>(LAYERS * 3 / 4);
        let k = self.run::<M>(from, None).0;
        let to = self.card_for::<M>(k + 2);
        let k2 = self.run::<M>(to, None).0;
        oxinfer::gpu::decode::set_hybrid_growth(0);
        oxinfer::cuda::set_card(Some(from * UNIT), 0);
        let m = M::load(self.dir);
        m.forward(&mut m.new_session(), &self.p);
        assert_eq!(on_device(&m), k, "{name}: a split on a card of {from} units, looked at again");
        oxinfer::cuda::set_card(Some(to * UNIT), 0);
        m.forward(&mut m.new_session(), &self.p);
        let grown = on_device(&m);
        eprintln!("{name}: a split of {k} layers on a card of {to} units ({k2} for a new model): {grown} after a look");
        assert!(
            grown <= k2,
            "{name}: {grown} layers on the device on a card where a new model takes {k2}"
        );
        // (The new split's plans are built beside the old ones: room for those too, a Gemma
        // split's plans taking hundreds of MB besides the layers.)
        let room = big + (oxinfer::cuda::card_held() + (64 << 20)) / UNIT;
        oxinfer::cuda::set_card(Some(room * UNIT), 0);
        m.forward(&mut m.new_session(), &self.p);
        let grown = on_device(&m);
        eprintln!("{name}: on a card of {room} units: {grown}");
        assert_eq!(grown, LAYERS - 1, "{name}: the split on a card of {room} units");
        drop(m);
        oxinfer::cuda::set_card(None, 0);
    }
}

#[test]
fn hybrid_split_holds_what_it_runs_gemma_and_nemotron() {
    // (Prompt plans of 256 tokens: a tiny model's plans of 2,048 take far more than its
    // layers, and a card on which the whole model's weights fit with the fixed margin, but not
    // its plans, is one where its whole plans wait for room, which a test's card never gets.)
    // SAFETY: first thing in the process's only test, before any other thread reads it.
    unsafe { std::env::set_var("OXINFER_PREFILL_TOKENS", "256") };
    // (A card a few MB past the whole model's bytes and its plans' measured margin: the whole
    // model's plans, larger than the last layer's the margin was measured on, find no room
    // there and the model runs on the host. Not a panic here: [`Case::run`] counts it as the
    // whole model's card, which it is, for the searches.)
    // SAFETY: as above.
    unsafe { std::env::remove_var("OXINFER_REQUIRE_PLAN_ROOM") };
    oxinfer::gpu::decode::set_plan_room_wait(std::time::Duration::ZERO);
    let dir = oxinfer::testdir::path("cuda-hybrid-release-models");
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
    oxinfer::gpu::decode::set_hybrid_look(std::time::Duration::ZERO);
    Case {
        name: "gemma4 moe",
        dir: &gemma,
        p: prompt(45, 3, GEMMA_VOCAB as u32),
        head: 2 * GEMMA_VOCAB as u64 * 256,
    }
    .check::<Model>();
    Case {
        name: "nemotron-h",
        dir: &nemo,
        p: prompt(45, 3, oxinfer::qwen::tiny::SPECIAL_BASE),
        head: 2 * oxinfer::qwen::tiny::VOCAB as u64 * 128,
    }
    .check::<NemotronModel>();
    std::fs::remove_dir_all(&dir).ok();
}
