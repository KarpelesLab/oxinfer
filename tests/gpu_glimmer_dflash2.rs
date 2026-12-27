//! Muse Glimmer's DFlash-2 drafter on the device's block plan (CUDA; Metal on a Mac): its
//! convolutions over the block's rows (`Op::BlockConv`), its attention over the context within
//! the window of each row's own position, the head over the block, then the candidate selector
//! on the host. On the tiny checkpoints (`glimmer::tiny`, the drafter's heads 64 wide, a window of 6 at its
//! layers, so that a context of 40 positions tells the rows' windows from the anchor's), the
//! block's logits and drafts of the plan against the drafter's host path, the context added on
//! the device and on the host. Skipped without a GPU unless OXINFER_REQUIRE_CUDA=1.
//!
//! Its own test binary: it installs the process-wide GPU backend.

#![cfg(all(feature = "gpu", not(any(target_os = "ios", target_arch = "wasm32"))))]

mod isolate;

use oxinfer::dspark::{Dspark, Target};
use oxinfer::glimmer::tiny;
use oxinfer::model::{Model, Quant};
use oxinfer::safetensors::ModelFiles;

#[test]
fn dflash2_block_plan_drafts_as_the_host() {
    let (kind, device) = match cfg!(target_os = "macos") {
        true => (oxinfer::platform::GpuKind::Metal, "metal"),
        false => (oxinfer::platform::GpuKind::Cuda, "cuda"),
    };
    let Ok(Some(_)) = oxinfer::gpu::init(&oxinfer::platform::detect(), oxinfer::platform::DevicePref::Gpu(kind)) else {
        assert!(std::env::var_os("OXINFER_REQUIRE_CUDA").is_none(), "no {device} device");
        eprintln!("no {device} device: skipped");
        return;
    };
    let dir = oxinfer::testdir::path("gpu-glimmer-dflash2");
    let _ = std::fs::remove_dir_all(&dir);
    let config = tiny::tiny_config(tiny::TINY_VOCAB, serde_json::json!({}));
    tiny::write_tiny(&dir, &config).unwrap();
    let ddir = dir.join("draft");
    // (Heads of 64: the devices' attention kernels take no narrower ones.)
    let mut dcfg = tiny::tiny_draft_config(tiny::TINY_VOCAB);
    dcfg["head_dim"] = 64.into();
    tiny::write_tiny_draft(&ddir, &dcfg, tiny::DraftForm::Bf16).unwrap();
    let files = ModelFiles::open(&dir, true).unwrap();
    let m = Model::load(oxinfer::config::TextConfig::load(&dir).unwrap(), &files, Quant::Bf16).unwrap();
    let (h, v) = (m.cfg.hidden_size, m.cfg.vocab_size);
    let dfiles = ModelFiles::open(&ddir, true).unwrap();
    let load = || Dspark::load(&ddir, &dfiles, h, v, Quant::Bf16).unwrap();
    let (dg, dh) = (load(), load());
    dg.init_gpu(m.lm_head(), v, false);
    assert!(dg.gpu_built(), "no block plan for the DFlash-2 drafter on {device}");
    let layers = dg.cfg.target_layers.clone();
    let ids: Vec<u32> = (0..40).map(|i| ((i * 37 + 11) % 250) as u32).collect();
    let mut s = m.new_session();
    let mut feats = Vec::new();
    m.forward_feats(&mut s, &ids, &[], &layers, &mut feats);
    let run = |d: &Dspark, anchor: u32| {
        let mut ds = d.new_session();
        d.inject(&mut ds, &feats, ids.len());
        d.draft_logits(&m, &mut ds, anchor, 3)
    };
    let mut worst = 0f32;
    for anchor in [5u32, 77, 140] {
        let (lg, dg_toks) = run(&dg, anchor);
        let (lh, dh_toks) = run(&dh, anchor);
        assert_eq!(lg.len(), lh.len());
        // (The selector leaves the logits of the candidates alone finite.)
        let finite: Vec<(f32, f32)> = lg
            .iter()
            .zip(&lh)
            .filter(|(a, b)| a.is_finite() || b.is_finite())
            .map(|(a, b)| (*a, *b))
            .collect();
        assert!(
            finite.iter().all(|(a, b)| a.is_finite() && b.is_finite()),
            "anchor {anchor}: other candidates"
        );
        let top = finite.iter().map(|e| e.1.abs()).fold(0f32, f32::max);
        let diff = finite.iter().map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        eprintln!("[DFlash-2 block on {device}, anchor {anchor}: drafts {dg_toks:?} (host {dh_toks:?}), logits {diff:e} of {top} apart]");
        assert_eq!(dg_toks, dh_toks, "anchor {anchor}: drafts");
        worst = worst.max(diff / top.max(1.0));
    }
    assert!(worst < 2e-3, "the block plan's logits {worst:e} from the host's");
    std::fs::remove_dir_all(&dir).ok();
}
