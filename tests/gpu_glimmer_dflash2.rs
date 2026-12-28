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

    // A drafter's plain rounds chained on the device (`Target::decode_greedy_feats`, Metal):
    // the tokens and the features of one-token verification passes, bit for bit.
    let mut sc = m.new_session();
    let mut sr = m.new_session();
    let mut f0 = Vec::new();
    m.forward_feats(&mut sc, &ids, &[], &layers, &mut f0);
    m.forward_feats(&mut sr, &ids, &[], &layers, &mut f0);
    let mut chained: Vec<u32> = Vec::new();
    let mut fc = Vec::new();
    let ran = m.decode_greedy_feats(&mut sc, 9, 6, &layers, &mut fc, &mut |t| {
        chained.push(t);
        oxinfer::generate::Chain::Go
    });
    match ran {
        Some(n) => {
            assert_eq!(n, 6, "passes kept");
            let (mut tok, mut toks, mut fr) = (9u32, Vec::new(), Vec::new());
            for _ in 0..6 {
                let mut f = Vec::new();
                let l = m.forward_verify(&mut sr, &[tok], &layers, &mut f, false);
                fr.extend(f);
                tok = oxinfer::sampler::argmax(&l);
                toks.push(tok);
            }
            eprintln!("[chained plain rounds on {device}: {chained:?}]");
            assert_eq!(chained, toks, "the chain's tokens");
            assert!(fc == fr, "the chain's features are not the one-token passes'");
            assert_eq!(sc.pos, sr.pos);
        }
        None => assert!(device != "metal", "no chained plain rounds with features on Metal"),
    }
    std::fs::remove_dir_all(&dir).ok();
}

/// A prompt read without the draft's features (`DsparkDecoder::prefill_plain`: what a request
/// does on the server beside others that decode) on the device: the target's passes are those
/// of a prompt read with them (the logits after it bit for bit, in one part and in two), its
/// features wait for the draft (the decoder can still draft: nothing is stale), the reply decodes
/// plainly, and the next prompt runs the reply's tokens again and the pending features through
/// the draft, after which the decoder drafts as one that read everything with the features (the
/// same logits, drafts and tokens).
#[test]
fn prompt_without_features_drafts_later() {
    use oxinfer::dspark::{DsparkDecoder, DsparkOptions};
    use oxinfer::generate::{self, Flow};
    use oxinfer::sampler::Sampler;
    let kind = match cfg!(target_os = "macos") {
        true => oxinfer::platform::GpuKind::Metal,
        false => oxinfer::platform::GpuKind::Cuda,
    };
    let Ok(Some(_)) = oxinfer::gpu::init(&oxinfer::platform::detect(), oxinfer::platform::DevicePref::Gpu(kind)) else {
        assert!(std::env::var_os("OXINFER_REQUIRE_CUDA").is_none(), "no device");
        eprintln!("no device: skipped");
        return;
    };
    let dir = oxinfer::testdir::path("gpu-glimmer-plain-prompt");
    let _ = std::fs::remove_dir_all(&dir);
    let config = tiny::tiny_config(tiny::TINY_VOCAB, serde_json::json!({}));
    tiny::write_tiny(&dir, &config).unwrap();
    let ddir = dir.join("draft");
    let mut dcfg = tiny::tiny_draft_config(tiny::TINY_VOCAB);
    dcfg["head_dim"] = 64.into();
    tiny::write_tiny_draft(&ddir, &dcfg, tiny::DraftForm::Bf16).unwrap();
    let files = ModelFiles::open(&dir, true).unwrap();
    let m = Model::load(oxinfer::config::TextConfig::load(&dir).unwrap(), &files, Quant::Bf16).unwrap();
    let dfiles = ModelFiles::open(&ddir, true).unwrap();
    let draft = Dspark::load(&ddir, &dfiles, m.cfg.hidden_size, m.cfg.vocab_size, Quant::Bf16).unwrap();
    let opts = || {
        let mut o = DsparkOptions::default();
        o.draft_tokens = 3;
        o.cost_aware = false;
        o
    };
    let greedy = || Sampler::new(0.0, 0, 1.0, 1);
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
    let toks = |n: u32, seed: u32| (0..n).map(|i| (i * 37 + seed * 11 + 5) % 250).collect::<Vec<u32>>();
    let (a1, a2, b) = (toks(30, 1), toks(9, 2), toks(12, 3));
    let run = |plain: bool| {
        let mut d = DsparkDecoder::new(&m, &draft, opts());
        let first = match plain {
            true => d.prefill_plain(&a1, 512),
            false => d.prefill(&a1, 512),
        };
        let lg = match plain {
            true => d.prefill_plain(&a2, 512),
            false => d.prefill(&a2, 512),
        };
        // (A prompt read without the features leaves them pending, not stale.)
        assert!(d.drafting());
        let at = d.plain_turn();
        let r = d.beside_draft(|d| generate::decode(d.model(), &mut d.sess, lg.clone(), &mut greedy(), &[], 20, &mut |_| Flow::Continue));
        let fed = d.sess.pos - at;
        d.end_plain_turn(at, &r.tokens[..fed]);
        let lg2 = d.prefill(&b, 512);
        assert!(d.drafting());
        let next = generate::decode_rounds(&mut d, &lg2, &mut greedy(), &[], 40, &mut |_| Flow::Continue);
        (
            bits(&first),
            bits(&lg),
            r.tokens,
            bits(&lg2),
            next.tokens,
            d.stats.drafted,
            d.stats.accepted,
        )
    };
    let (with, without) = (run(false), run(true));
    assert!(with.5 > 0, "no drafts: {with:?}");
    assert_eq!(without, with, "a prompt read without the features");
    std::fs::remove_dir_all(&dir).ok();
}
