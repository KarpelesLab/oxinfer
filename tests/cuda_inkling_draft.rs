//! Inkling-2 with its block drafter and with prompt lookup beside a target on CUDA
//! (`tests/inkling_draft_metal.rs` on the CUDA engine, where the drafter itself runs on the
//! CPU), on tiny random checkpoints (`oxinfer::inkling::tiny::write_tiny_metal` with
//! `write_tiny_mtp_metal`): the release's `mtp.safetensors` and its two GGUF conversions. Greedy
//! decoding gives the plain greedy tokens of the device with 1 draft a round, with the whole
//! block, and with prompt lookup beside the drafter in fixed and in cost-aware rounds (the
//! default where the drafter is one); the rounds' verification passes (up to 16 tokens) run on
//! the device. The same on the CPU against the CPU's plain tokens.
//! Skipped without an NVIDIA GPU.
//!
//! Its own test binary: it installs the process-wide GPU backend.

#![cfg(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32"))))]

mod isolate;

use oxinfer::dspark::{Dspark, DsparkDecoder, DsparkOptions};
use oxinfer::generate::{self, Flow};
use oxinfer::inkling::{Inkling2Config, Inkling2Model, check_draft, tiny};
use oxinfer::lookup::{Lookup, LookupOptions};
use oxinfer::model::Quant;
use oxinfer::safetensors::ModelFiles;
use oxinfer::sampler::Sampler;

fn toks(n: usize, seed: usize) -> Vec<u32> {
    (0..n).map(|i| ((i * 29 + seed * 11 + i / 5) % 250) as u32).collect()
}

/// `k` fixed drafts a round, or (`k` 0) the cost-aware rounds over the whole block.
fn options(k: usize) -> DsparkOptions {
    let mut o = DsparkOptions::default();
    if k > 0 {
        o.draft_tokens = k;
        o.cost_aware = false;
    }
    o.device = Some(false);
    o
}

#[test]
fn inkling_tiny_drafter_beside_the_device_target() {
    let pref = oxinfer::platform::DevicePref::Gpu(oxinfer::platform::GpuKind::Cuda);
    let Ok(Some(_)) = oxinfer::gpu::init(&oxinfer::platform::detect(), pref) else {
        eprintln!("no CUDA device: skipped");
        return;
    };
    let dir = std::env::temp_dir().join(format!("oxinfer-cuda-ink-draft-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    tiny::write_tiny_metal(&dir, 4).unwrap();
    // (One layer attending to every position, as the release's; the others to a window.)
    tiny::write_tiny_mtp_metal(&dir, 9, &[0, 2]).unwrap();
    let pr = dir.join("dspark-tiny-pr.gguf");
    let merged = dir.join("dspark-tiny-merged.gguf");
    tiny::write_tiny_draft_gguf(&dir, &pr, false).unwrap();
    tiny::write_tiny_draft_gguf(&dir, &merged, true).unwrap();
    let files: &'static ModelFiles = Box::leak(Box::new(ModelFiles::open(&dir, true).unwrap()));
    let load = || Inkling2Model::load(Inkling2Config::load(&dir).unwrap(), files, Quant::Bf16).unwrap();
    // The CPU's reference: a model that only ever runs without the backend.
    let (m, mc) = (load(), oxinfer::gpu::on_cpu(load));
    if !m.drafts_on_device() {
        eprintln!("[no Inkling-2 device engine here: skipped]");
        std::fs::remove_dir_all(&dir).ok();
        return;
    }
    assert_eq!(m.max_draft(), 15, "drafts a round on the device");
    let (h, v) = (m.cfg.hidden_size, m.cfg.vocab_size);
    let ids = toks(40, 2);
    let n = 80;

    // Plain greedy decoding on the device, and on the CPU.
    let plain_of = |m: &Inkling2Model| {
        let mut sp = Sampler::new(0.0, 0, 1.0, 1);
        let mut s = m.new_session();
        let hs = generate::prefill(m, &mut s, &ids, 16, &[]);
        let first = m.logits(&hs[hs.len() - h..], 1);
        let out = generate::decode(m, &mut s, first, &mut sp, &[], n, &mut |_| Flow::Continue).tokens;
        (out, s.on_device())
    };
    let (plain, on_device) = plain_of(&m);
    assert!(on_device, "plain decoding left the device");
    assert_eq!(plain.len(), n);
    let distinct = plain.iter().collect::<std::collections::BTreeSet<_>>().len();
    assert!(distinct > 3, "degenerate reference ({distinct} distinct tokens)");
    let (plain_cpu, _) = oxinfer::gpu::on_cpu(|| plain_of(&mc));

    // `lookup`: prompt lookup beside the drafter (with `k` 0, in the cost-aware rounds).
    let spec = |m: &Inkling2Model, d: &Dspark, k: usize, lookup: bool| {
        d.set_verify_cap(m.max_draft());
        let mut dec = DsparkDecoder::new(m, d, options(k.min(m.max_draft())));
        if lookup {
            dec.lookup = Some(Lookup::new(LookupOptions::default()));
        }
        let lg = dec.prefill(&ids, 16);
        let mut sp = Sampler::new(0.0, 0, 1.0, 1);
        let out = generate::decode_rounds(&mut dec, &lg, &mut sp, &[], n, &mut |_| Flow::Continue).tokens;
        (out, dec.stats.rounds, dec.stats.accepted, dec.stats.drafted, dec.sess.on_device())
    };
    for (name, path) in [
        ("mtp.safetensors", dir.join("mtp.safetensors")),
        ("PR GGUF", pr),
        ("merged GGUF", merged),
    ] {
        let df: &'static ModelFiles = Box::leak(Box::new(ModelFiles::open(&path, true).unwrap()));
        let draft = || Dspark::load(&path, df, h, v, Quant::Bf16).unwrap();
        let (dh, dc) = (draft(), draft());
        check_draft(&m, &dh).unwrap();
        let block = dh.cfg.max_draft();
        for (k, lookup) in [(1, false), (block, false), (block, true), (0, true)] {
            let (out, rounds, acc, drafted, on_device) = spec(&m, &dh, k, lookup);
            assert_eq!(out, plain, "{name}, {k} drafts, lookup {lookup}, target on the device");
            assert!(on_device, "{name}, {k} drafts, lookup {lookup}: the rounds left the device");
            assert!(k == 0 || drafted > 0, "{name}, {k} drafts: none made");
            // Everything on the CPU.
            let (out_c, _, acc_c, drafted_c, _) = oxinfer::gpu::on_cpu(|| spec(&mc, &dc, k, lookup));
            assert_eq!(out_c, plain_cpu, "{name}, {k} drafts, lookup {lookup}, CPU");
            eprintln!(
                "[Inkling-2 tiny, {name}, {k} drafts (0: cost-aware), lookup {lookup}: target on CUDA {rounds} rounds, \
                 {acc} of {drafted} accepted; CPU {acc_c} of {drafted_c}]"
            );
        }
    }
    eprintln!(
        "[Inkling-2 tiny: plain greedy on CUDA and on the CPU agree on {} of {n} tokens]",
        plain.iter().zip(&plain_cpu).take_while(|(a, b)| a == b).count()
    );
    std::fs::remove_dir_all(&dir).ok();
}
