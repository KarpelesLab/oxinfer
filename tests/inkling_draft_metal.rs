//! Inkling-2 with its block drafter on Metal, on tiny random checkpoints
//! (`oxinfer::inkling::tiny::write_tiny_metal` with `write_tiny_mtp_metal`, at the sizes the
//! kernels take): the release's `mtp.safetensors` and its two GGUF conversions (llama.cpp's
//! pull request layout and the merged converter's). With the draft pass on the device
//! (`metal_inkling_draft`), with the drafter kept on the CPU beside the device target, and with
//! everything on the CPU, greedy decoding gives the plain greedy tokens; a draft pass on the
//! device proposes the CPU drafter's tokens, with its logits to rounding.
//!
//! Its own test binary: it installs the process-wide GPU backend.

#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

mod isolate;

use oxinfer::dspark::{Dspark, DsparkDecoder, DsparkOptions};
use oxinfer::generate::{self, Flow};
use oxinfer::inkling::{Inkling2Config, Inkling2Model, check_draft, tiny};
use oxinfer::model::Quant;
use oxinfer::safetensors::ModelFiles;
use oxinfer::sampler::Sampler;

fn toks(n: usize, seed: usize) -> Vec<u32> {
    (0..n).map(|i| ((i * 29 + seed * 11 + i / 5) % 250) as u32).collect()
}

fn options(k: usize, device: bool) -> DsparkOptions {
    let mut o = DsparkOptions::default();
    o.draft_tokens = k;
    o.cost_aware = false;
    o.device = Some(device);
    o
}

#[test]
fn inkling_tiny_drafter_on_the_gpu() {
    let Ok(Some(_)) = oxinfer::gpu::init(oxinfer::platform::detected(), oxinfer::platform::DevicePref::Auto) else {
        eprintln!("[no GPU backend: skipped]");
        return;
    };
    let dir = std::env::temp_dir().join(format!("oxinfer-ink-draft-metal-{}", std::process::id()));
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
        // No device engine for the model here (the paravirtual GPU of CI's macOS virtual
        // machines has no matrix units): as `metal_split_attention` does.
        eprintln!("[no Inkling-2 device engine here: skipped]");
        std::fs::remove_dir_all(&dir).ok();
        return;
    }
    let (h, v) = (m.cfg.hidden_size, m.cfg.vocab_size);
    let ids = toks(40, 2);
    let n = 80;

    // Plain greedy decoding on the device, and on the CPU.
    let plain_of = |m: &Inkling2Model| {
        let mut sp = Sampler::new(0.0, 0, 1.0, 1);
        let mut s = m.new_session();
        let hs = generate::prefill(m, &mut s, &ids, 16, &[]);
        let first = m.logits(&hs[hs.len() - h..], 1);
        generate::decode(m, &mut s, first, &mut sp, &[], n, &mut |_| Flow::Continue).tokens
    };
    let plain = plain_of(&m);
    assert_eq!(plain.len(), n);
    let distinct = plain.iter().collect::<std::collections::BTreeSet<_>>().len();
    assert!(distinct > 3, "degenerate reference ({distinct} distinct tokens)");
    let plain_cpu = oxinfer::gpu::on_cpu(|| plain_of(&mc));

    let spec = |m: &Inkling2Model, d: &Dspark, k: usize, device: bool| {
        d.set_verify_cap(m.max_draft());
        let mut dec = DsparkDecoder::new(m, d, options(k.min(m.max_draft()), device));
        let lg = dec.prefill(&ids, 16);
        let mut sp = Sampler::new(0.0, 0, 1.0, 1);
        let out = generate::decode_rounds(&mut dec, &lg, &mut sp, &[], n, &mut |_| Flow::Continue).tokens;
        (out, dec.stats.rounds, dec.stats.accepted, dec.stats.drafted)
    };
    for (name, path) in [
        ("mtp.safetensors", dir.join("mtp.safetensors")),
        ("PR GGUF", pr),
        ("merged GGUF", merged),
    ] {
        let df: &'static ModelFiles = Box::leak(Box::new(ModelFiles::open(&path, true).unwrap()));
        let draft = || Dspark::load(&path, df, h, v, Quant::Bf16).unwrap();
        let (dg, dh, dc) = (draft(), draft(), draft());
        check_draft(&m, &dg).unwrap();
        // A draft pass on the device proposes what the CPU drafter proposes from the same
        // context (the tiny random drafter's drafts are seldom the target's tokens, so the
        // rounds below accept few: the proposals themselves are compared here).
        let k = dg.cfg.max_draft();
        let propose = |d: &Dspark, device: bool| {
            let mut dec = DsparkDecoder::new(&m, d, options(k, device));
            let lg = dec.prefill(&ids, 16);
            let anchor = oxinfer::sampler::argmax(&lg);
            d.draft_logits(&m, dec.draft_session_mut(), anchor, k)
        };
        let (gl, gt) = propose(&dg, true);
        assert!(dg.ink_on_device(), "{name}: the draft pass did not run on the device");
        let (hl, ht) = propose(&dh, false);
        assert!(!dh.ink_on_device());
        assert_eq!(gt, ht, "{name}: the device drafter's tokens");
        assert_eq!(gt.len(), k);
        let scale = hl.iter().fold(0f32, |m, v| m.max(v.abs()));
        let worst = gl.iter().zip(&hl).fold(0f32, |m, (a, b)| m.max((a - b).abs())) / scale;
        eprintln!("[Inkling-2 tiny, {name}: {k} draft slots on the GPU against the CPU drafter: logits {worst:.1e} relative]");
        assert!(
            worst > 0.0,
            "{name}: the device's draft logits are the CPU's bit for bit: did the device run?"
        );
        assert!(worst < 2e-2, "{name}: draft logits differ by {worst}");
        for k in [1, k] {
            // The draft pass on the device.
            let (out, rounds, acc, drafted) = spec(&m, &dg, k, true);
            assert_eq!(out, plain, "{name}, {k} drafts, drafter on the GPU");
            assert!(drafted > 0, "{name}, {k} drafts: none made");
            // The drafter on the CPU beside the device target: the same output and the same
            // drafts accepted.
            let (out_h, _, acc_h, drafted_h) = spec(&m, &dh, k, false);
            assert_eq!(out_h, plain, "{name}, {k} drafts, drafter on the CPU");
            // Everything on the CPU.
            let (out_c, _, acc_c, drafted_c) = oxinfer::gpu::on_cpu(|| spec(&mc, &dc, k, false));
            assert_eq!(out_c, plain_cpu, "{name}, {k} drafts, CPU");
            eprintln!(
                "[Inkling-2 tiny, {name}, {k} drafts: GPU drafter {rounds} rounds, {acc} of {drafted} accepted; \
                 CPU drafter beside the GPU target {acc_h} of {drafted_h}; CPU {acc_c} of {drafted_c}]"
            );
            assert_eq!(
                (acc, drafted),
                (acc_h, drafted_h),
                "{name}, {k} drafts: the device drafter's drafts are not the CPU drafter's"
            );
        }
    }
    eprintln!(
        "[Inkling-2 tiny: plain greedy on the GPU and on the CPU agree on {} of {n} tokens]",
        plain.iter().zip(&plain_cpu).take_while(|(a, b)| a == b).count()
    );
    std::fs::remove_dir_all(&dir).ok();
}
