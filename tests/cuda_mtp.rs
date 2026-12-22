//! Qwen3.5 MTP speculative decoding on CUDA, on a tiny random checkpoint: the MTP layer drafts on
//! the device (`QwenMtp::gpu_row`), the verification passes keep the recurrent states from before
//! them on the device (`DecodePlan::snapshots_states`) and a rewind restores them there, and on a
//! discrete card the session's states are page-locked memory the plans copy straight into. The
//! greedy reply must be plain greedy decoding's on the same device, token for token, and the
//! logits after it those of a session that decoded plainly, bit for bit (the multi-token plans of
//! a discrete card are exact). Skipped without an NVIDIA GPU unless OXINFER_REQUIRE_CUDA=1.
//!
//! Its own test binary: it installs the process-wide GPU backend.

#![cfg(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32"))))]

mod isolate;

use oxinfer::model::Quant;
use oxinfer::qwen::QwenModel;
use oxinfer::safetensors::ModelFiles;

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

#[test]
fn mtp_on_the_device_gives_plain_greedy_decoding() {
    let plat = oxinfer::platform::detect();
    let pref = oxinfer::platform::DevicePref::Gpu(oxinfer::platform::GpuKind::Cuda);
    let Ok(Some(_)) = oxinfer::gpu::init(&plat, pref) else {
        assert!(
            !std::env::var("OXINFER_REQUIRE_CUDA").is_ok_and(|v| v == "1"),
            "the CUDA release check requires a working NVIDIA device"
        );
        eprintln!("no CUDA device: skipped");
        return;
    };
    let dir = oxinfer::testdir::path("cuda-mtp");
    oxinfer::qwen::tiny::write(&dir, false, true).unwrap();
    let files = ModelFiles::open(&dir, true).unwrap();
    let cfg = oxinfer::config::QwenConfig::load(&dir).unwrap();
    let m = QwenModel::load(cfg, &files, Quant::Bf16).unwrap();
    let mtp = m.load_mtp(&files).unwrap();
    let prompt: Vec<u32> = (0..37u32).map(|i| (i * 37 + 5) % 256).collect();
    let n = 48;

    // Plain greedy decoding, one-token steps on the device.
    let mut s = m.new_session();
    let mut l = m.forward(&mut s, &prompt);
    let mut plain = Vec::with_capacity(n);
    for _ in 0..n {
        let t = oxinfer::sampler::argmax(&l);
        plain.push(t);
        l = m.forward(&mut s, &[t]);
    }
    let plain_last = bits(&l);

    // Fixed drafts of 1 to 4 tokens: verification passes of 2 to 5 tokens, with rewinds
    // wherever a draft is rejected. Repeat the same lengths with fresh sessions. Their
    // buffers can land at the same addresses, but a graph from a dropped session must
    // never be replayed against the new allocations.
    for k in (1..=4).chain(1..=4) {
        let mut opts = oxinfer::qwen_mtp::MtpOptions::default();
        opts.draft_tokens = k;
        let mut d = oxinfer::qwen_mtp::MtpDecoder::new(&m, &mtp, opts);
        let l0 = d.prefill(&prompt, 512);
        let mut g = oxinfer::sampler::Sampler::new(0.0, 0, 1.0, 1);
        let mut out = vec![oxinfer::sampler::argmax(&l0)];
        d.push(out[0]);
        while out.len() < n {
            out.extend(d.step(&mut g, n - out.len()));
        }
        out.truncate(n);
        assert_eq!(out, plain, "drafts of {k}: the plain greedy tokens");
        assert!(
            d.stats.accepted < d.stats.drafted,
            "drafts of {k}: no draft was rejected (no rewind)"
        );
        // The session where plain decoding left it: one more plain step from the same token.
        let next = *out.last().unwrap();
        let mut sess = d.sess.clone();
        // (The decoder's session holds the committed tokens up to the last one, not yet run.)
        assert_eq!(sess.pos, prompt.len() + n - 1, "drafts of {k}: position");
        let after = m.forward(&mut sess, &[next]);
        assert_eq!(bits(&after), plain_last, "drafts of {k}: the logits after the reply");
    }

    // A runtime LoRA adapter on the MTP layer (its `fc`, attention and MLP): the layer still
    // drafts on the device, through the adapted matvecs' side paths, each row as the CPU path's
    // (the same cache and input); the drafts change, the verified reply does not.
    drop(mtp);
    drop(m);
    let ad = dir.join("mtp-adapter");
    oxinfer::qwen::tiny::write_mtp_adapter(&ad, 9, 0.5).unwrap();
    let cfg = oxinfer::config::QwenConfig::load(&dir).unwrap();
    let mut m = QwenModel::load(cfg, &files, Quant::Bf16).unwrap();
    oxinfer::lora::attach_specs(&mut m, &[oxinfer::lora::LoraSpec::new(ad, 1.0)], &dir, false).unwrap();
    let mtp = m.load_mtp(&files).unwrap();
    let mut opts = oxinfer::qwen_mtp::MtpOptions::default();
    opts.draft_tokens = 3;
    oxinfer::qwen_mtp::set_device_check(true);
    let mut d = oxinfer::qwen_mtp::MtpDecoder::new(&m, &mtp, opts);
    let l0 = d.prefill(&prompt, 512);
    let mut g = oxinfer::sampler::Sampler::new(0.0, 0, 1.0, 1);
    let mut out = vec![oxinfer::sampler::argmax(&l0)];
    d.push(out[0]);
    while out.len() < n {
        out.extend(d.step(&mut g, n - out.len()));
    }
    out.truncate(n);
    let (rows, worst) = oxinfer::qwen_mtp::device_check_worst();
    oxinfer::qwen_mtp::set_device_check(false);
    assert_eq!(out, plain, "adapted MTP layer: the plain greedy tokens");
    assert!(rows >= n / 2, "adapted MTP layer: {rows} rows ran on the device");
    // (The CPU's rows attend over the MTP layer's host cache, f32 rows; the device's over its
    // copy's: half rows by default, q8 ones with `gpu_kv=q8`, which round more.)
    let tol = if oxinfer::gpu::kv_q8_enabled() { 1e-2 } else { 1e-3 };
    assert!(worst <= tol, "adapted MTP layer: device rows differ from the CPU's by {worst:.2e}");
    std::fs::remove_dir_all(&dir).unwrap();
}
