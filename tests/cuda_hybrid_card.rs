//! A model too large for the card on CUDA whose long prompts run every layer on the device:
//! the host layers' prompt plan sends their weights to the card at each step
//! (`crate::gpu::decode::card_front`, `cuda_card.rs`). Split by `OXINFER_GPU_SPLIT=2` (the last
//! two layers' plans on the device), prompts of 32 tokens and more on the card plan
//! (`gpu::decode::set_card_min`), steps of 32 tokens (`OXINFER_CUDA_PREFILL_TOKENS=32`: a
//! 100-token prompt is four steps, each layer's weights sent four times), for
//!
//! - the tiny Qwen3 MoE in bf16 and as a `qwen3moe` GGUF with Q4_K experts;
//! - the tiny Qwen3.5 (Gated DeltaNet layers, their states on the side that runs them);
//! - a tiny Gemma 4, dense and with routed experts beside the dense MLP, sliding and full
//!   attention layers on both sides;
//! - the tiny Nemotron-H (blocks `ME*-M*`: Mamba-2, routed experts, attention, a dense MLP), a
//!   Mamba-2 block and an attention block on each side.
//!
//! Then the routed experts sent in pieces (`gpu::decode::set_card_piece_bytes`: an expert a
//! piece, each piece's gate / up and down matrices a unit of their own; the prompt's last step
//! of 4 tokens on the plan of the experts whole): the GGUF Qwen3 MoE and the tiny Nemotron-H
//! with `--quant q8` experts (the grouped GEMMs' formats).
//!
//! For each: the prompt's logits are the whole model's prompt plan's (the model unsplit, every
//! weight a device copy) bit for bit, the same bits twice; within the rounding of the split's
//! prompts before (the host's layers on the CPU, `set_card_min` past the prompt); the greedy
//! steps after it the host's tokens; and the card plan ran (`card_tokens`).
//!
//! Then a session's second prompt (40 tokens; right after the first, and after 4 greedy
//! steps): the host layers' KV copies its first prompt's pass left on the device are found
//! (`gpu::decode::card_reused`), the logits right after the first the whole model's prompt
//! plan's bits, and either the bits of the copies sent up again
//! (`gpu::decode::set_card_keep(Some(false))`) or of copies made at once for the positions a
//! split counts (`gpu::decode::set_card_count_kv(Some(true))`).
//!
//! Then a split the card's room decides (`cuda::set_card`, the tiny Qwen3 at 16 layers on a
//! card that takes 8 of them with the card plan's buffers and slots counted): every plan found
//! room, the prompt ran on the card plan, its logits the whole model's bits; the same with the
//! weights sent through page-locked buffers (`cuda::set_card_pin(Some(false))`).
//!
//! Skipped without a CUDA device. Its own test binary: it installs the process-wide backend.

#![cfg(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32"))))]

mod hybrid_models;
mod isolate;

use hybrid_models::{GEMMA_VOCAB, tiny_gemma, tiny_nemotron};
use oxinfer::generate::TextLm;
use oxinfer::ggml::GgmlType;
use oxinfer::model::{Model, Quant};
use oxinfer::nemotron::NemotronModel;
use oxinfer::qwen::QwenModel;
use oxinfer::safetensors::ModelFiles;
use oxinfer::sampler::argmax;
use std::path::Path;

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn prompt(n: usize, seed: u32, vocab: u32) -> Vec<u32> {
    (0..n as u32).map(|i| (i * 37 + seed * 11 + 5) % vocab).collect()
}

fn load_qwen(path: &Path) -> QwenModel<'static> {
    let cfg = oxinfer::config::QwenConfig::load(path).unwrap();
    let files = Box::leak(Box::new(ModelFiles::open(path, true).unwrap()));
    QwenModel::load(cfg, files, Quant::Bf16).unwrap()
}

fn load_gemma(path: &Path) -> Model<'static> {
    let cfg = oxinfer::config::TextConfig::load(path).unwrap();
    let files = Box::leak(Box::new(ModelFiles::open(path, true).unwrap()));
    Model::load(cfg, files, Quant::Bf16).unwrap()
}

/// A family the test splits.
trait Split: TextLm {
    fn load(path: &Path) -> Self;
    fn kv_half(&mut self, on: bool);
    fn device_layers(&self) -> Option<std::ops::Range<usize>>;
}

impl Split for QwenModel<'static> {
    fn load(path: &Path) -> Self {
        load_qwen(path)
    }
    fn kv_half(&mut self, on: bool) {
        self.set_kv_half(on).unwrap();
    }
    fn device_layers(&self) -> Option<std::ops::Range<usize>> {
        QwenModel::device_layers(self)
    }
}

impl Split for Model<'static> {
    fn load(path: &Path) -> Self {
        load_gemma(path)
    }
    fn kv_half(&mut self, on: bool) {
        self.set_kv_half(on).unwrap();
    }
    fn device_layers(&self) -> Option<std::ops::Range<usize>> {
        Model::device_layers(self)
    }
}

/// The tiny Nemotron-H loaded with `--quant q8` (its routed experts then the grouped GEMMs'
/// in prefill plans, sent in pieces by the card plan).
static NEMO_Q8: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

impl Split for NemotronModel<'static> {
    fn load(path: &Path) -> Self {
        let cfg = oxinfer::nemotron::NemotronConfig::load(path).unwrap();
        let files = Box::leak(Box::new(ModelFiles::open(path, true).unwrap()));
        let q = if NEMO_Q8.load(std::sync::atomic::Ordering::Relaxed) {
            Quant::Q8
        } else {
            Quant::Bf16
        };
        NemotronModel::load(cfg, files, q).unwrap()
    }
    fn kv_half(&mut self, on: bool) {
        self.kv_half = Some(on);
    }
    fn device_layers(&self) -> Option<std::ops::Range<usize>> {
        NemotronModel::device_layers(self)
    }
}

/// The prompt's logits, then `n` greedy steps' tokens.
fn run<M: TextLm>(m: &M, p: &[u32], n: usize) -> (Vec<f32>, Vec<u32>) {
    let mut s = m.new_session();
    let first = m.forward(&mut s, p);
    let mut l = first.clone();
    let mut toks = Vec::new();
    for _ in 0..n {
        let t = argmax(&l);
        toks.push(t);
        l = m.forward(&mut s, &[t]);
    }
    (first, toks)
}

fn max_diff(a: &[f32], b: &[f32]) -> (f32, f32) {
    let scale = b.iter().fold(1f32, |a, x| a.max(x.abs()));
    (a.iter().zip(b).fold(0f32, |m, (x, y)| m.max((x - y).abs())), scale)
}

type Case = (&'static str, std::path::PathBuf, f32);

/// The host's prompt logits and greedy tokens (its caches as the device's copies will be).
fn host<M: Split>(cases: &[Case], p: &[u32]) -> Vec<(Vec<f32>, Vec<u32>)> {
    let half = std::env::var("OXINFER_GPU_KV").map_or(true, |v| v != "f32");
    cases
        .iter()
        .map(|(_, path, _)| {
            let mut m = M::load(path);
            m.kv_half(half);
            run(&m, p, 8)
        })
        .collect()
}

/// The whole model's plans' prompt logits and greedy tokens.
fn whole<M: Split>(cases: &[Case], p: &[u32]) -> Vec<(Vec<f32>, Vec<u32>)> {
    cases
        .iter()
        .map(|(name, path, _)| {
            let m = M::load(path);
            let r = run(&m, p, 8);
            assert_eq!(m.device_layers(), None, "{name}: whole");
            r
        })
        .collect()
}

fn check<M: Split>(cases: &[Case], p: &[u32], whole: &[(Vec<f32>, Vec<u32>)], host: &[(Vec<f32>, Vec<u32>)]) {
    for (((name, path, tol), want), host) in cases.iter().zip(whole).zip(host) {
        let m = M::load(path);
        // The split's prompts before: the host's layers on the CPU.
        oxinfer::gpu::decode::set_card_min(Some(usize::MAX));
        let (before, _) = run(&m, p, 0);
        let nl = m.n_layers();
        assert_eq!(m.device_layers(), Some(nl - 2..nl), "{name}: the device's layers");
        oxinfer::gpu::decode::set_card_min(Some(32));
        let ran = oxinfer::gpu::decode::card_tokens();
        let (got, toks) = run(&m, p, 8);
        assert_eq!(
            oxinfer::gpu::decode::card_tokens() - ran,
            p.len() as u64,
            "{name}: the prompt's host layers on the device"
        );
        let (d, scale) = max_diff(&got, &want.0);
        eprintln!("[{name}: streamed split against the whole model's plans: max diff {d} (logits up to {scale})]");
        assert_eq!(bits(&got), bits(&want.0), "{name}: the whole model's prompt plan's bits");
        let (again, _) = run(&m, p, 0);
        assert_eq!(bits(&again), bits(&got), "{name}: the prompt again");
        let (d, scale) = max_diff(&got, &before);
        assert!(
            d <= tol * scale,
            "{name}: against the split's prompt before: max diff {d} (logits up to {scale})"
        );
        assert_eq!(toks, host.1, "{name}: greedy tokens");
    }
}

/// Two prompts on one session (`p1`, `between` greedy steps, `p2`): the second's logits.
fn two<M: TextLm>(m: &M, p1: &[u32], between: usize, p2: &[u32]) -> Vec<f32> {
    let mut s = m.new_session();
    let mut l = m.forward(&mut s, p1);
    for _ in 0..between {
        l = m.forward(&mut s, &[argmax(&l)]);
    }
    m.forward(&mut s, p2)
}

/// The whole model's plans' second prompts ([`two`]: right after the first, and after 4
/// greedy steps).
fn whole_two<M: Split>(cases: &[Case], p1: &[u32], p2: &[u32]) -> Vec<(Vec<f32>, Vec<f32>)> {
    cases
        .iter()
        .map(|(name, path, _)| {
            let m = M::load(path);
            let r = (two(&m, p1, 0, p2), two(&m, p1, 4, p2));
            assert_eq!(m.device_layers(), None, "{name}: whole");
            r
        })
        .collect()
}

/// A session's second prompt on the card plan finds the host layers' KV copies its first
/// left on the device (`gpu::decode::card_reused`) and gives the bits of the copies sent up
/// again (`set_card_keep(Some(false))`): right after the first, the whole model's prompt
/// plan's bits; after greedy steps (their host layers' keys and values the CPU's), the same
/// bits as without the kept copies. `kv[i]`: whether case `i`'s host layers have keys and
/// values (the tiny Qwen3.5's two are Gated DeltaNet layers: nothing to keep).
fn check_reuse<M: Split>(cases: &[Case], p1: &[u32], p2: &[u32], whole: &[(Vec<f32>, Vec<f32>)], kv: &[bool]) {
    oxinfer::gpu::decode::set_card_min(Some(32));
    for (((name, path, _), want), &kv) in cases.iter().zip(whole).zip(kv) {
        let k = kv as u64;
        let m = M::load(path);
        let reused = oxinfer::gpu::decode::card_reused();
        let ran = oxinfer::gpu::decode::card_tokens();
        let next = two(&m, p1, 0, p2);
        assert_eq!(
            oxinfer::gpu::decode::card_tokens() - ran,
            (p1.len() + p2.len()) as u64,
            "{name}: both prompts on the card plan"
        );
        assert_eq!(oxinfer::gpu::decode::card_reused() - reused, k, "{name}: the copies kept");
        assert_eq!(bits(&next), bits(&want.0), "{name}: second prompt, the whole model's bits");
        let after = two(&m, p1, 4, p2);
        assert_eq!(oxinfer::gpu::decode::card_reused() - reused, 2 * k, "{name}: kept past steps");
        let (d, scale) = max_diff(&after, &want.1);
        eprintln!("[{name}: second prompt after 4 steps against the whole model's: max diff {d} (logits up to {scale})]");
        oxinfer::gpu::decode::set_card_keep(Some(false));
        let sent = (two(&m, p1, 0, p2), two(&m, p1, 4, p2));
        oxinfer::gpu::decode::set_card_keep(None);
        assert_eq!(oxinfer::gpu::decode::card_reused() - reused, 2 * k, "{name}: none kept when off");
        assert_eq!(bits(&sent.0), bits(&next), "{name}: kept against sent up");
        assert_eq!(bits(&sent.1), bits(&after), "{name}: after steps, kept against sent up");
        // The host layers' copies made at once for the positions a split counts, and kept in
        // that room (`set_card_count_kv`, `OXINFER_GPU_CARD_KV=1`): the same bits.
        oxinfer::gpu::decode::set_card_count_kv(Some(true));
        let m = M::load(path);
        let counted = (two(&m, p1, 0, p2), two(&m, p1, 4, p2));
        oxinfer::gpu::decode::set_card_count_kv(None);
        assert_eq!(
            oxinfer::gpu::decode::card_reused() - reused,
            4 * k,
            "{name}: kept in their own room"
        );
        assert_eq!(bits(&counted.0), bits(&next), "{name}: copies of the counted positions");
        if !kv {
            // Qwen3.5's recurrent-only front gets a fresh device slot even
            // for the second prompt. A clear racing its asynchronous state
            // upload used to corrupt about one in a hundred second prompts.
            let expected = bits(&want.0);
            for trial in 0..256 {
                let got = two(&m, p1, 0, p2);
                assert_eq!(bits(&got), expected, "{name}: fresh recurrent state upload {trial}");
            }
        }
        assert_eq!(
            bits(&counted.1),
            bits(&after),
            "{name}: after steps, copies of the counted positions"
        );
    }
}

#[test]
fn host_layers_streamed_to_the_card() {
    // SAFETY: first thing in the process's only test, before any other thread reads it.
    unsafe {
        std::env::set_var("OXINFER_CUDA_PREFILL_TOKENS", "32");
        // On a unified-memory device mapped weights bypass hybrid splitting.
        // Exercise the card plans and the explicit split on that device too.
        std::env::set_var("OXINFER_CUDA_MAP", "0");
    }
    let dir = oxinfer::testdir::path("cuda-hybrid-card");
    let qv = oxinfer::qwen::tiny::SPECIAL_BASE;
    oxinfer::qwen::tiny::write_qwen3_moe(&dir).unwrap();
    let gguf = dir.join("tiny-qwen3moe-q4k.gguf");
    oxinfer::qwen::tiny::write_qwen3_moe_gguf(&dir, &gguf, &|name, _| {
        if name.contains("_exps") && !name.contains("down") {
            Some(GgmlType::Q4_K)
        } else if name.starts_with("blk.") && !name.contains("norm") && !name.contains("gate_inp") {
            Some(GgmlType::Q8_0)
        } else {
            None
        }
    })
    .unwrap();
    let q35 = dir.join("qwen35");
    oxinfer::qwen::tiny::write(&q35, false, false).unwrap();
    let qwens = [
        ("qwen3moe bf16", dir.clone(), 2e-2),
        ("qwen3moe gguf q4_k", gguf, 0.15),
        ("qwen3.5", q35, 2e-2),
    ];
    let gemmas = [
        ("gemma4", tiny_gemma(&dir, false, 4), 2e-2),
        ("gemma4 moe", tiny_gemma(&dir, true, 4), 2e-2),
    ];
    let pq = prompt(100, 3, qv);
    let pg = prompt(100, 3, GEMMA_VOCAB as u32);
    let host_q = host::<QwenModel>(&qwens, &pq);
    let host_g = host::<Model>(&gemmas, &pg);
    let nemos = [("nemotron-h", tiny_nemotron(&dir, "nemotron", "ME*-M*"), 2e-2)];
    let host_n = host::<NemotronModel>(&nemos, &pq);
    let nemos_q8 = [("nemotron-h q8, experts in pieces", nemos[0].1.clone(), 0.15)];
    NEMO_Q8.store(true, std::sync::atomic::Ordering::Relaxed);
    let host_n8 = host::<NemotronModel>(&nemos_q8, &pq);
    NEMO_Q8.store(false, std::sync::atomic::Ordering::Relaxed);
    let plat = oxinfer::platform::detect();
    let Ok(Some(be)) = oxinfer::gpu::init(&plat, oxinfer::platform::DevicePref::Auto) else {
        eprintln!("[no GPU backend: skipped]");
        return;
    };
    if !be.name().starts_with("cuda") {
        eprintln!("[not a CUDA device: skipped]");
        return;
    }
    // The whole model's plans (the tiny models fit the card).
    let whole_q = whole::<QwenModel>(&qwens, &pq);
    let whole_g = whole::<Model>(&gemmas, &pg);
    let whole_n = whole::<NemotronModel>(&nemos, &pq);
    NEMO_Q8.store(true, std::sync::atomic::Ordering::Relaxed);
    let whole_n8 = whole::<NemotronModel>(&nemos_q8, &pq);
    NEMO_Q8.store(false, std::sync::atomic::Ordering::Relaxed);
    // A second prompt on the session (`check_reuse`).
    let (p2q, p2g) = (prompt(40, 7, qv), prompt(40, 7, GEMMA_VOCAB as u32));
    let two_q = whole_two::<QwenModel>(&qwens, &pq, &p2q);
    let two_g = whole_two::<Model>(&gemmas, &pg, &p2g);
    let two_n = whole_two::<NemotronModel>(&nemos, &pq, &p2q);
    // SAFETY: no other thread of the test reads the environment now.
    unsafe { std::env::set_var("OXINFER_GPU_SPLIT", "2") };
    check::<QwenModel>(&qwens, &pq, &whole_q, &host_q);
    check::<Model>(&gemmas, &pg, &whole_g, &host_g);
    check::<NemotronModel>(&nemos, &pq, &whole_n, &host_n);
    // The host layers' KV copies kept for the session's next prompt.
    check_reuse::<QwenModel>(&qwens, &pq, &p2q, &two_q, &[true, true, false]);
    check_reuse::<Model>(&gemmas, &pg, &p2g, &two_g, &[true, true]);
    check_reuse::<NemotronModel>(&nemos, &pq, &p2q, &two_n, &[true]);
    // Routed experts in pieces (an expert a piece): the GGUF Qwen3 MoE's and the q8 Nemotron-H's,
    // the prompt's last step of 4 tokens on the plan of the experts whole.
    oxinfer::gpu::decode::set_card_piece_bytes(Some(1));
    check::<QwenModel>(&qwens[1..2], &pq, &whole_q[1..2], &host_q[1..2]);
    NEMO_Q8.store(true, std::sync::atomic::Ordering::Relaxed);
    check::<NemotronModel>(&nemos_q8, &pq, &whole_n8, &host_n8);
    NEMO_Q8.store(false, std::sync::atomic::Ordering::Relaxed);
    oxinfer::gpu::decode::set_card_piece_bytes(None);

    // A split the room decides, the card plan counted.
    // SAFETY: as above.
    unsafe { std::env::remove_var("OXINFER_GPU_SPLIT") };
    let dense = dir.join("dense16");
    oxinfer::qwen::tiny::write_dense_device_layers(&dense, 16).unwrap();
    let pd = prompt(100, 5, 256);
    let want = run(&load_qwen(&dense), &pd, 0).0;
    const MB: u64 = 1 << 20;
    let layers_on = |card: u64| {
        oxinfer::cuda::set_card(Some(card * MB), 0);
        let m = load_qwen(&dense);
        m.forward(&mut m.new_session(), &pd[..4]);
        m.device_layers().map_or(if m.gpu_decode_available() { 16 } else { 0 }, |r| r.len())
    };
    let (mut lo, mut hi) = (0u64, 4096u64);
    while hi - lo > 1 {
        let mid = (lo + hi) / 2;
        if layers_on(mid) >= 8 {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    oxinfer::cuda::set_card(Some(hi * MB), 0);
    let missed = oxinfer::gpu::decode::plan_no_room_count();
    let m = load_qwen(&dense);
    let ran = oxinfer::gpu::decode::card_tokens();
    let (got, _) = run(&m, &pd, 4);
    let on = m.device_layers().expect("a split").len();
    eprintln!("[a card of {hi} MB: {on} layers on the device]");
    assert!((8..16).contains(&on), "{on} layers on the device on a card of {hi} MB");
    assert_eq!(oxinfer::gpu::decode::plan_no_room_count(), missed, "a plan without room");
    assert_eq!(
        oxinfer::gpu::decode::card_tokens() - ran,
        pd.len() as u64,
        "the prompt on the card plan"
    );
    assert_eq!(bits(&got), bits(&want), "the split on the card's room: the whole model's bits");
    drop(m);
    // The weights through page-locked buffers (where the driver registers no read-only pages).
    oxinfer::cuda::set_card_pin(Some(false));
    let m = load_qwen(&dense);
    let ran = oxinfer::gpu::decode::card_tokens();
    let (got, _) = run(&m, &pd, 0);
    assert_eq!(
        oxinfer::gpu::decode::card_tokens() - ran,
        pd.len() as u64,
        "staged: the prompt on the card plan"
    );
    assert_eq!(bits(&got), bits(&want), "staged: the whole model's bits");
    oxinfer::cuda::set_card_pin(None);
    drop(m);
    oxinfer::cuda::set_card(None, 0);
    std::fs::remove_dir_all(&dir).ok();
}
