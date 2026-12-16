//! A reply decoded with plain steps on a speculative decoder (what a request does beside others
//! on the server, [`oxinfer::batch`]) on CUDA, on tiny random checkpoints: the tiny Qwen3.5 with
//! a DSpark draft (its context in the device's caches) and with its MTP head, and the tiny Qwen4
//! with its MTP head. The sessions keep recurrent states (Gated DeltaNet layers; Qwen4's n-gram
//! conv), so the next prompt goes back to a checkpoint taken where the plain steps started and
//! runs the reply's tokens again for the draft: the checkpoint must hold the states as the
//! device left them (after rounds whose verification passes kept them there, and after a
//! rewind), and going back must bring them to the device again. The replies are plain greedy
//! decoding's on the same device, the next turn drafts, and the logits after its prompt are
//! those of a decoder that read the reply as a prompt in the same passes, bit for bit. Skipped
//! without an NVIDIA GPU unless OXINFER_REQUIRE_CUDA=1.
//!
//! Its own test binary: it installs the process-wide GPU backend.

#![cfg(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32"))))]

use oxinfer::dspark::{Dspark, DsparkDecoder, DsparkOptions};
use oxinfer::generate::{self, Flow, Start, TextLm};
use oxinfer::model::Quant;
use oxinfer::qwen::QwenModel;
use oxinfer::qwen_mtp::{MtpDecoder, MtpOptions};
use oxinfer::safetensors::ModelFiles;
use oxinfer::sampler::Sampler;

const N: usize = 24;

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn toks(n: usize, seed: u32) -> Vec<u32> {
    (0..n as u32).map(|i| (i * 37 + seed * 11 + 5) % 256).collect()
}

fn greedy() -> Sampler {
    Sampler::new(0.0, 0, 1.0, 1)
}

/// Stops the rounds after two of them.
fn after_two() -> impl Fn() -> bool {
    let asked = std::cell::Cell::new(0);
    move || {
        asked.set(asked.get() + 1);
        asked.get() > 2
    }
}

/// Plain greedy decoding of two turns on the device: the replies and the position after the
/// second prompt.
fn plain(m: &QwenModel, a: &[u32], b: &[u32]) -> ([Vec<u32>; 2], usize) {
    let last = |hs: &[f32]| TextLm::logits(m, &hs[hs.len() - m.cfg.hidden_size..], 1);
    let mut s = m.new_session();
    let lg = last(&generate::prefill(m, &mut s, a, 512, &[]));
    let r1 = generate::decode(m, &mut s, lg, &mut greedy(), &[], N, &mut |_| Flow::Continue).tokens;
    let lg = last(&generate::prefill(m, &mut s, b, 512, &[]));
    let pos = s.pos;
    let r2 = generate::decode(m, &mut s, lg, &mut greedy(), &[], N, &mut |_| Flow::Continue).tokens;
    ([r1, r2], pos)
}

fn dspark(m: &QwenModel, draft: &Dspark, name: &str) {
    let (a, b) = (toks(40, 4), toks(17, 5));
    let (want, pos2) = plain(m, &a, &b);
    let opts = || {
        let mut o = DsparkOptions::default();
        o.draft_tokens = 3;
        o.cost_aware = false;
        o
    };
    for rounds_first in [false, true] {
        let what = format!("{name} DSpark, rounds first {rounds_first}");
        let mut d = DsparkDecoder::new(m, draft, opts());
        let lg = d.prefill(&a, 512);
        let (got, at, fed) = if rounds_first {
            let (r, yielded) = generate::decode_rounds_until(&mut d, &lg, &mut greedy(), &[], N, &mut |_| Flow::Continue, &after_two());
            assert!(yielded && r.tokens.len() < N, "{what}: {} tokens in two rounds", r.tokens.len());
            let (n, run) = (r.tokens.len(), *r.tokens.last().unwrap());
            let at = d.plain_turn_checkpointed(3);
            let rest = generate::decode_from(m, &mut d.sess, r.tokens, Start::Run(run), &mut greedy(), &[], N, &mut |_| {
                Flow::Continue
            });
            let fed = rest.tokens[n - 1..][..d.sess.pos - at].to_vec();
            (rest.tokens, at, fed)
        } else {
            let at = d.plain_turn_checkpointed(3);
            let r = generate::decode(m, &mut d.sess, lg, &mut greedy(), &[], N, &mut |_| Flow::Continue);
            let fed = r.tokens[..d.sess.pos - at].to_vec();
            (r.tokens, at, fed)
        };
        assert!(d.has_checkpoint(at), "{what}: no checkpoint of the plain turn's start");
        d.end_plain_turn(at, &fed);
        assert_eq!(got, want[0], "{what}: the plain turn");
        let lg = d.prefill(&b, 512);
        assert_eq!(d.sess.pos, pos2, "{what}: the position after the second prompt");
        if !rounds_first {
            let mut f = DsparkDecoder::new(m, draft, opts());
            f.prefill(&a, 512);
            let again: Vec<u32> = fed.iter().chain(&b).copied().collect();
            assert_eq!(
                bits(&lg),
                bits(&f.prefill(&again, 512)),
                "{what}: the logits after the second prompt"
            );
        }
        let before = d.stats.drafted;
        let got = generate::decode_rounds(&mut d, &lg, &mut greedy(), &[], N, &mut |_| Flow::Continue).tokens;
        assert!(d.stats.drafted > before, "{what}: no drafts after the plain turn");
        assert_eq!(got, want[1], "{what}: the turn after it");
    }
}

fn mtp(m: &QwenModel, files: &ModelFiles, name: &str) {
    let head = m.load_mtp(files).unwrap();
    let (a, b) = (toks(40, 4), toks(17, 5));
    let (want, pos2) = plain(m, &a, &b);
    let opts = || {
        let mut o = MtpOptions::default();
        o.draft_tokens = 3;
        o
    };
    for rounds_first in [false, true] {
        let what = format!("{name} MTP, rounds first {rounds_first}");
        let mut d = MtpDecoder::new(m, &head, opts());
        let lg = d.prefill(&a, 512);
        let (got, at, fed) = if rounds_first {
            let (r, yielded) = generate::decode_rounds_until(&mut d, &lg, &mut greedy(), &[], N, &mut |_| Flow::Continue, &after_two());
            assert!(yielded && r.tokens.len() < N, "{what}: {} tokens in two rounds", r.tokens.len());
            let (n, run) = (r.tokens.len(), *r.tokens.last().unwrap());
            let at = d.plain_turn(3);
            let rest = generate::decode_from(m, &mut d.sess, r.tokens, Start::Run(run), &mut greedy(), &[], N, &mut |_| {
                Flow::Continue
            });
            let fed = rest.tokens[n - 1..][..d.sess.pos - at].to_vec();
            (rest.tokens, at, fed)
        } else {
            let at = d.plain_turn(3);
            let r = generate::decode(m, &mut d.sess, lg, &mut greedy(), &[], N, &mut |_| Flow::Continue);
            let fed = r.tokens[..d.sess.pos - at].to_vec();
            (r.tokens, at, fed)
        };
        assert!(
            d.drafting() && d.has_checkpoint(at),
            "{what}: no checkpoint of the plain turn's start"
        );
        d.end_plain_turn(at, &fed);
        assert_eq!(got, want[0], "{what}: the plain turn");
        let lg = d.prefill(&b, 512);
        assert_eq!(d.sess.pos, pos2, "{what}: the position after the second prompt");
        if !rounds_first {
            let mut f = MtpDecoder::new(m, &head, opts());
            f.prefill(&a, 512);
            let again: Vec<u32> = fed.iter().chain(&b).copied().collect();
            assert_eq!(
                bits(&lg),
                bits(&f.prefill(&again, 512)),
                "{what}: the logits after the second prompt"
            );
        }
        let before = d.stats.drafted;
        let got = generate::decode_mtp(&mut d, &lg, &mut greedy(), &[], N, &mut |_| Flow::Continue).tokens;
        assert!(d.stats.drafted > before, "{what}: no drafts after the plain turn");
        assert_eq!(got, want[1], "{what}: the turn after it");
    }
}

#[test]
fn plain_turns_go_back_to_their_checkpoint_on_the_device() {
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
    let tmp = std::env::temp_dir().join(format!("oxinfer-cuda-plain-turn-{}", std::process::id()));
    for (name, moe) in [("dense", false), ("moe", true)] {
        let dir = tmp.join(name);
        oxinfer::qwen::tiny::write(&dir, moe, true).unwrap();
        let files = ModelFiles::open(&dir, true).unwrap();
        let m = QwenModel::load(oxinfer::config::QwenConfig::load(&dir).unwrap(), &files, Quant::Bf16).unwrap();
        assert!(m.new_session().checkpointable(), "{name}: no recurrent layers");
        let ddir = tmp.join(format!("{name}-draft"));
        oxinfer::qwen::tiny::write_draft(&ddir, 11).unwrap();
        let df = ModelFiles::open(&ddir, true).unwrap();
        let draft = Dspark::load(&ddir, &df, m.cfg.hidden_size, m.cfg.vocab_size, Quant::Bf16).unwrap();
        dspark(&m, &draft, name);
        mtp(&m, &files, name);
    }
    let dir = tmp.join("qwen4");
    oxinfer::qwen::tiny::write_qwen4(&dir, false).unwrap();
    let files = ModelFiles::open(&dir, true).unwrap();
    let m = QwenModel::load(oxinfer::config::QwenConfig::load(&dir).unwrap(), &files, Quant::Bf16).unwrap();
    assert!(!m.new_session().checkpointable() && m.new_session().checkpoints_turns());
    mtp(&m, &files, "Qwen4");
    std::fs::remove_dir_all(&tmp).unwrap();
}
