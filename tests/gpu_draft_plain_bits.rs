//! A drafter whose rounds are verified exactly gives plain decoding's bits on a GPU (CUDA;
//! Metal on a Mac), on the tiny random Qwen3.5 checkpoint (`qwen::tiny::write`) with its MTP
//! layer and with a tiny DSpark draft: the reply of a session alone, a request sent again and
//! a next turn each have the log-probabilities of the same request decoded without a drafter,
//! bit for bit, in chunks of 1024 and of 20 tokens (every prompt pass under the 32 tokens the
//! device's prompt plan was asked from).
//!
//! Two things made them differ before. A decoder computed the logits of a reply's first token
//! with the host's head, where plain decoding takes the device's matrix-vector kernels
//! (`QwenModel::logits_device`): the first step alone, with a DSpark draft. And the MTP
//! decoder read a prompt chunk of 2 to 31 tokens on the host (`forward_hidden_mm`), where
//! plain decoding reads it on the device's prompt plan (`prefill_hidden`): the caches, and so
//! every step. Skipped without a GPU unless OXINFER_REQUIRE_CUDA=1.
//!
//! Its own test binary: it installs the process-wide GPU backend.

#![cfg(all(feature = "gpu", not(any(target_os = "ios", target_arch = "wasm32"))))]

mod isolate;

use oxinfer::engine::{Delta, Engine, EngineOptions, Message, Reply};
use oxinfer::generate::Flow;

fn quiet(_: &Delta) -> Flow {
    Flow::Continue
}

/// A reply's steps: each token with its most likely tokens and the bits of their
/// log-probabilities.
fn steps(r: &Reply) -> Vec<(u32, Vec<(u32, u32)>)> {
    assert_eq!(r.logprobs.len(), r.tokens.len());
    r.tokens
        .iter()
        .zip(&r.logprobs)
        .map(|(&t, l)| (t, l.top.iter().map(|&(k, p)| (k, p.to_bits())).collect()))
        .collect()
}

#[test]
fn exact_rounds_give_plain_decodings_bits() {
    let (kind, device) = match cfg!(target_os = "macos") {
        true => (oxinfer::platform::GpuKind::Metal, "metal"),
        false => (oxinfer::platform::GpuKind::Cuda, "cuda"),
    };
    let Ok(Some(_)) = oxinfer::gpu::init(&oxinfer::platform::detect(), oxinfer::platform::DevicePref::Gpu(kind)) else {
        assert!(std::env::var_os("OXINFER_REQUIRE_CUDA").is_none(), "no {device} device");
        eprintln!("no {device} device: skipped");
        return;
    };
    let dir = oxinfer::testdir::path("gpu-draft-plain-bits");
    let draft = oxinfer::testdir::path("gpu-draft-plain-bits-draft");
    let _ = std::fs::remove_dir_all(&dir);
    let _ = std::fs::remove_dir_all(&draft);
    oxinfer::qwen::tiny::write(&dir, false, true).unwrap();
    oxinfer::qwen::tiny::write_draft_device(&draft, 7).unwrap();
    let draft = draft.to_str().unwrap().to_string();
    let plain: Vec<(&str, &str)> = vec![("mtp", "0"), ("draft", "none")];
    let mtp: Vec<(&str, &str)> = vec![("mtp", "1"), ("draft", "none"), ("fast_verify", "0")];
    let dspark: Vec<(&str, &str)> = vec![("mtp", "0"), ("draft", &draft), ("fast_verify", "0")];
    // (Every round drafts: the policies' own rounds are few in a reply this short.)
    let mtp_fixed: Vec<(&str, &str)> = [&mtp[..], &[("mtp_fixed", "1")]].concat();
    let dspark_fixed: Vec<(&str, &str)> = [&dspark[..], &[("draft_fixed", "1")]].concat();
    for chunk in ["1024", "20"] {
        let load = |keys: &[(&str, &str)]| {
            let mut o = EngineOptions::default();
            o.set("device", device).unwrap();
            o.set("prefill_chunk", chunk).unwrap();
            o.set("lookup", "0").unwrap();
            for (key, value) in keys {
                o.set(key, value).unwrap();
            }
            o.prompt_cache = None;
            let mut e = Engine::load(dir.to_str().unwrap(), &o).unwrap();
            e.config_mut().max_tokens = 24;
            e.config_mut().logprobs = Some(64);
            e
        };
        // (A head of 20 tokens and more: a pass of its own, under 32 tokens; the tiny model's
        // tokens are bytes.)
        let request = vec![
            Message::system("Answer briefly."),
            Message::user("Name a famous library, and say in a few words why it is famous, please."),
        ];
        let next = |reply: &str| {
            let mut m = request.clone();
            m.push(Message::assistant(format!("{reply}!")));
            m.push(Message::user("And another one?"));
            m
        };
        let mut e = load(&plain);
        let first = e.chat(&request, &mut quiet).unwrap();
        let want = (steps(&first), steps(&e.chat(&next(&first.text), &mut quiet).unwrap()));
        // (The device's kernels round otherwise than the CPU's: the engine ran on it.)
        oxinfer::gpu::set_decode(Some(false));
        let cpu = steps(&load(&plain).chat(&request, &mut quiet).unwrap());
        oxinfer::gpu::set_decode(None);
        assert!(cpu != want.0, "chunks of {chunk}: the plain reply has the CPU steps' bits");
        for (name, keys, drafts) in [
            ("an MTP layer", &mtp, false),
            ("an MTP layer in fixed rounds", &mtp_fixed, true),
            ("a DSpark draft", &dspark, false),
            ("a DSpark draft in fixed rounds", &dspark_fixed, true),
        ] {
            let name = &format!("{name}, chunks of {chunk}");
            let mut e = load(keys);
            let r = e.chat(&request, &mut quiet).unwrap();
            assert_eq!(r.tokens, first.tokens, "{name}: the reply's tokens are not plain decoding's");
            let got = steps(&r);
            let same = got.iter().zip(&want.0).take_while(|(a, b)| a == b).count();
            assert!(
                got == want.0,
                "{name}: step {same} of {} does not have plain decoding's bits",
                got.len()
            );
            assert!(!drafts || r.stats.drafted > 0, "{name}: nothing was drafted");
            assert!(
                steps(&e.chat(&request, &mut quiet).unwrap()) == want.0,
                "{name}: the request sent again"
            );
            assert!(
                steps(&e.chat(&next(&first.text), &mut quiet).unwrap()) == want.1,
                "{name}: the next turn does not have plain decoding's bits"
            );
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
    let _ = std::fs::remove_dir_all(oxinfer::testdir::path("gpu-draft-plain-bits-draft"));
}
