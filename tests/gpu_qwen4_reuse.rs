//! What a Qwen4 session keeps of an earlier request on a GPU (CUDA; Metal on a Mac), with
//! `prompt_reuse=exact`, the default, on the tiny random checkpoint (`qwen::tiny::write_qwen4`),
//! plain and with its MTP layer: the session goes back to a checkpoint of a pass end (the
//! recurrent layers' states and the n-gram conv state as the device left them; the KV caches,
//! the indexer's keys and the n-gram contexts cut back, their device copies with them), and the
//! reply after it has the bits of the reply of a session that held nothing: the same request
//! again, another question after the same system prompt, a next turn (on its own session,
//! after another conversation, after a third turn), and next turns of conversations whose
//! first replies were decoded together (batched steps, which keep the states on a discrete
//! card). Skipped without a GPU unless OXINFER_REQUIRE_CUDA=1.
//!
//! With the MTP layer, as the engine runs it by default on Metal: its rounds verified on the
//! kernels that give a row the same bits at any length, whatever lengths the policy chooses.
//! A decoder keeps its draft policy from one reply to the next (the length it drafts, the times
//! and acceptances it measured), and fast verification (`fast_verify=1`) runs a round's tokens
//! on the device's batched kernels, which on Metal are not the one-token kernels in rounding: a
//! round without drafts is a one-token step, and on the GPUs of M1 to M3 and A14 to A17 a
//! matrix takes the fast matvec from some number of tokens on only
//! (`metal_decode::fv_m3_from`; the later GPUs, the paravirtual GPU of CI's macOS virtual
//! machines among them, take it from two tokens on, and `OXINFER_METAL_TUNE=m5` gives the same
//! kernels on an M3). There a session that drafted 3 tokens in its first round and one that
//! drafts 1 (the policy of the reply before) differ in rounding, with every state restored,
//! which is why an MTP layer's rounds are verified exactly unless asked otherwise on that
//! device (`spec_cost::fast_verify_for`). So the layer runs with the defaults (Metal), with
//! `fast_verify=0` (the same there, and CUDA's exact plans named), and on the fast kernels
//! with `mtp_fixed` (every round drafts the same). Conversations decoded together run plain
//! steps, which the fast verification of a conversation alone does not round as: that part
//! does not run on the fast kernels.
//!
//! On a Mac whose GPU is of the first generations the test runs a second time in a process of
//! its own with the kernels of the later ones (`OXINFER_METAL_TUNE=m5`), so that both classes'
//! kernel choices are held to it where the machine can run both.
//!
//! A discrete card that another process fills failed this test at any of its cases, plain
//! decoding's included: an engine whose decode plan the card has no room for decodes on the
//! host, and its reply was compared with one whose plan was built. Such a plan now waits up
//! to 30 s for room (`OXINFER_REQUIRE_PLAN_ROOM`, which `mod isolate` sets) and then fails
//! the test with "no room on the device for the decode plan (N MB free)": run it with the
//! card free.
//!
//! Its own test binary: it installs the process-wide GPU backend.

#![cfg(all(feature = "gpu", not(any(target_os = "ios", target_arch = "wasm32"))))]

mod isolate;

use oxinfer::batch::BatchOptions;
use oxinfer::engine::{Delta, Engine, EngineOptions, EnginePool, Message, Reply};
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

/// A prompt pass of fewer than 32 tokens (a short message after a reply, the end of a prompt
/// after a cut) runs on the device's prompt plan as a longer one does: at the start of a
/// session, after a long pass and after a short one, its hidden states are not the host's
/// bits (the device's kernels round otherwise) and are within rounding of them; a session
/// that went back to a checkpoint and one that held nothing compute the same bits.
fn short_passes_run_on_the_device(dir: &std::path::Path) {
    use oxinfer::qwen::QwenModel;
    let files = oxinfer::safetensors::ModelFiles::open(dir, true).unwrap();
    let cfg = oxinfer::config::QwenConfig::load(dir).unwrap();
    let m = QwenModel::load(cfg, &files, oxinfer::model::Quant::Bf16).unwrap();
    let toks = |n: usize, k: u32| -> Vec<u32> { (0..n as u32).map(|j| (j * 97 + 13 * k + 5) % 256).collect() };
    let bits = |v: &[f32]| -> Vec<u32> { v.iter().map(|x| x.to_bits()).collect() };
    for (head, n) in [(0usize, 2usize), (0, 5), (0, 31), (40, 3), (40, 20), (7, 29), (7, 31)] {
        let pass = toks(n, 3);
        let run = |device: bool| {
            oxinfer::gpu::set_decode((!device).then_some(false));
            let mut s = m.new_session();
            if head > 0 {
                m.prefill_hidden(&mut s, &toks(head, 1), &[]);
            }
            let hs = m.prefill_hidden(&mut s, &pass, &[]);
            // (What follows the pass reads the states it left.)
            let next = m.forward(&mut s, &[7]);
            oxinfer::gpu::set_decode(None);
            (hs, next)
        };
        let (dev, dev_next) = run(true);
        let (host, host_next) = run(false);
        assert_eq!(dev.len(), host.len());
        assert!(
            bits(&dev) != bits(&host),
            "a pass of {n} tokens after {head} has the host's bits: it did not run on the device"
        );
        let scale = host.iter().fold(0f32, |a, x| a.max(x.abs()));
        let diff = dev.iter().zip(&host).fold(0f32, |a, (x, y)| a.max((x - y).abs()));
        assert!(diff <= 2e-3 * scale, "a pass of {n} tokens after {head}: {diff} of {scale}");
        let scale = host_next.iter().fold(0f32, |a, x| a.max(x.abs()));
        let diff = dev_next.iter().zip(&host_next).fold(0f32, |a, (x, y)| a.max((x - y).abs()));
        assert!(
            diff <= 2e-3 * scale,
            "the step after a pass of {n} tokens after {head}: {diff} of {scale}"
        );
        // The same pass on a session that read other tokens after the head and went back.
        if head > 0 {
            let mut s = m.new_session();
            m.prefill_hidden(&mut s, &toks(head, 1), &[]);
            s.checkpoint(2);
            m.prefill_hidden(&mut s, &toks(9, 5), &[]);
            m.forward(&mut s, &[11]);
            s.cut_to(head).unwrap();
            let hs = m.prefill_hidden(&mut s, &pass, &[]);
            assert!(bits(&hs) == bits(&dev), "a pass of {n} tokens after going back to {head}");
            assert!(bits(&m.forward(&mut s, &[7])) == bits(&dev_next), "the step after it");
            // And on that session started over in its own buffers and device state
            // (`QwenModel::renew_session`, what `Engine::reset` does).
            m.forward(&mut s, &[9]);
            m.renew_session(&mut s);
            m.prefill_hidden(&mut s, &toks(head, 1), &[]);
            let hs = m.prefill_hidden(&mut s, &pass, &[]);
            assert!(
                bits(&hs) == bits(&dev),
                "a pass of {n} tokens after {head} on a session started over"
            );
            assert!(bits(&m.forward(&mut s, &[7])) == bits(&dev_next), "the step after it");
        }
    }
}

#[test]
fn a_qwen4_reply_does_not_depend_on_what_its_session_held() {
    let (kind, device) = match cfg!(target_os = "macos") {
        true => (oxinfer::platform::GpuKind::Metal, "metal"),
        false => (oxinfer::platform::GpuKind::Cuda, "cuda"),
    };
    let Ok(Some(_)) = oxinfer::gpu::init(&oxinfer::platform::detect(), oxinfer::platform::DevicePref::Gpu(kind)) else {
        assert!(std::env::var_os("OXINFER_REQUIRE_CUDA").is_none(), "no {device} device");
        eprintln!("no {device} device: skipped");
        return;
    };
    // The later GPUs' kernels too, where this one is of the first generations.
    let early = oxinfer::platform::detect()
        .gpus
        .iter()
        .any(|g| g.kind == oxinfer::platform::GpuKind::Metal && oxinfer::gpu::metal_early_gpu(&g.name));
    if cfg!(target_os = "macos") && early && std::env::var_os("OXINFER_METAL_TUNE").is_none() {
        let again = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "a_qwen4_reply_does_not_depend_on_what_its_session_held", "--nocapture"])
            .env("OXINFER_METAL_TUNE", "m5")
            .status()
            .unwrap();
        assert!(
            again.success(),
            "with the kernels of the later GPUs (OXINFER_METAL_TUNE=m5): {again}"
        );
    }
    let dir = oxinfer::testdir::path("gpu-qwen4-reuse");
    let _ = std::fs::remove_dir_all(&dir);
    oxinfer::qwen::tiny::write_qwen4(&dir, false).unwrap();
    short_passes_run_on_the_device(&dir);
    // (The tiny model's tokens are bytes: chunks of 48 end passes inside a message too, and
    // with chunks of 20 every pass is under the 32 tokens the host used to read itself.)
    let plain: &[(&str, &str)] = &[("mtp", "0")];
    let fixed: &[(&str, &str)] = &[("mtp", "1"), ("mtp_fixed", "1"), ("fast_verify", "1")];
    let exact: &[(&str, &str)] = &[("mtp", "1"), ("fast_verify", "0")];
    // (The defaults: on Metal the layer's rounds are verified exactly. Not run on CUDA, whose
    // multi-token steps are one-token steps in every case here.)
    let default: &[(&str, &str)] = &[("mtp", "1")];
    let lookup: &[(&str, &str)] = &[("mtp", "0"), ("lookup", "1")];
    let mut cases = vec![
        ("", plain, "48"),
        ("", plain, "1024"),
        (" with MTP in fixed rounds on the fast kernels", fixed, "48"),
        (" with MTP in fixed rounds on the fast kernels", fixed, "1024"),
        (" with MTP verified exactly", exact, "48"),
        (" with MTP verified exactly", exact, "1024"),
        ("", plain, "20"),
        (" with MTP in fixed rounds on the fast kernels", fixed, "20"),
        (" with MTP verified exactly", exact, "20"),
    ];
    if cfg!(target_os = "macos") {
        cases.extend([
            (" with MTP", default, "48"),
            (" with MTP", default, "1024"),
            (" with MTP", default, "20"),
        ]);
        // (Prompt lookup's own rounds, exact by default there too.)
        cases.push((" with prompt lookup", lookup, "48"));
    }
    for (with, keys, chunk) in cases {
        let name = &format!("Qwen4{with}, chunks of {chunk}");
        // (`min`: `prompt_cut_min`; None is the default, every cut.)
        let load_with = |min: Option<&str>| {
            let mut o = EngineOptions::default();
            o.set("device", device).unwrap();
            o.set("prefill_chunk", chunk).unwrap();
            o.set("prompt_cut_min", min.unwrap_or("")).unwrap();
            o.set("lookup", "0").unwrap();
            for (key, value) in keys {
                o.set(key, value).unwrap();
            }
            o.prompt_cache = None;
            let mut e = Engine::load(dir.to_str().unwrap(), &o).unwrap();
            e.config_mut().max_tokens = 12;
            e.config_mut().logprobs = Some(64);
            e
        };
        let load = || load_with(None);
        let system = "You answer briefly. ".repeat(3);
        let ask = |q: &str| vec![Message::system(system.clone()), Message::user(q)];
        let question = "Name a famous library, and say in a few words why it is famous, please.";
        let request = ask(question);
        let (alone, len) = {
            let mut e = load();
            let r = e.chat(&request, &mut quiet).unwrap();
            assert_eq!(r.stats.cached_tokens, 0);
            (steps(&r), r.stats.prompt_tokens)
        };
        // Restore over an active device slot. Both the n-gram and indexer states
        // must replace the ones used by the other conversation, including MTP's.
        if chunk == "48" {
            let mut a = load();
            a.chat(&request, &mut quiet).unwrap();
            let path = dir.join("state.oxsnap");
            a.save_session(&path).unwrap();
            let mut b = load();
            b.chat(&ask("Other libraries?"), &mut quiet).unwrap();
            b.load_session(&path).unwrap();
            let next = |e: &mut Engine| steps(&e.complete(" Another?", &mut quiet).unwrap());
            let want = next(&mut a);
            assert!(!want.is_empty() && next(&mut b) == want, "{name}: restored session");
            std::fs::remove_file(path).unwrap();
        }
        // Two sessions that held nothing agree: a difference below is then what a session
        // kept, not the device's own or the lengths of the rounds.
        assert!(
            steps(&load().chat(&request, &mut quiet).unwrap()) == alone,
            "{name}: two sessions that held nothing give other replies"
        );
        // (The device's kernels round otherwise than the CPU's: the engine ran on it.)
        oxinfer::gpu::set_decode(Some(false));
        let cpu = steps(&load().chat(&request, &mut quiet).unwrap());
        oxinfer::gpu::set_decode(None);
        assert!(cpu != alone, "{name}: the reply has the CPU steps' bits");
        let other = ask("What is the weather like in the north today?");
        let nearly = ask(&question.replace("please", "today"));
        // Under a `prompt_cut_min` of 128 tokens (a chunk at most) and under one past the
        // prompt (a chunk at most too): a short head is read with the question, a short prompt
        // whole, and what a session held does not change a reply, nor a next turn's.
        for min in ["128", "4096"] {
            let load = || load_with(Some(min));
            let mut e = load();
            let r1 = e.chat(&request, &mut quiet).unwrap();
            assert_eq!(r1.stats.cached_tokens, 0);
            let alone = steps(&r1);
            let mut o = load();
            o.chat(&other, &mut quiet).unwrap();
            let r = o.chat(&request, &mut quiet).unwrap();
            assert!(
                steps(&r) == alone,
                "{name}, cut minimum {min:?}: the reply after another question is not the one alone"
            );
            let r = o.chat(&request, &mut quiet).unwrap();
            assert!(
                steps(&r) == alone,
                "{name}, cut minimum {min:?}: the reply of the request sent again is not the one alone"
            );
            // (The tiny model's tokens are bytes: the prompt has more than 128 and is cut
            // before its last one; under a chunk's minimum it is read whole.)
            if chunk == "1024" {
                let kept = if min == "128" { len - 1 } else { 0 };
                assert_eq!(r.stats.cached_tokens, kept, "{name}, cut minimum {min}");
            }
            let mut convo = request.clone();
            for (mark, next) in [("!", "And another one, further south?"), ("?", "Thanks.")] {
                let last = e.chat(&convo, &mut quiet).unwrap();
                convo.push(Message::assistant(format!("{}{mark}", last.text)));
                convo.push(Message::user(next));
                let fresh = steps(&load().chat(&convo, &mut quiet).unwrap());
                let r = e.chat(&convo, &mut quiet).unwrap();
                assert!(
                    steps(&r) == fresh,
                    "{name}, cut minimum {min:?}: a next turn is not the one of a session that held nothing"
                );
            }
        }
        // The head the conversations share, as a request after another question keeps it.
        let shared = {
            let mut e = load();
            e.chat(&other, &mut quiet).unwrap();
            let r = e.chat(&request, &mut quiet).unwrap();
            assert!(steps(&r) == alone, "{name}: the reply after another question is not the one alone");
            r.stats.cached_tokens
        };
        assert!(shared > 8 && shared + 16 < len, "{name}: {shared} of {len}");
        let held: Vec<(&str, Vec<&[Message]>, usize)> = vec![
            ("the same request", vec![&request], len - 1),
            ("one that starts as it", vec![&nearly], shared),
            ("three requests", vec![&other, &request, &nearly], shared),
            ("the request twice", vec![&nearly, &request, &request], len - 1),
        ];
        for (what, before, kept) in &held {
            let mut e = load();
            for b in before {
                e.chat(b, &mut quiet).unwrap();
            }
            let r = e.chat(&request, &mut quiet).unwrap();
            // (At least that: a session also holds a checkpoint of the last pass end before a
            // prompt's last cut, and keeps up to it when the two prompts share it.)
            let got = r.stats.cached_tokens;
            assert!(got >= *kept && got < len, "{name}, after {what}: {got} for {kept}");
            assert!(steps(&r) == alone, "{name}: the reply after {what} is not the one alone");
        }
        // A next turn: on its conversation's session, on a session that held nothing, and on
        // one that served another conversation after the first turn.
        let mut e = load();
        let r1 = e.chat(&request, &mut quiet).unwrap();
        assert!(steps(&r1) == alone, "{name}");
        let mut convo = request.clone();
        convo.push(Message::assistant(format!("{}!", r1.text)));
        convo.push(Message::user("And another one, further south?"));
        let fresh = {
            let r = load().chat(&convo, &mut quiet).unwrap();
            assert_eq!(r.stats.cached_tokens, 0);
            steps(&r)
        };
        let r2 = e.chat(&convo, &mut quiet).unwrap();
        assert_eq!(
            r2.stats.cached_tokens,
            len - 1,
            "{name}: a next turn keeps the turn before's prompt"
        );
        assert!(
            steps(&r2) == fresh,
            "{name}: the next turn is not the one of a session that held nothing"
        );
        let mut third = convo.clone();
        third.push(Message::assistant(format!("{}?", r2.text)));
        third.push(Message::user("Thanks."));
        let fresh3 = steps(&load().chat(&third, &mut quiet).unwrap());
        let r3 = e.chat(&third, &mut quiet).unwrap();
        assert_eq!(
            r3.stats.cached_tokens,
            r2.stats.cached_tokens + r2.stats.prompt_tokens - 1,
            "{name}"
        );
        assert!(steps(&r3) == fresh3, "{name}: the third turn");
        let again = e.chat(&convo, &mut quiet).unwrap();
        assert!(again.stats.cached_tokens >= shared, "{name}: {}", again.stats.cached_tokens);
        assert!(steps(&again) == fresh, "{name}: the second turn after the third");
        let mut e = load();
        e.chat(&request, &mut quiet).unwrap();
        e.chat(&other, &mut quiet).unwrap();
        let r = e.chat(&convo, &mut quiet).unwrap();
        assert_eq!(r.stats.cached_tokens, shared, "{name}: after another conversation");
        assert!(steps(&r) == fresh, "{name}: the next turn after another conversation");

        // Conversations decoded together, then their next turns one by one on the sessions
        // that hold them: each reply is the one its conversation gets on an engine alone.
        // (Not against rounds verified on the fast kernels: together they are plain steps.)
        if std::ptr::eq(keys, fixed) {
            continue;
        }
        let first = |i: usize| {
            vec![
                Message::system(format!("Be brief, as in case {i}.")),
                Message::user(format!("Conversation number {i}, hello there.")),
            ]
        };
        let second = |i: usize, reply: &str| {
            let mut m = first(i);
            m.push(Message::assistant(reply));
            m.push(Message::user("And then what happened?"));
            m
        };
        const ROWS: usize = 4;
        let alone: Vec<_> = (0..ROWS)
            .map(|i| {
                let a = load().chat(&first(i), &mut quiet).unwrap();
                let b = load().chat(&second(i, &a.text), &mut quiet).unwrap();
                assert_eq!(b.stats.cached_tokens, 0);
                (a.text.clone(), steps(&a), steps(&b), a.stats.prompt_tokens)
            })
            .collect();
        let pool = EnginePool::new(load(), ROWS, BatchOptions::default());
        let every = std::time::Duration::from_millis(20);
        let start = std::sync::Barrier::new(ROWS);
        let got: Vec<_> = std::thread::scope(|s| {
            let hs: Vec<_> = (0..ROWS)
                .map(|i| {
                    let (pool, start, first) = (&pool, &start, &first);
                    s.spawn(move || {
                        let m = first(i);
                        start.wait();
                        let mut g = pool.acquire(&m, every, &mut || true).unwrap();
                        let r = g.chat(&m, &mut quiet).unwrap();
                        g.remember(&m);
                        steps(&r)
                    })
                })
                .collect();
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        for (i, (g, a)) in got.iter().zip(&alone).enumerate() {
            assert!(*g == a.1, "{name}: conversation {i} beside the others is not the one alone");
        }
        for (i, (text, _, want, len)) in alone.iter().enumerate() {
            let m = second(i, text);
            let mut g = pool.acquire(&m, every, &mut || true).unwrap();
            let r = g.chat(&m, &mut quiet).unwrap();
            g.remember(&m);
            assert_eq!(
                r.stats.cached_tokens,
                len - 1,
                "{name}: conversation {i}'s next turn keeps its prompt"
            );
            assert!(
                steps(&r) == *want,
                "{name}: conversation {i}'s next turn is not the one of a session that held nothing"
            );
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}
