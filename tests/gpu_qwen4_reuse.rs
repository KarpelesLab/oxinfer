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
    let dir = std::env::temp_dir().join(format!("oxinfer-gpu-qwen4-reuse-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    oxinfer::qwen::tiny::write_qwen4(&dir, false).unwrap();
    // (The tiny model's tokens are bytes: the prompts' passes are long enough for the device's
    // prompt plan, 32 tokens; chunks of 48 end passes inside a message too.)
    for (mtp, chunk) in [(false, "48"), (false, "1024"), (true, "48"), (true, "1024")] {
        let name = &format!("Qwen4{}, chunks of {chunk}", if mtp { " with MTP" } else { "" });
        let load = || {
            let mut o = EngineOptions::default();
            o.set("device", device).unwrap();
            o.set("prefill_chunk", chunk).unwrap();
            o.set("lookup", "0").unwrap();
            o.set("mtp", if mtp { "1" } else { "0" }).unwrap();
            o.prompt_cache = None;
            let mut e = Engine::load(dir.to_str().unwrap(), &o).unwrap();
            e.config_mut().max_tokens = 12;
            e.config_mut().logprobs = Some(64);
            e
        };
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
        // (The device's kernels round otherwise than the CPU's: the engine ran on it.)
        oxinfer::gpu::set_decode(Some(false));
        let cpu = steps(&load().chat(&request, &mut quiet).unwrap());
        oxinfer::gpu::set_decode(None);
        assert!(cpu != alone, "{name}: the reply has the CPU steps' bits");
        let other = ask("What is the weather like in the north today?");
        let nearly = ask(&question.replace("please", "today"));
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
