//! Requests that come together on a CUDA device against the same requests alone: each reply
//! must be the reply its request gets alone on the same server, bit for bit (the tokens and
//! the logits behind their log-probabilities), with what a burst shares:
//!
//! - the prompts' last tokens as rows of one batched step (`generate::prompt_row`), each
//!   with the logits of the head a prompt's own pass ends with (`batch::prompt_head`): the
//!   head inside a step is another on the device, whose last bits differ (Qwen3.8-27B on a
//!   DGX Spark: 1 of 24 requests began "Tacking" as a row where it began "The" alone).
//!   So the reply is also the one an engine of its own gives (the command line's, and what
//!   a decoder with a drafter starts from);
//! - what the prompts start with read once and restored by the others (`prompt_share`),
//!   on sessions whose caches have copies on the device (not Inkling-2's, which live on the
//!   device and have no snapshot there: its requests share the rows only).
//!
//! The tiny random Qwen3.5 and Qwen4 (recurrent states on the device), the tiny
//! Gemma and the tiny Inkling-2 (whose prompts keep a pass of their own for the last token
//! on a device: its rows give no hidden states). Skipped without an NVIDIA GPU.
//!
//! Its own test binary: it installs the process-wide GPU backend.

#![cfg(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32"))))]

mod isolate;

use oxinfer::batch::BatchOptions;
use oxinfer::engine::{Delta, Engine, EngineOptions, EnginePool, Message, Reply};
use oxinfer::generate::Flow;

fn quiet(_: &Delta) -> Flow {
    Flow::Continue
}

/// A reply's tokens with the bits of the log-probabilities shown at each.
fn steps(r: &Reply) -> Vec<(u32, Vec<(u32, u32)>)> {
    r.tokens
        .iter()
        .zip(&r.logprobs)
        .map(|(&t, l)| (t, l.top.iter().map(|&(k, p)| (k, p.to_bits())).collect()))
        .collect()
}

fn burst_matches_alone(name: &str, dir: &std::path::Path, share: u64, copies: bool) {
    let load = || {
        let mut o = EngineOptions::default();
        o.set("device", "cuda").unwrap();
        o.set("prompt_cache", "none").unwrap();
        o.set("lookup", "0").unwrap();
        let mut engine = Engine::load(dir.to_str().unwrap(), &o).unwrap();
        engine.config_mut().max_tokens = 8;
        engine.config_mut().logprobs = Some(64);
        engine
    };
    let pool = |n: usize| {
        let engine = load();
        let mut batch = BatchOptions::default();
        batch.prompt_share = share;
        EnginePool::new(engine, n, batch)
    };
    // (Short prompts, under 256 of the tiny tokenizer's tokens: they are read before the
    // replies' steps, so that the steps have several rows.)
    let system = "You answer briefly and in plain words. ".repeat(4);
    let users = [
        "Name a famous library.",
        "Name a famous library.",
        "Which river runs through Paris?",
        "What is a prime number? Say it in a few words.",
        "Name a tree.",
        "Count to three.",
    ];
    let mut requests: Vec<Vec<Message>> = users
        .iter()
        .map(|u| vec![Message::system(system.clone()), Message::user(*u)])
        .collect();
    // (And prompts that share nothing: their last tokens are rows all the same.)
    requests.push(vec![Message::user("Tell me about the tides, in one line.")]);
    requests.push(vec![Message::user("How does bread rise?")]);
    // Each alone on a server: one after the other, each in a session that held nothing.
    let alone: Vec<_> = {
        let p = pool(requests.len());
        requests
            .iter()
            .enumerate()
            .map(|(i, r)| steps(&p.slot(i).chat(r, &mut quiet).unwrap()))
            .collect()
    };
    // And on an engine of its own (the command line's): there the prompt's last token is a
    // pass of the prompt, whose head a server's step for that token takes
    // (`batch::prompt_head`).
    for (i, r) in requests.iter().enumerate().take(3) {
        assert!(
            steps(&load().chat(r, &mut quiet).unwrap()) == alone[i],
            "{name}: request {i}'s reply alone on a server is not its reply on an engine of its own"
        );
    }
    let p = pool(requests.len());
    // (The model's turn is held until every request waits: the first one to read then knows
    // the others.)
    let held = oxinfer::batch::enter(p.group());
    let got: Vec<_> = std::thread::scope(|sc| {
        let hs: Vec<_> = requests
            .iter()
            .enumerate()
            .map(|(i, r)| {
                let p = &p;
                sc.spawn(move || {
                    let mut s = p.slot(i);
                    let r = s.chat(r, &mut quiet).unwrap();
                    (steps(&r), r.stats.restored_tokens, r.stats.host.clone())
                })
            })
            .collect();
        let t0 = std::time::Instant::now();
        while p.group().members() < requests.len() + 1 && t0.elapsed().as_secs() < 60 {
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        if share > 0 {
            while p.group().share().waiting() < requests.len() && t0.elapsed().as_secs() < 60 {
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
        }
        // The steps wait until every request's first row does: the first step then has
        // them all, whatever the machine's timing. (Left to run, a tiny model's reply of
        // 8 tokens can be over before the next prompt is read: on an M3 Ultra, 1 ms
        // inside the 23 ms the replies have after a prompt of 483 tokens, `decode_share`,
        // and no step had two rows.)
        let steps = p.group().hold_steps();
        drop(held);
        while p.group().rows_waiting() < requests.len() && t0.elapsed().as_secs() < 60 {
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        assert_eq!(p.group().rows_waiting(), requests.len(), "the requests' first rows");
        drop(steps);
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    // (Inkling-2's sessions live on the device themselves: a request left to the host says so.)
    assert!(
        !copies || oxinfer::cuda::kv_copies_bytes() > 0,
        "{name}: no session has a copy of its caches on the device"
    );
    for (i, (g, a)) in got.iter().zip(&alone).enumerate() {
        assert_eq!(g.2, None, "{name}: request {i} ran on the host");
        assert!(
            g.0 == *a,
            "{name}, share {share}: request {i}'s reply in a burst is not its reply alone\n alone {:?}\n burst {:?}",
            a.iter().map(|s| s.0).collect::<Vec<_>>(),
            g.0.iter().map(|s| s.0).collect::<Vec<_>>()
        );
    }
    let (kept, restored) = p.group().share().counts();
    let lent = got.iter().filter(|g| g.1 > 0).count();
    if share > 0 {
        // The system prompt once, the whole prompt of the two requests that are the same,
        // and what the template puts before the two prompts without one.
        assert_eq!((kept, restored, lent), (3, 6, 6), "{name}: what the requests read once");
    } else {
        assert_eq!((kept, restored, lent), (0, 0, 0), "{name}");
    }
    assert_eq!(
        p.group().share().bytes(),
        0,
        "{name}: a state outlived the requests that wait for it"
    );
    let st = p.group().stats();
    assert_eq!(
        st.widest,
        requests.len() as u64,
        "{name}: the first step has every request's row: {st:?}"
    );
}

#[test]
fn a_burst_on_the_device_matches_alone() {
    let pref = oxinfer::platform::DevicePref::Gpu(oxinfer::platform::GpuKind::Cuda);
    let Ok(Some(_)) = oxinfer::gpu::init(&oxinfer::platform::detect(), pref) else {
        eprintln!("no CUDA device: skipped");
        return;
    };
    let dir = std::env::temp_dir().join(format!("oxinfer-cuda-prompt-burst-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let q = dir.join("qwen");
    oxinfer::qwen::tiny::write(&q, false, false).unwrap();
    burst_matches_alone("qwen3.5", &q, 1 << 30, true);
    burst_matches_alone("qwen3.5", &q, 0, true);
    let q4 = dir.join("qwen4");
    oxinfer::qwen::tiny::write_qwen4(&q4, false).unwrap();
    burst_matches_alone("qwen4", &q4, 1 << 30, true);
    let g = dir.join("gemma");
    oxinfer::cellgemma::tiny::write_tiny_sharp(&g, 3).unwrap();
    burst_matches_alone("gemma", &g, 0, true);
    let ink = dir.join("inkling");
    oxinfer::inkling::tiny::write_tiny_metal_wide(&ink, 6).unwrap();
    // (Its sessions on a device have no snapshot, so nothing is shared: the rows only.)
    burst_matches_alone("inkling-2", &ink, 0, false);
    let _ = std::fs::remove_dir_all(&dir);
}
