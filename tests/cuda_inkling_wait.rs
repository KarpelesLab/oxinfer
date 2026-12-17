//! Inkling-2 requests of one pool on a CUDA device that are promised room a step of their reply
//! at a time (`inkling::claim_step`, `Inkling2Model::expect_device`, `DevEngine::await_room`): a
//! request whose session needs more room than the device has beside the running ones waits for
//! it between two passes, instead of leaving the device and going on on the CPU.
//!
//! A place is given for a prompt of 256 tokens and one step of reply, since the request's
//! messages are not tokens yet and most replies are short; before, it was given for the whole
//! reply the request may write (4096 tokens when it names none: 1 GB of a 16 GB card for
//! Inkling-2 Mini, four such requests at a time), and a prompt longer than the 256 tokens found
//! the card full when every place was promised and was read, and answered, on the CPU.
//!
//! - Four replies of more than 520 tokens on a card that holds their four sessions at 512
//!   rows and no more: each stops when its
//!   session cannot grow, the youngest of those waiting leave the card when no request runs any
//!   more, the oldest goes on, and every reply is the one of its conversation alone, each
//!   session on the device when its request ends.
//! - A prompt of 1000 tokens that comes while three requests hold their places: it has a place
//!   (256 tokens were counted), waits before reading its prompt, and reads it on the device
//!   once the others are done.
//!
//! `OXINFER_INKLING_SESS_BUDGET=7x` stands for the card's memory: seven times what a session
//! starts with (256 positions here, `OXINFER_INKLING_SESS_MIN`; four sessions of 512 rows and
//! not one of their next growths), and
//! `OXINFER_INKLING_ROOM_STEP=64` for the step. A tiny random checkpoint in the engine's
//! shapes. Skipped without an NVIDIA GPU.
//!
//! Its own test binary: it sets the process's environment and installs the GPU backend.

#![cfg(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32"))))]

use oxinfer::batch::BatchOptions;
use oxinfer::engine::{Delta, Engine, EngineOptions, EnginePool, Message};
use oxinfer::generate::Flow;
use oxinfer::inkling::{room_waits, tiny};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

fn quiet(_: &Delta) -> Flow {
    Flow::Continue
}

/// The tokens of a long reply: its session's caches grow twice on the way (512, 768 and 1024
/// rows; they start with 512 for the place's 256 + 64 tokens).
const REPLY: usize = 600;

#[test]
fn a_request_waits_for_room_instead_of_leaving_the_device() {
    let pref = oxinfer::platform::DevicePref::Gpu(oxinfer::platform::GpuKind::Cuda);
    let Ok(Some(_)) = oxinfer::gpu::init(&oxinfer::platform::detect(), pref) else {
        eprintln!("no CUDA device: skipped");
        return;
    };
    // SAFETY: the only test of this binary, before any other thread reads the environment.
    unsafe {
        std::env::set_var("OXINFER_INKLING_SESS_BUDGET", BUDGET);
        std::env::set_var("OXINFER_INKLING_SESS_MIN", "256");
        std::env::set_var("OXINFER_INKLING_ROOM_STEP", "64");
    }
    let dir = std::env::temp_dir().join(format!("oxinfer-cuda-ink-wait-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    tiny::write_tiny_metal_wide(&dir, 6).unwrap();
    let mut o = EngineOptions::default();
    o.set("device", "cuda").unwrap();
    o.set("prompt_cache", "none").unwrap();
    let load = |max: usize| {
        let mut e = Engine::load(dir.to_str().unwrap(), &o).unwrap();
        e.config_mut().max_tokens = max;
        e
    };
    let first = |i: usize| {
        vec![
            Message::system(format!("Be brief, as in case {i}.")),
            Message::user(format!("Conversation number {i}, hello there.")),
        ]
    };
    // (One token a byte: a prompt of a thousand tokens.)
    let long = || {
        vec![
            Message::system("Be brief, as in the long case."),
            Message::user("All work and no play makes Jack a dull boy. ".repeat(22)),
        ]
    };
    // Each alone, on an engine of its own (one at a time: one session on the device). (Noise
    // for weights: a reply may end on a stop token early. Four conversations whose replies
    // are long enough to grow their sessions' caches are kept.)
    let mut picks: Vec<(usize, Vec<u32>)> = Vec::new();
    for i in 0..24 {
        let mut e = load(REPLY);
        let a = e.chat(&first(i), &mut quiet).unwrap();
        assert!(e.on_device(), "an engine alone runs on the device");
        if a.tokens.len() > 520 {
            picks.push((i, a.tokens));
        }
        if picks.len() == 4 {
            break;
        }
    }
    assert_eq!(picks.len(), 4, "too few of the conversations have long replies");
    let (ids, alone): (Vec<usize>, Vec<Vec<u32>>) = picks.into_iter().unzip();
    let first = |i: usize| first(ids[i]);
    let long_alone = {
        let mut e = load(12);
        let a = e.chat(&long(), &mut quiet).unwrap();
        assert!(e.on_device());
        assert!(a.stats.prompt_tokens > 900, "{} prompt tokens", a.stats.prompt_tokens);
        a.tokens
    };

    let pool = EnginePool::new(load(REPLY), 4, BatchOptions::default());
    let every = Duration::from_millis(20);
    // (A place that never comes fails the test instead of holding it: 60 s.)
    let patient = || {
        let mut polls = 0;
        move || {
            polls += 1;
            polls < 3000
        }
    };
    // Four long replies at once: they have their places together (a step of 64 tokens each),
    // the card does not hold the four at their full length, and none finishes on the CPU.
    let (w0, m0) = room_waits();
    std::thread::scope(|s| {
        let hs: Vec<_> = (0..4)
            .map(|i| {
                let (pool, first, alone) = (&pool, &first, &alone);
                s.spawn(move || {
                    let mut g = pool.acquire(&first(i), every, &mut patient()).unwrap();
                    assert!(g.on_device(), "request {i} has its place");
                    let a = g.chat(&first(i), &mut quiet).unwrap();
                    assert!(g.on_device(), "request {i} ended on the device");
                    assert!(a.tokens == alone[i], "reply {i} is not the one of its conversation alone");
                    g.remember(&first(i));
                })
            })
            .collect();
        for h in hs {
            h.join().unwrap();
        }
    });
    let (w1, m1) = room_waits();
    assert!(w1 > w0, "no request waited for room: the card held four long replies");
    assert!(m1 > m0, "no waiting session left the card for an older one");
    assert_eq!(pool.busy(), 0);

    drop(pool);

    // Three requests hold their places on a pool of fresh sessions (running, each promised
    // its step), and a request with a prompt of a thousand tokens comes: it has a place,
    // since 256 tokens were counted for a prompt not read yet, and waits before its first
    // pass for the room its prompt needs.
    let pool = EnginePool::new(load(REPLY), 4, BatchOptions::default());
    let held: Vec<_> = (0..3)
        .map(|i| {
            let g = pool.acquire(&first(i), every, &mut patient()).unwrap();
            assert!(g.on_device());
            g
        })
        .collect();
    let (done, deltas) = (AtomicBool::new(false), AtomicUsize::new(0));
    std::thread::scope(|s| {
        let h = s.spawn(|| {
            let mut g = pool.acquire(&long(), every, &mut patient()).unwrap();
            assert!(g.on_device(), "the long prompt's request has a place");
            g.config_mut().max_tokens = 12;
            let a = g
                .chat(&long(), &mut |_: &Delta| {
                    deltas.fetch_add(1, Ordering::SeqCst);
                    Flow::Continue
                })
                .unwrap();
            done.store(true, Ordering::SeqCst);
            assert!(g.on_device(), "the long prompt was read off the device");
            g.config_mut().max_tokens = REPLY;
            a.tokens
        });
        // It waits: nothing of its prompt is read while the three hold their places.
        let t0 = Instant::now();
        while room_waits().0 == w1 && t0.elapsed() < Duration::from_secs(20) {
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(room_waits().0 > w1, "the long prompt did not wait for room");
        std::thread::sleep(Duration::from_millis(300));
        assert!(!done.load(Ordering::SeqCst), "the long prompt was answered beside the promises");
        assert_eq!(deltas.load(Ordering::SeqCst), 0, "the long prompt was read beside the promises");
        // The three are done: it goes on, on the device.
        drop(held);
        assert!(h.join().unwrap() == long_alone, "the long prompt's reply is not the one alone");
    });
    assert_eq!(pool.busy(), 0);
    let _ = std::fs::remove_dir_all(&dir);
}

/// The card's memory for sessions, in sessions as they start (see the module docs).
const BUDGET: &str = "7x";
