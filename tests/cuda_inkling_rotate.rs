//! Inkling-2 on a CUDA card with fewer places than requests, the places taken in turns
//! (`inkling::set_place_rotate`, a server's `place_rotate`).
//!
//! A place is held to the end of its reply by default: with two places and three long
//! replies, the third request's first token comes when one of the first two has ended. With
//! turns of N tokens a reply that has had its place for N tokens while a request waits
//! gives it up between two passes (its session goes to the host), and waits in the line for
//! its next turn:
//!
//! - the third request's first token comes while the first two replies are still being
//!   written;
//! - every reply is the one its conversation gets alone, and none runs on the CPU: a
//!   request whose session left the card waits until it is back.
//!
//! `OXINFER_INKLING_SESS_BUDGET` stands for the card's memory (in sessions as they start).
//! The tiny random Inkling-2. Skipped without an NVIDIA GPU.
//!
//! Its own test binary: it sets the process's environment and installs the GPU backend.

#![cfg(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32"))))]

mod isolate;

use oxinfer::batch::BatchOptions;
use oxinfer::engine::{Delta, Engine, EngineOptions, EnginePool, Message};
use oxinfer::generate::Flow;
use oxinfer::inkling::{place_yields, set_place_rotate, tiny};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

fn quiet(_: &Delta) -> Flow {
    Flow::Continue
}

/// The tokens of a long reply.
const REPLY: usize = 600;
/// A turn at a place, in tokens.
const TURN: usize = 48;

#[test]
fn places_are_taken_in_turns() {
    let pref = oxinfer::platform::DevicePref::Gpu(oxinfer::platform::GpuKind::Cuda);
    let Ok(Some(_)) = oxinfer::gpu::init(&oxinfer::platform::detect(), pref) else {
        eprintln!("no CUDA device: skipped");
        return;
    };
    // SAFETY: the only test of this binary, before any other thread reads the environment.
    unsafe {
        std::env::set_var("OXINFER_INKLING_SESS_BUDGET", BUDGET);
        std::env::set_var("OXINFER_INKLING_SESS_MIN", "256");
        // (The whole reply promised when the request comes: a place is one a reply ends in.)
        std::env::set_var("OXINFER_INKLING_ROOM_STEP", "1000000");
    }
    let dir = std::env::temp_dir().join(format!("oxinfer-cuda-ink-rotate-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    tiny::write_tiny_metal_wide(&dir, 6).unwrap();
    let mut o = EngineOptions::default();
    o.set("device", "cuda").unwrap();
    o.set("prompt_cache", "none").unwrap();
    let load = || {
        let mut e = Engine::load(dir.to_str().unwrap(), &o).unwrap();
        e.config_mut().max_tokens = REPLY;
        e
    };
    let first = |i: usize| {
        vec![
            Message::system(format!("Be brief, as in case {i}.")),
            Message::user(format!("Conversation number {i}, hello there.")),
        ]
    };
    // Each alone, on an engine of its own. (Noise for weights: a reply may end on a stop
    // token early. Three conversations with long replies are kept.)
    let mut picks: Vec<(usize, Vec<u32>)> = Vec::new();
    for i in 0..24 {
        let mut e = load();
        let a = e.chat(&first(i), &mut quiet).unwrap();
        assert!(e.on_device(), "an engine alone runs on the device");
        if a.tokens.len() > 520 {
            picks.push((i, a.tokens));
        }
        if picks.len() == 3 {
            break;
        }
    }
    assert_eq!(picks.len(), 3, "too few of the conversations have long replies");
    let (ids, alone): (Vec<usize>, Vec<Vec<u32>>) = picks.into_iter().unzip();
    let first = |i: usize| first(ids[i]);
    let every = Duration::from_millis(20);
    // (A place that never comes fails the test instead of holding it: 60 s.)
    let patient = || {
        let mut polls = 0;
        move || {
            polls += 1;
            polls < 3000
        }
    };

    // Three long replies on a card of two places: how many replies had ended when each
    // request's first token came.
    let run = |turn: usize| -> Vec<usize> {
        set_place_rotate(turn);
        let pool = EnginePool::new(load(), 3, BatchOptions::default());
        // (The card holds two such requests, not three.)
        {
            let held: Vec<_> = (0..2)
                .map(|i| {
                    let g = pool.acquire_for(&first(i), None, Some(REPLY), every, &mut patient()).unwrap();
                    assert!(g.on_device(), "request {i} has its place");
                    g
                })
                .collect();
            let mut polls = 0;
            let third = pool.acquire_for(&first(2), None, Some(REPLY), every, &mut || {
                polls += 1;
                polls < 3
            });
            assert!(third.is_none(), "the card holds three long replies: no request waits for a place");
            drop(held);
        }
        let ended = AtomicUsize::new(0);
        let started = AtomicUsize::new(0);
        let at_first: Vec<usize> = std::thread::scope(|s| {
            let hs: Vec<_> = (0..3)
                .map(|i| {
                    let (pool, first, alone, ended, started) = (&pool, &first, &alone, &ended, &started);
                    s.spawn(move || {
                        // (The third comes when the first two have their places.)
                        let t0 = std::time::Instant::now();
                        while i == 2 && started.load(Ordering::SeqCst) < 2 && t0.elapsed() < Duration::from_secs(30) {
                            std::thread::sleep(Duration::from_millis(1));
                        }
                        let mut g = pool.acquire_for(&first(i), None, Some(REPLY), every, &mut patient()).unwrap();
                        assert!(g.on_device(), "request {i} has its place");
                        started.fetch_add(1, Ordering::SeqCst);
                        // (The first two stop at their first token until both have their
                        // places and the third has asked for one.)
                        let mut at = None;
                        let a = g
                            .chat(&first(i), &mut |_: &Delta| {
                                if at.is_none() {
                                    at = Some(ended.load(Ordering::SeqCst));
                                    let t0 = std::time::Instant::now();
                                    while i < 2 && started.load(Ordering::SeqCst) < 2 && t0.elapsed() < Duration::from_secs(30) {
                                        std::thread::sleep(Duration::from_millis(1));
                                    }
                                    if i < 2 {
                                        std::thread::sleep(Duration::from_millis(200));
                                    }
                                }
                                Flow::Continue
                            })
                            .unwrap();
                        ended.fetch_add(1, Ordering::SeqCst);
                        assert!(g.on_device(), "request {i} ended off the device (turns of {turn})");
                        assert!(
                            a.tokens == alone[i],
                            "reply {i} is not the one of its conversation alone (turns of {turn})"
                        );
                        g.remember(&first(i));
                        at.unwrap()
                    })
                })
                .collect();
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        assert_eq!(pool.busy(), 0);
        at_first
    };

    // Places held to the end of a reply: the third request's first token comes after a reply
    // has ended, and no reply gives its place.
    let y0 = place_yields();
    let held = run(0);
    assert_eq!(place_yields(), y0, "a reply gave its place without turns");
    assert!(held[2] >= 1, "the third request did not wait for a reply to end: {held:?}");
    // In turns: it comes while both are still being written, and replies gave their places.
    let turns = run(TURN);
    assert!(place_yields() > y0, "no reply gave its place");
    assert_eq!(
        turns[2], 0,
        "the third request's first token came after a reply had ended, with turns of {TURN} tokens: {turns:?}"
    );
    set_place_rotate(0);
    let _ = std::fs::remove_dir_all(&dir);
}

/// The card's memory for sessions, in sessions as they start: two requests' replies.
const BUDGET: &str = "9x";
