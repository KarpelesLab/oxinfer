//! Inkling-2 requests of one pool on a CUDA device whose sessions grow with their
//! conversations (`EnginePool::acquire_for`, `Engine::claim_device_for`): a request takes a
//! place where the device holds its session to the end of the reply it may write, beside what
//! the running requests' sessions were promised.
//!
//! Sessions start with a quarter of a gigabyte on a 16 GB card and grow; places given by what
//! was free when a request came let eight replies of 1500 tokens start together and outgrow
//! the card together, and the ones that found no memory finished on the CPU, every step
//! batched with one of them at its pace (9 tok/s each instead of 25).
//!
//! - A request that may write a long reply is promised the room for it; a second such request
//!   waits while the first runs, where a request for a short reply gets its place beside it.
//! - When the first is done, what it was promised and did not take is free again: the one
//!   that waited has its place.
//! - Every reply is the one of the conversation alone, on the device.
//!
//! `OXINFER_INKLING_SESS_BUDGET=8x` stands for the card's memory: eight times what a session
//! starts with (256 positions here, `OXINFER_INKLING_SESS_MIN`). A tiny random checkpoint in
//! the engine's shapes. Skipped without an NVIDIA GPU.
//!
//! Its own test binary: it sets the process's environment and installs the GPU backend.

#![cfg(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32"))))]

use oxinfer::batch::BatchOptions;
use oxinfer::engine::{Delta, Engine, EngineOptions, EnginePool, Message};
use oxinfer::generate::Flow;
use oxinfer::inkling::tiny;

fn quiet(_: &Delta) -> Flow {
    Flow::Continue
}

/// The reply a request may write: long (the room of 2000 tokens: its session's full layers at
/// 3072 rows where they start with 256), and short (16: 512 rows).
const LONG: usize = 2000;
const SHORT: usize = 16;

#[test]
fn a_request_takes_a_place_it_can_finish_its_reply_in() {
    let pref = oxinfer::platform::DevicePref::Gpu(oxinfer::platform::GpuKind::Cuda);
    let Ok(Some(_)) = oxinfer::gpu::init(&oxinfer::platform::detect(), pref) else {
        eprintln!("no CUDA device: skipped");
        return;
    };
    // SAFETY: the only test of this binary, before any other thread reads the environment.
    unsafe {
        std::env::set_var("OXINFER_INKLING_SESS_BUDGET", BUDGET);
        std::env::set_var("OXINFER_INKLING_SESS_MIN", "256");
        // (The whole reply promised when the request comes: with the default step a request
        // is promised 512 tokens at a time and waits between two tokens,
        // `tests/cuda_inkling_wait.rs`.)
        std::env::set_var("OXINFER_INKLING_ROOM_STEP", "1000000");
    }
    let dir = oxinfer::testdir::path("cuda-ink-room");
    let _ = std::fs::remove_dir_all(&dir);
    tiny::write_tiny_metal_wide(&dir, 6).unwrap();
    let mut o = EngineOptions::default();
    o.set("device", "cuda").unwrap();
    let load = || {
        let mut e = Engine::load(dir.to_str().unwrap(), &o).unwrap();
        e.config_mut().max_tokens = 12;
        e
    };
    let first = |i: usize| {
        vec![
            Message::system(format!("Be brief, as in case {i}.")),
            Message::user(format!("Conversation number {i}, hello there.")),
        ]
    };
    // Each alone, on an engine of its own (one at a time: one session on the device).
    let alone: Vec<Vec<u32>> = (0..4)
        .map(|i| {
            let mut e = load();
            let a = e.chat(&first(i), &mut quiet).unwrap();
            assert!(e.on_device(), "an engine alone runs on the device");
            a.tokens
        })
        .collect();

    let pool = EnginePool::new(load(), 4, BatchOptions::default());
    let every = std::time::Duration::from_millis(20);
    let refused = |messages: &[Message], room: usize| {
        let mut polls = 0;
        pool.acquire_for(messages, None, Some(room), every, &mut || {
            polls += 1;
            polls < 3
        })
        .is_none()
    };
    // A long reply's room is promised to the first request.
    let mut a = pool.acquire_for(&first(0), None, Some(LONG), every, &mut || true).unwrap();
    assert!(a.on_device(), "a request alone has its place");
    // A second long reply does not fit beside that promise: it waits, though the first
    // session's buffers are still as small as they started.
    assert!(refused(&first(1), LONG), "a second long reply took the room promised to the first");
    // A short one does, and runs on the device beside it.
    {
        let mut c = pool.acquire_for(&first(2), None, Some(SHORT), every, &mut || true).unwrap();
        assert!(c.on_device(), "a short reply has room beside a long one's promise");
        assert_eq!(c.chat(&first(2), &mut quiet).unwrap().tokens, alone[2], "the short reply");
        assert!(c.on_device(), "the short reply ran on the device");
        c.remember(&first(2));
        // (With the two running, the long one still waits.)
        assert!(refused(&first(1), LONG), "a second long reply took the room promised to the first");
    }
    assert_eq!(a.chat(&first(0), &mut quiet).unwrap().tokens, alone[0], "the first long reply");
    assert!(a.on_device(), "the first long reply ran on the device");
    a.remember(&first(0));
    // (Its reply is written, its request not done: the promise holds.)
    assert!(refused(&first(1), LONG), "a second long reply took the room promised to the first");
    drop(a);
    // Done: what it was promised and did not take is free, and the one that waited has it.
    {
        let mut b = pool.acquire_for(&first(1), None, Some(LONG), every, &mut || true).unwrap();
        assert!(b.on_device(), "the long reply that waited has its place");
        assert_eq!(b.chat(&first(1), &mut quiet).unwrap().tokens, alone[1], "the second long reply");
        assert!(b.on_device());
        b.remember(&first(1));
        // The first conversation's next turn, long again: it is on the device already and
        // asks all the same, and waits while the other long reply holds its promise.
        assert!(refused(&first(0), LONG), "a session on the device took room promised to another");
    }
    // A request without a figure takes the default's room (4096 tokens), which this card does
    // not have beside anything promised, and has alone: a request alone is never held back.
    let mut d = pool.acquire(&first(3), every, &mut || true).unwrap();
    assert_eq!(d.chat(&first(3), &mut quiet).unwrap().tokens, alone[3], "the request alone");
    drop(d);
    assert_eq!(pool.busy(), 0);
    let _ = std::fs::remove_dir_all(&dir);
}

/// The card's memory for sessions, in sessions as they start (see the module docs).
const BUDGET: &str = "8x";
