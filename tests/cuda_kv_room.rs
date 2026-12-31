//! Sessions of one pool on a CUDA device that has no memory for every session's copy of its
//! KV caches (Qwen, Gemma: the caches are the host's, the device holds a copy a session's
//! steps read; `gpu::decode::Slot::release_kv`, `gpu::decode::add_room_hook`,
//! `CudaPlan::await_kv_room`).
//!
//! The same holds on a discrete card and on a unified-memory device (a DGX Spark): there the
//! copy is an allocation of its own too (`cuMemAlloc` takes system memory, so a conversation
//! is held twice), and what is short is the system's memory. (Until December 2026 the room
//! rule left unified memory out: a step whose copy found no memory ran on the CPU with idle
//! sessions holding theirs, and this test failed there at its first count, 0 copies freed.)
//!
//! A step whose session's copy found no memory ran on the CPU, and so did every step after it
//! while idle sessions kept their copies: 8 requests with prompts of 15k tokens on Qwen3.5-4B
//! on a 16 GB card, three of them read their prompts at 64 tok/s and answered at 15 tok/s.
//!
//! - A request whose session's copy does not fit has an idle session's copy freed (the least
//!   recently used; its conversation is the host's and comes back to the device at its next
//!   turn), and runs on the device.
//! - With every copy held by a running request, the next one waits for one of them instead
//!   of running on the CPU.
//! - Every reply is the one of its conversation alone.
//!
//! `OXINFER_CUDA_KV_BUDGET=2x` stands for the device's memory: two sessions' copies. The tiny
//! random Qwen3.5. Skipped without an NVIDIA GPU, and only then: a CUDA device whose sessions
//! hold no copy fails the test.
//!
//! Its own test binary: it sets the process's environment and installs the GPU backend.

#![cfg(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32"))))]

mod kv_room;

use oxinfer::batch::BatchOptions;
use oxinfer::cuda::{kv_copies_bytes, kv_room_counts};
use oxinfer::engine::{Delta, Engine, EngineOptions, EnginePool, Message};
use oxinfer::generate::Flow;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

fn quiet(_: &Delta) -> Flow {
    Flow::Continue
}

#[test]
fn sessions_share_the_memory_a_card_has_for_kv_copies() {
    let pref = oxinfer::platform::DevicePref::Gpu(oxinfer::platform::GpuKind::Cuda);
    let Ok(Some(_)) = oxinfer::gpu::init(&oxinfer::platform::detect(), pref) else {
        eprintln!("no CUDA device: skipped");
        return;
    };
    // SAFETY: the only test of this binary, before any other thread reads the environment.
    unsafe { std::env::set_var("OXINFER_CUDA_KV_BUDGET", "2x") };
    let dir = std::env::temp_dir().join(format!("oxinfer-cuda-kv-room-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    oxinfer::qwen::tiny::write(&dir, false, false).unwrap();
    let mut o = EngineOptions::default();
    o.set("device", "cuda").unwrap();
    o.set("prompt_cache", "none").unwrap();
    o.set("lookup", "0").unwrap();
    let load = || {
        let mut e = Engine::load(dir.to_str().unwrap(), &o).unwrap();
        e.config_mut().max_tokens = 24;
        e
    };
    let first = |i: usize| {
        vec![
            Message::system(format!("Be brief, as in case {i}.")),
            Message::user(format!("Conversation number {i}, hello there.")),
        ]
    };
    let second = |i: usize, reply: &str| {
        let mut m = first(i);
        m.push(Message::assistant(reply));
        m.push(Message::user("And then?"));
        m
    };
    // Each conversation alone, two turns, on an engine of its own (one at a time).
    let alone: Vec<(String, Vec<u32>, Vec<u32>)> = (0..3)
        .map(|i| {
            let mut e = load();
            let a = e.chat(&first(i), &mut quiet).unwrap();
            let b = e.chat(&second(i, &a.text), &mut quiet).unwrap();
            (a.text, a.tokens, b.tokens)
        })
        .collect();
    let one = kv_copies_bytes();
    if one != 0 {
        // (The engines are gone: so are their copies.)
        panic!("{one} bytes of KV copies are held by no session");
    }
    if kv_room_counts() != (0, 0) {
        panic!("a session alone made room: {:?}", kv_room_counts());
    }

    let pool = EnginePool::new(load(), 3, BatchOptions::default());
    let every = Duration::from_millis(20);
    let patient = || {
        let mut polls = 0;
        move || {
            polls += 1;
            polls < 3000
        }
    };
    // Two conversations, one after the other: their sessions are idle and hold their copies,
    // which is all the card has.
    for (i, a) in alone.iter().enumerate().take(2) {
        let mut g = pool.acquire(&first(i), every, &mut patient()).unwrap();
        assert!(g.chat(&first(i), &mut quiet).unwrap().tokens == a.1, "reply {i}");
        g.remember(&first(i));
    }
    let two = kv_copies_bytes();
    assert!(two > 0, "two idle sessions hold no KV copy on the device (no decode plan?)");
    // A third: the least recently used idle session's copy is freed for it, and it runs on
    // the device (it has a copy when it is done).
    {
        let mut g = pool.acquire(&first(2), every, &mut patient()).unwrap();
        assert!(g.chat(&first(2), &mut quiet).unwrap().tokens == alone[2].1, "the third reply");
        g.remember(&first(2));
    }
    assert_eq!(kv_room_counts().0, 1, "one idle session's copy made room");
    assert_eq!(kv_copies_bytes(), two, "the third session has its copy on the device");
    // The first conversation's next turn: its copy is made again from the host's caches (the
    // second session's goes), and the reply is the one of the conversation alone.
    {
        let m = second(0, &alone[0].0);
        let mut g = pool.acquire(&m, every, &mut patient()).unwrap();
        assert!(
            g.chat(&m, &mut quiet).unwrap().tokens == alone[0].2,
            "the first conversation's second turn"
        );
        g.remember(&m);
    }
    assert_eq!(kv_room_counts().0, 2);
    assert_eq!(kv_copies_bytes(), two);
    drop(pool);

    // Three requests at once on fresh sessions: two hold the card's copies while they reply
    // (they stop at their third token until the last one waits), and the third waits for one
    // of them instead of running on the CPU.
    let pool = EnginePool::new(load(), 3, BatchOptions::default());
    let (_, w0) = kv_room_counts();
    let started = AtomicUsize::new(0);
    std::thread::scope(|s| {
        let hs: Vec<_> = (0..3)
            .map(|i| {
                let (pool, first, alone, started) = (&pool, &first, &alone, &started);
                s.spawn(move || {
                    // (The third comes when the two have their copies.)
                    let t0 = Instant::now();
                    while i == 2 && started.load(Ordering::SeqCst) < 2 && t0.elapsed() < Duration::from_secs(30) {
                        std::thread::sleep(Duration::from_millis(2));
                    }
                    let mut g = pool.acquire(&first(i), every, &mut patient()).unwrap();
                    let _pair = kv_room::pair(pool, i);
                    let mut n = 0;
                    let a = g
                        .chat(&first(i), &mut |_: &Delta| {
                            n += 1;
                            if i < 2 && n == 3 {
                                started.fetch_add(1, Ordering::SeqCst);
                                let t0 = Instant::now();
                                while kv_room_counts().1 == w0 && t0.elapsed() < Duration::from_secs(30) {
                                    std::thread::sleep(Duration::from_millis(2));
                                }
                            }
                            Flow::Continue
                        })
                        .unwrap();
                    assert!(a.tokens == alone[i].1, "reply {i} beside the others");
                    g.remember(&first(i));
                })
            })
            .collect();
        for h in hs {
            h.join().unwrap();
        }
    });
    assert!(kv_room_counts().1 > w0, "the third request did not wait for a copy's memory");
    assert_eq!(kv_copies_bytes(), two, "the third session has its copy on the device");
    assert_eq!(pool.busy(), 0);
    let _ = std::fs::remove_dir_all(&dir);
}
