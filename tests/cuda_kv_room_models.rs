//! Two models on one CUDA device (a discrete card, or unified memory: the same rule on both,
//! see `tests/cuda_kv_room.rs`) that has no memory for every session's copy of its KV caches:
//! the card is every model's (`gpu::decode::add_idle_hook`,
//! `CudaPlan::await_kv_room`). As `tests/cuda_kv_room.rs` for the sessions of one model.
//!
//! - The idle session that gives its copy is the least recently used of all the models'
//!   sessions. (Each pool gave its own in the order the pools were made: the model loaded
//!   first lost a copy it had just used while another model's older one stayed.)
//! - A request alone on its model, with every copy held by another model's running
//!   requests, waits for one of them. (Only requests of its own model counted: it went on on
//!   the CPU at once, for the rest of its reply.)
//! - Every reply is the one of its conversation alone.
//!
//! `OXINFER_CUDA_KV_BUDGET=2x` stands for the card's memory: two sessions' copies. The tiny
//! random Qwen3.5, loaded twice (two pools). Skipped without an NVIDIA GPU, and only then.
//!
//! Its own test binary: it sets the process's environment and installs the GPU backend.

#![cfg(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32"))))]

mod isolate;
mod kv_room;

use oxinfer::batch::BatchOptions;
use oxinfer::cuda::{kv_copies_bytes, kv_copy_failures, kv_room_counts};
use oxinfer::engine::{Delta, Engine, EngineOptions, EnginePool, Message};
use oxinfer::generate::Flow;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

fn quiet(_: &Delta) -> Flow {
    Flow::Continue
}

fn first(i: usize) -> Vec<Message> {
    vec![
        Message::system(format!("Be brief, as in case {i}.")),
        Message::user(format!("Conversation number {i}, hello there.")),
    ]
}

fn second(i: usize, reply: &str) -> Vec<Message> {
    let mut m = first(i);
    m.push(Message::assistant(reply));
    m.push(Message::user("And then?"));
    m
}

#[test]
fn two_models_share_the_memory_a_card_has_for_kv_copies() {
    let pref = oxinfer::platform::DevicePref::Gpu(oxinfer::platform::GpuKind::Cuda);
    let Ok(Some(_)) = oxinfer::gpu::init(&oxinfer::platform::detect(), pref) else {
        eprintln!("no CUDA device: skipped");
        return;
    };
    // SAFETY: the only test of this binary, before any other thread reads the environment.
    unsafe { std::env::set_var("OXINFER_CUDA_KV_BUDGET", "2x") };
    let dir = std::env::temp_dir().join(format!("oxinfer-cuda-kv-room-models-{}", std::process::id()));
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
    // Each conversation alone, two turns, on an engine of its own (one at a time).
    let alone: Vec<(String, Vec<u32>, Vec<u32>)> = (0..3)
        .map(|i| {
            let mut e = load();
            let a = e.chat(&first(i), &mut quiet).unwrap();
            let b = e.chat(&second(i, &a.text), &mut quiet).unwrap();
            (a.text, a.tokens, b.tokens)
        })
        .collect();
    assert_eq!(kv_copies_bytes(), 0);
    assert_eq!(kv_room_counts(), (0, 0));

    let every = Duration::from_millis(20);
    let patient = || {
        let mut polls = 0;
        move || {
            polls += 1;
            polls < 3000
        }
    };
    let turn = |pool: &EnginePool, m: &[Message], want: &[u32], what: &str| {
        let mut g = pool.acquire(m, every, &mut patient()).unwrap();
        assert!(g.chat(m, &mut quiet).unwrap().tokens == want, "{what}");
        g.remember(m);
    };

    // The model loaded first (`a`), then another (`b`), two sessions each.
    let a = EnginePool::new(load(), 2, BatchOptions::default());
    let b = EnginePool::new(load(), 2, BatchOptions::default());
    // `b`'s conversation first, then `a`'s: both idle with their copies, the card's two.
    turn(&b, &first(1), &alone[1].1, "b's reply");
    let one = kv_copies_bytes();
    assert!(one > 0, "an idle session holds no KV copy on the device (no decode plan?)");
    turn(&a, &first(0), &alone[0].1, "a's reply");
    let two = kv_copies_bytes();
    assert_eq!(two, 2 * one);
    // A new conversation on `a`: the copy that goes is the least recently used, `b`'s, not
    // the one of `a`'s session that has just run.
    turn(&a, &first(2), &alone[2].1, "a's second conversation");
    assert_eq!(kv_room_counts().0, 1, "one idle session's copy made room");
    assert_eq!(kv_copies_bytes(), two);
    // So `a`'s first conversation goes on with its copy where it is: nothing is freed.
    turn(&a, &second(0, &alone[0].0), &alone[0].2, "a's first conversation, second turn");
    assert_eq!(
        kv_room_counts().0,
        1,
        "a session used last lost its copy while another model's older one kept its own"
    );
    // And `b`'s conversation has its copy made again, for the oldest of `a`'s.
    turn(&b, &second(1, &alone[1].0), &alone[1].2, "b's conversation, second turn");
    assert_eq!(kv_room_counts().0, 2);
    assert_eq!(kv_copies_bytes(), two);
    assert_eq!(kv_copy_failures(), 0, "a step was left to the CPU");
    drop((a, b));

    // Two requests on `a` hold the card's copies while they reply (they stop at their third
    // token until `b`'s request waits); `b`'s, alone on its model, waits for one of them
    // instead of running on the CPU.
    let a = EnginePool::new(load(), 2, BatchOptions::default());
    let b = EnginePool::new(load(), 2, BatchOptions::default());
    let (_, w0) = kv_room_counts();
    let started = AtomicUsize::new(0);
    std::thread::scope(|s| {
        let hs: Vec<_> = (0..3)
            .map(|i| {
                let (a, b, alone, started) = (&a, &b, &alone, &started);
                s.spawn(move || {
                    // (The third comes when the two have their copies.)
                    let t0 = Instant::now();
                    while i == 2 && started.load(Ordering::SeqCst) < 2 && t0.elapsed() < Duration::from_secs(30) {
                        std::thread::sleep(Duration::from_millis(2));
                    }
                    let pool = if i == 2 { b } else { a };
                    let mut g = pool.acquire(&first(i), every, &mut patient()).unwrap();
                    let _pair = kv_room::pair(pool, i);
                    let mut n = 0;
                    let r = g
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
                    assert!(r.tokens == alone[i].1, "reply {i} beside the others");
                    g.remember(&first(i));
                })
            })
            .collect();
        for h in hs {
            h.join().unwrap();
        }
    });
    assert!(
        kv_room_counts().1 > w0,
        "a request alone on its model did not wait for the copies another model's requests held"
    );
    assert_eq!(kv_copy_failures(), 0, "a step was left to the CPU");
    assert_eq!(kv_copies_bytes(), two, "the waiting request's session has its copy on the device");
    assert_eq!((a.busy(), b.busy()), (0, 0));
    let _ = std::fs::remove_dir_all(&dir);
}
