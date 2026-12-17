//! Inkling-2 sessions of one pool on a CUDA device with room for fewer of them than the pool
//! has (`EnginePool::take`, `Engine::claim_device`): a 16 GB card holds Inkling-2 Mini and a
//! number of sessions' buffers (0.3 GB each for short conversations, growing with them; about
//! 1 GB each whatever the length when this was written, so three or four), and the server's
//! default is four sessions a model.
//!
//! - A request whose session has no place on the device takes the place of an idle session,
//!   whose conversation moves to the host and comes back to the device at its next turn with
//!   the reply it gets when nothing moved.
//! - A pass short of device memory for its session (a prompt growing its caches) has an idle
//!   session's state moved to the host too (`Inkling2Model::set_room_hook`).
//! - With every place held by a running request, the next one waits for one of them instead of
//!   running on the CPU (where it stayed for good, and every batched step with it).
//!
//! `OXINFER_INKLING_SESS_MAX=2` stands for the card's memory. A tiny random checkpoint in the
//! engine's shapes. Skipped without an NVIDIA GPU.
//!
//! Its own test binary: it sets the process's environment and installs the GPU backend.

#![cfg(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32"))))]

mod isolate;

use oxinfer::batch::BatchOptions;
use oxinfer::engine::{Delta, Engine, EngineOptions, EnginePool, Message};
use oxinfer::generate::Flow;
use oxinfer::inkling::tiny;

fn quiet(_: &Delta) -> Flow {
    Flow::Continue
}

#[test]
fn sessions_share_the_places_a_device_has() {
    let pref = oxinfer::platform::DevicePref::Gpu(oxinfer::platform::GpuKind::Cuda);
    let Ok(Some(_)) = oxinfer::gpu::init(&oxinfer::platform::detect(), pref) else {
        eprintln!("no CUDA device: skipped");
        return;
    };
    // SAFETY: the only test of this binary, before any other thread reads the environment.
    unsafe { std::env::set_var("OXINFER_INKLING_SESS_MAX", "2") };
    let dir = std::env::temp_dir().join(format!("oxinfer-cuda-ink-pool-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    tiny::write_tiny_metal_wide(&dir, 6).unwrap();
    let mut o = EngineOptions::default();
    o.set("device", "cuda").unwrap();
    o.set("prompt_cache", "none").unwrap();
    let load = || {
        let mut e = Engine::load(dir.to_str().unwrap(), &o).unwrap();
        e.config_mut().max_tokens = 12;
        e
    };
    // Four conversations of two turns, each with a system message of its own (the default one
    // carries the date, and conversations that share theirs share a session).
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
    // Each alone, on an engine of its own (one at a time: one session on the device).
    let alone: Vec<(String, Vec<u32>, Vec<u32>)> = (0..4)
        .map(|i| {
            let mut e = load();
            let a = e.chat(&first(i), &mut quiet).unwrap();
            let b = e.chat(&second(i, &a.text), &mut quiet).unwrap();
            assert!(e.on_device(), "an engine alone runs on the device");
            (a.text, a.tokens, b.tokens)
        })
        .collect();

    let pool = EnginePool::new(load(), 4, BatchOptions::default());
    let every = std::time::Duration::from_millis(20);
    // One after the other: each on the device, the idle ones making room.
    for (i, (_, tokens, _)) in alone.iter().enumerate() {
        let mut g = pool.acquire(&first(i), every, &mut || true).unwrap();
        assert!(g.on_device(), "conversation {i} has a place on the device");
        assert_eq!(&g.chat(&first(i), &mut quiet).unwrap().tokens, tokens, "conversation {i}");
        assert!(g.on_device(), "conversation {i} ran on the device");
        g.remember(&first(i));
    }
    // Their second turns, the first two from the host again.
    for (i, (text, _, tokens)) in alone.iter().enumerate() {
        let m = second(i, text);
        let mut g = pool.acquire(&m, every, &mut || true).unwrap();
        assert!(g.on_device(), "conversation {i} is back on the device");
        assert_eq!(&g.chat(&m, &mut quiet).unwrap().tokens, tokens, "conversation {i}, second turn");
        assert!(g.on_device(), "conversation {i} ran on the device");
        g.remember(&m);
    }
    // (The places are two: the other two conversations are on the host.)
    assert_eq!(pool.each_idle(|e| e.on_device()).into_iter().filter(|&d| d).count(), 2);
    // A pass that finds no memory for its session on the device (here one that did not come
    // through `acquire`; on a card, a prompt growing its caches) has an idle session's moved
    // to the host, and runs on the device.
    let third = vec![Message::system("Another one."), Message::user("A conversation nobody had yet.")];
    let third_alone = load().chat(&third, &mut quiet).unwrap().tokens;
    {
        let host = (0..4).find(|&i| !pool.slot(i).on_device()).unwrap();
        let mut g = pool.slot(host);
        assert_eq!(g.chat(&third, &mut quiet).unwrap().tokens, third_alone);
        assert!(g.on_device(), "the pass ran on the CPU beside idle sessions on the device");
        g.remember(&third);
    }
    assert_eq!(pool.each_idle(|e| e.on_device()).into_iter().filter(|&d| d).count(), 2);
    // Two requests hold the two places: a third waits, and has one when either is done.
    let third = vec![Message::system("Yet another."), Message::user("A conversation nobody had yet.")];
    let a = pool.acquire(&second(0, &alone[0].0), every, &mut || true).unwrap();
    let b = pool.acquire(&second(1, &alone[1].0), every, &mut || true).unwrap();
    assert!(
        pool.try_acquire(&third).is_none(),
        "a third request ran without a place on the device"
    );
    let mut polls = 0;
    assert!(
        pool.acquire(&third, every, &mut || {
            polls += 1;
            polls < 3
        })
        .is_none(),
        "a third request ran without a place on the device"
    );
    drop(a);
    let c = pool.acquire(&third, every, &mut || true).unwrap();
    assert!(c.on_device());
    drop(b);
    drop(c);
    // A request alone on the pool is never held back.
    assert_eq!(pool.busy(), 0);
    let _ = std::fs::remove_dir_all(&dir);
}
