//! Sessions that decode with a draft (a DSpark draft, an MTP layer) on a CUDA device (a
//! discrete card, or unified memory: the same rule on both, see `tests/cuda_kv_room.rs`)
//! that has no memory for every session's copies of its KV caches: the target's copy and the
//! draft's (a DSpark draft's context and block plans have one each, an MTP layer one). As
//! `tests/cuda_kv_room.rs` for the sessions without a draft.
//!
//! - An idle session gives all its copies at once, the draft's with the target's. (Only the
//!   target's went: the idle sessions kept their drafts' copies, and a third conversation
//!   took the targets' of two sessions where one session's copies were enough.)
//! - A request that waits for a copy's memory holds none: not the target's while it waits for
//!   the draft's (`gpu::decode::beside`). (It kept that one: requests that each held one copy
//!   and waited for the other went on on the CPU once they all waited.) The draft's pass it
//!   waits for is its prompt's, read with the draft beside the others: that part runs in a
//!   process of its own with `OXINFER_DRAFT_PLAIN_PROMPTS=0`. By default such a prompt leaves
//!   the draft's work pending and its reply decodes plainly with the others', so the request
//!   makes no draft pass beside them: the test checks there that its steps stay on the device
//!   and its reply is the one alone.
//! - No step is left to the CPU for want of a copy, and every reply is the one of its
//!   conversation alone.
//! - A request alone whose copy must grow lets go of the old one when the card has no room
//!   for both (`grows_alone`, without a draft).
//!
//! `oxinfer::cuda::set_kv_budget` stands for the card's memory. The tiny random Qwen3.5 with
//! its tiny DSpark draft (`tiny::write_draft_device`; fixed draft lengths: a random draft is
//! never accepted), and with its
//! MTP layer. Skipped without an NVIDIA GPU, and only then.
//!
//! Its own test binary: it sets the process's KV budget and installs the GPU backend.

#![cfg(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32"))))]

mod kv_room;

use oxinfer::batch::BatchOptions;
use oxinfer::cuda::{kv_copies_bytes, kv_copy_failures, kv_room_counts, set_kv_budget};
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

/// `dir`'s model with the options `with` (its draft).
fn case(name: &str, dir: &std::path::Path, with: &[(&str, String)]) {
    let options = |with: &[(&str, String)]| {
        let mut o = EngineOptions::default();
        o.set("device", "cuda").unwrap();
        o.set("prompt_cache", "none").unwrap();
        o.set("lookup", "0").unwrap();
        for (k, v) in with {
            o.set(k, v).unwrap();
        }
        o
    };
    let o = options(with);
    let load = || {
        let mut e = Engine::load(dir.to_str().unwrap(), &o).unwrap();
        e.config_mut().max_tokens = 24;
        e
    };
    set_kv_budget(None);
    // Each conversation alone, two turns, on an engine of its own; what one session's copies
    // take (`all`), and the target's alone (`target`: the same model without the draft).
    let mut all = 0;
    let alone: Vec<(String, Vec<u32>, Vec<u32>)> = (0..3)
        .map(|i| {
            let mut e = load();
            let a = e.chat(&first(i), &mut quiet).unwrap();
            all = kv_copies_bytes();
            let b = e.chat(&second(i, &a.text), &mut quiet).unwrap();
            (a.text, a.tokens, b.tokens)
        })
        .collect();
    assert_eq!(kv_copies_bytes(), 0, "{name}: copies held by no session");
    assert!(all > 0, "{name}: a session holds no KV copy on the device (no decode plan?)");
    let target = {
        let mut e = Engine::load(dir.to_str().unwrap(), &options(&[("draft", "none".into()), ("mtp", "off".into())])).unwrap();
        e.config_mut().max_tokens = 24;
        let a = e.chat(&first(0), &mut quiet).unwrap();
        assert!(a.tokens == alone[0].1, "{name}: the reply with the draft is not the one without");
        kv_copies_bytes()
    };
    assert!(
        target > 0 && all > target,
        "{name}: the draft has no copy of its own ({all} bytes with it, {target} without)"
    );
    let draft = all - target;
    eprintln!("{name}: a session's copies take {all} bytes, {draft} of them its draft's");
    let (r0, w0) = kv_room_counts();
    let f0 = kv_copy_failures();

    // A card of two sessions' copies, and two conversations one after the other: their
    // sessions are idle and hold all of it.
    set_kv_budget(Some(2 * all));
    let pool = EnginePool::new(load(), 3, BatchOptions::default());
    let every = Duration::from_millis(20);
    let patient = || {
        let mut polls = 0;
        move || {
            polls += 1;
            polls < 3000
        }
    };
    for (i, a) in alone.iter().enumerate().take(2) {
        let mut g = pool.acquire(&first(i), every, &mut patient()).unwrap();
        assert!(g.chat(&first(i), &mut quiet).unwrap().tokens == a.1, "{name}: reply {i}");
        g.remember(&first(i));
    }
    assert_eq!(kv_copies_bytes(), 2 * all, "{name}: two idle sessions");
    // A third: one idle session gives all its copies, which is what the third takes.
    {
        let mut g = pool.acquire(&first(2), every, &mut patient()).unwrap();
        assert!(
            g.chat(&first(2), &mut quiet).unwrap().tokens == alone[2].1,
            "{name}: the third reply"
        );
        g.remember(&first(2));
    }
    assert!(kv_room_counts().0 > r0, "{name}: no idle session made room");
    assert_eq!(
        kv_copies_bytes(),
        2 * all,
        "{name}: one idle session gave its copies, the draft's too"
    );
    // The second conversation's next turn: its session, used after the first's, kept all its
    // copies, so nothing is freed for it. (With only the targets' copies given, the third
    // conversation had taken this session's too.)
    let freed = kv_room_counts().0;
    {
        let m = second(1, &alone[1].0);
        let mut g = pool.acquire(&m, every, &mut patient()).unwrap();
        assert!(
            g.chat(&m, &mut quiet).unwrap().tokens == alone[1].2,
            "{name}: the second conversation's second turn"
        );
        g.remember(&m);
    }
    assert_eq!(kv_room_counts().0, freed, "{name}: the session used last had given a copy");
    // The first conversation's next turn: its copies are made again from the host's caches.
    {
        let m = second(0, &alone[0].0);
        let mut g = pool.acquire(&m, every, &mut patient()).unwrap();
        assert!(
            g.chat(&m, &mut quiet).unwrap().tokens == alone[0].2,
            "{name}: the first conversation's second turn"
        );
        g.remember(&m);
    }
    assert_eq!(kv_copies_bytes(), 2 * all, "{name}: after a second turn");
    assert_eq!(kv_room_counts().1, w0, "{name}: a request alone waited");
    drop(pool);
    assert_eq!(kv_copies_bytes(), 0);

    // Three requests at once on fresh sessions. Two stop at their third token; the card then
    // has room for the third's target copy and not for its draft's beside it, so the third
    // waits before its draft's first pass, and holds nothing while it does. That pass is its
    // prompt's context pass (MTP: the layer's rows) where the prompt is read with the draft
    // (`OXINFER_DRAFT_PLAIN_PROMPTS=0`, the process the test starts for it); by default a
    // prompt read beside other requests leaves the draft's work pending and decodes plainly,
    // so the third makes no draft pass and needs no copy of the draft's: it waits for nothing.
    if oxinfer::dspark::plain_prompts() {
        three_beside_others(name, &load, &alone, target, draft, w0, f0);
        return;
    }
    set_kv_budget(None);
    let pool = EnginePool::new(load(), 3, BatchOptions::default());
    let started = AtomicUsize::new(0);
    let held_two = AtomicUsize::new(0);
    let held_waiting = AtomicUsize::new(usize::MAX);
    std::thread::scope(|s| {
        let hs: Vec<_> = (0..3)
            .map(|i| {
                let (pool, alone, started, held_two, held_waiting) = (&pool, &alone, &started, &held_two, &held_waiting);
                s.spawn(move || {
                    if i == 2 {
                        // (The third comes when the two have their copies: the card is then
                        // what they hold, the third's target copy and half its draft's.)
                        let t0 = Instant::now();
                        while started.load(Ordering::SeqCst) < 2 && t0.elapsed() < Duration::from_secs(30) {
                            std::thread::sleep(Duration::from_millis(2));
                        }
                        let held = kv_copies_bytes();
                        held_two.store(held, Ordering::SeqCst);
                        set_kv_budget(Some(held + target + draft / 4));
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
                                // (The third waits now: what the card holds is the two's.)
                                held_waiting.fetch_min(kv_copies_bytes(), Ordering::SeqCst);
                            }
                            Flow::Continue
                        })
                        .unwrap();
                    assert!(a.tokens == alone[i].1, "{name}: reply {i} beside the others");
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
        "{name}: the third request did not wait for a copy's memory"
    );
    assert_eq!(
        held_waiting.load(Ordering::SeqCst),
        held_two.load(Ordering::SeqCst),
        "{name}: the request that waited held a copy"
    );
    assert_eq!(kv_copy_failures(), f0, "{name}: a step was left to the CPU for want of a copy");
    assert_eq!(pool.busy(), 0);
    drop(pool);
    set_kv_budget(None);
}

/// The three requests at once of [`case`] with prompts read beside other requests without the
/// draft's passes, the third on a card with room for its target copy and a quarter of its
/// draft's: no step is left to the CPU for want of a copy, and every reply is the one alone.
fn three_beside_others(
    name: &str,
    load: &dyn Fn() -> Engine,
    alone: &[(String, Vec<u32>, Vec<u32>)],
    target: usize,
    draft: usize,
    w0: u64,
    f0: u64,
) {
    set_kv_budget(None);
    let pool = EnginePool::new(load(), 3, BatchOptions::default());
    let every = Duration::from_millis(20);
    let started = AtomicUsize::new(0);
    let passes = oxinfer::dspark::plain_prompt_passes();
    std::thread::scope(|s| {
        let hs: Vec<_> = (0..3)
            .map(|i| {
                let (pool, started) = (&pool, &started);
                s.spawn(move || {
                    if i == 2 {
                        let t0 = Instant::now();
                        while started.load(Ordering::SeqCst) < 2 && t0.elapsed() < Duration::from_secs(30) {
                            std::thread::sleep(Duration::from_millis(1));
                        }
                        set_kv_budget(Some(kv_copies_bytes() + target + draft / 4));
                    }
                    let mut polls = 0;
                    let mut g = pool
                        .acquire(&first(i), every, &mut || {
                            polls += 1;
                            polls < 3000
                        })
                        .unwrap();
                    let mut n = 0;
                    let a = g
                        .chat(&first(i), &mut |_: &Delta| {
                            n += 1;
                            if i < 2 && n == 3 {
                                started.fetch_add(1, Ordering::SeqCst);
                            }
                            Flow::Continue
                        })
                        .unwrap();
                    assert!(a.tokens == alone[i].1, "{name}: reply {i} beside the others");
                    g.remember(&first(i));
                })
            })
            .collect();
        for h in hs {
            h.join().unwrap();
        }
    });
    // (Whether the third waits depends on when the two end: its reply drafts when they ended
    // before it, and then waits for its draft's copy while they let theirs go.)
    eprintln!(
        "{name}: {} prompt passes read beside the others without the draft, {} waits for a copy",
        oxinfer::dspark::plain_prompt_passes() - passes,
        kv_room_counts().1 - w0
    );
    assert_eq!(kv_copy_failures(), f0, "{name}: a step was left to the CPU for want of a copy");
    assert_eq!(pool.busy(), 0);
    drop(pool);
    set_kv_budget(None);
}

/// A request alone whose copy must grow, on a card with room for the larger copy and not for
/// it beside the old one (a copy that grows is made beside the one it replaces): the old one
/// goes first and the reply stays on the device. (It went on on the CPU: nothing but a wait
/// behind other requests let go of the old copy.)
fn grows_alone(dir: &std::path::Path) {
    let mut o = EngineOptions::default();
    o.set("device", "cuda").unwrap();
    o.set("prompt_cache", "none").unwrap();
    o.set("lookup", "0").unwrap();
    let load = || {
        let mut e = Engine::load(dir.to_str().unwrap(), &o).unwrap();
        e.config_mut().max_tokens = 24;
        e
    };
    // (A second turn that takes the conversation past the 256 positions of its first copy.)
    let long = |reply: &str| {
        let mut m = first(0);
        m.push(Message::assistant(reply));
        m.push(Message::user("And then, at some length? ".repeat(12)));
        m
    };
    set_kv_budget(None);
    let (reply, small, large, tokens) = {
        let mut e = load();
        let a = e.chat(&first(0), &mut quiet).unwrap();
        let small = kv_copies_bytes();
        let b = e.chat(&long(&a.text), &mut quiet).unwrap();
        (a.text, small, kv_copies_bytes(), b.tokens)
    };
    assert!(small > 0 && large > small, "the copy did not grow ({small} bytes, then {large})");
    let (f0, w0) = (kv_copy_failures(), kv_room_counts().1);
    let mut e = load();
    assert!(e.chat(&first(0), &mut quiet).unwrap().text == reply);
    set_kv_budget(Some(large + small / 2));
    assert!(
        e.chat(&long(&reply), &mut quiet).unwrap().tokens == tokens,
        "the reply of the copy that grew"
    );
    assert_eq!(
        kv_copy_failures(),
        f0,
        "a step alone was left to the CPU for want of its larger copy"
    );
    assert_eq!(kv_copies_bytes(), large);
    assert_eq!(kv_room_counts().1, w0, "a request alone waited");
    set_kv_budget(None);
}

#[test]
fn drafted_sessions_share_the_memory_a_card_has_for_kv_copies() {
    let pref = oxinfer::platform::DevicePref::Gpu(oxinfer::platform::GpuKind::Cuda);
    let Ok(Some(_)) = oxinfer::gpu::init(&oxinfer::platform::detect(), pref) else {
        eprintln!("no CUDA device: skipped");
        return;
    };
    // (The requests that wait for their draft's copy: with prompts read with the draft, in a
    // process of their own.)
    if std::env::var_os("OXINFER_DRAFT_PLAIN_PROMPTS").is_none() {
        let again = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "drafted_sessions_share_the_memory_a_card_has_for_kv_copies",
                "--nocapture",
            ])
            .env("OXINFER_DRAFT_PLAIN_PROMPTS", "0")
            .status()
            .unwrap();
        assert!(
            again.success(),
            "with prompts read with the draft (OXINFER_DRAFT_PLAIN_PROMPTS=0): {again}"
        );
    }
    let dir = std::env::temp_dir().join(format!("oxinfer-cuda-kv-room-draft-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    // The tiny Qwen3.5 with its DSpark draft.
    let q = dir.join("dspark");
    oxinfer::qwen::tiny::write(&q, false, false).unwrap();
    let qdraft = q.join("dspark-draft");
    oxinfer::qwen::tiny::write_draft_device(&qdraft, 11).unwrap();
    let with = [("draft", qdraft.display().to_string()), ("draft_fixed", "on".into())];
    case("DSpark", &q, &with);
    grows_alone(&q);
    // And with its MTP layer.
    let m = dir.join("mtp");
    oxinfer::qwen::tiny::write(&m, false, true).unwrap();
    case("MTP", &m, &[("mtp", "on".into()), ("mtp_fixed", "on".into())]);
    let _ = std::fs::remove_dir_all(&dir);
}
