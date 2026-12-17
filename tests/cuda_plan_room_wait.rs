//! A CUDA card with no memory for a model's decode plan, on a server: the request waits for
//! the room instead of decoding on the host meanwhile (`gpu::decode::set_plan_room_wait`,
//! what `--plan-room-wait` sets), and what a model builds once for itself goes the same way
//! (`gpu::decode::RoomCell`: a DSpark draft's plans).
//!
//! - A request that finds no room waits, out of its model's turn, and decodes on the device
//!   once the room is there: no step on the host, the reply of the device.
//! - The wait has an end: with no room still, the steps run on the host, that is told, and
//!   the model's next requests do not wait again until one of its plans was built.
//! - It is told for the model it is true of (`Engine::plan_rooms`, `gpu::decode::room_note`),
//!   not for the process: a model whose plans were built beside it says nothing.
//! - A DSpark draft's own plans (its block and context passes, built once) found no room
//!   for good: the draft's passes were the host's for the model's life. They are built by
//!   the next conversation's decoder once there is room.
//!
//! - Inkling-2's device engine (its weights on the card, built at the first pass) was none
//!   for the model's life beside a full card: it is built once there is room, and a
//!   server's request waits for it.
//!
//! `oxinfer::cuda::set_plan_room(false)` stands for the full card. The tiny random Qwen3.5,
//! with its tiny DSpark draft, and the tiny Inkling-2. Skipped without an NVIDIA GPU.
//!
//! Its own test binary: it takes the device's room away and installs the GPU backend. (Not
//! `mod isolate`: `OXINFER_REQUIRE_PLAN_ROOM` would make the waits panics.)

#![cfg(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32"))))]

use oxinfer::cuda::{kv_copies_bytes, set_plan_room};
use oxinfer::engine::{Delta, Engine, EngineOptions, Message};
use oxinfer::generate::Flow;
use oxinfer::gpu::decode::{PlanCache, plan_no_room_count, plan_room_waits, set_plan_room_wait};
use std::time::{Duration, Instant};

fn quiet(_: &Delta) -> Flow {
    Flow::Continue
}

fn convo(i: usize) -> Vec<Message> {
    vec![
        Message::system(format!("Be brief, as in case {i}.")),
        Message::user(format!("Conversation number {i}, hello there.")),
    ]
}

fn note(e: &Engine) -> Option<String> {
    oxinfer::gpu::decode::room_note(&e.plan_rooms())
}

#[test]
fn a_request_waits_for_the_room_of_its_plan() {
    let pref = oxinfer::platform::DevicePref::Gpu(oxinfer::platform::GpuKind::Cuda);
    let Ok(Some(_)) = oxinfer::gpu::init(&oxinfer::platform::detect(), pref) else {
        eprintln!("no CUDA device: skipped");
        return;
    };
    let dir = std::env::temp_dir().join(format!("oxinfer-cuda-plan-room-wait-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let plain = dir.join("plain");
    oxinfer::qwen::tiny::write(&plain, false, false).unwrap();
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
    let load = |dir: &std::path::Path, with: &[(&str, String)]| {
        let mut e = Engine::load(dir.to_str().unwrap(), &options(with)).unwrap();
        e.config_mut().max_tokens = 16;
        e
    };
    // With room: the replies of the device.
    let mut other = load(&plain, &[]);
    let device: Vec<Vec<u32>> = (0..3).map(|i| other.chat(&convo(i), &mut quiet).unwrap().tokens).collect();
    if kv_copies_bytes() == 0 {
        eprintln!("no decode plan on this device: skipped");
        let _ = std::fs::remove_dir_all(&dir);
        return;
    }
    assert_eq!(plan_room_waits(), (0, 0));
    assert_eq!(note(&other), None);

    // A full card that has room 1.5 s later: the request waits for it and decodes on the
    // device. (It decoded on the host, and so did the requests of the next 2 s.)
    set_plan_room_wait(Duration::from_secs(60));
    set_plan_room(false);
    let mut e = load(&plain, &[]);
    let giver = std::thread::spawn(|| {
        std::thread::sleep(Duration::from_millis(1500));
        set_plan_room(true);
    });
    let t0 = Instant::now();
    let r = e.chat(&convo(0), &mut quiet).unwrap();
    let waited = t0.elapsed();
    giver.join().unwrap();
    assert!(
        waited >= Duration::from_millis(1400),
        "the request did not wait for the room ({waited:?})"
    );
    assert!(waited < Duration::from_secs(30), "the wait did not end with the room ({waited:?})");
    let (waits, in_vain) = plan_room_waits();
    assert!(waits > 0 && in_vain == 0, "waits {waits}, in vain {in_vain}");
    assert_eq!(plan_no_room_count(), 0, "a plan was left to the host while its request could wait");
    assert!(r.tokens == device[0], "the reply of the device");
    assert_eq!(note(&e), None);
    drop(e);

    // A card that stays full: the wait ends (1 s here), the steps run on the host, and that
    // is told for this model, not for the one whose plans were built.
    set_plan_room_wait(Duration::from_secs(1));
    set_plan_room(false);
    let mut e = load(&plain, &[]);
    let (w0, v0) = plan_room_waits();
    let t0 = Instant::now();
    let host = e.chat(&convo(1), &mut quiet).unwrap();
    let waited = t0.elapsed();
    assert!(!host.tokens.is_empty());
    assert!(waited >= Duration::from_millis(900), "the request did not wait ({waited:?})");
    let (w1, v1) = plan_room_waits();
    assert!(w1 > w0 && v1 > v0, "waits {w0} to {w1}, in vain {v0} to {v1}");
    assert!(plan_no_room_count() > 0, "the host decodes and nothing counts it");
    let told = note(&e).expect("the host decodes and the model does not say so");
    assert!(told.starts_with("host: no room on the device for the decode plan ("), "{told}");
    assert_eq!(note(&other), None, "a model whose plans were built is told as decoding on the host");
    // The next request of the model does not wait again (nothing here frees the card).
    std::thread::sleep(PlanCache::RETRY + Duration::from_millis(200));
    e.chat(&convo(2), &mut quiet).unwrap();
    assert_eq!(plan_room_waits(), (w1, v1), "a second request waited for a card that stays full");
    // Room again: its next request, a while later, decodes on the device, and the next
    // plan without room is waited for again.
    set_plan_room(true);
    std::thread::sleep(PlanCache::RETRY + Duration::from_millis(200));
    let r = e.chat(&convo(0), &mut quiet).unwrap();
    assert!(r.tokens == device[0], "the reply of the device");
    assert_eq!(note(&e), None, "the model is still told as decoding on the host");
    drop((e, other));
    assert_eq!(kv_copies_bytes(), 0);

    // A DSpark draft: its own plans, built once. Loaded beside a full card they are left to
    // the host (no wait: 0), and the next conversation's decoder builds them once there is
    // room: the session then holds the draft's copies beside the target's.
    set_plan_room_wait(Duration::ZERO);
    let q = dir.join("dspark");
    oxinfer::qwen::tiny::write(&q, false, false).unwrap();
    let qdraft = q.join("dspark-draft");
    oxinfer::qwen::tiny::write_draft_device(&qdraft, 11).unwrap();
    let with = [("draft", qdraft.display().to_string()), ("draft_fixed", "on".into())];
    let all = {
        let mut e = load(&q, &with);
        e.chat(&convo(0), &mut quiet).unwrap();
        kv_copies_bytes()
    };
    let target = {
        let mut e = load(&q, &[("draft", "none".into()), ("mtp", "off".into())]);
        e.chat(&convo(0), &mut quiet).unwrap();
        kv_copies_bytes()
    };
    assert!(
        all > target && target > 0,
        "the draft has no copy of its own ({all} bytes with it, {target} without)"
    );
    set_plan_room(false);
    let mut e = load(&q, &with);
    e.chat(&convo(0), &mut quiet).unwrap();
    assert_eq!(kv_copies_bytes(), 0, "a session has device copies on a card without room");
    assert!(
        note(&e).is_some(),
        "the draft and its target decode on the host and nothing says so"
    );
    set_plan_room(true);
    std::thread::sleep(PlanCache::RETRY + Duration::from_millis(200));
    e.chat(&convo(1), &mut quiet).unwrap();
    assert_eq!(
        kv_copies_bytes(),
        all,
        "the draft's plans were not built once the card had room (the target's copy alone is {target} bytes)"
    );
    assert_eq!(note(&e), None, "the model is still told as decoding on the host");
    drop(e);

    // Inkling-2: its device engine (the weights and what whole passes run on), built once.
    // Beside a full card it was none for the model's life; a server's request waits for it.
    let ink = dir.join("inkling");
    oxinfer::inkling::tiny::write_tiny_metal_wide(&ink, 6).unwrap();
    let on_device = {
        let mut e = load(&ink, &[]);
        let r = e.chat(&convo(0), &mut quiet).unwrap();
        assert!(e.on_device(), "an engine alone runs on the device");
        r.tokens
    };
    set_plan_room(false);
    let mut e = load(&ink, &[]);
    e.chat(&convo(1), &mut quiet).unwrap();
    assert!(!e.on_device(), "a session is on a device without room");
    let told = note(&e).expect("the passes are the host's and the model does not say so");
    assert!(told.starts_with("host: no room on the device"), "{told}");
    set_plan_room(true);
    std::thread::sleep(PlanCache::RETRY + Duration::from_millis(200));
    let r = e.chat(&convo(0), &mut quiet).unwrap();
    assert!(e.on_device(), "the model did not go to the device once it had room");
    assert!(r.tokens == on_device, "the reply of the device");
    assert_eq!(note(&e), None);
    drop(e);
    // And with a wait: the first request's passes are the device's.
    set_plan_room_wait(Duration::from_secs(60));
    set_plan_room(false);
    let (w0, v0) = plan_room_waits();
    let mut e = load(&ink, &[]);
    let giver = std::thread::spawn(|| {
        std::thread::sleep(Duration::from_millis(1000));
        set_plan_room(true);
    });
    let r = e.chat(&convo(0), &mut quiet).unwrap();
    giver.join().unwrap();
    let (w1, v1) = plan_room_waits();
    assert!(w1 > w0 && v1 == v0, "waits {w0} to {w1}, in vain {v0} to {v1}");
    assert!(e.on_device(), "the request did not wait for the device's room");
    assert!(r.tokens == on_device, "the reply of the device");
    set_plan_room_wait(Duration::ZERO);
    drop(e);
    let _ = std::fs::remove_dir_all(&dir);
}
