//! A CUDA card with no memory for a model's decode plan (another process holds it): the
//! plan's steps run on the host, which is slower and other bits. `gpu::decode::with_room`.
//!
//! - It is said: `gpu::decode::plan_no_room` (what a server reports with its models, and a
//!   line on stderr), where nothing told it but `OXINFER_GPU_PLAN_DEBUG`.
//! - It does not last the engine's life: once there is room, the next request after
//!   `PlanCache::RETRY` builds the plan and decodes on the device.
//! - Idle sessions' device copies are asked for first (`gpu::decode::add_room_hook`, what an
//!   `EnginePool` adds for its sessions): with room made, the plan is built at once.
//!
//! `oxinfer::cuda::set_plan_room(false)` stands for the full card. The tiny random Qwen3.5.
//! Skipped without an NVIDIA GPU.
//!
//! Its own test binary: it takes the device's room away and installs the GPU backend. (Not
//! `mod isolate`: `OXINFER_REQUIRE_PLAN_ROOM` would make the first part a panic, which is
//! what the tests comparing a device's replies want.)

#![cfg(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32"))))]

use oxinfer::cuda::{kv_copies_bytes, set_plan_room};
use oxinfer::engine::{Delta, Engine, EngineOptions, Message};
use oxinfer::generate::Flow;
use oxinfer::gpu::decode::{PlanCache, add_room_hook, no_room_note, plan_no_room, plan_no_room_count};
use std::sync::atomic::{AtomicUsize, Ordering};

fn quiet(_: &Delta) -> Flow {
    Flow::Continue
}

fn convo(i: usize) -> Vec<Message> {
    vec![
        Message::system(format!("Be brief, as in case {i}.")),
        Message::user(format!("Conversation number {i}, hello there.")),
    ]
}

#[test]
fn a_plan_without_room_is_told_and_built_later() {
    let pref = oxinfer::platform::DevicePref::Gpu(oxinfer::platform::GpuKind::Cuda);
    let Ok(Some(_)) = oxinfer::gpu::init(&oxinfer::platform::detect(), pref) else {
        eprintln!("no CUDA device: skipped");
        return;
    };
    let dir = std::env::temp_dir().join(format!("oxinfer-cuda-plan-room-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    oxinfer::qwen::tiny::write(&dir, false, false).unwrap();
    let mut o = EngineOptions::default();
    o.set("device", "cuda").unwrap();
    o.set("prompt_cache", "none").unwrap();
    o.set("lookup", "0").unwrap();
    let load = || {
        let mut e = Engine::load(dir.to_str().unwrap(), &o).unwrap();
        e.config_mut().max_tokens = 16;
        e
    };
    // With room: the replies of the device, and a session's copy there.
    let device: Vec<Vec<u32>> = {
        let mut e = load();
        let r = (0..3).map(|i| e.chat(&convo(i), &mut quiet).unwrap().tokens).collect();
        if kv_copies_bytes() == 0 {
            eprintln!("no decode plan on this device: skipped");
            let _ = std::fs::remove_dir_all(&dir);
            return;
        }
        r
    };
    assert_eq!(
        (plan_no_room(), plan_no_room_count()),
        (None, 0),
        "a plan found no room on a free device"
    );

    // A card with no room: the engine loads, its steps run on the host, and that is told.
    set_plan_room(false);
    let mut e = load();
    let host = e.chat(&convo(0), &mut quiet).unwrap();
    assert!(!host.tokens.is_empty());
    assert_eq!(kv_copies_bytes(), 0, "a session has a device copy on a card without room");
    let n = plan_no_room_count();
    assert!(n > 0, "no plan found the device full");
    let note = no_room_note().expect("the host decodes and nothing says so");
    assert!(note.starts_with("host: no room on the device for the decode plan ("), "{note}");
    // Asked again at once, the plan is not built again (a build a step would cost them all).
    e.chat(&convo(1), &mut quiet).unwrap();
    assert_eq!(plan_no_room_count(), n, "a plan was built again before its time");

    // Room again: the same engine's next request, a while later, decodes on the device.
    set_plan_room(true);
    std::thread::sleep(PlanCache::RETRY + std::time::Duration::from_millis(200));
    let r = e.chat(&convo(2), &mut quiet).unwrap();
    assert_eq!(plan_no_room(), None, "the plan was not built again");
    assert!(kv_copies_bytes() > 0, "the session did not go back to the device");
    assert!(r.tokens == device[2], "the reply of the device");
    drop(e);

    // A full card whose room idle sessions hold: they are asked, and the plan is built at
    // the first request.
    set_plan_room(false);
    static ASKED: AtomicUsize = AtomicUsize::new(0);
    add_room_hook(Box::new(|| {
        // (An idle session's copy is freed once; then this hook's pool is gone.)
        if ASKED.fetch_add(1, Ordering::SeqCst) > 0 {
            return None;
        }
        set_plan_room(true);
        Some(true)
    }));
    let mut e = load();
    let r = e.chat(&convo(1), &mut quiet).unwrap();
    assert_eq!(ASKED.load(Ordering::SeqCst), 1, "the idle sessions were not asked for room");
    assert_eq!(
        (plan_no_room(), plan_no_room_count()),
        (None, n),
        "the plan found no room after an idle session gave its copy"
    );
    assert!(kv_copies_bytes() > 0);
    assert!(r.tokens == device[1], "the reply of the device");
    let _ = std::fs::remove_dir_all(&dir);
}
