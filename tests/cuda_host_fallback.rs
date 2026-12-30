//! A request that a CUDA device has no memory for: the room is made where it can be, and
//! where it cannot, the request runs on the host and says so (`batch::on_host`).
//!
//! - **It is said.** A session whose copy of its KV caches does not fit the card had its
//!   passes run on the host and nothing told it but `OXINFER_GPU_PLAN_DEBUG` (Gemma 4
//!   26B-A4B at 8,000 tokens on a 16 GB card: the prompt at 106 to 152 tok/s). Now the reply's
//!   statistics carry the reason (`Stats::host`), the process counts the request
//!   (`batch::host_fallbacks`) and the hook a server shows the request with is called
//!   (`batch::set_host_hook`), once a request; a request that runs on the device says nothing.
//! - **An idle model makes room.** A decode plan that found no memory had the idle sessions'
//!   copies freed and then waited or went to the host, with idle models of the same server
//!   holding the card (a fifth Qwen3.5-4B beside four idle ones on a 16 GB card: 15 s of
//!   wait, then 96 tokens on the host in 19.2 s). What is asked last now unloads an idle
//!   model (`gpu::decode::add_model_hook`; a server's: `Registry::free_device_model`), and
//!   the request runs on the device, without a wait.
//! - **Through a server**: the request of a model whose plan finds no room has the server's
//!   idle model unloaded, runs on the device, and neither its `usage` nor `/health` tells of
//!   a fallback; with a card that stays full, both do, and so does the request's entry.
//!
//! `cuda::set_kv_budget` and `cuda::set_plan_room` stand for the card's memory. The tiny
//! random Qwen3.5. Skipped without an NVIDIA GPU.
//!
//! Its own test binary: it takes the device's room away and installs the GPU backend. (Not
//! `mod isolate`: `OXINFER_REQUIRE_PLAN_ROOM` would make the fallbacks panics.)

#![cfg(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32"))))]

use oxinfer::batch::{host_fallbacks, set_host_hook};
use oxinfer::cuda::{kv_copies_bytes, set_kv_budget, set_plan_room};
use oxinfer::engine::{Delta, Engine, EngineOptions, Message};
use oxinfer::generate::Flow;
use oxinfer::gpu::decode::{add_model_hook, plan_no_room_count, set_plan_room_wait};
#[cfg(feature = "server")]
use oxinfer::server::{Api, ApiRequest, ServerOptions};
#[cfg(feature = "server")]
use serde_json::{Value, json};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;
#[cfg(feature = "server")]
use std::time::Instant;

fn quiet(_: &Delta) -> Flow {
    Flow::Continue
}

fn convo(i: usize) -> Vec<Message> {
    vec![
        Message::system(format!("Be brief, as in case {i}.")),
        Message::user(format!("Conversation number {i}, hello there.")),
    ]
}

/// What the hook was told, in order.
static TOLD: Mutex<Vec<String>> = Mutex::new(Vec::new());

fn told(why: &str) {
    TOLD.lock().unwrap().push(why.to_string());
}

#[cfg(feature = "server")]
fn chat(api: &Arc<Api>, model: &str, i: usize) -> Value {
    let body = json!({
        "model": model,
        "messages": [{"role": "system", "content": format!("Be brief, as in case {i}.")},
                     {"role": "user", "content": format!("Conversation number {i}, hello there.")}],
        "max_tokens": 12, "temperature": 0,
    });
    let r = api
        .handle(&ApiRequest::new(
            "POST",
            "/v1/chat/completions",
            Some("application/json"),
            body.to_string().into_bytes(),
        ))
        .collect();
    assert_eq!(r.status, 200, "{}", String::from_utf8_lossy(&r.body));
    serde_json::from_slice(&r.body).unwrap()
}

#[cfg(feature = "server")]
fn health(api: &Arc<Api>) -> Value {
    let r = api.handle(&ApiRequest::new("GET", "/health", None, vec![])).collect();
    serde_json::from_slice(&r.body).unwrap()
}

#[cfg(feature = "server")]
fn loaded(api: &Arc<Api>, id: &str) -> bool {
    let st = api.status();
    st["models"]
        .as_array()
        .unwrap()
        .iter()
        .any(|m| m["id"] == id && m["loaded"] == true)
}

#[test]
fn a_request_left_to_the_host_says_so_and_idle_models_make_room() {
    let pref = oxinfer::platform::DevicePref::Gpu(oxinfer::platform::GpuKind::Cuda);
    let Ok(Some(_)) = oxinfer::gpu::init(&oxinfer::platform::detect(), pref) else {
        eprintln!("no CUDA device: skipped");
        return;
    };
    let dir = std::env::temp_dir().join(format!("oxinfer-cuda-host-fallback-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let plain = dir.join("plain");
    oxinfer::qwen::tiny::write(&plain, false, false).unwrap();
    let load = || {
        let mut o = EngineOptions::default();
        o.set("device", "cuda").unwrap();
        o.set("prompt_cache", "none").unwrap();
        o.set("lookup", "0").unwrap();
        let mut e = Engine::load(plain.to_str().unwrap(), &o).unwrap();
        e.config_mut().max_tokens = 16;
        e
    };
    set_host_hook(told);

    // With room: the replies of the device, and nothing said.
    let mut other = load();
    let device: Vec<Vec<u32>> = (0..3)
        .map(|i| {
            let r = other.chat(&convo(i), &mut quiet).unwrap();
            assert_eq!(r.stats.host, None, "a request on the device says it ran on the host");
            r.tokens
        })
        .collect();
    if kv_copies_bytes() == 0 {
        eprintln!("no decode plan on this device: skipped");
        let _ = std::fs::remove_dir_all(&dir);
        return;
    }
    assert_eq!(host_fallbacks().0, 0);
    assert!(TOLD.lock().unwrap().is_empty());

    // A card with no memory for a session's KV copies: the request runs on the host, and
    // says so once, in its statistics, to the hook and in the process's count.
    set_kv_budget(Some(1));
    let mut e = load();
    let r = e.chat(&convo(1), &mut quiet).unwrap();
    assert!(!r.tokens.is_empty());
    let why = r
        .stats
        .host
        .clone()
        .expect("the request ran on the host and its statistics do not say so");
    assert!(why.starts_with("no memory for the copy of the session's KV caches ("), "{why}");
    let (n, last) = host_fallbacks();
    assert_eq!(n, 1, "one request ran on the host");
    assert_eq!(last.map(|l| l.0), Some(why.clone()));
    assert_eq!(*TOLD.lock().unwrap(), vec![why.clone()], "the hook is told once a request");
    // The next request of the session is another request: said again, once.
    let r = e.chat(&convo(2), &mut quiet).unwrap();
    assert!(r.stats.host.is_some());
    assert_eq!(host_fallbacks().0, 2);
    assert_eq!(TOLD.lock().unwrap().len(), 2);
    // Memory again: the device's reply, and nothing said.
    set_kv_budget(None);
    let r = e.chat(&convo(0), &mut quiet).unwrap();
    assert_eq!(r.stats.host, None, "a request on the device says it ran on the host");
    assert!(r.tokens == device[0], "the reply of the device");
    assert_eq!(host_fallbacks().0, 2);
    drop(e);

    // A full card whose room an idle model holds: what is asked last unloads it, and the
    // request runs on the device at once (no wait is allowed here: 0).
    set_plan_room_wait(Duration::ZERO);
    let idle = Arc::new(Mutex::new(Some(other)));
    static UNLOADS: AtomicUsize = AtomicUsize::new(0);
    let held = idle.clone();
    add_model_hook(Box::new(move || {
        let Some(e) = held.lock().unwrap().take() else { return Some(false) };
        drop(e);
        // (Its weights were what filled the card.)
        set_plan_room(true);
        UNLOADS.fetch_add(1, Ordering::SeqCst);
        Some(true)
    }));
    set_plan_room(false);
    let mut e = load();
    let r = e.chat(&convo(0), &mut quiet).unwrap();
    assert_eq!(UNLOADS.load(Ordering::SeqCst), 1, "the idle model was not asked for its room");
    assert!(idle.lock().unwrap().is_none());
    assert_eq!(
        r.stats.host, None,
        "the request ran on the host beside an idle model that held the card"
    );
    assert!(r.tokens == device[0], "the reply of the device");
    assert_eq!(
        plan_no_room_count(),
        0,
        "a plan was left to the host while an idle model held the card"
    );
    assert_eq!(host_fallbacks().0, 2);
    drop(e);
    assert_eq!(kv_copies_bytes(), 0);

    #[cfg(feature = "server")]
    check_server(&plain);
    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(feature = "server")]
fn check_server(plain: &std::path::Path) {
    // Through a server: two models, the first idle after a request. The second one's plan
    // finds no room; the server unloads the first, and the request runs on the device.
    let pairs = format!(
        "keys_dir=none; prompt_cache=none; learn_dir=none; log=0; update_check=0; plan_room_wait=30; \
         model=m1={0},device=cuda,lookup=0; model=m2={0},device=cuda,lookup=0",
        plain.display()
    );
    let api = Api::new(ServerOptions::from_pairs(&pairs).unwrap()).unwrap();
    let first = chat(&api, "m1", 0);
    assert!(first["usage"].get("host_fallback").is_none(), "{first}");
    assert!(loaded(&api, "m1"));
    assert_eq!(health(&api)["host_fallbacks"]["count"], 2);
    set_plan_room(false);
    // (The card has room once the idle model's weights are gone.)
    let watch = api.clone();
    let giver = std::thread::spawn(move || {
        let t0 = Instant::now();
        while loaded(&watch, "m1") && t0.elapsed() < Duration::from_secs(60) {
            std::thread::sleep(Duration::from_millis(10));
        }
        let gone = !loaded(&watch, "m1");
        set_plan_room(true);
        gone
    });
    let t0 = Instant::now();
    let second = chat(&api, "m2", 0);
    let took = t0.elapsed();
    assert!(
        giver.join().unwrap(),
        "the idle model was not unloaded for the request that found no room"
    );
    assert!(took < Duration::from_secs(14), "the request waited {took:?} beside an idle model");
    assert!(second["usage"].get("host_fallback").is_none(), "{second}");
    assert_eq!(
        second["choices"][0]["message"]["content"], first["choices"][0]["message"]["content"],
        "the reply of the device"
    );
    assert_eq!(health(&api)["host_fallbacks"]["count"], 2);
    assert!(!loaded(&api, "m1") && loaded(&api, "m2"));

    drop(api);

    // A card that stays full and nothing to unload (the model asked for is the only one
    // loaded, and in use): the request runs on the host (no wait is allowed here: 0), and
    // the response, the request's entry and `/health` say so.
    let api = Api::new(
        ServerOptions::from_pairs(
            &pairs
                .replace("plan_room_wait=30", "plan_room_wait=0")
                .replace("model=m2", "model=unused"),
        )
        .unwrap(),
    )
    .unwrap();
    set_plan_room(false);
    let lone = chat(&api, "m1", 1);
    let why = lone["usage"]["host_fallback"]
        .as_str()
        .unwrap_or_else(|| panic!("no host_fallback in {lone}"));
    assert!(why.starts_with("no room for"), "{why}");
    let h = health(&api);
    assert_eq!(h["host_fallbacks"]["count"], 3, "{h}");
    assert_eq!(h["host_fallbacks"]["last"], why);
    let st = api.status();
    assert_eq!(st["host_fallbacks"]["count"], 3);
    let recent = st["recent"].as_array().cloned().unwrap_or_default();
    assert!(
        recent.iter().any(|r| r["host"] == why),
        "the finished request's entry does not say it ran on the host: {recent:?}"
    );
    set_plan_room(true);
}
