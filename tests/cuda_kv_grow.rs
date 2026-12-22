//! A session's device copy of its KV caches that must grow on a card without room for the new
//! copy beside the old one (`CudaPlan::sync_kv`): the old copy goes, the new one takes its
//! place and the rows go up again from the host's caches, so that growing needs the new size
//! and not both. Before, the step found no memory and ran on the CPU (and so did every step
//! after it).
//!
//! A request's own step lets go of its copy first when the card has no room for both
//! (`CudaPlan::await_kv_room`); batched rows (`DecodePlan::step_rows`) did not, and any other
//! path that grows a copy. `cuda::set_kv_budget` stands for the card: two sessions' rows,
//! each with a copy of 256 positions, then of 512; a budget of 4.5 first copies, so that the
//! second session's new copy fits only in its old one's place. The tiny Qwen3 and Qwen3.5:
//! greedy batched rows from 20-token prompts to 400 positions give, bit for bit, the logits
//! of the same sessions on a card with room, no step on the CPU.
//!
//! Skipped without an NVIDIA GPU unless OXINFER_REQUIRE_CUDA=1. Its own test binary: it
//! installs the process-wide GPU backend and sets the copies' budget.

#![cfg(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32"))))]

mod isolate;

use oxinfer::model::Quant;
use oxinfer::qwen::QwenModel;
use oxinfer::safetensors::ModelFiles;

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

#[test]
fn kv_copies_grow_in_place_without_room_beside() {
    let plat = oxinfer::platform::detect();
    let pref = oxinfer::platform::DevicePref::Gpu(oxinfer::platform::GpuKind::Cuda);
    let Ok(Some(_)) = oxinfer::gpu::init(&plat, pref) else {
        assert!(
            !std::env::var("OXINFER_REQUIRE_CUDA").is_ok_and(|v| v == "1"),
            "the CUDA release check requires a working NVIDIA device"
        );
        eprintln!("no CUDA device: skipped");
        return;
    };
    let tmp = oxinfer::testdir::path("cuda-kv-grow");
    for name in ["dense", "qwen35"] {
        let dir = tmp.join(name);
        match name {
            "dense" => oxinfer::qwen::tiny::write_dense_device(&dir, false).unwrap(),
            _ => oxinfer::qwen::tiny::write(&dir, false, false).unwrap(),
        }
        let files = ModelFiles::open(&dir, true).unwrap();
        let m = QwenModel::load(oxinfer::config::QwenConfig::load(&dir).unwrap(), &files, Quant::Bf16).unwrap();
        let prompts: [Vec<u32>; 2] = [0u32, 1].map(|k| (0..20u32).map(|j| (j * 97 + 5 + k * 31) % 256).collect());
        // Two sessions' batched rows (`forward_batch`: no request around them that could let
        // go of its own copy first) to 400 positions: the logits of every step, the first
        // copies' bytes and the last ones'.
        let run = || {
            let (mut a, mut b) = (m.new_session(), m.new_session());
            let mut out = vec![vec![m.forward(&mut a, &prompts[0]), m.forward(&mut b, &prompts[1])]];
            let mut first = 0;
            while a.pos < 400 {
                let t: Vec<u32> = out.last().unwrap().iter().map(|l| oxinfer::sampler::argmax(l)).collect();
                out.push(m.forward_batch(&mut [&mut a, &mut b], &t));
                if first == 0 {
                    first = oxinfer::cuda::kv_copies_bytes();
                }
            }
            let last = oxinfer::cuda::kv_copies_bytes();
            (out, first, last)
        };
        oxinfer::cuda::set_kv_budget(None);
        let (room, first, last) = run();
        assert!(first > 0, "{name}: no device copy of the KV caches");
        assert!(last >= 2 * first, "{name}: the copies did not grow ({first} -> {last} bytes)");
        assert_eq!(oxinfer::cuda::kv_copies_bytes(), 0, "{name}: the sessions' copies outlived them");
        let (fails, regrown) = (oxinfer::cuda::kv_copy_failures(), oxinfer::cuda::kv_copies_regrown());
        // In first copies: two, then each twice as large; the first grows beside its old copy
        // (2 + 2 of 4.5), the second only in its old one's place (3 + 2 would be 5).
        let budget = first * 9 / 4;
        oxinfer::cuda::set_kv_budget(Some(budget));
        let (tight, _, grown) = run();
        oxinfer::cuda::set_kv_budget(None);
        assert_eq!(grown, last, "{name}: other copies on the tight card");
        assert_eq!(
            oxinfer::cuda::kv_copy_failures(),
            fails,
            "{name}: a step found no memory for its copies"
        );
        assert!(oxinfer::cuda::kv_copies_regrown() > regrown, "{name}: no copy grew in place");
        assert_eq!(room.len(), tight.len());
        for (i, (a, b)) in room.iter().zip(&tight).enumerate() {
            for (j, (a, b)) in a.iter().zip(b).enumerate() {
                assert!(
                    bits(a) == bits(b),
                    "{name}: step {i}, session {j}: other logits after growing in place"
                );
            }
        }
        eprintln!("{name}: two sessions' copies of {first} then {last} bytes in all, grown on a card of {budget} bytes");
    }
    std::fs::remove_dir_all(&tmp).ok();
}
