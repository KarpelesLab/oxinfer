//! Native expert uploads with separate scales and affine offsets. The
//! shared allocation must give the same products as standalone copies
//! and remain alive until the last plan releases its references.

#![cfg(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32"))))]

mod isolate;

use oxinfer::gpu::{self, MoeAct, WeightRef};
use oxinfer::quant::{Offsets, PageVec, quantize_f32, quantize_q4_f32};

#[test]
fn shared_expert_upload_matches_separate_copies_and_releases_once() {
    let pref = oxinfer::platform::DevicePref::Gpu(oxinfer::platform::GpuKind::Cuda);
    let Ok(Some(be)) = gpu::init(&oxinfer::platform::detect(), pref) else {
        return;
    };
    if be.steps_bound_by_reads() {
        return;
    }
    gpu::set_moe_offload(true);
    check::<128, 64, 5>(be);
    // Cross the 32 MiB staging buffer boundary in the middle of a weight.
    check::<1024, 1024, 16>(be);
}

fn check<const H: usize, const MI: usize, const N: usize>(be: &dyn gpu::Backend) {
    const T: usize = 33;
    let values = |n: usize, seed: usize| {
        (0..n)
            .map(|i| (((i * 37 + seed * 11) % 127) as f32 - 63.0) / 500.0)
            .collect::<Vec<_>>()
    };
    let gate: Vec<_> = (0..N).map(|i| quantize_q4_f32(&values(MI * H, i), MI, H)).collect();
    let up: Vec<_> = (0..N)
        .map(|i| {
            let mut m = quantize_q4_f32(&values(MI * H, N + i), MI, H);
            let mut v = PageVec::<u16>::zeroed(MI * H / 64);
            v.fill((((i + 1) as f32 / 256.0).to_bits() >> 16) as u16);
            m.offsets = Some(Offsets { v: v.into(), group: 64 });
            m
        })
        .collect();
    let down: Vec<_> = (0..N).map(|i| quantize_f32(&values(H * MI, N * 2 + i), H, MI)).collect();
    let gate: Vec<_> = gate.iter().map(WeightRef::Q4).collect();
    let up: Vec<_> = up.iter().map(WeightRef::Q4).collect();
    let down: Vec<_> = down.iter().map(WeightRef::Q8).collect();
    let x = values(T * H, 81);
    let routes: Vec<_> = (0..T).map(|i| vec![(i % N, 0.25), ((i + 2) % N, 0.75)]).collect();
    let run = |dev: &gpu::DeviceWeight| {
        let mut y = vec![0.0; T * H];
        assert!(be.moe(&x, T, H, MI, &routes, dev, &mut y));
        assert!(y.iter().all(|x| x.is_finite()) && y.iter().any(|x| *x != 0.0));
        y
    };
    let want = run(&be.upload_moe_transient(&gate, Some(&up), &down, H, MI, MoeAct::Silu).unwrap());

    // Count the expert allocations after the first pass sizes scratch.
    oxinfer::cuda::set_card(Some(4 << 30), 0);
    let load = || be.upload_moe(&gate, Some(&up), &down, H, MI, MoeAct::Silu).unwrap();
    let first = load();
    let held = oxinfer::cuda::card_held();
    assert!(held > 0);
    let second = load();
    assert_eq!(oxinfer::cuda::card_held(), held);
    drop(first);
    assert_eq!(oxinfer::cuda::card_held(), held);
    assert_eq!(run(&second), want);
    drop(second);
    assert_eq!(oxinfer::cuda::card_held(), 0);
    oxinfer::cuda::set_card(None, 0);
}
