//! Isolated because the simulated faulty device affects the whole process.
#![cfg(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32"))))]
mod isolate;

use oxinfer::gpu::{Backend, GdnJob};

#[test]
fn a_failed_prompt_scan_leaves_the_old_state_for_the_host() {
    let Ok(be) = oxinfer::cuda::CudaBackend::new(0) else { return };
    let t = 128;
    let c = vec![0.125; t * 3 * 128];
    let ba = vec![0.25; 2 * t];
    let original = vec![0.25; 128 * 128];
    let mut state = original.clone();
    let mut out = vec![0.; t * 128];
    let mut job = GdnJob {
        c: &c,
        ba: &ba,
        state: &mut state,
        out: &mut out,
        t,
        nk: 1,
        nv: 1,
        hdk: 128,
        hdv: 128,
        tiled: false,
        decay_coef: &[-0.5],
        dt_bias: &[0.0],
    };
    assert!(be.gdn_rule(&mut job));
    assert_ne!(job.state, original);
    job.state.copy_from_slice(&original);
    oxinfer::gpu::inject_wrong(true);
    assert!(!be.gdn_rule(&mut job));
    oxinfer::gpu::inject_wrong(false);
    assert_eq!(job.state, original);
    // The failing path stays off for this backend.
    assert!(!be.gdn_rule(&mut job));
    assert_eq!(job.state, original);
}
