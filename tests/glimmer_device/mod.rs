//! The body of `tests/cuda_glimmer.rs` and `tests/metal_glimmer.rs`: Muse Glimmer's tiny
//! model (`oxinfer::glimmer::tiny`, 64 wide, heads of 64) on the device against the CPU in
//! the same passes, in three checkpoints: bf16, bf16 with the NVFP4 release's activation
//! scales (the quantizer of the MLPs' inputs in the device's plans, whatever matrices the
//! device takes), and the NVFP4 layout itself.

use oxinfer::generate::TextLm;
use oxinfer::glimmer::tiny;
use oxinfer::model::{Model, Quant};
use oxinfer::safetensors::ModelFiles;
use serde_json::json;

/// What a checkpoint's passes must be on this device.
#[derive(Clone, Copy, PartialEq, Debug)]
#[allow(dead_code)]
pub enum Plans {
    /// The device's decode plans run (counted where the backend counts them).
    Device,
    /// No plan takes the checkpoint: whatever runs must still be the CPU's reply.
    Any,
}

/// Runs the three checkpoints under `name` (the test's directory): for each, a prompt of 96
/// tokens in one pass and in passes of 40, then 8 one-token steps, on the device and on the
/// CPU (`oxinfer::gpu::on_cpu`). The logits must agree within `tol` of their largest and
/// (`GLIMMER_DEVICE_REPORT=1`: the figures are printed and nothing is asserted)
/// every position's best token must be the same where `tol` is below 1e-3. `plans`: for bf16, the scales, NVFP4.
/// `before(i)` runs ahead of checkpoint `i`'s load (a device's switches).
pub fn run(name: &str, plans: [Plans; 3], tol: [f32; 3], before: &dyn Fn(usize)) {
    let base = oxinfer::testdir::path(name);
    let config = tiny::tiny_config(tiny::TINY_VOCAB, json!({}));
    let dirs = [base.join("bf16"), base.join("act"), base.join("nvfp4")];
    tiny::write_tiny(&dirs[0], &config).unwrap();
    tiny::write_tiny_act(&dirs[1], &config).unwrap();
    tiny::write_tiny_nvfp4(&dirs[2], &config).unwrap();
    let ids: Vec<u32> = (0..104u32).map(|i| (i * 37 + 5) % 250).collect();
    for (i, ((dir, plans), tol)) in dirs.iter().zip(plans).zip(tol).enumerate() {
        before(i);
        let what = dir.file_name().unwrap().to_str().unwrap();
        let files = ModelFiles::open(dir, true).unwrap();
        let m = Model::load(oxinfer::config::TextConfig::load(dir).unwrap(), &files, Quant::Bf16).unwrap();
        let (h, v) = (m.cfg.hidden_size, m.cfg.vocab_size);
        let pass = |chunk: usize| {
            let mut s = m.new_session();
            let mut out = Vec::new();
            for c in ids[..96].chunks(chunk) {
                let hs = TextLm::forward_hidden_mm(&m, &mut s, c, &[]);
                out.extend(TextLm::logits(&m, &hs, hs.len() / h));
            }
            for &t in &ids[96..] {
                out.extend(TextLm::forward(&m, &mut s, &[t]));
            }
            out
        };
        for chunk in [96usize, 40] {
            let cpu = oxinfer::gpu::on_cpu(|| pass(chunk));
            let before = oxinfer::gpu::device_passes();
            let dev = pass(chunk);
            let ran = oxinfer::gpu::device_passes().zip(before).map(|(a, b)| a - b);
            assert_eq!(dev.len(), cpu.len());
            let scale = cpu.iter().fold(0f32, |a, b| a.max(b.abs()));
            let diff = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            let (worst, steps) = (diff(&dev, &cpu), diff(&dev[96 * v..], &cpu[96 * v..]));
            let top = |x: &[f32]| -> Vec<u32> { x.chunks(v).map(oxinfer::sampler::argmax).collect() };
            let same = top(&dev).iter().zip(top(&cpu)).filter(|(a, b)| *a == b).count();
            eprintln!(
                "{what}, passes of {chunk}: logits within {worst:.2e} of the CPU's (the steps' within {steps:.2e}; up to {scale:.1}), {same}/{} best tokens, {ran:?} plan passes on the device",
                dev.len() / v
            );
            if std::env::var_os("GLIMMER_DEVICE_REPORT").is_some() {
                continue;
            }
            assert!(
                worst <= tol * scale,
                "{what}, passes of {chunk}: logits differ by {worst} (up to {scale})"
            );
            // (Within a half-precision tolerance a near tie may go the other way: the logits'
            // bound above is then the whole statement. Measured on an M3 Ultra: 103 of 104.)
            if tol < 1e-3 {
                assert_eq!(same, dev.len() / v, "{what}, passes of {chunk}: best tokens");
            }
            if plans == Plans::Device
                && let Some(n) = ran
            {
                assert!(n > 0, "{what}, passes of {chunk}: no pass ran as a plan on the device");
            }
        }
    }
}
