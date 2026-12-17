//! One-token decoding on Metal after contexts long enough that the attention splits each head's
//! keys over threadgroups and the last of them merges the others' partial results in the same
//! dispatch (`dec_attv_*` of the GPU decode plans, `ink_attv` of Inkling-2's engine): the
//! partials must be visible to it (device-coherent), or it merges stale ones. A tiny random
//! Inkling-2 in the Metal engine's shapes, decoded on the device after a 640-token prompt,
//! against the same checkpoint on the CPU.
//!
//! Its own test binary: it installs the process-wide GPU backend.

#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

mod isolate;

use oxinfer::inkling::{Inkling2Config, Inkling2Model};
use oxinfer::model::Quant;
use oxinfer::safetensors::ModelFiles;

fn tokens(n: usize, salt: usize) -> Vec<u32> {
    (0..n).map(|i| ((i * 37 + salt * 11) % 250) as u32).collect()
}

/// Max |a - b| over the largest magnitude of `b`.
fn rel(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    let scale = b.iter().fold(0f32, |m, v| m.max(v.abs()));
    a.iter().zip(b).fold(0f32, |m, (x, y)| m.max((x - y).abs())) / scale
}

#[test]
fn inkling_device_decoding_after_long_prompt_matches_cpu() {
    let plat = oxinfer::platform::detect();
    let Ok(Some(_)) = oxinfer::gpu::init(&plat, oxinfer::platform::DevicePref::Auto) else {
        eprintln!("[no GPU backend: skipped]");
        return;
    };
    let dir = std::env::temp_dir().join(format!("oxinfer-metal-split-ink-{}", std::process::id()));
    oxinfer::inkling::tiny::write_tiny_metal(&dir, 7).unwrap();
    let files: &'static ModelFiles = Box::leak(Box::new(ModelFiles::open(&dir, true).unwrap()));
    let load = || Inkling2Model::load(Inkling2Config::load(&dir).unwrap(), files, Quant::Bf16).unwrap();
    // (The CPU's model never sees the backend: its device is decided at its first pass.)
    let (dev, cpu) = (load(), load());
    let t = tokens(680, 4);
    // (In passes of 16: a longer pass runs on the host where the GPU has no matrix units.)
    let mut d = dev.new_session();
    for c in t[..640].chunks(16) {
        dev.forward(&mut d, c);
    }
    if !d.on_device() {
        eprintln!("[no Inkling-2 device engine here: skipped]");
        return;
    }
    let mut c = cpu.new_session();
    oxinfer::gpu::on_cpu(|| {
        for p in t[..640].chunks(16) {
            cpu.forward(&mut c, p);
        }
    });
    let mut worst = 0f32;
    for (i, &tok) in t[640..].iter().enumerate() {
        let a = dev.forward(&mut d, &[tok]);
        let b = oxinfer::gpu::on_cpu(|| cpu.forward(&mut c, &[tok]));
        assert!(d.on_device() && !c.on_device());
        let r = rel(&a, &b);
        worst = worst.max(r);
        assert!(r < 2e-3, "step {i}: {r} of the logits' scale");
    }
    eprintln!("[Inkling-2 decoding on Metal after 640 tokens against the CPU: {worst:.1e} of the logits' scale]");
    std::fs::remove_dir_all(&dir).ok();
}
