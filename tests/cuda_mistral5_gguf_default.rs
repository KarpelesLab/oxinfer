//! The default for the routed experts of a Mistral 5 GGUF conversion on a CUDA device that
//! reads the host's memory (a DGX Spark): the device computes them in the steps and the short
//! passes, where the file is mapped, and a prompt's long passes leave them to the host's
//! grouped GEMM (`OXINFER_MISTRAL5_DEVICE_EXPERTS` unset; `tests/cuda_mistral5_gguf_experts.rs`
//! is the same with `all`, the device's in the long passes too).
//!
//! - a long pass locks nothing (its experts are the host's) and a step locks the experts it
//!   reads;
//! - the steps are those of the CPU over the same experts' values held in float32;
//! - a pass of up to 7 tokens has the bits of its tokens' steps, a step of several sessions
//!   those of each session's own, and several sessions' prompts as one pass those of each
//!   session's own pass, whatever was read before.
//!
//! On a card with memory of its own every expert stays on the host: nothing is locked, the
//! steps are the CPU's over the format, and the bit rules hold. Skipped without an NVIDIA
//! GPU. Its own test binary: the switch is read once a process.

#![cfg(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32"))))]

mod isolate;

use oxinfer::ggml::GgmlType;
use oxinfer::mistral5::{Mistral5Config, Mistral5Model, tiny};
use oxinfer::model::Quant;
use oxinfer::safetensors::ModelFiles;
use serde_json::json;

fn bits(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

fn diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max)
}

#[test]
fn mistral5_gguf_experts_by_default() {
    // SAFETY: the only test of this binary, nothing else runs yet.
    unsafe {
        std::env::remove_var("OXINFER_MISTRAL5_DEVICE_EXPERTS");
        std::env::set_var("OXINFER_CUDA_MIN_T", "2");
        std::env::set_var("OXINFER_CUDA_MIN_FLOPS", "0");
        std::env::set_var("OXINFER_MISTRAL5_DEVICE_STEP_MIN", "0");
        // (The locks are this test's to count: none taken ahead on another thread.)
        std::env::set_var("OXINFER_MISTRAL5_PRELOCK", "0");
    }
    let pref = oxinfer::platform::DevicePref::Gpu(oxinfer::platform::GpuKind::Cuda);
    let Ok(Some(be)) = oxinfer::gpu::init(&oxinfer::platform::detect(), pref) else {
        eprintln!("no CUDA device: skipped");
        return;
    };
    let dir = oxinfer::testdir::path("cuda-mistral5-gguf-default");
    let ids: Vec<u32> = (0..96u32).map(|i| 40 + (i * 37 + 5) % 250).collect();
    for kind in [GgmlType::Q4_K, GgmlType::Q8_0] {
        let in_place = be.takes_inplace(kind, 256);
        eprintln!("{kind}: the device reads the experts in place: {in_place}");
        let mut p = tiny::tiny_params(
            tiny::TINY_VOCAB,
            json!({"dim": 64, "head_dim": 16, "hidden_dim": 128, "max_position_embeddings": 4096}),
        );
        p["moe"]["expert_hidden_dim"] = json!(256);
        p["moe"]["expert_latent_dim"] = json!(256);
        p["moe"]["experts_fake_quant"] = serde_json::Value::Null;
        p["gdp"]["qk_head_dim"] = json!(32);
        p["gdp"]["v_head_dim"] = json!(32);
        let _ = std::fs::remove_dir_all(&dir);
        tiny::write_tiny(&dir, &p).unwrap();
        let path = dir.join(format!("experts-{kind}.gguf"));
        tiny::write_tiny_gguf_as(&dir, &path, false, Some(kind)).unwrap();
        let files = ModelFiles::open(&path, true).unwrap();
        let m = Mistral5Model::load(Mistral5Config::load(&path).unwrap(), &files, Quant::Bf16).unwrap();
        let h = m.cfg.dim;
        let run = |chunk: usize, n: usize| {
            let mut s = m.new_session();
            ids[..n]
                .chunks(chunk)
                .flat_map(|c| m.forward_hidden(&mut s, c))
                .collect::<Vec<f32>>()
        };
        // A long pass first: its experts are the host's, so nothing is locked for it.
        assert_eq!(be.locked_inplace(), 0, "{kind}: locked before a pass");
        let whole = run(40, 80);
        assert!(whole.iter().all(|x| x.is_finite()));
        assert_eq!(
            be.locked_inplace(),
            0,
            "{kind}: a long pass locked experts: the device computed them"
        );
        assert!(bits(&run(40, 80), &whole), "{kind}: a long pass is not the same twice");
        // The steps: the device's where it reads the experts.
        let alone = run(1, 21);
        let locked = be.locked_inplace();
        assert_eq!(locked > 0, in_place, "{kind}: {locked} bytes locked after the steps");
        let reference = if in_place {
            // The CPU over the same values held in float32 (the device rounds nothing).
            let plain = dir.join(format!("experts-{kind}-f32.gguf"));
            tiny::write_tiny_gguf_dequantized(&dir, &plain, false, kind).unwrap();
            let files = ModelFiles::open(&plain, true).unwrap();
            let m = Mistral5Model::load(Mistral5Config::load(&plain).unwrap(), &files, Quant::Bf16).unwrap();
            oxinfer::gpu::on_cpu(|| {
                let mut s = m.new_session();
                ids[..21].iter().flat_map(|&t| m.forward_hidden(&mut s, &[t])).collect::<Vec<f32>>()
            })
        } else {
            // The host's kernels over the format, as on the CPU.
            oxinfer::gpu::on_cpu(|| run(1, 21))
        };
        let scale = reference.iter().fold(0f32, |a, b| a.max(b.abs()));
        let d = diff(&alone, &reference);
        let limit = 3e-3 * scale;
        eprintln!("{kind}: steps within {d:.2e} of the CPU's (states up to {scale:.2}, limit {limit:.2e}), {locked} bytes locked");
        assert!(d <= limit, "{kind}: the steps differ from the CPU's by {d} (limit {limit})");
        // The long pass after the steps is the one before them: what the steps locked does
        // not move its experts to the device.
        assert!(bits(&run(40, 80), &whole), "{kind}: a long pass changed once experts were locked");
        // Passes of up to 7 tokens are their tokens' steps.
        for k in [2usize, 5, 7] {
            assert!(bits(&run(k, 21), &alone), "{kind}: passes of {k} tokens are not their steps' bits");
        }
        // Several sessions' steps as one pass, and several sessions' prompts as one pass.
        for n in [2usize, 5, 9] {
            let fresh = || -> Vec<_> {
                (0..n)
                    .map(|i| {
                        let mut s = m.new_session();
                        m.forward_hidden(&mut s, &ids[..1 + i % 4]);
                        s
                    })
                    .collect()
            };
            let (mut a, mut b) = (fresh(), fresh());
            let toks: Vec<u32> = (0..n).map(|i| ids[20 + i]).collect();
            let want: Vec<f32> = a.iter_mut().zip(&toks).flat_map(|(s, &t)| m.forward_hidden(s, &[t])).collect();
            let mut refs: Vec<&mut _> = b.iter_mut().collect();
            assert!(
                bits(&m.forward_rows(&mut refs, &toks), &want),
                "{kind}: a step of {n} sessions is not the sessions' own steps"
            );
            let prompts: Vec<Vec<u32>> = (0..n)
                .map(|i| (0..9 + 7 * i).map(|j| ids[(j + i * 11) % ids.len()]).collect())
                .collect();
            let want: Vec<Vec<f32>> = a.iter_mut().zip(&prompts).map(|(s, p)| m.forward_hidden(s, p)).collect();
            let mut rs: Vec<(&mut _, &[u32])> = b.iter_mut().zip(&prompts).map(|(s, p)| (s, &p[..])).collect();
            for (i, (g, w)) in m.forward_runs(&mut rs).iter().zip(&want).enumerate() {
                assert_eq!(g.len(), prompts[i].len() * h);
                assert!(bits(g, w), "{kind}: {n} prompts as one pass: prompt {i} is not its own pass's bits");
            }
        }
        drop(m);
        assert_eq!(be.locked_inplace(), 0, "{kind}: locked memory left after the model");
    }
}
