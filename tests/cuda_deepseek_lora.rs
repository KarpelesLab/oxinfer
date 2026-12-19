//! A LoRA adapter on DeepSeek V4.1 with a CUDA device, on a tiny random GGUF file
//! (`oxinfer::deepseek4::tiny`) and an adapter in the layout of AtomicChat's "Uncensored" one
//! (rank 1 on `attn_output_b`, `ffn_down_shexp`, every expert of `ffn_down_exps`, `engram_kv`;
//! plus the token embedding): the device computes the base products and the host adds the
//! adapter's updates, and the logits are those of the model with the updates merged into its
//! weights, which runs without any adapter code, for a prompt in one pass, in short passes and
//! in steps. At strength 0 the logits are the base model's on the same device, bit for bit.
//! Skipped without an NVIDIA GPU unless OXINFER_REQUIRE_CUDA=1.
//!
//! Its own test binary: it installs the process-wide GPU backend.

#![cfg(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32"))))]

mod isolate;

use oxinfer::config::DeepSeek4Config;
use oxinfer::deepseek4::{DeepSeek4Model, tiny};
use oxinfer::lora::{LoraSpec, attach_specs};
use oxinfer::model::Quant;
use oxinfer::safetensors::ModelFiles;

/// The logits after a 70-token prompt read in passes of `chunk`, and after each of four steps.
fn run(m: &DeepSeek4Model, chunk: usize) -> Vec<f32> {
    let v = m.cfg.vocab_size as u32;
    let ids: Vec<u32> = (0..70).map(|i| (i * 7 + 3) % v).collect();
    let mut s = m.new_session();
    let mut out = Vec::new();
    for c in ids.chunks(chunk) {
        out = m.forward(&mut s, c);
    }
    for t in [5u32, 17, 2, 9] {
        out.extend(m.forward(&mut s, &[t]));
    }
    out
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

#[test]
fn a_lora_on_the_device_matches_merged_weights() {
    let plat = oxinfer::platform::detect();
    let pref = oxinfer::platform::DevicePref::Gpu(oxinfer::platform::GpuKind::Cuda);
    let Ok(Some(_)) = oxinfer::gpu::init(&plat, pref) else {
        assert!(std::env::var_os("OXINFER_REQUIRE_CUDA").is_none_or(|v| v != "1"), "no CUDA device");
        eprintln!("no CUDA device: skipped");
        return;
    };
    let dir = oxinfer::testdir::path("cuda-deepseek-lora");
    let over = serde_json::json!({"hidden_size": 64, "moe_intermediate_size": 64, "q_lora_rank": 64});
    tiny::write_chat(&dir.join("ckpt"), true, over).unwrap();
    std::fs::create_dir_all(dir.join("gguf")).unwrap();
    let model = dir.join("gguf/Tiny-V41-F32.gguf");
    tiny::write_gguf(&dir.join("ckpt"), &model).unwrap();
    let ad = dir.join("Tiny-LoRA.gguf");
    let updates = tiny::write_lora(&model, &ad, "deepseek41").unwrap();
    let cfg = DeepSeek4Config::load(&model).unwrap();
    let files = ModelFiles::open(&model, true).unwrap();
    let load = || DeepSeek4Model::load(cfg.clone(), &files, Quant::Bf16).unwrap();
    let spec = [LoraSpec::new(&ad, 2.0)];
    let base = load();
    let mut adapted = load();
    let at = attach_specs(&mut adapted, &spec, &model, false).unwrap();
    assert_eq!(at[0].modules, updates);
    let mut merged = load();
    attach_specs(&mut merged, &spec, &model, true).unwrap();
    let diff = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
    for chunk in [70, 7, 1] {
        let want = run(&merged, chunk);
        let got = run(&adapted, chunk);
        let plain = run(&base, chunk);
        let scale = want.iter().fold(0f32, |a, b| a.max(b.abs()));
        let (d, moved) = (diff(&got, &want), diff(&plain, &want));
        eprintln!(
            "[passes of {chunk}: {d:.3e} from the merged model, the adapter moves the logits by {moved:.3e}, logits up to {scale:.3}]"
        );
        assert!(
            d <= 2e-2 * scale,
            "passes of {chunk}: {d} from the merged model (logits up to {scale})"
        );
        assert!(moved > 10.0 * d, "passes of {chunk}: the adapter moves the logits by {moved} only");
    }
    at[0].set_strength(0.0).unwrap();
    for chunk in [70, 7] {
        assert_eq!(
            bits(&run(&adapted, chunk)),
            bits(&run(&base, chunk)),
            "strength 0, passes of {chunk}"
        );
    }
    drop((base, adapted, merged));
    drop(files);
    std::fs::remove_dir_all(&dir).ok();
}
