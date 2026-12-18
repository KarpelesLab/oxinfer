//! Mistral 5 on Metal, on a tiny random checkpoint wide enough for the device's products
//! (`oxinfer::mistral5::tiny`, 64 wide, MXFP4 experts): the family has no decode plan, so a
//! prompt's long passes send their matrix products to the device and one-token steps run on
//! the CPU. The device's prompt passes must agree with the CPU's in the same chunks (bit for
//! bit with float32 products: `gpu_exact`, and the family's default on a GPU without matrix
//! units; within the rounding of half-precision operands on one that has them), the steps
//! after a device prompt too, the multi-token prediction head's drafts must be the CPU's, and
//! a reply through the engine must not depend on the device.
//! (`tests/cuda_mistral5.rs` is the same on CUDA.)
//!
//! Its own test binary: it installs the process-wide GPU backend and lowers its floor for a
//! product (`OXINFER_METAL_MIN_T`).

#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

mod isolate;

use oxinfer::engine::{Engine, EngineOptions};
use oxinfer::mistral5::{Mistral5Config, Mistral5Model, tiny};
use oxinfer::model::Quant;
use oxinfer::safetensors::ModelFiles;
use serde_json::json;

/// A 24-bit BMP of a gradient.
#[cfg(feature = "media")]
fn bmp(path: &std::path::Path, w: usize, h: usize) {
    let row = (w * 3).next_multiple_of(4);
    let size = 54 + row * h;
    let mut b = Vec::with_capacity(size);
    b.extend_from_slice(b"BM");
    b.extend_from_slice(&(size as u32).to_le_bytes());
    b.extend_from_slice(&[0, 0, 0, 0]);
    b.extend_from_slice(&54u32.to_le_bytes());
    b.extend_from_slice(&40u32.to_le_bytes());
    b.extend_from_slice(&(w as i32).to_le_bytes());
    b.extend_from_slice(&(h as i32).to_le_bytes());
    b.extend_from_slice(&1u16.to_le_bytes());
    b.extend_from_slice(&24u16.to_le_bytes());
    b.extend_from_slice(&[0; 4]);
    b.extend_from_slice(&((row * h) as u32).to_le_bytes());
    b.extend_from_slice(&[0; 16]);
    for y in 0..h {
        for x in 0..w {
            b.extend_from_slice(&[(x * 13 + y * 7) as u8, (x * 39) as u8, (y * 11 + 5) as u8]);
        }
        b.resize(b.len() + row - w * 3, 0);
    }
    std::fs::write(path, b).unwrap();
}

fn submissions() -> u64 {
    oxinfer::gpu::active()
        .and_then(|b| b.stats())
        .and_then(|s| s.split(" submissions").next().and_then(|n| n.parse().ok()))
        .unwrap_or(0)
}

#[test]
fn mistral5_prompt_products_on_the_device() {
    // Every product of a pass of two tokens or more is the device's (the tiny model's are far
    // below the floor of a real one). Before any thread of the test reads the environment.
    // SAFETY: the only test of this binary, nothing else runs yet.
    unsafe {
        std::env::set_var("OXINFER_METAL_MIN_T", "2");
    }
    let pref = oxinfer::platform::DevicePref::Auto;
    let Ok(Some(_)) = oxinfer::gpu::init(&oxinfer::platform::detect(), pref) else {
        eprintln!("no GPU backend: skipped");
        return;
    };
    let dir = oxinfer::testdir::path("metal-mistral5");
    // Widths in multiples of the device's tiles of 64 outputs and 32 inputs.
    let mut p = tiny::tiny_params(
        tiny::TINY_VOCAB,
        json!({"dim": 64, "head_dim": 16, "hidden_dim": 128, "max_position_embeddings": 4096}),
    );
    p["moe"]["expert_hidden_dim"] = json!(128);
    p["moe"]["expert_latent_dim"] = json!(64);
    p["gdp"]["qk_head_dim"] = json!(32);
    p["gdp"]["v_head_dim"] = json!(32);
    // (A vision tower of the same widths, for its pass below.)
    let mut tower = tiny::tiny_vision();
    tower["hidden_size"] = json!(64);
    tower["intermediate_size"] = json!(128);
    p["vision_encoder"] = tower;
    let cfg: Mistral5Config = tiny::write_tiny(&dir, &p).unwrap();
    let files = ModelFiles::open(&dir, true).unwrap();
    #[cfg(feature = "media")]
    let h_text = cfg.dim;
    let diff = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
    // Whether the family's default products are float32 here (a GPU without matrix units, M1
    // to M4: `mistral5::gpu_exact`) or round their operands to half precision.
    let floats = oxinfer::gpu::metal_half_gemms_without_units();
    // (Quantized at the load too, as `--quant` does: the device reads those formats in place.)
    for quant in [Quant::Bf16, Quant::Q8, Quant::Q4] {
        let mut m = Mistral5Model::load(cfg.clone(), &files, quant).unwrap();
        m.load_mtp(&files).unwrap();
        let (h, v) = (m.cfg.dim, m.cfg.vocab_size);
        let ids: Vec<u32> = (0..96u32).map(|i| 40 + (i * 37 + 5) % 250).collect();

        // The prompt in one pass and in chunks, then steps and the head's drafts.
        let run = |chunk: usize| {
            let mut s = m.new_session();
            let mut hs = Vec::new();
            for c in ids[..80].chunks(chunk) {
                hs.extend(m.forward_hidden(&mut s, c));
            }
            let drafts = m.mtp_draft(&mut s, ids[80], 3, &[]);
            let mut steps = Vec::new();
            for &t in &ids[80..] {
                steps.extend(m.forward_hidden(&mut s, &[t]));
            }
            (hs, steps, drafts)
        };
        // The family's default products, then the float32 ones asked of every family (`gpu_exact`),
        // which are the CPU's GEMM bit for bit. The default ones are float32 too on a GPU without
        // matrix units (M1 to M4: `mistral5::gpu_exact`), and round their operands to half
        // precision on one that has them.
        for (asked, chunk) in [(false, 80), (false, 32), (false, 7), (true, 80), (true, 32), (true, 7)] {
            // (Quantized weights: the CPU's one-token kernels round a short pass's activations
            // to int8, so a short pass on the device, which only this test sends there, has
            // nothing to be held to.)
            if chunk <= 7 && quant != Quant::Bf16 {
                continue;
            }
            oxinfer::gpu::set_exact(asked);
            let exact = asked || floats;
            // The CPU's pass in the same chunks (a pass of 7 tokens or fewer takes the one-token
            // kernels, whose rounding is not a long pass's: not the device's doing).
            let before = submissions();
            let cpu = oxinfer::gpu::on_cpu(|| run(chunk));
            assert_eq!(submissions(), before, "the CPU's pass ran a product on the device");
            let scale = cpu.0.iter().fold(0f32, |a, b| a.max(b.abs()));
            let tol = if exact { 1e-4 } else { 2e-2 } * scale;
            let dev = run(chunk);
            let n = submissions() - before;
            assert!(n > 0, "chunks of {chunk}: no product ran on the device");
            let (dp, ds) = (diff(&dev.0, &cpu.0), diff(&dev.1, &cpu.1));
            let other = dev.0.iter().zip(&cpu.0).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
            eprintln!(
                "{quant:?}, gpu_exact {asked} (float32 products: {exact}), chunks of {chunk}: prompt within {dp:.2e} ({other} of {} values other bits), steps within {ds:.2e} of the CPU's \
             (states up to {scale:.2}), {n} submissions",
                dev.0.len()
            );
            assert!(dp <= tol, "chunks of {chunk}: the prompt's states differ by {dp} (up to {scale})");
            assert!(ds <= tol, "chunks of {chunk}: the steps' states differ by {ds} (up to {scale})");
            // (A pass of 7 tokens or fewer never goes to the device but here, and the CPU computes
            // it with its one-token kernels, whose sums are in another order.)
            if exact && chunk > 7 {
                assert_eq!(
                    other, 0,
                    "{quant:?}, chunks of {chunk}: the float32 products are not the CPU's bits"
                );
            }
            assert_eq!(dev.0.len(), 80 * h);
            assert_eq!(dev.2, cpu.2, "chunks of {chunk}: the head's drafts");
            // The same best token at every position.
            let top = |hs: &[f32]| -> Vec<u32> { m.logits(hs, hs.len() / h).chunks(v).map(oxinfer::sampler::argmax).collect() };
            assert_eq!(top(&dev.1), top(&cpu.1), "chunks of {chunk}: the steps' best tokens");
        }
        oxinfer::gpu::set_exact(false);
    }
    // A picture's soft tokens: the tower's products on the device as the model's own are.
    #[cfg(feature = "media")]
    {
        let pic = dir.join("pic.bmp");
        bmp(&pic, 24, 24);
        let pics = [pic];
        let soft = || {
            let req = oxinfer::mm::MmRequest::new(&dir, &pics, &[]);
            oxinfer::mm::prepare(&req, &files, h_text).unwrap().1.remove(0).emb
        };
        let cpu = oxinfer::gpu::on_cpu(soft);
        let before = submissions();
        let dev = soft();
        assert!(submissions() > before, "the tower ran no product on the device");
        let other = dev.iter().zip(&cpu).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
        let scale = cpu.iter().fold(0f32, |a, b| a.max(b.abs()));
        let d = diff(&dev, &cpu);
        eprintln!(
            "the tower: {} soft tokens within {d:.2e} of the CPU's ({other} of {} values other bits, up to {scale:.2})",
            dev.len() / h_text,
            dev.len()
        );
        assert!(d <= 2e-2 * scale, "the tower's soft tokens differ by {d} (up to {scale})");
        if floats {
            assert!(
                d <= 1e-4 * scale,
                "the tower's float32 products: {d} from the CPU's (up to {scale})"
            );
        }
    }
    drop(files);

    // Through the engine: the reply with the device is the reply without, plain and with the
    // head's rounds.
    // (The checkpoint above has the tiny tokenizer: `tekken.json` is beside it.)
    let reply = |mtp: bool| {
        let mut o = EngineOptions::default();
        o.prompt_cache = None;
        o.mtp = mtp;
        let mut e = Engine::load(dir.to_str().unwrap(), &o).unwrap();
        e.config_mut().max_tokens = 24;
        let text = "The river and the lantern. ".repeat(8);
        e.send(&text, &mut |_| oxinfer::generate::Flow::Continue).unwrap().tokens
    };
    let want = oxinfer::gpu::on_cpu(|| reply(false));
    assert!(!want.is_empty());
    let before = submissions();
    assert_eq!(reply(false), want, "the reply with the device");
    assert!(submissions() > before, "the engine's prompt ran no product on the device");
    assert_eq!(reply(true), want, "the reply with the device and the MTP head");
    std::fs::remove_dir_all(&dir).ok();
}
