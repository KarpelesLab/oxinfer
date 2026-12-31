//! Mistral 5 on Metal, on a tiny random checkpoint wide enough for the device's products
//! (`oxinfer::mistral5::tiny`, 64 wide, MXFP4 experts). A prompt's long passes send their
//! matrix products to the device's GEMMs; one-token steps, passes of up to 7 tokens and steps
//! of several sessions run as a few command buffers of the family's own (`mistral5_gpu.rs`:
//! the residual streams, the trunk's products and a release's routed experts on the device,
//! the recurrences and the attention on the host between them). The device's prompt passes
//! must agree with the CPU's in the same chunks (bit for bit with float32 products:
//! `gpu_exact`, and the family's default on a GPU without matrix units; within the rounding
//! of half-precision operands on one that has them), the steps within float32 rounding, a
//! pass of 2 to 7 tokens and a step of 2 to 16 sessions must have the bits of the device's
//! one-token steps, the multi-token prediction head's drafts must be the CPU's, and a reply
//! through the engine must not depend on the device.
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
    // (Mapped, as the engine opens a release: the device then reads the routed experts where
    // the file has them. Read into memory, they are the host's beside the device's products.)
    let mapped_files = ModelFiles::open(&dir, false).unwrap();
    for (quant, mapped) in [
        (Quant::Bf16, true),
        (Quant::Bf16, false),
        (Quant::Q8, true),
        (Quant::Q4, true),
        (Quant::Q4, false),
    ] {
        let files = if mapped { &mapped_files } else { &files };
        let mut m = Mistral5Model::load(cfg.clone(), files, quant).unwrap();
        m.load_mtp(files).unwrap();
        let (h, v) = (m.cfg.dim, m.cfg.vocab_size);
        let ids: Vec<u32> = (0..96u32).map(|i| 40 + (i * 37 + 5) % 250).collect();
        // Whether the device reads the release's routed experts in place (a mapped release on
        // a system with residency sets): its steps' and its prompt passes' are then its own.
        let device_experts =
            mapped && oxinfer::gpu::metal_residency() && std::env::var("OXINFER_MISTRAL5_DEVICE_EXPERTS").as_deref() != Ok("0");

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
            // (Quantized weights: the steps are float32 sums on the device and round their
            // activations to int8 on the CPU, which on a tiny random model moves the routes:
            // they are held to the prompt as one pass below.)
            if quant != Quant::Bf16 {
                continue;
            }
            assert!(ds <= tol, "chunks of {chunk}: the steps' states differ by {ds} (up to {scale})");
            // (A pass of 7 tokens or fewer never goes to the device but here, and the CPU computes
            // it with its one-token kernels, whose sums are in another order. So are the
            // device's sums of the routed experts it reads in place: float32, a rounding away.)
            let prompt_experts = device_experts && std::env::var("OXINFER_MISTRAL5_DEVICE_EXPERTS").as_deref() != Ok("steps");
            if exact && chunk > 7 && !prompt_experts {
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

        // The steps are the device's: a one-token step runs there, and none inside `on_cpu`.
        let bits = |a: &[f32], b: &[f32]| a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits());
        let steps = |n: usize| {
            let mut s = m.new_session();
            let hs: Vec<f32> = ids[..n].iter().flat_map(|&t| m.forward_hidden(&mut s, &[t])).collect();
            (hs, s)
        };
        let before = oxinfer::gpu::metal_passes();
        let (alone, _) = steps(21);
        let n = oxinfer::gpu::metal_passes() - before;
        // (4-bit weights with the routed experts on the host: the host's steps are the faster
        // ones, and the load says so.)
        if quant == Quant::Q4 && !device_experts {
            assert_eq!(
                n, 0,
                "{quant:?} (mapped: {mapped}): steps on the device with the experts on the host"
            );
            assert_eq!(m.metal_steps(), None);
            assert!(m.metal_note().is_some_and(|n| n.contains("the steps on the CPU")));
            continue;
        }
        assert!(n >= 21, "{quant:?}: {n} passes on the device for 21 one-token steps");
        // The routed experts are the device's where it reads them in place and keeps them
        // resident (a mapped release, a queue with residency sets), else the host's.
        assert_eq!(
            m.metal_steps(),
            Some(device_experts),
            "{quant:?} (mapped: {mapped}): where the routed experts run"
        );
        let before = oxinfer::gpu::metal_passes();
        let cpu = oxinfer::gpu::on_cpu(|| steps(21).0);
        assert_eq!(oxinfer::gpu::metal_passes(), before, "the CPU's steps ran on the device");
        // Held against the CPU's prompt in one pass, whose products are float32 sums as the
        // device's are (the host's steps on quantized weights round their activations to
        // int8: on this tiny random model that is 1e-1 of the states from the first tokens
        // on, and it moves a route within 20 tokens, as rounding in the last bits does once
        // here: the quantized steps are held to the pass on their first 8 tokens).
        let whole = oxinfer::gpu::on_cpu(|| {
            let mut s = m.new_session();
            m.forward_hidden(&mut s, &ids[..21])
        });
        let scale = whole.iter().fold(0f32, |a, b| a.max(b.abs()));
        let n = if quant == Quant::Bf16 { 21 } else { 8 } * h;
        let (d, dc) = (diff(&alone[..n], &whole[..n]), diff(&alone[..n], &cpu[..n]));
        eprintln!(
            "{quant:?} (mapped: {mapped}): {} steps on the device within {d:.2e} of the CPU's prompt in one pass, {dc:.2e} of the CPU's steps (states up to {scale:.2})",
            n / h
        );
        assert!(
            d <= 1e-4 * scale,
            "{quant:?}: the steps differ by {d} from the prompt in one pass (up to {scale})"
        );
        if quant == Quant::Bf16 {
            assert!(dc <= 1e-4 * scale, "the steps differ by {dc} from the CPU's (up to {scale})");
        }
        // A pass of 2 to 7 tokens has the bits of its tokens' steps, and so does what follows.
        for k in 2..=7usize {
            let mut s = m.new_session();
            let mut hs = Vec::new();
            for c in ids[..21].chunks(k) {
                hs.extend(m.forward_hidden(&mut s, c));
            }
            assert!(
                bits(&hs, &alone),
                "{quant:?}: passes of {k} tokens on the device are not their steps' bits"
            );
        }
        // Several sessions' steps as one pass: each row its session's own step (8 are one
        // pass, 9 are passes of 5 and 4, 16 of 8 and 8).
        for n in [2usize, 5, 7, 8, 9, 16] {
            let mut ss: Vec<_> = (0..n).map(|i| steps(1 + i % 4).1).collect();
            let toks: Vec<u32> = (0..n).map(|i| ids[20 + i]).collect();
            let want: Vec<f32> = ss
                .iter()
                .zip(&toks)
                .flat_map(|(s, &t)| m.forward_hidden(&mut s.clone(), &[t]))
                .collect();
            let mut refs: Vec<&mut _> = ss.iter_mut().collect();
            let got = m.forward_rows(&mut refs, &toks);
            assert!(
                bits(&got, &want),
                "{quant:?}: a step of {n} sessions on the device is not the sessions' own steps"
            );
        }
        // Eight sessions share one output projection. Advance them past
        // the tiny indexer's six-key cutoff to exercise the index keys
        // saved during dense steps, including rows of different lengths.
        {
            use oxinfer::generate::TextLm;
            let mut sessions: Vec<_> = (0..8).map(|i| steps(1 + i % 4).1).collect();
            let mut solo = sessions.clone();
            for t in 0..6 {
                let tokens = &ids[20 + 8 * t..28 + 8 * t];
                let mut refs: Vec<_> = sessions.iter_mut().collect();
                let logits = m.forward_batch(&mut refs, tokens);
                assert_eq!(logits.len(), solo.len());
                for (j, (s, row)) in solo.iter_mut().zip(&logits).enumerate() {
                    assert!(bits(row, &m.forward(s, &tokens[j..j + 1])), "{quant:?}: step {t}, session {j}");
                }
            }
        }
        // The output matrix of a step is the device's too, a row at a time.
        let l1: Vec<f32> = alone.chunks(h).take(5).flat_map(|r| m.logits(r, 1)).collect();
        assert!(
            bits(&m.logits(&alone[..5 * h], 5), &l1),
            "{quant:?}: the logits of 5 rows are not each row's"
        );
        // Going back inside a recorded pass and on from there: the bits of the steps.
        {
            use oxinfer::dspark::Target;
            let mut s = m.new_session();
            for c in ids[..8].chunks(4) {
                m.forward_hidden(&mut s, c);
            }
            let mut feats = Vec::new();
            m.forward_verify(&mut s, &ids[8..14], &[], &mut feats, false);
            Target::truncate(&m, &mut s, 11);
            let after: Vec<f32> = ids[11..21].iter().flat_map(|&t| m.forward_hidden(&mut s, &[t])).collect();
            assert!(
                bits(&after, &alone[11 * h..]),
                "{quant:?}: steps after going back inside a recorded pass"
            );
        }
        // The experts given back to the system in the middle of a reply (what memory pressure
        // does): the steps go on, the host's experts beside the device's part, within rounding
        // of the steps before.
        if m.metal_steps() == Some(true) {
            let mut s = m.new_session();
            let mut hs: Vec<f32> = ids[..10].iter().flat_map(|&t| m.forward_hidden(&mut s, &[t])).collect();
            assert!(!m.metal_give_back(false));
            assert_eq!(m.metal_steps(), Some(false), "{quant:?}: the experts were not given back");
            let before = oxinfer::gpu::metal_passes();
            hs.extend(ids[10..21].iter().flat_map(|&t| m.forward_hidden(&mut s, &[t])));
            assert!(oxinfer::gpu::metal_passes() - before >= 11, "{quant:?}: the steps left the device");
            assert!(
                bits(&hs[..10 * h], &alone[..10 * h]),
                "{quant:?}: the steps before the experts were given back"
            );
            let d = diff(&hs, &alone);
            eprintln!("{quant:?}: steps with the experts given back after 10 tokens within {d:.2e} of the steps with them");
            if quant == Quant::Bf16 {
                assert!(
                    d <= 1e-4 * scale,
                    "{quant:?}: steps after the experts were given back differ by {d}"
                );
            }
            assert!(m.metal_note().is_some_and(|n| n.contains("experts")));
            // And taken again once memory is free: the steps' bits as before.
            assert!(m.metal_give_back(true), "{quant:?}: the device did not take the experts again");
            assert_eq!(m.metal_steps(), Some(true));
            assert!(
                bits(&steps(21).0, &alone),
                "{quant:?}: the steps once the device has the experts again"
            );
        }
    }
    // A GGUF conversion, in both layouts: the steps are the device's in the file's formats,
    // its routed experts (ggml matrices) the host's beside them.
    {
        let gdir = oxinfer::testdir::path("metal-mistral5-gguf");
        let mut gp = p.clone();
        gp["moe"]["experts_fake_quant"] = serde_json::Value::Null;
        gp.as_object_mut().unwrap().remove("vision_encoder");
        tiny::write_tiny(&gdir, &gp).unwrap();
        let ids: Vec<u32> = (0..96u32).map(|i| 40 + (i * 37 + 5) % 250).collect();
        for fork in [false, true] {
            let path = gdir.join(if fork { "fork.gguf" } else { "pr.gguf" });
            tiny::write_tiny_gguf(&gdir, &path, fork).unwrap();
            let files = ModelFiles::open(&path, true).unwrap();
            let m = Mistral5Model::load(Mistral5Config::load(&path).unwrap(), &files, Quant::Bf16).unwrap();
            let run = |chunk: usize| {
                let mut s = m.new_session();
                ids[..21]
                    .chunks(chunk)
                    .flat_map(|c| m.forward_hidden(&mut s, c))
                    .collect::<Vec<f32>>()
            };
            let whole = run(21);
            let before = oxinfer::gpu::metal_passes();
            let alone = run(1);
            let n = oxinfer::gpu::metal_passes() - before;
            let scale = whole.iter().fold(0f32, |a, b| a.max(b.abs()));
            let d = diff(&alone, &whole);
            eprintln!("GGUF (fork {fork}): steps within {d:.2e} of the prompt in one pass (states up to {scale:.2}), {n} passes");
            assert!(n >= 21, "GGUF (fork {fork}): {n} passes on the device for 21 steps");
            assert!(d <= 2e-2 * scale, "GGUF (fork {fork}): the steps differ by {d} (up to {scale})");
            for k in [2usize, 5, 7] {
                let pass = run(k);
                assert!(
                    pass.iter().zip(&alone).all(|(x, y)| x.to_bits() == y.to_bits()),
                    "GGUF (fork {fork}): passes of {k} tokens are not their steps' bits"
                );
            }
        }
        std::fs::remove_dir_all(&gdir).ok();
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
