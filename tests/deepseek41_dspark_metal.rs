//! DeepSeek V4.1 with its DSpark draft on the Metal decode path, on tiny random checkpoints
//! (`oxinfer::deepseek4::tiny::write_v41` at the GPU kernels' sizes, `write_draft`): the draft's
//! target features come from the GPU pass that verifies a round, so greedy decoding with the
//! draft gives the tokens of plain greedy decoding on the device (chained passes); a verification
//! pass has the logits of one-token steps bit for bit and the CPU's features; a decoder cut back
//! to a checkpoint decodes as a fresh one. And several sessions decoding at once (their steps
//! batched on the device) each get the tokens they get alone.
//!
//! Its own test binary: it installs the process-wide GPU backend.

#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

mod isolate;

use oxinfer::deepseek4::DeepSeek4Model;
use oxinfer::dspark::{Dspark, DsparkDecoder, DsparkOptions, Target};
use oxinfer::generate::{self, Flow};
use oxinfer::model::Quant;
use oxinfer::safetensors::ModelFiles;
use oxinfer::sampler::Sampler;

fn toks(n: usize, seed: usize, v: usize) -> Vec<u32> {
    (0..n).map(|i| ((i * 7 + seed * 11 + i / 5) % v) as u32).collect()
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn rel(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    let scale = b.iter().fold(0f32, |m, v| m.max(v.abs()));
    a.iter().zip(b).fold(0f32, |m, (x, y)| m.max((x - y).abs())) / scale
}

fn options(k: usize) -> DsparkOptions {
    let mut o = DsparkOptions::default();
    o.draft_tokens = k;
    o.cost_aware = false;
    o
}

#[test]
fn deepseek41_tiny_dspark_on_the_gpu() {
    let plat = oxinfer::platform::detect();
    let Ok(Some(_)) = oxinfer::gpu::init(&plat, oxinfer::platform::DevicePref::Auto) else {
        eprintln!("[no GPU backend: skipped]");
        return;
    };
    // The sizes the decode kernels are built for: 512-wide heads, 32 indexer heads of 128.
    let over = serde_json::json!({
        "hidden_size": 256, "num_attention_heads": 8, "head_dim": 512, "qk_rope_head_dim": 64,
        "q_lora_rank": 64, "o_lora_rank": 64, "n_routed_experts": 8,
        "moe_intermediate_size": 64, "index_n_heads": 32, "index_head_dim": 128,
        "engram_head_dim": 16, "sliding_window": 4,
    });
    let dir = std::env::temp_dir().join(format!("oxinfer-ds41-dspark-metal-{}", std::process::id()));
    let cfg = oxinfer::deepseek4::tiny::write_v41(&dir, over).unwrap();
    let path = dir.join("Tiny-DSpark.gguf");
    oxinfer::deepseek4::tiny::write_draft(&path, &cfg, 3, 5).unwrap();
    let files: &'static ModelFiles = Box::leak(Box::new(ModelFiles::open(&dir, true).unwrap()));
    let df: &'static ModelFiles = Box::leak(Box::new(ModelFiles::open(&path, true).unwrap()));
    let (h, v) = (cfg.hidden_size, cfg.vocab_size);
    let load = || DeepSeek4Model::load(cfg.clone(), files, Quant::Bf16).unwrap();
    // The CPU's reference: a model that only ever runs without the backend.
    let (m, mc) = (load(), oxinfer::gpu::on_cpu(load));
    let d = Dspark::load(&path, df, h, v, Quant::Bf16).unwrap();
    std::fs::remove_dir_all(&dir).ok();
    let layers = d.cfg.target_layers.clone();
    let ids = toks(40, 2, v);

    // A verification pass on the device: the logits of one-token steps, bit for bit, and the
    // features of the CPU path.
    let prefilled = |m: &DeepSeek4Model| {
        let mut s = m.new_session();
        generate::prefill(m, &mut s, &ids, 16, &[]);
        s
    };
    let seq = toks(5, 9, v);
    let (mut a, mut b) = (prefilled(&m), prefilled(&m));
    let mut feats = Vec::new();
    let lg = m.forward_verify(&mut a, &seq, &layers, &mut feats, false);
    let mut steps = Vec::new();
    for &t in &seq {
        steps.extend(m.forward(&mut b, &[t]));
    }
    assert_eq!(bits(&lg), bits(&steps), "a verification pass against one-token steps");
    let (cl, cf) = oxinfer::gpu::on_cpu(|| {
        let mut c = prefilled(&mc);
        let mut f = Vec::new();
        let l = mc.forward_verify(&mut c, &seq, &layers, &mut f, false);
        (l, f)
    });
    let (rl, rf) = (rel(&lg, &cl), rel(&feats, &cf));
    eprintln!("[DeepSeek V4.1 tiny: a verification pass on the GPU against the CPU: logits {rl:.1e}, target features {rf:.1e}]");
    if rl == 0.0 && rf == 0.0 {
        // The CPU's values bit for bit: the decode plan declined (it needs the queue's residency
        // set, which the paravirtual GPU of CI's macOS virtual machines lacks) and the model ran
        // on the CPU. The lib's `deepseek41_gpu` tests assert the plan on devices that have one.
        eprintln!("[the DeepSeek V4.1 GPU decode did not run on this device: skipped]");
        return;
    }
    assert!(rl < 1e-3 && rf < 1e-3, "logits {rl}, features {rf}");
    // A one-token pass with features (the step after a prefill).
    let mut f1 = Vec::new();
    let h1 = m.forward_feats(&mut a, &[7], &[], &layers, &mut f1);
    let mut b1 = Vec::new();
    let hb = m.forward_feats(&mut b, &[7], &[], &[], &mut b1);
    assert_eq!(bits(&h1), bits(&hb));
    assert_eq!(f1.len(), layers.len() * h);

    // Plain greedy decoding on the device (chained passes).
    let n = 60;
    let mut sp = Sampler::new(0.0, 0, 1.0, 1);
    let mut ps = m.new_session();
    let hs = generate::prefill(&m, &mut ps, &ids, 16, &[]);
    let first = m.logits(&hs[hs.len() - h..], 1);
    let plain = generate::decode(&m, &mut ps, first, &mut sp, &[], n, &mut |_| Flow::Continue);
    assert_eq!(plain.tokens.len(), n);
    // With the draft, every draft length.
    for k in [1, 2, d.cfg.max_draft()] {
        let mut dec = DsparkDecoder::new(&m, &d, options(k));
        let lg = dec.prefill(&ids, 16);
        let spec = generate::decode_rounds(&mut dec, &lg, &mut sp, &[], n, &mut |_| Flow::Continue);
        assert_eq!(spec.tokens, plain.tokens, "{k} drafts");
        assert!(dec.stats.drafted > 0, "{k} drafts: none made");
        eprintln!(
            "[DeepSeek V4.1 tiny DSpark on the GPU, {k} drafts: {} rounds, {} of {} drafts accepted, the plain greedy tokens]",
            dec.stats.rounds, dec.stats.accepted, dec.stats.drafted
        );
    }

    // A decoder that took a checkpoint, decoded far past it and went back decodes as a fresh one.
    let c = 24;
    let next = toks(12, 5, v);
    let run = |dec: &mut DsparkDecoder<DeepSeek4Model>, t: &[u32], n: usize| {
        let lg = dec.prefill(t, 16);
        let mut sp = Sampler::new(0.0, 0, 1.0, 1);
        generate::decode_rounds(dec, &lg, &mut sp, &[], n, &mut |_| Flow::Continue).tokens
    };
    let mut a = DsparkDecoder::new(&m, &d, options(3));
    drop(a.prefill(&ids[..c], 16));
    a.checkpoint(2);
    assert!(a.has_checkpoint(c));
    run(&mut a, &ids[c..], 200);
    assert_eq!(a.reachable(c), c);
    a.cut_to(c).unwrap();
    let mut b = DsparkDecoder::new(&m, &d, options(3));
    drop(b.prefill(&ids[..c], 16));
    assert_eq!(run(&mut a, &next, 40), run(&mut b, &next, 40), "after the checkpoint");
}

/// Four conversations decoding at once on one model: their plain decode steps run as batched
/// steps (`oxinfer::batch`, one pass on the device with a row a session), and each gets the
/// tokens it gets alone (greedy passes chained on the device), prompts of different lengths.
/// Where the decode plan declines, the steps run on the CPU one after the other and the same
/// holds.
#[test]
fn deepseek41_tiny_concurrent_sessions_on_the_gpu() {
    let plat = oxinfer::platform::detect();
    let Ok(Some(_)) = oxinfer::gpu::init(&plat, oxinfer::platform::DevicePref::Auto) else {
        eprintln!("[no GPU backend: skipped]");
        return;
    };
    let over = serde_json::json!({
        "hidden_size": 256, "num_attention_heads": 8, "head_dim": 512, "qk_rope_head_dim": 64,
        "q_lora_rank": 64, "o_lora_rank": 64, "n_routed_experts": 8,
        "moe_intermediate_size": 64, "index_n_heads": 32, "index_head_dim": 128,
        "engram_head_dim": 16, "sliding_window": 4,
    });
    let dir = std::env::temp_dir().join(format!("oxinfer-ds41-batch-metal-{}", std::process::id()));
    let cfg = oxinfer::deepseek4::tiny::write_v41(&dir, over).unwrap();
    let files = ModelFiles::open(&dir, true).unwrap();
    std::fs::remove_dir_all(&dir).ok();
    let (h, v) = (cfg.hidden_size, cfg.vocab_size);
    let m = DeepSeek4Model::load(cfg, &files, Quant::Bf16).unwrap();
    let n = 48;
    let prompts: Vec<Vec<u32>> = (0..4).map(|k| toks(17 + 9 * k, k + 1, v)).collect();
    let run = |ids: &[u32]| {
        let mut s = m.new_session();
        let hs = generate::prefill(&m, &mut s, ids, 16, &[]);
        let first = m.logits(&hs[hs.len() - h..], 1);
        let mut sp = Sampler::new(0.0, 0, 1.0, 1);
        generate::decode(&m, &mut s, first, &mut sp, &[], n, &mut |_| Flow::Continue).tokens
    };
    let alone: Vec<Vec<u32>> = prompts.iter().map(|p| run(p)).collect();
    let group = oxinfer::batch::Group::new(oxinfer::batch::BatchOptions::default());
    let start = std::sync::Barrier::new(prompts.len());
    let together: Vec<Vec<u32>> = std::thread::scope(|sc| {
        let hs: Vec<_> = prompts
            .iter()
            .map(|p| {
                let (group, start, run) = (&group, &start, &run);
                sc.spawn(move || {
                    start.wait();
                    let _member = oxinfer::batch::enter(group);
                    run(p)
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    for (k, (a, b)) in alone.iter().zip(&together).enumerate() {
        assert_eq!(a.len(), n);
        assert_eq!(a, b, "conversation {k}");
    }
    let st = group.stats();
    eprintln!(
        "[DeepSeek V4.1 tiny, 4 conversations at once: {} batched steps of {:.1} rows, each conversation's own tokens]",
        st.batches,
        st.rows as f64 / st.batches.max(1) as f64
    );
}
