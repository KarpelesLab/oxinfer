//! Qwen4 (Qwen4-Exp's graph) decoding on CUDA, on the tiny random checkpoint in the release's
//! layout (`qwen::tiny::write_qwen4`): the decode plans take the hyper-connections, the n-gram
//! gate and conv, the QSA indexer (keys, block selection) and its sparse attention, the routed and
//! the gated shared experts. One-token steps and multi-token passes on the device give the CPU
//! path's logits (to f32 rounding: the prompt is past the QSA budget, so the steps attend
//! sparsely), and MTP speculative decoding on the device gives plain greedy decoding's tokens, its
//! draft layer's rows on the device the CPU path's.
//! The same with a loop adapter (`oxinfer::qwen4_loop`, `qwen::tiny::write_qwen4_loop`: six
//! layers, three of them run three times, LoopCD-Hidden on): the plans take the passes' own
//! caches, the workspace entry, the cross-pass mixers. Skipped without an NVIDIA GPU.
//!
//! Its own test binary: it installs the process-wide GPU backend.

#![cfg(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32"))))]

mod isolate;

use oxinfer::model::Quant;
use oxinfer::qwen::QwenModel;
use oxinfer::safetensors::ModelFiles;
use oxinfer::sampler::argmax;

/// The largest difference between `a` and `b` relative to `a`'s largest magnitude.
fn rel(a: &[f32], b: &[f32]) -> f32 {
    let scale = a.iter().fold(0f32, |m, v| m.max(v.abs()));
    a.iter().zip(b).fold(0f32, |m, (p, q)| m.max((p - q).abs())) / scale
}

/// Whether `a`'s argmax is ahead of the runner-up by more than `margin` of its largest magnitude
/// (else two near-tied logits may swap between two correct paths).
fn clear(a: &[f32], margin: f32) -> bool {
    let scale = a.iter().fold(0f32, |m, v| m.max(v.abs()));
    let mut s: Vec<f32> = a.to_vec();
    s.sort_by(|x, y| y.total_cmp(x));
    s[0] - s[1] > margin * scale
}

#[test]
fn qwen4_decodes_on_the_device() {
    let plat = oxinfer::platform::detect();
    let pref = oxinfer::platform::DevicePref::Gpu(oxinfer::platform::GpuKind::Cuda);
    let Ok(Some(_)) = oxinfer::gpu::init(&plat, pref) else {
        eprintln!("no CUDA device: skipped");
        return;
    };
    let dir = oxinfer::testdir::path("cuda-qwen4");
    oxinfer::qwen::tiny::write_qwen4(&dir, false).unwrap();
    let files = ModelFiles::open(&dir, true).unwrap();
    let cfg = oxinfer::config::QwenConfig::load(&dir).unwrap();
    let m = QwenModel::load(cfg, &files, Quant::Bf16).unwrap();
    check(&m, &files, "base", true);
    // A runtime LoRA adapter on the device's side paths (the matvecs' and the routed experts'),
    // on a model loaded again (its plans are built with the adapter in them).
    drop(m);
    let cfg = oxinfer::config::QwenConfig::load(&dir).unwrap();
    let mut m = QwenModel::load(cfg, &files, Quant::Bf16).unwrap();
    let ad = tiny_qwen4_adapter(&dir);
    let spec = oxinfer::lora::LoraSpec::new(ad, 1.0);
    let att = oxinfer::lora::attach_specs(&mut m, &[spec], &dir, false).unwrap();
    assert!(att[0].modules > 0, "the adapter attached nothing");
    check(&m, &files, "LoRA", true);
    // The adapter changes the logits (the device steps above ran its updates).
    let mut s = m.new_session();
    let with = m.forward(&mut s, &[1, 2, 3]);
    att[0].set_strength(0.0).unwrap();
    let mut s = m.new_session();
    let without = m.forward(&mut s, &[1, 2, 3]);
    assert!(rel(&with, &without) > 1e-2, "the adapter changes nothing");
    std::fs::remove_dir_all(&dir).unwrap();

    // Looped: Gated DeltaNet, Gated DeltaNet, QSA, Gated DeltaNet, QSA, Gated DeltaNet; layers 2
    // to 4 three times, mixers before 2 and 4.
    let dir = oxinfer::testdir::path("cuda-qwen4-loop");
    let (g, a) = ("linear_attention", "full_attention");
    oxinfer::qwen::tiny::write_qwen4_layers(&dir, false, &[g, g, a, g, a, g]).unwrap();
    let ck = dir.join("loop").join(oxinfer::qwen4_loop::CKPT);
    oxinfer::qwen::tiny::write_qwen4_loop(&ck, (2, 5), &[2, 4], 0.15).unwrap();
    let files = ModelFiles::open(&dir, true).unwrap();
    let cfg = oxinfer::config::QwenConfig::load(&dir).unwrap();
    let mut m = QwenModel::load(cfg, &files, Quant::Bf16).unwrap();
    m.attach_loop(&ck, &Default::default()).unwrap();
    assert_eq!(m.loop_adapter().map(|l| (l.depth, l.cd_omega())), Some((3, 0.15)));
    check(&m, &files, "looped", true);
    std::fs::remove_dir_all(&dir).unwrap();
}

fn lcg(s: &mut u64) -> f32 {
    *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    ((*s >> 40) as f32 / (1u64 << 24) as f32) - 0.5
}

/// A random PEFT adapter (f32 safetensors) for `write_qwen4`'s model in `dir`: rank 2 on the
/// attention's query and output, the Gated DeltaNet's z and output, the shared expert's gate and
/// (gated) down, the n-gram block's value projection, and the routed experts (one module per
/// expert: gate / up on the first layer, down on every layer), and the LM head.
fn tiny_qwen4_adapter(dir: &std::path::Path) -> std::path::PathBuf {
    let ad = dir.join("adapter");
    std::fs::create_dir_all(&ad).unwrap();
    let (h, heads, hd, nv, dv, mi, ne, e, r) = (128usize, 4usize, 64usize, 4usize, 32usize, 64usize, 4usize, 128usize, 2usize);
    let mut seed = 5u64;
    let mut t: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
    let mut pair = |name: String, n_out: usize, n_in: usize| {
        let a: Vec<f32> = (0..r * n_in).map(|_| lcg(&mut seed) * 2.0 / (n_in as f32).sqrt()).collect();
        let b: Vec<f32> = (0..n_out * r).map(|_| lcg(&mut seed) * 0.2).collect();
        t.push((format!("base_model.model.{name}.lora_A.weight"), vec![r, n_in], a));
        t.push((format!("base_model.model.{name}.lora_B.weight"), vec![n_out, r], b));
    };
    for (l, ty) in oxinfer::qwen::tiny::QWEN4_LAYERS.iter().enumerate() {
        let p = format!("model.language_model.layers.{l}.");
        if *ty == "full_attention" {
            pair(format!("{p}self_attn.q_proj"), 2 * heads * hd, h);
            pair(format!("{p}self_attn.o_proj"), h, heads * hd);
        } else {
            pair(format!("{p}linear_attn.in_proj_z"), nv * dv, h);
            pair(format!("{p}linear_attn.out_proj"), h, nv * dv);
        }
        if l == 1 {
            pair(format!("{p}ple.value_proj"), h, e);
        }
        pair(format!("{p}mlp.shared_expert.gate_proj"), mi, h);
        pair(format!("{p}mlp.shared_expert.down_proj"), h, mi);
        for x in 0..ne {
            if l == 0 {
                pair(format!("{p}mlp.experts.{x}.gate_proj"), mi, h);
                pair(format!("{p}mlp.experts.{x}.up_proj"), mi, h);
            }
            pair(format!("{p}mlp.experts.{x}.down_proj"), h, mi);
        }
    }
    // The LM head, which the MTP layer's drafts read too.
    pair("lm_head".into(), oxinfer::qwen::tiny::VOCAB, h);
    let mut header = serde_json::Map::new();
    let mut data = Vec::new();
    for (name, shape, vals) in &t {
        let start = data.len();
        for v in vals {
            data.extend_from_slice(&v.to_le_bytes());
        }
        header.insert(
            name.clone(),
            serde_json::json!({ "dtype": "F32", "shape": shape, "data_offsets": [start, data.len()] }),
        );
    }
    let mut json = serde_json::to_vec(&header).unwrap();
    while !json.len().is_multiple_of(8) {
        json.push(b' ');
    }
    let mut out = (json.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(&json);
    out.extend_from_slice(&data);
    std::fs::write(ad.join("adapter_model.safetensors"), out).unwrap();
    let cfg = serde_json::json!({ "peft_type": "LORA", "r": r, "lora_alpha": 2 * r, "target_modules": ["q_proj"] });
    std::fs::write(ad.join("adapter_config.json"), serde_json::to_vec(&cfg).unwrap()).unwrap();
    ad
}

/// One-token steps, multi-token passes, the prefill plan and (with `mtp`) MTP on the device
/// against the CPU.
fn check(m: &QwenModel, files: &ModelFiles, what: &str, mtp: bool) {
    // Past the indexer's budget of 8 tokens (2 blocks of 4), across an EOS (the n-grams restart).
    let mut prompt: Vec<u32> = (0..37u32).map(|i| (i * 37 + 5) % 256).collect();
    prompt[9] = oxinfer::qwen::tiny::SPECIAL_BASE;
    let n = 24;
    let tol = 2e-3;

    // The CPU path: the prompt, then greedy one-token steps.
    let (cpu, cpu_toks, cpu_prompt) = oxinfer::gpu::on_cpu(|| {
        let mut s = m.new_session();
        let mut l = m.forward(&mut s, &prompt);
        let first = l.clone();
        let (mut ls, mut ts) = (Vec::new(), Vec::new());
        for _ in 0..n {
            let t = argmax(&l);
            ts.push(t);
            l = m.forward(&mut s, &[t]);
            ls.push(l.clone());
        }
        (ls, ts, first)
    });

    // One-token steps on the device's decode plan (the prompt on the CPU path), the same tokens.
    let mut s = m.new_session();
    oxinfer::gpu::on_cpu(|| m.forward(&mut s, &prompt));
    for (i, &t) in cpu_toks.iter().enumerate() {
        let (_, l) = m.gpu_verify_hidden(&mut s, &[t], false).expect("a one-token step on the device");
        let e = rel(&cpu[i], &l);
        assert!(
            e <= tol,
            "{what}, step {i}: logits differ from the CPU path's by {e:.2e} of their largest"
        );
        if clear(&cpu[i], 2.0 * tol) {
            assert_eq!(argmax(&l), argmax(&cpu[i]), "{what}, step {i}: greedy token");
        }
    }

    // Multi-token passes (speculative verification): each token's logits are its CPU step's.
    let mut s = m.new_session();
    oxinfer::gpu::on_cpu(|| m.forward(&mut s, &prompt));
    let mut i = 0;
    for len in [5usize, 1, 8, 3, 7] {
        let toks = &cpu_toks[i..i + len];
        let (_, l) = m.gpu_verify_hidden(&mut s, toks, false).expect("a multi-token pass on the device");
        let v = l.len() / len;
        for j in 0..len {
            let e = rel(&cpu[i + j], &l[j * v..(j + 1) * v]);
            assert!(e <= tol, "{what}, pass of {len} at {i}, token {j}: logits differ by {e:.2e}");
        }
        i += len;
    }

    // The prompt on the device's prefill plan (in steps of 16: across a step, past the budget).
    let mut s = m.new_session();
    let mut l = Vec::new();
    for c in prompt.chunks(16) {
        l = m.forward(&mut s, c);
    }
    let e = rel(&cpu_prompt, &l);
    assert!(e <= tol, "{what}: the prompt's logits differ from the CPU path's by {e:.2e}");

    if !mtp {
        return;
    }
    // Plain decoding (the model's own choice of path) and MTP speculative decoding: the same
    // greedy tokens.
    let mut s = m.new_session();
    let mut l = m.forward(&mut s, &prompt);
    let mut plain = Vec::with_capacity(n);
    for _ in 0..n {
        let t = argmax(&l);
        plain.push(t);
        l = m.forward(&mut s, &[t]);
    }
    let mtp = m.load_mtp(files).unwrap();
    let mut opts = oxinfer::qwen_mtp::MtpOptions::default();
    opts.draft_tokens = 3;
    opts.stop = Vec::new();
    // Every row the MTP layer runs on its device plan also runs on its CPU path (the same cache
    // and input): the layer's output streams and the head's logits agree.
    oxinfer::qwen_mtp::set_device_check(true);
    let mut d = oxinfer::qwen_mtp::MtpDecoder::new(m, &mtp, opts);
    let l0 = d.prefill(&prompt, 512);
    let mut g = oxinfer::sampler::Sampler::new(0.0, 0, 1.0, 1);
    let mut out = vec![argmax(&l0)];
    d.push(out[0]);
    while out.len() < n {
        out.extend(d.step(&mut g, n - out.len()));
    }
    out.truncate(n);
    let (rows, worst) = oxinfer::qwen_mtp::device_check_worst();
    oxinfer::qwen_mtp::set_device_check(false);
    assert_eq!(out, plain, "{what}: MTP on the device: the plain greedy tokens");
    assert!(rows >= n / 2, "{what}: {rows} MTP rows ran on the device");
    assert!(worst <= tol, "{what}: MTP rows on the device differ from the CPU's by {worst:.2e}");
}

/// Multi-token passes (speculative verification) against one-token steps, both on the device,
/// with the weights in bf16 and in oxinfer's own Q8 and Q4 formats (the multi-token matvecs read
/// each weight once for all the pass's tokens, `dmvk*` in `cuda_decode.cu`): every token's logits
/// are its one-token step's, bit for bit. A pass whose length came before runs as a CUDA graph
/// (recorded at its second use, replayed after; the one-token steps from their second on), so
/// the lengths repeat: the graphs' logits are the launches' op by op, bit for bit.
#[test]
fn qwen4_multi_token_passes_give_one_token_steps_logits() {
    let plat = oxinfer::platform::detect();
    let pref = oxinfer::platform::DevicePref::Gpu(oxinfer::platform::GpuKind::Cuda);
    let Ok(Some(_)) = oxinfer::gpu::init(&plat, pref) else {
        eprintln!("no CUDA device: skipped");
        return;
    };
    let dir = oxinfer::testdir::path("cuda-qwen4-mt");
    oxinfer::qwen::tiny::write_qwen4(&dir, false).unwrap();
    let files = ModelFiles::open(&dir, true).unwrap();
    let prompt: Vec<u32> = (0..37u32).map(|i| (i * 37 + 5) % 256).collect();
    let lens = [2usize, 3, 4, 5, 6, 7, 2, 3, 3, 3, 4, 4, 2];
    let n = lens.iter().sum();
    for quant in [Quant::Bf16, Quant::Q8, Quant::Q4] {
        let cfg = oxinfer::config::QwenConfig::load(&dir).unwrap();
        let m = QwenModel::load(cfg, &files, quant).unwrap();
        // One-token steps on the device, greedy (the prompt on the CPU path).
        let mut s = m.new_session();
        let mut l = oxinfer::gpu::on_cpu(|| m.forward(&mut s, &prompt));
        let (mut toks, mut one) = (Vec::new(), Vec::new());
        for _ in 0..n {
            let t = argmax(&l);
            toks.push(t);
            l = m.gpu_verify_hidden(&mut s, &[t], false).expect("a one-token step on the device").1;
            one.push(l.clone());
        }
        // The same tokens in passes of 2 to 7.
        let mut s = m.new_session();
        oxinfer::gpu::on_cpu(|| m.forward(&mut s, &prompt));
        let mut i = 0;
        for len in lens {
            let (_, l) = m
                .gpu_verify_hidden(&mut s, &toks[i..i + len], false)
                .expect("a multi-token pass on the device");
            let v = l.len() / len;
            for j in 0..len {
                let same = l[j * v..(j + 1) * v]
                    .iter()
                    .zip(&one[i + j])
                    .all(|(p, q)| p.to_bits() == q.to_bits());
                assert!(same, "{quant:?}, pass of {len} at {i}, token {j}: not the one-token step's logits");
            }
            i += len;
        }
        rewinds(&m, &mut s_new(&m, &prompt), &toks, &one, &format!("{quant:?}"));
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A session after `prompt` on the CPU path.
fn s_new(m: &QwenModel, prompt: &[u32]) -> oxinfer::qwen::QwenSession {
    let mut s = m.new_session();
    oxinfer::gpu::on_cpu(|| m.forward(&mut s, prompt));
    s
}

/// Rejected drafts: passes on the device of `keep` of the greedy tokens `toks` then wrong ones,
/// cut back to the first `keep` (the recurrent states from before the pass restored on the device
/// and the kept tokens replayed; the states then go down to the host behind its back). Every kept
/// token's logits, the next pass's first among them, are its one-token step's (`one`) bit for
/// bit, and so are those of a copy of the session made right after a rewind (its states the
/// host's).
fn rewinds(m: &QwenModel, s: &mut oxinfer::qwen::QwenSession, toks: &[u32], one: &[Vec<f32>], what: &str) {
    let vocab = one[0].len() as u32;
    let same = |a: &[f32], b: &[f32]| a.iter().zip(b).all(|(p, q)| p.to_bits() == q.to_bits());
    let mut i = 0;
    for (len, keep) in [(2usize, 1usize), (4, 2), (3, 1), (5, 3), (2, 1), (4, 1), (3, 2)] {
        if i + keep >= toks.len() {
            break;
        }
        let mut seq = toks[i..i + keep].to_vec();
        seq.extend((0..len - keep).map(|j| (toks[i + keep] + 1 + j as u32) % vocab));
        let pos = s.pos;
        let (_, l) = m.gpu_verify_hidden(s, &seq, false).expect("a multi-token pass on the device");
        let v = l.len() / len;
        for j in 0..keep {
            assert!(
                same(&l[j * v..(j + 1) * v], &one[i + j]),
                "{what}, rewound pass of {len} (keeping {keep}) at {i}, token {j}: not the one-token step's logits"
            );
        }
        s.rewind(pos + keep).unwrap();
        i += keep;
        if i == 4 {
            // The host's states right after the rewind: a copy of the session has no device
            // state, so its step starts from them.
            let mut c = s.clone();
            let (_, lc) = m
                .gpu_verify_hidden(&mut c, &[toks[i]], false)
                .expect("a one-token step on the device");
            assert!(same(&lc, &one[i]), "{what}: after a rewind, the host's states are not the device's");
        }
    }
    // And one-token steps after the last rewind.
    for (j, &t) in toks.iter().enumerate().skip(i).take(3) {
        let (_, l) = m.gpu_verify_hidden(s, &[t], false).expect("a one-token step on the device");
        assert!(
            same(&l, &one[j]),
            "{what}: one-token step {j} after the rewinds: not the one-token step's logits"
        );
    }
}

/// The same on a GGUF build of Qwen4-35B-A3B (`OXINFER_TEST_QWEN4`: its path; skipped without
/// it): the routed experts read as stored, grouped by expert across a pass's tokens (`mvxg_K`,
/// `mvxsg_K` in `inkling_cuda.cu`), give every token its one-token step's logits bit for bit, also
/// after rewinds.
#[test]
fn qwen4_gguf_multi_token_passes_and_rewinds() {
    let Some(path) = std::env::var_os("OXINFER_TEST_QWEN4") else {
        eprintln!("OXINFER_TEST_QWEN4 not set: skipped");
        return;
    };
    let plat = oxinfer::platform::detect();
    let pref = oxinfer::platform::DevicePref::Gpu(oxinfer::platform::GpuKind::Cuda);
    let Ok(Some(_)) = oxinfer::gpu::init(&plat, pref) else {
        eprintln!("no CUDA device: skipped");
        return;
    };
    // (The precise prompt on the device, for the comparison with the CPU at the end: a routed
    // model's prefill plans follow the process's prefill GEMM.)
    oxinfer::kernels::set_prefill_gemm(oxinfer::kernels::PrefillGemm::Exact);
    let dir = oxinfer::engine::resolve_model(path.to_str().unwrap(), None).unwrap();
    let dir = std::path::Path::new(&dir);
    let prompt: Vec<u32> = oxinfer::engine::load_tokenizer(dir)
        .unwrap()
        .encode(
            "Write a short story about a lighthouse keeper who finds a message in a bottle.",
            false,
        )
        .unwrap()
        .get_ids()
        .to_vec();
    let cfg = oxinfer::config::QwenConfig::load(dir).unwrap();
    let files = ModelFiles::open(dir, false).unwrap();
    let m = QwenModel::load(cfg, &files, Quant::Bf16).unwrap();
    // (Lengths that come again: their later passes run as graphs.)
    let lens = [2usize, 3, 4, 5, 8, 2, 3, 3, 3, 4, 4];
    let n = lens.iter().sum();
    let start = |m: &QwenModel| {
        let mut s = m.new_session();
        let l = m.forward(&mut s, &prompt);
        (s, l)
    };
    let (mut s, mut l) = start(&m);
    let (mut toks, mut one) = (Vec::new(), Vec::new());
    for _ in 0..n {
        let t = argmax(&l);
        toks.push(t);
        l = m.gpu_verify_hidden(&mut s, &[t], false).expect("a one-token step on the device").1;
        one.push(l.clone());
    }
    let (mut s, _) = start(&m);
    let mut i = 0;
    for len in lens {
        let (_, l) = m
            .gpu_verify_hidden(&mut s, &toks[i..i + len], false)
            .expect("a multi-token pass on the device");
        let v = l.len() / len;
        for j in 0..len {
            let same = l[j * v..(j + 1) * v]
                .iter()
                .zip(&one[i + j])
                .all(|(p, q)| p.to_bits() == q.to_bits());
            assert!(same, "pass of {len} at {i}, token {j}: not the one-token step's logits");
        }
        i += len;
    }
    let (mut s, _) = start(&m);
    rewinds(&m, &mut s, &toks, &one, "GGUF");
    drop(s);

    // The device's rounding is the CPU's (the activations in the same int8 planes, the prompt's
    // attention with its operands as two f16 halves): the logits of the prompt and of the steps
    // over the same tokens stay near the CPU's. With one plane and f16 attention, as before,
    // they are 0.9 to 1.8 apart on the median step and the routers pick other experts
    // (docs/qwen4.md). The median, since a router's near tie may still fall the other way on a
    // step or two.
    let cpu = oxinfer::gpu::on_cpu(|| {
        let mut s = m.new_session();
        let mut ls = vec![m.forward(&mut s, &prompt)];
        for &t in &toks {
            ls.push(m.forward(&mut s, &[t]));
        }
        ls
    });
    let (_, first) = start(&m);
    let mut d: Vec<f32> = std::iter::once(&first)
        .chain(&one)
        .zip(&cpu)
        .map(|(a, b)| a.iter().zip(b).fold(0f32, |m, (p, q)| m.max((p - q).abs())))
        .collect();
    d.sort_by(f32::total_cmp);
    let (median, worst) = (d[d.len() / 2], d[d.len() - 1]);
    eprintln!("GGUF: logits from the CPU's: median {median:.4}, largest {worst:.4}");
    assert!(median < 0.1, "the device's logits are {median} from the CPU's on the median step");

    // A prompt long enough for a prefill plan, on the precise prompt kernels (asked for above:
    // the device's default prompt keeps one plane and f16 attention, which is 1 or more from
    // the CPU here): the logits after it and after 12 steps, against the CPU's.
    let long: Vec<u32> = prompt.iter().cycle().take(8 * prompt.len()).copied().collect();
    let run = |m: &QwenModel| {
        let mut s = m.new_session();
        let mut ls = vec![m.forward(&mut s, &long)];
        for &t in &toks[..12] {
            ls.push(m.forward(&mut s, &[t]));
        }
        ls
    };
    let (cpu, dev) = (oxinfer::gpu::on_cpu(|| run(&m)), run(&m));
    let mut d: Vec<f32> = dev
        .iter()
        .zip(&cpu)
        .map(|(a, b)| a.iter().zip(b).fold(0f32, |m, (p, q)| m.max((p - q).abs())))
        .collect();
    let after = d[0];
    d.sort_by(f32::total_cmp);
    let median = d[d.len() / 2];
    eprintln!(
        "GGUF, {} prompt tokens: logits from the CPU's: after the prompt {after:.4}, median {median:.4}",
        long.len()
    );
    assert!(
        median < 0.1,
        "after a long prompt the device's logits are {median} from the CPU's on the median step"
    );
}

/// The server's concurrent requests (`QwenModel::forward_batch`, the multi-token plan's
/// `step_rows_capture`): one token of each of several sessions as rows of one device step
/// against each session's own one-token device steps. Six sessions at different positions (two
/// short of the indexer's budget, the others attending sparsely; one across an EOS, where the
/// n-grams restart), a set of them that changes from step to step, then the same four for five
/// steps (the step's CUDA graph: recorded at their second step, replayed after), another set,
/// one-token steps of two of the four and the four again (their graph, after steps it did not
/// see), then one-token steps again on the sessions the rows advanced; the base model and the
/// looped one (its passes' own caches), bf16, Q8 and Q4 weights. The logits and the residual
/// streams the MTP head reads are bit for bit the one-token steps', and the device took every
/// batched step. On GB10 also cross the 8-, 16- and 32-row boundaries,
/// capturing and replaying a full 32-row step before splitting into two groups.
#[test]
fn qwen4_batched_rows_match_one_token_steps() {
    let plat = oxinfer::platform::detect();
    let pref = oxinfer::platform::DevicePref::Gpu(oxinfer::platform::GpuKind::Cuda);
    let Ok(Some(be)) = oxinfer::gpu::init(&plat, pref) else {
        eprintln!("no CUDA device: skipped");
        return;
    };
    let wide = be.wide_qwen4_rows() && !oxinfer::batch::fast_for(16);
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
    let (g, a) = ("linear_attention", "full_attention");
    for (what, layers, looped) in [
        ("base", oxinfer::qwen::tiny::QWEN4_LAYERS.to_vec(), false),
        ("looped", vec![g, g, a, g, a, g], true),
    ] {
        let dir = oxinfer::testdir::path(&format!("cuda-qwen4-rows-{what}"));
        oxinfer::qwen::tiny::write_qwen4_layers(&dir, false, &layers).unwrap();
        let ck = dir.join("loop").join(oxinfer::qwen4_loop::CKPT);
        if looped {
            oxinfer::qwen::tiny::write_qwen4_loop(&ck, (2, 5), &[2, 4], 0.15).unwrap();
        }
        let files = ModelFiles::open(&dir, true).unwrap();
        for quant in [Quant::Bf16, Quant::Q8, Quant::Q4] {
            let cfg = oxinfer::config::QwenConfig::load(&dir).unwrap();
            let mut m = QwenModel::load(cfg, &files, quant).unwrap();
            if looped {
                m.attach_loop(&ck, &Default::default()).unwrap();
            }
            let mut lens = vec![3usize, 6, 17, 37, 61, 130];
            if wide {
                lens.extend(7..34);
            }
            let mut alone = Vec::new();
            let mut toks: Vec<u32> = Vec::new();
            for (i, &n) in lens.iter().enumerate() {
                let mut prompt: Vec<u32> = (0..n as u32).map(|j| (j * 97 + 13 * i as u32 + 5) % 256).collect();
                if i == 3 {
                    prompt[30] = oxinfer::qwen::tiny::SPECIAL_BASE;
                }
                let mut s = m.new_session();
                let l = m.forward(&mut s, &prompt);
                toks.push(argmax(&l));
                alone.push(s);
            }
            let mut batch = alone.clone();
            let steps = if wide { 32 } else { 25 };
            let mut expected_steps = 0;
            let before = QwenModel::gpu_row_steps();
            for step in 0..steps {
                // Three or four of the sessions a step, all six once, two once; then the same
                // four, but for a step of two others and a step two of the four take alone.
                let live: Vec<usize> = match step {
                    5 => (0..6).collect(),
                    6 if wide => (0..9).collect(),
                    7 | 8 | 10 if wide => (0..16).collect(),
                    11 if wide => (0..17).collect(),
                    9 => vec![1, 4],
                    13..=17 | 20 | 21 => vec![0, 2, 3, 5],
                    18 => vec![1, 4],
                    19 => vec![0, 3],
                    25..=27 => (0..32).collect(),
                    28 | 31 => (0..33).collect(),
                    29 => (0..17).collect(),
                    30 => (0..16).collect(),
                    _ => (0..6).filter(|j| (step * 5 + j * 3) % 7 < 4).collect(),
                };
                let ts: Vec<u32> = live.iter().map(|&j| toks[j]).collect();
                let want: Vec<Vec<f32>> = live.iter().map(|&j| m.forward(&mut alone[j], &[toks[j]])).collect();
                let got: Vec<Vec<f32>> = if (step < 22 && step != 19) || (25..=30).contains(&step) {
                    expected_steps += if live.len() > 32 { 2 } else { 1 };
                    let mut refs: Vec<_> = batch
                        .iter_mut()
                        .enumerate()
                        .filter(|(j, _)| live.contains(j))
                        .map(|(_, s)| s)
                        .collect();
                    // (Every other step with the rows the other way round, as the server's
                    // come in the order their requests asked: the same sessions' graph.)
                    if step % 2 == 1 {
                        refs.reverse();
                        let ts: Vec<u32> = ts.iter().rev().copied().collect();
                        let mut got = m.forward_batch(&mut refs, &ts);
                        got.reverse();
                        got
                    } else {
                        m.forward_batch(&mut refs, &ts)
                    }
                } else {
                    // A session goes from rows back to its own steps.
                    live.iter().map(|&j| m.forward(&mut batch[j], &[toks[j]])).collect()
                };
                for (k, &j) in live.iter().enumerate() {
                    assert_eq!(bits(&got[k]), bits(&want[k]), "{what} {quant:?}, step {step}, session {j}: logits");
                    assert_eq!(
                        bits(m.mtp_hidden(&batch[j], &[])),
                        bits(m.mtp_hidden(&alone[j], &[])),
                        "{what} {quant:?}, step {step}, session {j}: the residual streams"
                    );
                    assert!(!m.mtp_hidden(&batch[j], &[]).is_empty());
                    toks[j] = argmax(&want[k]);
                }
            }
            assert_eq!(
                QwenModel::gpu_row_steps() - before,
                expected_steps,
                "{what} {quant:?}: batched steps the device took as rows"
            );
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
