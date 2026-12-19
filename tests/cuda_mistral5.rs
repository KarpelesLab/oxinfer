//! Mistral 5 on CUDA, on a tiny random checkpoint wide enough for the device's products
//! (`oxinfer::mistral5::tiny`, 64 wide, MXFP4 experts): the family has no decode plan. A
//! prompt's passes send their matrix products to the device's GEMMs; one-token steps and the
//! passes of up to 7 tokens computed as steps send the trunk's to its matrix-vector kernels
//! (the routed experts too where the device reads the host's memory, a GB10; on a discrete
//! card they stay on the host). The device's prompt passes must agree with the
//! CPU's in the same chunks (an RTX 5080: the bits of the CPU's GEMM in passes of 8 tokens
//! or more; a GB10, whose experts are the device's in those passes too: within 1.6e-6; both
//! within 1.3e-5 of its one-token kernels in passes of 7), the steps too, a pass of 7
//! tokens and a step of several sessions (8 are one pass) must have the bits of the
//! device's one-token steps,
//! the multi-token prediction head's drafts must be the CPU's, and a reply through the
//! engine must not depend on the device.
//!
//! Skipped without an NVIDIA GPU. Its own test binary: it installs the process-wide GPU
//! backend and lowers its floors for a product (`OXINFER_CUDA_MIN_T`, `OXINFER_CUDA_MIN_FLOPS`,
//! `OXINFER_MISTRAL5_DEVICE_STEP_MIN`).

#![cfg(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32"))))]

mod isolate;

use oxinfer::engine::{Engine, EngineOptions};
use oxinfer::mistral5::{Mistral5Config, Mistral5Model, tiny};
use oxinfer::model::Quant;
use oxinfer::safetensors::ModelFiles;
use serde_json::json;

/// Submissions of a host pass's products the device ran so far (its GEMMs and its
/// matrix-vector rows).
fn launches() -> u64 {
    oxinfer::gpu::device_products().unwrap_or(0)
}

#[test]
fn mistral5_prompt_products_on_the_device() {
    // Every product of a pass of two tokens or more is the device's (the tiny model's are far
    // below the floor of a real one). Before any thread of the test reads the environment.
    // SAFETY: the only test of this binary, nothing else runs yet.
    unsafe {
        std::env::set_var("OXINFER_CUDA_MIN_T", "2");
        std::env::set_var("OXINFER_CUDA_MIN_FLOPS", "0");
        std::env::set_var("OXINFER_MISTRAL5_DEVICE_STEP_MIN", "0");
        std::env::set_var("OXINFER_MISTRAL5_DEVICE_INDEX", "1");
        std::env::set_var("OXINFER_MISTRAL5_DEVICE_INDEX_MIN", "0");
    }
    let pref = oxinfer::platform::DevicePref::Gpu(oxinfer::platform::GpuKind::Cuda);
    let Ok(Some(_)) = oxinfer::gpu::init(&oxinfer::platform::detect(), pref) else {
        eprintln!("no CUDA device: skipped");
        return;
    };
    let dir = oxinfer::testdir::path("cuda-mistral5");
    // Widths in multiples of the device's tiles of 64 outputs and 32 inputs.
    let mut p = tiny::tiny_params(
        tiny::TINY_VOCAB,
        json!({"dim": 64, "head_dim": 16, "hidden_dim": 128, "max_position_embeddings": 4096}),
    );
    p["moe"]["expert_hidden_dim"] = json!(128);
    p["moe"]["expert_latent_dim"] = json!(64);
    p["gdp"]["qk_head_dim"] = json!(32);
    p["gdp"]["v_head_dim"] = json!(32);
    let cfg: Mistral5Config = tiny::write_tiny(&dir, &p).unwrap();
    let files = ModelFiles::open(&dir, true).unwrap();
    let mut m = Mistral5Model::load(cfg, &files, Quant::Bf16).unwrap();
    m.load_mtp(&files).unwrap();
    let (h, v) = (m.cfg.dim, m.cfg.vocab_size);
    let ids: Vec<u32> = (0..96u32).map(|i| 40 + (i * 37 + 5) % 250).collect();
    let diff = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);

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
    for chunk in [80, 32, 7] {
        // The CPU's pass in the same chunks (a pass of 7 tokens or fewer takes the one-token
        // kernels, whose rounding is not a long pass's: not the device's doing).
        let before = launches();
        let cpu = oxinfer::gpu::on_cpu(|| run(chunk));
        assert_eq!(launches(), before, "the CPU's pass ran a product on the device");
        let scale = cpu.0.iter().fold(0f32, |a, b| a.max(b.abs()));
        let tol = 2e-2 * scale;
        let dev = run(chunk);
        let n = launches() - before;
        assert!(n > 0, "chunks of {chunk}: no product ran on the device");
        let (dp, ds) = (diff(&dev.0, &cpu.0), diff(&dev.1, &cpu.1));
        let other = dev.0.iter().zip(&cpu.0).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
        eprintln!(
            "chunks of {chunk}: prompt within {dp:.2e} ({other} of {} values other bits), steps within {ds:.2e} of the CPU's \
             (states up to {scale:.2}), {n} submissions",
            dev.0.len()
        );
        assert!(dp <= tol, "chunks of {chunk}: the prompt's states differ by {dp} (up to {scale})");
        assert!(ds <= tol, "chunks of {chunk}: the steps' states differ by {ds} (up to {scale})");
        assert_eq!(dev.0.len(), 80 * h);
        assert_eq!(dev.2, cpu.2, "chunks of {chunk}: the head's drafts");
        // The same best token at every position.
        let top = |hs: &[f32]| -> Vec<u32> { m.logits(hs, hs.len() / h).chunks(v).map(oxinfer::sampler::argmax).collect() };
        assert_eq!(top(&dev.1), top(&cpu.1), "chunks of {chunk}: the steps' best tokens");
    }
    // The steps are the device's: a one-token step runs products there, and none inside
    // `on_cpu`.
    let bits = |a: &[f32], b: &[f32]| a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits());
    let steps = |n: usize| {
        let mut s = m.new_session();
        let hs: Vec<f32> = ids[..n].iter().flat_map(|&t| m.forward_hidden(&mut s, &[t])).collect();
        (hs, s)
    };
    let before = launches();
    let (alone, _) = steps(14);
    assert!(launches() > before, "one-token steps ran no product on the device");
    // A pass of 7 tokens, and of 2 to 6, has the bits of its tokens' steps (each row of a
    // short pass is a launch row of its own), and so does what follows it.
    for k in 2..=7usize {
        let mut s = m.new_session();
        let mut hs = Vec::new();
        for c in ids[..14].chunks(k) {
            hs.extend(m.forward_hidden(&mut s, c));
        }
        assert!(bits(&hs, &alone), "passes of {k} tokens on the device are not their steps' bits");
    }
    // Several sessions' steps as one pass: each row its session's own step (2, 5, 8, 9 and
    // 16 sessions of other lengths; 8 are one pass, as wide as a submission of the device, 9
    // are passes of 5 and 4, 16 of 8 and 8).
    for n in [2usize, 5, 8, 9, 16] {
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
            "a step of {n} sessions on the device is not the sessions' own steps"
        );
    }
    // Several sessions' prompts as one pass (`forward_runs`: what requests that wait together
    // get): each session's states are its own pass's bits, and so is what follows.
    for lens in [
        vec![9usize, 20, 31],
        vec![40, 80, 33, 64],
        vec![8, 8],
        vec![12, 12, 12, 12, 12, 12, 12, 12, 12],
    ] {
        let prompt = |i: usize, n: usize| -> Vec<u32> { (0..n).map(|j| ids[(j + i * 11) % ids.len()]).collect() };
        let fresh = |i: usize| if i % 2 == 1 { steps(3 + i).1 } else { m.new_session() };
        let prompts: Vec<Vec<u32>> = lens.iter().enumerate().map(|(i, &n)| prompt(i, n)).collect();
        let mut alone: Vec<_> = (0..lens.len()).map(fresh).collect();
        let mut together: Vec<_> = (0..lens.len()).map(fresh).collect();
        let class = m.run_class(&together[0], lens[0]);
        assert!(class.is_some(), "a prompt of {} tokens on a CUDA device has no class", lens[0]);
        for (s, &n) in together.iter().zip(&lens) {
            assert_eq!(m.run_class(s, n), class, "prompts of {lens:?} tokens are not of one class");
        }
        let want: Vec<Vec<f32>> = alone.iter_mut().zip(&prompts).map(|(s, p)| m.forward_hidden(s, p)).collect();
        let before = launches();
        let mut rs: Vec<(&mut _, &[u32])> = together.iter_mut().zip(&prompts).map(|(s, p)| (s, &p[..])).collect();
        let got = m.forward_runs(&mut rs);
        assert!(launches() > before);
        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            assert!(
                bits(g, w),
                "prompts of {lens:?} tokens as one pass: prompt {i} is not its own pass's bits"
            );
        }
        for (i, (a, b)) in alone.iter_mut().zip(together.iter_mut()).enumerate() {
            assert_eq!(a.pos, b.pos);
            let drafts = (m.mtp_draft(a, ids[5], 3, &[]), m.mtp_draft(b, ids[5], 3, &[]));
            assert_eq!(drafts.0, drafts.1, "prompts of {lens:?}: the head's drafts after prompt {i}");
            let (x, y) = (m.forward_hidden(a, &ids[3..5]), m.forward_hidden(b, &ids[3..5]));
            assert!(
                bits(&x, &y),
                "prompts of {lens:?} tokens as one pass: what follows prompt {i} differs"
            );
        }
    }
    // A pass that is read alone has no class.
    assert_eq!(m.run_class(&m.new_session(), 7), None);
    assert_eq!(oxinfer::gpu::on_cpu(|| m.run_class(&m.new_session(), 40)), None);
    // The output projection of a step is the device's too, a row at a time.
    let l1: Vec<f32> = alone.chunks(h).take(5).flat_map(|r| m.logits(r, 1)).collect();
    assert!(bits(&m.logits(&alone[..5 * h], 5), &l1), "the logits of 5 rows are not each row's");
    drop(m);
    drop(files);

    // `--quant q8` and `q4`: a step's trunk products are the device's too (float32 sums over
    // the int8 and 4-bit blocks, where the host's kernels of a short pass round the
    // activations to int8: the two are that rounding apart), each row alone as in bf16.
    for quant in [Quant::Q8, Quant::Q4] {
        let files = ModelFiles::open(&dir, true).unwrap();
        let cfg = Mistral5Config::from_json(&p).unwrap();
        let m = Mistral5Model::load(cfg, &files, quant).unwrap();
        let run = |chunk: usize| {
            let mut s = m.new_session();
            ids[..21]
                .chunks(chunk)
                .flat_map(|c| m.forward_hidden(&mut s, c))
                .collect::<Vec<f32>>()
        };
        // Held against the prompt as one pass, whose products are float32 sums over the same
        // blocks on the device and on the host (a tiny random model's routes move with the
        // int8 rounding of the host's steps: those are not a measure).
        let whole = run(21);
        let cpu = oxinfer::gpu::on_cpu(|| run(21));
        let before = launches();
        let alone = run(1);
        let n = launches() - before;
        let scale = whole.iter().fold(0f32, |a, b| a.max(b.abs()));
        let (d, dc) = (diff(&alone, &whole), diff(&whole, &cpu));
        eprintln!(
            "{quant:?}: steps within {d:.2e} of the prompt in one pass, that within {dc:.2e} of the CPU's (states up to \
             {scale:.2}), {n} submissions"
        );
        assert!(n >= 21 * 4, "{quant:?}: {n} submissions for 21 steps: the trunk stayed on the host");
        assert!(d <= 2e-2 * scale, "{quant:?}: the steps differ by {d} (up to {scale})");
        for k in [2usize, 5, 7] {
            assert!(
                bits(&run(k), &alone),
                "{quant:?}: passes of {k} tokens on the device are not their steps' bits"
            );
        }
    }

    // A GGUF conversion, in both layouts: the trunk's matrices of a step go through the same
    // device kernels in the file's formats.
    {
        let gdir = oxinfer::testdir::path("cuda-mistral5-gguf");
        let mut gp = p.clone();
        gp["moe"]["experts_fake_quant"] = serde_json::Value::Null;
        tiny::write_tiny(&gdir, &gp).unwrap();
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
            let before = launches();
            let alone = run(1);
            let n = launches() - before;
            let cpu = oxinfer::gpu::on_cpu(|| run(1));
            let scale = whole.iter().fold(0f32, |a, b| a.max(b.abs()));
            let (d, dc) = (diff(&alone, &whole), diff(&alone, &cpu));
            eprintln!(
                "GGUF (fork {fork}): steps within {d:.2e} of the prompt in one pass, {dc:.2e} of the CPU's steps (states up \
                 to {scale:.2}), {n} submissions"
            );
            assert!(
                n >= 21 * 4,
                "GGUF (fork {fork}): {n} submissions for 21 steps: the trunk stayed on the host"
            );
            assert!(d <= 2e-2 * scale, "GGUF (fork {fork}): the steps differ by {d} (up to {scale})");
            for k in [2usize, 5, 7] {
                assert!(
                    bits(&run(k), &alone),
                    "GGUF (fork {fork}): passes of {k} tokens are not their steps' bits"
                );
            }
        }
        std::fs::remove_dir_all(&gdir).ok();
    }

    // The matrices a release stores FP8 scales for, held as FP8 (`TrunkMode::Fp8`): the
    // device reads them through its GGUF kernels, a prompt's passes and a step's rows alike.
    {
        use oxinfer::mistral5::{ExpertsMode, TrunkMode};
        let dir = oxinfer::testdir::path("cuda-mistral5-fp8");
        p["quantization"] = json!({"qformat_weight": "fp8_e4m3"});
        let cfg: Mistral5Config = tiny::write_tiny(&dir, &p).unwrap();
        let files = ModelFiles::open(&dir, true).unwrap();
        let m = Mistral5Model::load_as(cfg, &files, Quant::Bf16, ExpertsMode::InPlace, TrunkMode::Fp8).unwrap();
        let run = |chunk: usize| {
            let mut s = m.new_session();
            let hs: Vec<f32> = ids[..80].chunks(chunk).flat_map(|c| m.forward_hidden(&mut s, c)).collect();
            let steps: Vec<f32> = ids[80..].iter().flat_map(|&t| m.forward_hidden(&mut s, &[t])).collect();
            (hs, steps)
        };
        for chunk in [80usize, 7, 1] {
            let before = launches();
            let cpu = oxinfer::gpu::on_cpu(|| run(chunk));
            assert_eq!(launches(), before);
            let dev = run(chunk);
            assert!(launches() > before, "FP8, chunks of {chunk}: no product ran on the device");
            let scale = cpu.0.iter().fold(0f32, |a, b| a.max(b.abs()));
            let (dp, ds) = (diff(&dev.0, &cpu.0), diff(&dev.1, &cpu.1));
            eprintln!("FP8, chunks of {chunk}: prompt within {dp:.2e}, steps within {ds:.2e} of the CPU's (states up to {scale:.2})");
            assert!(
                dp <= 2e-2 * scale && ds <= 2e-2 * scale,
                "FP8, chunks of {chunk}: {dp} and {ds} from the CPU (up to {scale})"
            );
        }
        let alone = run(1);
        for k in [2usize, 5, 7] {
            assert!(
                bits(&run(k).0, &alone.0),
                "FP8: passes of {k} tokens on the device are not their steps' bits"
            );
        }
        drop(m);
        drop(files);
        std::fs::remove_dir_all(&dir).ok();
    }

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
    let before = launches();
    assert_eq!(reply(false), want, "the reply with the device");
    assert!(launches() > before, "the engine's prompt ran no product on the device");
    assert_eq!(reply(true), want, "the reply with the device and the MTP head");

    // Requests that come together: their prompts are read as rows of one pass
    // (`batch::prompt_run`), their last tokens as rows of one step, and each reply is the
    // one its request gets alone on the same server, bit for bit.
    {
        use oxinfer::batch::BatchOptions;
        use oxinfer::engine::{EnginePool, Message, Reply};
        let pool = |n: usize, prompt_rows: usize| {
            let mut o = EngineOptions::default();
            o.set("device", "cuda").unwrap();
            o.prompt_cache = None;
            let mut engine = Engine::load(dir.to_str().unwrap(), &o).unwrap();
            engine.config_mut().max_tokens = 8;
            engine.config_mut().logprobs = Some(32);
            let mut batch = BatchOptions::default();
            batch.prompt_rows = prompt_rows;
            EnginePool::new(engine, n, batch)
        };
        let steps = |r: &Reply| -> Vec<(u32, Vec<(u32, u32)>)> {
            r.tokens
                .iter()
                .zip(&r.logprobs)
                .map(|(&t, l)| (t, l.top.iter().map(|&(k, p)| (k, p.to_bits())).collect()))
                .collect()
        };
        fn quiet(_: &oxinfer::engine::Delta) -> oxinfer::generate::Flow {
            oxinfer::generate::Flow::Continue
        }
        let system = "You answer briefly and in plain words. ".repeat(2);
        let mut requests: Vec<Vec<Message>> = [
            "Name a famous library, and say where it stands.",
            "Which river runs through Paris? One word.",
            "What is a prime number? Say it in a few words.",
            "Name a tree that keeps its leaves in winter.",
        ]
        .iter()
        .map(|u| vec![Message::system(system.clone()), Message::user(*u)])
        .collect();
        for u in [
            "Tell me about the tides, in one line, and about the moon.",
            "How does bread rise? Answer in one short sentence.",
            "Count from one to five, slowly, in words, with commas.",
            "Why is the sky blue at noon and red in the evening?",
        ] {
            requests.push(vec![Message::user(u)]);
        }
        let n = requests.len();
        let alone: Vec<_> = {
            let p = pool(n, 0);
            requests
                .iter()
                .enumerate()
                .map(|(i, r)| steps(&p.slot(i).chat(r, &mut quiet).unwrap()))
                .collect()
        };
        assert!(alone.iter().all(|a| !a.is_empty()));
        for prompt_rows in [512usize, 100, 0] {
            let p = pool(n, prompt_rows);
            // (The model's turn is held until every request waits for it.)
            let held = oxinfer::batch::enter(p.group());
            let got: Vec<_> = std::thread::scope(|sc| {
                let hs: Vec<_> = requests
                    .iter()
                    .enumerate()
                    .map(|(i, r)| {
                        let p = &p;
                        sc.spawn(move || {
                            let r = p.slot(i).chat(r, &mut quiet).unwrap();
                            (steps(&r), r.stats.host.clone())
                        })
                    })
                    .collect();
                let t0 = std::time::Instant::now();
                while p.group().members() < n + 1 && t0.elapsed().as_secs() < 60 {
                    std::thread::sleep(std::time::Duration::from_millis(5));
                }
                while p.group().share().waiting() < n && t0.elapsed().as_secs() < 60 {
                    std::thread::sleep(std::time::Duration::from_millis(5));
                }
                drop(held);
                hs.into_iter().map(|h| h.join().unwrap()).collect()
            });
            for (i, (g, a)) in got.iter().zip(&alone).enumerate() {
                assert_eq!(g.1, None, "request {i} ran on the host");
                assert!(
                    g.0 == *a,
                    "prompt_rows {prompt_rows}: request {i}'s reply among others is not its reply alone\n alone {:?}\n among {:?}",
                    a.iter().map(|s| s.0).collect::<Vec<_>>(),
                    g.0.iter().map(|s| s.0).collect::<Vec<_>>()
                );
            }
            let st = p.group().stats();
            eprintln!("prompt_rows {prompt_rows}: {st:?}");
            if prompt_rows == 0 {
                assert_eq!(st.prompt_passes, 0, "{st:?}");
            } else {
                assert!(
                    st.prompt_runs >= 4 && st.prompt_widest >= 2,
                    "prompt_rows {prompt_rows}: the prompts were not read together: {st:?}"
                );
            }
        }
    }
    std::fs::remove_dir_all(&dir).ok();
}
