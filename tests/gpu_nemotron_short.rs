//! Nemotron-H's prompt passes of 2 to 31 tokens on a GPU (Metal and CUDA: the devices whose
//! plans take its Mamba-2 blocks), on the tiny random checkpoint (`nemotron::tiny`): such a pass (a short
//! next turn, a question after a system prompt the session holds, the end of a prompt after a
//! cut) runs on the device's prompt plan as a longer one does, where the host read it until
//! December 2026, and with `prompt_reuse=exact`, the default, a reply after it has the bits of
//! the reply of a session that held nothing: the same request again, another question after
//! the same system prompt, a next turn and the one after.
//!
//! Skipped where the device has no plan for the model (Vulkan: the passes are the host's
//! whatever their length) and without a GPU.
//!
//! Its own test binary: it installs the process-wide GPU backend.

#![cfg(all(feature = "gpu", not(any(target_os = "ios", target_arch = "wasm32"))))]

mod isolate;

use oxinfer::engine::{Delta, Engine, EngineOptions, Message, Reply};
use oxinfer::generate::Flow;

fn quiet(_: &Delta) -> Flow {
    Flow::Continue
}

/// A reply's steps: each token with its most likely tokens and the bits of their
/// log-probabilities.
fn steps(r: &Reply) -> Vec<(u32, Vec<(u32, u32)>)> {
    assert_eq!(r.logprobs.len(), r.tokens.len());
    r.tokens
        .iter()
        .zip(&r.logprobs)
        .map(|(&t, l)| (t, l.top.iter().map(|&(k, p)| (k, p.to_bits())).collect()))
        .collect()
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// Whether passes of 40 tokens run on the device at all (its plan takes the model), and then:
/// passes of 2 to 31 tokens at a session's start, after a long pass and after a short one do
/// not have the host's bits, are within rounding of them, and a session that went back to a
/// checkpoint computes the bits of one that did not.
fn short_passes_run_on_the_device(dir: &std::path::Path) -> bool {
    use oxinfer::nemotron::{NemotronConfig, NemotronModel};
    let files = oxinfer::safetensors::ModelFiles::open(dir, true).unwrap();
    let cfg = NemotronConfig::load(dir).unwrap();
    let m = NemotronModel::load(cfg, &files, oxinfer::model::Quant::Bf16).unwrap();
    let toks = |n: usize, k: u32| -> Vec<u32> { (0..n as u32).map(|j| (j * 97 + 13 * k + 5) % 256).collect() };
    // (Sessions made with the device's KV precision whichever side runs them, `gpu::on_cpu_alike`:
    // f32, half or q8 rows on both. With q8 copies, `gpu_kv=q8`, a key computed in another order
    // may round to another code, a step of 1/254 of its block's largest, and every later row
    // reads it: 8.6e-3 of the largest logit at most on an M3 Ultra, against 1.1e-3 with f32
    // copies; host passes of f32 caches were 8.4e-3 away.)
    let session = |m: &NemotronModel| oxinfer::gpu::on_cpu_alike(|| m.new_session());
    let tol = if oxinfer::gpu::host_kv_fmt() == oxinfer::inkling::KvCache::Q8 {
        1e-2
    } else {
        5e-3
    };
    let run = |device: bool, head: usize, pass: &[u32]| {
        let mut s = session(&m);
        oxinfer::gpu::set_decode((!device).then_some(false));
        if head > 0 {
            m.forward_hidden(&mut s, &toks(head, 1));
        }
        let hs = m.forward_hidden(&mut s, pass);
        // (What follows the pass reads the states it left.)
        let next = m.forward(&mut s, &[7]);
        oxinfer::gpu::set_decode(None);
        (hs, next)
    };
    let long = toks(40, 2);
    if bits(&run(true, 0, &long).0) == bits(&run(false, 0, &long).0) {
        return false;
    }
    for (head, n) in [(0usize, 2usize), (0, 5), (0, 31), (40, 3), (40, 20), (7, 29), (7, 31)] {
        let pass = toks(n, 3);
        let (dev, dev_next) = run(true, head, &pass);
        let (host, host_next) = run(false, head, &pass);
        assert_eq!(dev.len(), host.len());
        assert!(
            bits(&dev) != bits(&host),
            "a pass of {n} tokens after {head} has the host's bits: it did not run on the device"
        );
        for (what, a, b) in [("a pass", &dev, &host), ("the step after a pass", &dev_next, &host_next)] {
            let scale = b.iter().fold(0f32, |m, x| m.max(x.abs()));
            let diff = a.iter().zip(b.iter()).fold(0f32, |m, (x, y)| m.max((x - y).abs()));
            assert!(diff <= tol * scale, "{what} of {n} tokens after {head}: {diff} of {scale}");
        }
        // The same pass on a session that read other tokens after the head and went back.
        if head > 0 {
            let mut s = m.new_session();
            m.forward_hidden(&mut s, &toks(head, 1));
            s.checkpoint(2);
            m.forward_hidden(&mut s, &toks(9, 5));
            m.forward(&mut s, &[11]);
            s.cut_to(head).unwrap();
            let hs = m.forward_hidden(&mut s, &pass);
            assert!(bits(&hs) == bits(&dev), "a pass of {n} tokens after going back to {head}");
            assert!(bits(&m.forward(&mut s, &[7])) == bits(&dev_next), "the step after it");
        }
    }
    // The image model's steps (`forward_rows`: the logits of a range of the head's rows, a
    // matrix of their own on the device): the host's within rounding, token after token.
    let mut mr = NemotronModel::load(NemotronConfig::load(dir).unwrap(), &files, oxinfer::model::Quant::Bf16).unwrap();
    mr.load_head_rows(&files, 16..200).unwrap();
    let rows = |device: bool| {
        let mut s = session(&mr);
        oxinfer::gpu::set_decode((!device).then_some(false));
        let all: Vec<Vec<f32>> = toks(12, 7).iter().map(|&t| mr.forward_rows(&mut s, &[t])).collect();
        oxinfer::gpu::set_decode(None);
        all
    };
    let (dev, host) = (rows(true), rows(false));
    for (i, (a, b)) in dev.iter().zip(&host).enumerate() {
        assert_eq!((a.len(), b.len()), (184, 184));
        let scale = b.iter().fold(0f32, |m, x| m.max(x.abs()));
        let diff = a.iter().zip(b.iter()).fold(0f32, |m, (x, y)| m.max((x - y).abs()));
        assert!(diff <= 5e-3 * scale, "the head's rows at step {i}: {diff} of {scale}");
    }
    assert!(
        dev.iter().zip(&host).any(|(a, b)| bits(a) != bits(b)),
        "the steps over the head's rows have the host's bits: they did not run on the device"
    );
    // Several conversations in one step (requests at once, the image model's batches): each
    // row is the one-token step of its session, bit for bit, for 2, 3, 8 and 9 of them.
    let quantized: Vec<NemotronModel> = [oxinfer::model::Quant::Q8, oxinfer::model::Quant::Q4]
        .into_iter()
        .map(|q| NemotronModel::load(NemotronConfig::load(dir).unwrap(), &files, q).unwrap())
        .collect();
    for (m, n) in [(&m, 2usize), (&m, 3), (&m, 8), (&m, 9), (&quantized[0], 3), (&quantized[1], 3)] {
        let mut together: Vec<_> = (0..n)
            .map(|k| {
                let mut s = m.new_session();
                m.forward_hidden(&mut s, &toks(3 + 2 * k, k as u32));
                s
            })
            .collect();
        let mut alone = together.clone();
        let v = m.cfg.vocab_size;
        for step in 0..5u32 {
            let t: Vec<u32> = (0..n as u32).map(|k| (k * 31 + step * 7 + 2) % 256).collect();
            let all = m
                .gpu_step_batch(&mut together, &t, true, false)
                .expect("no plan for several conversations");
            for (k, s) in alone.iter_mut().enumerate() {
                let one = m.forward(s, &[t[k]]);
                assert!(
                    bits(&one) == bits(&all[k * v..(k + 1) * v]),
                    "{n} together, step {step}: row {k} is not its step alone"
                );
            }
        }
        // (And a step alone after steps together reads the states they left.)
        for (a, b) in together.iter_mut().zip(alone.iter_mut()) {
            assert!(bits(&m.forward(a, &[9])) == bits(&m.forward(b, &[9])), "{n}: the step after");
        }
    }
    true
}

#[test]
fn a_nemotron_reply_does_not_depend_on_what_its_session_held() {
    let (kind, device) = match cfg!(target_os = "macos") {
        true => (oxinfer::platform::GpuKind::Metal, "metal"),
        false => (oxinfer::platform::GpuKind::Cuda, "cuda"),
    };
    let Ok(Some(_)) = oxinfer::gpu::init(&oxinfer::platform::detect(), oxinfer::platform::DevicePref::Gpu(kind)) else {
        eprintln!("no {device} device: skipped");
        return;
    };
    let dir = oxinfer::testdir::path("gpu-nemotron-short");
    let _ = std::fs::remove_dir_all(&dir);
    // The sizes the device's kernels take (heads of 64 for the attention and Mamba-2, 128
    // wide), stored in bf16 as the release: a float32 checkpoint this small is loaded as it
    // is, in a format the prompt plan's grouped GEMMs do not read.
    oxinfer::nemotron::tiny::write_engine_model(
        &dir,
        serde_json::json!({
            "torch_dtype": "bfloat16",
            "hidden_size": 128, "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 64,
            "mamba_num_heads": 4, "mamba_head_dim": 64, "n_groups": 2, "ssm_state_size": 64,
            "intermediate_size": 128, "moe_intermediate_size": 64, "moe_shared_expert_intermediate_size": 64,
        }),
    );
    if !short_passes_run_on_the_device(&dir) {
        // (Its passes are the host's whatever their length: nothing to hold the device to.)
        // (Half copies on a GPU without matrix units, `OXINFER_GPU_KV_ANY=1`: no prefill plan
        // attends over them there, by design.)
        let half_without_units =
            oxinfer::gpu::host_kv_fmt() == oxinfer::inkling::KvCache::F16 && oxinfer::gpu::metal_half_gemms_without_units();
        if cfg!(target_os = "macos") && !half_without_units {
            panic!("Metal has no prompt plan for the tiny Nemotron-H");
        }
        eprintln!("{device} has no prompt plan for Nemotron-H: skipped");
        std::fs::remove_dir_all(&dir).ok();
        return;
    }
    // (The tiny model's tokens are bytes: with chunks of 20 every pass is under the 32 tokens
    // the host used to read itself, with chunks of 48 the ends of the prompts are.)
    // (And with the matrices quantized at the load, where a device without a prompt plan for
    // them, CUDA, reads a prompt on the host and decodes on its plan.)
    for (quant, chunk) in [
        ("bf16", "20"),
        ("bf16", "48"),
        ("bf16", "1024"),
        ("q8", "48"),
        ("q4", "48"),
        ("q4", "20"),
    ] {
        let name = &format!("Nemotron-H as {quant}, chunks of {chunk}");
        let load = || {
            let mut o = EngineOptions::default();
            o.set("device", device).unwrap();
            o.set("quant", quant).unwrap();
            o.set("prefill_chunk", chunk).unwrap();
            o.set("lookup", "0").unwrap();
            o.prompt_cache = None;
            let mut e = Engine::load(dir.to_str().unwrap(), &o).unwrap();
            e.config_mut().max_tokens = 12;
            e.config_mut().logprobs = Some(64);
            e
        };
        let system = "You answer briefly. ".repeat(3);
        let ask = |q: &str| vec![Message::system(system.clone()), Message::user(q)];
        let question = "Name a famous library, and say in a few words why it is famous, please.";
        let request = ask(question);
        let (alone, len) = {
            let mut e = load();
            let r = e.chat(&request, &mut quiet).unwrap();
            assert_eq!(r.stats.cached_tokens, 0);
            (steps(&r), r.stats.prompt_tokens)
        };
        assert!(
            steps(&load().chat(&request, &mut quiet).unwrap()) == alone,
            "{name}: two sessions that held nothing give other replies"
        );
        // A session saved after decode, with device-updated Mamba states, continues
        // with the same bits after restoring its attention and recurrent buffers.
        if chunk == "48" {
            let path = dir.join("state.oxsnap");
            let mut a = load();
            a.chat(&request, &mut quiet).unwrap();
            a.save_session(&path).unwrap();
            let mut b = load();
            b.load_session(&path).unwrap();
            let next = |e: &mut Engine| steps(&e.complete(" Another?", &mut quiet).unwrap());
            let want = next(&mut a);
            assert!(!want.is_empty() && next(&mut b) == want, "{name}: restored session");
            std::fs::remove_file(path).unwrap();
        }
        // (The device's kernels round otherwise than the CPU's: the engine ran on it.)
        oxinfer::gpu::set_decode(Some(false));
        let cpu = steps(&load().chat(&request, &mut quiet).unwrap());
        oxinfer::gpu::set_decode(None);
        assert!(cpu != alone, "{name}: the reply has the CPU steps' bits");
        let other = ask("What is the weather like in the north today?");
        let nearly = ask(&question.replace("please", "today"));
        let short = ask("Name");
        let held: Vec<(&str, Vec<&[Message]>)> = vec![
            ("the same request", vec![&request]),
            ("another question", vec![&other]),
            ("one that starts as it", vec![&nearly]),
            ("a short one", vec![&short]),
            ("three requests", vec![&other, &request, &nearly]),
            ("the request twice", vec![&nearly, &request, &request]),
        ];
        for (what, before) in &held {
            let mut e = load();
            for b in before {
                e.chat(b, &mut quiet).unwrap();
            }
            let r = e.chat(&request, &mut quiet).unwrap();
            let got = r.stats.cached_tokens;
            assert!(got > 8 && got < len, "{name}, after {what}: {got} of {len} kept");
            assert!(steps(&r) == alone, "{name}: the reply after {what} is not the one alone");
        }
        // Next turns: on the conversation's session and on a session that held nothing.
        let mut e = load();
        let mut convo = request.clone();
        for (mark, next) in [("!", "And another one, further south?"), ("?", "Thanks.")] {
            let last = e.chat(&convo, &mut quiet).unwrap();
            convo.push(Message::assistant(format!("{}{mark}", last.text)));
            convo.push(Message::user(next));
            let fresh = steps(&load().chat(&convo, &mut quiet).unwrap());
            let r = e.chat(&convo, &mut quiet).unwrap();
            assert!(r.stats.cached_tokens > 8, "{name}: a next turn keeps the turn before's prompt");
            assert!(
                steps(&r) == fresh,
                "{name}: a next turn is not the one of a session that held nothing"
            );
        }
    }
    // A model kept off the device (`host_only`: on a device that shares the host's memory,
    // when its copy of the weights does not fit beside the host's) computes every pass on the
    // CPU: with the device returning other values, a prompt of 40 tokens, the steps after it
    // and two conversations at once have the CPU's bits, and no plan is built for it.
    {
        use oxinfer::nemotron::{NemotronConfig, NemotronModel};
        let files = oxinfer::safetensors::ModelFiles::open(&dir, true).unwrap();
        for q in [oxinfer::model::Quant::Bf16, oxinfer::model::Quant::Q8] {
            let mut m = NemotronModel::load(NemotronConfig::load(&dir).unwrap(), &files, q).unwrap();
            assert!(!m.host_only, "the tiny model does not fit beside itself");
            let prompt: Vec<u32> = (0..40u32).map(|j| (j * 97 + 31) % 256).collect();
            let run = |m: &NemotronModel| {
                let mut s = m.new_session();
                let mut out = m.forward_hidden(&mut s, &prompt);
                out.extend(m.forward(&mut s, &[7]));
                out.extend(m.forward(&mut s, &[9]));
                let mut t = s.clone();
                for row in m.forward_batch(&mut [&mut s, &mut t], &[11, 12]) {
                    out.extend(row);
                }
                bits(&out)
            };
            let cpu = oxinfer::gpu::on_cpu(|| run(&m));
            m.host_only = true;
            oxinfer::gpu::inject_wrong(true);
            let held = run(&m);
            let batch = m.can_batch(2);
            oxinfer::gpu::inject_wrong(false);
            assert!(held == cpu, "{q:?}: a model kept off the device does not have the CPU's bits");
            assert!(!batch, "{q:?}: a model kept off the device builds a plan for two conversations");
        }
    }
    // The pipelines that hold the model themselves (the image model, the speech model)
    // compare the device with the CPU at their load too (`NemotronModel::check_at_load`), and
    // a device returning other values goes out of use. (Last: it is out for the process.)
    {
        use oxinfer::nemotron::{NemotronConfig, NemotronModel};
        let files = oxinfer::safetensors::ModelFiles::open(&dir, true).unwrap();
        let cfg = NemotronConfig::load(&dir).unwrap();
        let m = NemotronModel::load(cfg, &files, oxinfer::model::Quant::Bf16).unwrap();
        let tok = oxinfer::engine::load_tokenizer(&dir).unwrap();
        assert!(
            m.check_at_load(&tok, &dir),
            "a sound device fails the check of a model held directly"
        );
        if let Some(why) = oxinfer::devcheck::unchecked() {
            // (No plain room on the card: the check is left out, as an engine's.)
            eprintln!("the check at a pipeline's load compared nothing ({why}): not tested");
        } else {
            assert!(!oxinfer::devcheck::last_rows().is_empty(), "the check compared nothing");
            oxinfer::gpu::inject_wrong(true);
            let kept = m.check_at_load(&tok, &dir);
            oxinfer::gpu::inject_wrong(false);
            assert!(!kept, "a device returning other values passes the check of a model held directly");
            assert!(oxinfer::gpu::distrusted() && oxinfer::gpu::active().is_none());
        }
    }
    std::fs::remove_dir_all(&dir).ok();
}
