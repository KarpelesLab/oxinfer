//! What a half KV cache (`kv_cache=f16`) changes on the CPU: a prompt of a text is read, then the
//! text's next tokens are fed one at a time (teacher-forced), with f32 and with half caches;
//! at the prompt's last position and after every fed token, the KL divergence of the half run's
//! next-token distribution from the f32 run's (the whole vocabulary) and whether their argmax
//! agrees. Then both generate greedily from the prompt: how many tokens agree before the first
//! difference. `cargo run --release --example kv_half_check -- MODEL TEXT_FILE [PROMPT_TOKENS]
//! [TOKENS] [q8|q4] [--gpu]` (a Qwen-family or Llama GGUF / checkpoint; defaults 2048 and 256).
//! With `--gpu`, both runs on the GPU backend, its device copies of the caches as f32 rows and
//! as half ones (`gpu_kv`, [`oxinfer::gpu::set_kv_half`]; the host's caches f32 in both).

use oxinfer::model::Quant;
use oxinfer::qwen::QwenModel;
use oxinfer::safetensors::ModelFiles;
use std::path::PathBuf;

fn kl(p: &[f32], q: &[f32]) -> f64 {
    let lse = |v: &[f32]| {
        let m = v.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
        m + v.iter().map(|&t| (t as f64 - m).exp()).sum::<f64>().ln()
    };
    let (lp, lq) = (lse(p), lse(q));
    p.iter()
        .zip(q)
        .map(|(&a, &b)| {
            let pa = a as f64 - lp;
            pa.exp() * (pa - (b as f64 - lq))
        })
        .sum()
}

fn argmax(v: &[f32]) -> u32 {
    v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32
}

/// The logits after the prompt and after each fed token, and the greedy continuation.
fn run(m: &QwenModel, prompt: &[u32], feed: &[u32]) -> (Vec<Vec<f32>>, Vec<u32>) {
    let mut s = m.new_session();
    let mut rows = vec![m.forward(&mut s, prompt)];
    for &t in feed {
        rows.push(m.forward(&mut s, &[t]));
    }
    // (One session's caches at a time: a GPU's copies of two long ones may not fit.)
    drop(s);
    let mut s = m.new_session();
    let mut l = m.forward(&mut s, prompt);
    let mut out = Vec::with_capacity(feed.len());
    for _ in 0..feed.len() {
        let t = argmax(&l);
        out.push(t);
        l = m.forward(&mut s, &[t]);
    }
    (rows, out)
}

fn main() -> anyhow::Result<()> {
    let args = std::env::args().skip(1);
    let usage = "usage: kv_half_check MODEL TEXT_FILE [PROMPT_TOKENS] [TOKENS] [q8|q4] [--gpu]";
    let gpu = std::env::args().any(|a| a == "--gpu");
    let mut args = args.filter(|a| a != "--gpu");
    let path = PathBuf::from(args.next().expect(usage));
    let text = std::fs::read_to_string(args.next().expect(usage))?;
    let np: usize = args.next().map_or(Ok(2048), |s| s.parse())?;
    let n: usize = args.next().map_or(Ok(256), |s| s.parse())?;
    let quant = match args.next().as_deref() {
        Some("q8") => Quant::Q8,
        Some("q4") => Quant::Q4,
        _ => Quant::Bf16,
    };
    oxinfer::pool::init(oxinfer::pool::default_threads());
    let tok = oxinfer::engine::load_tokenizer(&path)?;
    let ids = tok.encode(text.as_str(), true)?.get_ids().to_vec();
    anyhow::ensure!(ids.len() >= np + n, "the text has {} tokens, fewer than {}", ids.len(), np + n);
    let (prompt, feed) = (&ids[..np], &ids[np..np + n]);
    let files = ModelFiles::open(&path, true)?;
    let load = || QwenModel::load(oxinfer::config::QwenConfig::load(&path)?, &files, quant);
    let (full, gf, half, gh);
    if gpu {
        oxinfer::gpu::init(&oxinfer::platform::detect(), oxinfer::platform::DevicePref::Auto)?;
        anyhow::ensure!(oxinfer::gpu::active().is_some(), "no GPU backend");
        // (The plans read the setting when they are made: a model of its own each.)
        oxinfer::gpu::set_kv_half(Some(false));
        (full, gf) = run(&load()?, prompt, feed);
        oxinfer::gpu::set_kv_half(Some(true));
        (half, gh) = run(&load()?, prompt, feed);
    } else {
        let mut m = load()?;
        (full, gf) = run(&m, prompt, feed);
        m.set_kv_half(true)?;
        (half, gh) = run(&m, prompt, feed);
    }
    let k: Vec<f64> = full.iter().zip(&half).map(|(p, q)| kl(p, q)).collect();
    let agree = full.iter().zip(&half).filter(|(p, q)| argmax(p) == argmax(q)).count();
    let mut s = k.clone();
    s.sort_by(f64::total_cmp);
    let same = gf.iter().zip(&gh).take_while(|(a, b)| a == b).count();
    println!(
        "{} ({np}-token prompt, {n} tokens): KL mean {:.2e} median {:.2e} max {:.2e}; argmax agrees {agree}/{}; greedy: \
         {same}/{n} tokens before the first difference",
        path.display(),
        k.iter().sum::<f64>() / k.len() as f64,
        s[s.len() / 2],
        s[s.len() - 1],
        k.len()
    );
    Ok(())
}
