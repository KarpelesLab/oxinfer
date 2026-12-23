//! What q8 KV caches (`kv_cache=q8` / `gpu_kv=q8`: int8 head rows with a half scale per 32
//! values) change against half (or f32) ones: a prompt of a text is read, then the text's next
//! tokens are fed one at a time (teacher-forced); at the prompt's last position and after every
//! fed token, the KL divergence of the q8 run's next-token distribution from the reference
//! run's (the whole vocabulary) and whether their argmax agrees. Then both generate greedily
//! from the prompt: how many tokens agree before the first difference. Also the host caches'
//! bytes after the prompt.
//!
//! `cargo run --release --example kv_q8_check -- MODEL TEXT_FILE [PROMPT_TOKENS] [TOKENS]
//! [--gpu] [--vs-f32] [--half]` (a Qwen-family, Llama or Gemma 3 / 4 GGUF or checkpoint;
//! defaults 512 and 256). On the CPU the host caches are half (f32 with `--vs-f32`) and q8 (half
//! with `--half`: half against f32, the scale of the q8 numbers); with `--gpu` both runs on the
//! GPU backend, the device's copies and the host's caches of each format (`gpu::set_kv_fmt`, a
//! model of its own each: plans read the setting as they are made).

use oxinfer::inkling::KvCache;
use oxinfer::model::Quant;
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

/// A Qwen-family or a Gemma model.
enum M<'a> {
    Qwen(Box<oxinfer::qwen::QwenModel<'a>>),
    Gemma(Box<oxinfer::model::Model<'a>>),
}

#[allow(clippy::large_enum_variant)]
enum S {
    Qwen(oxinfer::qwen::QwenSession),
    Gemma(oxinfer::model::Session),
}

impl M<'_> {
    fn set(&mut self, kv: KvCache) -> anyhow::Result<()> {
        match self {
            M::Qwen(m) => m.set_kv_cache(kv),
            M::Gemma(m) => m.set_kv_cache(kv),
        }
    }
    fn session(&self) -> S {
        match self {
            M::Qwen(m) => S::Qwen(m.new_session()),
            M::Gemma(m) => S::Gemma(m.new_session()),
        }
    }
    fn forward(&self, s: &mut S, t: &[u32]) -> Vec<f32> {
        match (self, s) {
            (M::Qwen(m), S::Qwen(s)) => m.forward(s, t),
            (M::Gemma(m), S::Gemma(s)) => m.forward(s, t),
            _ => unreachable!(),
        }
    }
    fn bytes(&self, s: &S) -> usize {
        match s {
            S::Qwen(s) => s.cache_bytes(),
            S::Gemma(s) => s.cache_bytes(),
        }
    }
}

/// The logits after the prompt and after each fed token, and the greedy continuation.
fn run(m: &M, prompt: &[u32], feed: &[u32]) -> (Vec<Vec<f32>>, Vec<u32>) {
    let mut s = m.session();
    let t0 = std::time::Instant::now();
    let mut rows = vec![m.forward(&mut s, prompt)];
    println!(
        "prompt in {:.2} s; host caches after it: {:.1} MB",
        t0.elapsed().as_secs_f64(),
        m.bytes(&s) as f64 / 1e6
    );
    for &t in feed {
        rows.push(m.forward(&mut s, &[t]));
    }
    // (One session's caches at a time: a GPU's copies of two long ones may not fit.)
    drop(s);
    let mut s = m.session();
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
    let usage = "usage: kv_q8_check MODEL TEXT_FILE [PROMPT_TOKENS] [TOKENS] [--gpu] [--vs-f32] [--half]";
    let flag = |f: &str| std::env::args().any(|a| a == f);
    let (gpu, half) = (flag("--gpu"), flag("--half"));
    let vs32 = flag("--vs-f32") || half;
    let test = if half { KvCache::F16 } else { KvCache::Q8 };
    let mut args = std::env::args().skip(1).filter(|a| !a.starts_with("--"));
    let path = PathBuf::from(args.next().expect(usage));
    let text = std::fs::read_to_string(args.next().expect(usage))?;
    let np: usize = args.next().map_or(Ok(512), |s| s.parse())?;
    let n: usize = args.next().map_or(Ok(256), |s| s.parse())?;
    oxinfer::pool::init(oxinfer::pool::default_threads());
    let tok = oxinfer::engine::load_tokenizer(&path)?;
    let ids = tok.encode(text.as_str(), true)?.get_ids().to_vec();
    anyhow::ensure!(ids.len() >= np + n, "the text has {} tokens, fewer than {}", ids.len(), np + n);
    let (prompt, feed) = (&ids[..np], &ids[np..np + n]);
    let files = ModelFiles::open(&path, true)?;
    let gemma = oxinfer::config::model_type(&path)?.contains("gemma");
    let load = || -> anyhow::Result<M> {
        Ok(if gemma {
            M::Gemma(Box::new(oxinfer::model::Model::load(
                oxinfer::config::TextConfig::load(&path)?,
                &files,
                Quant::Bf16,
            )?))
        } else {
            M::Qwen(Box::new(oxinfer::qwen::QwenModel::load(
                oxinfer::config::QwenConfig::load(&path)?,
                &files,
                Quant::Bf16,
            )?))
        })
    };
    let base = if vs32 { KvCache::F32 } else { KvCache::F16 };
    if gpu {
        oxinfer::gpu::init(&oxinfer::platform::detect(), oxinfer::platform::DevicePref::Auto)?;
        anyhow::ensure!(oxinfer::gpu::active().is_some(), "no GPU backend");
    }
    let mut res = Vec::new();
    for kv in [base, test] {
        if gpu {
            oxinfer::gpu::set_kv_fmt(Some(kv));
        }
        let mut m = load()?;
        m.set(kv)?;
        res.push(run(&m, prompt, feed));
    }
    let ((full, gf), (q8, gq)) = (&res[0], &res[1]);
    // (`q8`: the tested format's run.)
    let k: Vec<f64> = full.iter().zip(q8).map(|(p, q)| kl(p, q)).collect();
    let agree = full.iter().zip(q8).filter(|(p, q)| argmax(p) == argmax(q)).count();
    let mut s = k.clone();
    s.sort_by(f64::total_cmp);
    let same = gf.iter().zip(gq).take_while(|(a, b)| a == b).count();
    println!(
        "{} ({np}-token prompt, {n} tokens, {} against {}{}): KL mean {:.2e} median {:.2e} max {:.2e}; argmax agrees \
         {agree}/{}; greedy: {same}/{n} tokens before the first difference",
        path.display(),
        test.name(),
        base.name(),
        if gpu { ", GPU" } else { "" },
        k.iter().sum::<f64>() / k.len() as f64,
        s[s.len() / 2],
        s[s.len() - 1],
        k.len()
    );
    Ok(())
}
