//! How far CPU decoding's int8 activations move the output distributions: a text is decoded one
//! token at a time (teacher-forced, the decode kernels) with the K-quants' activations per 32
//! and per 256 (`oxinfer::quant::set_act_q8k`), and the same text is run in passes of 8 tokens by default
//! on the exact f32 prompt GEMM (`prefill_gemm=exact`: float activations), the reference. At
//! the last token of every pass, the KL divergence of each run's next-token distribution from
//! the reference's (the whole vocabulary) and whether their argmax agrees; also the `fast`
//! prompt GEMM (int8 activations as llama.cpp rounds them) against the reference, for scale:
//! `cargo run --release --example decode_kl -- MODEL TEXT_FILE [TOKENS] [--gpu]` (a Qwen-family
//! or Gemma GGUF / checkpoint; TOKENS default 256). With `--gpu`, the same
//! one-token decoding on the GPU backend against the same reference and each `--against`
//! file. Use `--device vulkan`, `--device cuda` or `--device metal` to
//! compare a particular backend on a machine with several. `--step N`
//! selects prompt chunk size and sampling interval (at least 8). Use
//! `--gpu-prompt` to also compare fresh prompt passes on that backend.
//! A row labelled “A vs B” reports KL(B || A). `--worst` adds the prefix length
//! and the two top token IDs at the position of maximum divergence.
//!
//! Against llama.cpp: `--ids-out FILE` writes the text's token ids (as many as are compared) and
//! stops; `tools/llama_pass_logits.cpp` runs them through llama.cpp and writes its logits at the
//! same positions; `--against FILE` (repeatable) then compares those with each run here. The same
//! for LookAtMyQuant packs against their reference runtime: `tools/lamq_logits.py ... passes`.

use anyhow::Context;
use oxinfer::kernels::{PrefillGemm, set_prefill_gemm};
use oxinfer::model::Quant;
use oxinfer::platform::DevicePref;
use oxinfer::safetensors::ModelFiles;
use std::io::Read;
use std::path::{Path, PathBuf};

const DEFAULT_STEP: usize = 8;

/// Keep only the logits after each full prompt chunk, whether the pass is
/// one prompt call or the corresponding individual decode calls.
type Run<'a> = dyn FnMut(&[u32], usize) -> Vec<Vec<f32>> + 'a;

fn sampled(ids: &[u32], step: usize, interval: usize, mut forward: impl FnMut(&[u32]) -> Vec<f32>) -> Vec<Vec<f32>> {
    let mut rows = Vec::with_capacity(ids.len() / interval);
    for (i, chunk) in ids.chunks_exact(step).enumerate() {
        let logits = forward(chunk);
        if ((i + 1) * step).is_multiple_of(interval) {
            rows.push(logits);
        }
    }
    rows
}

// Read one file at a time, with only a row of byte scratch. Reject
// incomplete final floats and trailing partial rows as well as missing rows.
fn read_rows(mut input: impl Read, count: usize, vocab: usize) -> anyhow::Result<Vec<Vec<f32>>> {
    let mut buf = vec![0; vocab * 4];
    let mut rows = Vec::with_capacity(count);
    for _ in 0..count {
        input.read_exact(&mut buf)?;
        rows.push(buf.as_chunks::<4>().0.iter().map(|&c| f32::from_le_bytes(c)).collect());
    }
    anyhow::ensure!(input.read(&mut [0])? == 0, "extra data after {count} rows");
    Ok(rows)
}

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

fn argmax(v: &[f32]) -> usize {
    v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0
}

fn load<'a>(path: &Path, files: &'a ModelFiles, interval: usize) -> anyhow::Result<Box<Run<'a>>> {
    // Run each comparison in a fresh session.
    Ok(if oxinfer::config::model_type(path)?.starts_with("gemma") {
        let m = oxinfer::model::Model::load(oxinfer::config::TextConfig::load(path)?, files, Quant::Q8)?;
        Box::new(move |ids: &[u32], step: usize| {
            let mut s = m.new_session();
            sampled(ids, step, interval, |c| m.forward(&mut s, c))
        })
    } else {
        let m = oxinfer::qwen::QwenModel::load(oxinfer::config::QwenConfig::load(path)?, files, Quant::Q8)?;
        Box::new(move |ids: &[u32], step: usize| {
            let mut s = m.new_session();
            sampled(ids, step, interval, |c| m.forward(&mut s, c))
        })
    })
}

fn main() -> anyhow::Result<()> {
    let mut args = std::env::args().skip(1);
    let usage = "usage: decode_kl MODEL TEXT_FILE [TOKENS] [--gpu | --device DEVICE] [--step N] [--gpu-prompt] [--worst] [--ids-out FILE] [--against FILE]...";
    let path = PathBuf::from(args.next().expect(usage));
    let text = std::fs::read_to_string(args.next().expect(usage))?;
    let (mut gpu, mut n, mut ids_out, mut against) = (false, 256usize, None, Vec::new());
    let mut device = DevicePref::Auto;
    let mut worst = false;
    let mut interval = DEFAULT_STEP;
    let mut gpu_prompt = false;
    while let Some(a) = args.next() {
        match a.as_str() {
            "--gpu" => gpu = true,
            "--gpu-prompt" => {
                gpu = true;
                gpu_prompt = true;
            }
            "--step" => {
                interval = args.next().context("--step needs a token count")?.parse()?;
                anyhow::ensure!(interval >= DEFAULT_STEP, "--step needs at least {DEFAULT_STEP} tokens");
            }
            "--device" => {
                let name = args.next().context("--device needs a backend")?;
                device = DevicePref::parse(&name)
                    .filter(|p| *p != DevicePref::Cpu)
                    .context("--device needs cuda, metal, vulkan or auto")?;
                gpu = true;
            }
            "--worst" => worst = true,
            "--ids-out" => ids_out = Some(args.next().expect("--ids-out FILE")),
            "--against" => against.push(args.next().expect("--against FILE")),
            v => n = v.parse()?,
        }
    }
    oxinfer::pool::init(oxinfer::pool::default_threads());
    let tok = oxinfer::engine::load_tokenizer(&path)?;
    let ids = tok.encode(text.as_str(), true)?.get_ids().to_vec();
    let ids = &ids[..n.min(ids.len()) / interval * interval];
    anyhow::ensure!(!ids.is_empty(), "need at least {interval} tokens for a comparison");
    if let Some(f) = ids_out {
        std::fs::write(&f, ids.iter().map(u32::to_string).collect::<Vec<_>>().join(" "))?;
        println!("{} ids written to {f}", ids.len());
        return Ok(());
    }
    let files = ModelFiles::open(&path, true)?;
    let mut run = load(&path, &files, interval)?;
    set_prefill_gemm(PrefillGemm::Exact);
    let reference = run(ids, interval);
    set_prefill_gemm(PrefillGemm::Fast);
    let fast = run(ids, interval);
    set_prefill_gemm(PrefillGemm::Auto);
    // One token at a time: the logits after each sampling interval.
    let mut decode = |q8k: bool| -> Vec<Vec<f32>> {
        oxinfer::quant::set_act_q8k(Some(q8k));
        let t0 = std::time::Instant::now();
        let out = run(ids, 1);
        // (`OXINFER_ACT_PLANES=2` or `3` rounds the activations to as many int8 planes.)
        eprintln!(
            "decode per {}: {:.1} tok/s",
            if q8k { 256 } else { 32 },
            ids.len() as f64 / t0.elapsed().as_secs_f64()
        );
        out
    };
    let (q32, q8k) = (decode(false), decode(true));
    drop(run);
    drop(files);
    let report = |name: &str, a: &[Vec<f32>], b: &[Vec<f32>]| {
        let k: Vec<f64> = a.iter().zip(b).map(|(p, q)| kl(p, q)).collect();
        let agree = a.iter().zip(b).filter(|(p, q)| argmax(p) == argmax(q)).count();
        let mut s = k.clone();
        s.sort_by(f64::total_cmp);
        println!(
            "{name:>24}: KL mean {:.2e} median {:.2e} max {:.2e}; argmax agrees {agree}/{}",
            k.iter().sum::<f64>() / k.len() as f64,
            s[s.len() / 2],
            s[s.len() - 1],
            k.len()
        );
        if worst {
            let i = k.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
            println!(
                "{name:>24}: worst after {} tokens, top IDs {} vs {}",
                (i + 1) * interval,
                argmax(&b[i]),
                argmax(&a[i])
            );
        }
    };
    println!("{} ({} positions of {} tokens)", path.display(), reference.len(), ids.len());
    report("decode per 32 vs f32", &reference, &q32);
    report("decode per 256 vs f32", &reference, &q8k);
    report("prompt fast vs f32", &reference, &fast);
    report("per 256 vs per 32", &q32, &q8k);
    let gpu_rows = if gpu {
        // The CPU interleaves GGUF weights in place. Open fresh files after
        // installing the backend so the decoder builds its device plans.
        let backend = oxinfer::gpu::ensure(device)?.context("no GPU backend available for the requested comparison")?;
        anyhow::ensure!(backend.decodes(), "{} does not support GPU decoding", backend.name());
        let files = ModelFiles::open(&path, true)?;
        let mut run = load(&path, &files, interval)?;
        let passes = || oxinfer::gpu::device_passes().or_else(|| backend.name().starts_with("metal").then(oxinfer::gpu::metal_passes));
        let before = passes();
        let dev = run(ids, 1);
        if let Some(start) = before {
            anyhow::ensure!(passes().is_some_and(|n| n > start), "no decode passes ran on {}", backend.name());
        }
        if gpu_prompt {
            let prompt = run(ids, interval);
            report("GPU prompt vs f32", &reference, &prompt);
            report("GPU decode vs GPU prompt", &prompt, &dev);
        }
        eprintln!("GPU backend: {}", backend.name());
        if let Some(stats) = backend.stats() {
            eprintln!("{stats}");
        }
        report("GPU decode vs f32", &reference, &dev);
        report("GPU vs CPU per 256", &q8k, &dev);
        Some(dev)
    } else {
        None
    };
    for file in against {
        let name = Path::new(&file).file_stem().unwrap_or_default().to_string_lossy();
        let input = std::fs::File::open(&file).with_context(|| format!("open {file}"))?;
        let rows = read_rows(input, reference.len(), reference[0].len())
            .with_context(|| format!("read {file} as {} rows of {} logits", reference.len(), reference[0].len()))?;
        report(&format!("{name} vs f32"), &reference, &rows);
        report(&format!("{name} vs per 256"), &q8k, &rows);
        report(&format!("{name} vs per 32"), &q32, &rows);
        report(&format!("{name} vs prompt fast"), &fast, &rows);
        if let Some(dev) = &gpu_rows {
            report(&format!("{name} vs GPU"), dev, &rows);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_feeds_every_token_and_keeps_the_prompt_positions() {
        let ids: Vec<_> = (1..=24).collect();
        for step in [1, DEFAULT_STEP] {
            let mut sum = 0;
            let rows = sampled(&ids, step, DEFAULT_STEP, |c| {
                sum += c.iter().sum::<u32>();
                vec![sum as f32]
            });
            assert_eq!(rows, [[36.0], [136.0], [300.0]]);
        }
    }

    #[test]
    fn prompt_interval_also_applies_to_decode() {
        let ids: Vec<_> = (1..=128).collect();
        for interval in [24, 32, 64, 128] {
            let sample = |step| sampled(&ids, step, interval, |c| vec![*c.last().unwrap() as f32]);
            assert_eq!(sample(1), sample(interval));
            assert_eq!(sample(1).len(), ids.len() / interval);
        }
    }

    #[test]
    fn reference_must_match_the_sampled_shape_exactly() {
        let bytes: Vec<u8> = [1.0f32, -2.0, 3.0, 4.0].into_iter().flat_map(f32::to_le_bytes).collect();
        assert_eq!(read_rows(&bytes[..], 2, 2).unwrap(), [[1.0, -2.0], [3.0, 4.0]]);
        assert!(read_rows(&bytes[..15], 2, 2).is_err());
        assert!(read_rows(&bytes[..9], 1, 2).is_err());
        assert!(read_rows(&bytes[..12], 1, 2).is_err());
    }
}
