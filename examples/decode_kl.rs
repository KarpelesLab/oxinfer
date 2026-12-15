//! How far CPU decoding's int8 activations move the output distributions: a text is decoded one
//! token at a time (teacher-forced, the decode kernels) with the K-quants' activations per 32
//! and per 256 (`oxinfer::quant::set_act_q8k`), and the same text is run in passes of 8 tokens
//! on the exact f32 prompt GEMM (`prefill_gemm=exact`: float activations), the reference. At
//! the last token of every pass, the KL divergence of each run's next-token distribution from
//! the reference's (the whole vocabulary) and whether their argmax agrees; also the `fast`
//! prompt GEMM (int8 activations as llama.cpp rounds them) against the reference, for scale:
//! `cargo run --release --example decode_kl -- MODEL TEXT_FILE [TOKENS] [--gpu]` (a Qwen-family
//! or Gemma GGUF / checkpoint; TOKENS default 256). With `--gpu` (Qwen family), the same
//! one-token decoding on the GPU backend (its decode plans) against the same reference.
//!
//! Against llama.cpp: `--ids-out FILE` writes the text's token ids (as many as are compared) and
//! stops; `tools/llama_pass_logits.cpp` runs them through llama.cpp and writes its logits at the
//! same positions; `--against FILE` (repeatable) then compares those with each run here. The same
//! for LookAtMyQuant packs against their reference runtime: `tools/lamq_logits.py ... passes`.

use oxinfer::kernels::{PrefillGemm, set_prefill_gemm};
use oxinfer::model::Quant;
use oxinfer::safetensors::ModelFiles;
use std::path::PathBuf;

/// The next-token logits after each pass of `tokens` (in passes of `step`).
type Run<'a> = dyn FnMut(&[u32], usize) -> Vec<Vec<f32>> + 'a;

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

fn main() -> anyhow::Result<()> {
    let mut args = std::env::args().skip(1);
    let usage = "usage: decode_kl MODEL TEXT_FILE [TOKENS]";
    let path = PathBuf::from(args.next().expect(usage));
    let text = std::fs::read_to_string(args.next().expect(usage))?;
    let (mut gpu, mut n, mut ids_out, mut against) = (false, 256usize, None, Vec::new());
    while let Some(a) = args.next() {
        match a.as_str() {
            "--gpu" => gpu = true,
            "--ids-out" => ids_out = Some(args.next().expect("--ids-out FILE")),
            "--against" => against.push(args.next().expect("--against FILE")),
            v => n = v.parse()?,
        }
    }
    oxinfer::pool::init(oxinfer::pool::default_threads());
    let tok = oxinfer::engine::load_tokenizer(&path)?;
    let ids = tok.encode(text.as_str(), true)?.get_ids().to_vec();
    let ids = &ids[..n.min(ids.len())];
    if let Some(f) = ids_out {
        let ids = &ids[..ids.len() / 8 * 8];
        std::fs::write(&f, ids.iter().map(u32::to_string).collect::<Vec<_>>().join(" "))?;
        println!("{} ids written to {f}", ids.len());
        return Ok(());
    }
    // llama.cpp's logits at the same positions (`tools/llama_pass_logits.cpp`).
    let against: Vec<(String, Vec<f32>)> = against
        .iter()
        .map(|f| {
            let v = std::fs::read(f)?
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect();
            // (Named by the file: `llama_*` from llama.cpp, `lamq_*` from LookAtMyQuant's runtime.)
            Ok((
                std::path::Path::new(f)
                    .file_stem()
                    .unwrap_or_default()
                    .to_string_lossy()
                    .into_owned(),
                v,
            ))
        })
        .collect::<anyhow::Result<_>>()?;
    let files = ModelFiles::open(&path, true)?;
    let gemma = path.to_string_lossy().to_lowercase().contains("gemma");
    const STEP: usize = 8;
    // Runs `ids` in passes of `step` tokens on a new session: the logits after each pass.
    let mut run: Box<Run> = if gemma {
        let m = oxinfer::model::Model::load(oxinfer::config::TextConfig::load(&path)?, &files, Quant::Q8)?;
        Box::new(move |ids: &[u32], step: usize| {
            let mut s = m.new_session();
            ids.chunks(step).map(|c| m.forward(&mut s, c)).collect()
        })
    } else {
        let m = oxinfer::qwen::QwenModel::load(oxinfer::config::QwenConfig::load(&path)?, &files, Quant::Q8)?;
        Box::new(move |ids: &[u32], step: usize| {
            let mut s = m.new_session();
            ids.chunks(step).map(|c| m.forward(&mut s, c)).collect()
        })
    };
    let ids = &ids[..ids.len() / STEP * STEP];
    set_prefill_gemm(PrefillGemm::Exact);
    let reference = run(ids, STEP);
    set_prefill_gemm(PrefillGemm::Fast);
    let fast = run(ids, STEP);
    set_prefill_gemm(PrefillGemm::Auto);
    // One token at a time: the logits after every STEP-th.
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
        out.into_iter().skip(STEP - 1).step_by(STEP).collect()
    };
    let (q32, q8k) = (decode(false), decode(true));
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
    };
    println!("{} ({} positions of {} tokens)", path.display(), reference.len(), ids.len());
    report("decode per 32 vs f32", &reference, &q32);
    report("decode per 256 vs f32", &reference, &q8k);
    report("prompt fast vs f32", &reference, &fast);
    report("per 256 vs per 32", &q32, &q8k);
    for (name, v) in &against {
        let vocab = reference[0].len();
        let rows: Vec<Vec<f32>> = v.chunks_exact(vocab).map(<[f32]>::to_vec).collect();
        anyhow::ensure!(
            rows.len() == reference.len(),
            "{name}: {} rows, {} positions here",
            rows.len(),
            reference.len()
        );
        report(&format!("{name} vs f32"), &reference, &rows);
        report(&format!("{name} vs per 256"), &q8k, &rows);
        report(&format!("{name} vs per 32"), &q32, &rows);
        report(&format!("{name} vs prompt fast"), &fast, &rows);
    }
    if gpu && !gemma {
        // (A model loaded after the backend, its decode plans built at its first step, from
        // files of its own: the CPU runs interleaved GGUF weights in place for their kernels.)
        drop(run);
        oxinfer::gpu::init(&oxinfer::platform::detect(), oxinfer::platform::DevicePref::Auto)?;
        let files = ModelFiles::open(&path, true)?;
        let m = oxinfer::qwen::QwenModel::load(oxinfer::config::QwenConfig::load(&path)?, &files, Quant::Q8)?;
        let mut s = m.new_session();
        let dev: Vec<Vec<f32>> = ids.iter().map(|&t| m.forward(&mut s, &[t])).skip(STEP - 1).step_by(STEP).collect();
        report("GPU decode vs f32", &reference, &dev);
        report("GPU vs CPU per 256", &q8k, &dev);
    }
    Ok(())
}
