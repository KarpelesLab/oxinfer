//! Greedy reference run of a Qwen3.5-family model, the counterpart of
//! `tools/llama_logits_dump.cpp` (same output format, so the two can be compared):
//!
//! ```text
//! qwen_greedy_dump MODEL TEXT|@IDS_FILE N_GEN OUT.bin [--cpu] [--quant q8|q4] [--chunk N] [--ids-out FILE] [--all] [--exact] [--forward]
//! qwen_greedy_dump --compare A.bin B.bin VOCAB
//! qwen_greedy_dump --kl REF.bin RUN.bin VOCAB [REF_SKIP [RUN_SKIP]]
//! ```
//!
//! Feeds the prompt (raw text, tokenized without a template, or `@file` of whitespace-separated
//! token ids) as one batch (`--chunk N`: N tokens at a time; up to 7, quantized weights then take
//! the decode kernels for the prompt too), then generates `N_GEN` tokens greedily one at a time.
//! Writes the f32 logits row of the prompt's last position and of every generated token, and
//! prints the chosen ids; `--ids-out` writes the prompt's token ids (the other tool's
//! `IDS_FILE`). `--compare` reports, per step, both top tokens and the largest log-probability
//! difference over the first file's top 10.
//!
//! `--all` writes every prompt position, including across `--chunk` boundaries.
//! The output head projects the earlier positions together and the final position on its own.
//! `--exact` runs the
//! accelerator's exact kernels (`oxinfer::gpu::set_exact`). `--kl` compares two files row by row
//! after skipping `REF_SKIP` / `RUN_SKIP` rows (a run's rows against a float pass over the
//! prompt and the run's own tokens, written with `--all`): per row the KL divergence of the
//! run's distribution from the reference's, the largest logit difference, and whether the top
//! token is the same; then the mean, the median and the largest of each.

use anyhow::{Context, Result};
use oxinfer::qwen::QwenModel;
use oxinfer::safetensors::ModelFiles;
use std::path::Path;

/// The CLI's allocator (large buffers on transparent huge pages, Linux), so the tool measures
/// what the CLI runs.
#[cfg(target_os = "linux")]
#[global_allocator]
static ALLOC: oxinfer::huge_alloc::HugeAlloc = oxinfer::huge_alloc::HugeAlloc;

fn read(p: &str) -> Result<Vec<f32>> {
    Ok(std::fs::read(p)?
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect())
}

fn argmax(v: &[f32]) -> usize {
    v.iter().enumerate().max_by(|p, q| p.1.total_cmp(q.1)).unwrap().0
}

fn compare(a: &str, b: &str, vocab: usize) -> Result<()> {
    let (x, y) = (read(a)?, read(b)?);
    let lse = |v: &[f32]| {
        let m = v.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
        m + v.iter().map(|&t| (t as f64 - m).exp()).sum::<f64>().ln()
    };
    let (mut same, mut worst, mut split) = (0, 0f64, None);
    let steps = (x.len() / vocab).min(y.len() / vocab);
    for (i, (p, q)) in x.chunks_exact(vocab).zip(y.chunks_exact(vocab)).enumerate() {
        let (lp, lq) = (lse(p), lse(q));
        let mut idx: Vec<usize> = (0..vocab).collect();
        idx.sort_unstable_by(|&a, &b| p[b].total_cmp(&p[a]));
        let d = idx[..10]
            .iter()
            .map(|&t| ((p[t] as f64 - lp) - (q[t] as f64 - lq)).abs())
            .fold(0f64, f64::max);
        let (tp, tq) = (argmax(p), argmax(q));
        if tp != tq {
            // After the first different token the two runs see different contexts.
            split.get_or_insert((i, tp, tq, (p[tp] as f64 - lp).exp(), (p[tq] as f64 - lp).exp()));
        }
        if split.is_none() {
            same += 1;
            worst = worst.max(d);
        }
    }
    println!("{same}/{steps} greedy steps identical, top-10 log-probabilities within {worst:.3} over them");
    if let Some((i, tp, tq, pp, pq)) = split {
        println!("first difference at step {i}: {tp} (p {pp:.3}) vs {tq} (p {pq:.3} in the first run)");
    }
    Ok(())
}

/// `--kl`: see the module docs.
fn kl(a: &[String]) -> Result<()> {
    let (x, y, vocab) = (read(&a[1])?, read(&a[2])?, a[3].parse::<usize>()?);
    let skip = |i: usize| a.get(i).map_or(Ok(0), |v| v.parse::<usize>());
    let (sx, sy) = (skip(4)?, skip(5)?);
    let lsm = |v: &[f32]| {
        let m = v.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
        let l = m + v.iter().map(|&t| (t as f64 - m).exp()).sum::<f64>().ln();
        v.iter().map(|&t| t as f64 - l).collect::<Vec<f64>>()
    };
    let (mut kls, mut diffs, mut same) = (Vec::new(), Vec::new(), 0);
    for (i, (p, q)) in x.chunks_exact(vocab).skip(sx).zip(y.chunks_exact(vocab).skip(sy)).enumerate() {
        let (lp, lq) = (lsm(p), lsm(q));
        let k: f64 = lp.iter().zip(&lq).map(|(a, b)| a.exp() * (a - b)).sum();
        let d = p.iter().zip(q).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        let (tp, tq) = (argmax(p), argmax(q));
        // The reference's margin: its top token over its second.
        let second = lp
            .iter()
            .enumerate()
            .filter(|&(j, _)| j != tp)
            .map(|(_, &v)| v)
            .fold(f64::NEG_INFINITY, f64::max);
        println!(
            "{i:4} kl {k:9.3e} dlogit {d:7.4} ref {tp:6} run {tq:6} ref_margin {:7.4}{}",
            lp[tp] - second,
            if tp == tq { "" } else { "  TOP DIFFERS" }
        );
        same += (tp == tq) as usize;
        kls.push(k);
        diffs.push(d as f64);
    }
    let stat = |v: &mut Vec<f64>| {
        v.sort_by(f64::total_cmp);
        let n = v.len().max(1);
        (
            v.iter().sum::<f64>() / n as f64,
            v.get(n / 2).copied().unwrap_or(0.0),
            v.last().copied().unwrap_or(0.0),
        )
    };
    let n = kls.len();
    let over = kls.iter().filter(|&&k| k > 1e-4).count();
    let ((km, kmed, kmax), (dm, dmed, dmax)) = (stat(&mut kls), stat(&mut diffs));
    println!(
        "rows {n} same_top {same} kl_over_1e-4 {over} kl mean {km:.3e} median {kmed:.3e} max {kmax:.3e} dlogit mean {dm:.4} median {dmed:.4} max {dmax:.4}"
    );
    Ok(())
}

/// Retain earlier chunks only when their logits are requested. Reuse
/// the first forward's allocation for the common single-chunk case.
fn collect_hidden(ids: &[u32], chunk: usize, all: bool, mut forward: impl FnMut(&[u32]) -> Vec<f32>) -> Vec<f32> {
    let mut hs = Vec::new();
    for c in ids.chunks(chunk.max(1)) {
        let next = forward(c);
        if all && !hs.is_empty() {
            hs.extend(next);
        } else {
            hs = next;
        }
    }
    hs
}

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    if a.first().map(String::as_str) == Some("--compare") {
        return compare(&a[1], &a[2], a[3].parse()?);
    }
    if a.first().map(String::as_str) == Some("--kl") {
        return kl(&a);
    }
    if a.iter().any(|x| x == "--exact") {
        oxinfer::gpu::set_exact(true);
    }
    let all = a.iter().any(|x| x == "--all");
    let usage = "usage: qwen_greedy_dump MODEL TEXT|@IDS_FILE N_GEN OUT.bin [--cpu] [--quant q8|q4] [--chunk N] [--ids-out FILE] [--all] [--exact] [--forward]";
    let (model, text, n_gen, out) = (
        a.first().context(usage)?,
        a.get(1).context(usage)?,
        a.get(2).context(usage)?.parse::<usize>()?,
        a.get(3).context(usage)?,
    );
    let dev = if a.iter().any(|x| x == "--cpu") {
        oxinfer::platform::DevicePref::Cpu
    } else {
        oxinfer::platform::DevicePref::Auto
    };
    oxinfer::gpu::init(&oxinfer::platform::detect(), dev)?;
    let dir = oxinfer::engine::resolve_model(model, None)?;
    let dir = Path::new(&dir);
    let ids: Vec<u32> = match text.strip_prefix('@') {
        Some(f) => std::fs::read_to_string(f)?
            .split_whitespace()
            .map(str::parse)
            .collect::<Result<_, _>>()?,
        None => oxinfer::engine::load_tokenizer(dir)?
            .encode(text.as_str(), false)?
            .get_ids()
            .to_vec(),
    };
    if let Some(f) = a.iter().position(|x| x == "--ids-out").and_then(|i| a.get(i + 1)) {
        std::fs::write(f, ids.iter().map(u32::to_string).collect::<Vec<_>>().join(" "))?;
    }
    let cfg = oxinfer::config::QwenConfig::load(dir)?;
    let files = ModelFiles::open(dir, false)?;
    // `--quant`: quantize float weights at load, as the command line's flag does.
    let quant = match a.iter().position(|x| x == "--quant").and_then(|i| a.get(i + 1)).map(String::as_str) {
        Some("q8") => oxinfer::model::Quant::Q8,
        Some("q4") => oxinfer::model::Quant::Q4,
        Some(q) => anyhow::bail!("--quant takes q8 or q4, not {q:?}"),
        None => oxinfer::model::Quant::Bf16,
    };
    let m = QwenModel::load(cfg, &files, quant)?;
    let h = m.cfg.hidden_size;
    let mut sess = m.new_session();
    let mut rows: Vec<u8> = Vec::new();
    let mut chosen = Vec::with_capacity(n_gen);
    let mut next = ids.clone();
    let chunk: usize = a
        .iter()
        .position(|x| x == "--chunk")
        .and_then(|i| a.get(i + 1))
        .map_or(Ok(usize::MAX), |v| v.parse())?;
    // `--forward`: the steps through `QwenModel::forward` (the engine's step: on an accelerator
    // the output head is the device's too).
    let forward = a.iter().any(|x| x == "--forward");
    for step in 0..=n_gen {
        if forward && step > 0 {
            let l = m.forward(&mut sess, &next);
            rows.extend(l.iter().flat_map(|v| v.to_le_bytes()));
            if step == n_gen {
                break;
            }
            let t = argmax(&l) as u32;
            chosen.push(t);
            next = vec![t];
            continue;
        }
        let hs = collect_hidden(&next, chunk, all && step == 0, |c| {
            if step == 0 {
                oxinfer::kernels::lm_prefill(|| m.forward_hidden_mm(&mut sess, c, &[]))
            } else {
                m.forward_hidden_mm(&mut sess, c, &[])
            }
        });
        if all && step == 0 && hs.len() > h {
            let before = m.logits(&hs[..hs.len() - h], hs.len() / h - 1);
            rows.extend(before.iter().flat_map(|v| v.to_le_bytes()));
        }
        let l = m.logits(&hs[hs.len() - h..], 1);
        rows.extend(l.iter().flat_map(|v| v.to_le_bytes()));
        if step == n_gen {
            break;
        }
        let t = argmax(&l) as u32;
        chosen.push(t);
        next = vec![t];
    }
    std::fs::write(out, rows)?;
    println!("{}", chosen.iter().map(u32::to_string).collect::<Vec<_>>().join(" "));
    Ok(())
}

#[test]
fn all_includes_every_prompt_chunk() {
    let ids = [2, 7, 4, 1, 8];
    let forward = |c: &[u32]| c.iter().flat_map(|&id| [id as f32, -(id as f32)]).collect::<Vec<_>>();
    for size in [1, 2, 3, ids.len(), usize::MAX] {
        assert_eq!(collect_hidden(&ids, size, true, forward), forward(&ids));
        assert_eq!(
            collect_hidden(&ids, size, false, forward),
            forward(ids.chunks(size).next_back().unwrap())
        );
    }
}
