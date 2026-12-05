//! A looped Qwen4 (`oxinfer::qwen4_loop`) at several depths over one text: the teacher-forced
//! negative log-likelihood of the text's tokens at each depth, how far each depth's
//! distributions are from the first one's (KL, top-1 agreement), then greedy decoding speed.
//!
//! ```text
//! qwen4_loop_check MODEL TEXT_FILE --loop ADAPTER [--depths 1,2,3] [--tokens N] [--chunk N]
//!                  [--cd OMEGA] [--decode N] [--cpu]
//! ```
//!
//! MODEL is the base (a GGUF file or folder, or a repo id), ADAPTER the loop adapter
//! (`ckpt_best.safetensors`, a folder or a repo id). The text is tokenized raw (no template), its
//! first N tokens (default 1024) fed in passes of `--chunk` (default 256) tokens; depth 1 is the
//! base model. `--decode N` then decodes N greedy tokens one at a time after the text and gives
//! the rate.

use anyhow::{Context, Result};
use oxinfer::qwen::QwenModel;
use oxinfer::safetensors::ModelFiles;
use std::path::Path;
use std::time::Instant;

fn log_softmax(v: &[f32]) -> Vec<f32> {
    let m = v.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let lse = m + v.iter().map(|&x| (x as f64 - m).exp()).sum::<f64>().ln();
    v.iter().map(|&x| (x as f64 - lse) as f32).collect()
}

fn argmax(v: &[f32]) -> usize {
    v.iter().enumerate().max_by(|p, q| p.1.total_cmp(q.1)).unwrap().0
}

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let usage = "usage: qwen4_loop_check MODEL TEXT_FILE --loop ADAPTER [--depths 1,2,3] [--tokens N] [--chunk N] [--cd OMEGA] [--decode N] [--cpu]";
    let (model, text) = (a.first().context(usage)?, a.get(1).context(usage)?);
    let opt = |k: &str| a.iter().position(|x| x == k).and_then(|i| a.get(i + 1)).cloned();
    let adapter = opt("--loop").context(usage)?;
    let depths: Vec<usize> = opt("--depths")
        .unwrap_or_else(|| "1,2,3".into())
        .split(',')
        .map(str::parse)
        .collect::<Result<_, _>>()?;
    let n_tok: usize = opt("--tokens").map_or(Ok(1024), |v| v.parse())?;
    let chunk: usize = opt("--chunk").map_or(Ok(256), |v| v.parse())?;
    let n_dec: usize = opt("--decode").map_or(Ok(0), |v| v.parse())?;
    let cd: Option<f32> = opt("--cd").map(|v| v.parse()).transpose()?;
    let dev = if a.iter().any(|x| x == "--cpu") {
        oxinfer::platform::DevicePref::Cpu
    } else {
        oxinfer::platform::DevicePref::Auto
    };
    oxinfer::gpu::init(&oxinfer::platform::detect(), dev)?;
    let dir = oxinfer::engine::resolve_model(model, None)?;
    let dir = Path::new(&dir);
    let ck = oxinfer::qwen4_loop::resolve(&adapter, None)?;
    let body = std::fs::read_to_string(text).with_context(|| text.clone())?;
    let tok = oxinfer::engine::load_tokenizer(dir)?;
    let mut ids = tok.encode(body.as_str(), false)?.get_ids().to_vec();
    ids.truncate(n_tok);
    let n = ids.len();
    let files = ModelFiles::open(dir, false)?;
    let mut m = QwenModel::load(oxinfer::config::QwenConfig::load(dir)?, &files, oxinfer::model::Quant::Bf16)?;
    let vocab = m.cfg.vocab_size;
    if let Some(dd) = opt("--dump") {
        return dump(&mut m, &ck, &ids[..n.min(chunk)], Path::new(&dd));
    }
    println!("{n} tokens of {text}, passes of {chunk}");
    // The first depth's log-probabilities at every position, to compare the others with.
    let mut first: Option<Vec<f32>> = None;
    for &depth in &depths {
        let mut o = oxinfer::qwen4_loop::LoopOptions::default();
        o.depth = Some(depth);
        o.cd_omega = cd;
        m.attach_loop(&ck, &o)?;
        let mut sess = m.new_session();
        let t0 = Instant::now();
        let (mut nll, mut kl_sum, mut kl_max, mut same) = (0f64, 0f64, 0f64, 0usize);
        let keep = first.is_none() && depths.len() > 1;
        let mut lps = if keep { vec![0f32; n * vocab] } else { Vec::new() };
        let mut last = Vec::new();
        for (ci, c) in ids.chunks(chunk.max(1)).enumerate() {
            let hs = m.forward_hidden_mm(&mut sess, c, &[]);
            let logits = m.logits(&hs, c.len());
            for (j, row) in logits.chunks_exact(vocab).enumerate() {
                let p = ci * chunk + j;
                let lp = log_softmax(row);
                if p + 1 < n {
                    nll -= lp[ids[p + 1] as usize] as f64;
                }
                if let Some(f) = &first {
                    let fp = &f[p * vocab..(p + 1) * vocab];
                    let kl: f64 = fp.iter().zip(&lp).map(|(&q, &r)| (q as f64).exp() * (q as f64 - r as f64)).sum();
                    kl_sum += kl;
                    kl_max = kl_max.max(kl);
                    same += (argmax(fp) == argmax(&lp)) as usize;
                }
                if keep {
                    lps[p * vocab..(p + 1) * vocab].copy_from_slice(&lp);
                }
                last = row.to_vec();
            }
        }
        let secs = t0.elapsed().as_secs_f64();
        print!(
            "depth {depth}: NLL {:.4} nats/token (ppl {:.3}), prefill {:.1} tok/s",
            nll / (n - 1) as f64,
            (nll / (n - 1) as f64).exp(),
            n as f64 / secs
        );
        if first.is_some() {
            print!(
                "; against depth {}: KL mean {:.3e} max {:.3e}, same top-1 {same}/{n}",
                depths[0],
                kl_sum / n as f64,
                kl_max
            );
        }
        println!();
        if keep {
            first = Some(lps);
        }
        if n_dec > 0 {
            let mut t = argmax(&last) as u32;
            let mut out = vec![t];
            let t1 = Instant::now();
            for _ in 1..n_dec {
                let l = m.forward(&mut sess, &[t]);
                t = argmax(&l) as u32;
                out.push(t);
            }
            let secs = t1.elapsed().as_secs_f64();
            println!(
                "  decode: {} tokens in {secs:.2}s, {:.2} tok/s: {:?}",
                n_dec - 1,
                (n_dec - 1) as f64 / secs,
                tok.decode(&out, false)?
            );
        }
    }
    Ok(())
}

/// `--dump DIR`: the adapter's own math on real activations, for a check against the
/// authors' code. The base's streams entering the core (`anchor.f32`) and leaving it
/// (`exit.f32`) for the tokens `ids`, then at depth 3: the workspace entry of each extra pass
/// from them (`entry_P.f32`), each mixer of each pass on that entry with the exit as the
/// previous pass's (`mix_P_L.f32`), and LoopCD-Hidden with omega 0.15 of the second entry
/// against the exit (`cd.f32`); `meta.json` says the shapes.
fn dump(m: &mut QwenModel, ck: &Path, ids: &[u32], dir: &Path) -> Result<()> {
    std::fs::create_dir_all(dir)?;
    let put = |name: &str, v: &[f32]| -> Result<()> {
        Ok(std::fs::write(
            dir.join(name),
            v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>(),
        )?)
    };
    let mut o = oxinfer::qwen4_loop::LoopOptions::default();
    o.depth = Some(1);
    m.attach_loop(ck, &o)?;
    let (cs, ce) = {
        let lp = m.loop_adapter().unwrap();
        (lp.core_start, lp.core_end)
    };
    let mut sess = m.new_session();
    sess.capture = vec![cs - 1, ce - 1];
    m.forward_hidden_mm(&mut sess, ids, &[]);
    let (anchor, exit) = (sess.captured[0].1.clone(), sess.captured[1].1.clone());
    let t = ids.len();
    put("anchor.f32", &anchor)?;
    put("exit.f32", &exit)?;
    o.depth = Some(3);
    o.cd_omega = Some(0.15);
    m.attach_loop(ck, &o)?;
    let lp = m.loop_adapter().unwrap();
    let mut last = Vec::new();
    for p in 1..3 {
        let mut x = vec![0f32; anchor.len()];
        lp.entry(p, &anchor, &exit, t, &mut x);
        put(&format!("entry_{p}.f32"), &x)?;
        for (mi, l) in lp.mixer_layers().into_iter().enumerate() {
            let mut y = x.clone();
            lp.mix(p, mi, &mut y, &exit, t);
            put(&format!("mix_{p}_{l}.f32"), &y)?;
        }
        last = x;
    }
    lp.loop_cd(&mut last, &exit, t);
    put("cd.f32", &last)?;
    let meta = serde_json::json!({"tokens": t, "width": anchor.len() / t, "mixers": lp.mixer_layers(), "depth": 3, "cd_omega": 0.15});
    std::fs::write(dir.join("meta.json"), serde_json::to_vec_pretty(&meta)?)?;
    println!("wrote {} tokens' streams to {}", t, dir.display());
    Ok(())
}
