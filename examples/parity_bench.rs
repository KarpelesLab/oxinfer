//! llama-bench style throughput through the `engine` API, warm (one warm-up pass first, as
//! llama-bench does): prompt processing of exactly N tokens, the BOS included as llama-bench
//! counts it (raw text cut from `tools/bench/corpus.txt`), and plain decoding of G tokens after
//! a short prompt, best and median of R repetitions:
//! `cargo run --release --example parity_bench -- MODEL [pp=512,2048] [tg=128] [reps=3] [key=value ...]`
//! (other options are `EngineOptions` keys, e.g. `device=cpu`, `lookup=0`, `draft=none`;
//! `start_over=1` starts each run as a server's request that shares nothing with its session's
//! does (`Engine::start_over`: the session's buffers kept), not in a new session;
//! `chain_ab=1` measures decoding with the greedy chain off and on, run by run alternated;
//! `depth=8192,32768` measures decoding of G tokens after a prompt of each length instead;
//! `pp_depth=16384,65536` measures prompt processing of each N tokens appended after a prompt of
//! each length instead (llama-bench `-p N -d D`);
//! `text=FILE` takes the prompts from FILE rather than the corpus;
//! `OXINFER_BENCH_CARD_MB=N` measures on a CUDA card of N MiB, `oxinfer::cuda::set_card`).

use anyhow::{Context, ensure};
use oxinfer::engine::{Engine, EngineOptions, Family, Flow};

/// The CLI's allocator (large buffers on transparent huge pages, Linux), so the tool measures
/// what the CLI runs.
#[cfg(target_os = "linux")]
#[global_allocator]
static ALLOC: oxinfer::huge_alloc::HugeAlloc = oxinfer::huge_alloc::HugeAlloc;

fn prompt_length(pps: &[usize], depths: &[usize], pp_depths: &[usize]) -> anyhow::Result<usize> {
    ensure!(
        !pps.iter().chain(depths).chain(pp_depths).any(|&n| n == 0),
        "lengths must be positive"
    );
    let n = pps.iter().copied().max().unwrap_or(0);
    let d = pp_depths.iter().copied().max().unwrap_or(0);
    let total = d.checked_add(n).context("pp_depth + pp overflows")?;
    Ok(total.max(64).max(depths.iter().copied().max().unwrap_or(0)))
}

fn main() -> anyhow::Result<()> {
    // `OXINFER_BENCH_CARD_MB=N`: a CUDA card of N MiB (`cuda::set_card`: its free memory what this
    // process has not allocated of them), to measure a smaller card's splits on a larger one.
    #[cfg(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32"))))]
    if let Some(mb) = std::env::var("OXINFER_BENCH_CARD_MB").ok().and_then(|v| v.parse::<u64>().ok()) {
        oxinfer::cuda::set_card(Some(mb << 20), 0);
    }
    let mut args = std::env::args().skip(1);
    let model = args
        .next()
        .context("usage: parity_bench MODEL [pp=..] [tg=N] [reps=N] [key=value ...]")?;
    let mut opts = EngineOptions::default();
    let (mut pps, mut tg, mut reps) = (vec![512usize, 2048], 128usize, 3usize);
    let mut depths: Vec<usize> = Vec::new();
    let mut pp_depths: Vec<usize> = Vec::new();
    let mut chain_ab = false;
    let mut start_over = false;
    let mut text: Option<String> = None;
    for kv in args {
        let (k, v) = kv.split_once('=').context("options are key=value")?;
        match k {
            "pp" => {
                pps = v
                    .split(',')
                    .filter(|s| !s.is_empty())
                    .map(|s| s.parse())
                    .collect::<Result<_, _>>()?
            }
            "tg" => tg = v.parse()?,
            "depth" => {
                depths = v
                    .split(',')
                    .filter(|s| !s.is_empty())
                    .map(|s| s.parse())
                    .collect::<Result<_, _>>()?
            }
            "pp_depth" => {
                pp_depths = v
                    .split(',')
                    .filter(|s| !s.is_empty())
                    .map(|s| s.parse())
                    .collect::<Result<_, _>>()?
            }
            "reps" => reps = v.parse()?,
            "chain_ab" => chain_ab = v == "1",
            "start_over" => start_over = v == "1",
            "text" => text = Some(v.to_string()),
            _ => opts.set(k, v)?,
        }
    }
    ensure!(reps > 0, "reps must be positive");
    ensure!(pp_depths.is_empty() || !pps.is_empty(), "pp_depth needs pp lengths");
    ensure!(depths.is_empty() || tg > 0, "depth needs tg > 0");
    let longest = prompt_length(&pps, &depths, &pp_depths)?;
    let mut e = Engine::load(&model, &opts)?;
    let i = e.info();
    eprintln!(
        "[{} ({:?}, {:?}) on {} with {} threads]",
        i.model_type, i.family, i.quant, i.device, i.threads
    );
    let corpus = std::fs::read_to_string(
        text.as_deref()
            .unwrap_or(concat!(env!("CARGO_MANIFEST_DIR"), "/tools/bench/corpus.txt")),
    )?;
    // Keep the exact IDs, including cuts through a multibyte character. Decoding and
    // re-encoding such a cut can change the length. Only the initial prefix gets a BOS.
    let encoded = e.tokenizer().encode(corpus.as_str(), false)?;
    let body = encoded.get_ids();
    ensure!(!body.is_empty(), "empty tokenized corpus");
    let mut ids = Vec::new();
    ids.try_reserve_exact(longest)?;
    if matches!(e.info().family, Family::Gemma4 | Family::Gemma3) {
        ids.push(e.tokenizer().token_to_id("<bos>").context("missing Gemma BOS")?);
    }
    ids.extend(body.iter().copied().cycle().take(longest - ids.len()));
    let run = |e: &mut Engine, prompt: &[u32], max: usize| -> anyhow::Result<(usize, f64, usize, f64)> {
        if start_over {
            e.start_over();
        } else {
            e.reset();
        }
        e.config_mut().max_tokens = max;
        e.complete_ids(prompt, &mut |_| Flow::Continue)?;
        let s = e.stats();
        Ok((s.prompt_tokens, s.prefill_tok_s(), s.generated_tokens, s.decode_tok_s()))
    };
    run(&mut e, &ids[..64], 4)?;
    let stat = |mut v: Vec<f64>| {
        v.sort_by(|a, b| b.total_cmp(a));
        format!(
            "best {:.1} median {:.1} (all {:?})",
            v[0],
            v[v.len() / 2],
            v.iter().map(|x| (x * 10.0).round() / 10.0).collect::<Vec<_>>()
        )
    };
    // Prompt processing at depth: N more tokens after a prompt of D (the same context continued).
    for &d in &pp_depths {
        let prefix = &ids[..d];
        for &n in &pps {
            let chunk = &ids[d..d + n];
            let mut v = Vec::new();
            let mut toks = 0;
            for _ in 0..reps {
                // Generating a token here would feed it as an extra ID in the measured pass.
                run(&mut e, prefix, 0)?;
                e.config_mut().max_tokens = 1;
                e.complete_ids(chunk, &mut |_| Flow::Continue)?;
                let s = e.stats();
                toks = s.prompt_tokens;
                v.push(s.prefill_tok_s());
            }
            println!("pp{n} @ d{d} ({toks} tok): {}", stat(v));
        }
    }
    for &n in if pp_depths.is_empty() { &pps[..] } else { &[] } {
        let p = &ids[..n];
        // A warm-up at this size (plans and scratch are sized on first use).
        run(&mut e, p, 1)?;
        let mut v = Vec::new();
        let mut toks = 0;
        // (A profile covers the measured passes only.)
        oxinfer::gpu::pf_reset();
        for _ in 0..reps {
            let (t, r, _, _) = run(&mut e, p, 1)?;
            toks = t;
            v.push(r);
        }
        println!("pp{n} ({toks} tok): {}", stat(v));
    }
    // Decoding at depth (llama-bench `-d D -n G`): G tokens after a prompt of D tokens.
    for &d in &depths {
        let p = &ids[..d];
        run(&mut e, p, 2)?;
        let mut v = Vec::new();
        let mut g = 0;
        for _ in 0..reps {
            let (_, _, n, r) = run(&mut e, p, tg)?;
            g = n;
            v.push(r);
        }
        println!("tg{tg} @ d{d} ({g} tok): {}", stat(v));
    }
    if !depths.is_empty() {
        // (depth runs replace the short-prompt decode)
    } else if tg > 0 && chain_ab {
        let p = &ids[..16];
        let (mut off, mut on) = (Vec::new(), Vec::new());
        let mut g = 0;
        for _ in 0..reps {
            for chain in [false, true] {
                oxinfer::gpu::set_decode_chain(Some(chain));
                let (_, _, n, r) = run(&mut e, p, tg)?;
                g = n;
                if chain { on.push(r) } else { off.push(r) }
            }
        }
        oxinfer::gpu::set_decode_chain(None);
        println!("tg{tg} ({g} tok) chain off: {}", stat(off));
        println!("tg{tg} ({g} tok) chain on: {}", stat(on));
    } else if tg > 0 {
        let p = &ids[..16];
        let mut v = Vec::new();
        let mut g = 0;
        for _ in 0..reps {
            let (_, _, n, r) = run(&mut e, p, tg)?;
            g = n;
            v.push(r);
        }
        println!("tg{tg} ({g} tok): {}", stat(v));
    }
    if std::env::var_os("OXINFER_PF_PROFILE").is_some() {
        oxinfer::gpu::pf_report();
        // The op-by-op path's launches (copies up, device time, copies down) over the whole run.
        if let Some(s) = oxinfer::gpu::active().and_then(|b| b.stats()) {
            eprintln!("[gpu: {s}]");
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn includes_warmup_and_continuation() {
        assert_eq!(prompt_length(&[], &[], &[]).unwrap(), 64);
        assert_eq!(prompt_length(&[8, 24], &[16], &[32, 64]).unwrap(), 88);
        assert_eq!(prompt_length(&[8], &[256], &[32]).unwrap(), 256);
        assert!(prompt_length(&[1], &[], &[usize::MAX]).is_err());
        assert!(prompt_length(&[0], &[], &[]).is_err());
    }
}
