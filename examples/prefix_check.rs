//! Whether a reply depends on what its session held: the same prompt on a fresh session, on a
//! session that holds the prompt already (its last token is read again), and on sessions that
//! hold its first K tokens followed by other tokens (the rest is read as a suffix).
//!
//! ```text
//! prefix_check MODEL TEXT_FILE [n=64] [top=20] [tokens=N] [cuts=K,K,...] [key=value ...]
//! ```
//!
//! `tokens=N` takes the first N IDs of the text (the Gemma BOS included); `cuts` defaults to
//! 1, 8, 31, 32, 33, N/2, N-33, N-2 and N-1. Other options are `EngineOptions` keys (default
//! `draft=none lookup=0 mtp=0`). Each line gives the tokens the session held, how many of the
//! `n` greedy tokens are the fresh session's, how many steps have the bits of its top
//! log-probabilities, the largest difference of a log-probability at the first step, and the
//! prompt's time; a last line, what starting a session over took (`Engine::reset`). Exits with
//! an error when a reply is not the fresh one.
//!
//! With the default `prompt_reuse=exact` a raw prompt keeps a session's cache up to the last
//! prefill chunk the two prompts share from their start (all but its last token when it is the
//! same prompt; nothing under a chunk: `prefill_chunk=N` sets one), and every line has the
//! fresh session's bits. With `prompt_cut_min=N` (0 by default; a chunk at most) a prompt
//! shorter than N is read whole in one pass, its last token with it, and nothing of it is
//! kept.
//! `prompt_reuse=any` keeps the longest shared prefix, as the engine did before, and shows
//! what the kernels of a device make of a pass of another length (docs/performance.md, "What
//! a prompt keeps of its session").

use anyhow::{Context, Result, ensure};
use oxinfer::engine::{Engine, EngineOptions, Family, Flow, Reply};

fn run(e: &mut Engine, ids: &[u32]) -> Result<Reply> {
    e.complete_ids_cached(ids, &mut |_| Flow::Continue)
}

/// (tokens the same, steps with the same bits, first step's largest log-probability difference)
fn against(a: &Reply, b: &Reply) -> (usize, usize, f32) {
    let same = a.tokens.iter().zip(&b.tokens).take_while(|(p, q)| p == q).count();
    let bits = a
        .logprobs
        .iter()
        .zip(&b.logprobs)
        .take_while(|(p, q)| {
            p.top.len() == q.top.len() && p.top.iter().zip(&q.top).all(|(x, y)| x.0 == y.0 && x.1.to_bits() == y.1.to_bits())
        })
        .count();
    let first = match (a.logprobs.first(), b.logprobs.first()) {
        (Some(p), Some(q)) => p
            .top
            .iter()
            .filter_map(|&(t, l)| q.top.iter().find(|e| e.0 == t).map(|&(_, m)| (l - m).abs()))
            .fold(0.0, f32::max),
        _ => f32::NAN,
    };
    (same, bits, first)
}

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let usage = "usage: prefix_check MODEL TEXT_FILE [n=64] [top=20] [tokens=N] [cuts=K,K,...] [key=value ...]";
    let (model, text) = (a.first().context(usage)?, a.get(1).context(usage)?);
    let mut opts = EngineOptions::default();
    for (k, v) in [("draft", "none"), ("lookup", "0"), ("mtp", "0")] {
        opts.set(k, v)?;
    }
    let (mut n, mut top, mut tokens, mut cuts) = (64usize, 20usize, None, None);
    for kv in &a[2..] {
        let (k, v) = kv.split_once('=').context("options are key=value")?;
        match k {
            "n" => n = v.parse()?,
            "top" => top = v.parse()?,
            "tokens" => tokens = Some(v.parse::<usize>()?),
            "cuts" => cuts = Some(v.split(',').map(str::parse).collect::<Result<Vec<usize>, _>>()?),
            _ => opts.set(k, v)?,
        }
    }
    let mut e = Engine::load(model, &opts)?;
    let mut prompt = std::fs::read_to_string(text)?;
    if matches!(e.info().family, Family::Gemma4 | Family::Gemma3) {
        prompt.insert_str(0, "<bos>");
    }
    let encoded = e.tokenizer().encode(prompt.as_str(), false)?;
    let all = encoded.get_ids().to_vec();
    let len = tokens.unwrap_or(all.len());
    let ids = all.get(..len).context("prompt shorter than tokens=N")?;
    ensure!(len >= 4, "a prompt of 4 tokens at least");
    let c = e.config_mut();
    c.max_tokens = n;
    c.logprobs = (top > 0).then_some(top);
    let mut cuts = cuts.unwrap_or_else(|| vec![1, 8, 31, 32, 33, len / 2, len.saturating_sub(33), len - 2, len - 1]);
    cuts.retain(|&k| k >= 1 && k < len);
    cuts.sort_unstable();
    cuts.dedup();

    let fresh = run(&mut e, ids)?;
    ensure!(fresh.stats.cached_tokens == 0, "the first prompt found a cache");
    println!(
        "{} on {}: {len} prompt tokens, {} generated",
        model.rsplit('/').next().unwrap_or(model),
        e.info().device,
        fresh.tokens.len()
    );
    println!(
        "{:>8} {:>8} {:>10} {:>10} {:>12} {:>10}",
        "held", "cached", "tokens", "bits", "first step", "prompt ms"
    );
    let mut bad = 0;
    let mut line = |name: &str, r: &Reply| {
        let (same, bits, first) = against(&fresh, r);
        let total = fresh.tokens.len().max(r.tokens.len());
        bad += usize::from(same != total);
        println!(
            "{name:>8} {:>8} {:>10} {:>10} {first:>12.3e} {:>10.2}",
            r.stats.cached_tokens,
            format!("{same}/{total}"),
            format!("{bits}/{}", fresh.logprobs.len()),
            r.stats.prefill_secs * 1e3
        );
    };
    line("fresh", &fresh);
    // The session holds the prompt and its reply: the prompt's last token is read again.
    let again = run(&mut e, ids)?;
    line("all", &again);
    // What starting over costs (`Engine::start_over`), ms: the smallest and the largest.
    let mut resets = (f64::MAX, 0f64);
    let mut reset = |e: &mut Engine| {
        let t = std::time::Instant::now();
        e.start_over();
        let ms = t.elapsed().as_secs_f64() * 1e3;
        resets = (resets.0.min(ms), resets.1.max(ms));
    };
    reset(&mut e);
    let r = run(&mut e, ids)?;
    line("fresh", &r);
    for &k in &cuts {
        // A session that read the first k tokens and then others.
        reset(&mut e);
        let mut other = ids[..k].to_vec();
        other.extend(ids[k..].iter().rev().skip_while(|&&t| t == ids[k]));
        if other.len() == k {
            other.push(ids[k].wrapping_add(1) % 1000);
        }
        e.config_mut().max_tokens = 2;
        run(&mut e, &other)?;
        e.config_mut().max_tokens = n;
        let r = run(&mut e, ids)?;
        line(&k.to_string(), &r);
    }
    println!("starting over: {:.2} to {:.2} ms", resets.0, resets.1);
    ensure!(bad == 0, "{bad} replies are not the fresh session's");
    Ok(())
}
