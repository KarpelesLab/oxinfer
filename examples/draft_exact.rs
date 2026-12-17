//! Measures what a drafter's replies are under an engine configuration: for 8 prompts, the
//! reply of a session that held nothing (an engine loaded for the request) and the reply of a
//! session that served other requests before (one engine for a warm-up request and the 8 in
//! turn), with their decoding rates. Each reply's tokens go to a file, one line a reply, so
//! that two configurations (a drafter with fast or exact verification, plain decoding) are
//! compared with `diff` or `comm`.
//!
//! ```sh
//! cargo run --release --example draft_exact -- MODEL OUT [--max-tokens N] [--used-only] \
//!     [--bits] [key=value ...]
//! ```
//!
//! `key=value` are engine options (`mtp=1`, `draft=none`, `lookup=0`, `fast_verify=0`, ...).
//! `OUT.fresh` and `OUT.used` hold `prompt<TAB>tokens`; the rates are printed. `--used-only`
//! skips the engines loaded per request (for timing runs). `--bits` asks for the 4 most likely
//! tokens of each step and writes their log-probabilities' bits after the tokens (`OUT.*`
//! then compare in rounding too; without it they compare the texts).

use anyhow::{Context, Result};
use oxinfer::engine::{Delta, Engine, EngineOptions, Flow, Message};
use std::fmt::Write as _;

fn quiet(_: &Delta) -> Flow {
    Flow::Continue
}

const PROMPTS: [&str; 8] = [
    "Write a Python function that merges two sorted lists into one sorted list, with a docstring and three tests.",
    "Explain how a bill becomes a law in a parliamentary system, in about two hundred words.",
    "Write a short story about a lighthouse keeper who finds a message in a bottle.",
    "Solve step by step: a train leaves at 9:40 and travels 312 km at 78 km/h. When does it arrive, and how far has it gone by 11:10?",
    "Here is a function:\n\nfn total(v: &[u32]) -> u32 {\n    let mut t = 0;\n    for i in 0..v.len() {\n        t += v[i];\n    }\n    t\n}\n\nRewrite it with iterators, then write it again so that it returns u64 and cannot overflow, and explain each change.",
    "List ten countries with their capitals and one fact about each, as a table.",
    "Translate into French, then into German: \"The weather was fine in the morning, but by noon the wind had turned and the boats came back to the harbour one after another.\"",
    "What are the main differences between TCP and UDP? Give an example of a protocol built on each.",
];
const WARM_UP: &str = "Describe the water cycle to a child, in a few sentences.";

fn main() -> Result<()> {
    let usage = "usage: draft_exact MODEL OUT [--max-tokens N] [--used-only] [--bits] [key=value ...]";
    let mut args = std::env::args().skip(1);
    let model = args.next().context(usage)?;
    let out = args.next().context(usage)?;
    let (mut max_tokens, mut used_only, mut bits) = (300usize, false, false);
    let mut opts = EngineOptions::default();
    opts.prompt_cache = None;
    while let Some(a) = args.next() {
        match a.as_str() {
            "--max-tokens" => max_tokens = args.next().context("--max-tokens N")?.parse()?,
            "--used-only" => used_only = true,
            "--bits" => bits = true,
            kv => {
                let (k, v) = kv.split_once('=').with_context(|| format!("unknown argument {kv}"))?;
                opts.set(k, v)?;
            }
        }
    }
    let load = || -> Result<Engine> {
        let mut e = Engine::load(&model, &opts)?;
        e.config_mut().max_tokens = max_tokens;
        e.config_mut().think = false;
        e.config_mut().logprobs = bits.then_some(4);
        Ok(e)
    };
    let ask = |q: &str| vec![Message::system("You are a helpful assistant."), Message::user(q)];
    // (tokens, seconds, forwards, drafted, accepted) of the replies of a pass.
    let run = |name: &str, fresh: bool| -> Result<()> {
        let mut used = if fresh { None } else { Some(load()?) };
        if let Some(e) = &mut used {
            e.chat(&ask(WARM_UP), &mut quiet)?;
        }
        let (mut lines, mut rates) = (String::new(), Vec::new());
        let (mut n, mut secs, mut fw, mut dr, mut acc) = (0usize, 0f64, 0usize, 0usize, 0usize);
        for (i, q) in PROMPTS.iter().enumerate() {
            let mut own;
            let e = match &mut used {
                Some(e) => e,
                None => {
                    own = load()?;
                    &mut own
                }
            };
            let r = e.chat(&ask(q), &mut quiet)?;
            let s = &r.stats;
            let toks: Vec<String> = r.tokens.iter().map(u32::to_string).collect();
            let top: Vec<String> = r
                .logprobs
                .iter()
                .flat_map(|l| l.top.iter().map(|&(k, p)| format!("{k}:{:08x}", p.to_bits())))
                .collect();
            let _ = writeln!(lines, "{i}\t{}\t{}", toks.join(" "), top.join(" "));
            rates.push(s.decode_tok_s());
            n += s.generated_tokens;
            secs += s.decode_secs;
            fw += s.forwards;
            dr += s.drafted;
            acc += s.accepted;
        }
        std::fs::write(format!("{out}.{name}"), lines)?;
        rates.sort_by(f64::total_cmp);
        println!(
            "{name}: {n} tokens at {:.1} tok/s (replies {:.1} to {:.1}, median {:.1}), {fw} forwards, {acc} of {dr} drafts accepted",
            n as f64 / secs.max(1e-9),
            rates[0],
            rates[rates.len() - 1],
            (rates[3] + rates[4]) / 2.0,
        );
        Ok(())
    };
    if !used_only {
        run("fresh", true)?;
    }
    run("used", false)
}
