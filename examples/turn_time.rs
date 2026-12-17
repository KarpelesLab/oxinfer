//! Times a conversation's next turn: how long the first token takes when a session holds the
//! conversation so far and reads only what is new (the reply as the client sends it back,
//! the template's tokens and the new message), and whether that reply has the bits of a
//! session that held nothing.
//!
//! ```sh
//! cargo run --release --example turn_time -- MODEL [--reply N] [--runs N] [key=value ...]
//! ```
//!
//! `key=value` are engine options (default `draft=none lookup=0 mtp=0`). For three
//! conversations and three follow-up messages of 2, 9 and 20 words: a first turn (a system
//! prompt and a question, a reply of `--reply` tokens, 4 by default), then the next turn on
//! the same session `--runs` times (3 by default; each after the first turn again), then on
//! a session that held nothing. Each line gives the prompt's tokens, how many of them the
//! session read, the time to the first token (smallest and largest of the runs, ms), the
//! same for the session that held nothing, and how many of the reply's steps (12 at most) have
//! that session's bits (the 20 largest log-probabilities).

use anyhow::{Context, Result};
use oxinfer::engine::{Delta, Engine, EngineOptions, Flow, Message, Reply};
use std::time::Instant;

const SYSTEM: &str = "You are a careful assistant who answers briefly, in plain words, and says so when it does not know something.";
const FIRST: [&str; 3] = [
    "What is the capital of Australia?",
    "Name a prime number between twenty and thirty.",
    "Which planet is the largest in the solar system?",
];
const NEXT: [&str; 3] = [
    "And why?",
    "Thank you. Could you say that again in French?",
    "Thank you. Now tell me in one sentence how sure you are of that answer, and name one book where I could check it.",
];

/// The reply and the seconds to its first token.
fn timed(e: &mut Engine, m: &[Message]) -> Result<(Reply, f64)> {
    let t = Instant::now();
    let mut first = None;
    let r = e.chat(m, &mut |_: &Delta| {
        first.get_or_insert_with(|| t.elapsed().as_secs_f64());
        Flow::Continue
    })?;
    Ok((r, first.unwrap_or_else(|| t.elapsed().as_secs_f64())))
}

fn same_bits(a: &Reply, b: &Reply) -> usize {
    a.logprobs
        .iter()
        .zip(&b.logprobs)
        .take_while(|(p, q)| {
            p.top.len() == q.top.len() && p.top.iter().zip(&q.top).all(|(x, y)| x.0 == y.0 && x.1.to_bits() == y.1.to_bits())
        })
        .count()
}

fn main() -> Result<()> {
    let usage = "usage: turn_time MODEL [--reply N] [--runs N] [key=value ...]";
    let mut args = std::env::args().skip(1);
    let model = args.next().context(usage)?;
    let (mut reply, mut runs) = (4usize, 3usize);
    let mut opts = EngineOptions::default();
    opts.prompt_cache = None;
    for (k, v) in [("draft", "none"), ("lookup", "0"), ("mtp", "0")] {
        opts.set(k, v)?;
    }
    while let Some(a) = args.next() {
        match a.as_str() {
            "--reply" => reply = args.next().context("--reply N")?.parse()?,
            "--runs" => runs = args.next().context("--runs N")?.parse()?,
            kv => {
                let (k, v) = kv.split_once('=').with_context(|| format!("unknown argument {kv}"))?;
                opts.set(k, v)?;
            }
        }
    }
    let mut e = Engine::load(&model, &opts)?;
    e.config_mut().think = false;
    let set = |e: &mut Engine, n: usize, top: Option<usize>| {
        e.config_mut().max_tokens = n;
        e.config_mut().logprobs = top;
    };
    // (The device's plans are built by a first conversation.)
    set(&mut e, 4, None);
    let warm = [Message::system(SYSTEM), Message::user("Say hello.")];
    let (w, _) = timed(&mut e, &warm)?;
    let mut warm2 = warm.to_vec();
    warm2.extend([
        Message::assistant(w.text),
        Message::user("And goodbye, in a short sentence of your own, please."),
    ]);
    timed(&mut e, &warm2)?;
    println!("{} on {}", model.rsplit('/').next().unwrap_or(&model), e.info().device);
    println!(
        "{:>7} {:>6} {:>6} {:>17} {:>17} {:>6}",
        "prompt", "kept", "read", "first token ms", "held nothing ms", "bits"
    );
    let mut bad = 0;
    for next in NEXT {
        for first in FIRST {
            let turn1 = [Message::system(SYSTEM), Message::user(first)];
            let (mut lo, mut hi, mut fresh_lo, mut fresh_hi) = (f64::MAX, 0f64, f64::MAX, 0f64);
            let (mut line, mut bits, mut steps) = ((0, 0), usize::MAX, 0);
            for _ in 0..runs.max(1) {
                e.start_over();
                set(&mut e, reply, None);
                let (r1, _) = timed(&mut e, &turn1)?;
                let mut turn2 = turn1.to_vec();
                turn2.extend([Message::assistant(r1.text), Message::user(next)]);
                set(&mut e, 12, Some(20));
                let (r2, t2) = timed(&mut e, &turn2)?;
                e.start_over();
                let (r3, t3) = timed(&mut e, &turn2)?;
                (lo, hi) = (lo.min(t2), hi.max(t2));
                (fresh_lo, fresh_hi) = (fresh_lo.min(t3), fresh_hi.max(t3));
                line = (r2.stats.prompt_tokens + r2.stats.cached_tokens, r2.stats.cached_tokens);
                bits = bits.min(same_bits(&r2, &r3));
                steps = r3.logprobs.len();
                bad += usize::from(r2.tokens != r3.tokens || same_bits(&r2, &r3) != r3.logprobs.len());
            }
            println!(
                "{:>7} {:>6} {:>6} {:>17} {:>17} {:>6}",
                line.0,
                line.1,
                line.0 - line.1,
                format!("{:.1} to {:.1}", lo * 1e3, hi * 1e3),
                format!("{:.1} to {:.1}", fresh_lo * 1e3, fresh_hi * 1e3),
                format!("{bits}/{steps}"),
            );
        }
    }
    anyhow::ensure!(bad == 0, "{bad} replies do not have the bits of a session that held nothing");
    Ok(())
}
