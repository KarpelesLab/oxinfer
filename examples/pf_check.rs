//! Compare greedy continuations of the same raw prompt on different builds or devices.
//!
//! ```text
//! pf_check MODEL TEXT_FILE OUT [n=64] [top=20] [tokens=N] [require_draft=1] [key=value ...]
//! pf_check --compare A B [--require-same]
//! ```
//!
//! `tokens=N` takes exactly the first N IDs (including the Gemma BOS). Use `top=0` for
//! token-only traces when logging probabilities changes the decoding path. Other options are
//! `EngineOptions` keys. The optional strict comparison fails on different tokens or lengths.
//! First-step KL is calculated after normalizing each distribution on the shared top tokens.

use anyhow::{Context, Result, ensure};
use oxinfer::engine::{Engine, EngineOptions, Family, Flow};

/// One step: the chosen token and the top (token, log-probability) pairs.
type Step = (u32, Vec<(u32, f32)>);

fn parse(trace: &str) -> Result<Vec<Step>> {
    let mut v = Vec::new();
    for line in trace.lines() {
        let mut it = line.split_whitespace();
        let tok: u32 = it.next().context("empty line")?.parse()?;
        let mut top = Vec::new();
        for kv in it {
            let (k, l) = kv.split_once(':').context("token:logprob")?;
            let (k, l) = (k.parse::<u32>()?, l.parse::<f32>()?);
            ensure!(l.is_finite(), "non-finite log probability for {k}");
            ensure!(!top.iter().any(|&(t, _)| t == k), "duplicate token {k}");
            top.push((k, l));
        }
        v.push((tok, top));
    }
    ensure!(!v.is_empty(), "empty trace");
    Ok(v)
}

fn compare(a: &str, b: &str, strict: bool) -> Result<()> {
    let (x, y) = (parse(a).context("trace A")?, parse(b).context("trace B")?);
    let same = x.iter().zip(&y).take_while(|(p, q)| p.0 == q.0).count();
    println!(
        "greedy prefix {same}/{} tokens agree (A {}, B {})",
        x.len().max(y.len()),
        x.len(),
        y.len()
    );
    let (fx, fy) = (&x[0].1, &y[0].1);
    if !fx.is_empty() && !fy.is_empty() {
        let common: Vec<_> = fx
            .iter()
            .filter_map(|&(t, p)| fy.iter().find(|e| e.0 == t).map(|&(_, q)| (p as f64, q as f64)))
            .collect();
        println!("first step: {} shared top tokens (A {}, B {})", common.len(), fx.len(), fy.len());
        if !common.is_empty() {
            let mx = common.iter().map(|(p, q)| (p - q).abs()).fold(0., f64::max);
            let logsum = |v: Vec<f64>| {
                let max = v.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                max + v.iter().map(|l| (l - max).exp()).sum::<f64>().ln()
            };
            let z = logsum(common.iter().map(|v| v.0).collect());
            let w = logsum(common.iter().map(|v| v.1).collect());
            let kl = common.iter().map(|(p, q)| (p - z).exp() * ((p - z) - (q - w))).sum::<f64>();
            println!("on shared tokens: max logprob diff {mx:.3e}, KL(A||B) {:.3e}", kl.max(0.));
        }
    }
    ensure!(!strict || same == x.len().max(y.len()), "greedy traces diverge after {same} tokens");
    Ok(())
}

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    if a.first().map(String::as_str) == Some("--compare") {
        let strict = a.get(3).is_some_and(|s| s == "--require-same");
        ensure!(
            a.len() == 3 || (strict && a.len() == 4),
            "usage: pf_check --compare A B [--require-same]"
        );
        return compare(&std::fs::read_to_string(&a[1])?, &std::fs::read_to_string(&a[2])?, strict);
    }
    let usage = "usage: pf_check MODEL TEXT_FILE OUT [n=64] [top=20] [tokens=N] [require_draft=1] [key=value ...]";
    let (model, text, out) = (a.first().context(usage)?, a.get(1).context(usage)?, a.get(2).context(usage)?);
    let mut opts = EngineOptions::default();
    let (mut n, mut top, mut tokens, mut require_draft) = (64usize, 20usize, None, false);
    for kv in &a[3..] {
        let (k, v) = kv.split_once('=').context("options are key=value")?;
        match k {
            "n" => n = v.parse()?,
            "top" => top = v.parse()?,
            "tokens" => tokens = Some(v.parse::<usize>()?),
            "require_draft" => {
                ensure!(matches!(v, "0" | "1"), "require_draft expects 0 or 1");
                require_draft = v == "1";
            }
            _ => opts.set(k, v)?,
        }
    }
    ensure!(n > 0 && tokens != Some(0), "n and tokens must be positive");
    let mut e = Engine::load(model, &opts)?;
    let mut prompt = std::fs::read_to_string(text)?;
    if matches!(e.info().family, Family::Gemma4 | Family::Gemma3) {
        prompt.insert_str(0, "<bos>");
    }
    let encoded = e.tokenizer().encode(prompt.as_str(), false)?;
    let ids = encoded.get_ids();
    let ids = ids.get(..tokens.unwrap_or(ids.len())).context("prompt shorter than tokens=N")?;
    let c = e.config_mut();
    c.max_tokens = n;
    c.logprobs = (top > 0).then_some(top);
    let r = e.complete_ids(ids, &mut |_| Flow::Continue)?;
    eprintln!(
        "[{} {:?}, {} prompt tokens, {} generated, {} drafted, {} accepted, prefill {:.1} tok/s]",
        e.info().device,
        e.info().speculative,
        r.stats.prompt_tokens,
        r.tokens.len(),
        r.stats.drafted,
        r.stats.accepted,
        r.stats.prefill_tok_s()
    );
    ensure!(!require_draft || r.stats.drafted > 0, "no draft tokens proposed");
    ensure!(!r.tokens.is_empty(), "no tokens generated");
    ensure!(
        top == 0 || r.logprobs.iter().map(|l| l.token).eq(r.tokens.iter().copied()),
        "log probabilities do not match tokens"
    );
    let mut s = String::new();
    for (i, token) in r.tokens.iter().enumerate() {
        s.push_str(&token.to_string());
        if top > 0 {
            for (t, p) in &r.logprobs[i].top {
                ensure!(p.is_finite(), "non-finite log probability for {t}");
                s.push_str(&format!(" {t}:{p}"));
            }
        }
        s.push('\n');
    }
    std::fs::write(out, s)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strict_checks_tokens_and_lengths() {
        assert!(compare("1 1:-0.1\n2", "1\n2", true).is_ok());
        assert!(compare("1", "1\n2", true).is_err());
        assert!(compare("1\n2", "1", true).is_err());
        assert!(compare("1", "2", true).is_err());
        assert!(compare("1 1:-1", "2 2:-1", false).is_ok());
    }

    #[test]
    fn invalid_traces_fail() {
        for bad in ["", "\n", "1 2:NaN", "1 2:-inf", "1 2:-3 2:-4"] {
            assert!(compare(bad, "1", false).is_err());
        }
    }
}
