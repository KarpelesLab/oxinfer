//! `oxinfer --model Cloudflare/clef-2 --systemone request.json`: Clef-2's typed decisions
//! through `oxinfer::clef` and `Engine::systemone`. Each SystemOne request (an object, an array
//! of them or one per line; `-` for stdin) prints its response body on one line; the logits and
//! full-precision probabilities go to stderr.

use crate::Args;
use anyhow::{Context, Result};
use oxinfer::engine::{Engine, EngineOptions};
use std::io::Read;

pub fn run(args: &Args) -> Result<()> {
    let path = args.systemone.as_ref().expect("--systemone");
    let mut opts = EngineOptions::default();
    opts.quant = args.quant;
    opts.mmap = args.mmap;
    opts.preload = args.preload;
    opts.device = args.device;
    opts.prefill_chunk = args.prefill_chunk;
    opts.cache_dir = args.cache_dir.clone();
    opts.stream_mode = match (args.stream, args.no_stream) {
        (true, _) => oxinfer::engine::StreamMode::On,
        (_, true) => oxinfer::engine::StreamMode::Off,
        _ => oxinfer::engine::StreamMode::Auto,
    };
    let text = if path.as_os_str() == "-" {
        let mut s = String::new();
        std::io::stdin().read_to_string(&mut s)?;
        s
    } else {
        std::fs::read_to_string(path).with_context(|| format!("read {}", path.display()))?
    };
    let reqs: Vec<serde_json::Value> = match serde_json::from_str::<serde_json::Value>(&text) {
        Ok(serde_json::Value::Array(a)) => a,
        Ok(v) => vec![v],
        Err(_) => text
            .lines()
            .filter(|l| !l.trim().is_empty())
            .map(serde_json::from_str)
            .collect::<Result<_, _>>()
            .context("parse the requests (a JSON object, an array, or one object per line)")?,
    };
    // (Checked before the model loads: a malformed request loads nothing.)
    let mut parsed = Vec::with_capacity(reqs.len());
    for r in &reqs {
        let mut req = oxinfer::clef::Request::from_json(r)?;
        // `--image` / `--video` go with every request, after its own.
        req = req
            .with_images(args.images.iter().cloned())
            .with_videos(args.videos.iter().cloned());
        req.video = args.video.clone();
        if req.max_soft_tokens == 0 {
            req.max_soft_tokens = args.max_soft_tokens;
        }
        parsed.push(req);
    }
    let mut e = Engine::load(&args.model.to_string_lossy(), &opts)?;
    let info = e.info().clone();
    eprintln!(
        "[{} {} ({}, {}) on {}, loaded in {:.1}s]",
        info.model_type,
        info.path.display(),
        info.format,
        info.quant.as_str(),
        info.device,
        info.load_secs
    );
    for req in &parsed {
        let r = e.systemone(req)?;
        println!("{}", r.to_json());
        for (id, options, logits) in &r.logits {
            let m = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let s: f64 = logits.iter().map(|&l| ((l - m) as f64).exp()).sum();
            let parts: Vec<String> = options
                .iter()
                .zip(logits)
                .map(|(o, &l)| format!("{o} {l:.5} ({:.6})", ((l - m) as f64).exp() / s))
                .collect();
            eprintln!("  {id}: {}", parts.join(", "));
        }
        let s = &r.stats;
        let media = match s.media_tokens {
            0 => String::new(),
            n => format!(", {n} vision tokens in {:.3}s", s.vision_secs),
        };
        eprintln!(
            "[{} tokens{media}, backbone {:.3}s ({:.0} tok/s), head {:.3}s, total {:.3}s]",
            s.input_tokens,
            s.prefill_secs,
            s.input_tokens as f64 / s.prefill_secs.max(1e-9),
            s.head_secs,
            s.total_secs
        );
    }
    Ok(())
}
