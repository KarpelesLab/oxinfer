//! Times main-model forward passes of several token counts (the speculative verification path:
//! a recording forward plus the LM head over every token), best of a few repeats, for each
//! multi-token kernel choice in turn (interleaved pass by pass, so that a shared machine's load
//! hits them alike):
//! `cargo run --release --example pass_bench -- MODEL [THREADS] [TOKENS,..] [REPEATS] [MODES]`
//! (THREADS: `N`, `NeM` with M of them at background QoS, or `Nb` all at background QoS; MODES:
//! comma-separated `pairs`, `dot`, `auto`, `seq` (auto with the experts of MoE passes run one
//! matmul at a time), `old` (pairs and seq), default `pairs,auto`). Also prints the weight types of a GGUF checkpoint;
//! `PASS_PROFILE=1` adds a per-operation profile of the last pass, `PASS_COMPARE=1` checks that
//! every mode's output is bit-identical to the first one's.
//!
//! `PASS_PROMPT=1` times a fresh session reading each prompt length in one pass
//! through `lm_prefill` (the model's prompt GEMM, no logits or recording). This mode
//! ignores MODES. `PASS_CHUNK=N` splits a prompt into passes of at most N tokens.
//! It warms each length once and reports throughput and a hash of
//! every final hidden row. `PASS_DEVICE` selects cpu (default), auto, cuda, metal
//! or vulkan. `PASS_QUANT` selects bf16 (default), q8 or q4 for dense weights.
//! Weights are memory-mapped by default. `PASS_HEAP=1` requests a copy
//! in memory for CPU repacking, subject to the backend and memory limits.
//! `PASS_DECODE=N` also times N greedy decode steps after each prompt. The
//! decode rate excludes the first logit projection, sampling and hashing.
//! Its hash continues the prompt hash over each step's full logit vector.
//! Use the following command for a GGUF checkpoint.
//! `PASS_PROMPT=1 cargo run --profile ci --no-default-features --example pass_bench -- MODEL 10 16,32,64,128 3`.

use oxinfer::config::QwenConfig;
use oxinfer::kernels::{MultiTokenKernels, set_multi_token_kernels};
use oxinfer::model::Quant;
use oxinfer::qwen::QwenModel;
use oxinfer::safetensors::ModelFiles;
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::time::Instant;

fn main() -> anyhow::Result<()> {
    let mut args = std::env::args().skip(1);
    let path = PathBuf::from(
        args.next()
            .expect("usage: pass_bench MODEL [THREADS] [TOKENS,..] [REPEATS] [MODES]"),
    );
    let spec = args.next().unwrap_or_else(|| "3".into());
    let mut po = oxinfer::pool::PoolOptions::threads(3);
    if let Some(n) = spec.strip_suffix('b') {
        po.threads = n.parse()?;
        po.qos = oxinfer::pool::Qos::Background;
    } else if let Some((n, e)) = spec.split_once('e') {
        po.threads = n.parse()?;
        po.efficiency_threads = e.parse()?;
    } else {
        po.threads = spec.parse()?;
    }
    let counts: Vec<usize> = args
        .next()
        .unwrap_or_else(|| "1,2,4,9".into())
        .split(',')
        .map(|s| s.parse())
        .collect::<Result<_, _>>()?;
    let repeats: usize = args.next().map_or(Ok(3), |t| t.parse())?;
    // `seq`: `auto` with the experts of MoE passes run one matmul at a time; `old`: `pairs` and `seq`.
    let modes: Vec<(String, MultiTokenKernels)> = args
        .next()
        .unwrap_or_else(|| "pairs,auto".into())
        .split(',')
        .map(|m| {
            let k = match m {
                "pairs" | "old" => MultiTokenKernels::Pairs,
                "dot" => MultiTokenKernels::Dot,
                _ => MultiTokenKernels::Auto,
            };
            (m.to_string(), k)
        })
        .collect();
    let compare = std::env::var_os("PASS_COMPARE").is_some();
    oxinfer::pool::init_with(po);
    let prompt_pass = std::env::var("PASS_PROMPT").is_ok_and(|s| s == "1");
    if !prompt_pass {
        oxinfer::kernels::set_decode_max_tokens(15);
    }
    if oxinfer::gguf::is_gguf(&path) {
        let h = oxinfer::gguf::read_header(&path)?;
        let mut types: BTreeMap<String, (usize, usize)> = BTreeMap::new();
        for t in &h.tensors {
            let name = oxinfer::ggml::GgmlType::from_id(t.ggml_type).map_or(format!("{}", t.ggml_type), |k| k.name().to_string());
            let e = types.entry(name).or_default();
            e.0 += 1;
            e.1 += t.end - t.start;
        }
        for (k, (n, b)) in types {
            eprintln!("  {k:<8} {n:>4} tensors {:>7.2} GB", b as f64 / 1e9);
        }
    }
    if prompt_pass {
        let device = std::env::var("PASS_DEVICE").unwrap_or_else(|_| "cpu".into());
        let pref = oxinfer::platform::DevicePref::parse(&device).ok_or_else(|| anyhow::anyhow!("unknown PASS_DEVICE {device:?}"))?;
        let backend = if pref == oxinfer::platform::DevicePref::Cpu {
            None
        } else {
            oxinfer::gpu::ensure(pref)?
        };
        let quant = std::env::var("PASS_QUANT").unwrap_or_else(|_| "bf16".into());
        let quant = Quant::parse(&quant).ok_or_else(|| anyhow::anyhow!("unknown PASS_QUANT {quant:?}"))?;
        let heap = std::env::var("PASS_HEAP").as_deref() == Ok("1");
        let files = ModelFiles::open(&path, heap)?;
        eprintln!(
            "backend {} quant {} heap requested {heap}",
            backend.map_or("cpu", |b| b.name()),
            quant.as_str()
        );
        let cfg = QwenConfig::load(&path)?;
        let start = Instant::now();
        let model = QwenModel::load(cfg, &files, quant)?;
        let elapsed = start.elapsed();
        let (matrices, bytes) = files.interleaved();
        eprintln!(
            "model setup after open {:.3} s, interleaved {matrices} tensors ({:.3} GB)",
            elapsed.as_secs_f64(),
            bytes as f64 / 1e9
        );
        return bench_prompts(&model, &spec, &counts, repeats);
    }
    let files = ModelFiles::open(&path, false)?;
    files.preload();
    let model = QwenModel::load(QwenConfig::load(&path)?, &files, Quant::Q4)?;
    let mut sess = model.new_session();
    let prompt: Vec<u32> = (0..64).map(|i| 1000 + i * 37).collect();
    model.forward(&mut sess, &prompt);
    let prof = std::env::var_os("PASS_PROFILE").is_some();
    for &t in &counts {
        let toks: Vec<u32> = (0..t as u32).map(|i| 2000 + i * 11).collect();
        // One-token passes use the same kernels whatever the mode (except `seq` and `old`).
        let ms = if t == 1 && !modes.iter().any(|m| m.0 == "seq" || m.0 == "old") {
            &modes[..1]
        } else {
            &modes[..]
        };
        let mut first: Option<Vec<f32>> = None;
        let mut times: Vec<Vec<f64>> = vec![Vec::new(); ms.len()];
        for i in 0..repeats {
            for (mi, (_, mode)) in ms.iter().enumerate() {
                set_multi_token_kernels(*mode);
                oxinfer::kernels::set_moe_batched(ms[mi].0 != "seq" && ms[mi].0 != "old");
                if prof && i + 1 == repeats {
                    oxinfer::prof::reset();
                }
                let mut s = sess.clone();
                let t0 = Instant::now();
                let hs = model.forward_hidden_rec(&mut s, &toks);
                let l = model.logits(&hs, t);
                std::hint::black_box(&l);
                times[mi].push(t0.elapsed().as_secs_f64());
                // PASS_COMPARE: every mode's output must match the first one bit for bit.
                if compare {
                    match &first {
                        None => first = Some(l.clone()),
                        Some(f) => assert!(
                            f.iter().zip(&l).all(|(a, b)| a.to_bits() == b.to_bits()),
                            "mode {} differs at {t} tokens",
                            ms[mi].0
                        ),
                    }
                }
                if prof && i + 1 == repeats {
                    eprintln!("[{} profile]", ms[mi].0);
                    oxinfer::prof::report(*times[mi].last().unwrap(), t);
                }
            }
        }
        let mut line = format!("threads {spec} tokens {t}:");
        for ((name, _), ts) in ms.iter().zip(&times) {
            let best = ts.iter().copied().fold(f64::MAX, f64::min);
            let all: Vec<String> = ts.iter().map(|v| format!("{v:.3}")).collect();
            line += &format!(" {name} {best:.3} s ({})", all.join(" "));
        }
        println!("{line}");
    }
    Ok(())
}

/// Include the whole prompt in the timed region. Session creation, hash checks
/// and the optional profile report are outside it.
fn bench_prompts(model: &QwenModel<'_>, threads: &str, counts: &[usize], repeats: usize) -> anyhow::Result<()> {
    anyhow::ensure!(
        repeats > 0 && counts.iter().all(|&t| t > 0),
        "prompt lengths and repeats must be positive"
    );
    let vocab = model.cfg.vocab_size.min(100_000);
    anyhow::ensure!(vocab > 0, "empty vocabulary");
    let profile = std::env::var_os("PASS_PROFILE").is_some();
    let chunk = std::env::var("PASS_CHUNK")
        .ok()
        .map(|s| s.parse::<usize>())
        .transpose()?
        .unwrap_or(usize::MAX);
    anyhow::ensure!(chunk > 0, "PASS_CHUNK must be positive");
    if chunk < usize::MAX {
        eprintln!("prompt chunk {chunk} tokens");
    }
    let decode = std::env::var("PASS_DECODE")
        .ok()
        .map(|s| s.parse::<usize>())
        .transpose()?
        .unwrap_or(0);
    for &t in counts {
        let tokens: Vec<_> = (0..t).map(|i| ((i * 13_377 + 42) % vocab) as u32).collect();
        let mut rates = Vec::with_capacity(repeats);
        let mut hash = 0;
        let mut generation = Vec::new();
        let mut logit_hash = 0;
        for i in 0..=repeats {
            let mut session = model.new_session();
            if profile && i == repeats {
                oxinfer::prof::reset();
            }
            let mut elapsed = 0.;
            let mut h = 1u64;
            let mut last = Vec::new();
            for (j, part) in tokens.chunks(chunk).enumerate() {
                let start = Instant::now();
                let rows = oxinfer::kernels::lm_prefill(|| model.forward_hidden_mm(&mut session, part, &[]));
                elapsed += start.elapsed().as_secs_f64();
                for &v in &rows {
                    anyhow::ensure!(v.is_finite(), "non-finite prompt output at {t} tokens");
                    h = (h ^ u64::from(v.to_bits())).wrapping_mul(0x100000001b3);
                }
                if decode > 0 && j + 1 == t.div_ceil(chunk) {
                    last = rows;
                }
            }
            if profile && i == repeats {
                oxinfer::prof::report(elapsed, t);
            }
            if i == 0 {
                hash = h;
            } else {
                anyhow::ensure!(hash == h, "prompt output changed at {t} tokens, repetition {i}");
                rates.push(t as f64 / elapsed);
            }
            if decode == 0 {
                continue;
            }
            let greedy = |scores: &[f32]| scores.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32;
            let mut token = greedy(&model.logits(&last[last.len() - model.cfg.hidden_size..], 1));
            let _guard = oxinfer::pool::decode_scope();
            if profile && i == repeats {
                oxinfer::prof::reset();
            }
            let mut seconds = 0.;
            for step in 0..decode {
                let start = Instant::now();
                let scores = model.forward(&mut session, &[token]);
                seconds += start.elapsed().as_secs_f64();
                token = greedy(&scores);
                for v in scores {
                    anyhow::ensure!(v.is_finite(), "non-finite logits after {t} tokens, decode step {step}");
                    h = (h ^ u64::from(v.to_bits())).wrapping_mul(0x100000001b3);
                }
            }
            if profile && i == repeats {
                oxinfer::prof::report(seconds, decode);
            }
            if i == 0 {
                logit_hash = h;
            } else {
                anyhow::ensure!(logit_hash == h, "decode output changed after {t} tokens, repetition {i}");
                generation.push(decode as f64 / seconds);
            }
        }
        let report = |label: &str, rates: &mut [f64], hash: u64| {
            let runs: Vec<_> = rates.iter().map(|v| format!("{v:.2}")).collect();
            rates.sort_by(f64::total_cmp);
            let median = (rates[(repeats - 1) / 2] + rates[repeats / 2]) * 0.5;
            println!(
                "threads {threads} {label} median {median:.2} tok/s ({}) hash {hash:016x}",
                runs.join(" ")
            );
        };
        report(&format!("tokens {t}"), &mut rates, hash);
        if decode > 0 {
            report(&format!("decode {decode} after {t} tokens"), &mut generation, logit_hash);
        }
    }
    Ok(())
}
