//! Compares a Mistral 5 checkpoint run by oxinfer with reference outputs (as written by
//! `tools/ref_mistral5.py`: `ids` (I64), `logits` `[n, vocab]` and `hidden` `[n, dim]` at every
//! prompt position, `gen` (I64, greedy tokens), `decode_logits` `[len(gen), vocab]`, the logits
//! after feeding each of them, and with `--mtp` there `mtp_logits` `[depth, vocab]`):
//!
//! ```text
//! mistral5_check MODEL REF.safetensors [--chunk N] [--quant bf16|q8|q4] [--dump FILE] [--cpu] [--mmap] [--rows K] [--batch K] [--runs K]
//! mistral5_check --cpu-bench MODEL [--threads N] [--tokens N] [--chunks N,...] [--runs N] [--quant Q] [--profile]
//! mistral5_check --routed-bench [THREADS] [ROUNDS]
//! mistral5_check --write-tiny DIR [--bf16-experts] [--logit-bias] [--decay-min X]
//! mistral5_check --tokenize MODEL FILE
//! mistral5_check --chat MODEL FILE
//! mistral5_check --plan SPEC CACHE
//! mistral5_check --vision MODEL MMPROJ.gguf W H
//! mistral5_check --fp8-grid MODEL
//! mistral5_check --long MODEL TEXT N [--chunk C] [--steps K] [--cpu] [--quant Q] [--dump FILE] [--dump-hidden FILE] [--locks]
//! mistral5_check --compare-dumps A B VOCAB
//! ```
//!
//! Prints, for the prefill (in chunks of N tokens, default the whole prompt) and for the
//! token-by-token decode, the largest logit difference, the mean KL divergence and the agreement
//! of the top token. `--dump` writes the logits (prefill rows, then decode rows; f32).
//! `--write-tiny` writes the tiny random checkpoint of `oxinfer::mistral5::tiny` (Mistral's
//! layout: `params.json`, `consolidated.safetensors`), which the reference script reads too.
//! `--tokenize` prints the ids of each line of FILE (a JSON string each), as literal text;
//! `--chat` those of the prompt of each line's conversation (see `chat_prompt`). `--plan` lists
//! the files the hub would be asked for a repo id or `org/name:QUANT` (nothing is fetched but
//! the listing and the few small files that decide). `--fp8-grid` counts, over the bf16
//! matrices of a release that have a `qscale_weight`, the values that are already FP8 (E4M3)
//! values times their block's scale. `--long` reads the first N tokens of a text as one
//! prompt (`-` for TEXT: a fixed sequence of token ids, for a checkpoint without a tokenizer)
//! and reports its rate, the session's memory and the indexers' choices (see `long`);
//! `--compare-dumps` compares two of its dumps (CPU against a device).
//! `--cpu-bench` times a real checkpoint on fixed token IDs. Run zero warms the model.
//! Every subsequent run checks its logit hash against that chunk size’s warmup.
//! `--routed-bench` times fresh CPU passes of a synthetic Mistral 5 with
//! MXFP4, Q4, Q8 and GGUF Q4_K experts. It checks every hidden row for
//! bitwise equality against single-token steps for native MXFP4 and
//! independent projections for the GGUF and repacked formats.

use anyhow::{Context, Result};
use oxinfer::mistral5::{Mistral5Config, Mistral5Model};
use oxinfer::safetensors::{ModelFiles, SafeTensors};
use std::path::Path;

// (The allocator of the `oxinfer` binary: a device that reads the host's buffers in place
// reads huge pages far faster, and the rates printed here are to be the binary's.)
#[global_allocator]
static ALLOC: oxinfer::huge_alloc::HugeAlloc = oxinfer::huge_alloc::HugeAlloc;

fn i64s(st: &SafeTensors, name: &str) -> Result<Vec<u32>> {
    Ok(st
        .bytes(name)?
        .as_chunks::<8>()
        .0
        .iter()
        .map(|c| i64::from_le_bytes(*c) as u32)
        .collect())
}

fn f32s(st: &SafeTensors, name: &str) -> Result<Vec<f32>> {
    Ok(st.bytes(name)?.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect())
}

/// Max |a - b|, KL(softmax(b) || softmax(a)), whether the argmaxes agree.
fn compare(a: &[f32], b: &[f32]) -> (f32, f64, bool) {
    let max = a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
    let lse = |v: &[f32]| {
        let m = v.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
        m + v.iter().map(|&x| (x as f64 - m).exp()).sum::<f64>().ln()
    };
    let (la, lb) = (lse(a), lse(b));
    let kl = b
        .iter()
        .zip(a)
        .map(|(&y, &x)| {
            let pb = (y as f64 - lb).exp();
            pb * ((y as f64 - lb) - (x as f64 - la))
        })
        .sum::<f64>();
    let am = |v: &[f32]| v.iter().enumerate().max_by(|x, y| x.1.total_cmp(y.1)).unwrap().0;
    (max, kl, am(a) == am(b))
}

fn report(what: &str, ours: &[f32], refs: &[f32], vocab: usize) {
    let n = refs.len() / vocab;
    let (mut max, mut kl, mut same, mut worst) = (0f32, 0f64, 0, 0);
    for i in 0..n {
        let (m, k, s) = compare(&ours[i * vocab..(i + 1) * vocab], &refs[i * vocab..(i + 1) * vocab]);
        if m > max {
            (max, worst) = (m, i);
        }
        kl += k;
        same += s as usize;
    }
    println!(
        "{what}: {n} positions, max logit diff {max:.3e} (at {worst}), mean KL {:.3e}, same top-1 {same}/{n}",
        kl / n as f64
    );
}

/// Time fixed token IDs from a fresh session each run. Hash the logits
/// outside the timer. A different chunk size changes how many vocabulary
/// projections run and can also change the kernels and their rounding.
fn cpu_bench(mut args: impl Iterator<Item = String>) -> Result<()> {
    use oxinfer::model::Quant;
    use std::time::Instant;

    let usage = "--cpu-bench MODEL [--threads N] [--tokens N] [--chunks N,...] [--runs N] [--quant bf16|q8|q4] [--profile]";
    let model = args.next().context(usage)?;
    let (mut threads, mut n, mut runs) = (oxinfer::pool::default_threads(), 16usize, 3usize);
    let mut chunks = vec![1usize];
    let mut quant = Quant::Bf16;
    let mut profile = false;
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--threads" => threads = args.next().context(usage)?.parse()?,
            "--tokens" => n = args.next().context(usage)?.parse()?,
            "--runs" => runs = args.next().context(usage)?.parse()?,
            "--chunks" => chunks = args.next().context(usage)?.split(',').map(str::parse).collect::<Result<_, _>>()?,
            "--quant" => quant = Quant::parse(&args.next().context(usage)?).context(usage)?,
            "--profile" => profile = true,
            _ => anyhow::bail!(usage),
        }
    }
    anyhow::ensure!(
        threads > 0 && runs > 0 && n > 0 && chunks.iter().all(|&c| (1..=n).contains(&c)),
        "{usage}"
    );

    oxinfer::pool::init(threads);
    oxinfer::gpu::init(&oxinfer::platform::detect(), oxinfer::platform::DevicePref::Cpu)?;
    let dir = Path::new(&model);
    let start = Instant::now();
    let cfg = Mistral5Config::load(dir)?;
    let vocab = cfg.vocab_size;
    anyhow::ensure!(n <= cfg.context, "requested {n} tokens, model context {}", cfg.context);
    anyhow::ensure!(vocab > 1, "expected at least two tokens in the vocabulary");
    let files = ModelFiles::open(dir, !oxinfer::mistral5::is_native_dir(dir))?;
    let m = Mistral5Model::load(cfg, &files, quant)?;
    println!(
        "CPU {threads} threads, {n} tokens, {runs} timed runs per chunk size, load {:.3} s",
        start.elapsed().as_secs_f64()
    );

    let mut ids = vec![1u32];
    ids.extend((1..n).map(|i| ((73 + i as u64 * 373) % vocab as u64) as u32));
    for c in chunks {
        let mut rates = Vec::new();
        let mut reference = None;
        for run in 0..=runs {
            let mut sess = m.new_session();
            let mut secs = 0.0;
            let mut hash = 1u64;
            if profile && run == 1 {
                oxinfer::prof::reset();
            }
            for tokens in ids.chunks(c) {
                let start = Instant::now();
                let logits = m.forward(&mut sess, tokens);
                secs += start.elapsed().as_secs_f64();
                anyhow::ensure!(
                    logits.len() == m.cfg.vocab_size && logits.iter().all(|v| v.is_finite()),
                    "invalid logits at token {}",
                    sess.pos
                );
                for v in logits {
                    hash = (hash ^ v.to_bits() as u64).wrapping_mul(0x100000001b3);
                }
            }
            if profile && run == 1 {
                oxinfer::prof::report(secs, n);
            }
            let rate = n as f64 / secs;
            if let Some(expected) = reference {
                anyhow::ensure!(
                    hash == expected,
                    "chunk {c}, run {run}, logit hash {hash:016x} differs from warmup {expected:016x}"
                );
                rates.push(rate);
            } else {
                reference = Some(hash);
            }
            println!("chunk={c} run={run} tok/s={rate:.3} hash={hash:016x}");
        }
        rates.sort_by(f64::total_cmp);
        let median = (rates[(runs - 1) / 2] + rates[runs / 2]) * 0.5;
        println!("chunk={c} median={median:.3} tok/s");
    }
    Ok(())
}

/// Compare a batch of routed CPU projections with independent steps on a
/// synthetic Mistral 5 model. Keep the trunk tiny and widen the experts.
fn routed_bench(mut args: impl Iterator<Item = String>) -> Result<()> {
    use oxinfer::ggml::GgmlType;
    use oxinfer::kernels::{set_decode_max_tokens, set_moe_batched};
    use oxinfer::mistral5::{ExpertsMode, tiny};
    use oxinfer::model::Quant;
    use oxinfer::testdir::TestDir;
    use std::time::Instant;

    let threads = args.next().map_or(Ok(1), |s| s.parse::<usize>())?;
    let rounds = args.next().map_or(Ok(5), |s| s.parse::<usize>())?;
    anyhow::ensure!(
        threads > 0 && rounds > 0 && args.next().is_none(),
        "--routed-bench [THREADS] [ROUNDS] takes positive integers"
    );
    oxinfer::pool::init(threads);
    oxinfer::gpu::init(&oxinfer::platform::detect(), oxinfer::platform::DevicePref::Cpu)?;
    set_decode_max_tokens(15);

    let mut params = tiny::tiny_params(tiny::TINY_VOCAB, serde_json::json!({}));
    params["moe"]["expert_latent_dim"] = 512.into();
    params["moe"]["expert_hidden_dim"] = 1024.into();
    params["moe"]["num_experts"] = 16.into();
    params["moe"]["num_experts_per_tok"] = 6.into();
    let packed = TestDir::new("mistral5-routed-packed");
    let gg = TestDir::new("mistral5-routed-gguf");
    tiny::write_tiny(packed.path(), &params)?;
    params["moe"]["experts_fake_quant"] = serde_json::Value::Null;
    tiny::write_tiny(gg.path(), &params)?;
    let gguf = gg.path().join("experts.gguf");
    tiny::write_tiny_gguf_as(gg.path(), &gguf, false, Some(GgmlType::Q4_K))?;

    println!("Synthetic Mistral 5, 6 of 16 experts, 512 × 1024, {threads} CPU threads, {rounds} timed ABBA rounds");
    println!("The single column times one-token steps for MXFP4 and independent expert projections for Q4, Q8 and Q4_K.");
    println!(
        "{:<8} {:>4} {:>12} {:>12} {:>9}",
        "format", "rows", "single µs", "batch µs", "speedup"
    );
    for (name, path, quant, mode) in [
        ("MXFP4", packed.path(), Quant::Bf16, ExpertsMode::InPlace),
        ("Q4", packed.path(), Quant::Q4, ExpertsMode::Repacked),
        ("Q8", packed.path(), Quant::Q8, ExpertsMode::Repacked),
        ("Q4_K", gguf.as_path(), Quant::Bf16, ExpertsMode::InPlace),
    ] {
        let files = ModelFiles::open(path, false)?;
        let m = Mistral5Model::load_with(Mistral5Config::load(path)?, &files, quant, mode)?;
        let native = path == packed.path() && mode == ExpertsMode::InPlace;
        for n in [1, 2, 4, 7, 8, 15] {
            let tokens: Vec<u32> = (0..n).map(|i| (73 + i * 373) % 40).collect();
            let mut times = [Vec::new(), Vec::new()];
            let mut reference = None;
            for round in 0..=rounds {
                for batched in [false, true, true, false] {
                    set_moe_batched(batched);
                    let mut session = m.new_session();
                    let start = Instant::now();
                    // Native packed experts always batch their projections.
                    // Compare the whole pass with its one-token steps.
                    let hidden = if native && !batched && n > 1 {
                        let mut rows = Vec::with_capacity(tokens.len() * m.cfg.dim);
                        for token in tokens.chunks(1) {
                            rows.extend(m.forward_hidden(&mut session, token));
                        }
                        rows
                    } else {
                        m.forward_hidden(&mut session, &tokens)
                    };
                    let us = start.elapsed().as_secs_f64() * 1e6;
                    let bits: Vec<_> = hidden.iter().map(|v| v.to_bits()).collect();
                    anyhow::ensure!(
                        hidden.iter().all(|v| v.is_finite()),
                        "{name} {n} rows produced non-finite hidden states"
                    );
                    anyhow::ensure!(
                        reference.get_or_insert_with(|| bits.clone()) == &bits,
                        "{name} {n} rows changed hidden states"
                    );
                    if round != 0 {
                        times[usize::from(batched)].push(us);
                    }
                }
            }
            let [one, batch] = times.map(|mut t| {
                t.sort_unstable_by(f64::total_cmp);
                (t[rounds - 1] + t[rounds]) * 0.5
            });
            println!("{name:<8} {n:>4} {one:>12.1} {batch:>12.1} {:>8.2}x", one / batch);
        }
    }
    Ok(())
}

fn write_tiny(mut args: impl Iterator<Item = String>) -> Result<()> {
    let dir = args.next().context("--write-tiny DIR")?;
    let mut p = oxinfer::mistral5::tiny::tiny_params(40, serde_json::json!({}));
    while let Some(a) = args.next() {
        match a.as_str() {
            "--bf16-experts" => p["moe"]["experts_fake_quant"] = serde_json::Value::Null,
            "--logit-bias" => p["moe"]["router_bias_space"] = "logit".into(),
            "--decay-min" => p["gdp"]["decay"]["lower_bound"] = args.next().context("--decay-min X")?.parse::<f64>()?.into(),
            other => anyhow::bail!("unknown argument {other}"),
        }
    }
    let c = oxinfer::mistral5::tiny::write_tiny(Path::new(&dir), &p)?;
    eprintln!("[wrote {dir}: {} blocks of {}, vocabulary {}]", c.n_blocks(), c.dim, c.vocab_size);
    Ok(())
}

/// The prompt of a conversation given as JSON: `system`, `tools` (`name`, `description`,
/// `parameters`), `think`, `effort`, `schema`, `json_object` and `messages` (`role` `system` /
/// `user` / `assistant` / `tool`, `content`, and for a reply `reasoning` and `calls` of `name`
/// and `arguments`; `media`: the placeholders of a user message's attachments).
fn chat_prompt(c: &serde_json::Value) -> Result<oxinfer::prompt::Prompt> {
    use oxinfer::chat::{ChatFormat, Conversation, Mistral5Chat, Turn};
    use oxinfer::prompt::Prompt;
    use oxinfer::tools::{ToolCall, ToolResult, ToolSpec};
    let list = |v: &serde_json::Value| v.as_array().cloned().unwrap_or_default();
    let text = |v: &serde_json::Value| v.as_str().unwrap_or_default().to_string();
    let tools: Vec<ToolSpec> = list(&c["tools"])
        .iter()
        .map(|t| ToolSpec::new(text(&t["name"]), text(&t["description"]), t["parameters"].clone()))
        .collect();
    let messages = list(&c["messages"]);
    let calls: Vec<Vec<ToolCall>> = messages
        .iter()
        .map(|m| {
            list(&m["calls"])
                .iter()
                .map(|k| ToolCall::new(text(&k["name"]), k["arguments"].as_object().cloned().unwrap_or_default()))
                .collect()
        })
        .collect();
    let results: Vec<Vec<ToolResult>> = messages.iter().map(|m| vec![ToolResult::new("", text(&m["content"]))]).collect();
    let mut turns = Vec::new();
    for (i, m) in messages.iter().enumerate() {
        let content = m["content"].as_str().unwrap_or_default();
        turns.push(match m["role"].as_str().context("role")? {
            "system" => Turn::System(content),
            "user" => Turn::User(Prompt::user(m["media"].as_str().unwrap_or_default(), content)),
            "assistant" => Turn::Assistant {
                content,
                reasoning: m["reasoning"].as_str(),
                calls: &calls[i],
            },
            "tool" => Turn::ToolResults(&results[i]),
            r => anyhow::bail!("role {r}"),
        });
    }
    let mut conv = Conversation::new(&turns);
    conv.system = c["system"].as_str();
    conv.tools = &tools;
    conv.think = c["think"].as_bool().unwrap_or(true);
    conv.effort = c["effort"]
        .as_str()
        .map(|e| e.parse().map_err(|e| anyhow::anyhow!("{e}")))
        .transpose()?;
    conv.response_format = Some(&c["schema"]).filter(|s| !s.is_null());
    conv.json_object = c["json_object"].as_bool().unwrap_or(false);
    Mistral5Chat.conversation_prompt(&conv).context("no conversation prompt")
}

/// Resident memory of this process, MiB: all of it, and what is not a mapped file's.
fn rss() -> (f64, f64) {
    let st = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    let kb = |k: &str| -> f64 {
        st.lines()
            .find(|l| l.starts_with(k))
            .and_then(|l| l.split_whitespace().nth(1))
            .and_then(|v| v.parse().ok())
            .unwrap_or(0.0)
    };
    (kb("VmRSS:") / 1024.0, kb("RssAnon:") / 1024.0)
}

/// `--long MODEL TEXT N [--chunk C] [--steps K] [--cpu] [--quant Q] [--dump FILE] [--dump-hidden FILE] [--locks]`: the first N
/// tokens of TEXT (after `<s>`) as a prompt in chunks of C (default 1024), then K greedy
/// steps: the rate of every eighth of the prompt, the session's memory, the indexers' choices
/// for the prompt's last token, then going back to the prompt's end (a checkpoint) and the
/// same steps again. `--dump` writes the logits after the prompt and after each step (f32)
/// and, in `FILE.sel`, each attention block's chosen positions for the prompt's last token.
/// `--dump-hidden` writes every prompt hidden row as little-endian f32s, without a header.
/// This mode submits one chunk per call and includes disk writes in the prompt time.
/// `--locks` reports the expert weights locked for in-place device reads after each call.
/// Time to the first greedy token starts with the model loaded and the prompt tokenized.
/// Use `--steps 0` to stop there without saving a checkpoint or running a rewind.
fn long(mut args: impl Iterator<Item = String>) -> Result<()> {
    use std::io::{BufWriter, Write};
    let usage = "--long MODEL TEXT N [--chunk C] [--steps K] [--cpu] [--quant Q] [--dump FILE] [--dump-hidden FILE] [--locks]";
    let model = args.next().context(usage)?;
    let text = args.next().context(usage)?;
    let n: usize = args.next().context(usage)?.parse()?;
    anyhow::ensure!(n > 0, "expected a positive prompt length");
    let (mut chunk, mut steps, mut cpu, mut dump) = (0usize, 16usize, false, None);
    let (mut hidden, mut locks) = (None, false);
    let mut quant = oxinfer::model::Quant::Bf16;
    while let Some(a) = args.next() {
        match a.as_str() {
            "--chunk" => chunk = args.next().context(usage)?.parse()?,
            "--steps" => steps = args.next().context(usage)?.parse()?,
            "--cpu" => cpu = true,
            "--quant" => quant = oxinfer::model::Quant::parse(&args.next().context(usage)?).context("--quant bf16|q8|q4")?,
            "--dump-hidden" => hidden = Some(args.next().context(usage)?),
            "--locks" => locks = true,
            "--dump" => dump = Some(args.next().context(usage)?),
            other => anyhow::bail!("unknown argument {other}"),
        }
    }
    if let (Some(a), Some(b)) = (&dump, &hidden) {
        anyhow::ensure!(
            a != b && format!("{a}.sel") != *b,
            "give the logits, selections and hidden rows separate files"
        );
    }
    // (The engine's chunks: 512 tokens on the CPU, 1024 with a device.)
    if chunk == 0 {
        chunk = if cpu { 512 } else { 1024 };
    }
    let dev = if cpu {
        oxinfer::platform::DevicePref::Cpu
    } else {
        oxinfer::platform::DevicePref::Auto
    };
    oxinfer::gpu::init(&oxinfer::platform::detect(), dev)?;
    let dir = Path::new(&model);
    let cfg = Mistral5Config::load(dir)?;
    let mut ids = vec![1u32];
    if text == "-" {
        // (A checkpoint without a tokenizer, the tiny one: tokens of a fixed sequence.)
        let mut x = 0x2545_f491u32;
        ids.extend((1..n).map(|_| {
            x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            3 + (x >> 8) % (cfg.vocab_size as u32 - 3)
        }));
    } else {
        let tok = oxinfer::engine::load_tokenizer(dir)?;
        ids.extend(oxinfer::prompt::Prompt::literal(&std::fs::read_to_string(&text)?).encode(&tok)?);
    }
    anyhow::ensure!(ids.len() >= n, "the text is {} tokens, {n} asked", ids.len());
    ids.truncate(n);
    let files = ModelFiles::open(dir, !oxinfer::mistral5::is_native_dir(dir))?;
    let m = Mistral5Model::load(cfg, &files, quant)?;
    let (h, vocab) = (m.cfg.dim, m.cfg.vocab_size);
    let (rss0, anon0) = rss();
    let mut sess = m.new_session();
    oxinfer::prof::reset();
    let mut hidden = hidden
        .map(|path| {
            std::fs::File::create(&path)
                .map(BufWriter::new)
                .with_context(|| format!("create {path}"))
        })
        .transpose()?;
    let t0 = std::time::Instant::now();
    let (mut last, mut mark, mut tm) = (Vec::new(), 0usize, std::time::Instant::now());
    // As the engine reads a prompt (`generate::prefill`: its chunks, and the prompt GEMM of
    // a language model's prompt), an eighth at a time.
    // prefill returns only its final chunk. Ask for one at a time
    // when the caller needs hidden rows for every position.
    let group = if hidden.is_some() {
        chunk
    } else {
        n.div_ceil(8).next_multiple_of(chunk)
    };
    let chunks: Vec<&[u32]> = ids.chunks(group).collect();
    for (i, c) in chunks.iter().enumerate() {
        if i + 1 == chunks.len() {
            oxinfer::mistral5::selection_log(true);
        }
        let hs = oxinfer::generate::prefill(&m, &mut sess, c, chunk, &[]);
        if let Some(file) = &mut hidden {
            anyhow::ensure!(hs.len() == c.len() * h, "missing prompt hidden rows ending at {}", sess.pos);
            for value in &hs {
                file.write_all(&value.to_le_bytes())?;
            }
        }
        if locks {
            let device = oxinfer::gpu::active();
            let bytes = device.map_or(0, |b| b.locked_inplace());
            println!("{bytes} bytes of expert weights locked for the device at token {}", sess.pos);
            if let Some(room) = device.and_then(|b| b.inplace_headroom()) {
                println!("{room} bytes of host memory available for further locks at token {}", sess.pos);
            }
        }
        last = hs[hs.len() - h..].to_vec();
        {
            let (r, a) = rss();
            println!(
                "tokens {mark}..{}: {:.1} tok/s; session {:.0} MiB, process {:.0} MiB more ({:.0} not mapped files)",
                sess.pos,
                (sess.pos - mark) as f64 / tm.elapsed().as_secs_f64(),
                sess.heap_bytes() as f64 / 1048576.0,
                r - rss0,
                a - anon0
            );
            (mark, tm) = (sess.pos, std::time::Instant::now());
        }
    }
    if let Some(mut file) = hidden {
        file.flush()?;
    }
    // (The choices of the prompt's last pass.)
    let mut sel = oxinfer::mistral5::selection_log(false);
    sel.retain(|(pos, _)| pos + 1 == n);
    let secs = t0.elapsed().as_secs_f64();
    let mut out = m.logits(&last, 1);
    let first = oxinfer::sampler::argmax(&out);
    let ttft = t0.elapsed().as_secs_f64();
    // The profile includes the output head. Keep prompt throughput
    // separate so comparing it with earlier builds remains meaningful.
    oxinfer::prof::report(ttft, n);
    println!("first greedy token {first} after {:.2} ms from the start of prefill", ttft * 1e3);
    println!(
        "prompt: {n} tokens in {secs:.1} s, {:.1} tok/s; session {:.1} MiB, {:.2} KiB a token",
        n as f64 / secs,
        sess.heap_bytes() as f64 / 1048576.0,
        sess.heap_bytes() as f64 / 1024.0 / n as f64
    );
    for (b, (pos, s)) in sel.iter().enumerate() {
        // How far back the choice reaches: the share of it among the latest positions, and
        // in each quarter of the context.
        let recent = s.iter().filter(|&&p| p as usize + s.len() > *pos).count();
        let q: Vec<usize> = (0..4)
            .map(|k| s.iter().filter(|&&p| p as usize * 4 / (pos + 1) == k).count())
            .collect();
        println!(
            "indexer {b}: {} of {} positions chosen for position {pos}: {recent} among the latest {}, by quarter of the context {q:?}, earliest {}",
            s.len(),
            pos + 1,
            s.len(),
            s.first().copied().unwrap_or(0)
        );
    }
    if steps > 0 {
        // Steps, then back to the prompt's end and the same steps again: the same bits.
        sess.checkpoint(4);
        let run = |sess: &mut oxinfer::mistral5::Mistral5Session| -> (Vec<f32>, f64) {
            let t0 = std::time::Instant::now();
            let (mut all, mut next) = (Vec::new(), first);
            for _ in 0..steps {
                let l = m.forward(sess, &[next]);
                next = oxinfer::sampler::argmax(&l);
                all.extend(l);
            }
            (all, t0.elapsed().as_secs_f64())
        };
        let (a, ta) = run(&mut sess);
        sess.cut_to(n)?;
        let (b, tb) = run(&mut sess);
        let same = a.iter().zip(&b).filter(|(x, y)| x.to_bits() == y.to_bits()).count();
        println!(
            "{steps} steps after the prompt: {:.1} tok/s; again after going back to position {n}: {:.1} tok/s, {same} of {} logits the same bits",
            steps as f64 / ta,
            steps as f64 / tb,
            a.len()
        );
        out.extend(a);
    }
    debug_assert_eq!(out.len(), (steps + 1) * vocab);
    if let Some(path) = dump {
        let bytes: Vec<u8> = out.iter().flat_map(|x| x.to_le_bytes()).collect();
        std::fs::write(&path, bytes).with_context(|| format!("write {path}"))?;
        let lines: Vec<String> = sel
            .iter()
            .map(|(pos, s)| format!("{pos} {}", s.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(" ")))
            .collect();
        std::fs::write(format!("{path}.sel"), lines.join("\n"))?;
    }
    Ok(())
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let usage = "usage: mistral5_check MODEL REF.safetensors [--chunk N] [--quant bf16|q8|q4] [--dump FILE] [--cpu] [--mmap]";
    let model = args.next().context(usage)?;
    if model == "--cpu-bench" {
        return cpu_bench(args);
    }
    if model == "--routed-bench" {
        return routed_bench(args);
    }
    if model == "--write-tiny" {
        return write_tiny(args);
    }
    #[cfg(feature = "hf")]
    if model == "--plan" {
        // What `SPEC` (a repo id, `org/name:QUANT`) would fetch into CACHE: nothing is downloaded.
        let spec = args.next().context("--plan SPEC CACHE")?;
        let cache = args.next().context("--plan SPEC CACHE")?;
        let p = oxinfer::hf::plan(&spec, Some(Path::new(&cache)))?.to_json();
        let files = p["files"].as_array().cloned().unwrap_or_default();
        println!("{spec}: {} files, {:.2} GB", files.len(), p["total"].as_f64().unwrap_or(0.0) / 1e9);
        for f in files {
            println!(
                "  {:8.2} GB  {}",
                f["size"].as_f64().unwrap_or(0.0) / 1e9,
                f["name"].as_str().unwrap_or("?")
            );
        }
        return Ok(());
    }
    if model == "--vision" {
        // The release's vision tower against a conversion's mmproj file, on a drawn picture
        // of W x H pixels: the soft tokens of both.
        let usage = "--vision MODEL MMPROJ.gguf W H";
        let dir = args.next().context(usage)?;
        let mmproj = args.next().context(usage)?;
        let w: usize = args.next().context(usage)?.parse()?;
        let h: usize = args.next().context(usage)?.parse()?;
        let dir = Path::new(&dir);
        let dim = Mistral5Config::load(dir)?.dim;
        let rgb: Vec<u8> = (0..w * h * 3)
            .map(|i| {
                let (x, y, c) = (i / 3 % w, i / 3 / w, i % 3);
                let disc = (x as i64 - w as i64 / 3).pow(2) + (y as i64 - h as i64 / 2).pow(2) < (h as i64 / 4).pow(2);
                match (disc, c) {
                    (true, 0) => 230,
                    (true, _) => 30,
                    (false, _) => ((x * 255 / w + y * (c + 1) * 40 / h) % 256) as u8,
                }
            })
            .collect();
        let run = |files: &ModelFiles, cfg: oxinfer::pixtral::PixtralConfig| -> Result<(Vec<f32>, String)> {
            let t0 = std::time::Instant::now();
            let tower = oxinfer::pixtral::PixtralTower::load(cfg, files, dim)?;
            let img = tower.preprocess(&rgb, w, h);
            let out = tower.encode(&img);
            eprintln!("[{} soft tokens in {:.2}s]", out.len() / dim, t0.elapsed().as_secs_f64());
            Ok((out, tower.placeholder(&img)))
        };
        let files = ModelFiles::open(dir, false)?;
        let own = oxinfer::pixtral::PixtralConfig::load(dir)?.context("the model has no vision tower")?;
        let (a, pa) = run(&files, own)?;
        let side = Path::new(&mmproj);
        let sf = ModelFiles::open(side, false)?;
        let m = oxinfer::pixtral::Mmproj::File(side.to_path_buf());
        let cfg = oxinfer::pixtral::PixtralConfig::load_with(dir, &m)?.context("not a Pixtral mmproj file")?;
        let (b, pb) = run(&sf, cfg)?;
        anyhow::ensure!(
            a.len() == b.len() && pa == pb,
            "{} and {} values, placeholders equal: {}",
            a.len(),
            b.len(),
            pa == pb
        );
        let max = a.iter().zip(&b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
        let scale = a.iter().fold(0f32, |m, x| m.max(x.abs()));
        println!(
            "vision: {w}x{h} pixels, {} soft tokens of {dim}; the mmproj file's within {max:.3e} of the release's (values up to {scale:.2})",
            a.len() / dim
        );
        return Ok(());
    }
    if model == "--long" {
        return long(args);
    }
    if model == "--compare-dumps" {
        // Two dumps of `--long`: the logits row by row and the indexers' choices.
        let usage = "--compare-dumps A B VOCAB";
        let (a, b) = (args.next().context(usage)?, args.next().context(usage)?);
        let vocab: usize = args.next().context(usage)?.parse()?;
        let read = |p: &str| -> Result<Vec<f32>> {
            Ok(std::fs::read(p)?
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect())
        };
        let (la, lb) = (read(&a)?, read(&b)?);
        anyhow::ensure!(la.len() == lb.len(), "{} and {} values", la.len(), lb.len());
        for (i, (x, y)) in la.chunks(vocab).zip(lb.chunks(vocab)).enumerate() {
            let (max, kl, same) = compare(x, y);
            let bits = x.iter().zip(y).filter(|(p, q)| p.to_bits() == q.to_bits()).count();
            let top = |v: &[f32]| {
                let mut i: Vec<usize> = (0..v.len()).collect();
                i.sort_by(|&p, &q| v[q].total_cmp(&v[p]));
                i.truncate(10);
                i
            };
            let peak = x.iter().fold(0f32, |m, v| m.max(v.abs()));
            println!(
                "row {i}: max logit diff {max:.3e} (values up to {peak:.1}), KL {kl:.3e}, same top-1 {same}, ten highest in the \
                 same order {}, {bits} of {vocab} the same bits",
                top(x) == top(y)
            );
        }
        let sel = |p: &str| -> Vec<Vec<u32>> {
            std::fs::read_to_string(format!("{p}.sel"))
                .unwrap_or_default()
                .lines()
                .map(|l| l.split_whitespace().skip(1).filter_map(|v| v.parse().ok()).collect())
                .collect()
        };
        let (sa, sb) = (sel(&a), sel(&b));
        let (mut both, mut all) = (0usize, 0usize);
        for (x, y) in sa.iter().zip(&sb) {
            let set: std::collections::HashSet<u32> = x.iter().copied().collect();
            both += y.iter().filter(|v| set.contains(v)).count();
            all += x.len();
        }
        if all > 0 {
            println!(
                "indexers: {} selections on each side, {both} of {all} chosen positions the same",
                sa.len().min(sb.len())
            );
        }
        return Ok(());
    }
    if model == "--fp8-grid" {
        // The release's `quantization` section names FP8 E4M3 weights in blocks of 32 inputs
        // with power-of-two scales, and the files hold a `qscale_weight` beside some bf16
        // matrices: how many of those matrices' values are already E4M3 values times their
        // block's scale (a bf16 value has 7 mantissa bits, E4M3 three: one in 16 by chance).
        let dir = args.next().context("--fp8-grid MODEL")?;
        let files = ModelFiles::open(Path::new(&dir), false)?;
        let mut names: Vec<String> = files.names().filter(|n| n.ends_with(".qscale_weight")).cloned().collect();
        names.sort();
        let (mut on, mut all, mut bytes, mut pow2, mut scales, mut top) = (0u64, 0u64, 0u64, 0u64, 0u64, 0f32);
        for q in &names {
            let wn = q.replace(".qscale_weight", ".weight");
            let (Some(wi), Some(qi)) = (files.info(&wn), files.info(q)) else {
                continue;
            };
            if wi.dtype != "BF16" || wi.shape.len() != 2 || qi.shape.len() != 2 || qi.shape[0] != wi.shape[0] {
                println!("{wn}: {} {:?} with scales {:?}: not read", wi.dtype, wi.shape, qi.shape);
                continue;
            }
            let (rows, cols, blocks) = (wi.shape[0], wi.shape[1], qi.shape[1]);
            let per = cols / blocks;
            let (w, sc) = (files.bf16(&wn)?, files.f32(q)?);
            for (r, row) in w.chunks(cols).enumerate().take(rows) {
                for (b, blk) in row.chunks(per).enumerate() {
                    let s = sc[r * blocks + b];
                    scales += 1;
                    pow2 += u64::from(s > 0.0 && s.to_bits() & 0x007F_FFFF == 0);
                    for &u in blk {
                        let a = (f32::from_bits((u as u32) << 16) / s).abs();
                        top = top.max(a);
                        let grid = if a < 1.0 / 64.0 {
                            a * 512.0 == (a * 512.0).trunc()
                        } else {
                            a <= 448.0 && a.to_bits() & 0x000F_FFFF == 0
                        };
                        on += u64::from(grid);
                    }
                }
            }
            all += w.len() as u64;
            bytes += 2 * w.len() as u64;
        }
        println!(
            "{} matrices with a qscale_weight, {:.2} GB as bf16: {on} of {all} values ({:.2}%) are E4M3 values times their              block's scale (6.25% of bf16 values are by chance); {pow2} of {scales} scales are powers of two; largest              |weight / scale| {top}",
            names.len(),
            bytes as f64 / 1e9,
            100.0 * on as f64 / all.max(1) as f64
        );
        return Ok(());
    }
    if model == "--tokenize" {
        // Each line of FILE is a JSON string; prints its ids, and checks that they decode back.
        let dir = args.next().context("--tokenize MODEL FILE")?;
        let file = args.next().context("--tokenize MODEL FILE")?;
        let tok = oxinfer::engine::load_tokenizer(Path::new(&dir))?;
        for line in std::fs::read_to_string(&file)?.lines() {
            let text: String = serde_json::from_str(line)?;
            let ids = oxinfer::prompt::Prompt::literal(&text).encode(&tok)?;
            let back = tok.decode(&ids, false).map_err(|e| anyhow::anyhow!("{e}"))?;
            anyhow::ensure!(back == text, "{text:?} decodes to {back:?}");
            println!("{}", ids.iter().map(|i| i.to_string()).collect::<Vec<_>>().join(" "));
        }
        return Ok(());
    }
    if model == "--chat" {
        // Each line of FILE is a conversation; prints the ids of its prompt.
        let dir = args.next().context("--chat MODEL FILE")?;
        let file = args.next().context("--chat MODEL FILE")?;
        let tok = oxinfer::engine::load_tokenizer(Path::new(&dir))?;
        for line in std::fs::read_to_string(&file)?.lines() {
            let ids = chat_prompt(&serde_json::from_str(line)?)?.encode(&tok)?;
            println!("{}", ids.iter().map(|i| i.to_string()).collect::<Vec<_>>().join(" "));
        }
        return Ok(());
    }
    let refp = args.next().context(usage)?;
    let (mut chunk, mut cpu, mut mmap, mut rows, mut batch, mut runs) = (None, false, false, 0usize, 0usize, 0usize);
    let mut quant = oxinfer::model::Quant::Bf16;
    let mut dump: Option<String> = None;
    while let Some(a) = args.next() {
        match a.as_str() {
            "--chunk" => chunk = Some(args.next().context("--chunk N")?.parse::<usize>()?),
            "--quant" => quant = oxinfer::model::Quant::parse(&args.next().context("--quant Q")?).context("--quant bf16|q8|q4")?,
            "--cpu" => cpu = true,
            "--rows" => rows = args.next().context("--rows K")?.parse::<usize>()?,
            "--batch" => batch = args.next().context("--batch K")?.parse::<usize>()?,
            "--runs" => runs = args.next().context("--runs K")?.parse::<usize>()?,
            "--mmap" => mmap = true,
            "--dump" => dump = Some(args.next().context("--dump FILE")?),
            other => anyhow::bail!("unknown argument {other}"),
        }
    }
    let dev = if cpu {
        oxinfer::platform::DevicePref::Cpu
    } else {
        oxinfer::platform::DevicePref::Auto
    };
    oxinfer::gpu::init(&oxinfer::platform::detect(), dev)?;
    let dir = Path::new(&model);
    let cfg = Mistral5Config::load(dir)?;
    // (A release is mapped, as the engine does: its experts are repacked in memory.)
    let files = ModelFiles::open(dir, !mmap && !oxinfer::mistral5::is_native_dir(dir))?;
    let t0 = std::time::Instant::now();
    let mut m = Mistral5Model::load(cfg, &files, quant)?;
    if Mistral5Model::has_mtp_weights(&files) {
        m.load_mtp(&files)?;
    }
    eprintln!("[{} blocks, loaded in {:.2}s]", m.cfg.n_blocks(), t0.elapsed().as_secs_f64());
    let st = SafeTensors::open(Path::new(&refp), true)?;
    let ids = i64s(&st, "ids")?;
    let refs = f32s(&st, "logits")?;
    let (vocab, h) = (m.cfg.vocab_size, m.cfg.dim);
    let chunk = chunk.unwrap_or(ids.len()).max(1);

    let mut sess = m.new_session();
    let (mut ours, mut hidden) = (Vec::with_capacity(ids.len() * vocab), Vec::new());
    let t0 = std::time::Instant::now();
    for c in ids.chunks(chunk) {
        let hs = m.forward_hidden(&mut sess, c);
        ours.extend(m.logits(&hs, c.len()));
        hidden.extend(hs);
    }
    eprintln!(
        "[prefill {} tokens in chunks of {chunk}: {:.2}s]",
        ids.len(),
        t0.elapsed().as_secs_f64()
    );
    // A reference with fewer rows than the prompt has its last positions.
    report("prefill", &ours[ours.len() - refs.len()..], &refs, vocab);
    if st.info("hidden").is_some() {
        let want = f32s(&st, "hidden")?;
        let got = &hidden[hidden.len() - want.len()..];
        let max = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        println!("hidden states: {} positions, max diff {max:.3e}", want.len() / h);
    }
    if st.info("mtp_logits").is_some() && m.mtp_depth() > 0 {
        // The head's drafts after the prompt (its cache fed by the prompt's passes).
        let want = f32s(&st, "mtp_logits")?;
        let next = oxinfer::sampler::argmax(&ours[ours.len() - vocab..]);
        let got = m.mtp_draft_logits(&mut sess, next, want.len() / vocab);
        report("MTP drafts", &got, &want, vocab);
    }
    if rows > 0 {
        // A pass of K tokens against the same tokens one at a time, from the same session:
        // what a drafting round's verification is to plain decoding.
        let toks: Vec<u32> = (0..rows).map(|i| ids[i % ids.len()]).collect();
        for k in 2..=rows {
            let (mut a, mut b) = (m.new_session(), m.new_session());
            m.forward_hidden(&mut a, &ids);
            m.forward_hidden(&mut b, &ids);
            let one: Vec<f32> = toks[..k].iter().flat_map(|&t| m.forward_hidden(&mut a, &[t])).collect();
            let pass = m.forward_hidden(&mut b, &toks[..k]);
            let max = one.iter().zip(&pass).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
            let same = one.iter().zip(&pass).filter(|(x, y)| x.to_bits() == y.to_bits()).count();
            println!(
                "a pass of {k} tokens against {k} steps: max diff {max:.3e}, {same} of {} values the same bits",
                one.len()
            );
        }
    }
    if batch > 0 {
        // Steps of 2..=K sessions as one pass against each session's own steps: the logits
        // (what concurrent replies get), and the time of 8 steps each way.
        use oxinfer::generate::TextLm;
        for k in 2..=batch {
            let fresh = || -> Vec<_> {
                (0..k)
                    .map(|i| {
                        let mut s = m.new_session();
                        m.forward_hidden(&mut s, &ids[..(i % ids.len()) + 1]);
                        s
                    })
                    .collect()
            };
            let (mut alone, mut together) = (fresh(), fresh());
            let (mut same, mut all, mut max) = (0usize, 0usize, 0f32);
            let (mut ta, mut tb) = (0f64, 0f64);
            let mut next: Vec<u32> = (0..k).map(|i| ids[(i + 1) % ids.len()]).collect();
            for _ in 0..8 {
                let t0 = std::time::Instant::now();
                let want: Vec<Vec<f32>> = alone.iter_mut().zip(&next).map(|(s, &t)| m.forward(s, &[t])).collect();
                ta += t0.elapsed().as_secs_f64();
                let t0 = std::time::Instant::now();
                let mut refs: Vec<_> = together.iter_mut().collect();
                let got = m.forward_batch(&mut refs, &next);
                tb += t0.elapsed().as_secs_f64();
                for (g, w) in got.iter().zip(&want) {
                    same += g.iter().zip(w).filter(|(x, y)| x.to_bits() == y.to_bits()).count();
                    all += g.len();
                    max = g.iter().zip(w).map(|(x, y)| (x - y).abs()).fold(max, f32::max);
                }
                next = want.iter().map(|l| oxinfer::sampler::argmax(l)).collect();
            }
            println!(
                "{k} sessions, 8 steps: {same} of {all} logits the same bits (max diff {max:.3e}); {:.1} tok/s one after another, {:.1} tok/s as one pass",
                (8 * k) as f64 / ta,
                (8 * k) as f64 / tb
            );
        }
    }
    if runs > 0 {
        // The prompts of K sessions (other tokens and lengths, half of them after a first
        // turn) as rows of one pass against each session's own pass: what requests that
        // wait together get (`batch::prompt_run`). Those of one class go together.
        let prompt = |i: usize| -> Vec<u32> {
            let n = 9 + (i * 37) % (2 * ids.len());
            (0..n).map(|j| ids[(j + i * 7) % ids.len()]).collect()
        };
        let fresh = || -> Vec<_> {
            (0..runs)
                .map(|i| {
                    let mut s = m.new_session();
                    if i % 2 == 1 {
                        m.forward_hidden(&mut s, &ids);
                    }
                    s
                })
                .collect()
        };
        let prompts: Vec<Vec<u32>> = (0..runs).map(prompt).collect();
        let (mut alone, mut together) = (fresh(), fresh());
        let t0 = std::time::Instant::now();
        let want: Vec<Vec<f32>> = alone.iter_mut().zip(&prompts).map(|(s, p)| m.forward_hidden(s, p)).collect();
        let ta = t0.elapsed().as_secs_f64();
        let mut classes: Vec<(Option<u64>, Vec<usize>)> = Vec::new();
        for (i, (s, p)) in together.iter().zip(&prompts).enumerate() {
            let c = m.run_class(s, p.len());
            match classes.iter_mut().find(|k| k.0 == c && c.is_some()) {
                Some(k) => k.1.push(i),
                None => classes.push((c, vec![i])),
            }
        }
        let mut got: Vec<Vec<f32>> = vec![Vec::new(); runs];
        let t0 = std::time::Instant::now();
        let mut left: Vec<Option<&mut _>> = together.iter_mut().map(Some).collect();
        for (_, members) in &classes {
            let mut rs: Vec<(&mut _, &[u32])> = members.iter().map(|&i| (left[i].take().unwrap(), &prompts[i][..])).collect();
            for (&i, hs) in members.iter().zip(m.forward_runs(&mut rs)) {
                got[i] = hs;
            }
        }
        let tb = t0.elapsed().as_secs_f64();
        let tokens: usize = prompts.iter().map(|p| p.len()).sum();
        let (mut same, mut all, mut max) = (0usize, 0usize, 0f32);
        for (g, w) in got.iter().zip(&want) {
            same += g.iter().zip(w).filter(|(x, y)| x.to_bits() == y.to_bits()).count();
            all += w.len();
            max = g.iter().zip(w).map(|(x, y)| (x - y).abs()).fold(max, f32::max);
        }
        // What follows a prompt read with others is the session's own too.
        let mut after = 0usize;
        for (a, b) in alone.iter_mut().zip(together.iter_mut()) {
            let (x, y) = (m.forward_hidden(a, &[ids[0]]), m.forward_hidden(b, &[ids[0]]));
            after += x.iter().zip(&y).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
        }
        println!(
            "{runs} prompts ({tokens} tokens, {} passes): {same} of {all} values the same bits (max diff {max:.3e}), {after} values of \
             the next step differ; {:.1} tok/s one after another, {:.1} tok/s together",
            classes.len(),
            tokens as f64 / ta,
            tokens as f64 / tb
        );
    }
    if st.info("gen").is_some() {
        let gen_ids = i64s(&st, "gen")?;
        let mut got = Vec::new();
        for &tk in &gen_ids {
            got.extend(m.forward(&mut sess, &[tk]));
        }
        report("decode", &got, &f32s(&st, "decode_logits")?, vocab);
        ours.extend(got);
    }
    if let Some(path) = dump {
        let bytes: Vec<u8> = ours.iter().flat_map(|x| x.to_le_bytes()).collect();
        std::fs::write(&path, bytes).with_context(|| format!("write {path}"))?;
    }
    Ok(())
}
