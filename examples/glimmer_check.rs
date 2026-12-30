//! Compares a Muse Glimmer checkpoint run by oxinfer with reference outputs (as written by
//! `tools/ref_glimmer.py`: `ids` (I64), `logits` `[n, vocab]` at every prompt position (the last
//! 8 of a prompt of more than 64 tokens), `gen` (I64, greedy tokens) and `decode_logits`
//! `[len(gen), vocab]`, the logits after feeding each of them one at a time):
//!
//! ```text
//! glimmer_check MODEL REF.safetensors [--chunk N] [--cpu] [--mmap] [--quant bf16|q8|q4]
//! glimmer_check --write-tiny DIR [--gguf FILE] [--int4 DIR] [--nvfp4 DIR]
//! glimmer_check --tokenize MODEL FILE
//! glimmer_check --chat MODEL CASES.jsonl
//! glimmer_check --logits MODEL IDS_FILE OUT.bin [--chunk N] [--cpu] [--lora FILE[:SCALE]]...
//! glimmer_check --ppl MODEL TEXT_FILE N_CTX N_CHUNKS [--chunk N] [--cpu] [--lora FILE[:SCALE]]... [--ids-out FILE]
//! glimmer_check --kl A.bin B.bin
//! glimmer_check --rows MODEL [STEPS] [ROWS,...] [CTX] [--cpu] [--serial] [--stream] [--check-rows]
//! ```
//!
//! MODEL: a release folder, a GGUF file or a hub id. Prints, for the prefill (in chunks of N
//! tokens, default the whole prompt) and for the token-by-token decode, the largest logit
//! difference, the mean KL divergence and the agreement of the top token. `--write-tiny` writes
//! the tiny random checkpoint of `oxinfer::glimmer::tiny` (the release's layout, which the
//! reference script reads too), `--gguf` its decoder as a `muse-glimmer` GGUF file, `--int4`
//! the same model in the INT4 release's packed layout and `--nvfp4` in the NVFP4 release's. `--tokenize` prints the ids of each line
//! of FILE (a JSON string each), as literal text. `--chat` renders each conversation of
//! CASES.jsonl (as `tools/ref_glimmer_chat.py` writes them, with the release's template's text
//! and the release's tokenizer's ids) and compares the text and the ids.
//!
//! `--logits` runs the token ids of IDS_FILE (whitespace-separated) in passes of `--chunk`
//! tokens (default all) and writes the next-token logits (f32) at the last token of every 8, as
//! `tools/llama_pass_logits.cpp` writes llama.cpp's; `--kl A.bin B.bin` compares two such files
//! (KL of B's distribution from A's, top tokens, the largest logit difference). `--ppl` is
//! `llama-perplexity -c N_CTX --chunks N_CHUNKS` on the same text: tokenized after a BOS (as the
//! header adds one), cut into chunks of N_CTX tokens, each from an empty context with its first
//! token the BOS, the second half of each chunk scored. `--lora` attaches an adapter (a GGUF
//! LoRA or a PEFT folder) at run time, as `oxinfer --lora` does.

use anyhow::{Context, Result};
use oxinfer::generate::TextLm;
use oxinfer::safetensors::{ModelFiles, SafeTensors};
use std::path::Path;

// (The allocator of the `oxinfer` binary, so the rates printed here are the binary's.)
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
    let (mut max, mut kl, mut same, mut worst, mut off) = (0f32, 0f64, 0, 0, Vec::new());
    for i in 0..n {
        let (m, k, s) = compare(&ours[i * vocab..(i + 1) * vocab], &refs[i * vocab..(i + 1) * vocab]);
        if m > max {
            (max, worst) = (m, i);
        }
        if !s {
            off.push(i);
        }
        kl += k;
        same += s as usize;
    }
    if !off.is_empty() {
        eprintln!("[{what}: another top token at positions {off:?}]");
    }
    let scale = refs.iter().fold(0f32, |a, b| a.max(b.abs()));
    println!(
        "{what}: {n} positions, max logit diff {max:.3e} (at {worst}; logits up to {scale:.1}), mean KL {:.3e}, same top-1 {same}/{n}",
        kl / n as f64
    );
}

fn f32s_file(path: &str) -> Result<Vec<f32>> {
    Ok(std::fs::read(path)?
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect())
}

/// `--logits` and `--ppl`: see the module documentation.
fn run_text(mode: &str, mut args: impl Iterator<Item = String>) -> Result<()> {
    let ppl = mode == "--ppl";
    let g = if ppl {
        "--ppl MODEL TEXT_FILE N_CTX N_CHUNKS"
    } else {
        "--logits MODEL IDS_FILE OUT.bin"
    };
    let model = args.next().context(g)?;
    let input = args.next().context(g)?;
    let (out, n_ctx, n_chunks) = if ppl {
        (
            None,
            args.next().context(g)?.parse::<usize>()?,
            args.next().context(g)?.parse::<usize>()?,
        )
    } else {
        (Some(args.next().context(g)?), 0, 0)
    };
    let (mut chunk, mut cpu, mut loras, mut ids_out) = (None, false, Vec::new(), None);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--chunk" => chunk = Some(args.next().context("--chunk N")?.parse::<usize>()?),
            "--cpu" => cpu = true,
            "--lora" => {
                let spec = oxinfer::lora::LoraSpec::parse(&args.next().context("--lora FILE[:SCALE]")?)?;
                let path = oxinfer::lora::resolve(&spec.path.to_string_lossy(), None)?;
                loras.push(oxinfer::lora::LoraSpec::new(path, spec.scale));
            }
            "--ids-out" => ids_out = Some(args.next().context("--ids-out FILE")?),
            other => anyhow::bail!("unknown argument {other}"),
        }
    }
    let dir = oxinfer::engine::resolve_model(&model, None)?;
    let dev = if cpu {
        oxinfer::platform::DevicePref::Cpu
    } else {
        oxinfer::platform::DevicePref::Auto
    };
    oxinfer::gpu::init(&oxinfer::platform::detect(), dev)?;
    let files = ModelFiles::open(&dir, false)?;
    let t0 = std::time::Instant::now();
    let mut m = oxinfer::model::Model::load(oxinfer::config::TextConfig::load(&dir)?, &files, oxinfer::model::Quant::Bf16)?;
    for a in oxinfer::lora::attach_specs(&mut m, &loras, &dir, false)? {
        eprintln!(
            "[LoRA {}: rank {}, strength {}, {} modules]",
            a.path.display(),
            a.rank,
            a.strength,
            a.modules
        );
    }
    eprintln!("[loaded in {:.1}s]", t0.elapsed().as_secs_f64());
    let (h, vocab) = (m.cfg.hidden_size, m.cfg.vocab_size);
    let t0 = std::time::Instant::now();
    if let Some(out) = out {
        let mut ids: Vec<u32> = std::fs::read_to_string(&input)?
            .split_whitespace()
            .map(|v| v.parse::<u32>())
            .collect::<Result<_, _>>()?;
        ids.truncate(ids.len() / 8 * 8);
        let mut sess = m.new_session();
        let mut o = Vec::with_capacity(ids.len() / 8 * vocab * 4);
        let mut done = 0;
        for c in ids.chunks(chunk.unwrap_or(ids.len()).max(1)) {
            let hs = oxinfer::kernels::lm_prefill(|| TextLm::forward_hidden_mm(&m, &mut sess, c, &[]));
            for j in 0..c.len() {
                if (done + j + 1) % 8 == 0 {
                    o.extend(TextLm::logits(&m, &hs[j * h..(j + 1) * h], 1).iter().flat_map(|v| v.to_le_bytes()));
                }
            }
            done += c.len();
        }
        std::fs::write(&out, o)?;
        println!(
            "{} tokens, {} rows written to {out} in {:.1}s",
            ids.len(),
            ids.len() / 8,
            t0.elapsed().as_secs_f64()
        );
        return Ok(());
    }
    let hd = oxinfer::gguf::header(&dir)?;
    let bos = hd
        .get("tokenizer.ggml.bos_token_id")
        .and_then(oxinfer::gguf::Value::as_u64)
        .context("no BOS token id in the GGUF header")? as u32;
    let tok = oxinfer::engine::load_tokenizer(&dir)?;
    let enc = tok
        .encode(std::fs::read_to_string(&input)?.as_str(), false)
        .map_err(|e| anyhow::anyhow!("encode: {e}"))?;
    let mut ids = vec![bos];
    ids.extend_from_slice(enc.get_ids());
    if let Some(f) = ids_out {
        std::fs::write(f, ids.iter().map(|i| i.to_string()).collect::<Vec<_>>().join(" "))?;
    }
    let n_chunks = n_chunks.min(ids.len() / n_ctx);
    let first = n_ctx / 2;
    let (mut nll, mut count) = (0f64, 0usize);
    for ci in 0..n_chunks {
        let (nll0, count0) = (nll, count);
        let mut piece = ids[ci * n_ctx..(ci + 1) * n_ctx].to_vec();
        piece[0] = bos;
        let mut sess = m.new_session();
        let mut hs = Vec::with_capacity(n_ctx * h);
        // (The kernels of a prompt's prefill, as the engine runs it.)
        oxinfer::kernels::lm_prefill(|| {
            for c in piece.chunks(chunk.unwrap_or(n_ctx).max(1)) {
                hs.extend(TextLm::forward_hidden_mm(&m, &mut sess, c, &[]));
            }
        });
        let logits = TextLm::logits(&m, &hs[first * h..], n_ctx - first);
        for j in first..n_ctx - 1 {
            let row = &logits[(j - first) * vocab..(j - first + 1) * vocab];
            let mx = row.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
            let lse = mx + row.iter().map(|&v| (v as f64 - mx).exp()).sum::<f64>().ln();
            nll += lse - row[piece[j + 1] as usize] as f64;
            count += 1;
        }
        println!(
            "[{}] {:.4}  chunk {:.4}  ({:.1}s)",
            ci + 1,
            (nll / count as f64).exp(),
            ((nll - nll0) / (count - count0) as f64).exp(),
            t0.elapsed().as_secs_f64()
        );
    }
    println!(
        "perplexity over {n_chunks} chunks of {n_ctx} ({} of {} tokens): {:.4} (mean NLL {:.4})",
        n_chunks * n_ctx,
        ids.len(),
        (nll / count as f64).exp(),
        nll / count as f64
    );
    Ok(())
}

fn write_tiny(mut args: impl Iterator<Item = String>) -> Result<()> {
    use oxinfer::glimmer::tiny;
    let dir = args.next().context("--write-tiny DIR")?;
    let config = tiny::tiny_config(tiny::TINY_VOCAB, serde_json::json!({}));
    tiny::write_tiny(Path::new(&dir), &config)?;
    eprintln!("[wrote {dir}]");
    while let Some(a) = args.next() {
        match a.as_str() {
            "--gguf" => {
                let f = args.next().context("--gguf FILE")?;
                tiny::write_tiny_gguf(Path::new(&dir), Path::new(&f))?;
                eprintln!("[wrote {f}]");
            }
            "--int4" => {
                let d = args.next().context("--int4 DIR")?;
                tiny::write_tiny_int4(Path::new(&d), &config, 32, 32)?;
                eprintln!("[wrote {d}]");
            }
            "--draft" | "--draft-int4" | "--draft-nvfp4" => {
                let d = args.next().context("--draft DIR")?;
                let form = match a.as_str() {
                    "--draft" => tiny::DraftForm::Bf16,
                    "--draft-int4" => tiny::DraftForm::Int4,
                    _ => tiny::DraftForm::Nvfp4,
                };
                tiny::write_tiny_draft(Path::new(&d), &tiny::tiny_draft_config(tiny::TINY_VOCAB), form)?;
                eprintln!("[wrote {d}]");
            }
            "--act" => {
                let d = args.next().context("--act DIR")?;
                tiny::write_tiny_act(Path::new(&d), &config)?;
                eprintln!("[wrote {d}]");
            }
            "--nvfp4" => {
                let d = args.next().context("--nvfp4 DIR")?;
                tiny::write_tiny_nvfp4(Path::new(&d), &config)?;
                eprintln!("[wrote {d}]");
            }
            other => anyhow::bail!("unknown argument {other}"),
        }
    }
    Ok(())
}

/// The prompt of a conversation given as JSON on `date`: `system`, `tools` (`name`,
/// `description`, `parameters`), `think`, `effort`, `schema` and `messages` (`role` `system` /
/// `user` / `assistant` / `tool`, `content`, and for a reply `reasoning` and `calls` of `name`
/// and `arguments`; for a tool's message its `name`).
fn chat_prompt(c: &serde_json::Value, date: &str) -> Result<String> {
    use oxinfer::chat::{Conversation, GlimmerChat, Turn};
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
    let results: Vec<Vec<ToolResult>> = messages
        .iter()
        .map(|m| vec![ToolResult::new(text(&m["name"]), text(&m["content"]))])
        .collect();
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
    Ok(GlimmerChat::conversation_on(date, &conv))
}

/// `--chat MODEL CASES.jsonl`: every case's text and ids against the reference's.
fn chat(mut args: impl Iterator<Item = String>) -> Result<()> {
    let dir = oxinfer::engine::resolve_model(&args.next().context("--chat MODEL CASES.jsonl")?, None)?;
    let tok = oxinfer::engine::load_tokenizer(&dir)?;
    let (mut n, mut bad) = (0, 0);
    for line in std::fs::read_to_string(args.next().context("--chat MODEL CASES.jsonl")?)?.lines() {
        let case: serde_json::Value = serde_json::from_str(line)?;
        let name = case["name"].as_str().unwrap_or("?");
        n += 1;
        // A case of plain text: the ids alone.
        let ours = match case["raw"].as_str() {
            Some(raw) => raw.to_string(),
            None => chat_prompt(&case["conversation"], case["date"].as_str().unwrap_or(""))?,
        };
        let want = case["text"].as_str().context("text")?;
        if ours != want {
            bad += 1;
            let at = ours.bytes().zip(want.bytes()).take_while(|(a, b)| a == b).count();
            let cut = |s: &str| {
                let from = (0..=at.min(s.len())).rev().find(|&i| s.is_char_boundary(i)).unwrap_or(0);
                s[from..].chars().take(120).collect::<String>()
            };
            println!(
                "{name}: TEXT differs at byte {at}\n  ours: {:?}\n  ref:  {:?}",
                cut(&ours),
                cut(want)
            );
            continue;
        }
        let ids = oxinfer::prompt::Prompt::template(&ours).encode(&tok)?;
        let want: Vec<u32> = case["ids"]
            .as_array()
            .context("ids")?
            .iter()
            .map(|v| v.as_u64().unwrap_or(0) as u32)
            .collect();
        if ids != want {
            bad += 1;
            let at = ids.iter().zip(&want).take_while(|(a, b)| a == b).count();
            println!(
                "{name}: IDS differ at {at} of {} / {}: ours {:?}, ref {:?}",
                ids.len(),
                want.len(),
                &ids[at..(at + 8).min(ids.len())],
                &want[at..(at + 8).min(want.len())]
            );
        } else {
            println!("{name}: same text, same {} ids", ids.len());
        }
    }
    println!("{} of {n} cases agree", n - bad);
    anyhow::ensure!(bad == 0, "{bad} cases differ");
    Ok(())
}

/// `--rows MODEL [STEPS] [ROWS,...] [CTX] [--cpu] [--serial] [--stream] [--check-rows]`: batched decode steps (`TextLm::forward_batch`, the
/// server's concurrent requests) of 1, 2, 4 and 8 sessions of CTX tokens (default 137):
/// milliseconds a step, the median of STEPS (default 32) after two, and whether the first
/// session's logits are those of the same steps run alone (bit for bit).
/// Use `--cpu` to keep the whole model on the host and `--serial` to time one
/// request at a time with the same inputs and number of active sessions.
/// With `--stream`, evict host layers after use and count the units read.
/// For Gemma or Glimmer, `--check-rows` compares every logit of every
/// session to independent steps. Time and read counts then include cache
/// effects from the extra passes, so benchmark without this flag.
fn rows(mut args: impl Iterator<Item = String>) -> Result<()> {
    let model = args
        .next()
        .context("--rows MODEL [STEPS] [ROWS,...] [CTX] [--cpu] [--serial] [--stream] [--check-rows]")?;
    let mut pref = oxinfer::platform::DevicePref::Auto;
    let mut serial = false;
    let mut check = false;
    let mut stream = false;
    let mut positional = Vec::new();
    for arg in args {
        match arg.as_str() {
            "--cpu" => pref = oxinfer::platform::DevicePref::Cpu,
            "--serial" => serial = true,
            "--check-rows" => check = true,
            "--stream" => stream = true,
            _ if arg.starts_with("--") => anyhow::bail!("unknown --rows option {arg}"),
            _ => positional.push(arg),
        }
    }
    anyhow::ensure!(positional.len() <= 3, "expected [STEPS] [ROWS,...] [CTX]");
    let mut args = positional.into_iter();
    let steps: usize = args.next().map_or(Ok(32), |v| v.parse())?;
    let counts: Vec<usize> = args
        .next()
        .unwrap_or("1,2,4,8".into())
        .split(',')
        .map(|v| v.parse())
        .collect::<Result<_, _>>()?;
    let ctx: u32 = args.next().map_or(Ok(137), |v| v.parse())?;
    anyhow::ensure!(
        steps > 0 && ctx > 0 && !counts.contains(&0),
        "steps, context and row counts must be positive"
    );
    let dir = oxinfer::engine::resolve_model(&model, None)?;
    oxinfer::gpu::init(&oxinfer::platform::detect(), pref)?;
    let files = ModelFiles::open(&dir, false)?;
    let mut m = oxinfer::model::Model::load(oxinfer::config::TextConfig::load(&dir)?, &files, oxinfer::model::Quant::Bf16)?;
    let reader = if stream {
        let mut opts = oxinfer::stream::StreamOptions::default();
        opts.resident_bytes = Some(0);
        Some(oxinfer::stream::attach_gemma(&mut m, &files, opts)?)
    } else {
        None
    };
    let prompt = |i: usize| -> Vec<u32> { (0..ctx).map(|j| (j * 97 + 13 * i as u32 + 5) % 30000).collect() };
    // The first session alone, for the comparison.
    let mut alone: Vec<Vec<f32>> = Vec::new();
    {
        let mut s = m.new_session();
        let mut t = TextLm::forward(&m, &mut s, &prompt(0));
        let mut tok = 100;
        for _ in 0..steps + 2 {
            t = TextLm::forward(&m, &mut s, &[tok]);
            tok = oxinfer::sampler::argmax(&t);
            alone.push(t.clone());
        }
        let _ = t;
    }
    for &b in &counts {
        let mut sess: Vec<_> = (0..b)
            .map(|i| {
                let mut s = m.new_session();
                TextLm::forward(&m, &mut s, &prompt(i));
                s
            })
            .collect();
        let mut toks: Vec<u32> = (0..b as u32).map(|i| 100 + i).collect();
        let mut times = Vec::with_capacity(steps);
        let mut same = 0;
        let mut before = None;
        let mut reference = check.then(|| sess.clone());
        for (step, al) in alone.iter().enumerate() {
            if step == 2 {
                before = reader.as_ref().map(|r| r.stats());
            }
            let t0 = std::time::Instant::now();
            let ls = if serial || b == 1 {
                sess.iter_mut().zip(&toks).map(|(s, &t)| TextLm::forward(&m, s, &[t])).collect()
            } else {
                let mut refs: Vec<&mut _> = sess.iter_mut().collect();
                TextLm::forward_batch(&m, &mut refs, &toks)
            };
            let dt = t0.elapsed().as_secs_f64() * 1e3;
            if step >= 2 {
                times.push(dt);
            }
            if let Some(refs) = &mut reference {
                for (i, (s, &tok)) in refs.iter_mut().zip(&toks).enumerate() {
                    let want = TextLm::forward(&m, s, &[tok]);
                    anyhow::ensure!(
                        ls[i] == want,
                        "{b} sessions, step {step}, row {i}: logits differ from solo decoding"
                    );
                }
            }
            same += (ls[0] == *al) as usize;
            toks = ls.iter().map(|l| oxinfer::sampler::argmax(l)).collect();
        }
        if check {
            println!("{b} sessions: all {} rows match solo logits", b * (steps + 2));
            continue;
        }
        if let (Some(reader), Some(before)) = (&reader, before) {
            let delta = reader.stats() - before;
            println!(
                "{b} sessions: {:.1} streamed units and {:.1} MiB read from storage per timed step",
                delta.units as f64 / steps as f64,
                delta.bytes_read as f64 / (1048576. * steps as f64),
            );
        }
        times.sort_by(f64::total_cmp);
        let med = times[times.len() / 2];
        println!(
            "{b} rows: {med:.2} ms a step (min {:.2}, max {:.2}), {:.1} tok/s together; first row = alone at {same} of {} steps",
            times[0],
            times[times.len() - 1],
            b as f64 * 1e3 / med,
            steps + 2
        );
    }
    Ok(())
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let usage = "usage: glimmer_check MODEL REF.safetensors [--chunk N] [--cpu] [--mmap] [--quant Q]";
    let model = args.next().context(usage)?;
    if model == "--write-tiny" {
        return write_tiny(args);
    }
    if model == "--chat" {
        return chat(args);
    }
    if model == "--kl" {
        let a = f32s_file(&args.next().context("--kl A.bin B.bin")?)?;
        let b = f32s_file(&args.next().context("--kl A.bin B.bin")?)?;
        anyhow::ensure!(a.len() == b.len(), "{} and {} values", a.len(), b.len());
        let vocab = 202_048;
        anyhow::ensure!(a.len().is_multiple_of(vocab), "not rows of {vocab}");
        report("logits", &b, &a, vocab);
        return Ok(());
    }
    if model == "--logits" || model == "--ppl" {
        return run_text(&model, args);
    }
    if model == "--rows" {
        return rows(args);
    }
    if model == "--tokenize" {
        let dir = oxinfer::engine::resolve_model(&args.next().context("--tokenize MODEL FILE")?, None)?;
        let tok = oxinfer::engine::load_tokenizer(&dir)?;
        for line in std::fs::read_to_string(args.next().context("--tokenize MODEL FILE")?)?.lines() {
            let text: String = serde_json::from_str(line)?;
            let enc = tok.encode(text.as_str(), false).map_err(|e| anyhow::anyhow!("encode: {e}"))?;
            println!("{:?}", enc.get_ids());
        }
        return Ok(());
    }
    let refp = args.next().context(usage)?;
    let (mut chunk, mut cpu, mut mmap, mut quant) = (None, false, false, oxinfer::model::Quant::Bf16);
    let mut draft = None;
    while let Some(a) = args.next() {
        match a.as_str() {
            "--draft" => draft = Some(args.next().context("--draft DRAFT")?),
            "--chunk" => chunk = Some(args.next().context("--chunk N")?.parse::<usize>()?),
            "--cpu" => cpu = true,
            "--mmap" => mmap = true,
            "--quant" => quant = oxinfer::model::Quant::parse(&args.next().context("--quant Q")?).context("--quant: bf16, q8 or q4")?,
            other => anyhow::bail!("unknown argument {other}"),
        }
    }
    let dir = oxinfer::engine::resolve_model(&model, None)?;
    let dev = if cpu {
        oxinfer::platform::DevicePref::Cpu
    } else {
        oxinfer::platform::DevicePref::Auto
    };
    oxinfer::gpu::init(&oxinfer::platform::detect(), dev)?;
    let files = ModelFiles::open(&dir, !mmap)?;
    let st = SafeTensors::open(Path::new(&refp), true)?;
    let t0 = std::time::Instant::now();
    let m = oxinfer::model::Model::load(oxinfer::config::TextConfig::load(&dir)?, &files, quant)?;
    eprintln!("[loaded in {:.1}s]", t0.elapsed().as_secs_f64());
    let vocab = m.cfg.vocab_size;

    let mut ids = i64s(&st, "ids")?;
    // An image of the reference: its soft tokens against ours, then in front of the prompt.
    let mut image = Vec::new();
    if st.info("pixels").is_some() {
        use oxinfer::glimmer_vision::{GlimmerImage, GlimmerVision, GlimmerVisionConfig};
        let (vc, side) = GlimmerVisionConfig::load_with(&dir, &oxinfer::pixtral::Mmproj::Auto)?.context("the model has no vision tower")?;
        let side = side.map(|p| oxinfer::glimmer_vision::open_mmproj(&p)).transpose()?;
        let t0 = std::time::Instant::now();
        let tower = GlimmerVision::load(vc, side.as_ref().unwrap_or(&files), m.cfg.hidden_size)?;
        let (grid, px) = (i64s(&st, "grid")?, f32s(&st, "pixels")?);
        let (rows, cols) = (grid[0] as usize, grid[1] as usize);
        // (The reference's rows hold the frame twice.)
        let d = px.len() / (rows * cols) / tower.cfg.patch_temporal;
        let patches: Vec<f32> = px
            .chunks(d * tower.cfg.patch_temporal)
            .flat_map(|r| r[..d].iter().copied())
            .collect();
        let t1 = std::time::Instant::now();
        image = tower.encode(&GlimmerImage { patches, rows, cols });
        let want = f32s(&st, "image")?;
        // (The reference's rows are after the norm of the rows that enter the text model.)
        let mut normed = image.clone();
        m.embed_in(&mut normed);
        let worst = normed.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        let top = want.iter().fold(0f32, |a, b| a.max(b.abs()));
        println!(
            "image: {rows}x{cols} patches, {} soft tokens, max diff {worst:.3e} (values up to {top:.2}); tower loaded in {:.2}s, encoded in {:.2}s",
            want.len() / m.cfg.hidden_size,
            (t1 - t0).as_secs_f64(),
            t1.elapsed().as_secs_f64()
        );
        anyhow::ensure!(
            image.len() == want.len(),
            "image: {} values for the reference's {}",
            image.len(),
            want.len()
        );
        let mut all = vec![tower.cfg.image_token_id; image.len() / m.cfg.hidden_size];
        all.extend(&ids);
        ids = all;
    }
    let refs = f32s(&st, "logits")?;
    let kept = refs.len() / vocab;
    let chunk = chunk.unwrap_or(ids.len()).max(1);
    let mut sess = m.new_session();
    let mut ours = Vec::with_capacity(refs.len());
    // The drafter: its context is the target's streams at the prompt's positions.
    let ddir = draft.map(|d| oxinfer::engine::resolve_model(&d, None)).transpose()?;
    let dfiles = ddir.as_ref().map(|d| ModelFiles::open(d, !mmap)).transpose()?;
    let dm = match (&ddir, &dfiles) {
        (Some(d), Some(f)) => Some(oxinfer::dspark::Dspark::load(d, f, m.cfg.hidden_size, vocab, quant)?),
        _ => None,
    };
    let mut dsess = dm.as_ref().map(|d| d.new_session());
    let mut feats_all = Vec::new();
    let t0 = std::time::Instant::now();
    let mut done = 0;
    for c in ids.chunks(chunk) {
        let hs = match (&dm, &mut dsess) {
            (Some(d), Some(ds)) => {
                let mut feats = Vec::new();
                let hs = oxinfer::dspark::Target::forward_feats(&m, &mut sess, c, &[], &d.cfg.target_layers, &mut feats);
                d.inject(ds, &feats, c.len());
                feats_all.extend(feats);
                hs
            }
            _ => {
                let h = m.cfg.hidden_size;
                let mm: Vec<(usize, &[f32])> = (done..done + c.len())
                    .filter(|&i| i * h < image.len())
                    .map(|i| (i - done, &image[i * h..(i + 1) * h]))
                    .collect();
                TextLm::forward_hidden_mm(&m, &mut sess, c, &mm)
            }
        };
        // (Only the rows the reference kept.)
        let from = (ids.len() - kept).saturating_sub(done).min(c.len());
        let h = m.cfg.hidden_size;
        ours.extend(TextLm::logits(&m, &hs[from * h..], c.len() - from));
        done += c.len();
    }
    let dt = t0.elapsed().as_secs_f64();
    eprintln!(
        "[prefill {} tokens in chunks of {chunk}: {dt:.2}s, {:.1} tok/s]",
        ids.len(),
        ids.len() as f64 / dt
    );
    report("prefill", &ours, &refs, vocab);
    if let (Some(d), Some(ds)) = (&dm, &mut dsess) {
        let fref = f32s(&st, "draft_feats")?;
        let worst = feats_all.iter().zip(&fref).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        let top = fref.iter().fold(0f32, |a, b| a.max(b.abs()));
        println!("draft context: {} values, max diff {worst:.3e} (values up to {top:.1})", fref.len());
        let anchor = i64s(&st, "draft_anchor")?[0];
        let (cand, scores, want) = (i64s(&st, "draft_cand")?, f32s(&st, "draft_scores")?, i64s(&st, "draft_tokens")?);
        let k = want.len();
        let t0 = std::time::Instant::now();
        let (lg, got) = d.draft_logits(&m, ds, anchor, k);
        let dt = t0.elapsed().as_secs_f64();
        let top_k = cand.len() / k;
        let (mut worst, mut shared) = (0f32, 0usize);
        for r in 0..k {
            let row = &lg[r * vocab..(r + 1) * vocab];
            for (c, s) in cand[r * top_k..(r + 1) * top_k].iter().zip(&scores[r * top_k..(r + 1) * top_k]) {
                let ours = row[*c as usize];
                if ours.is_finite() {
                    shared += 1;
                    worst = worst.max((ours - s).abs());
                }
            }
        }
        let same = got.iter().zip(&want).take_while(|(a, b)| a == b).count();
        println!(
            "draft: {k} rows in {dt:.3}s, {shared}/{} candidates the reference's, max score diff {worst:.3e} on them, tokens {same}/{k} the reference's",
            k * top_k
        );
    }

    if st.info("gen").is_some() {
        let gen_ids = i64s(&st, "gen")?;
        let dref = f32s(&st, "decode_logits")?;
        let mut got = Vec::with_capacity(dref.len());
        let mut greedy = Vec::with_capacity(gen_ids.len());
        let argmax = |v: &[f32]| v.iter().enumerate().max_by(|x, y| x.1.total_cmp(y.1)).unwrap().0 as u32;
        // Our own greedy continuation of the prompt, beside the logits after the reference's.
        let mut next = argmax(&ours[ours.len() - vocab..]);
        let t0 = std::time::Instant::now();
        for &tk in &gen_ids {
            greedy.push(next);
            let lg = TextLm::forward(&m, &mut sess, &[tk]);
            if next == tk {
                next = argmax(&lg);
            }
            got.extend(lg);
        }
        let dt = t0.elapsed().as_secs_f64();
        eprintln!("[decode {} tokens: {:.1} tok/s]", gen_ids.len(), gen_ids.len() as f64 / dt);
        report("decode", &got, &dref, vocab);
        let same = greedy.iter().zip(&gen_ids).take_while(|(a, b)| a == b).count();
        println!("greedy tokens: {same}/{} match the reference's", gen_ids.len());
    }
    Ok(())
}
