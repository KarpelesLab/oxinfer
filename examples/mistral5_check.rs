//! Compares a Mistral 5 checkpoint run by oxinfer with reference outputs (as written by
//! `tools/ref_mistral5.py`: `ids` (I64), `logits` `[n, vocab]` and `hidden` `[n, dim]` at every
//! prompt position, `gen` (I64, greedy tokens), `decode_logits` `[len(gen), vocab]`, the logits
//! after feeding each of them, and with `--mtp` there `mtp_logits` `[depth, vocab]`):
//!
//! ```text
//! mistral5_check MODEL REF.safetensors [--chunk N] [--quant bf16|q8|q4] [--dump FILE] [--cpu] [--mmap] [--rows K] [--batch K]
//! mistral5_check --write-tiny DIR [--bf16-experts] [--logit-bias] [--decay-min X]
//! mistral5_check --tokenize MODEL FILE
//! mistral5_check --chat MODEL FILE
//! mistral5_check --plan SPEC CACHE
//! mistral5_check --vision MODEL MMPROJ.gguf W H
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
//! the listing and the few small files that decide).

use anyhow::{Context, Result};
use oxinfer::mistral5::{Mistral5Config, Mistral5Model};
use oxinfer::safetensors::{ModelFiles, SafeTensors};
use std::path::Path;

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

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let usage = "usage: mistral5_check MODEL REF.safetensors [--chunk N] [--quant bf16|q8|q4] [--dump FILE] [--cpu] [--mmap]";
    let model = args.next().context(usage)?;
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
    let (mut chunk, mut cpu, mut mmap, mut rows, mut batch) = (None, false, false, 0usize, 0usize);
    let mut quant = oxinfer::model::Quant::Bf16;
    let mut dump: Option<String> = None;
    while let Some(a) = args.next() {
        match a.as_str() {
            "--chunk" => chunk = Some(args.next().context("--chunk N")?.parse::<usize>()?),
            "--quant" => quant = oxinfer::model::Quant::parse(&args.next().context("--quant Q")?).context("--quant bf16|q8|q4")?,
            "--cpu" => cpu = true,
            "--rows" => rows = args.next().context("--rows K")?.parse::<usize>()?,
            "--batch" => batch = args.next().context("--batch K")?.parse::<usize>()?,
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
