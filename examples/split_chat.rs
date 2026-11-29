//! A chat through the engine, measured: for a model on one machine and the same one split
//! across two ([`oxinfer::split`], docs/cluster.md), to compare their speed and their replies.
//!
//! ```text
//! # on the other machine
//! oxinfer split-worker MODEL --listen 10.100.80.2:8092 --key K
//! # here: the split model, then the whole one
//! cargo run --release --example split_chat -- MODEL --save split split=10.100.80.2:8092 split_key=K
//! cargo run --release --example split_chat -- MODEL --save whole
//! cmp split.turn1 whole.turn1
//! ```
//! Options: `--prompt TEXT`, `--follow TEXT` (a second user turn, sent with the first reply as
//! a client returns it), `--think`, `--tools` (the built-in tools; a call is run and its result
//! sent back), `--max-tokens N` (default 128), `--wait` (for a split model: until this side's
//! weights are in memory, before the first turn), `--save PREFIX` (each turn's tokens and the
//! log probabilities of their five most likely tokens, as `PREFIX.turnN`: equal files are equal
//! replies, to the bit), and `key=value` engine options (`device=cpu`, `split=ADDR:PORT`,
//! `stream=on`, ...). Decoding is greedy.
//!
//! The system prompt is a fixed text ([`SYSTEM`]; `--system TEXT` gives another, `--system none`
//! none), not the engine's default one, which says the local date: with that one (`--system
//! dated`) the files of two days are replies to two prompts, and differ from the first token.
//! The run prints the system prompt it used.
//!
//! Over a cluster's links instead of a `split-worker` (with the `server` feature): `--cluster
//! HOST:PORT --cluster-secret-file FILE [--cluster-member NAME]` makes this process a member of
//! the cluster of the server at `HOST:PORT` for the run (its state in a temporary directory),
//! and the member (`NAME`: a host name or the beginning of a node id; default the
//! best-connected one that has the files) runs the last layers inside its server. The process
//! leaves the cluster when it is done.

use anyhow::{Context, Result};
use oxinfer::engine::{Delta, Engine, EngineOptions, Flow, Message, SystemPrompt};
use std::time::Instant;

/// The system prompt of a run, unless `--system` gives another: the engine's default one without
/// its date, so that what `--save` writes can be compared with another day's files.
const SYSTEM: &str = "You are a helpful assistant running locally on the user's computer with oxinfer, an open-source inference engine. You have no internet access.";
/// Added to [`SYSTEM`] with `--tools`, as the engine's default prompt adds it.
const SYSTEM_TOOLS: &str = " Use the provided tools when they help answer accurately; otherwise answer directly.";

/// This process's resident memory in GB (Linux; 0 elsewhere).
fn rss_gb() -> f64 {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            let l = s.lines().find(|l| l.starts_with("VmRSS:"))?;
            l.split_whitespace().nth(1)?.parse::<f64>().ok()
        })
        .map_or(0.0, |kb| kb / 1048576.0)
}

/// Leaves the cluster when the run ends, however it ends.
#[cfg(feature = "server")]
struct Leave(std::sync::Arc<oxinfer::server::Api>);

#[cfg(feature = "server")]
impl Drop for Leave {
    fn drop(&mut self) {
        let _ = self.0.leave_cluster();
    }
}

fn main() -> Result<()> {
    let usage = "usage: split_chat MODEL [--prompt TEXT] [--follow TEXT] [--think] [--tools] [--max-tokens N] [--wait] [--save PREFIX] [--system TEXT|none|dated] [key=value ...]";
    let mut args = std::env::args().skip(1);
    let model = args.next().context(usage)?;
    let mut prompt = "Why is the sky blue? Answer in three sentences.".to_string();
    let (mut follow, mut save, mut system) = (None::<String>, None::<String>, None::<String>);
    let (mut think, mut tools, mut wait, mut max_tokens) = (false, false, false, 128usize);
    let (mut cluster, mut secret_file, mut member) = (None::<String>, None::<String>, None::<String>);
    let mut shared: Vec<(String, String)> = Vec::new();
    let mut opts = EngineOptions::default();
    while let Some(a) = args.next() {
        match a.as_str() {
            "--prompt" => prompt = args.next().context(usage)?,
            "--follow" => follow = Some(args.next().context(usage)?),
            "--save" => save = Some(args.next().context(usage)?),
            "--system" => system = Some(args.next().context(usage)?),
            "--think" => think = true,
            "--tools" => tools = true,
            "--wait" => wait = true,
            "--max-tokens" => max_tokens = args.next().context(usage)?.parse()?,
            "--cluster" => cluster = Some(args.next().context(usage)?),
            "--cluster-secret-file" => secret_file = Some(args.next().context(usage)?),
            "--cluster-member" => member = Some(args.next().context(usage)?),
            kv => {
                let (k, v) = kv.split_once('=').with_context(|| format!("unknown argument {kv}\n{usage}"))?;
                opts.set(k, v)?;
                shared.push((k.to_string(), v.to_string()));
            }
        }
    }
    // A member of the cluster for this run: the split goes over its links.
    #[cfg(feature = "server")]
    let api = match &cluster {
        None => None,
        Some(addr) => {
            let file = secret_file.as_deref().context("--cluster needs --cluster-secret-file FILE")?;
            let mut o = oxinfer::server::ServerOptions::default();
            o.set("listen", "127.0.0.1:0")?;
            o.set("log", "0")?;
            o.set("learn_dir", "none")?;
            o.cluster.dir = Some(std::env::temp_dir().join(format!("oxinfer-split-chat-{}", std::process::id())));
            o.cluster.join = Some(addr.clone());
            o.cluster.secret = Some(format!("@{file}"));
            let api = oxinfer::server::Api::new(o)?;
            let options: Vec<(&str, &str)> = shared.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect();
            // (The members are met, and their links measured, in the first seconds.)
            std::thread::sleep(std::time::Duration::from_secs(5));
            let t = Instant::now();
            let link = loop {
                match api.cluster_split(&model, &options, member.as_deref()) {
                    Ok(l) => break l,
                    Err(e) if t.elapsed().as_secs() > 60 => return Err(e),
                    Err(_) => std::thread::sleep(std::time::Duration::from_millis(500)),
                }
            };
            println!("cluster: split over {link}");
            opts.split = Some(link);
            Some(Leave(api))
        }
    };
    #[cfg(not(feature = "server"))]
    if cluster.is_some() || secret_file.is_some() || member.is_some() {
        anyhow::bail!("--cluster needs the `server` feature");
    }
    let t = Instant::now();
    let mut e = Engine::load(&model, &opts)?;
    let i = e.info().clone();
    println!(
        "load: {:.1} s; {} ({}, {:?}) on {} with {} threads; RSS {:.1} GB",
        t.elapsed().as_secs_f64(),
        i.model_type,
        i.format,
        i.quant,
        i.device,
        i.threads,
        rss_gb()
    );
    if wait {
        while !e.split_ready() {
            std::thread::sleep(std::time::Duration::from_secs(1));
        }
        println!("weights in memory after {:.1} s; RSS {:.1} GB", t.elapsed().as_secs_f64(), rss_gb());
    }
    let c = e.config_mut();
    c.max_tokens = max_tokens;
    c.think = think;
    c.logprobs = Some(5);
    if tools {
        c.tools = oxinfer::tools::builtin_specs();
    }
    c.system = match system.as_deref() {
        None => SystemPrompt::Text(format!("{SYSTEM}{}", if tools { SYSTEM_TOOLS } else { "" })),
        Some("none") => SystemPrompt::None,
        Some("dated") => SystemPrompt::Default,
        Some(text) => SystemPrompt::Text(text.to_string()),
    };
    match &c.system {
        SystemPrompt::Text(text) => println!("system: {text}"),
        SystemPrompt::None => println!("system: none"),
        SystemPrompt::Default => println!(
            "system: the engine's default, with today's date: {}",
            oxinfer::tools::default_system_prompt(tools)
        ),
    }
    let mut convo = vec![Message::user(prompt)];
    let mut n = 0;
    let mut turn = |e: &mut Engine, convo: &[Message]| -> Result<oxinfer::engine::Reply> {
        n += 1;
        let t = Instant::now();
        let mut first = None;
        let r = e.chat(convo, &mut |_: &Delta| {
            first.get_or_insert_with(|| t.elapsed().as_secs_f64());
            Flow::Continue
        })?;
        let (wall, s) = (t.elapsed().as_secs_f64(), &r.stats);
        println!(
            "turn {n}: {} prompt tokens ({} cached), prefill {:.2} s = {:.2} tok/s, first token after {:.2} s, {} reply tokens in {:.2} s = {:.2} tok/s, wall {:.2} s, {:?}; RSS {:.1} GB",
            s.prompt_tokens + s.cached_tokens,
            s.cached_tokens,
            s.prefill_secs,
            s.prefill_tok_s(),
            first.unwrap_or(wall),
            s.generated_tokens,
            s.decode_secs,
            s.decode_tok_s(),
            wall,
            r.finish,
            rss_gb()
        );
        if !r.thinking.is_empty() {
            println!("thinking: {}", r.thinking.trim());
        }
        println!("reply: {}", r.text.trim());
        for call in &r.tool_calls {
            println!("call: {}({})", call.name, serde_json::Value::Object(call.arguments.clone()));
        }
        if let Some(p) = &save {
            let mut out = String::new();
            for (tok, lp) in r.tokens.iter().zip(&r.logprobs) {
                out.push_str(&format!("{tok} {:08x}", lp.logprob.to_bits()));
                for (t, l) in &lp.top {
                    out.push_str(&format!(" {t}:{:08x}", l.to_bits()));
                }
                out.push('\n');
            }
            std::fs::write(format!("{p}.turn{n}"), out)?;
        }
        Ok(r)
    };
    let mut r = turn(&mut e, &convo)?;
    // A tool call: its result goes back, and the model answers.
    if !r.tool_calls.is_empty() {
        convo.push(Message::assistant(r.text.clone()).with_tool_calls(r.tool_calls.clone()));
        for call in &r.tool_calls {
            let out = oxinfer::tools::run_builtin(call);
            println!("result: {out}");
            convo.push(Message::tool(call.name.clone(), out));
        }
        r = turn(&mut e, &convo)?;
    }
    if let Some(f) = follow {
        convo.push(Message::assistant(r.text.clone()));
        convo.push(Message::user(f));
        turn(&mut e, &convo)?;
    }
    drop(e);
    #[cfg(feature = "server")]
    drop(api);
    Ok(())
}
