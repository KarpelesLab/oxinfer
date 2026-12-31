//! Single-turn text prompts to an operator-started Fermion server.
use super::Args;
use anyhow::{Context, Result, bail, ensure};
use oxinfer::chat::ReasoningEffort;
use oxinfer::neutrino::REPO;
use oxinfer::server::{Api, ApiRequest, ServerOptions};
use serde_json::{Value, json};
use std::num::NonZeroU16;

pub fn run(args: &Args, port: NonZeroU16) -> Result<()> {
    ensure!(
        args.model.to_string_lossy().eq_ignore_ascii_case(REPO),
        "--fermion-port requires --model {REPO}"
    );
    ensure!(
        !args.download_only
            && !args.chat
            && !args.raw
            && !args.embed
            && !args.tools
            && !args.print_prompt
            && args.rerank.is_none()
            && super::mm_request(args).is_empty()
            && args.loras.is_empty(),
        "Fermion takes one text prompt. Use oxinfer serve --fermion-port {port} for multi-turn messages and function calls."
    );
    let prompt = match &args.prompt {
        Some(text) => text.clone(),
        None => std::io::read_to_string(std::io::stdin().lock())?,
    };
    ensure!(!prompt.trim().is_empty(), "Neutrino-2 requires a text prompt");
    let mut messages = Vec::new();
    if !args.no_system
        && let Some(system) = &args.system
    {
        messages.push(json!({"role":"system","content":system}));
    }
    messages.push(json!({"role":"user","content":prompt}));
    let effort = match args.reasoning_effort {
        _ if args.reasoning_none => "none",
        None if !args.think => "none",
        None | Some(ReasoningEffort::Medium) => "medium",
        Some(ReasoningEffort::Low) => "low",
        Some(ReasoningEffort::High) => "high",
        _ => bail!("Neutrino-2 takes --reasoning-effort none, low, medium or high"),
    };
    let mut body = json!({"model":REPO,"messages":messages,"max_tokens":args.max_tokens,"reasoning_effort":effort});
    if let Some(t) = args.temperature_set {
        body["temperature"] = json!(t);
    }
    if let Some(p) = args.top_p_set {
        body["top_p"] = json!(p);
    }
    // In-process only. No listener, model download, cache or key store.
    let mut opts = ServerOptions::from_pairs("listen=127.0.0.1:0;keys_dir=none;learn_dir=none;prompt_cache=none;update_check=0;log=0")?;
    opts.fermion_port = Some(port);
    let api = Api::new(opts)?;
    let reply = api
        .handle(&ApiRequest::post_json("/v1/chat/completions", &body.to_string()))
        .collect();
    let value: Value = serde_json::from_slice(&reply.body)?;
    if reply.status != 200 {
        bail!("{}", value["error"]["message"].as_str().unwrap_or("Fermion chat failed"));
    }
    let message = &value["choices"][0]["message"];
    if let Some(reasoning) = message["reasoning_content"].as_str().filter(|s| !s.is_empty()) {
        eprintln!("{reasoning}");
    }
    println!("{}", message["content"].as_str().context("Neutrino-2 returned no text")?);
    Ok(())
}
