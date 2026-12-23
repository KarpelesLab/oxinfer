//! A reply does not depend on how many threads computed it: every language-model family, on
//! its tiny checkpoint on the CPU, in each format its weights load in (bf16, `q8`, `q4`),
//! with pools of 1 to 33 threads. For each: the next-token logits after a prompt past 512
//! positions (whole chunks, then a short last pass), and a greedy reply of a few tokens with
//! its log-probabilities, compared bit for bit with the one-thread run's.
//!
//! Past 512 positions is where Inkling-2's attention of a few queries read a query's keys
//! in as many slices as kept the pool's threads busy and summed the slices' partial
//! softmaxes (`inkling::attend_grouped`): until December 2026 the last bits of a step, and
//! with them now and then a reply's token, went by the thread count, so that the same
//! request gave another reply on another machine or under another `--threads`.
//!
//! `OXINFER_TEST_FAMILY=name` or `name:format` runs one; `OXINFER_TEST_TIMING=1` prints
//! what each thread count took.
//!
//! Its own test binary: it installs the process-wide thread pool again and again (the
//! library's own tests share one process, where other tests change the pool meanwhile).

mod isolate;

use oxinfer::engine::{Delta, Engine, EngineOptions};
use oxinfer::generate::Flow;
use serde_json::json;
use std::path::Path;

/// The pools compared: one thread, a few (two and four are those of a CI runner and of a
/// small machine), more than a query's key/value heads, more than
/// this test's tasks of any region.
const THREADS: [usize; 8] = [1, 2, 3, 4, 5, 8, 16, 33];

fn quiet(_: &Delta) -> Flow {
    Flow::Continue
}

/// What a run gives: the bits of the next-token logits after each prompt, then a greedy
/// reply's tokens with the bits of their log-probabilities.
type Bits = (Vec<Vec<u32>>, Vec<(u32, Vec<(u32, u32)>)>);

fn run(dir: &Path, quant: &str, threads: usize, prompts: &[Vec<u32>]) -> (Bits, f64) {
    let mut o = EngineOptions::default();
    o.set("device", "cpu").unwrap();
    o.set("threads", &threads.to_string()).unwrap();
    o.set("lookup", "0").unwrap();
    o.set("quant", quant).unwrap();
    o.set("mtp", "0").unwrap();
    o.set("draft", "none").unwrap();
    o.prompt_cache = None;
    let mut e = Engine::load(dir.to_str().unwrap(), &o).unwrap_or_else(|e| panic!("{}: {e:#}", dir.display()));
    assert_eq!(oxinfer::pool::threads(), threads, "the pool is not the one asked for");
    e.config_mut().max_tokens = 6;
    e.config_mut().logprobs = Some(16);
    let t = std::time::Instant::now();
    let logits: Vec<Vec<u32>> = prompts
        .iter()
        .map(|p| {
            e.next_logits_ids(std::slice::from_ref(p))
                .unwrap_or_else(|e| panic!("{}: {e:#}", dir.display()))[0]
                .iter()
                .map(|v| v.to_bits())
                .collect()
        })
        .collect();
    let r = e
        .complete_ids(&prompts[0], &mut quiet)
        .unwrap_or_else(|e| panic!("{}: {e:#}", dir.display()));
    let took = t.elapsed().as_secs_f64();
    let steps = r
        .tokens
        .iter()
        .enumerate()
        .map(|(i, &t)| {
            (
                t,
                r.logprobs
                    .get(i)
                    .map(|l| l.top.iter().map(|&(k, p)| (k, p.to_bits())).collect())
                    .unwrap_or_default(),
            )
        })
        .collect();
    ((logits, steps), took)
}

/// The family at `dir` in the format `quant` under every pool of [`THREADS`]: what differs
/// from the one-thread run, said.
fn family(name: &str, dir: &Path, quant: &str, failures: &mut Vec<String>) {
    let below = {
        let mut o = EngineOptions::default();
        o.set("device", "cpu").unwrap();
        o.prompt_cache = None;
        Engine::load(dir.to_str().unwrap(), &o)
            .unwrap_or_else(|e| panic!("{}: {e:#}", dir.display()))
            .info()
            .vocab_size
            .min(200) as u32
    };
    let ids = |n: usize, seed: u32| -> Vec<u32> { (0..n as u32).map(|i| 3 + (i * 37 + seed * 11 + 9) % (below - 3)).collect() };
    // 530 tokens: two chunks of 256 and a last pass of 18 queries past 512 positions; 700:
    // a last chunk of 188; then the reply's one-token steps from position 530 on.
    let prompts = [ids(530, 1), ids(700, 2)];
    let mut first: Option<Bits> = None;
    let mut took = Vec::new();
    for threads in THREADS {
        let (got, t) = run(dir, quant, threads, &prompts);
        took.push(format!("{threads}: {t:.2} s"));
        match &first {
            None => first = Some(got),
            Some(want) => {
                for (i, (g, w)) in got.0.iter().zip(&want.0).enumerate() {
                    if g != w {
                        let n = g.iter().zip(w).filter(|(a, b)| a != b).count();
                        failures.push(format!(
                            "{name} {quant}: {threads} threads: the logits after the prompt of {} tokens differ from one thread's ({n} of {})",
                            prompts[i].len(),
                            g.len()
                        ));
                    }
                }
                if got.1 != want.1 {
                    let toks = |s: &[(u32, Vec<(u32, u32)>)]| s.iter().map(|x| x.0).collect::<Vec<_>>();
                    failures.push(format!(
                        "{name} {quant}: {threads} threads: the reply or its log-probabilities differ from one thread's (tokens {:?} against {:?})",
                        toks(&got.1),
                        toks(&want.1)
                    ));
                }
            }
        }
    }
    if std::env::var_os("OXINFER_TEST_TIMING").is_some() {
        eprintln!("[{name} {quant}: {}]", took.join(", "));
    }
}

#[test]
fn a_reply_does_not_depend_on_the_thread_count() {
    let base = oxinfer::testdir::path("thread-count-bits");
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();
    let only = std::env::var("OXINFER_TEST_FAMILY").ok();
    let (only, format) = match only.as_deref().map(|o| o.split_once(':').unwrap_or((o, ""))) {
        Some((name, format)) => (Some(name), Some(format).filter(|f| !f.is_empty())),
        None => (None, None),
    };
    let wanted = |name: &str| only.is_none_or(|o| o == name);
    let mut failures = Vec::new();
    let mut ran = 0;
    let mut go = |name: &str, dir: &Path, quants: &[&str]| {
        for q in quants.iter().filter(|q| format.is_none_or(|f| f == **q)) {
            family(name, dir, q, &mut failures);
            ran += 1;
        }
    };
    let all = ["bf16", "q8", "q4"];
    use oxinfer::{cellgemma, deepseek4, glimmer, glm5, inkling, kimi, longcat, minicpm, mistral4, mistral5, nemotron, qwen, raon, ripple};

    // Inkling-2: the family the defect was in. Its own tiny shapes and the wide ones (heads
    // of 128 channels, bf16 matrices).
    if wanted("inkling") {
        let dir = base.join("inkling");
        inkling::tiny::write_tiny(&dir, 5).unwrap();
        go("inkling", &dir, &all);
    }
    if wanted("inkling-wide") {
        let dir = base.join("inkling-wide");
        inkling::tiny::write_tiny_metal_wide(&dir, 6).unwrap();
        go("inkling-wide", &dir, &all);
    }
    if wanted("qwen35") {
        let dir = base.join("qwen35");
        qwen::tiny::write(&dir, false, false).unwrap();
        go("qwen35", &dir, &all);
    }
    if wanted("qwen35moe") {
        let dir = base.join("qwen35moe");
        qwen::tiny::write(&dir, true, false).unwrap();
        go("qwen35moe", &dir, &all);
    }
    if wanted("qwen4") {
        let dir = base.join("qwen4");
        qwen::tiny::write_qwen4(&dir, false).unwrap();
        go("qwen4", &dir, &all);
    }
    if wanted("qwen3") {
        let dir = base.join("qwen3");
        qwen::tiny::write_dense_device(&dir, false).unwrap();
        go("qwen3", &dir, &all);
    }
    if wanted("llama") {
        let dir = base.join("llama");
        qwen::tiny::write_dense_device(&dir, true).unwrap();
        go("llama", &dir, &all);
    }
    if wanted("gemma") {
        let dir = base.join("gemma");
        cellgemma::tiny::write_tiny_sharp(&dir, 3).unwrap();
        go("gemma", &dir, &all);
    }
    // Muse Glimmer (the Gemma engine with gated attention, a window of six keys and two
    // query heads a KV head): its bf16 release in every format, the INT4 release's packed
    // codes, the NVFP4 release (quantized MLP inputs) and bf16 weights with its quantizers.
    if wanted("glimmer") {
        let dir = base.join("glimmer");
        glimmer::tiny::write_engine_model(&dir).unwrap();
        go("glimmer", &dir, &all);
    }
    if wanted("glimmer-int4") {
        let dir = base.join("glimmer-int4");
        let config = glimmer::tiny::tiny_config(glimmer::tiny::TINY_VOCAB, json!({}));
        glimmer::tiny::write_tiny_int4(&dir, &config, 32, 32).unwrap();
        go("glimmer-int4", &dir, &["bf16"]);
    }
    if wanted("glimmer-nvfp4") {
        let dir = base.join("glimmer-nvfp4");
        let config = glimmer::tiny::tiny_config(glimmer::tiny::TINY_VOCAB, json!({}));
        glimmer::tiny::write_tiny_nvfp4(&dir, &config).unwrap();
        go("glimmer-nvfp4", &dir, &["bf16"]);
    }
    if wanted("glimmer-act") {
        let dir = base.join("glimmer-act");
        let config = glimmer::tiny::tiny_config(glimmer::tiny::TINY_VOCAB, json!({}));
        glimmer::tiny::write_tiny_act(&dir, &config).unwrap();
        go("glimmer-act", &dir, &all);
    }
    if wanted("minicpm") {
        let dir = base.join("minicpm");
        minicpm::tiny::write(&dir).unwrap();
        go("minicpm", &dir, &all);
    }
    if wanted("nemotron") {
        let dir = base.join("nemotron");
        std::fs::create_dir_all(&dir).unwrap();
        nemotron::tiny::write_engine_model(&dir, json!({}));
        go("nemotron", &dir, &all);
    }
    if wanted("mistral5") {
        let dir = base.join("mistral5");
        // (The quantized formats' widths, as `tests/cuda_products_check.rs`: multiples of 32.)
        let mut p = mistral5::tiny::tiny_params(
            mistral5::tiny::TINY_VOCAB,
            json!({"dim": 64, "head_dim": 16, "hidden_dim": 128, "max_position_embeddings": 4096}),
        );
        p["moe"]["expert_hidden_dim"] = json!(128);
        p["moe"]["expert_latent_dim"] = json!(64);
        p["gdp"]["qk_head_dim"] = json!(32);
        p["gdp"]["v_head_dim"] = json!(32);
        mistral5::tiny::write_tiny(&dir, &p).unwrap();
        go("mistral5", &dir, &["bf16"]);
    }
    if wanted("mistral4") {
        let dir = base.join("mistral4");
        mistral4::tiny::write_tiny(
            &dir,
            json!({"hidden_size": 64, "intermediate_size": 128, "moe_intermediate_size": 64, "kv_lora_rank": 32, "v_head_dim": 32}),
        )
        .unwrap();
        go("mistral4", &dir, &all);
    }
    for flash in [true, false] {
        let name = if flash { "glm5-flash" } else { "glm5" };
        if wanted(name) {
            let dir = base.join(name);
            glm5::tiny::write_engine_model_with(
                &dir,
                flash,
                json!({"hidden_size": 64, "intermediate_size": 128, "moe_intermediate_size": 64, "q_lora_rank": 64, "kv_lora_rank": 32}),
            );
            go(name, &dir, &all);
        }
    }
    // GLM-5.4: the loop (two cycles), its damp gates, the second cycle's two banks.
    if wanted("glm54") {
        let dir = base.join("glm54");
        glm5::tiny::write_engine_loop_model_with(
            &dir,
            json!({"hidden_size": 64, "intermediate_size": 128, "moe_intermediate_size": 64, "q_lora_rank": 64, "kv_lora_rank": 32}),
        );
        go("glm54", &dir, &all);
    }
    if wanted("longcat") {
        let dir = base.join("longcat");
        longcat::tiny::write_engine_model_with(
            &dir,
            json!({"hidden_size": 64, "ffn_hidden_size": 128, "expert_ffn_hidden_size": 64, "q_lora_rank": 64, "kv_lora_rank": 32}),
        );
        go("longcat", &dir, &all);
    }
    if wanted("kimi") {
        let dir = base.join("kimi");
        kimi::tiny::write_engine_model_with(
            &dir,
            json!({"hidden_size": 64, "intermediate_size": 128, "moe_intermediate_size": 64, "routed_expert_hidden_size": 64, "q_lora_rank": 64, "kv_lora_rank": 32}),
        );
        go("kimi", &dir, &all);
    }
    if wanted("ripple") {
        let dir = base.join("ripple");
        ripple::tiny::write_engine_model_with(
            &dir,
            json!({"hidden_size": 64, "intermediate_size": 128, "num_attention_heads": 8, "num_key_value_heads": 4, "head_dim": 16}),
        );
        go("ripple", &dir, &all);
    }
    if wanted("raon") {
        let dir = base.join("raon");
        raon::tiny::write_engine_model_with(
            &dir,
            json!({"hidden_size": 64, "intermediate_size": 128, "q_lora_rank": 64, "kv_lora_rank": 32}),
        );
        go("raon", &dir, &all);
    }
    for v41 in [false, true] {
        let name = if v41 { "deepseek-v41" } else { "deepseek-v4" };
        if wanted(name) {
            let dir = base.join(name);
            deepseek4::tiny::write_chat(
                &dir,
                v41,
                json!({"hidden_size": 64, "moe_intermediate_size": 64, "q_lora_rank": 64}),
            )
            .unwrap();
            go(name, &dir, &all);
        }
    }
    // (The pool the next test binary's process would find is its own: nothing to restore.)
    std::fs::remove_dir_all(&base).ok();
    assert!(ran > 0, "no family ran");
    assert!(
        failures.is_empty(),
        "{} of {ran} family and format runs depend on the thread count:\n{}",
        failures.len(),
        failures.join("\n")
    );
    eprintln!("[{ran} family and format runs: the same bits with {THREADS:?} threads]");
}
