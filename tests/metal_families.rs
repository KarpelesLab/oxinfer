//! Every family that decodes on Metal, on its tiny checkpoint, on a device that computes
//! something else and on one that fails its command buffers (`oxinfer::devcheck::probe`):
//!
//! - the load's self-check runs the device's kernels of a reply's passes (the prompt pass,
//!   one-token steps with the device's output projection, chained passes and batched rows
//!   where the family has them: counted, `oxinfer::gpu::metal_passes`);
//! - a fault in one kind of pass alone shows in that kind's rows of the comparison, and with
//!   every pass wrong (`oxinfer::gpu::inject_wrong`, `OXINFER_METAL_WRONG=1`: one switch for
//!   every path that reads a pass back) the load takes the device out of use, says so and
//!   computes on the CPU, bit for bit;
//! - a request whose command buffer comes back in error (`inject_failures`,
//!   `OXINFER_METAL_FAIL_AT`), at any buffer of it (the prompt pass, a step, a chained pass,
//!   batched rows, a draft's verification, the picture's encoder), ends with the clean run's
//!   reply or with the error "gpu: a pass failed on the device part of the way": never with
//!   a reply computed from what the failed pass left. For Inkling-2, Qwen3.5 / 3.8 and
//!   Nemotron-H, whose failed passes run again on the device, the reply is the clean run's
//!   bit for bit or the error, on any prompt and also for a second turn in the conversation
//!   the session holds;
//! - Qwen3.5 / 3.8 and Nemotron-H give the same bits with their recurrent states written
//!   beside the old ones (the default) and in place (`OXINFER_METAL_STATES_ASIDE=0`).
//!
//! Nemotron-H and the LookAtMyQuant packs, whose tiny checkpoints are the library's tests',
//! have theirs there (`OXINFER_METAL_FAMILY_TEST=1 cargo test --lib metal_family`).
//!
//! `OXINFER_METAL_FAMILY=<name>` runs one family. Its own test binary: it installs the
//! process-wide GPU backend and takes it out of use.

#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

mod isolate;

use oxinfer::batch::BatchOptions;
use oxinfer::devcheck::probe::{self, Steps};
use oxinfer::engine::{Attachments, Engine, EngineOptions, EnginePool, Message};
use std::path::{Path, PathBuf};

/// A family's tiny model: its name, the keys it loads with, what its load's check must have
/// run on the device beside the prompt and the steps, and whether it takes pictures.
struct Family {
    name: &'static str,
    dir: PathBuf,
    keys: Vec<(&'static str, String)>,
    /// Kinds of passes (`chain`, `rows`) whose rows the comparison must have and catch.
    kinds: &'static [&'static str],
    /// Kinds of passes (`step`, `chain`, `rows`) that are the host's on this device: the
    /// family has no decode plan here, and its prompt pass alone sends products to the
    /// device. No fault of the device's kernels of these kinds may show in their rows, and
    /// the load's check must have run none of them on the device.
    host: &'static [&'static str],
    picture: bool,
}

fn toks(n: usize, seed: u32, below: u32) -> Vec<u32> {
    (0..n as u32).map(|i| (i * 37 + seed * 11 + 5) % below).collect()
}

/// A 24-bit BMP of `w` by `h` pixels.
fn bmp(path: &Path, w: usize, h: usize, shade: u8) {
    let row = (w * 3).next_multiple_of(4);
    let mut b = Vec::with_capacity(54 + row * h);
    b.extend(b"BM");
    b.extend(((54 + row * h) as u32).to_le_bytes());
    b.extend([0u8; 4]);
    b.extend(54u32.to_le_bytes());
    b.extend(40u32.to_le_bytes());
    b.extend((w as i32).to_le_bytes());
    b.extend((h as i32).to_le_bytes());
    b.extend(1u16.to_le_bytes());
    b.extend(24u16.to_le_bytes());
    b.extend([0u8; 24]);
    for y in 0..h {
        for x in 0..row {
            b.push(if x < w * 3 { shade.wrapping_add((x * 5 + y * 11) as u8) } else { 0 });
        }
    }
    std::fs::write(path, b).unwrap();
}

fn families(base: &Path) -> Vec<Family> {
    use oxinfer::{cellgemma, deepseek4, inkling, mistral4, qwen};
    let dir = |n: &str| base.join(n);
    let mut out = Vec::new();
    let mut add = |name: &'static str, keys: &[(&'static str, String)], kinds: &'static [&'static str], picture: bool| {
        out.push(Family {
            name,
            dir: dir(name.split('+').next().unwrap()),
            keys: keys.to_vec(),
            kinds,
            // DeepSeek V4.1's decode plan reaches its experts through their addresses, which
            // takes the queue's residency sets (macOS 15; none on the paravirtual GPU of
            // CI's macOS virtual machines, none with `OXINFER_METAL_RESIDENCY=0`): without
            // them `Plan::build` declines and the model decodes on the host.
            host: if name.starts_with("deepseek41") && !oxinfer::gpu::metal_residency() {
                &["step", "chain", "rows"]
            } else {
                &[]
            },
            picture,
        });
    };
    let no_draft = [("mtp", "0".to_string()), ("draft", "none".to_string())];
    qwen::tiny::write(&dir("qwen35"), false, true).unwrap();
    add("qwen35", &no_draft, &["chain", "rows"], false);
    add(
        "qwen35+mtp",
        &[("mtp", "1".into()), ("mtp_fixed", "1".into()), ("draft", "none".into())],
        &[],
        false,
    );
    let draft = dir("qwen35-draft");
    qwen::tiny::write_draft_device(&draft, 7).unwrap();
    add(
        "qwen35+dspark",
        &[
            ("mtp", "0".into()),
            ("draft", draft.to_str().unwrap().into()),
            ("draft_fixed", "1".into()),
            // (DSpark verifies with the fast kernels by default on Metal, whose rounding
            // goes by the round's length and by the GPU: the tiny model's clean reply was
            // 1.03 from the CPU's on the CI runner's GPU. The exact ones are the CPU's.)
            ("fast_verify", "0".into()),
        ],
        &[],
        false,
    );
    qwen::tiny::write(&dir("qwen35moe"), true, false).unwrap();
    add("qwen35moe", &no_draft, &["rows"], false);
    qwen::tiny::write_qwen4(&dir("qwen4"), false).unwrap();
    add("qwen4", &no_draft, &["rows"], false);
    qwen::tiny::write_dense_device(&dir("qwen3"), false).unwrap();
    add("qwen3", &[], &["chain", "rows"], false);
    qwen::tiny::write_qwen3_moe(&dir("qwen3moe")).unwrap();
    add("qwen3moe", &[], &["chain", "rows"], false);
    qwen::tiny::write_dense_device(&dir("llama"), true).unwrap();
    add("llama", &[], &["chain", "rows"], false);
    cellgemma::tiny::write_tiny_sharp(&dir("gemma"), 3).unwrap();
    add("gemma", &[], &["chain", "rows"], false);
    inkling::tiny::write_tiny_metal_wide(&dir("inkling"), 6).unwrap();
    add("inkling", &no_draft, &["chain", "rows"], false);
    inkling::tiny::write_tiny_metal(&dir("inkling-mtp"), 4).unwrap();
    inkling::tiny::write_tiny_mtp_metal(&dir("inkling-mtp"), 9, &[0, 2]).unwrap();
    add("inkling-mtp+mtp", &[("mtp", "1".into()), ("mtp_fixed", "1".into())], &[], false);
    inkling::tiny::write_tiny_vision(&dir("inkling-vision"), 5).unwrap();
    add("inkling-vision", &[], &[], true);
    // (DeepSeek V4.1 at the sizes its decode kernels are built for.)
    let over = serde_json::json!({
        "hidden_size": 256, "num_attention_heads": 8, "head_dim": 512, "qk_rope_head_dim": 64,
        "q_lora_rank": 64, "o_lora_rank": 64, "n_routed_experts": 8,
        "moe_intermediate_size": 64, "index_n_heads": 32, "index_head_dim": 128,
        "engram_head_dim": 16, "sliding_window": 4,
    });
    let cfg = deepseek4::tiny::write_chat(&dir("deepseek41"), true, over.clone()).unwrap();
    add("deepseek41", &[("draft", "none".into())], &["rows"], false);
    let draft = base.join("Tiny-DSpark.gguf");
    deepseek4::tiny::write_draft(&draft, &cfg, 3, 5).unwrap();
    add(
        "deepseek41+dspark",
        &[
            ("draft", draft.to_str().unwrap().into()),
            ("draft_fixed", "1".into()),
            ("fast_verify", "0".into()),
        ],
        &[],
        false,
    );
    deepseek4::tiny::write_chat_vision(&dir("deepseek41-vision"), over).unwrap();
    add("deepseek41-vision", &[("draft", "none".into())], &[], true);
    // (Nemotron-H at the sizes the device's kernels take, in bf16 as the release.)
    oxinfer::nemotron::tiny::write_engine_model(
        &dir("nemotron"),
        serde_json::json!({
            "torch_dtype": "bfloat16",
            "hidden_size": 128, "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 64,
            "mamba_num_heads": 4, "mamba_head_dim": 64, "n_groups": 2, "ssm_state_size": 64,
            "intermediate_size": 128, "moe_intermediate_size": 64, "moe_shared_expert_intermediate_size": 64,
        }),
    );
    add("nemotron", &[], &["rows"], false);
    mistral4::tiny::write_tiny(&dir("mistral"), serde_json::json!({})).unwrap();
    add("mistral", &[], &[], false);
    // Muse Glimmer (the Gemma engine's layers with its gate and norms), in bf16 and in the
    // NVFP4 release's layout (its matrices on the NVFP4 matvec kernels, the quantizer of the
    // MLPs' inputs in its plans; the check's prompt as rows of its decode plan). Passes on an
    // M3 Ultra; asked for (`OXINFER_METAL_GLIMMER_TEST=1`, as `tests/metal_glimmer.rs`).
    if std::env::var("OXINFER_METAL_GLIMMER_TEST").is_ok_and(|v| v == "1") {
        use oxinfer::glimmer::tiny;
        let config = tiny::tiny_config(tiny::TINY_VOCAB, serde_json::json!({}));
        tiny::write_tiny(&dir("glimmer"), &config).unwrap();
        add("glimmer", &[("draft", "none".into())], &["chain", "rows"], false);
        tiny::write_tiny_nvfp4(&dir("glimmer-nvfp4"), &config).unwrap();
        add("glimmer-nvfp4", &[("draft", "none".into())], &["chain", "rows"], false);
    }
    out
}

fn load(f: &Family) -> Engine {
    load_with(f, &[])
}

fn load_with(f: &Family, more: &[(&str, &str)]) -> Engine {
    let mut o = EngineOptions::default();
    o.set("device", "auto").unwrap();
    o.set("lookup", "0").unwrap();
    for (k, v) in &f.keys {
        o.set(k, v).unwrap();
    }
    for (k, v) in more {
        o.set(k, v).unwrap();
    }
    o.prompt_cache = None;
    let mut e = Engine::load(f.dir.to_str().unwrap(), &o).unwrap_or_else(|e| panic!("{}: {e:#}", f.name));
    e.config_mut().max_tokens = 12;
    e.config_mut().logprobs = Some(4);
    e
}

fn question(i: usize) -> Vec<Message> {
    vec![
        Message::system("You answer briefly. ".repeat(2)),
        Message::user(format!("Conversation {i}: name a famous library, and say why it is famous.")),
    ]
}

/// The conversations decoded together in the rows' runs.
const ROWS: usize = 3;
/// Set for the process that only prints the clean replies' bits.
const BITS_ONLY: &str = "OXINFER_METAL_FAMILIES_BITS";

/// `ROWS` conversations decoded together, one after the other in the result (each closed by a
/// step without a token); the first failure is the run's.
fn rows_of(pool: &EnginePool, prompt: &(dyn Fn(usize) -> Vec<u32> + Sync)) -> anyhow::Result<Steps> {
    let every = std::time::Duration::from_millis(20);
    // (`OXINFER_METAL_FAMILIES_ALONE=1`: one after the other instead, to compare the two by
    // their `[bits ...]` lines.)
    if std::env::var_os("OXINFER_METAL_FAMILIES_ALONE").is_some() {
        let mut all = Vec::new();
        for i in 0..ROWS {
            let mut g = pool.acquire(&question(i), every, &mut || true).unwrap();
            g.reset();
            all.extend(probe::steps(&g.complete_ids(&prompt(i), &mut probe::quiet)?));
            all.push((u32::MAX, Vec::new()));
        }
        return Ok(all);
    }
    let start = std::sync::Barrier::new(ROWS);
    let got: Vec<std::thread::Result<anyhow::Result<Steps>>> = std::thread::scope(|s| {
        let hs: Vec<_> = (0..ROWS)
            .map(|i| {
                let start = &start;
                s.spawn(move || {
                    start.wait();
                    let mut g = pool.acquire(&question(i), every, &mut || true).unwrap();
                    g.reset();
                    Ok(probe::steps(&g.complete_ids(&prompt(i), &mut probe::quiet)?))
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join()).collect()
    });
    let mut all = Vec::new();
    for g in got {
        match g {
            Ok(r) => all.extend(r?),
            Err(p) => std::panic::resume_unwind(p),
        }
        all.push((u32::MAX, Vec::new()));
    }
    Ok(all)
}

/// A device that computes something else: caught by the load's check in every kind of pass
/// the family has, and out of use the family computes what a load on the CPU computes.
/// False when the device ran none of the load's passes.
fn wrong(f: &Family, below: u32) -> bool {
    let name = f.name;
    let Some(w) = probe::wrong_device(name, &|| load(f), &toks(48, 9, below), f.host) else {
        return false;
    };
    for k in f.kinds {
        // (Rows of them where the device runs them; none where they are the host's, which
        // would be the CPU's against the CPU's.)
        assert!(
            w.kinds.iter().any(|x| x.0 == *k && x.1 != (f.host.contains(k) && *k == "rows")),
            "{name}: the comparison's rows of the {k} passes are not where this device has them: {w:?}"
        );
        // (On the device, or on the host where the family has no plan here: none there.)
        assert!(
            w.load.iter().any(|x| x.0 == *k && (x.1 > 0) != f.host.contains(k)),
            "{name}: the load's check ran the {k} passes elsewhere than this device has them: {w:?}"
        );
    }
    for (k, has, caught, far) in &w.kinds {
        if f.host.contains(k) {
            // The host's passes: no fault of the device's kernels of that kind reaches them
            // (the distance is the sound device's), and the rows, which follow no prompt
            // pass and are the CPU's bit for bit, are not in the comparison (the steps
            // follow the prompt pass, whose products are the device's: within rounding).
            assert!(
                !caught && *far == 0.0 && (*k != "rows" || !has),
                "{name}: the {k} passes are the host's on this device, and a fault of the device shows in them: {w:?}"
            );
        } else {
            assert!(!has || *caught, "{name}: a fault in the {k} passes alone is not caught: {w:?}");
        }
    }
    // The sound device's rows of the check, logit by logit: within rounding of the CPU's
    // (at most 0.007 on an M3 Ultra over these families), which the check's own tolerance
    // (0.25 nats) does not say on a tiny model's nearly flat distributions: Qwen3.5's delta
    // rule on more threads a threadgroup than a device takes gave logits 0.85 to 1.3 from
    // the CPU's at 0.04 to 0.07 nats. (Not Inkling-2, whose logits are up to 3 from the
    // CPU's on tokens of no weight.)
    if !name.starts_with("inkling") {
        let far = w.sound.iter().fold(0f64, |m, x| m.max(x.1));
        assert!(
            far < 0.05,
            "{name}: the sound device's logits are {far} from the CPU's in the load's check: {w:?}"
        );
    }
    if !f.host.is_empty() {
        eprintln!(
            "[{name}: no decode plan on this device: its prompt pass sends products to it, its {:?} passes are the host's]",
            f.host
        );
    }
    assert!(w.kinds[0].1 && w.kinds[1].1, "{name}: {w:?}");

    // (Out of use, every family computes what a load on the CPU computes, bit for bit:
    // Inkling-2's new sessions take float32 caches then, as that load's.)
    assert!(w.exact, "{name}: out of use, its logits are not a CPU load's bit for bit");
    true
}

#[test]
fn every_family_on_a_wrong_device_and_on_one_that_fails() {
    // Muse Glimmer's NVFP4 layout: a tiny random model is held to the CPU on float32
    // products alone (on the device's prompt plan, the default, its logits are 1.7 away: the
    // quantizers of its MLPs' inputs are not continuous; the released weights are another
    // matter, `docs/muse-glimmer.md`). SAFETY: the only test of this binary, nothing else
    // runs yet.
    unsafe { std::env::set_var("OXINFER_METAL_NVFP4_PRODUCTS", "float32") };
    let plat = oxinfer::platform::detect();
    let Ok(Some(_)) = oxinfer::gpu::init(&plat, oxinfer::platform::DevicePref::Auto) else {
        eprintln!("[no GPU backend: skipped]");
        return;
    };
    if oxinfer::gpu::host_kv_fmt() == oxinfer::inkling::KvCache::F16 && oxinfer::gpu::metal_half_gemms_without_units() {
        // (Half copies on a GPU without matrix units, `OXINFER_GPU_KV_ANY=1`: no prefill plan
        // attends over them there, and the families' prompts, the host's, have the CPU's bits.)
        eprintln!("[half KV copies without matrix units: no prefill plans: skipped]");
        return;
    }
    let base = oxinfer::testdir::path("metal-families");
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();
    let only = std::env::var("OXINFER_METAL_FAMILY").ok();
    let inexact: std::cell::RefCell<Vec<String>> = Default::default();
    // The clean replies' bits, per family with recurrent states, and whether this process
    // is the one that only prints them (see the end of the test).
    let bits_only = std::env::var_os(BITS_ONLY).is_some();
    let mut bits: Vec<String> = Vec::new();
    let hash = |s: &Steps| -> u64 {
        s.iter().fold(0xcbf29ce484222325u64, |h, (t, lps)| {
            let h = (h ^ *t as u64).wrapping_mul(0x100000001b3);
            lps.iter().fold(h, |h, (t, lp)| {
                (h ^ ((*t as u64) << 32 | lp.to_bits() as u64)).wrapping_mul(0x100000001b3)
            })
        })
    };
    let pic = base.join("pic.bmp");
    bmp(&pic, 32, 24, 60);
    for f in families(&base) {
        if only.as_deref().is_some_and(|o| o != f.name) {
            continue;
        }
        let name = f.name;
        let below = load(&f).info().vocab_size.min(200) as u32;
        let recurrent = matches!(name, "qwen35" | "qwen35moe" | "nemotron");
        if bits_only && !recurrent {
            continue;
        }
        if !bits_only && !wrong(&f, below) {
            continue;
        }
        // A device that fails command buffers: one conversation (a prompt of 70 tokens, 12
        // tokens of reply; then of 40), then three decoded together (batched rows). Any
        // prompts: none is chosen for how the tiny model reads it.
        let prompts: std::sync::Mutex<Vec<Vec<u32>>> = std::sync::Mutex::new((0..3).map(|i| toks(70, 20 + i, below)).collect());
        let prompt = |i: usize| prompts.lock().unwrap()[i].clone();
        // The families whose failed pass runs again on the device and is then the pass that
        // did not fail, or ends the request: every run is the clean run bit for bit or the
        // named error, and nothing is compared with the CPU (Inkling-2's prompt kernels
        // round activations to half precision, and its tiny random router then sends a token
        // in some hundreds to another expert than the CPU does: `tests/inkling_prompt_metal.rs`).
        // (Not with a DSpark draft, whose rounds are verified on the fast kernels on Metal:
        // a round without its draft then rounds otherwise.)
        let exact = name.starts_with("inkling") || matches!(name, "qwen35" | "qwen35+mtp" | "qwen35moe" | "nemotron");
        // How far a reply's log-probabilities are from the CPU's of the same tokens (the
        // conversations of a run, each closed by a step without a token), whose sessions keep
        // the device's cache precision (`gpu::on_cpu_alike`).
        let cpu = std::cell::RefCell::new(oxinfer::gpu::on_cpu_alike(|| load(&f)));
        let valid = |s: &Steps| -> f32 {
            let mut far = 0f32;
            for (i, reply) in s.split(|x| x.0 == u32::MAX).filter(|r| !r.is_empty()).enumerate() {
                let seqs: Vec<Vec<u32>> = (0..reply.len())
                    .map(|k| prompt(i).into_iter().chain(reply[..k].iter().map(|x| x.0)).collect())
                    .collect();
                let rows = oxinfer::gpu::on_cpu_alike(|| cpu.borrow_mut().next_logits_any_ids(&seqs).unwrap());
                for (step, row) in reply.iter().zip(&rows) {
                    if step.1.first().is_none_or(|top| top.0 != step.0) {
                        return f32::INFINITY;
                    }
                    let m = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let lse = m + row.iter().map(|v| (v - m).exp()).sum::<f32>().ln();
                    for &(t, lp) in &step.1 {
                        far = far.max((lp - (row[t as usize] - lse)).abs());
                    }
                }
            }
            far
        };
        let held = |got: &probe::Failed, what: &str| {
            if exact && got.recovered + got.other > 0 {
                inexact.borrow_mut().push(format!(
                    "{name}, {what}: a reply that is neither the clean run's bit for bit nor the named error: {got:?}"
                ));
            }
        };
        let mut e = load(&f);
        if recurrent {
            // (40 tokens without log-probabilities: chained passes where the family has
            // them, each from the states the one before it wrote.)
            e.config_mut().max_tokens = 40;
            e.config_mut().logprobs = None;
            let r = e.complete_ids(&prompt(1), &mut probe::quiet).unwrap();
            bits.push(format!("[bits {name} chained {:016x}]", hash(&probe::steps(&r))));
            e.config_mut().max_tokens = 12;
            e.config_mut().logprobs = Some(4);
        }
        let mut media = Attachments::default();
        media.images.push(pic.clone());
        let mut one = || -> anyhow::Result<Steps> {
            e.reset();
            let r = if f.picture {
                e.send_with_media("What is in the picture? Say it in a few words, please.", &media, &mut probe::quiet)?
            } else {
                e.complete_ids(&prompt(0), &mut probe::quiet)?
            };
            let mut s = probe::steps(&r);
            s.push((u32::MAX, Vec::new()));
            Ok(s)
        };
        // The clean reply is held to the CPU's of its tokens (under 0.1) for every family
        // but Inkling-2 (see above) and the pictures': the load's check alone does not tell
        // a device that computes something else on a tiny model, whose distributions are
        // nearly flat (the paravirtual GPU of CI's macOS virtual machines ran Qwen3.5's
        // delta rule on more threads a threadgroup than it takes: logits 1 from the CPU's,
        // another likeliest token at every step, and 0.05 nats, under the check's 0.25).
        let check: Option<&dyn Fn(&Steps) -> f32> = if f.picture || name.starts_with("inkling") {
            None
        } else {
            Some(&valid)
        };
        if recurrent {
            bits.push(format!("[bits {name} one {:016x}]", hash(&one().unwrap())));
        }
        if bits_only {
            let pool = EnginePool::new(load(&f), ROWS, BatchOptions::default());
            bits.push(format!("[bits {name} rows {:016x}]", hash(&rows_of(&pool, &prompt).unwrap())));
            continue;
        }
        let got = probe::failed_passes(name, &mut one, 40, check);
        assert!(got.buffers > 0, "{name}: {got:?}");
        held(&got, "one conversation");
        if !f.picture {
            // (A prompt of 40 tokens: one pass of Inkling-2's prompt kernels that a session
            // goes back on, and of the others' short-prompt path.)
            let long = prompts.lock().unwrap().clone();
            *prompts.lock().unwrap() = vec![toks(40, 20, below)];
            let got = probe::failed_passes(&format!("{name}, a prompt of 40 tokens"), &mut one, 12, check);
            held(&got, "a prompt of 40 tokens");
            *prompts.lock().unwrap() = long;
        }
        drop(one);
        if exact && !f.picture {
            // A second turn in the conversation the session holds: 40 tokens (a prompt pass
            // the session goes back on), then 70 (it does not: the named error).
            for n in [40usize, 70] {
                let mut two = || -> anyhow::Result<Steps> {
                    e.reset();
                    let mut s = probe::steps(&e.complete_ids(&prompt(0), &mut probe::quiet)?);
                    s.extend(probe::steps(&e.complete_ids(&toks(n, 31, below), &mut probe::quiet)?));
                    Ok(s)
                };
                let got = probe::failed_passes(&format!("{name}, then a turn of {n} tokens"), &mut two, 24, None);
                held(&got, "a second turn");
            }
        }
        if f.picture || !f.kinds.contains(&"rows") {
            continue;
        }
        let pool = EnginePool::new(load(&f), ROWS, BatchOptions::default());
        let mut rows = || rows_of(&pool, &prompt);
        if recurrent {
            bits.push(format!("[bits {name} rows {:016x}]", hash(&rows().unwrap())));
        }
        let got = probe::failed_passes(&format!("{name}, {ROWS} conversations together"), &mut rows, 24, check);
        held(&got, "conversations together");
    }
    if bits_only {
        for b in &bits {
            println!("{b}");
        }
        return;
    }
    assert!(!oxinfer::gpu::distrusted());
    assert!(inexact.borrow().is_empty(), "{}", inexact.borrow().join("\n"));
    // The recurrent states written beside the old ones (the default) and in place
    // (`OXINFER_METAL_STATES_ASIDE=0`, read once a process: this test again in a process of
    // its own) are the same computation: the same replies, bit for bit.
    if !bits.is_empty() {
        let out = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "every_family_on_a_wrong_device_and_on_one_that_fails", "--nocapture"])
            .env(BITS_ONLY, "1")
            .env("OXINFER_METAL_STATES_ASIDE", "0")
            .output()
            .unwrap();
        let text = String::from_utf8_lossy(&out.stdout);
        let theirs: Vec<&str> = text.lines().filter(|l| l.starts_with("[bits ")).collect();
        assert!(
            out.status.success() && !theirs.is_empty(),
            "the process with the states in place: {text}"
        );
        for b in &bits {
            assert!(theirs.contains(&b.as_str()), "states aside {b}, in place {theirs:?}");
        }
        eprintln!(
            "[states beside the old ones and in place: {} replies the same bit for bit]",
            bits.len()
        );
    }
    if only.is_none() {
        // Heads of 64 as they are, of 72 (Gemma 3's SigLIP tower) zero-padded to 128.
        generic_attention(64);
        generic_attention(72);
    }
    std::fs::remove_dir_all(&base).ok();
}

/// What the picture, audio and video models (and a prompt's attention of the families without
/// a decode plan) run on Metal: the backend's own products, no plan and no session. Sound,
/// the device's attention is the definition's; with a command buffer failed it says that it
/// computed nothing (the caller then computes on the CPU: nothing is kept on the device
/// between two such calls, so there is no state to be left half written); and the injected
/// wrong device reaches it. Nothing compares these models' outputs at load: they have no
/// logits, and what a wrong device gives is a picture or a sound to look at or listen to.
fn generic_attention(dh: usize) {
    let be = oxinfer::gpu::active().expect("Metal");
    let (tq, tk, heads) = (96usize, 96usize, 2usize);
    let d = heads * dh;
    let gen_ = |n: usize, salt: u32| -> Vec<f32> {
        (0..n as u32)
            .map(|i| ((i.wrapping_mul(2654435761).wrapping_add(salt * 977) >> 8) % 2001) as f32 / 1000.0 - 1.0)
            .collect()
    };
    let (q, k, v) = (gen_(tq * d, 1), gen_(tk * d, 2), gen_(tk * d, 3));
    let mut want = vec![0f32; tq * d];
    for h in 0..heads {
        for i in 0..tq {
            let qi = &q[i * d + h * dh..][..dh];
            let s: Vec<f64> = (0..tk)
                .map(|j| {
                    qi.iter()
                        .zip(&k[j * d + h * dh..][..dh])
                        .map(|(a, b)| *a as f64 * *b as f64)
                        .sum::<f64>()
                        / (dh as f64).sqrt()
                })
                .collect();
            let m = s.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let z: f64 = s.iter().map(|x| (x - m).exp()).sum();
            for c in 0..dh {
                want[i * d + h * dh + c] = (0..tk).map(|j| (s[j] - m).exp() / z * v[j * d + h * dh + c] as f64).sum::<f64>() as f32;
            }
        }
    }
    let far = |a: &[f32]| a.iter().zip(&want).fold(0f32, |w, (x, y)| w.max((x - y).abs()));
    let mut out = vec![0f32; tq * d];
    oxinfer::gpu::inject_failures(&[usize::MAX]);
    assert!(
        be.attention(&q, &k, &v, tq, tk, heads, dh, false, &mut out),
        "the device's attention"
    );
    let buffers = oxinfer::gpu::metal_waits();
    let sound = far(&out);
    assert!(
        sound < 2e-3 && buffers > 0,
        "sound: {sound:.1e} from the definition, {buffers} command buffers"
    );
    // A failed command buffer: nothing computed, said so.
    for n in 1..=buffers {
        oxinfer::gpu::inject_failures(&[n]);
        let mut o = vec![0f32; tq * d];
        let ok = be.attention(&q, &k, &v, tq, tk, heads, dh, false, &mut o);
        oxinfer::gpu::inject_failures(&[]);
        assert!(!ok, "command buffer {n} of {buffers} failed and the attention says it computed");
    }
    // A device that computes something else.
    oxinfer::gpu::inject_wrong(true);
    let mut o = vec![0f32; tq * d];
    let ok = be.attention(&q, &k, &v, tq, tk, heads, dh, false, &mut o);
    oxinfer::gpu::inject_wrong(false);
    assert!(
        ok && far(&o) > 0.5,
        "the injected wrong device does not reach the attention: {:.1e}",
        far(&o)
    );
    eprintln!(
        "[the backend's attention ({tq} x {tk}, {heads} heads of {dh}): {sound:.1e} from the definition in {buffers} command buffers; each failed: nothing computed; wrong device: {:.1e}]",
        far(&o)
    );
}
