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
//!   a reply computed from what the failed pass left.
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
        &[("draft", draft.to_str().unwrap().into()), ("draft_fixed", "1".into())],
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

#[test]
fn every_family_on_a_wrong_device_and_on_one_that_fails() {
    let plat = oxinfer::platform::detect();
    let Ok(Some(_)) = oxinfer::gpu::init(&plat, oxinfer::platform::DevicePref::Auto) else {
        eprintln!("[no GPU backend: skipped]");
        return;
    };
    let base = oxinfer::testdir::path("metal-families");
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();
    let only = std::env::var("OXINFER_METAL_FAMILY").ok();
    let pic = base.join("pic.bmp");
    bmp(&pic, 32, 24, 60);
    for f in families(&base) {
        if only.as_deref().is_some_and(|o| o != f.name) {
            continue;
        }
        let name = f.name;
        let below = load(&f).info().vocab_size.min(200) as u32;
        // A device that computes something else.
        let Some(w) = probe::wrong_device(name, &|| load(&f), &toks(48, 9, below)) else {
            continue;
        };
        for k in f.kinds {
            assert!(
                w.kinds.iter().any(|x| x.0 == *k && x.1),
                "{name}: the comparison has no rows of the {k} passes: {w:?}"
            );
            assert!(
                w.load.iter().any(|x| x.0 == *k && x.1 > 0),
                "{name}: the load's check ran no {k} pass on the device: {w:?}"
            );
        }
        for (k, has, caught, _) in &w.kinds {
            assert!(!has || *caught, "{name}: a fault in the {k} passes alone is not caught: {w:?}");
        }
        assert!(w.kinds[0].1 && w.kinds[1].1, "{name}: {w:?}");

        // A device that fails command buffers: one conversation (a prompt of 70 tokens, 12
        // tokens of reply; then of 40), then three decoded together (batched rows).
        let prompts: std::sync::Mutex<Vec<Vec<u32>>> = std::sync::Mutex::new(Vec::new());
        // Inkling-2 with its caches in f32: on Metal they are in half precision by default,
        // which the CPU's passes keep, and the tiny model's CPU with half-precision caches is
        // 0.05 nats from its CPU with f32 ones (and from its device with either): a pass run
        // again on the CPU then changes the reply's tokens, and nothing here would tell such
        // a reply from a wrong one. (Inkling-2-Mini AD-Q4_K on the CPU gives the same 80
        // tokens with both.)
        let more: &[(&str, &str)] = if name.starts_with("inkling") { &[("kv_cache", "f32")] } else { &[] };
        let load = |f: &Family| load_with(f, more);
        let prompt = |i: usize| prompts.lock().unwrap()[i].clone();
        // How far a reply's log-probabilities are from the CPU's of the same tokens (the
        // conversations of a run, each closed by a step without a token).
        let cpu = std::cell::RefCell::new(oxinfer::gpu::on_cpu(|| load(&f)));
        let valid = |s: &Steps| -> f32 {
            let mut far = 0f32;
            for (i, reply) in s.split(|x| x.0 == u32::MAX).filter(|r| !r.is_empty()).enumerate() {
                let seqs: Vec<Vec<u32>> = (0..reply.len())
                    .map(|k| prompt(i).into_iter().chain(reply[..k].iter().map(|x| x.0)).collect())
                    .collect();
                let rows = oxinfer::gpu::on_cpu(|| cpu.borrow_mut().next_logits_any_ids(&seqs).unwrap());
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
        let mut e = load(&f);
        // Three prompts of `n` tokens whose clean replies on the device are within 0.05 of
        // the CPU's log-probabilities of their tokens: a tiny random model with experts
        // routes some prompts otherwise on the device than on the CPU (Inkling-2's prompt
        // kernels: a reply then 0.5 to 2.3 away, which says nothing of a failed pass).
        let mut choose = |n: usize| {
            let mut found = Vec::new();
            for seed in 20..120u32 {
                if found.len() == 3 || f.picture {
                    break;
                }
                let ids = toks(n, seed, below);
                e.reset();
                let mut s = probe::steps(&e.complete_ids(&ids, &mut probe::quiet).unwrap());
                s.push((u32::MAX, Vec::new()));
                *prompts.lock().unwrap() = vec![ids.clone()];
                if valid(&s) < 0.05 {
                    found.push(ids);
                }
            }
            assert!(found.len() == 3 || f.picture, "{name}: {} prompts of {n} tokens", found.len());
            *prompts.lock().unwrap() = found;
        };
        choose(70);
        let mut e = load(&f);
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
        let check: Option<&dyn Fn(&Steps) -> f32> = if f.picture { None } else { Some(&valid) };
        let got = probe::failed_passes(name, &mut one, 40, check);
        assert!(got.buffers > 0, "{name}: {got:?}");
        if !f.picture {
            // (A prompt of 40 tokens: one pass of Inkling-2's prompt kernels that a session
            // goes back on, and of the others' short-prompt path.)
            let long = prompts.lock().unwrap().clone();
            *prompts.lock().unwrap() = vec![toks(40, 20, below)];
            probe::failed_passes(&format!("{name}, a prompt of 40 tokens"), &mut one, 12, check);
            *prompts.lock().unwrap() = long;
        }
        if f.picture || !f.kinds.contains(&"rows") {
            continue;
        }
        const ROWS: usize = 3;
        let pool = EnginePool::new(load(&f), ROWS, BatchOptions::default());
        let every = std::time::Duration::from_millis(20);
        let mut rows = || -> anyhow::Result<Steps> {
            let start = std::sync::Barrier::new(ROWS);
            let got: Vec<std::thread::Result<anyhow::Result<Steps>>> = std::thread::scope(|s| {
                let hs: Vec<_> = (0..ROWS)
                    .map(|i| {
                        let (pool, start, prompt) = (&pool, &start, &prompt);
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
            // (All three, one after the other; the first failure is the run's.)
            let mut all = Vec::new();
            for g in got {
                match g {
                    Ok(r) => all.extend(r?),
                    Err(p) => std::panic::resume_unwind(p),
                }
                all.push((u32::MAX, Vec::new()));
            }
            Ok(all)
        };
        probe::failed_passes(&format!("{name}, {ROWS} conversations together"), &mut rows, 24, Some(&valid));
    }
    assert!(!oxinfer::gpu::distrusted());
    if only.is_none() {
        generic_attention();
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
fn generic_attention() {
    let be = oxinfer::gpu::active().expect("Metal");
    let (tq, tk, heads, dh) = (96usize, 96usize, 2usize, 64usize);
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
