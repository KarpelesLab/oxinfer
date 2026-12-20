//! The two criteria of the device self-check (`oxinfer::devcheck`: the divergence of the
//! next-token distributions as they are, and again with the logits brought to a spread of
//! `REFERENCE_SPREAD` where they are flatter, both held to `TOLERANCE_NATS`) on the families
//! that decode on CUDA, on their tiny checkpoints, in each format their weights load in
//! (bf16, `q8`, `q4`):
//!
//! - a sound device passes both at the load (decode steps) and in the doctor's passes (the
//!   prompt kernels, short and long), with a margin: under a tenth of the tolerance at the
//!   load by either;
//! - a device whose passes return other values (`oxinfer::gpu::inject_wrong`) fails, and by
//!   the second criterion it is nats away whatever the model (the tiny Qwen3.5 and Qwen4,
//!   whose distributions are nearly flat, are 0.37 to 0.67 nats from it by the first);
//! - **a flat model**: the tiny Qwen3 with its output projection scaled down until any two
//!   sets of logits are within the divergence's tolerance of each other. A wrong device is
//!   then under `TOLERANCE_NATS` at every position (the first criterion alone kept it, and
//!   the model's replies were the device's), and is caught by the second: at the load, which
//!   takes the device out of use and says which criterion failed, and in the doctor's
//!   report, which names it too.
//!
//! (`tests/cuda_products_check.rs` holds the families without a decode plan to the same two
//! criteria, by their prompt products.)
//!
//! Skipped without an NVIDIA GPU. Its own test binary: it installs the process-wide GPU
//! backend and takes it out of use.

#![cfg(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32"))))]

mod isolate;

use oxinfer::devcheck::{self, Diff, Failed};
use oxinfer::engine::{Engine, EngineOptions};
use serde_json::json;
use std::path::Path;

fn load(dir: &Path, quant: &str) -> Engine {
    let mut o = EngineOptions::default();
    o.set("device", "auto").unwrap();
    o.set("lookup", "0").unwrap();
    o.set("quant", quant).unwrap();
    o.set("mtp", "0").unwrap();
    o.set("draft", "none").unwrap();
    o.prompt_cache = None;
    Engine::load(dir.to_str().unwrap(), &o).unwrap_or_else(|e| panic!("{}: {e:#}", dir.display()))
}

fn passes() -> u64 {
    oxinfer::gpu::device_passes().expect("CUDA counts its passes")
}

/// The largest divergence of `rows`, as the logits are and at the reference spread.
fn worst(rows: &[Diff]) -> (f64, f64) {
    rows.iter().fold((0.0, 0.0), |m, d| (m.0.max(d.kl), m.1.max(d.scaled)))
}

/// The smallest of each over `rows`.
fn least(rows: &[Diff]) -> (f64, f64) {
    rows.iter()
        .fold((f64::INFINITY, f64::INFINITY), |m, d| (m.0.min(d.kl), m.1.min(d.scaled)))
}

/// What one family in one format measured: the sound device at the load and in the doctor's
/// passes (largest nats, as the logits are and at the reference spread), the wrong one in
/// the doctor's (the smallest of each over the rows the device ran).
struct Measured {
    name: String,
    load: (f64, f64),
    doctor: (f64, f64),
    wrong: (f64, f64),
}

/// The doctor's rows for the engine: its short prompt with four steps and its long one with
/// two ([`devcheck::report`]).
fn doctor_rows(e: &Engine) -> Vec<Diff> {
    let short = e.check_ids(devcheck::PROMPT).unwrap();
    let mut long = Vec::new();
    while long.len() < 600 {
        long.extend_from_slice(&short);
    }
    let mut rows = e.device_check(&short, 4).unwrap();
    rows.extend(e.device_check(&long, 2).unwrap());
    rows
}

fn family(name: &str, dir: &Path, quant: &str) -> Option<Measured> {
    let name = format!("{name} {quant}");
    let before = passes();
    let mut sound = load(dir, quant);
    if passes() == before {
        eprintln!("[{name}: no decode plan on this device: skipped]");
        return None;
    }
    assert!(!oxinfer::gpu::distrusted(), "{name}: a sound device failed the load's check");
    // (A model that gives the same logit for every token has nothing to tell one
    // computation from another by. None of these does: the tiny Gemma did as `q8` and
    // `q4`, on the CPU as on the device, while its embedding table read freed memory,
    // `tests/float_checkpoint_quant.rs`.)
    let sentence = sound.check_ids(devcheck::PROMPT).unwrap();
    let l = oxinfer::gpu::on_cpu(|| sound.next_logits_ids(std::slice::from_ref(&sentence)).unwrap());
    assert!(
        !l[0].iter().all(|v| *v == l[0][0]),
        "{name}: the tiny model's logits are one value for every token"
    );
    assert!(sound.info().device.starts_with("cuda"), "{name}: {}", sound.info().device);
    let at_load = devcheck::last_rows();
    assert!(
        !at_load.is_empty() && at_load.iter().all(Diff::ok),
        "{name}: the load's rows: {at_load:?}"
    );
    let load_worst = worst(&at_load);
    // (A tenth of the tolerance at most at the load, whose kernels are the decode steps',
    // by either criterion.)
    assert!(
        load_worst.1 < devcheck::TOLERANCE_NATS / 10.0,
        "{name}: a sound device is {} nats from the CPU at the load, at the reference spread",
        load_worst.1
    );
    let rows = doctor_rows(&sound);
    assert!(!rows.is_empty(), "{name}: the doctor compared nothing");
    assert!(
        rows.iter().all(Diff::ok),
        "{name}: a sound device's rows in the doctor's passes: {rows:?}"
    );
    let doctor = worst(&rows);
    let report = devcheck::report(&sound).unwrap();
    assert!(report.0.contains("criteria: at most"), "{name}: {}", report.0);

    oxinfer::gpu::inject_wrong(true);
    // (A row that is the CPU's bit for bit is one the host computed on both sides: a
    // prompt pass the device takes nothing of in this format.)
    let rows: Vec<Diff> = doctor_rows(&sound).into_iter().filter(|d| d.max_abs != 0.0).collect();
    assert!(
        !rows.is_empty() && rows.iter().all(|d| !d.ok()),
        "{name}: a wrong device's rows: {rows:?}"
    );
    if std::env::var_os("OXINFER_TEST_ROWS").is_some() {
        eprintln!("[{name}: a wrong device's rows: {rows:?}]");
    }
    // (Nemotron-H as `q8` / `q4`: no prompt plan takes its experts in these formats, its
    // prompt passes are the host's with some of their products on the device, and a wrong
    // device is 0.7 to 2.5 nats away there on the tiny model: over the tolerance, as
    // asserted above, not by the margin below, which its steps have.)
    let host_prompt = name.starts_with("nemotron") && quant != "bf16";
    let rows: Vec<Diff> = rows.into_iter().filter(|d| !(host_prompt && d.pass == "prompt")).collect();
    let wrong = least(&rows);
    // (Nats away at the reference spread whatever the model: 7 and more.)
    assert!(
        wrong.1 > 8.0 * devcheck::TOLERANCE_NATS,
        "{name}: a wrong device is only {} nats away at the reference spread",
        wrong.1
    );
    let e = load(dir, quant);
    assert!(oxinfer::gpu::distrusted(), "{name}: the load's check did not catch the device");
    assert!(e.info().device.starts_with("cpu (cuda"), "{name}: {}", e.info().device);
    drop((e, sound));
    oxinfer::gpu::inject_wrong(false);
    oxinfer::gpu::trust_again();
    eprintln!(
        "[{name}: sound at the load {:.5} nats / {:.5} at the reference spread, in the doctor's passes {:.5} / {:.5}; wrong at least {:.2} / {:.2}]",
        load_worst.0, load_worst.1, doctor.0, doctor.1, wrong.0, wrong.1
    );
    Some(Measured {
        name,
        load: load_worst,
        doctor,
        wrong,
    })
}

/// Every value of the tensor `name` of the safetensors file at `path` times `by`, in place
/// (BF16 or F32).
fn scale_tensor(path: &Path, name: &str, by: f32) -> bool {
    let mut bytes = std::fs::read(path).unwrap();
    let n = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    let head: serde_json::Value = serde_json::from_slice(&bytes[8..8 + n]).unwrap();
    let Some(t) = head.get(name) else { return false };
    let (a, b) = (
        8 + n + t["data_offsets"][0].as_u64().unwrap() as usize,
        8 + n + t["data_offsets"][1].as_u64().unwrap() as usize,
    );
    match t["dtype"].as_str().unwrap() {
        "BF16" => {
            for c in bytes[a..b].as_chunks_mut::<2>().0 {
                let v = f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16) * by;
                // (Rounded to the nearest bf16.)
                let bits = v.to_bits();
                let r = ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) as u16;
                c.copy_from_slice(&r.to_le_bytes());
            }
        }
        "F32" => {
            for c in bytes[a..b].as_chunks_mut::<4>().0 {
                let v = f32::from_le_bytes([c[0], c[1], c[2], c[3]]) * by;
                c.copy_from_slice(&v.to_le_bytes());
            }
        }
        other => panic!("{name}: dtype {other}"),
    }
    std::fs::write(path, bytes).unwrap();
    true
}

/// The flat model: a wrong device that the divergence alone keeps, caught by the divergence
/// at the reference spread.
fn flat(base: &Path) {
    let dir = base.join("flat");
    oxinfer::qwen::tiny::write_dense_device(&dir, false).unwrap();
    let file = dir.join("model.safetensors");
    // The output projection (the embeddings where they are tied) a hundred times smaller:
    // logits within a few hundredths of each other, a next-token distribution that is
    // uniform to the third decimal whatever the hidden state.
    let scaled = [
        "lm_head.weight",
        "model.embed_tokens.weight",
        "model.language_model.embed_tokens.weight",
    ]
    .iter()
    .filter(|n| scale_tensor(&file, n, 0.01))
    .count();
    assert!(scaled > 0, "no output projection found to scale");
    let before = passes();
    let sound = load(&dir, "bf16");
    if passes() == before {
        eprintln!("[flat: no decode plan on this device: skipped]");
        return;
    }
    assert!(!oxinfer::gpu::distrusted(), "flat: a sound device failed the load's check");
    let at_load = devcheck::last_rows();
    assert!(
        !at_load.is_empty() && at_load.iter().all(Diff::ok),
        "flat: the load's rows: {at_load:?}"
    );
    let rows = doctor_rows(&sound);
    assert!(rows.iter().all(Diff::ok), "flat: a sound device's rows: {rows:?}");
    let sound_worst = worst(&rows);
    let report = devcheck::report(&sound).unwrap();
    assert!(report.1 && report.0.contains("agrees with the CPU"), "flat: {}", report.0);
    let ids: Vec<u32> = (0..48u32).map(|i| (i * 37 + 104) % oxinfer::qwen::tiny::SPECIAL_BASE).collect();
    let mut sound = sound;
    let want = oxinfer::gpu::on_cpu(|| load(&dir, "bf16").next_logits_ids(std::slice::from_ref(&ids)).unwrap());

    oxinfer::gpu::inject_wrong(true);
    let rows = doctor_rows(&sound);
    let wrong = (worst(&rows).0, least(&rows).1);
    // The first criterion misses it at every position: this is the device it kept.
    assert!(
        rows.iter().all(|d| d.finite && d.kl <= devcheck::TOLERANCE_NATS),
        "flat: the model is not flat enough for the divergence to miss a wrong device: {rows:?}"
    );
    // The second catches it at every position.
    assert!(
        rows.iter().all(|d| d.failed() == Some(Failed::Flat)),
        "flat: a wrong device's rows: {rows:?}"
    );
    let report = devcheck::report(&sound).unwrap();
    assert!(
        !report.1
            && report.0.contains("DIFFERENT (the logits brought to a spread of 1")
            && report.0.contains("does NOT compute")
            && report.0.contains("failed by: the logits brought to a spread of 1"),
        "flat: {}",
        report.0
    );
    let warned = oxinfer::gpu::warnings().len();
    let mut e = load(&dir, "bf16");
    assert!(oxinfer::gpu::distrusted(), "flat: the load's check kept a wrong device");
    assert!(e.info().device.starts_with("cpu (cuda"), "flat: {}", e.info().device);
    let w = oxinfer::gpu::warnings();
    assert!(
        w[warned.min(w.len())..]
            .iter()
            .any(|w| w.contains("does not compute") && w.contains("brought to a spread of 1") && w.contains("too flat")),
        "flat: {w:?}"
    );
    assert!(
        e.next_logits_ids(std::slice::from_ref(&ids)).unwrap() == want,
        "flat: not the CPU's bits"
    );
    assert!(
        sound.next_logits_ids(std::slice::from_ref(&ids)).unwrap() == want,
        "flat: the model loaded before is not on the CPU"
    );
    drop((e, sound));
    oxinfer::gpu::inject_wrong(false);
    oxinfer::gpu::trust_again();
    eprintln!(
        "[flat: sound {:.5} nats / {:.5} at the reference spread; wrong at most {:.5} nats (under the {} of the first criterion) and at least {:.2} at the reference spread: caught by the second]",
        sound_worst.0,
        sound_worst.1,
        wrong.0,
        devcheck::TOLERANCE_NATS,
        wrong.1
    );
}

#[test]
fn both_criteria_on_the_families_that_decode_on_cuda() {
    let pref = oxinfer::platform::DevicePref::Gpu(oxinfer::platform::GpuKind::Cuda);
    let Ok(Some(b)) = oxinfer::gpu::init(&oxinfer::platform::detect(), pref) else {
        eprintln!("no CUDA device: skipped");
        return;
    };
    assert_eq!(devcheck::mode(b.name()), devcheck::Mode::Enforce);
    let base = oxinfer::testdir::path("cuda-check-margins");
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();
    // (`OXINFER_TEST_FAMILY=name` or `name:format`: that one alone, to measure with.)
    let only = std::env::var("OXINFER_TEST_FAMILY").ok();
    let (only, format) = match only.as_deref().map(|o| o.split_once(':').unwrap_or((o, ""))) {
        Some((name, format)) => (Some(name), Some(format).filter(|f| !f.is_empty())),
        None => (None, None),
    };
    let wanted = |name: &str| only.is_none_or(|o| o == name);
    let mut seen: Vec<Measured> = Vec::new();
    let mut run = |name: &str, dir: &Path| {
        for q in ["bf16", "q8", "q4"].iter().filter(|q| format.is_none_or(|f| f == **q)) {
            seen.extend(family(name, dir, q));
        }
    };
    use oxinfer::{cellgemma, inkling, minicpm, nemotron, qwen};
    if wanted("qwen35") {
        let dir = base.join("qwen35");
        qwen::tiny::write(&dir, false, false).unwrap();
        run("qwen35", &dir);
    }
    if wanted("qwen35moe") {
        let dir = base.join("qwen35moe");
        qwen::tiny::write(&dir, true, false).unwrap();
        run("qwen35moe", &dir);
    }
    if wanted("qwen4") {
        let dir = base.join("qwen4");
        qwen::tiny::write_qwen4(&dir, false).unwrap();
        run("qwen4", &dir);
    }
    if wanted("qwen3") {
        let dir = base.join("qwen3");
        qwen::tiny::write_dense_device(&dir, false).unwrap();
        run("qwen3", &dir);
    }
    if wanted("llama") {
        let dir = base.join("llama");
        qwen::tiny::write_dense_device(&dir, true).unwrap();
        run("llama", &dir);
    }
    if wanted("gemma") {
        let dir = base.join("gemma");
        cellgemma::tiny::write_tiny_sharp(&dir, 3).unwrap();
        run("gemma", &dir);
    }
    if wanted("inkling") {
        let dir = base.join("inkling");
        inkling::tiny::write_tiny_metal_wide(&dir, 6).unwrap();
        run("inkling", &dir);
    }
    if wanted("minicpm") {
        let dir = base.join("minicpm");
        minicpm::tiny::write(&dir).unwrap();
        run("minicpm", &dir);
    }
    if wanted("nemotron") {
        let dir = base.join("nemotron");
        std::fs::create_dir_all(&dir).unwrap();
        // (The sizes the device's kernels take: heads of 64 for the attention and Mamba-2, a
        // state of 64, 128 wide; stored in bf16 as the releases.)
        nemotron::tiny::write_engine_model(
            &dir,
            json!({
                "torch_dtype": "bfloat16",
                "hidden_size": 128, "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 64,
                "mamba_num_heads": 4, "mamba_head_dim": 64, "n_groups": 2, "ssm_state_size": 64,
                "intermediate_size": 128, "moe_intermediate_size": 64, "moe_shared_expert_intermediate_size": 64,
            }),
        );
        run("nemotron", &dir);
    }
    if wanted("flat") {
        flat(&base);
    }
    assert!(!oxinfer::gpu::distrusted());
    eprintln!(
        "[family and format: sound at the load (nats, as the logits are and at the reference spread), sound in the doctor's passes, wrong at least]"
    );
    for m in &seen {
        eprintln!(
            "[{}: {:.5} {:.5} | {:.5} {:.5} | {:.2} {:.2}]",
            m.name, m.load.0, m.load.1, m.doctor.0, m.doctor.1, m.wrong.0, m.wrong.1
        );
    }
    std::fs::remove_dir_all(&base).ok();
}
