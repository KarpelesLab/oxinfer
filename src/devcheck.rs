//! The device against the host: the same few tokens run through a loaded model on the GPU and
//! on the CPU, and their next-token logits compared.
//!
//! A GPU backend computes with other kernels than the CPU (and, on Metal, with other kernels by
//! class of GPU and version of macOS), so a device this project never ran on, a driver fault or
//! a file whose layout only one of the two paths reads right shows as text that is fluent on one
//! and token salad on the other. Nothing else tells: both produce logits. The check takes the
//! CPU's result as the reference (it is the path every format is verified on) and asks how far
//! the device's distribution is from it, in nats (the Kullback-Leibler divergence of the
//! device's next-token distribution from the CPU's).
//!
//! Rounding alone (half-precision matrix units, another summation order, the quantized formats'
//! own kernels) stayed below 0.01 nats on the eight models measured on an M3 Ultra and on the
//! decode steps of the models measured on CUDA (docs/platforms.md, "The device self-check"); a
//! device that computes something else is off by nats. [`TOLERANCE_NATS`] sits between the
//! two.
//!
//! Two users: a model's load ([`crate::engine::Engine::load`]; on Metal a short prompt and two
//! decode steps, on CUDA one to three decode steps, [`load_steps`]: a fraction of a second),
//! which takes the device out of use for the process
//! when they disagree ([`crate::gpu::distrust`]), and `oxinfer doctor`, which runs every kind of
//! pass (a short pass, one-token steps, a prefill chunk) and prints where they first differ.

use crate::generate::TextLm;

/// Above this divergence (nats) the device is taken to compute something else than the CPU.
/// Rounding measured on an M3 Ultra: at most 0.0074 (Qwen4-35B-A3B Q4_K_M after a 96-token
/// chat prompt; 0.0033 and less on this check's prompt over eight models); passes that return
/// other values: 12 to 14 on Qwen4-35B-A3B.
pub const TOLERANCE_NATS: f64 = 0.25;

/// How the device's logits of one position compare with the CPU's.
#[derive(Clone, Debug, PartialEq)]
pub struct Diff {
    /// What ran before these logits: `"prompt"` (the pass of the prompt's tokens) or `"step"`
    /// (a one-token decode step).
    pub pass: &'static str,
    /// Position of the token whose logits these are.
    pub pos: usize,
    /// The likeliest next token on the device and on the CPU.
    pub top: (u32, u32),
    /// Kullback-Leibler divergence of the device's distribution from the CPU's, nats (infinite
    /// when either side has a value that is not a number).
    pub kl: f64,
    /// Largest difference between two logits.
    pub max_abs: f32,
    /// Whether every logit of the device is a finite number.
    pub finite: bool,
}

impl Diff {
    /// Whether the device agrees with the CPU within rounding.
    pub fn ok(&self) -> bool {
        self.finite && self.kl <= TOLERANCE_NATS
    }
}

/// The comparison of the device's logits `dev` with the CPU's `cpu` (one position).
pub fn diff(pass: &'static str, pos: usize, dev: &[f32], cpu: &[f32]) -> Diff {
    let finite = dev.iter().all(|v| v.is_finite());
    let top = |x: &[f32]| {
        x.iter()
            .enumerate()
            .fold((0u32, f32::NEG_INFINITY), |b, (i, &v)| if v > b.1 { (i as u32, v) } else { b })
            .0
    };
    let max_abs = dev.iter().zip(cpu).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    // log-softmax of both in f64, then sum p_cpu * (log p_cpu - log p_dev).
    let lse = |x: &[f32]| {
        let m = x.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
        m + x.iter().map(|&v| (v as f64 - m).exp()).sum::<f64>().ln()
    };
    let kl = if !finite || dev.len() != cpu.len() || cpu.iter().any(|v| !v.is_finite()) {
        f64::INFINITY
    } else {
        let (ld, lc) = (lse(dev), lse(cpu));
        dev.iter()
            .zip(cpu)
            .map(|(&d, &c)| {
                let lp = c as f64 - lc;
                lp.exp() * (lp - (d as f64 - ld))
            })
            .sum::<f64>()
            .max(0.0)
    };
    Diff {
        pass,
        pos,
        top: (top(dev), top(cpu)),
        kl,
        max_abs,
        finite,
    }
}

/// The next-token logits of a fresh session after the first `ids.len() - steps` tokens, fed as
/// a prompt in chunks of `chunk`, then after each of the last `steps` tokens fed alone, as
/// generation feeds them: `steps + 1` rows. With `steps` = `ids.len()` there is no prompt
/// pass: every token is a decode step, `steps` rows. Where it runs is the caller's (the device
/// a model was loaded for; the CPU inside [`crate::gpu::on_cpu`]).
pub fn trace<M: TextLm + ?Sized>(model: &M, ids: &[u32], chunk: usize, steps: usize) -> Vec<Vec<f32>> {
    let h = model.hidden_size();
    let steps = steps.min(ids.len());
    let (prompt, rest) = ids.split_at(ids.len() - steps);
    let mut sess = model.new_session();
    let mut out = Vec::with_capacity(steps + 1);
    if !prompt.is_empty() {
        let hs = crate::generate::prefill(model, &mut sess, prompt, chunk, &[]);
        out.push(model.logits(&hs[hs.len() - h..], 1));
    }
    for &t in rest {
        let hs = model.forward_hidden_mm(&mut sess, &[t], &[]);
        out.push(model.logits(&hs[hs.len() - h..], 1));
    }
    out
}

/// What a comparison of the device with the CPU feeds a model ([`compare_as`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum How {
    /// [`compare`]: the tokens but the last `steps` as a prompt pass, those as decode steps.
    Passes(usize),
    /// [`compare_steps`]: every token a decode step, the device and the CPU in turn.
    Steps,
}

/// [`compare`] or [`compare_steps`], as `how` says.
pub fn compare_as<M: TextLm + ?Sized>(model: &M, ids: &[u32], chunk: usize, how: How) -> Vec<Diff> {
    match how {
        How::Passes(steps) => compare(model, ids, chunk, steps),
        How::Steps => compare_steps(model, ids, STEPS_BUDGET),
    }
}

/// How long [`compare_steps`] goes on to another token after its first: a load's check is at
/// least one decode step on each side, and more of them (up to the tokens it was given) only
/// while they are cheap. A 27B dense model's step on a DGX Spark's CPU takes 0.15 s, a 1B
/// model's a few milliseconds.
pub const STEPS_BUDGET: std::time::Duration = std::time::Duration::from_millis(150);

/// `ids` fed to a fresh session one token at a time, as generation feeds them, on the device
/// and on the CPU in turn, and each token's next-token logits compared: decode steps only, no
/// prompt pass. It stops at the first token that differs beyond rounding, and after the first
/// token once `budget` has passed since the device's first step returned (what that step
/// took is mostly the first use of the model on the device, which the first request would
/// have paid). Empty, with nothing run on the CPU, when the device did not run the first
/// step, where the backend can tell ([`crate::gpu::device_passes`]).
pub fn compare_steps<M: TextLm + ?Sized>(model: &M, ids: &[u32], budget: std::time::Duration) -> Vec<Diff> {
    let h = model.hidden_size();
    let ran = crate::gpu::device_passes();
    let mut dev = model.new_session();
    let mut cpu = None;
    let mut out = Vec::with_capacity(ids.len());
    let mut since = None;
    for (i, &t) in ids.iter().enumerate() {
        let hs = model.forward_hidden_mm(&mut dev, &[t], &[]);
        let d = model.logits(&hs[hs.len() - h..], 1);
        if i == 0 && ran.is_some() && crate::gpu::device_passes() == ran {
            // The host computed it (no room on the device now, no plan for this model).
            return out;
        }
        let since = *since.get_or_insert_with(std::time::Instant::now);
        let c = crate::gpu::on_cpu(|| {
            let sess = cpu.get_or_insert_with(|| model.new_session());
            let hs = model.forward_hidden_mm(sess, &[t], &[]);
            model.logits(&hs[hs.len() - h..], 1)
        });
        out.push(diff("step", i, &d, &c));
        if !out[i].ok() || since.elapsed() > budget {
            break;
        }
    }
    out
}

/// [`trace`] on the device and on the CPU, compared row by row. Empty when the device ran
/// none of it, where the backend can tell ([`crate::gpu::device_passes`]).
pub fn compare<M: TextLm + ?Sized>(model: &M, ids: &[u32], chunk: usize, steps: usize) -> Vec<Diff> {
    let ran = crate::gpu::device_passes();
    let dev = trace(model, ids, chunk, steps);
    if ran.is_some() && crate::gpu::device_passes() == ran {
        // Nothing of it ran on the device (no room there now, no plan for this model): the
        // host computed these rows, and a second pass of it would say nothing.
        return Vec::new();
    }
    let cpu = crate::gpu::on_cpu(|| trace(model, ids, chunk, steps));
    let first = ids.len() - (dev.len().max(1) - 1) - 1;
    // (Without a prompt pass every row is a step's.)
    let prompt = ids.len() > steps;
    dev.iter()
        .zip(&cpu)
        .enumerate()
        .map(|(i, (d, c))| diff(if i == 0 && prompt { "prompt" } else { "step" }, first + i, d, c))
        .collect()
}

/// What a model's load does with the check.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// Not run.
    Off,
    /// Run; a disagreement is recorded as a warning and the device stays in use.
    Warn,
    /// Run; a disagreement takes the device out of use ([`crate::gpu::distrust`]).
    Enforce,
}

/// The mode a load on `backend` (a [`crate::gpu::Backend::name`]) runs the check in:
/// `OXINFER_GPU_CHECK` = `0` (off), `warn`, `1` (enforce) when set. Unset: enforce on Metal
/// and on CUDA (measured there on a DGX Spark and an RTX 5080, docs/platforms.md: its decode
/// steps, [`load_steps`]; its session is gone from the card when the load returns), off
/// elsewhere.
pub fn mode(backend: &str) -> Mode {
    static ENV: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    match SET.load(std::sync::atomic::Ordering::Relaxed) {
        1 => return Mode::Off,
        2 => return Mode::Warn,
        3 => return Mode::Enforce,
        _ => {}
    }
    match ENV.get_or_init(|| std::env::var("OXINFER_GPU_CHECK").ok()).as_deref() {
        Some("0" | "off" | "false") => Mode::Off,
        Some("warn") => Mode::Warn,
        Some(_) => Mode::Enforce,
        None if backend.starts_with("metal") || backend.starts_with("cuda") => Mode::Enforce,
        None => Mode::Off,
    }
}

/// A load's check of a model on the active device: `run` gives [`compare`]'s rows for
/// [`PROMPT`]'s ids with two decode steps (None: the model cannot be checked). When they
/// disagree beyond rounding the device goes out of use for the process
/// ([`crate::gpu::distrust`]; under `OXINFER_GPU_CHECK=warn` it is only said). False: the
/// device went out of use. `what` names the model in the message. With
/// `OXINFER_GPU_CHECK_TRACE` the check's time and largest divergence are printed; a check
/// that compared nothing (the device ran none of the steps) says so without it.
pub fn at_load(what: &str, run: impl FnOnce() -> Option<Vec<Diff>>) -> bool {
    let Some(b) = crate::gpu::active() else { return true };
    let mode = mode(b.name());
    if mode == Mode::Off {
        return true;
    }
    let t = std::time::Instant::now();
    let Some(diffs) = run() else { return true };
    if diffs.is_empty() {
        // (As a check left out for want of room, [`room_at_load`]: said, since the model's
        // passes on the device, if it has any later, are unchecked.)
        // (CUDA, where a check without room is said too; Metal's loads are as they were.)
        if b.name().starts_with("cuda") {
            eprintln!(
                "[device self-check: nothing compared, the device ran none of this model's steps (no decode plan for \
                 it, or no room for one now)]"
            );
        }
        return true;
    }
    if std::env::var_os("OXINFER_GPU_CHECK_TRACE").is_some() {
        eprintln!(
            "[device self-check: {} positions in {:.3} s, at most {:.5} nats from the CPU]",
            diffs.len(),
            t.elapsed().as_secs_f64(),
            diffs.iter().map(|d| d.kl).fold(0.0, f64::max)
        );
    }
    let Some(bad) = diffs.iter().find(|d| !d.ok()) else { return true };
    let said = format!(
        "the {} GPU does not compute {what} as the CPU does (self-check at load: after the {} at position {} its \
         next-token distribution is {} from the CPU's, likeliest token {} against {})",
        b.name(),
        bad.pass,
        bad.pos,
        if bad.kl.is_finite() {
            format!("{:.2} nats", bad.kl)
        } else {
            "not a number".into()
        },
        bad.top.0,
        bad.top.1
    );
    if mode == Mode::Warn {
        crate::gpu::warn(format!("{said}; OXINFER_GPU_CHECK=warn: the GPU stays in use"));
        return true;
    }
    crate::gpu::distrust(format!(
        "{said}: every model of this process computes on the CPU from now on, slower; `oxinfer doctor --model ...` \
         prints a report to send (docs/platforms.md, The device self-check)"
    ));
    false
}

static SET: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Sets the mode of the loads to come, over the environment's and the backend's default
/// (`oxinfer doctor` turns the load's check off and runs its own; tests).
pub fn set_mode(mode: Mode) {
    let v = match mode {
        Mode::Off => 1,
        Mode::Warn => 2,
        Mode::Enforce => 3,
    };
    SET.store(v, std::sync::atomic::Ordering::Relaxed);
}

/// `oxinfer doctor`'s report on a loaded model: the machine, the GPU backend's own account of
/// the device ([`crate::gpu::Backend::diagnostics`]), the model, then the device against the
/// CPU on a short prompt with four decode steps and on a prompt long enough for the prefill
/// kernels with two, position by position, and a verdict. Nothing of the user's is in it but
/// the model's path. The second value: whether the device agreed everywhere (true on the CPU).
pub fn report(e: &crate::engine::Engine) -> anyhow::Result<(String, bool)> {
    use std::fmt::Write;
    let mut s = String::new();
    let _ = writeln!(s, "oxinfer {} doctor", env!("CARGO_PKG_VERSION"));
    s.push_str(&crate::platform::detect().report());
    #[cfg(target_os = "macos")]
    if let Ok(o) = std::process::Command::new("/usr/bin/sw_vers").arg("-productVersion").output() {
        let _ = writeln!(s, "macOS: {}", String::from_utf8_lossy(&o.stdout).trim());
    }
    if let Some(m) = crate::platform::physical_memory() {
        let _ = writeln!(s, "physical memory: {:.1} GiB", m as f64 / (1u64 << 30) as f64);
    }
    match crate::gpu::installed() {
        None => {
            let _ = writeln!(s, "GPU backend: none (the model computes on the CPU: nothing to compare)");
        }
        Some(b) => {
            let _ = writeln!(
                s,
                "GPU backend: {}{}",
                b.name(),
                if crate::gpu::distrusted() {
                    " (out of use: it failed a self-check)"
                } else {
                    ""
                }
            );
            for l in b.diagnostics() {
                let _ = writeln!(s, "  {l}");
            }
        }
    }
    let i = e.info();
    let _ = writeln!(
        s,
        "model: {} {} ({}, {}), {:.2} GB{}, {} layers, on {}",
        i.model_type,
        i.path.display(),
        i.format,
        i.quant.as_str(),
        i.checkpoint_bytes as f64 / 1e9,
        if i.streamed_bytes > 0 {
            format!(" ({:.2} GB read per decoded token)", i.streamed_bytes as f64 / 1e9)
        } else {
            String::new()
        },
        i.layers,
        i.device
    );
    for l in unread_tensors(&i.path) {
        let _ = writeln!(s, "{l}");
    }
    let mut all = true;
    let mut compared = 0usize;
    let short = e.check_ids(PROMPT)?;
    // Past every backend's threshold for its prefill kernels (Metal: a chunk of 256 tokens).
    let mut long = Vec::new();
    while long.len() < 600 {
        long.extend_from_slice(&short);
    }
    for (what, ids, steps) in [("short prompt", &short, 4usize), ("long prompt", &long, 2)] {
        let t = std::time::Instant::now();
        let diffs = e.device_check(ids, steps)?;
        if diffs.is_empty() {
            continue;
        }
        compared += diffs.len();
        let _ = writeln!(
            s,
            "{what}: {} tokens, the last {steps} as decode steps, device then CPU in {:.2} s",
            ids.len(),
            t.elapsed().as_secs_f64()
        );
        for d in &diffs {
            all &= d.ok();
            let _ = writeln!(
                s,
                "  {:<6} position {:>4}: likeliest token {:>7} (device) {:>7} (CPU), {:.5} nats apart, largest logit difference {:.3}: {}",
                d.pass,
                d.pos,
                d.top.0,
                d.top.1,
                d.kl,
                d.max_abs,
                if d.ok() { "ok" } else { "DIFFERENT" }
            );
        }
    }
    for w in crate::gpu::warnings() {
        let _ = writeln!(s, "warning recorded: {w}");
    }
    let _ = writeln!(
        s,
        "verdict: {}",
        if crate::gpu::active().is_none() {
            "the model computes on the CPU"
        } else if compared == 0 {
            "the device ran none of this model's passes (no room on it now, or no device plan for this model): the model \
             computes on the CPU, nothing to compare"
        } else if all {
            "the device agrees with the CPU within rounding on every pass"
        } else {
            "the device does NOT compute this model as the CPU does: run with --device cpu and send this report"
        }
    );
    Ok((s, all))
}

/// The report's lines on the tensors of the GGUF model at `path` (every file of a split one)
/// that the loader does not read ([`crate::gguf::unnamed_tensors`]): a line with their count
/// per file, then every name, those inside a layer's namespace marked. Nothing for another
/// format, or when every tensor is read.
pub fn unread_tensors(path: &std::path::Path) -> Vec<String> {
    let mut out = Vec::new();
    if path.extension().is_none_or(|x| x != "gguf") {
        return out;
    }
    let Ok(files) = crate::gguf::split_files(path) else { return out };
    let Some(first) = files.first().and_then(|p| crate::gguf::header(p).ok()) else {
        return out;
    };
    if crate::gguf::own_names(&first) {
        return out;
    }
    let (arch, n_layers) = (first.arch().to_string(), first.n_layers());
    for f in &files {
        let Ok(h) = crate::gguf::header(f) else { continue };
        let names = crate::gguf::unnamed_tensors(&h, &arch, n_layers);
        if names.is_empty() {
            continue;
        }
        out.push(format!(
            "tensors not read: {} of {} in {}",
            names.len(),
            h.tensors.len(),
            f.file_name().and_then(|n| n.to_str()).unwrap_or("?")
        ));
        for n in names {
            let layer = crate::gguf::in_layer_namespace(&n, n_layers);
            out.push(format!("  {n}{}", if layer { " (in a layer: IGNORED WEIGHT)" } else { "" }));
        }
    }
    out
}

/// How many of [`PROMPT`]'s first tokens a load on `backend` feeds as decode steps and nothing
/// else, at most ([`compare_steps`]; None: the prompt as one pass and its last two tokens as
/// steps, Metal's check). CUDA: 3 (`OXINFER_GPU_CHECK_STEPS=N`, 0 for the prompt pass with two
/// steps). There the passes of a prompt run on kernels that round otherwise than the CPU's
/// prompt on purpose (f16 and int8 GEMMs, which move a routed model's choice of experts:
/// docs/platforms.md), so a prompt pass would compare two roundings; the decode steps are the
/// kernels that agree with the CPU's within their own rounding. It is also what keeps the
/// CPU's half of the check short: a pass of the whole sentence and two steps took a 27B dense
/// model 2.4 s on a DGX Spark, 1.0 s more than its load and first prompt without the check.
pub fn load_steps(backend: &str) -> Option<usize> {
    static ENV: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    let env = *ENV.get_or_init(|| std::env::var("OXINFER_GPU_CHECK_STEPS").ok().and_then(|v| v.parse().ok()));
    match env {
        Some(0) => None,
        Some(n) => Some(n),
        None => backend.starts_with("cuda").then_some(3),
    }
}

/// Whether a load's check may run its steps on `b` now, for a model of `weights` bytes
/// (`streamed`: read from storage as they are used, not held in memory). Always, on a backend that is not
/// CUDA. On CUDA the device's memory is every model's and every process's, and a model's first
/// step there takes what it needs of it: its weights' copy on a card with memory of its own,
/// its plans' buffers, the session's copies. Where that is not plainly free the step would
/// free idle sessions' copies, wait for running requests' as a server's requests do
/// ([`crate::gpu::decode::set_plan_room_wait`]) or spend the model's one wait before any
/// request came: the check is left out instead (the model's requests then take the room as
/// they always did, unchecked). Plainly free: the weights and an eighth more and 1 GiB on a
/// card with its own memory, 2 GiB on unified memory. A streamed checkpoint is left out too:
/// its steps read their experts from storage, on a model too large to have been measured
/// here. A check left out is said on stderr with its reason (one line a load): the model's
/// passes on the device are then unchecked.
pub fn room_at_load(b: &dyn crate::gpu::Backend, weights: u64, streamed: bool) -> bool {
    if !b.name().starts_with("cuda") {
        return true;
    }
    let trace = |why: String| eprintln!("[device self-check: left out, {why}]");
    #[cfg(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32"))))]
    if crate::cuda::plan_room_denied() {
        trace("the device has no room (set_plan_room)".into());
        return false;
    }
    if streamed {
        trace("the checkpoint is streamed from storage".into());
        return false;
    }
    let Some((free, _)) = b.device_memory() else { return true };
    let need = if b.prefers_mapped_weights() {
        2 << 30
    } else {
        weights + weights / 8 + (1 << 30)
    };
    if free < need {
        trace(format!(
            "{:.1} GiB free on the device where its steps may take {:.1}",
            free as f64 / (1u64 << 30) as f64,
            need as f64 / (1u64 << 30) as f64
        ));
        return false;
    }
    true
}

/// The bytes of the weights of the model at `path` as its files have them: a file (every part
/// of a split GGUF), or the weight files of a folder (`.safetensors`, `.gguf`, `.bin`). 0 for
/// a path that is not there. What a command-line run gives [`room_at_load`].
pub fn weights_on_disk(path: &std::path::Path) -> u64 {
    let len = |p: &std::path::Path| std::fs::metadata(p).map_or(0, |m| m.len());
    if path.is_dir() {
        let Ok(dir) = std::fs::read_dir(path) else { return 0 };
        return dir
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                p.extension()
                    .and_then(|x| x.to_str())
                    .is_some_and(|x| matches!(x, "safetensors" | "gguf" | "bin"))
            })
            .map(|p| len(&p))
            .sum();
    }
    match crate::gguf::split_files(path) {
        Ok(parts) => parts.iter().map(|p| len(p)).sum(),
        Err(_) => len(path),
    }
}

/// A load's rows for [`at_load`] on a model held directly (the CLI's), read from `path`
/// (`streamed`: from storage as it is used): `ids` are [`PROMPT`]'s (None under four
/// tokens), compared as the active backend's loads compare them ([`load_steps`]). None, and
/// nothing run, where the device has no plain room for the model's steps
/// ([`room_at_load`]), as an engine's load. (Until December 2026 a command-line run asked
/// for no room: beside a card another process held, Gemma 4 26B-A4B's check built what it
/// could of the plan, 260 MiB more on the card, compared nothing and took 0.49 s.)
pub fn load_rows<M: TextLm + ?Sized>(model: &M, ids: &[u32], chunk: usize, path: &std::path::Path, streamed: bool) -> Option<Vec<Diff>> {
    if ids.len() < 4 {
        return None;
    }
    let b = crate::gpu::active()?;
    if !room_at_load(b, weights_on_disk(path), streamed) {
        return None;
    }
    Some(match load_steps(b.name()) {
        Some(n) => compare_steps(model, &ids[..n.clamp(1, ids.len())], STEPS_BUDGET),
        None => compare(model, ids, chunk, 2),
    })
}

/// A sentence every tokenizer splits into a few tokens: the load check's prompt (its last two
/// tokens are fed as decode steps).
pub const PROMPT: &str = "The capital of France is Paris, and the capital of Italy is";

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn diff_tells_rounding_from_another_result() {
        let cpu: Vec<f32> = (0..64).map(|i| ((i * 37 % 64) as f32) * 0.25).collect();
        let same = diff("prompt", 3, &cpu, &cpu);
        assert!(same.ok() && same.kl == 0.0 && same.top.0 == same.top.1);
        // Rounding: every logit off by a few thousandths.
        let near: Vec<f32> = cpu
            .iter()
            .enumerate()
            .map(|(i, v)| v + if i % 2 == 0 { 0.004 } else { -0.004 })
            .collect();
        let d = diff("prompt", 3, &near, &cpu);
        assert!(d.ok() && d.kl < 1e-4, "{d:?}");
        // Another result: the rows of another position.
        let other: Vec<f32> = cpu.iter().rev().copied().collect();
        let d = diff("step", 4, &other, &cpu);
        assert!(!d.ok() && d.kl > 1.0 && d.top.0 != d.top.1, "{d:?}");
        // Not a number.
        let mut nan = cpu.clone();
        nan[5] = f32::NAN;
        let d = diff("step", 4, &nan, &cpu);
        assert!(!d.ok() && !d.finite && d.kl.is_infinite());
    }
}
