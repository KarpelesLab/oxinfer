//! Batched decode steps (`TextLm::forward_batch`, the server's concurrent requests) against
//! one-token steps: milliseconds a step for 1, 2, 4 and 8 sessions of a Qwen3 / Llama model (or
//! Qwen3.5 / 3.8, Qwen4). A line says so when the device ran batched steps one session after
//! the other instead of as the rows of one step.
//!
//! `cargo run --release --example rows_bench -- MODEL.gguf [steps] [rows,...]`
//! (`OXINFER_BATCH_FAST=1`: the fast kernels for 5+ rows, or from the backend's own count;
//! `OXINFER_BATCH_FAST=0`: the exact kernels also where the backend prefers the fast ones.
//! `ROWS_CHECK=1`: every batched step also as one-token steps of clones of the sessions, with
//! the rows' tokens that differ, the largest logit difference and the mean KL divergence of the
//! two next-token distributions; the timings then mean nothing.)
//! `OXINFER_ROWS_SERIAL=1`: run each session separately, including in streaming benchmarks.
//! `OXINFER_ROWS_QUANT=q8`: quantize native weights at load time. Also takes `q4`
//! and `bf16` (default). GGUF weights keep their stored format.
//! `OXINFER_ROWS_CPU=1`: on the CPU. `OXINFER_ROWS_PROFILE=1`: the profile of the steps.
//! `OXINFER_ROWS_STREAM=GB`: the model streamed (`--stream --cache-budget-gb GB`, 8 reader
//! threads; on a device, streamed decoding forced on); with `OXINFER_ROWS_STREAM_KEEP=1` its
//! streamed units are left in the page cache after use (read in place every step, nothing read
//! from storage once they are in: what the device's kernels over the mapped pages cost).
//! `OXINFER_ROWS_EXPERT_MB=N`: set the streamed expert budget, or the
//! host cold-expert cache of a split LookAtMyQuant pack, in MiB.
//! `OXINFER_ROWS_CORPUS=FILE`: tokenize a UTF-8 file and take prompts
//! from evenly spaced offsets. Prompts wrap at the end of the corpus.
//! `OXINFER_ROWS_CTX=N`: sessions of N tokens instead of 137. `OXINFER_ROWS_KV=f16`: half KV
//! caches (`kv_cache=f16`), which Qwen-family models keep on the CPU only: with
//! `OXINFER_ROWS_CPU=1` (on a device the run stops with a line that says so).

use oxinfer::platform::DevicePref;
use oxinfer::safetensors::ModelFiles;
use std::path::Path;
use std::time::Instant;

/// Keep offsets in the original corpus. Repeating the corpus before
/// spacing the prompts can give every session the same starting token.
fn corpus_prompt(ids: &[u32], slot: usize, width: usize, ctx: usize) -> Vec<u32> {
    let offset = slot * ids.len() / width;
    ids[offset..].iter().chain(ids.iter().cycle()).take(ctx).copied().collect()
}

#[test]
fn prompts_start_at_distinct_offsets_and_wrap() {
    let ids = [0, 1, 2, 3, 4, 5, 6, 7];
    assert_eq!(corpus_prompt(&ids, 0, 4, 3), [0, 1, 2]);
    assert_eq!(corpus_prompt(&ids, 2, 4, 3), [4, 5, 6]);
    assert_eq!(corpus_prompt(&ids, 3, 4, 3), [6, 7, 0]);
    assert_eq!(corpus_prompt(&ids[..2], 1, 2, 6), [1, 0, 1, 0, 1, 0]);
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let path = Path::new(&args[1]);
    let steps: usize = args.get(2).and_then(|v| v.parse().ok()).unwrap_or(32);
    let counts: Vec<usize> = args
        .get(3)
        .map_or("1,2,4,8".into(), String::clone)
        .split(',')
        .map(|v| v.parse().unwrap())
        .collect();
    // `OXINFER_ROWS_KV`: checked before the model is read (a 27B file takes a minute).
    let on_cpu = std::env::var_os("OXINFER_ROWS_CPU").is_some();
    let kv_half = match std::env::var("OXINFER_ROWS_KV").as_deref() {
        Err(_) | Ok("f32") => false,
        Ok("f16") if on_cpu => true,
        Ok("f16") => {
            eprintln!("OXINFER_ROWS_KV=f16: Qwen-family models keep half caches on the CPU only, add OXINFER_ROWS_CPU=1");
            std::process::exit(2);
        }
        Ok(v) => {
            eprintln!("OXINFER_ROWS_KV={v}: f16 or f32");
            std::process::exit(2);
        }
    };
    if let Ok(v) = std::env::var("OXINFER_BATCH_FAST") {
        oxinfer::batch::set_fast(v != "0");
    }
    // `OXINFER_ROWS_CPU=1`: the CPU kernels (no device).
    if !on_cpu {
        let plat = oxinfer::platform::detect();
        oxinfer::gpu::init(&plat, DevicePref::Auto).unwrap().expect("a GPU");
    }
    let quant = std::env::var("OXINFER_ROWS_QUANT").unwrap_or_else(|_| "bf16".into());
    let quant = oxinfer::model::Quant::parse(&quant).expect("OXINFER_ROWS_QUANT: bf16, q8 or q4");
    let mut files = ModelFiles::open(path, false).unwrap();
    let expert_mb = std::env::var("OXINFER_ROWS_EXPERT_MB")
        .ok()
        .map(|s| s.parse::<usize>().expect("OXINFER_ROWS_EXPERT_MB: MiB"));
    if files.lamq().is_some() {
        oxinfer::lamq::configure(&mut files, None, expert_mb).unwrap();
    } else if expert_mb.is_some() && std::env::var_os("OXINFER_ROWS_STREAM").is_none() {
        panic!("OXINFER_ROWS_EXPERT_MB needs OXINFER_ROWS_STREAM or a split LookAtMyQuant pack");
    }
    let cold = files.lamq().and_then(|p| p.cold());
    let cfg = oxinfer::config::QwenConfig::load(path).unwrap();
    let mut model = oxinfer::qwen::QwenModel::load(cfg, &files, quant).unwrap();
    if let Err(e) = model.set_kv_half(kv_half) {
        // (A model whose attention reads its caches other ways.)
        eprintln!("OXINFER_ROWS_KV=f16: {e:#}");
        std::process::exit(2);
    }
    // `OXINFER_ROWS_STREAM=GB`: streamed, as `--stream --cache-budget-gb GB --stream-threads 8`.
    let streamer = std::env::var("OXINFER_ROWS_STREAM").ok().map(|gb| {
        let gb: f64 = gb.parse().expect("OXINFER_ROWS_STREAM: gigabytes");
        let mut opts = oxinfer::stream::StreamOptions::default();
        opts.cache_budget = Some((gb * 1e9) as u64);
        opts.part_cache_bytes = expert_mb.map(|mb| (mb as u64).checked_mul(1 << 20).expect("expert budget too large"));
        opts.io_threads = 8;
        opts.evict = std::env::var_os("OXINFER_ROWS_STREAM_KEEP").is_none();
        oxinfer::gpu::set_stream_decode(Some(!on_cpu));
        let s = oxinfer::stream::attach_qwen(&mut model, None, &[&files], 0, opts).unwrap();
        let p = s.plan();
        let streamed: u64 = p.units.iter().filter(|u| !u.2).map(|u| u.1).sum();
        println!(
            "streamed: {} of {} units resident ({:.2} GB), {:.2} GB streamed per pass",
            p.units.iter().filter(|u| u.2).count(),
            p.units.len(),
            p.resident_bytes as f64 / 1e9,
            streamed as f64 / 1e9
        );
        s
    });
    let check = std::env::var_os("ROWS_CHECK").is_some();
    let mut alone: Vec<Vec<f32>> = Vec::new();
    // `OXINFER_ROWS_CTX=N`: sessions of N tokens (137 by default).
    let ctx: u32 = std::env::var("OXINFER_ROWS_CTX").ok().and_then(|v| v.parse().ok()).unwrap_or(137);
    let corpus = std::env::var_os("OXINFER_ROWS_CORPUS").map(|file| {
        let text = std::fs::read_to_string(file).expect("read prompt corpus");
        let tok = oxinfer::engine::load_tokenizer(path).expect("load tokenizer");
        let tokens = tok.encode(text.as_str(), false).expect("tokenize prompt corpus");
        let ids = tokens.get_ids();
        assert!(!ids.is_empty(), "the prompt corpus has no tokens");
        ids.to_vec()
    });
    assert!(
        ctx > 0 && steps > 0 && !counts.contains(&0),
        "context, steps and batch widths must be positive"
    );
    for &b in &counts {
        let mut sess: Vec<_> = (0..b)
            .map(|i| {
                let mut s = model.new_session();
                if let Some(ids) = &corpus {
                    let prompt = corpus_prompt(ids, i, b, ctx as usize);
                    model.forward(&mut s, &prompt);
                } else {
                    let p: Vec<u32> = (0..ctx).map(|j| (j * 97 + 13 * i as u32 + 5) % 30000).collect();
                    model.forward(&mut s, &p);
                }
                s
            })
            .collect();
        let mut toks: Vec<u32> = (0..b as u32).map(|i| 100 + i).collect();
        let mut best = f64::MAX;
        let mut total = 0.0;
        // (Every timed step: the slow ones are counted at the end.)
        let mut times: Vec<f64> = Vec::with_capacity(steps);
        // (tokens that differ, largest logit difference, sum of KL, rows compared)
        let mut diff = (0usize, 0f32, 0f64, 0usize);
        let profile = std::env::var_os("OXINFER_ROWS_PROFILE").is_some();
        let serial = std::env::var_os("OXINFER_ROWS_SERIAL").is_some();
        let mut before = None;
        let mut cold_before = None;
        let mut faults0 = None;
        let rows0 = oxinfer::qwen::QwenModel::gpu_row_steps();
        for step in 0..steps + 2 {
            if step == 2 && !check {
                before = streamer.as_ref().map(|s| s.stats());
                cold_before = cold.as_ref().map(|s| s.stats());
            }
            if profile && step == 2 {
                oxinfer::prof::reset();
                faults0 = minor_faults();
            }
            if check && b > 1 {
                for (s, &t) in sess.iter().zip(&toks) {
                    let mut c = s.clone();
                    alone.push(model.forward(&mut c, &[t]));
                }
            }
            let t0 = Instant::now();
            let ls = if b == 1 || serial {
                sess.iter_mut().zip(&toks).map(|(s, &t)| model.forward(s, &[t])).collect()
            } else {
                let mut refs: Vec<&mut _> = sess.iter_mut().collect();
                model.forward_batch(&mut refs, &toks)
            };
            let dt = t0.elapsed().as_secs_f64() * 1e3;
            if step >= 2 {
                best = best.min(dt);
                total += dt;
                times.push(dt);
            }
            toks = ls.iter().map(|l| oxinfer::sampler::argmax(l)).collect();
            for (l, a) in ls.iter().zip(alone.drain(..)) {
                let lsm = |v: &[f32]| -> Vec<f64> {
                    let m = v.iter().fold(f32::MIN, |m, &x| m.max(x)) as f64;
                    let z = v.iter().map(|&x| (x as f64 - m).exp()).sum::<f64>().ln() + m;
                    v.iter().map(|&x| x as f64 - z).collect()
                };
                let (pa, pb) = (lsm(&a), lsm(l));
                diff.0 += usize::from(oxinfer::sampler::argmax(&a) != oxinfer::sampler::argmax(l));
                diff.1 = a.iter().zip(l).fold(diff.1, |m, (x, y)| m.max((x - y).abs()));
                diff.2 += pa.iter().zip(&pb).map(|(x, y)| x.exp() * (x - y)).sum::<f64>();
                diff.3 += 1;
            }
        }
        let as_rows = oxinfer::qwen::QwenModel::gpu_row_steps() - rows0;
        if b > 1 && !on_cpu && as_rows < steps as u64 + 2 {
            println!(
                "{b} rows: {as_rows} of {} steps ran as rows of one device step, the others one session after the other",
                steps + 2
            );
        }
        // (A discrete CUDA card: the sessions whose recurrent states the steps left on it.)
        #[cfg(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32"))))]
        if b > 1 && oxinfer::cuda::states_on_device() > 0 {
            println!(
                "{b} rows: {} sessions' recurrent states stayed on the device",
                oxinfer::cuda::states_on_device()
            );
        }
        if let (Some(s), Some(before)) = (&streamer, before) {
            let delta = s.stats() - before;
            println!(
                "{b} sessions: {:.1} streamed units, {:.1} expert requests, {:.1} MiB read per timed step",
                delta.units as f64 / steps as f64,
                delta.parts as f64 / steps as f64,
                delta.bytes_read as f64 / (1048576.0 * steps as f64),
            );
            if delta.parts > 0 {
                println!(
                    "{b} sessions: {} of {} expert requests hit the cache",
                    delta.parts_cached, delta.parts
                );
            }
        }
        if let (Some(store), Some(before)) = (&cold, cold_before) {
            let after = store.stats();
            let hits = after.hits - before.hits;
            let misses = after.misses - before.misses;
            let mib = (after.bytes_read - before.bytes_read) as f64 / (1048576.0 * steps as f64);
            println!("{b} sessions: {hits} cold expert hits, {misses} misses, {mib:.1} MiB read per timed step");
        }
        if diff.3 > 0 {
            println!(
                "{b} rows against one-token steps: {} of {} tokens differ, largest logit difference {:.3e}, mean KL {:.3e}",
                diff.0,
                diff.3,
                diff.1,
                diff.2 / diff.3 as f64
            );
        }
        if profile {
            oxinfer::prof::report(total / 1e3, steps);
            if let (Some(a), Some(b)) = (faults0, minor_faults()) {
                eprintln!("  {:.0} minor page faults a step", (b - a) as f64 / steps as f64);
            }
        }
        println!(
            "{b} rows: {:.2} ms a step (best {best:.2}), {:.1} tok/s",
            total / steps as f64,
            b as f64 * 1e3 * steps as f64 / total
        );
        // Steps far from the others (another process on the device or the cores, a buffer
        // made in a step): how many took four times the median or more, and the slowest.
        times.sort_by(f64::total_cmp);
        let median = times[times.len() / 2];
        let slow = times.iter().filter(|&&t| t >= 4.0 * median).count();
        if slow > 0 {
            println!(
                "{b} rows: {slow} of {steps} steps took 4 times the median ({median:.2} ms) or more, the slowest {:.1} ms",
                times[times.len() - 1]
            );
        }
    }
    if streamer.is_some() {
        model.set_stream(None);
    }
    drop(streamer);
}

/// The process's minor page faults so far (Linux: field 10 of `/proc/self/stat`): memory the
/// allocator took from the system again, to be zeroed and mapped page by page.
fn minor_faults() -> Option<u64> {
    let stat = std::fs::read_to_string("/proc/self/stat").ok()?;
    // (The command name, in parentheses, may hold spaces.)
    stat.rsplit_once(')')?.1.split_whitespace().nth(7)?.parse().ok()
}
