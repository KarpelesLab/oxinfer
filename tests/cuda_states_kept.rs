//! Recurrent states that batched decode steps leave on a discrete CUDA card
//! (`gpu::decode::Row::states_lazy`: the server's concurrent requests on a Qwen3.5 / Qwen4
//! model no longer bring every session's Gated DeltaNet states down each step), on the tiny
//! Qwen3.5 and Qwen4: everything on the host that reads or writes a session's states gets them
//! as one-token steps leave them. Sessions stepped together, with between the steps
//!
//! - a checkpoint taken and gone back to (`QwenSession::checkpoint`, `cut_to`),
//! - a clone that decodes on (a snapshot of the session),
//! - a step on the CPU (`gpu::set_decode(Some(false))`),
//! - a one-token step on the device (another plan takes the session),
//!
//! give, bit for bit, the logits of sessions that did the same with one-token steps only, whose
//! states come down after every step. Skipped without an NVIDIA GPU unless
//! OXINFER_REQUIRE_CUDA=1; on a unified-memory device the states are the host's in place and the
//! test checks the same equalities with nothing kept.
//!
//! Its own test binary: it installs the process-wide GPU backend.

#![cfg(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32"))))]

mod isolate;

use oxinfer::model::Quant;
use oxinfer::qwen::{QwenModel, QwenSession};
use oxinfer::safetensors::ModelFiles;

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn argmax(v: &[f32]) -> u32 {
    oxinfer::sampler::argmax(v)
}

const ROWS: usize = 4;

/// What the host does with session 0 to 3 before step `step` (the same in both runs).
#[derive(Clone, Copy, PartialEq)]
enum Host {
    Nothing,
    /// Session 0: a checkpoint here.
    Checkpoint,
    /// Session 0: back to the checkpoint (the tokens since run again).
    GoBack,
    /// Session 1: replaced by a clone of itself.
    Clone,
    /// Session 2: its token of this step on the CPU.
    CpuStep,
    /// Session 3: its token of this step as a one-token step on the device.
    OneStep,
}

fn plan(step: usize) -> Host {
    match step {
        3 => Host::Checkpoint,
        5 => Host::Clone,
        7 => Host::CpuStep,
        9 => Host::GoBack,
        11 => Host::OneStep,
        13 => Host::CpuStep,
        _ => Host::Nothing,
    }
}

/// Runs the scenario: `together` steps the sessions as rows of one step, else one after the
/// other. Every step's logits per session, and the most sessions whose states were on the
/// device only.
fn run(m: &QwenModel, together: bool) -> (Vec<Vec<Vec<u32>>>, usize) {
    let mut sess: Vec<QwenSession> = Vec::new();
    let mut toks: Vec<u32> = Vec::new();
    for i in 0..ROWS {
        let prompt: Vec<u32> = (0..5 + 4 * i as u32).map(|j| (j * 97 + 13 * i as u32 + 5) % 256).collect();
        let mut s = m.new_session();
        toks.push(argmax(&m.forward(&mut s, &prompt)));
        sess.push(s);
    }
    let mut out = Vec::new();
    let mut kept = 0;
    // Session 0's tokens since its checkpoint.
    let mut since: Vec<u32> = Vec::new();
    let mut marked = None;
    for step in 0..16 {
        let host = plan(step);
        // The sessions that take this step's token in the common step.
        let mut live: Vec<usize> = (0..ROWS).collect();
        let mut logits: Vec<Vec<f32>> = vec![Vec::new(); ROWS];
        match host {
            Host::Nothing => {}
            Host::Checkpoint => {
                sess[0].checkpoint(4);
                marked = Some(sess[0].pos);
                since.clear();
            }
            Host::GoBack => {
                let at = marked.expect("a checkpoint");
                assert!(sess[0].has_checkpoint(at), "the checkpoint is kept");
                sess[0].cut_to(at).unwrap();
                // (What followed it, one token at a time: the session is where it was.)
                for &t in &since {
                    m.forward(&mut sess[0], &[t]);
                }
            }
            Host::Clone => sess[1] = sess[1].clone(),
            Host::CpuStep => {
                oxinfer::gpu::set_decode(Some(false));
                logits[2] = m.forward(&mut sess[2], &[toks[2]]);
                oxinfer::gpu::set_decode(None);
                live.retain(|&j| j != 2);
            }
            Host::OneStep => {
                logits[3] = m.forward(&mut sess[3], &[toks[3]]);
                live.retain(|&j| j != 3);
            }
        }
        since.push(toks[0]);
        let ts: Vec<u32> = live.iter().map(|&j| toks[j]).collect();
        let got: Vec<Vec<f32>> = if together {
            let before = QwenModel::gpu_row_steps();
            let mut refs: Vec<&mut QwenSession> = sess
                .iter_mut()
                .enumerate()
                .filter(|(j, _)| live.contains(j))
                .map(|(_, s)| s)
                .collect();
            let got = m.forward_batch(&mut refs, &ts);
            assert_eq!(
                QwenModel::gpu_row_steps(),
                before + 1,
                "step {step}: the device ran the rows as one step"
            );
            got
        } else {
            live.iter().zip(&ts).map(|(&j, &t)| m.forward(&mut sess[j], &[t])).collect()
        };
        kept = kept.max(oxinfer::cuda::states_on_device());
        for (&j, l) in live.iter().zip(got) {
            logits[j] = l;
        }
        for (j, l) in logits.iter().enumerate() {
            toks[j] = argmax(l);
        }
        out.push(logits.iter().map(|l| bits(l)).collect());
    }
    // The sessions go with their states on the device: nothing is left of them there.
    drop(sess);
    assert_eq!(oxinfer::cuda::states_on_device(), 0, "dropped sessions leave nothing kept");
    (out, kept)
}

#[test]
fn states_kept_on_the_device_reach_the_host_when_it_reads_them() {
    let plat = oxinfer::platform::detect();
    let pref = oxinfer::platform::DevicePref::Gpu(oxinfer::platform::GpuKind::Cuda);
    let Ok(Some(_)) = oxinfer::gpu::init(&plat, pref) else {
        assert!(
            !std::env::var("OXINFER_REQUIRE_CUDA").is_ok_and(|v| v == "1"),
            "the CUDA release check requires a working NVIDIA device"
        );
        eprintln!("no CUDA device: skipped");
        return;
    };
    let tmp = std::env::temp_dir().join(format!("oxinfer-cuda-states-kept-{}", std::process::id()));
    for name in ["dense", "moe", "qwen4"] {
        let dir = tmp.join(name);
        match name {
            "qwen4" => oxinfer::qwen::tiny::write_qwen4(&dir, false).unwrap(),
            _ => oxinfer::qwen::tiny::write(&dir, name == "moe", true).unwrap(),
        }
        let files = ModelFiles::open(&dir, true).unwrap();
        let m = QwenModel::load(oxinfer::config::QwenConfig::load(&dir).unwrap(), &files, Quant::Bf16).unwrap();
        let (alone, none) = run(&m, false);
        let (rows, kept) = run(&m, true);
        assert_eq!(none, 0, "{name}: one-token steps leave their states on the host");
        for (step, (a, r)) in alone.iter().zip(&rows).enumerate() {
            for (j, (a, r)) in a.iter().zip(r).enumerate() {
                assert!(a == r, "{name}: step {step}, session {j}: the logits differ from one-token steps'");
            }
        }
        eprintln!("{name}: {kept} sessions' states on the device at most");
        if std::env::var("OXINFER_CUDA_STATES_KEPT").is_ok_and(|v| v == "0")
            || std::env::var("OXINFER_CUDA_PINNED_STATES").is_ok_and(|v| v == "0")
        {
            assert_eq!(kept, 0, "{name}: switched off");
        } else if oxinfer::cuda::keeps_states() {
            assert_eq!(kept, ROWS, "{name}: a discrete card keeps every row's states");
        }
    }
    std::fs::remove_dir_all(&tmp).unwrap();
}
