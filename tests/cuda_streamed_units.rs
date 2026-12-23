//! Streamed units in CUDA decode plans (`oxinfer::cuda::stream_units`), on the tiny Qwen3 (dense
//! and MoE) as GGUF files (aligned data, read in place) of a few formats, and as a bf16
//! safetensors folder whose header leaves the data 8 bytes off 16:
//!
//! - on a unified-memory device whose GPU walks the host's page tables (a DGX Spark's GB10), a
//!   model streamed from storage gets a decode plan: its layers that are not resident are read
//!   in place from the mapped file's pages, each entered before its kernels launch and left
//!   once they ran, and a MoE layer's routed experts are the parts of its unit the step's tokens
//!   chose (the routing read back before the experts' kernels). Its one-token steps give the
//!   logits of the same model held in memory, bit for bit (the same kernels over the same
//!   bytes), with no resident layer and with half of them resident; so do its batched rows
//!   (several sessions as the rows of one step of the exact multi-token plan);
//! - on a card with memory of its own the plan is declined (each streamed layer would cross
//!   the bus every token): the model decodes on the host, as before.
//!
//! Skipped without an NVIDIA GPU. Its own test binary: it installs the process-wide GPU
//! backend.

#![cfg(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32"))))]

mod isolate;

use oxinfer::model::Quant;
use oxinfer::qwen::{QwenModel, QwenSession};
use oxinfer::safetensors::ModelFiles;
use oxinfer::stream::StreamOptions;
use std::path::Path;

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn argmax(v: &[f32]) -> u32 {
    oxinfer::sampler::argmax(v)
}

/// `prompt` one token at a time, then `steps` greedy steps: every row of logits.
fn steps(m: &QwenModel, s: &mut QwenSession, prompt: &[u32], steps: usize) -> Vec<Vec<f32>> {
    let mut out: Vec<Vec<f32>> = prompt.iter().map(|&t| m.forward(s, &[t])).collect();
    for _ in 0..steps {
        let t = argmax(out.last().unwrap());
        out.push(m.forward(s, &[t]));
    }
    out
}

/// The prompts of [`rows`], one a session.
fn row_prompts() -> Vec<Vec<u32>> {
    (0..3u32)
        .map(|r| (0..6 + 3 * r).map(|j| (j * 31 + 7 * r + 11) % 256).collect())
        .collect()
}

/// `p` one token at a time into `s`: the greedy token after it.
fn prompt_last(m: &QwenModel, s: &mut QwenSession, p: &[u32]) -> u32 {
    let mut l = Vec::new();
    for &t in p {
        l = m.forward(s, &[t]);
    }
    argmax(&l)
}

/// Three sessions, each its prompt one token at a time, then `steps` greedy steps of the three
/// as the rows of one batched step (`forward_batch`): every row's logits of every batched step.
fn rows(m: &QwenModel, steps: usize) -> Vec<Vec<Vec<f32>>> {
    let prompts = row_prompts();
    let mut ss: Vec<QwenSession> = prompts.iter().map(|_| m.new_session()).collect();
    let mut last: Vec<u32> = ss.iter_mut().zip(&prompts).map(|(s, p)| prompt_last(m, s, p)).collect();
    let mut out = Vec::new();
    for _ in 0..steps {
        let mut refs: Vec<&mut QwenSession> = ss.iter_mut().collect();
        let l = m.forward_batch(&mut refs, &last);
        last = l.iter().map(|r| argmax(r)).collect();
        out.push(l);
    }
    out
}

/// The same as [`rows`] with each session stepped alone (one-token steps): the reference.
fn rows_alone(m: &QwenModel, steps: usize) -> Vec<Vec<Vec<f32>>> {
    let prompts = row_prompts();
    let mut ss: Vec<QwenSession> = prompts.iter().map(|_| m.new_session()).collect();
    let mut last: Vec<u32> = ss.iter_mut().zip(&prompts).map(|(s, p)| prompt_last(m, s, p)).collect();
    let mut out = Vec::new();
    for _ in 0..steps {
        let l: Vec<Vec<f32>> = ss.iter_mut().zip(&last).map(|(s, &t)| m.forward(s, &[t])).collect();
        last = l.iter().map(|r| argmax(r)).collect();
        out.push(l);
    }
    out
}

fn load<'f>(dir: &Path, files: &'f ModelFiles) -> QwenModel<'f> {
    QwenModel::load(oxinfer::config::QwenConfig::load(dir).unwrap(), files, Quant::Bf16).unwrap()
}

/// `dir` (a GGUF file or a safetensors folder) held in memory and streamed with no resident
/// layer and with half of them: the streamed one-token steps and batched rows are the held
/// model's, bit for bit, where the device reads the host's pages.
fn family(name: &str, dir: &Path) {
    let prompt: Vec<u32> = (0..24u32).map(|j| (j * 97 + 5) % 256).collect();
    // The model held in memory: the reference.
    let held = ModelFiles::open(dir, true).unwrap();
    let r = load(dir, &held);
    assert!(r.gpu_decode_available(), "{name}: no decode plan held in memory");
    let mut rs = r.new_session();
    let want = steps(&r, &mut rs, &prompt, 8);
    drop(rs);
    let want_rows = rows_alone(&r, 6);
    drop(r);

    let size: u64 = if dir.is_dir() {
        std::fs::read_dir(dir).unwrap().map(|e| e.unwrap().metadata().unwrap().len()).sum()
    } else {
        std::fs::metadata(dir).unwrap().len()
    };
    for resident in [None, Some(size / 2)] {
        let what = format!("{name}, {} resident", if resident.is_some() { "half" } else { "nothing" });
        // (Mapped: streaming reads the files' pages.)
        let files = ModelFiles::open(dir, false).unwrap();
        let mut m = load(dir, &files);
        let mut opts = StreamOptions::default();
        opts.resident_bytes = resident;
        let s = oxinfer::stream::attach_qwen(&mut m, None, &[&files], 0, opts).unwrap();
        let units = &s.plan().units;
        let kept = units.iter().filter(|u| u.2).count();
        assert!(kept < units.len(), "{what}: nothing streams");
        let plan = m.gpu_decode_available();
        eprintln!("{what}: {kept} of {} units resident, a decode plan: {plan}", units.len());
        assert_eq!(
            plan,
            oxinfer::cuda::stream_units(),
            "{what}: streamed units where the device reads the host's pages, declined elsewhere"
        );
        let parts0 = s.stats().parts;
        let mut ms = m.new_session();
        let got = steps(&m, &mut ms, &prompt, 8);
        drop(ms);
        let before = QwenModel::gpu_row_steps();
        let got_rows = rows(&m, 6);
        let batched = QwenModel::gpu_row_steps() - before;
        // (The device's steps entered the experts they routed to: the streamer read them.)
        let parts = s.stats().parts - parts0;
        if plan {
            assert_eq!(parts > 0, name.contains("moe"), "{what}: {parts} experts entered");
            for (i, (a, b)) in got.iter().zip(&want).enumerate() {
                assert!(bits(a) == bits(b), "{what}: step {i}: not the held model's bits");
            }
            assert_eq!(batched, 6, "{what}: the rows were not the device plan's");
            for (i, (a, b)) in got_rows.iter().zip(&want_rows).enumerate() {
                for (r, (x, y)) in a.iter().zip(b).enumerate() {
                    assert!(
                        bits(x) == bits(y),
                        "{what}: batched step {i}, row {r}: not the held model's one-token bits"
                    );
                }
            }
        } else {
            // (The host's steps: within rounding of the device's.)
            assert!(got.iter().all(|l| l.iter().all(|x| x.is_finite())), "{what}");
            assert!(got_rows.iter().flatten().all(|l| l.iter().all(|x| x.is_finite())), "{what}");
        }
        m.set_stream(None);
        drop((m, s));
    }
}

fn gpu() -> bool {
    let plat = oxinfer::platform::detect();
    let pref = oxinfer::platform::DevicePref::Gpu(oxinfer::platform::GpuKind::Cuda);
    let Ok(Some(_)) = oxinfer::gpu::init(&plat, pref) else {
        eprintln!("no CUDA device: skipped");
        return false;
    };
    // (Streamed MoE models otherwise time their first steps on the host too.)
    oxinfer::gpu::set_stream_decode(Some(true));
    true
}

#[test]
fn streamed_layers_decode_in_place_where_the_device_reads_host_pages() {
    if !gpu() {
        return;
    }
    let base = oxinfer::testdir::path("cuda-streamed-units");
    let _ = std::fs::remove_dir_all(&base);
    let dir = base.join("qwen3");
    oxinfer::qwen::tiny::write_dense_device(&dir, false).unwrap();
    use oxinfer::ggml::GgmlType;
    for (name, kind) in [("q8_0", GgmlType::Q8_0), ("q4_k", GgmlType::Q4_K), ("bf16", GgmlType::BF16)] {
        let gguf = base.join(format!("tiny-qwen3-{name}.gguf"));
        oxinfer::qwen::tiny::write_qwen3_gguf(&dir, &gguf, &|t, _| (t.starts_with("blk.") && !t.contains("norm")).then_some(kind)).unwrap();
        family(&format!("qwen3 {name}"), &gguf);
    }
    std::fs::remove_dir_all(&base).ok();
}

/// Qwen3 MoE (16 experts, 4 a token, routed in two of its three layers): each routed layer's
/// experts are on-demand parts of its unit, entered by the experts a step's tokens chose.
#[test]
fn streamed_experts_decode_in_place_where_the_device_reads_host_pages() {
    if !gpu() {
        return;
    }
    let base = oxinfer::testdir::path("cuda-streamed-experts");
    let _ = std::fs::remove_dir_all(&base);
    let dir = base.join("qwen3-moe");
    oxinfer::qwen::tiny::write_qwen3_moe(&dir).unwrap();
    use oxinfer::ggml::GgmlType;
    // (Q4_K takes rows of 256: the experts' down matrices, of 128, as Q8_0.)
    for (name, q4) in [("q8_0", false), ("q4_k", true)] {
        let kind = |t: &str| {
            if q4 && !t.contains("ffn_down_exps") {
                GgmlType::Q4_K
            } else {
                GgmlType::Q8_0
            }
        };
        let gguf = base.join(format!("tiny-qwen3-moe-{name}.gguf"));
        oxinfer::qwen::tiny::write_qwen3_moe_gguf(&dir, &gguf, &|t, _| {
            (t.starts_with("blk.") && !t.contains("norm") && !t.contains("gate_inp")).then(|| kind(t))
        })
        .unwrap();
        family(&format!("qwen3 moe {name}"), &gguf);
    }
    std::fs::remove_dir_all(&base).ok();
}

/// Rewrites the safetensors file `path` with its header padded (spaces, as the format allows)
/// so that the tensor data starts `off` bytes past a 16-byte boundary.
fn pad_header(path: &Path, off: usize) {
    let b = std::fs::read(path).unwrap();
    let n = u64::from_le_bytes(b[..8].try_into().unwrap()) as usize;
    let mut head = b[8..8 + n].to_vec();
    while (8 + head.len()) % 16 != off {
        head.push(b' ');
    }
    let mut out = (head.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(&head);
    out.extend_from_slice(&b[8 + n..]);
    std::fs::write(path, out).unwrap();
}

/// The tiny dense Qwen3 as a bf16 safetensors folder whose header leaves the data 8 bytes off 16
/// (and, as a check of the padding, 0 off): its matrices are read in place, in 8-byte halves
/// where the kernels take 16 bytes otherwise.
#[test]
fn streamed_bf16_safetensors_8_bytes_off_decode_in_place() {
    if !gpu() {
        return;
    }
    let base = oxinfer::testdir::path("cuda-streamed-bf16-off");
    let _ = std::fs::remove_dir_all(&base);
    for off in [8, 0] {
        let dir = base.join(format!("qwen3-off{off}"));
        oxinfer::qwen::tiny::write_dense_device(&dir, false).unwrap();
        let st = dir.join("model.safetensors");
        pad_header(&st, off);
        let n = u64::from_le_bytes(std::fs::read(&st).unwrap()[..8].try_into().unwrap()) as usize;
        assert_eq!((8 + n) % 16, off);
        family(&format!("qwen3 bf16 safetensors, data {off} bytes off 16"), &dir);
    }
    std::fs::remove_dir_all(&base).ok();
}
