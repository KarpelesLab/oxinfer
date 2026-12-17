//! Inkling-2's prompt passes on Metal against the CPU's, layer by layer, on the tiny model.
//!
//! The device's prompt kernels (passes of more than 16 tokens) multiply operands rounded to
//! half precision; its decode kernels are float32 throughout. The tiny checkpoint sends each
//! token to 2 of 8 experts by a router of random weights, where a relative difference of
//! 1e-4 in a token's stream is enough to send it to another expert at some layer: its stream
//! then jumps by 0.2 to 0.6 of the scale, and the reply is another one (0.3 to 2.6 nats on
//! the log-probabilities). That is the tiny model's conditioning, not a fault of the
//! kernels, and this test holds the evidence:
//!
//! - the decode kernels, fed the same prompts 16 tokens a pass, agree with the CPU on every
//!   prompt (no jump, logits within 1e-3 nats);
//! - the CPU against itself, its input rows moved by a relative 1e-3, jumps as the prompt
//!   kernels do, and moved by 1e-6 it does not;
//! - the same checkpoint with every token through all 8 experts (nothing to route), on the
//!   prompt kernels: no jump on any prompt, logits within 0.05 nats;
//! - the routed model's streams on the prompt kernels, before a token's first jump, are
//!   within 3e-2 of the scale of the CPU's.
//!
//! Its own test binary: it installs the process-wide GPU backend.

#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

mod isolate;

use oxinfer::inkling::{Inkling2Config, Inkling2Model, Inkling2Session, KvCache, tiny};
use oxinfer::model::Quant;
use oxinfer::safetensors::ModelFiles;

fn toks(n: usize, seed: u32, below: u32) -> Vec<u32> {
    (0..n as u32).map(|i| (i * 37 + seed * 11 + 5) % below).collect()
}

fn logp(row: &[f32]) -> Vec<f32> {
    let m = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let lse = m + row.iter().map(|v| (v - m).exp()).sum::<f32>().ln();
    row.iter().map(|v| v - lse).collect()
}

fn far(a: &[f32], b: &[f32]) -> f32 {
    let (a, b) = (logp(a), logp(b));
    // (Over the reference's 4 most likely tokens.)
    let mut idx: Vec<usize> = (0..b.len()).collect();
    idx.sort_by(|&x, &y| b[y].total_cmp(&b[x]));
    idx[..4].iter().fold(0f32, |w, &i| w.max((a[i] - b[i]).abs()))
}

/// How a prompt is run.
#[derive(Clone, Copy, PartialEq, Debug)]
enum How {
    /// The CPU's float pass.
    Cpu,
    /// The CPU's, its input rows times `1 + eps * noise`.
    CpuEps(f32),
    /// The device's prompt kernels (one pass).
    Dev,
    /// The device's decode kernels (passes of 16 tokens).
    Dev16,
}

struct Run {
    /// `[layers][n * h]`.
    feats: Vec<Vec<f32>>,
    hidden: Vec<f32>,
    sess: Inkling2Session,
}

fn run(m: &Inkling2Model, how: How, ids: &[u32], layers: &[usize], x0: Option<&[f32]>) -> Run {
    let (n, h) = (ids.len(), m.cfg.hidden_size);
    let mut out = Run {
        feats: vec![Vec::new(); layers.len()],
        hidden: Vec::new(),
        sess: m.new_session(),
    };
    let noisy: Vec<f32> = match (how, x0) {
        (How::CpuEps(eps), Some(x)) => {
            let mut s = 0x9e37_79b9_7f4a_7c15u64;
            x.iter()
                .map(|v| {
                    s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    v * (1.0 + eps * ((s >> 40) as f32 / (1u64 << 23) as f32 - 1.0))
                })
                .collect()
        }
        _ => Vec::new(),
    };
    let mm: Vec<(usize, &[f32])> = noisy.chunks(h).enumerate().collect();
    let groups: Vec<&[usize]> = if layers.is_empty() { vec![&[]] } else { layers.chunks(8).collect() };
    let mut k0 = 0;
    for group in groups {
        let nf = group.len();
        let mut s = m.new_session();
        let mut f = Vec::new();
        let hidden = match how {
            How::Cpu | How::CpuEps(_) => oxinfer::gpu::on_cpu(|| m.forward_capture(&mut s, ids, &mm, group, &mut f)),
            How::Dev => m.forward_capture(&mut s, ids, &[], group, &mut f),
            How::Dev16 => {
                let mut hs = Vec::new();
                for c in ids.chunks(16) {
                    let mut fc = Vec::new();
                    hs.extend(m.forward_capture(&mut s, c, &[], group, &mut fc));
                    f.extend(fc);
                }
                hs
            }
        };
        if matches!(how, How::Dev | How::Dev16) {
            assert!(s.on_device(), "{how:?}: the pass of {n} tokens left the device");
        }
        for k in 0..nf {
            out.feats[k0 + k] = (0..n).flat_map(|ti| f[(ti * nf + k) * h..(ti * nf + k + 1) * h].to_vec()).collect();
        }
        k0 += nf;
        out.hidden = hidden;
        out.sess = s;
    }
    out
}

/// What a comparison of 60 prompts (10 lengths of 17 to 130 tokens, 6 seeds) found.
#[derive(Debug)]
struct Found {
    /// Prompts with a token whose stream is more than 5e-2 of the scale away at some layer.
    jumped: usize,
    /// The largest distance of a stream before a prompt's first jump, of the scale.
    before: f32,
    /// The largest distance of the logits (the prompt's last row and four steps after it)
    /// over the prompts without a jump, nats.
    quiet: f32,
}

fn compare(what: &str, m: &Inkling2Model, cpu: &Inkling2Model, how: How) -> Found {
    let h = m.cfg.hidden_size;
    let steps = m.cfg.steps().len();
    let layers: Vec<usize> = (0..=steps + 1).collect();
    let mut out = Found {
        jumped: 0,
        before: 0.0,
        quiet: 0.0,
    };
    let mut cases = 0;
    for n in [17usize, 24, 33, 40, 48, 64, 70, 81, 96, 130] {
        for seed in 20..26u32 {
            let ids = toks(n, seed, 200);
            let mut c = run(cpu, How::Cpu, &ids, &layers, None);
            let x0 = c.feats[0].clone();
            let (mdl, mut d) = match how {
                How::CpuEps(_) => (cpu, run(cpu, how, &ids, &layers, Some(&x0))),
                _ => (m, run(m, how, &ids, &layers, None)),
            };
            let mut first: Option<(usize, usize, f32)> = None;
            let mut before = 0f32;
            for (k, layer) in layers.iter().enumerate() {
                let scale = c.feats[k].iter().fold(0f32, |w, v| w.max(v.abs()));
                let mut worst = (0f32, 0usize);
                for ti in 0..n {
                    let a = &d.feats[k][ti * h..(ti + 1) * h];
                    let b = &c.feats[k][ti * h..(ti + 1) * h];
                    let r = a.iter().zip(b).fold(0f32, |w, (x, y)| w.max((x - y).abs())) / scale;
                    if r > worst.0 {
                        worst = (r, ti);
                    }
                }
                if worst.0 > 5e-2 && first.is_none() {
                    first = Some((*layer, worst.1, worst.0));
                }
                if first.is_none() {
                    before = before.max(worst.0);
                }
            }
            let on = |f: &dyn Fn() -> Vec<f32>| -> Vec<f32> {
                match how {
                    How::CpuEps(_) => oxinfer::gpu::on_cpu(f),
                    _ => f(),
                }
            };
            let l0 = far(
                &on(&|| mdl.logits(&d.hidden[(n - 1) * h..], 1)),
                &oxinfer::gpu::on_cpu(|| cpu.logits(&c.hidden[(n - 1) * h..], 1)),
            );
            // Four steps after it, the same tokens to both.
            let mut after = 0f32;
            for &t in &toks(4, seed + 50, 200) {
                let a = match how {
                    How::CpuEps(_) => oxinfer::gpu::on_cpu(|| mdl.forward(&mut d.sess, &[t])),
                    _ => mdl.forward(&mut d.sess, &[t]),
                };
                let b = oxinfer::gpu::on_cpu(|| cpu.forward(&mut c.sess, &[t]));
                after = after.max(far(&a, &b));
            }
            cases += 1;
            out.before = out.before.max(before);
            if let Some((layer, token, r)) = first {
                out.jumped += 1;
                if std::env::var_os("OXINFER_TEST_VERBOSE").is_some() {
                    eprintln!(
                        "{what}: {n} tokens, seed {seed}: token {token} is {r:.2} of the scale away entering layer {layer}; logits {l0:.3}, {after:.3} nats"
                    );
                }
            } else {
                out.quiet = out.quiet.max(l0.max(after));
            }
        }
    }
    eprintln!(
        "[{what}: {cases} prompts; {} with a token's stream more than 5e-2 of the scale from the CPU's at some layer; streams before that within {:.1e}; the others' logits within {:.4} nats]",
        out.jumped, out.before, out.quiet
    );
    out
}

#[test]
fn inkling_prompt_kernels_differ_from_the_cpu_by_routes_alone() {
    let Ok(Some(_)) = oxinfer::gpu::init(oxinfer::platform::detected(), oxinfer::platform::DevicePref::Auto) else {
        eprintln!("[no GPU backend: skipped]");
        return;
    };
    let base = oxinfer::testdir::path("ink-prompt-metal");
    let _ = std::fs::remove_dir_all(&base);
    let load = |dir: &std::path::Path| {
        let files: &'static ModelFiles = Box::leak(Box::new(ModelFiles::open(dir, true).unwrap()));
        let mut m = Inkling2Model::load(Inkling2Config::load(dir).unwrap(), files, Quant::Bf16).unwrap();
        // (Float caches on both sides: the comparison is of the kernels.)
        m.kv = KvCache::F32;
        m
    };
    let routed = base.join("routed");
    tiny::write_tiny_metal_wide(&routed, 6).unwrap();
    let (m, cpu) = (load(&routed), load(&routed));

    let steps = compare("decode kernels, 16 tokens a pass", &m, &cpu, How::Dev16);
    assert!(steps.jumped == 0 && steps.before < 1e-3 && steps.quiet < 1e-3, "{steps:?}");

    let prompt = compare("prompt kernels", &m, &cpu, How::Dev);
    assert!(prompt.before < 3e-2, "{prompt:?}");

    let moved = compare("the CPU, its input rows moved by 1e-3", &cpu, &cpu, How::CpuEps(1e-3));
    assert!(
        moved.jumped > 0,
        "the tiny model's routes hold under a difference of 1e-3: {moved:?}"
    );
    let still = compare("the CPU, its input rows moved by 1e-6", &cpu, &cpu, How::CpuEps(1e-6));
    assert!(still.jumped == 0 && still.quiet < 1e-2, "{still:?}");

    let unrouted = base.join("unrouted");
    tiny::write_tiny_metal_unrouted(&unrouted, 6).unwrap();
    let (m, cpu) = (load(&unrouted), load(&unrouted));
    let all = compare("prompt kernels, every token through all 8 experts", &m, &cpu, How::Dev);
    assert!(all.jumped == 0 && all.before < 2e-2 && all.quiet < 0.05, "{all:?}");
    std::fs::remove_dir_all(&base).ok();
}
