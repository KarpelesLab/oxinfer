//! Inkling-2's passes of several tokens on CUDA against its one-token passes, bit for bit
//! (`tests/inkling_exact_metal.rs` on the CUDA engine, `src/inkling_cuda.rs`): speculative
//! decoding (a block drafter, prompt lookup) verifies its drafts in one pass and promises the
//! plain greedy text, which holds only if the pass gives every token the logits a one-token pass
//! gives it. A tiny random checkpoint in the engine's shapes (`tiny::write_tiny_metal_wide`:
//! heads of 128, 8 a layer, 8 experts), in bf16 and with int8 matrices (`Quant::Q8`), its prompt
//! fed as one prefill pass (the GEMMs, the routing of a pass of 48 tokens over 8 experts) and,
//! in a second session, in passes of 16.
//!
//! Passes of more than 16 tokens take the prompt kernels and are compared within their rounding.
//! Skipped without an NVIDIA GPU.
//!
//! Its own test binary: it installs the process-wide GPU backend.

#![cfg(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32"))))]

mod isolate;

use oxinfer::dspark::Target;
use oxinfer::inkling::{Inkling2Config, Inkling2Model, tiny};
use oxinfer::model::Quant;
use oxinfer::safetensors::ModelFiles;

/// The most a token's stream after the first layer application of a prompt pass is from its
/// one-token pass's, over the streams' largest value (5.4e-7 measured on a GB10), unless the
/// rounding routed it otherwise.
const STREAM_TOL: f32 = 5e-3;
/// The most a row's logits are from the CPU's head of the row's final stream, over the row's
/// largest logit.
const HEAD_TOL: f32 = 1e-3;

fn toks(n: usize, seed: usize) -> Vec<u32> {
    (0..n).map(|i| ((i * 31 + seed * 13 + i / 3) % 250) as u32).collect()
}

#[test]
fn inkling_verification_passes_are_one_token_passes_bit_for_bit() {
    let pref = oxinfer::platform::DevicePref::Gpu(oxinfer::platform::GpuKind::Cuda);
    let Ok(Some(_)) = oxinfer::gpu::init(&oxinfer::platform::detect(), pref) else {
        eprintln!("no CUDA device: skipped");
        return;
    };
    let dir = std::env::temp_dir().join(format!("oxinfer-cuda-ink-exact-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    tiny::write_tiny_metal_wide(&dir, 6).unwrap();
    let files: &'static ModelFiles = Box::leak(Box::new(ModelFiles::open(&dir, true).unwrap()));
    for quant in [Quant::Bf16, Quant::Q8] {
        let load = || Inkling2Model::load(Inkling2Config::load(&dir).unwrap(), files, quant).unwrap();
        // (The CPU's model never sees the backend: its device is decided at its first pass.)
        let (m, cpu) = (load(), load());
        // The prompt as one prefill pass, and in passes of 16 (the decode kernels). How far the
        // two are is only told: a near tie of this random router may route a token otherwise.
        let mut s = m.new_session();
        let whole = m.forward(&mut s, &toks(48, 1));
        if !s.on_device() {
            eprintln!("[no Inkling-2 device engine here: skipped]");
            std::fs::remove_dir_all(&dir).ok();
            return;
        }
        let mut s16 = m.new_session();
        let mut parts = Vec::new();
        for c in toks(48, 1).chunks(16) {
            parts = m.forward(&mut s16, c);
        }
        let scale = parts.iter().fold(0f32, |w, v| w.max(v.abs()));
        let apart = whole.iter().zip(&parts).fold(0f32, |w, (a, b)| w.max((a - b).abs())) / scale;
        eprintln!("[Inkling-2 {quant:?} on CUDA: a prompt of 48 tokens as one pass, {apart:.1e} of the logits' scale from passes of 16]");
        let mut checked = 0;
        for (round, n) in [2usize, 3, 4, 7, 8, 16, 5].into_iter().enumerate() {
            let base = s.pos;
            let t = toks(n, 2 + round);
            let one: Vec<f32> = t.iter().flat_map(|&x| m.forward(&mut s, &[x])).collect();
            s.truncate(base).unwrap();
            let all = Target::forward_verify(&m, &mut s, &t, &[], &mut Vec::new(), false);
            assert!(s.on_device(), "{quant:?}: the pass of {n} tokens left the device");
            assert_eq!(all.len(), one.len());
            let differ = all.iter().zip(&one).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            let worst = all.iter().zip(&one).fold(0f32, |w, (a, b)| w.max((a - b).abs()));
            assert_eq!(
                differ,
                0,
                "{quant:?}: a pass of {n} tokens after {base}: {differ} of {} logits are not the one-token passes' (up to {worst:.1e} apart)",
                one.len()
            );
            checked += one.len();
        }
        eprintln!("[Inkling-2 {quant:?} on CUDA: {checked} logits of passes of 2 to 16 tokens are the one-token passes']");
        // Longer passes take the prompt kernels (matrix products on the tensor cores), whose
        // rounding is another, and that rounding moves a token to another expert where two of
        // this random router's scores nearly tie (and its stream from there on). So what is
        // held is what no rounding explains: after the first layer application nearly every
        // token's stream is its one-token pass's (the router ran, on a checkpoint of 8
        // experts), and every row's logits are the head of that row's own final stream (a
        // prompt reads the last row's only, a verification pass or `inkling2_bench --exact`
        // all of them, 16 rows at a time).
        let (h, u) = (m.cfg.hidden_size, m.cfg.unpadded_vocab_size);
        let layers = [1, m.cfg.steps().len() + 1];
        let mut failed = Vec::new();
        let (mut worst_stream, mut worst_head, mut moved) = (0f32, 0f32, 0);
        for (round, n) in [17usize, 24, 33, 48].into_iter().enumerate() {
            let base = s.pos;
            let t = toks(n, 11 + round);
            let mut one = Vec::new();
            for &x in &t {
                let mut f = Vec::new();
                Target::forward_verify(&m, &mut s, &[x], &layers, &mut f, false);
                one.extend_from_slice(&f[..h]);
            }
            s.truncate(base).unwrap();
            let mut feats = Vec::new();
            let all = Target::forward_verify(&m, &mut s, &t, &layers, &mut feats, false);
            assert_eq!(all.len(), n * u, "{quant:?}: the logits of a pass of {n} tokens");
            assert_eq!(feats.len(), n * 2 * h);
            let scale = one.iter().fold(0f32, |w, v| w.max(v.abs()));
            let mut off = 0;
            for ti in 0..n {
                let got = &feats[ti * 2 * h..ti * 2 * h + h];
                let r = got.iter().zip(&one[ti * h..]).fold(0f32, |w, (x, y)| w.max((x - y).abs())) / scale;
                if r > STREAM_TOL {
                    off += 1;
                } else {
                    worst_stream = worst_stream.max(r);
                }
            }
            moved += off;
            if off > n / 4 {
                failed.push(format!(
                    "{quant:?}: {off} of the {n} tokens of a pass after {base} leave the first layer application more than {STREAM_TOL:.0e} of the stream's scale from their one-token passes"
                ));
            }
            // (All the rows at once: the CPU's product of more than a few rows keeps float32
            // activations.)
            let hidden: Vec<f32> = (0..n).flat_map(|ti| feats[ti * 2 * h + h..(ti + 1) * 2 * h].to_vec()).collect();
            let want = oxinfer::gpu::on_cpu(|| cpu.logits(&hidden, n));
            for (ti, (a, b)) in all.chunks(u).zip(want.chunks(u)).enumerate() {
                let scale = b.iter().fold(0f32, |w, v| w.max(v.abs()));
                let r = a.iter().zip(b).fold(0f32, |w, (x, y)| w.max((x - y).abs())) / scale;
                if r > HEAD_TOL {
                    failed.push(format!(
                        "{quant:?}: token {ti} of a pass of {n} after {base}: logits {r:.1e} of their scale from the head of its final stream"
                    ));
                } else {
                    worst_head = worst_head.max(r);
                }
            }
        }
        assert!(failed.is_empty(), "{}", failed.join("\n"));
        eprintln!(
            "[Inkling-2 {quant:?} on CUDA: passes of 17 to 48 tokens: after the first layer application within {worst_stream:.1e} of the one-token passes' streams ({moved} of 122 tokens further), the logits within {worst_head:.1e} of the head of their rows]"
        );
    }
    std::fs::remove_dir_all(&dir).ok();
}
