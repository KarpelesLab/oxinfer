//! Muse Glimmer's passes of several rows on CUDA against its one-token steps, bit for bit, on
//! the tiny NVFP4 checkpoint (`oxinfer::glimmer::tiny::write_tiny_nvfp4`: the matrices on the
//! device's NVFP4 kernels, the MLPs' inputs quantized by `dew` kind 8 and read by `mvf4*_K` as
//! exact integers), on the one with the activation scales alone and on the INT4 layout (affine
//! Q4 on int8 rows of x, `COp::Mq4a`):
//!
//! - a verification pass of 2 to 16 tokens (`Target::forward_verify`, what a drafter's round
//!   runs) gives every token the logits of its one-token step;
//! - a batched step of several sessions (`TextLm::forward_batch`, the server's requests at
//!   once) gives every row the logits of its session's own one-token step. On GB10 this also
//!   covers the 32-session Q8_0 and Q4_K GGUF plans and the split at 33 sessions.
//!
//! Skipped without an NVIDIA GPU. Its own test binary: it installs the process-wide GPU backend.

#![cfg(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32"))))]

mod isolate;

use oxinfer::dspark::Target;
use oxinfer::generate::TextLm;
use oxinfer::glimmer::tiny;
use oxinfer::model::{Model, Quant};
use oxinfer::safetensors::ModelFiles;
use serde_json::json;

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn toks(n: usize, seed: usize) -> Vec<u32> {
    (0..n).map(|i| ((i * 37 + seed * 13 + i / 3) % 250) as u32).collect()
}

#[test]
fn glimmer_rows_are_one_token_steps_bit_for_bit() {
    let pref = oxinfer::platform::DevicePref::Gpu(oxinfer::platform::GpuKind::Cuda);
    let Ok(Some(be)) = oxinfer::gpu::init(&oxinfer::platform::detect(), pref) else {
        eprintln!("no CUDA device: skipped");
        return;
    };
    let base = oxinfer::testdir::path("cuda-glimmer-rows");
    let _ = std::fs::remove_dir_all(&base);
    let config = tiny::tiny_config(tiny::TINY_VOCAB, json!({}));
    let dirs = [base.join("nvfp4"), base.join("act"), base.join("int4")];
    tiny::write_tiny_nvfp4(&dirs[0], &config).unwrap();
    tiny::write_tiny_act(&dirs[1], &config).unwrap();
    tiny::write_tiny_int4(&dirs[2], &config, 32, 32).unwrap();
    for dir in &dirs {
        let what = dir.file_name().unwrap().to_str().unwrap();
        let files = ModelFiles::open(dir, true).unwrap();
        let m = Model::load(oxinfer::config::TextConfig::load(dir).unwrap(), &files, Quant::Bf16).unwrap();
        // Verification passes after a prompt.
        let mut s = m.new_session();
        TextLm::forward(&m, &mut s, &toks(30, 1));
        let mut checked = 0;
        for (round, n) in [2usize, 3, 4, 7, 8, 9, 16, 5].into_iter().enumerate() {
            let at = s.pos;
            let t = toks(n, 2 + round);
            let one: Vec<f32> = t.iter().flat_map(|&x| TextLm::forward(&m, &mut s, &[x])).collect();
            s.truncate(at);
            let all = Target::forward_verify(&m, &mut s, &t, &[], &mut Vec::new(), false);
            assert_eq!(all.len(), one.len());
            let differ = all.iter().zip(&one).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            assert_eq!(
                differ,
                0,
                "{what}: a pass of {n} tokens after {at}: {differ} of {} logits are not the one-token steps'",
                one.len()
            );
            checked += n;
        }
        // Batched steps of several sessions.
        let lens = [3usize, 9, 17, 40, 70, 5, 12, 33, 21];
        let mut alone = Vec::new();
        let mut next = Vec::new();
        for (i, &n) in lens.iter().enumerate() {
            let mut s = m.new_session();
            let l = TextLm::forward(&m, &mut s, &toks(n, 5 + i));
            next.push(oxinfer::sampler::argmax(&l));
            alone.push(s);
        }
        let mut batch = alone.clone();
        let mut rows = 0;
        for step in 0..6 {
            let want: Vec<Vec<f32>> = alone.iter_mut().zip(&next).map(|(s, &t)| TextLm::forward(&m, s, &[t])).collect();
            let k = 2 + step % (lens.len() - 1);
            let mut refs: Vec<&mut _> = batch.iter_mut().take(k).collect();
            let got = m.forward_batch(&mut refs, &next[..k]);
            for (j, s) in batch.iter_mut().enumerate().skip(k) {
                TextLm::forward(&m, s, &[next[j]]);
            }
            for (j, g) in got.iter().enumerate() {
                assert!(
                    bits(g) == bits(&want[j]),
                    "{what} step {step}: row {j} of {k} differs from its one-token step"
                );
                rows += 1;
            }
            next = want.iter().map(|l| oxinfer::sampler::argmax(l)).collect();
        }
        eprintln!("[{what}: {checked} verified tokens and {rows} batched rows are their one-token steps]");
    }
    for kind in [oxinfer::ggml::GgmlType::Q8_0, oxinfer::ggml::GgmlType::Q4_K] {
        if be.wide_glimmer_rows(kind) && be.wide_ggml_rows(kind) {
            gguf_rows(&base, kind);
        }
    }
    std::fs::remove_dir_all(&base).ok();
}

fn gguf_rows(base: &std::path::Path, kind: oxinfer::ggml::GgmlType) {
    // Both the gate/up pair and the down projection finish in half tiles.
    let source = base.join("wide");
    let config = tiny::tiny_config(
        tiny::TINY_VOCAB,
        json!({
            "num_hidden_layers": 1, "layer_types": ["full_attention"], "layer_rope_theta": [0.0],
            "hidden_size": 1536, "intermediate_size": 1536, "vision_config": null,
        }),
    );
    tiny::write_tiny(&source, &config).unwrap();
    let path = base.join(format!("wide-{kind}.gguf"));
    tiny::write_tiny_gguf_as(&source, &path, &|_, shape| (shape.len() == 2).then_some(kind)).unwrap();
    let files = ModelFiles::open(&path, true).unwrap();
    let m = Model::load(oxinfer::config::TextConfig::load(&path).unwrap(), &files, Quant::Bf16).unwrap();
    let mut alone = Vec::new();
    for i in 0..33 {
        let mut s = m.new_session();
        TextLm::forward(&m, &mut s, &toks(3 + i, i));
        alone.push(s);
    }
    let mut batch = alone.clone();
    for n in [8, 9, 16, 17, 24, 31, 32, 33] {
        let next = toks(n, n);
        let mut refs: Vec<_> = batch.iter_mut().take(n).collect();
        let got = m.forward_batch(&mut refs, &next);
        assert_eq!(got.len(), n);
        for i in 0..n {
            let want = TextLm::forward(&m, &mut alone[i], &[next[i]]);
            assert!(bits(&got[i]) == bits(&want), "{kind} row {i} of {n} differs from solo");
        }
    }
}
