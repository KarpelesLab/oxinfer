//! Independent Gemma sessions share CPU projections, including MoE and per-layer inputs.
mod hybrid_models;
mod isolate;

use oxinfer::config::TextConfig;
use oxinfer::inkling::KvCache;
use oxinfer::model::{Model, Quant};
use oxinfer::safetensors::ModelFiles;
use oxinfer::stream::{StreamOptions, attach_gemma};
use oxinfer::testdir::TestDir;
use std::path::Path;

fn check(dir: &Path, quant: Quant, kv: KvCache, stream: bool) {
    let files = ModelFiles::open(dir, false).unwrap();
    let mut m = Model::load(TextConfig::load(dir).unwrap(), &files, quant).unwrap();
    m.set_kv_cache(kv).unwrap();
    let reader = stream.then(|| {
        let mut opts = StreamOptions::default();
        opts.resident_bytes = Some(0);
        opts.prefetch_bytes = 0;
        opts.part_cache_bytes = Some(0);
        attach_gemma(&mut m, &files, opts).unwrap()
    });
    let ids = |n: usize, seed: usize| -> Vec<u32> { (0..n).map(|j| ((j * 19 + seed * 71 + 3) % 491) as u32).collect() };
    let mut solo: Vec<_> = [1, 3, 6, 15, 17, 23, 25, 27, 39, 10, 2, 7, 4, 11, 8, 31]
        .into_iter()
        .enumerate()
        .map(|(i, n)| {
            let mut s = m.new_session();
            m.forward(&mut s, &ids(n, i));
            s
        })
        .collect();
    let mut rows = solo.clone();
    // Different contexts, including sliding-window boundaries, a second
    // group and a rotation of sessions between steps.
    for (step, n) in [2, 7, 8, 15, 16, 3, 9].into_iter().enumerate() {
        let tokens = ids(n, step + 20);
        let mut sessions: Vec<_> = rows[..n].iter_mut().collect();
        let before = reader.as_ref().map(|s| s.stats());
        let got = m.forward_batch(&mut sessions, &tokens);
        if let (Some(s), Some(before)) = (&reader, before) {
            let units = s.plan().units.iter().filter(|u| !u.2).count() as u64;
            assert!(units > 0);
            assert_eq!((s.stats() - before).units, units, "one read per layer, even across groups");
        }
        for (i, &tok) in tokens.iter().enumerate() {
            let want = m.forward(&mut solo[i], &[tok]);
            let diff = got[i].iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0., f32::max);
            assert!(got[i] == want, "{dir:?} {quant:?} {kv:?} step {step} session {i}: {diff}");
            assert_eq!(rows[i].pos, solo[i].pos);
        }
        rows.rotate_left(1);
        solo.rotate_left(1);
    }
    // Only one of the sessions requests a capture.
    rows[1].capture.push(0);
    let mut sessions: Vec<_> = rows[..2].iter_mut().collect();
    m.forward_batch(&mut sessions, &[1, 3]);
    assert!(rows[0].captured.is_empty());
    assert_eq!(rows[1].captured.len(), 1);
}

#[test]
fn gemma_cpu_rows_equal_solo_logits() {
    oxinfer::pool::init(4);
    let tmp = TestDir::new("gemma-cpu-rows");
    let gemma3 = tmp.path().join("gemma3");
    oxinfer::gemma3_tiny::write(&gemma3, &oxinfer::gemma3_tiny::config(serde_json::json!({}))).unwrap();
    check(&gemma3, Quant::Bf16, KvCache::F32, false);
    check(&gemma3, Quant::Q8, KvCache::F16, false);
    let ple = hybrid_models::tiny_gemma_ple(tmp.path());
    check(&ple, Quant::Bf16, KvCache::Q8, true);
    check(&ple, Quant::Q4, KvCache::F32, false);
    let moe = hybrid_models::tiny_gemma(tmp.path(), true, 4);
    check(&moe, Quant::Bf16, KvCache::F16, true);
    check(&moe, Quant::Q4, KvCache::F32, false);
}
