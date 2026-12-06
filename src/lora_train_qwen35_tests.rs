//! Tests of the Qwen3.5 trainer ([`super::Hybrid`]) on tiny random checkpoints
//! ([`crate::qwen::tiny::write_train`], and [`crate::qwen::tiny::write`]'s wider one).

use super::*;
use crate::config::QwenConfig;
use crate::model::Quant;
use crate::safetensors::ModelFiles;

fn tiny_dir(tag: &str, wide: bool) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("oxinfer-lora-train35-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    if wide {
        crate::qwen::tiny::write(&dir, false, false).unwrap();
    } else {
        crate::qwen::tiny::write_train(&dir).unwrap();
    }
    dir
}

fn load(dir: &Path) -> QwenModel<'static> {
    let files: &'static ModelFiles = Box::leak(Box::new(ModelFiles::open(dir, true).unwrap()));
    QwenModel::load(QwenConfig::load(dir).unwrap(), files, Quant::Bf16).unwrap()
}

fn toks(n: usize, seed: u32) -> Vec<u32> {
    (0..n as u32).map(|i| (i * 37 + seed * 101 + i * i * 7 + 5) % 256).collect()
}

fn episode(id: &str, p: usize, c: usize, seed: u32, weight: f32) -> Episode {
    Episode::new(id, toks(p, seed), toks(c, seed + 50), weight)
}

fn model_logits(m: &QwenModel, tokens: &[u32]) -> Vec<f32> {
    let mut s = m.new_session();
    let hs = m.forward_hidden_mm(&mut s, tokens, &[]);
    m.logits(&hs, tokens.len())
}

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
}

fn all_targets() -> Vec<String> {
    QWEN35_TARGETS.iter().map(|s| s.to_string()).collect()
}

/// A random adapter on every target with `B` nonzero.
fn random_adapter(m: &QwenModel, seed: u64, layers: Option<&[usize]>) -> Adapter {
    let mut ad = Adapter::new(m, 4, 8.0, &all_targets(), layers, seed).unwrap();
    let mut rng = Rng::new(seed + 1);
    for md in &mut ad.mods {
        md.bt.iter_mut().for_each(|v| *v = (rng.unit() - 0.5) * 0.2);
    }
    ad
}

fn batch(tr: &Hybrid, ad: &Adapter, eps: &[Episode], obj: Objective, grads: bool) -> (f64, Grads) {
    let den: f32 = eps.iter().map(|e| e.weight.abs()).sum();
    let mut g = ad.zero_grads();
    let mut loss = 0.0;
    for e in eps {
        let w = e.weight.abs() / den;
        loss += w as f64 * tr.episode(Some(ad), e, obj, grads.then_some((&mut g, w))).unwrap();
    }
    (loss, g)
}

/// Without an adapter the trainer's forward is the model's (both tiny checkpoints: the narrow
/// one, and the one with heads of 128 the inference path's other tests run).
#[test]
fn base_forward_matches_model() {
    for wide in [false, true] {
        let dir = tiny_dir(&format!("fwd{wide}"), wide);
        let m = load(&dir);
        let tr = Hybrid::new(&m, 0).unwrap();
        // Several of the backward's chunks of the delta rule's states.
        let t = toks(3 * CHUNK + 5, 3);
        let (ours, theirs) = (tr.logits(None, &t), model_logits(&m, &t));
        let d = max_diff(&ours, &theirs);
        let scale = theirs.iter().fold(0f32, |a, v| a.max(v.abs()));
        eprintln!("wide {wide}: trainer forward against the model's: max |diff| {d:e} (logits up to {scale:.2})");
        assert!(d <= 1e-4 * scale, "wide {wide}: {d}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}

/// The backward from the records kept by the forward and from each layer run again (episodes
/// past the record budget) give the same gradients.
#[test]
fn records_or_recompute() {
    let dir = tiny_dir("rec", false);
    let m = load(&dir);
    let ad = random_adapter(&m, 7, None);
    let eps = [episode("a", 9, 30, 1, 1.0), episode("b", 5, 11, 2, -0.7)];
    let obj = Objective { neg_clip: 4.0 };
    let kept = Hybrid::new(&m, 0).unwrap();
    let mut again = Hybrid::new(&m, 0).unwrap();
    again.record_limit = 0;
    let (lk, gk) = batch(&kept, &ad, &eps, obj, true);
    let (la, ga) = batch(&again, &ad, &eps, obj, true);
    assert_eq!(lk, la);
    for (a, b) in gk.iter().zip(&ga) {
        assert_eq!(max_diff(&a.0, &b.0), 0.0);
        assert_eq!(max_diff(&a.1, &b.1), 0.0);
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// The gradients do not depend on the pool's size (other tests reinstall the global pool with
/// 2 to 4 threads while these run: a reduction split by the thread count gave other bits).
#[test]
fn gradients_do_not_depend_on_threads() {
    let dir = tiny_dir("threads", false);
    let m = load(&dir);
    let ad = random_adapter(&m, 7, None);
    let eps = [episode("a", 9, 30, 1, 1.0), episode("b", 5, 11, 2, -0.7)];
    let obj = Objective { neg_clip: 4.0 };
    let tr = Hybrid::new(&m, 0).unwrap();
    let mut runs = Vec::new();
    for threads in [3, 7, 16] {
        crate::pool::configure(threads);
        runs.push(batch(&tr, &ad, &eps, obj, true));
    }
    crate::pool::configure(crate::pool::default_threads());
    for (l, g) in &runs[1..] {
        assert_eq!(*l, runs[0].0);
        for (a, b) in g.iter().zip(&runs[0].1) {
            assert_eq!(max_diff(&a.0, &b.0), 0.0);
            assert_eq!(max_diff(&a.1, &b.1), 0.0);
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// The adapter's targets: the attention ones in the attention layer only, the DeltaNet ones in
/// the others, the MLP everywhere; names and shapes as transformers' Qwen3.5 has them.
#[test]
fn targets_per_layer() {
    let dir = tiny_dir("targets", false);
    let m = load(&dir);
    assert_eq!(m.target_names(), &QWEN35_TARGETS[..]);
    let ad = Adapter::new(&m, 2, 4.0, &all_targets(), None, 1).unwrap();
    // Three DeltaNet layers of 5 + 3, one attention layer of 4 + 3.
    assert_eq!(ad.mods.len(), 3 * 8 + 7);
    let names: Vec<String> = ad.mods.iter().map(|md| m.module_name(md.layer, md.slot)).collect();
    assert!(names.contains(&"layers.2.self_attn.q_proj".to_string()));
    assert!(names.contains(&"layers.0.linear_attn.in_proj_qkv".to_string()));
    assert!(names.contains(&"layers.3.linear_attn.out_proj".to_string()));
    assert!(
        !names
            .iter()
            .any(|n| n.starts_with("layers.0.self_attn") || n.starts_with("layers.2.linear_attn"))
    );
    let q = ad.mods.iter().find(|md| md.layer == 2 && md.slot == Q).unwrap();
    assert_eq!((q.n_out, q.n_in), (2 * 4 * 16, 64));
    let qkv = ad.mods.iter().find(|md| md.layer == 0 && md.slot == GDN_QKV).unwrap();
    assert_eq!((qkv.n_out, qkv.n_in), (2 * 2 * 16 + 4 * 16, 64));
    // The attention targets alone: only the attention layer.
    let qv = Adapter::new(&m, 2, 4.0, &["q_proj".into(), "v_proj".into()], None, 1).unwrap();
    assert_eq!((qv.first_layer(), qv.mods.len()), (2, 2));
    assert!(Adapter::new(&m, 2, 4.0, &["q_proj".into()], Some(&[0, 1]), 1).is_err());
    let _ = std::fs::remove_dir_all(&dir);
}

/// The analytic gradients against central differences of the loss along random directions, one
/// per matrix, all twelve targets: a rewarded and two penalized episodes, the push-down under
/// and over its cap, sequences over several chunks of the delta rule's kept states.
#[test]
fn gradients_match_finite_differences() {
    for neg_clip in [4.0f32, 0.002] {
        let dir = tiny_dir(&format!("fd{}", neg_clip < 1.0), false);
        let m = load(&dir);
        let tr = Hybrid::new(&m, 0).unwrap();
        let ad = random_adapter(&m, 5, None);
        let eps = [
            episode("a", 9, 14, 1, 1.0),
            episode("b", 5, 11, 2, -0.7),
            episode("c", 12, 6, 3, -1.0),
        ];
        let obj = Objective { neg_clip };
        let (_, g) = batch(&tr, &ad, &eps, obj, true);
        let mut rng = Rng::new(9);
        let (mut worst, mut sum) = (0f64, 0f64);
        let mut failed = Vec::new();
        for i in 0..ad.mods.len() {
            for part in 0..2 {
                let n = if part == 0 { ad.mods[i].a.len() } else { ad.mods[i].bt.len() };
                let d: Vec<f32> = (0..n).map(|_| if rng.next() & 1 == 0 { 1.0 } else { -1.0 }).collect();
                let analytic: f64 = if part == 0 { &g[i].0 } else { &g[i].1 }
                    .iter()
                    .zip(&d)
                    .map(|(a, b)| *a as f64 * *b as f64)
                    .sum();
                // A fourth-order stencil, at two steps: the larger one resolves small derivatives
                // in f32, the smaller one follows a loss that curves more (the deepest layers'
                // DeltaNet inputs, through the L2 norms and the recurrence).
                let fd_at = |h: f32| {
                    let shifted = |k: f32| {
                        let mut a2 = ad.clone();
                        let p = if part == 0 { &mut a2.mods[i].a } else { &mut a2.mods[i].bt };
                        p.iter_mut().zip(&d).for_each(|(v, dv)| *v += k * h * dv);
                        batch(&tr, &a2, &eps, obj, false).0
                    };
                    (8.0 * (shifted(1.0) - shifted(-1.0)) - (shifted(2.0) - shifted(-2.0))) / (12.0 * h as f64)
                };
                let rel = |fd: f64| (fd - analytic).abs() / fd.abs().max(analytic.abs());
                let (fd1, fd2) = (fd_at(1e-2), fd_at(2.5e-3));
                let err = rel(fd1).min(rel(fd2));
                worst = worst.max(err);
                sum += err;
                let name = format!(
                    "{} {}",
                    module_name(ad.mods[i].layer, ad.mods[i].slot),
                    if part == 0 { "A" } else { "B" }
                );
                if rel(fd1) > 1e-2 {
                    eprintln!("cap {neg_clip} {name}: analytic {analytic:.6} finite differences {fd1:.6} (h 1e-2) {fd2:.6} (h 2.5e-3)");
                }
                if err >= 5e-2 {
                    failed.push(format!("{name}: finite differences {fd1} / {fd2} against {analytic}"));
                }
            }
        }
        eprintln!(
            "cap {neg_clip}: {} directional derivatives, relative error mean {:.2e}, worst {worst:.2e}",
            2 * ad.mods.len(),
            sum / (2 * ad.mods.len()) as f64
        );
        assert!(failed.is_empty(), "cap {neg_clip}: {failed:#?}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}

/// An adapter from layer 2 up gets the gradients the full backward gives those layers (the
/// lowest adapted layer stops early), with a lowest layer of attention and of DeltaNet.
#[test]
fn lowest_layer_stops_early() {
    let dir = tiny_dir("low", false);
    let m = load(&dir);
    let full = random_adapter(&m, 5, None);
    let eps = [episode("a", 9, 14, 1, 1.0), episode("b", 5, 11, 2, -0.7)];
    let obj = Objective { neg_clip: 4.0 };
    for low in [1usize, 2, 3] {
        let layers: Vec<usize> = (low..4).collect();
        let mut part = Adapter::new(&m, 4, 8.0, &all_targets(), Some(&layers), 5).unwrap();
        let mut full0 = full.clone();
        for md in &mut full0.mods {
            if md.layer < low {
                md.bt.fill(0.0);
            }
        }
        for md in &mut part.mods {
            let i = full0.at(md.layer, md.slot).unwrap();
            md.a.clone_from(&full0.mods[i].a);
            md.bt.clone_from(&full0.mods[i].bt);
        }
        let tr_full = Hybrid::new(&m, 0).unwrap();
        let tr_part = Hybrid::new(&m, low).unwrap();
        let (lf, gf) = batch(&tr_full, &full0, &eps, obj, true);
        let (lp, gp) = batch(&tr_part, &part, &eps, obj, true);
        assert!((lf - lp).abs() < 1e-6, "{lf} {lp}");
        for (j, md) in part.mods.iter().enumerate() {
            let i = full0.at(md.layer, md.slot).unwrap();
            for (a, b) in [(&gp[j].0, &gf[i].0), (&gp[j].1, &gf[i].1)] {
                let d = max_diff(a, b);
                let s = b.iter().fold(0f32, |x, v| x.max(v.abs()));
                assert!(
                    d <= 1e-4 * s.max(1e-6),
                    "from layer {low}: {}: {d} of {s}",
                    module_name(md.layer, md.slot)
                );
            }
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// End to end: a profile trained on, the adapter written, and loaded through the path `--lora`
/// takes ([`crate::lora::attach_specs`]): the model with it gives the trainer's logits (each
/// target's row order and name as the inference path reads them), and the rewarded completions
/// became more likely, the penalized ones less.
#[test]
fn end_to_end() {
    let dir = tiny_dir("e2e", false);
    let profile = dir.join("learn");
    std::fs::create_dir_all(&profile).unwrap();
    let m = load(&dir);
    let good = toks(10, 900);
    let (mut el, mut ol) = (String::new(), String::new());
    let mut all = Vec::new();
    for i in 0..12u32 {
        let prompt = toks(6 + (i as usize % 4), i);
        let mut s = m.new_session();
        let mut l = m.forward(&mut s, &prompt);
        let mut bad = Vec::new();
        while bad.len() < 10 {
            bad.push(crate::sampler::argmax(&l));
            l = m.forward(&mut s, &bad[bad.len() - 1..]);
        }
        for (tag, comp, reward, kind) in [("g", &good, 1.0f32, "tests"), ("b", &bad, -1.0, "user_rejected")] {
            let id = format!("{tag}{i}");
            el.push_str(&serde_json::json!({"id": id, "prompt_tokens": prompt, "completion_tokens": comp, "adapters": []}).to_string());
            el.push('\n');
            ol.push_str(&serde_json::json!({"id": id, "reward": reward, "kind": kind}).to_string());
            ol.push('\n');
            all.push(Episode::new(id, prompt.clone(), comp.clone(), reward));
        }
    }
    std::fs::write(profile.join("episodes.jsonl"), el).unwrap();
    std::fs::write(profile.join("outcomes.jsonl"), ol).unwrap();
    let paths = Paths::profile(&profile);
    let opts = TrainOptions {
        lr: 2e-3,
        steps: 40,
        holdout: 0.25,
        targets: all_targets(),
        ..TrainOptions::default()
    };
    let mut lines = Vec::new();
    let rep = run(&m, "tiny", &paths, &[], &opts, &mut |l| lines.push(l.to_string())).unwrap();
    eprintln!(
        "{} train / {} held out, training loss {:.4} -> {:.4}, held-out loss base {:.4} -> adapter {:.4}",
        rep.train_episodes,
        rep.holdout_episodes,
        rep.train_loss_before,
        rep.train_loss_after,
        rep.holdout_loss_base.unwrap(),
        rep.holdout_loss_new.unwrap()
    );
    assert!(rep.written && rep.better && rep.gate_against == "base", "{lines:?}");
    assert!(rep.train_loss_after < rep.train_loss_before);

    let mut with = load(&dir);
    let spec = crate::lora::LoraSpec::parse(paths.adapter.to_str().unwrap()).unwrap();
    let attached = crate::lora::attach_specs(&mut with, &[spec], &dir, false).unwrap();
    assert_eq!(attached[0].modules, 3 * 8 + 7);
    let ad = Adapter::load(&m, &paths.adapter).unwrap();
    assert_eq!(ad.mods.len(), 3 * 8 + 7);
    let tr = Hybrid::new(&m, 0).unwrap();
    let t = toks(30, 77);
    let (ours, theirs, base) = (tr.logits(Some(&ad), &t), model_logits(&with, &t), model_logits(&m, &t));
    let scale = theirs.iter().fold(0f32, |a, v| a.max(v.abs()));
    let (d, moved) = (max_diff(&ours, &theirs), max_diff(&base, &theirs));
    eprintln!(
        "trainer logits against the model with the adapter attached: max |diff| {d:e}; \
         the adapter moves the logits by up to {moved:.3} (logits up to {scale:.2})"
    );
    assert!(d <= 1e-4 * scale && moved > 100.0 * d, "{d} {moved}");
    let logp = |mm: &QwenModel, ep: &Episode| {
        let mut tokens = ep.prompt.clone();
        tokens.extend_from_slice(&ep.completion);
        let v = mm.cfg.vocab_size;
        let logits = model_logits(mm, &tokens[..tokens.len() - 1]);
        let mut sum = 0f64;
        for (i, row) in logits.chunks(v).enumerate().skip(ep.prompt.len() - 1) {
            let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let lse = max as f64 + row.iter().map(|&z| ((z - max) as f64).exp()).sum::<f64>().ln();
            sum += row[tokens[i + 1] as usize] as f64 - lse;
        }
        sum / ep.completion.len() as f64
    };
    let (mut up, mut down) = (0, 0);
    for e in &all {
        let (before, after) = (logp(&m, e), logp(&with, e));
        if e.weight > 0.0 {
            up += (after > before) as usize;
        } else {
            down += (after < before) as usize;
        }
    }
    eprintln!("rewarded completions more likely: {up}/12, penalized less likely: {down}/12");
    assert!(up == 12 && down >= 10, "{up} {down}");
    let _ = std::fs::remove_dir_all(&dir);
}
