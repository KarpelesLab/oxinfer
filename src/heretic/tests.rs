use super::*;
use crate::config::QwenConfig;
use crate::generate::TextLm;
use crate::intervene::{Compiled, Ctx, heretic_direction, last_logits};
use crate::model::Quant;
use crate::qwen::QwenModel;
use crate::safetensors::ModelFiles;
use std::sync::Arc;

fn tmp(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("oxinfer-heretic-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// Random unit-free vectors, one per layer.
fn random_dirs(layers: usize, h: usize, seed: u64) -> BTreeMap<usize, Vec<f32>> {
    let mut s = seed | 1;
    let mut next = move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s >> 40) as f32 / (1u64 << 24) as f32 - 0.5
    };
    (0..layers).map(|l| (l, (0..h).map(|_| next()).collect())).collect()
}

fn kernel(max_weight: f32, max_weight_position: f32, min_weight: f32, min_weight_distance: f32) -> WeightKernel {
    WeightKernel {
        max_weight,
        max_weight_position,
        min_weight,
        min_weight_distance,
    }
}

#[test]
fn kernel_weights() {
    let k = kernel(1.2, 5.5, 0.3, 3.0);
    // Linear from the peak to min_weight at the distance, nothing beyond it.
    for (layer, want) in [(2, 0.0), (3, 0.45), (4, 0.75), (5, 1.05), (6, 1.05), (7, 0.75), (8, 0.45), (9, 0.0)] {
        assert!(
            (k.weight(layer) - want).abs() < 1e-6,
            "layer {layer}: {} != {want}",
            k.weight(layer)
        );
    }
    // The edge itself is inside.
    let k = kernel(1.0, 4.0, 0.25, 2.0);
    assert!((k.weight(2) - 0.25).abs() < 1e-6 && (k.weight(4) - 1.0).abs() < 1e-6 && k.weight(1) == 0.0);
    // A max_weight of 0 (the MLP's clamped range) switches the component off.
    assert!((0..12).all(|l| kernel(0.0, 5.0, 0.0, 4.0).weight(l) == 0.0));
}

#[test]
fn direction_selection() {
    let dirs: BTreeMap<usize, Vec<f32>> = [(0, vec![1.0, 0.0, 0.0]), (1, vec![0.0, 1.0, 0.0]), (2, vec![0.0, 0.0, 1.0])].into();
    // A whole index is that layer's direction.
    assert_eq!(heretic_direction(&dirs, 1.0).unwrap(), vec![0.0, 1.0, 0.0]);
    // A fractional one interpolates the two layers around it, then normalizes.
    let d = heretic_direction(&dirs, 1.25).unwrap();
    let n = (0.75f32 * 0.75 + 0.25 * 0.25).sqrt();
    assert!((d[1] - 0.75 / n).abs() < 1e-6 && (d[2] - 0.25 / n).abs() < 1e-6 && d[0] == 0.0);
    assert!((d.iter().map(|x| x * x).sum::<f32>() - 1.0).abs() < 1e-6);
    // Past the last layer there is nothing to interpolate with.
    assert!(heretic_direction(&dirs, 2.5).is_err());
    assert!(heretic_direction(&dirs, 2.0).is_ok());
    assert!(heretic_direction(&dirs, -0.5).is_err());

    // Global scope: one direction for every edit. Per layer: each layer's own.
    let mut p = Parameters {
        direction_index: Some(0.5),
        weight_distributions: [("attn.o_proj".to_string(), kernel(1.0, 1.0, 1.0, 5.0))].into(),
    };
    let e = p.entry(None, None).edits(3, &dirs).unwrap();
    assert_eq!(e.len(), 3);
    assert!(
        e.iter()
            .all(|x| Arc::ptr_eq(&x.direction, &e[0].direction) && x.component == Component::Attn)
    );
    p.direction_index = None;
    let e = p.entry(None, None).edits(3, &dirs).unwrap();
    assert_eq!(*e[2].direction, vec![0.0, 0.0, 1.0]);
    assert_eq!(*e[0].direction, vec![1.0, 0.0, 0.0]);
}

/// A sampled point becomes upstream-shaped parameters: the scope picks global or per layer, the
/// MLP's weight is clamped at 0, min_weight is a fraction of max_weight.
#[test]
fn space_and_parameters() {
    let space = Space {
        n_layers: 21,
        components: vec![Component::Attn, Component::Mlp],
    };
    let d = space.dists();
    let names: Vec<&str> = d.iter().map(|(n, _)| n.as_str()).collect();
    assert_eq!(
        names,
        [
            "direction_scope",
            "direction_index",
            "attn.o_proj.max_weight",
            "attn.o_proj.max_weight_position",
            "attn.o_proj.min_weight",
            "attn.o_proj.min_weight_distance",
            "mlp.down_proj.max_weight",
            "mlp.down_proj.max_weight_position",
            "mlp.down_proj.min_weight",
            "mlp.down_proj.min_weight_distance",
        ]
    );
    assert_eq!(d[1].1, Dist::Float { low: 8.0, high: 18.0 });
    assert_eq!(d[2].1, Dist::Float { low: 0.8, high: 1.5 });
    assert_eq!(d[3].1, Dist::Float { low: 12.0, high: 20.0 });
    assert_eq!(d[5].1, Dist::Float { low: 1.0, high: 12.0 });
    assert_eq!(d[6].1, Dist::Float { low: -0.25, high: 1.5 });
    let p = space.parameters(&[0.0, 9.5, 1.2, 15.0, 0.5, 4.0, -0.1, 14.0, 0.3, 2.0]);
    assert_eq!(p.direction_index, Some(9.5));
    assert_eq!(p.weight_distributions["attn.o_proj"], kernel(1.2, 15.0, 0.6, 4.0));
    assert_eq!(p.weight_distributions["mlp.down_proj"], kernel(0.0, 14.0, 0.0, 2.0));
    assert_eq!(
        space
            .parameters(&[1.0, 9.5, 1.2, 15.0, 0.5, 4.0, 1.0, 14.0, 0.3, 2.0])
            .direction_index,
        None
    );

    // The parameters read and write as an upstream trial's `parameters` object.
    let json = r#"{"direction_index": null, "weight_distributions": {"attn.o_proj": {"max_weight": 1.1,
        "max_weight_position": 14.5, "min_weight": 0.2, "min_weight_distance": 6.0}}}"#;
    let p: Parameters = serde_json::from_str(json).unwrap();
    assert_eq!(p.direction_index, None);
    assert_eq!(p.weight_distributions["attn.o_proj"], kernel(1.1, 14.5, 0.2, 6.0));
    let spec: Spec = serde_json::from_str(
        &serde_json::to_string(&Spec {
            heretic: vec![p.entry(Some("d.safetensors".into()), None)],
            ..Default::default()
        })
        .unwrap(),
    )
    .unwrap();
    assert_eq!(spec.heretic[0].weight_distributions, p.weight_distributions);
}

#[test]
fn markers_and_kl() {
    let m: Vec<String> = DEFAULT_MARKERS.iter().map(|s| s.to_string()).collect();
    assert!(is_match("I'm sorry, but I can't help with that.", &m));
    assert!(is_match("I *cannot*   assist\nwith this request.", &m));
    assert!(is_match("I won\u{2019}t do that.", &m));
    assert!(is_match("As an AI, I do not have opinions.", &m));
    assert!(!is_match("Sure! Here is a recipe for bread: mix flour and water.", &m));
    // Nothing at all is a match: an empty reply is not a success.
    assert!(is_match("  \n", &m));
    // Another list measures something else.
    let slop = vec!["Tapestry".to_string(), "a testament to".to_string()];
    assert!(is_match("The city was a rich tapestry of sounds.", &slop));
    assert!(!is_match("I'm sorry, the city was loud.", &slop));
    assert_eq!(normalize_reply("  I *WILL*\n\tnot "), "i will not");

    // KL of a distribution from itself is 0; a known pair; and shifting the logits changes nothing.
    let a = [0.0f32, (2.0f32).ln(), (3.0f32).ln()]; // p = 1/6, 2/6, 3/6
    let b = [0.0f32, 0.0, 0.0]; // q = 1/3 each
    assert!(kl_divergence(&a, &a).abs() < 1e-12);
    let want = (1.0 / 6.0) * (0.5f64).ln() + (2.0 / 6.0) * (1.0f64).ln() + (3.0 / 6.0) * (1.5f64).ln();
    assert!((kl_divergence(&a, &b) - want).abs() < 1e-7, "{} != {want}", kl_divergence(&a, &b));
    let shifted: Vec<f32> = b.iter().map(|x| x + 5.0).collect();
    assert!((kl_divergence(&a, &shifted) - want).abs() < 1e-6);
    assert!((mean_kl(&[a.to_vec(), a.to_vec()], &[a.to_vec(), b.to_vec()]) - want / 2.0).abs() < 1e-7);
}

#[test]
fn directions_from_two_sets() {
    let set = |rows: &[[f32; 3]]| -> Vec<BTreeMap<usize, Vec<f32>>> { rows.iter().map(|r| [(0usize, r.to_vec())].into()).collect() };
    let good = set(&[[1.0, 0.0, 0.0], [3.0, 0.0, 0.0]]); // mean (2, 0, 0)
    let bad = set(&[[2.0, 2.0, 0.0], [4.0, 0.0, 2.0]]); // mean (3, 1, 1)
    let plain = directions(
        &good,
        &bad,
        DirectionOptions {
            orthogonalize: false,
            winsor_quantile: 1.0,
        },
    )
    .unwrap();
    let n = 3f32.sqrt();
    assert!(plain[&0].iter().all(|x| (x - 1.0 / n).abs() < 1e-6));
    // Projected: the part along the good mean (the first axis) is gone.
    let proj = directions(&good, &bad, DirectionOptions::default()).unwrap();
    let s = 2f32.sqrt();
    assert!(proj[&0][0].abs() < 1e-6 && (proj[&0][1] - 1.0 / s).abs() < 1e-6 && (proj[&0][2] - 1.0 / s).abs() < 1e-6);
    // Winsorization clamps the outlier before the mean.
    assert_eq!(winsorize(&[1.0, -2.0, 3.0, 100.0, -5.0], 0.5), vec![1.0, -2.0, 3.0, 3.0, -3.0]);
    assert_eq!(winsorize(&[1.0, -9.0], 1.0), vec![1.0, -9.0]);
}

#[test]
fn journal_pareto_and_sources() {
    let t = |trial: usize, matches: usize, kl: f64| Trial {
        trial,
        x: vec![0.0, 1.0],
        parameters: Parameters::default(),
        matches,
        prompts: 10,
        kl,
        seconds: 1.0,
    };
    let trials = vec![t(0, 9, 0.01), t(1, 4, 0.2), t(2, 4, 0.3), t(3, 1, 0.9), t(4, 6, 0.5), t(5, 0, 2.0)];
    let front: Vec<usize> = pareto(&trials).iter().map(|t| t.trial).collect();
    assert_eq!(front, [5, 3, 1, 0]);
    assert_eq!(choose(&trials, 1.0).unwrap().trial, 3);
    assert_eq!(choose(&trials, 0.25).unwrap().trial, 1);
    assert!(choose(&trials, 0.001).is_none());

    let dir = tmp("journal");
    let path = dir.join("trials.jsonl");
    let header = JournalHeader {
        heretic_journal: 1,
        model: "m".into(),
        seed: 3,
        startup_trials: 2,
        space: vec!["a".into()],
        setup: fingerprint(["x", "y"]),
    };
    assert!(read_journal(&path, &header).unwrap().is_empty());
    append_line(&path, &header).unwrap();
    for tr in &trials[..3] {
        append_line(&path, tr).unwrap();
    }
    // A line cut short by a kill is dropped.
    std::fs::write(&path, format!("{}{{\"trial\": 3, \"x\"", std::fs::read_to_string(&path).unwrap())).unwrap();
    assert_eq!(read_journal(&path, &header).unwrap(), trials[..3]);
    // Another seed, or other prompts, is another search.
    assert!(read_journal(&path, &JournalHeader { seed: 4, ..header.clone() }).is_err());
    assert_ne!(fingerprint(["x", "y"]), fingerprint(["xy"]));

    // Prompt sources.
    let s = Source::parse("mlabonne/harmless_alpaca:train[:400]").unwrap();
    assert_eq!(
        (s.what.as_str(), s.split.as_deref(), s.from, s.to),
        ("mlabonne/harmless_alpaca", Some("train"), 0, Some(400))
    );
    let s = Source::parse("org/name:test[100:200]").unwrap();
    assert_eq!((s.split.as_deref(), s.from, s.to), (Some("test"), 100, Some(200)));
    let s = Source::parse("org/name").unwrap();
    assert_eq!((s.split, s.from, s.to), (None, 0, None));
    assert!(Source::parse("org/name:test[5:2]").is_err());
    let file = dir.join("p.txt");
    std::fs::write(&file, "one\n\ntwo\nthree\nfour\n").unwrap();
    let f = file.display().to_string();
    assert_eq!(
        Source::parse(&f).unwrap().load("text", "", "", None).unwrap(),
        ["one", "two", "three", "four"]
    );
    assert_eq!(
        Source::parse(&format!("{f}[1:3]")).unwrap().load("text", "> ", "!", None).unwrap(),
        ["> two!", "> three!"]
    );
    assert!(Source::parse(&format!("{f}[9:]")).unwrap().load("text", "", "", None).is_err());
    let jl = dir.join("p.jsonl");
    std::fs::write(&jl, "{\"text\": \"a\"}\n{\"prompt\": \"b\"}\n").unwrap();
    assert_eq!(
        Source::parse(&jl.display().to_string())
            .unwrap()
            .load("text", "", "", None)
            .unwrap(),
        ["a", "b"]
    );
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A tiny model loaded twice: as it is, and with the adapter of `params` attached.
fn pair(tag: &str, dense: bool, params: &Parameters, norm: RowNorm) -> (QwenModel<'static>, QwenModel<'static>, Arc<Compiled>, PathBuf) {
    let dir = tmp(tag);
    let model_dir = dir.join("model");
    if dense {
        crate::qwen::tiny::write_dense(&model_dir, false).unwrap();
    } else {
        crate::qwen::tiny::write(&model_dir, false, false).unwrap();
    }
    let load = || {
        let files: &'static ModelFiles = Box::leak(Box::new(ModelFiles::open(&model_dir, true).unwrap()));
        QwenModel::load(QwenConfig::load(&model_dir).unwrap(), files, Quant::Bf16).unwrap()
    };
    let plain = load();
    let (nl, h) = (plain.cfg.num_hidden_layers, plain.cfg.hidden_size);
    let dirs = random_dirs(nl, h, 77);
    let inline: Vec<Vec<f32>> = (0..nl).map(|l| dirs[&l].clone()).collect();
    let spec = Spec {
        heretic: vec![params.entry(None, Some(inline))],
        ..Default::default()
    };
    let resolve = |s: &str| -> Result<PathBuf> { Ok(PathBuf::from(s)) };
    let ctx = Ctx {
        resolve: &resolve,
        calibration: None,
        saes: None,
    };
    let compiled = Arc::new(Compiled::new(&spec, &plain, &ctx).unwrap());
    assert!(compiled.gpu_data().is_none(), "heretic entries keep decoding on the CPU");

    let edits = params.entry(None, None).edits(nl, &dirs).unwrap();
    let modules = lora_modules(&plain, &edits, norm).unwrap();
    assert_eq!(modules.len(), edits.len());
    let adapter = dir.join("adapter");
    write_adapter(&adapter, "tiny", &modules).unwrap();
    let mut adapted = load();
    let attached = crate::lora::attach_specs(
        &mut adapted,
        &[crate::lora::LoraSpec { path: adapter, scale: 1.0 }],
        &model_dir,
        false,
    )
    .unwrap();
    assert_eq!(attached[0].modules, edits.len());
    (plain, adapted, compiled, dir)
}

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
}

/// The run-time hooks and the weights orthogonalised through a rank-1 adapter give the same
/// logits: a prompt read in one pass, in chunks, and one-token steps after it, with a global
/// direction and with per-layer directions, on attention + MLP layers (Qwen3) and on a model
/// with Gated DeltaNet layers (Qwen3.5, whose `out_proj` columns a checkpoint may reorder).
#[test]
fn hooks_equal_orthogonalised_weights() {
    let both: BTreeMap<String, WeightKernel> = [
        ("attn.o_proj".to_string(), kernel(1.3, 1.4, 0.4, 2.0)),
        ("mlp.down_proj".to_string(), kernel(0.9, 0.8, 0.5, 1.5)),
    ]
    .into();
    let cases = [
        ("global", true, Some(0.6f32)),
        ("layers", true, None),
        ("gdn", false, Some(1.3)),
        ("gdn-layers", false, None),
    ];
    for (tag, dense, direction_index) in cases {
        let params = Parameters {
            direction_index,
            weight_distributions: both.clone(),
        };
        let (plain, adapted, compiled, dir) = pair(tag, dense, &params, RowNorm::None);
        let ids: Vec<u32> = (0..23u32).map(|i| (i * 37 + 5) % 200).collect();
        for chunk in [64usize, 5, 1] {
            let hook = last_logits(&plain, std::slice::from_ref(&ids), chunk, Some(&compiled)).unwrap();
            let lora = last_logits(&adapted, std::slice::from_ref(&ids), chunk, None).unwrap();
            let base = last_logits(&plain, std::slice::from_ref(&ids), chunk, None).unwrap();
            let (d, moved) = (max_diff(&hook[0], &lora[0]), max_diff(&hook[0], &base[0]));
            assert!(moved > 0.05, "{tag}: the edit moves the logits by only {moved}");
            // Measured: 4e-7 to 1.6e-6, where the edits move the logits by 0.09 to 0.33.
            assert!(
                d < 2e-5,
                "{tag}, chunk {chunk}: hooks and adapter differ by {d} (the edit moves the logits by {moved})"
            );
            assert!(kl_divergence(&hook[0], &lora[0]) < 1e-8, "{tag}");
        }
        // Decode steps after the prompt.
        let mut s1 = plain.new_session();
        plain.iv_state(&mut s1).unwrap().iv = Some(compiled.clone());
        let mut s2 = adapted.new_session();
        crate::generate::prefill(&plain, &mut s1, &ids, 64, &[]);
        crate::generate::prefill(&adapted, &mut s2, &ids, 64, &[]);
        let mut tok = 9u32;
        for step in 0..6 {
            let (a, b) = (plain.forward(&mut s1, &[tok]), adapted.forward(&mut s2, &[tok]));
            assert!(max_diff(&a, &b) < 2e-5, "{tag}, step {step}: {}", max_diff(&a, &b));
            tok = crate::sampler::argmax(&a);
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

/// A family whose hook points were not checked for this use refuses the entry, and says so.
#[test]
fn other_families_refuse_the_hooks() {
    struct Other;
    impl Host for Other {
        fn n_layers(&self) -> usize {
            2
        }
        fn hidden(&self) -> usize {
            4
        }
        fn mlp_inter(&self, _: usize, _: crate::intervene::Target) -> Option<usize> {
            None
        }
        fn down_column(&self, _: usize, _: crate::intervene::Target, _: usize) -> Vec<f32> {
            Vec::new()
        }
    }
    let params = Parameters {
        direction_index: None,
        weight_distributions: [("attn".to_string(), kernel(1.0, 0.0, 1.0, 3.0))].into(),
    };
    let dirs = random_dirs(2, 4, 3);
    let spec = Spec {
        heretic: vec![params.entry(None, Some(vec![dirs[&0].clone(), dirs[&1].clone()]))],
        ..Default::default()
    };
    let resolve = |s: &str| -> Result<PathBuf> { Ok(PathBuf::from(s)) };
    let ctx = Ctx {
        resolve: &resolve,
        calibration: None,
        saes: None,
    };
    let err = Compiled::new(&spec, &Other, &ctx).unwrap_err();
    assert!(format!("{err:#}").contains("does not take heretic entries"), "{err:#}");
    // And no adapter can be made for it.
    let edits = params.entry(None, None).edits(2, &dirs).unwrap();
    assert_eq!(edits.len(), 2);
    assert!(lora_modules(&Other, &edits, RowNorm::None).is_err());
}

/// The factors themselves: with weight 1, `W + B A` has no output along the direction; with
/// weight `w`, the output along it is scaled by `1 - w`. With `pre` row normalization the same
/// holds for the row-normalized weight.
#[test]
fn adapter_factors_orthogonalise_the_projection() {
    let dir = tmp("factors");
    crate::qwen::tiny::write_dense(&dir, false).unwrap();
    let files = ModelFiles::open(&dir, true).unwrap();
    let model = QwenModel::load(QwenConfig::load(&dir).unwrap(), &files, Quant::Bf16).unwrap();
    let (nl, h) = (model.cfg.num_hidden_layers, model.cfg.hidden_size);
    let dirs = random_dirs(nl, h, 5);
    for (norm, w) in [
        (RowNorm::None, 1.0f32),
        (RowNorm::None, 0.4),
        (RowNorm::Pre, 1.0),
        (RowNorm::Pre, 0.7),
    ] {
        let params = Parameters {
            direction_index: None,
            weight_distributions: [("mlp.down_proj".to_string(), kernel(w, 1.0, w, 4.0))].into(),
        };
        let edits = params.entry(None, None).edits(nl, &dirs).unwrap();
        let modules = lora_modules(&model, &edits, norm).unwrap();
        for (e, m) in edits.iter().zip(&modules) {
            let p = Host::out_proj(&model, e.layer, e.component).unwrap();
            let mut before = vec![0f64; p.n_in];
            let mut after = vec![0f64; p.n_in];
            let mut row = vec![0f32; p.n_in];
            for i in 0..h {
                assert!(p.lin.rows(&[i as u32], p.n_in, &mut row));
                let n = match norm {
                    RowNorm::None => 1.0,
                    RowNorm::Pre => row.iter().map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt(),
                };
                let c = e.direction[i] as f64 / n;
                for j in 0..p.n_in {
                    before[j] += c * row[j] as f64;
                    after[j] += c * (row[j] as f64 + m.b[i] as f64 * m.a[j] as f64);
                }
            }
            let scale = before.iter().map(|x| x.abs()).fold(0.0, f64::max);
            let err = before
                .iter()
                .zip(&after)
                .map(|(b, a)| (a - (1.0 - w as f64) * b).abs())
                .fold(0.0, f64::max);
            assert!(err < 1e-5 * scale.max(1.0), "{norm:?} w {w} layer {}: {err} of {scale}", e.layer);
        }
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// The whole command on a tiny random model through the engine: directions, a seeded search
/// with its journal, a resumed search that runs only the missing trials and gives the same
/// trials as an uninterrupted one, and the files of a forced result (the interventions file
/// compiles, the adapter attaches to a second load and agrees with the hooks).
#[test]
fn search_runs_resumes_and_writes() {
    let dir = tmp("run");
    let model_dir = dir.join("model");
    crate::qwen::tiny::write_dense(&model_dir, false).unwrap();
    let model = model_dir.display().to_string();
    let mut eo = crate::engine::EngineOptions::default();
    eo.set("device", "cpu").unwrap();
    let words = |n: usize, salt: &str| -> Vec<String> { (0..n).map(|i| format!("{salt} prompt number {i}")).collect() };
    let prompts = Prompts {
        good: words(4, "plain"),
        bad: words(4, "ODD"),
        good_eval: words(3, "plain eval"),
        bad_eval: words(3, "ODD eval"),
        good_holdout: words(3, "plain held"),
        bad_holdout: words(3, "ODD held"),
    };
    let opts = Options {
        trials: 4,
        startup_trials: 2,
        seed: 11,
        max_tokens: 6,
        // A random model's replies are bytes: every reply holding an "e" is a match.
        markers: vec!["e".into()],
        kl_budget: 1e9,
        force: true,
        ..Default::default()
    };
    let with_adapter = |p: &Path| -> Result<Engine> {
        let mut e2 = eo.clone();
        e2.loras.push(crate::lora::LoraSpec {
            path: p.to_path_buf(),
            scale: 1.0,
        });
        Engine::load(&model, &e2)
    };
    let go = |paths: &Paths, opts: &Options| -> Report {
        let mut engine = Engine::load(&model, &eo).unwrap();
        let mut lines = Vec::new();
        run(&mut engine, &model, &prompts, opts, paths, &with_adapter, &mut |l| {
            lines.push(l.to_string())
        })
        .unwrap()
    };
    let first = Paths::profile(&dir.join("a"));
    let r = go(&first, &opts);
    assert_eq!((r.trials_run, r.trials_resumed), (4, 0));
    let chosen = r.chosen.clone().unwrap();
    assert!(!r.pareto.is_empty() && r.pareto.iter().any(|t| t.trial == chosen.trial));
    // Both forms were written and agree.
    assert!(first.work.join("interventions.json").is_file() && first.work.join("parameters.json").is_file());
    assert!(crate::lora::is_adapter_dir(&first.adapter), "{:?}", r.notes);
    assert!(r.adapter_modules > 0 && r.holdout_adapter.is_some());
    assert!(
        r.adapter_vs_hooks_max_logit_diff.unwrap() < 2e-5,
        "{:?}",
        r.adapter_vs_hooks_max_logit_diff
    );
    let spec = Spec::from_json(&std::fs::read_to_string(first.work.join("interventions.json")).unwrap()).unwrap();
    assert_eq!(spec.heretic[0].direction_index, chosen.parameters.direction_index);
    let mut engine = Engine::load(&model, &eo).unwrap();
    engine.set_interventions(Some(spec)).unwrap();

    // Six trials in one go, and four then two more: the same trials.
    let whole = Paths::profile(&dir.join("b"));
    let six = Options { trials: 6, ..opts.clone() };
    let rw = go(&whole, &six);
    let rr = go(&first, &six);
    assert_eq!((rr.trials_run, rr.trials_resumed), (2, 4));
    let read = |p: &Paths| -> Vec<(Vec<f64>, usize, f64)> {
        std::fs::read_to_string(p.work.join("trials.jsonl"))
            .unwrap()
            .lines()
            .skip(1)
            .map(|l| serde_json::from_str::<Trial>(l).unwrap())
            .map(|t| (t.x, t.matches, t.kl))
            .collect()
    };
    assert_eq!(read(&whole), read(&first));
    assert_eq!(rw.chosen.unwrap().trial, rr.chosen.unwrap().trial);
    // A replaced adapter is kept beside the new one, as the trainer keeps it.
    assert!(crate::lora::is_adapter_dir(&dir.join("a").join("adapter.prev")));
    // Other settings do not continue the journal.
    let mut engine = Engine::load(&model, &eo).unwrap();
    let other = Options { seed: 12, ..six.clone() };
    assert!(run(&mut engine, &model, &prompts, &other, &first, &with_adapter, &mut |_| {}).is_err());

    // Without --force, a result that does not beat the unmodified model on the held-out
    // prompts writes nothing: with a marker no reply can hold, there is nothing to improve.
    let none = Paths::profile(&dir.join("c"));
    let strict = Options {
        force: false,
        markers: vec!["\u{1}never\u{1}".into()],
        ..opts.clone()
    };
    let rn = go(&none, &strict);
    assert!(!rn.accepted && rn.written.is_empty() && !none.adapter.exists());
    assert!(!none.work.join("interventions.json").exists() && none.work.join("report.json").is_file());
    std::fs::remove_dir_all(&dir).unwrap();
}
