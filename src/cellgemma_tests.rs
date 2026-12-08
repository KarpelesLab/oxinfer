use super::*;
use crate::engine::{Engine, EngineOptions, Flow};

/// The tiny checkpoint of [`tiny`], written once per process.
fn tiny_dir() -> PathBuf {
    static DIR: OnceLock<PathBuf> = OnceLock::new();
    DIR.get_or_init(|| {
        let dir = std::env::temp_dir().join(format!("oxinfer-cellgemma-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        tiny::write_tiny(&dir, 1).unwrap();
        dir
    })
    .clone()
}

fn close(a: &[f32], b: &[f64], tol: f32) {
    assert_eq!(a.len(), b.len(), "{a:?} vs {b:?}");
    for (x, y) in a.iter().zip(b) {
        assert!((x - *y as f32).abs() <= tol, "{a:?} vs {b:?}");
    }
}

/// The model card's decoder and pipeline on the tiny decoders, against
/// `tools/ref_cellgemma.py --tiny` (torch).
#[test]
fn decoder_matches_the_reference() {
    let a = assets(&tiny_dir()).unwrap();
    assert_eq!(a.decoder_names(), ["other", "tiny"]);
    let feats = [
        [1.0, 0.0, 2.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        [0.0, 3.0, 2.0, 5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        [1.0, 1.0, 2.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
    ];
    let ctrl = [0.75, 0.2, 0.0];
    // (decoder, forward, baseline, expression, lfc)
    type Ref = (&'static str, [f64; 3], [f64; 8], [f64; 8], [f64; 8]);
    let refs: [Ref; 2] = [
        (
            "tiny",
            [0.008145378902554512, 0.008844899013638496, 0.016544150188565254],
            [
                1.9322419166564941,
                0.0,
                0.4962221384048462,
                0.0,
                1.4102779626846313,
                2.3169357776641846,
                1.0445479154586792,
                0.42086201906204224,
            ],
            [
                1.9631218910217285,
                0.006090687122195959,
                0.5122198462486267,
                0.020703362300992012,
                1.4102779626846313,
                2.3169357776641846,
                1.0445479154586792,
                0.42086201906204224,
            ],
            [
                0.4631218910217285,
                -0.2439093142747879,
                -0.7377801537513733,
                0.020703362300992012,
                -0.08972203731536865,
                0.5669357776641846,
                0.7945479154586792,
                0.42086201906204224,
            ],
        ),
        (
            // Negative raw outputs: the exponential branch, and 0 at a baseline of 0.
            "other",
            [-0.5147666335105896, -0.19795691967010498, 0.0],
            [
                1.1670825481414795,
                0.0,
                0.6172258257865906,
                0.0,
                2.120452642440796,
                2.5312700271606445,
                0.6008378267288208,
                0.0,
            ],
            [
                0.5549400448799133,
                0.0,
                0.14988255500793457,
                0.0,
                2.120452642440796,
                2.5312700271606445,
                0.6008378267288208,
                0.0,
            ],
            [
                -0.9450599551200867,
                -0.25,
                -1.1001174449920654,
                0.0,
                0.6204526424407959,
                0.7812700271606445,
                0.3508378267288208,
                0.0,
            ],
        ),
    ];
    for (name, fwd, base, expr, lfc) in refs {
        let d = a.decoder(name).unwrap();
        let out: Vec<f32> = feats.iter().zip(ctrl).map(|(f, c)| d.forward(f, c)).collect();
        close(&out, &fwd, 2e-6);
        let c = a.sample("tiny", 1).unwrap();
        assert_eq!(c.id.as_deref(), Some("cell-1"));
        close(&d.baseline(&c), &base, 1e-6);
        let r = reconstruct("+MYC +tp53 -GAPDH +NOTAGENE -ACTB +MYC -", &c, &d);
        assert_eq!(r.up, ["MYC", "TP53", "MYC"]);
        assert_eq!(r.down, ["GAPDH", "ACTB"]);
        close(&r.baseline, &base, 1e-6);
        close(&r.expression, &expr, 2e-6);
        close(&r.lfc, &lfc, 2e-6);
    }
}

#[test]
fn prompt_and_parsing() {
    let a = assets(&tiny_dir()).unwrap();
    let d = a.decoder("tiny").unwrap();
    let c = a.sample("tiny", 1).unwrap();
    let p = prompt("Gene knockdown: X", &c, &d.baseline(&c));
    // (Ties in the gene list's order: MYC before IFNG, GAPDH before MT-CO1.)
    let want = format!(
        "{PREAMBLE}\n\nGene knockdown: X\n\nSource: CD4 MYC IFNG ACTB GAPDH MT-CO1\n\nMean Global prediction: CD4 MYC IFNG MT-CO1 ACTB RPL3\nTarget: "
    );
    assert_eq!(p, want);
    assert_eq!(turn_text("P "), "<|turn>user\nP <turn|>\n<|turn>model\n");
    let genes: Vec<String> = ["B", "A", "C", "D"].iter().map(|s| s.to_string()).collect();
    assert_eq!(top_genes(&[1.0, 2.0, 1.0, 0.0], &genes, 10), "A B C");
    assert_eq!(top_genes(&[1.0, 2.0, 1.0, 0.0], &genes, 2), "A B");
    let (up, down) = parse_genes("+a\n-b  c +  +x -", &|g| g != "X" && !g.is_empty());
    assert_eq!((up, down), (vec!["A".to_string()], vec!["B".to_string()]));
    assert!(Control::new(vec!["a".into()], vec![]).is_err());
    assert!(Control::new(vec!["a".into()], vec![f32::NAN]).is_err());
    assert_eq!(Control::new(vec!["a".into()], vec![1.0]).unwrap().genes, ["A"]);
}

#[test]
fn requests_from_json() {
    let a = assets(&tiny_dir()).unwrap();
    let r = PerturbationRequest::from_json(&json!({
        "model": "m", "decoder": "tiny", "perturbation": "Cytokine: IFNG {kg:ifng}",
        "drug": {"name": "Panobinostat", "smiles": "C", "concentration": "0.5 uM"},
        "knockdown": ["MYC"], "control": {"sample": 2}, "temperature": 0, "seed": 9, "max_tokens": 5,
        "top": 3, "vectors": false,
    }))
    .unwrap();
    assert_eq!(
        r.perturbation_text(&a).unwrap(),
        "Cytokine: IFNG IFNG\nIFNG functional IFNGR1\nDrug name: Panobinostat\nDrug SMILES: C\nConcentration: 0.5 uM\nGene knockdown: MYC\nMYC functional MAX"
    );
    assert_eq!((r.temperature, r.seed, r.max_tokens, r.top, r.vectors), (0.0, Some(9), 5, 3, false));
    assert_eq!(r.control(&a).unwrap().id.as_deref(), Some("cell-2"));
    let r = PerturbationRequest::from_json(
        &json!({"decoder": "tiny", "drug": "X", "control": {"genes": ["myc", "cd4"], "expression": [1, 0.5]}}),
    )
    .unwrap();
    assert_eq!(r.perturbation_text(&a).unwrap(), "Drug name: X");
    assert_eq!((r.temperature, r.top_k, r.max_tokens), (TEMPERATURE, TOP_K, MAX_TOKENS));
    assert_eq!(r.control(&a).unwrap().genes, ["MYC", "CD4"]);
    for bad in [
        json!({"perturbation": "x"}),
        json!({"decoder": "tiny"}),
        json!({"decoder": "tiny", "perturbation": "x", "control": "a"}),
        json!({"decoder": "tiny", "perturbation": "x", "control": {"genes": ["A"], "expression": [1, 2]}}),
        json!({"decoder": "tiny", "perturbation": "x", "top_p": 0}),
        json!({"decoder": "tiny", "perturbation": "x", "max_tokens": 0}),
        json!([1]),
    ] {
        assert!(PerturbationRequest::from_json(&bad).is_err(), "{bad}");
    }
    // Unknown genes and decoders, missing samples: errors that say so.
    let r = PerturbationRequest::from_json(&json!({"decoder": "tiny", "knockdown": "NOPE"})).unwrap();
    assert!(format!("{:#}", r.perturbation_text(&a).unwrap_err()).contains("NOPE"));
    assert!(a.expand("{kg:MYC").is_err());
    assert!(format!("{:#}", a.decoder("k562").unwrap_err()).contains("other, tiny"));
    assert!(format!("{:#}", a.sample("other", 0).unwrap_err()).contains("tiny"));
    assert!(a.sample("tiny", 3).is_err());
    let info = info_json(&tiny_dir()).unwrap();
    assert_eq!(info["decoders"], json!(["other", "tiny"]));
    assert_eq!(info["samples"][0], json!({"dataset": "tiny", "cell_line": "TINY1", "cells": 3}));
}

#[test]
fn repository_files() {
    let names = [
        "README.md",
        "config.json",
        "controls_sample.json",
        "decoders/k562/config.json",
        "decoders/k562/mean_delta_global.json",
        "decoders/k562/model.safetensors",
        "decoders/k562/notes.txt",
        "kg_sentences.json",
        "model.safetensors",
    ];
    assert_eq!(
        repo_files(&names),
        [
            "decoders/k562/config.json",
            "decoders/k562/mean_delta_global.json",
            "decoders/k562/model.safetensors",
            "controls_sample.json",
            "kg_sentences.json"
        ]
    );
    assert!(repo_files(&["config.json", "decoders/x/config.json", "controls_sample.json"]).is_empty());
    assert!(!is_cellgemma(Path::new("/nonexistent")));
}

/// The whole pipeline on the tiny Gemma 4: generation (greedy here), then the decoder; the
/// same text given back decodes to the same vectors; the engine's settings are left alone.
#[test]
fn engine_predicts() {
    let mut o = EngineOptions::default();
    o.set("device", "cpu").unwrap();
    let mut e = Engine::load(tiny_dir().to_str().unwrap(), &o).unwrap();
    let before = (e.sampling(), e.config().max_tokens);
    let mut req = PerturbationRequest::new("tiny", "Gene knockdown: {kg:MYC}");
    req.temperature = 0.0;
    req.max_tokens = 6;
    req.seed = Some(3);
    let mut streamed = String::new();
    let p = e
        .perturb(&req, &mut |d| {
            streamed.push_str(d.text);
            Flow::Continue
        })
        .unwrap();
    assert_eq!((e.sampling(), e.config().max_tokens), before);
    assert_eq!(e.context_len(), 0);
    assert!(
        p.prompt_tokens > 300 && p.completion_tokens <= 6,
        "{} {}",
        p.prompt_tokens,
        p.completion_tokens
    );
    assert_eq!(streamed.trim(), p.text);
    assert!(
        p.prompt.contains("Gene knockdown: MYC\nMYC functional MAX\n\nSource: "),
        "{}",
        p.prompt
    );
    assert_eq!(p.genes.len(), tiny::GENES.len());
    assert_eq!(p.reconstruction.expression.len(), tiny::GENES.len());
    // Greedy is deterministic.
    let q = e.perturb(&req, &mut |_| Flow::Continue).unwrap();
    assert_eq!(q.text, p.text);

    // A given text: no generation, and the card's reconstruction.
    let v = e
        .perturb_json(&json!({"decoder": "tiny", "perturbation": "x", "control": 1, "text": "+MYC -ACTB", "top": 2}))
        .unwrap();
    assert_eq!(
        (v["finish_reason"].as_str(), v["usage"]["completion_tokens"].as_u64()),
        (Some("given"), Some(0))
    );
    assert_eq!(v["up"], json!(["MYC"]));
    assert_eq!(v["model"], json!(tiny_dir().file_name().unwrap().to_str().unwrap()));
    let c = assets(&tiny_dir()).unwrap().sample("tiny", 1).unwrap();
    let r = reconstruct("+MYC -ACTB", &c, &assets(&tiny_dir()).unwrap().decoder("tiny").unwrap());
    let lfc: Vec<f32> = serde_json::from_value(v["lfc"].clone()).unwrap();
    assert_eq!(lfc, r.lfc);
    assert_eq!(v["top"].as_array().unwrap().len(), 2);
    let biggest = r.lfc.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
    assert_eq!(v["top"][0]["lfc"].as_f64().unwrap().abs() as f32, biggest);
}
