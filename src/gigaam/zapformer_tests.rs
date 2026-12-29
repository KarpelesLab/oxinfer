//! The Zapformer encoder against the reference's own modules on tiny random checkpoints
//! (`tools/gigaam_zapformer_tiny.py` wrote `tests/data/gigaam_zap/`).

use super::*;
use crate::gigaam::language::Languages;
use crate::safetensors::ModelFiles;
use std::path::PathBuf;

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data/gigaam_zap").join(name)
}

struct Tiny {
    enc: Zapformer,
    lang: Option<Languages>,
    refs: ModelFiles,
}

fn tiny(name: &str) -> Tiny {
    let section: Value = serde_json::from_str(&std::fs::read_to_string(fixture(&format!("{name}_tiny.json"))).unwrap()).unwrap();
    let cfg = ZapformerConfig::from_json(&section["encoder"]).unwrap();
    let files = Weights::new(
        ModelFiles::open_file(&fixture(&format!("{name}_tiny.safetensors")), true).unwrap(),
        "",
    );
    let mut enc = Zapformer::load(&files, "model.encoder.", &cfg).unwrap();
    let lang = Languages::load(
        &files,
        "model.",
        section.get("language_conditioning"),
        &cfg.layer_dims(),
        cfg.d_model(),
    )
    .unwrap()
    .map(|(l, film)| {
        enc.set_film(film);
        l
    });
    Tiny {
        enc,
        lang,
        refs: ModelFiles::open_file(&fixture(&format!("{name}_ref.safetensors")), true).unwrap(),
    }
}

impl Tiny {
    fn cond(&self) -> Option<LanguageConditioning> {
        self.lang.as_ref().map(|l| l.condition(Some("ru-en")).unwrap())
    }
    fn finish(&self, mut x: Vec<f32>, cond: Option<&LanguageConditioning>) -> Vec<f32> {
        if let (Some(l), Some(c)) = (&self.lang, cond) {
            l.fuse(&mut x, c);
        }
        x
    }
    fn check(&self, name: &str, got: &[f32], tol: f32) {
        let want = self.refs.f32(name).unwrap();
        assert_eq!(got.len(), want.len(), "{name}: length");
        let peak = want.iter().fold(0f32, |m, v| m.max(v.abs()));
        let err = got.iter().zip(&want).fold(0f32, |m, (a, b)| m.max((a - b).abs()));
        eprintln!("{name}: max abs diff {err:.3e} (peak {peak:.3})");
        assert!(err <= tol * peak.max(1.0), "{name}: max abs diff {err} over {tol} x {peak}");
    }
}

const TOL: f32 = 2e-5;

fn full_context(name: &str) {
    let t = tiny(name);
    let feats = t.refs.f32("features").unwrap();
    let mels = t.enc.config().in_channels;
    let frames = feats.len() / mels;
    let cond = t.cond();
    if let Some(c) = &cond {
        t.check("embedding", &c.embedding, 1e-6);
    }
    let (x, n, valid) = t.enc.forward(&feats, frames, frames, cond.as_ref()).unwrap();
    assert_eq!((n, valid), (frames.div_ceil(4), frames.div_ceil(4)));
    t.check("full", &t.finish(x, cond.as_ref()), TOL);
    let (x, _, valid) = t.enc.forward(&feats, frames, frames - 22, cond.as_ref()).unwrap();
    assert_eq!(valid, (frames - 22).div_ceil(4));
    t.check("full_valid125", &t.finish(x, cond.as_ref()), TOL);
}

fn chunked_and_streamed(name: &str) {
    let t = tiny(name);
    let feats = t.refs.f32("features").unwrap();
    let mels = t.enc.config().in_channels;
    let frames = feats.len() / mels;
    let cond = t.cond();
    for chunk in [4, 8] {
        let (x, n, _) = t.enc.forward_chunked(&feats, frames, frames, chunk, 8, cond.as_ref()).unwrap();
        assert_eq!(n, frames.div_ceil(4));
        t.check(&format!("chunked{chunk}"), &t.finish(x, cond.as_ref()), TOL);
        let mut state = t.enc.stream_state(chunk, 8);
        let (mut all, mut counts, mut start) = (Vec::new(), Vec::new(), 0);
        for n in [5, 17, 1, 40, 33, 2, 30, frames] {
            let end = (start + n).min(frames);
            let last = end == frames;
            let y = t
                .enc
                .stream(&mut state, &feats[start * mels..end * mels], last, cond.as_ref())
                .unwrap();
            start = end;
            counts.push((y.len() / t.enc.config().d_model()) as i64);
            all.extend(t.finish(y, cond.as_ref()));
            if last {
                break;
            }
        }
        let want: Vec<i64> = t
            .refs
            .bytes(&format!("stream{chunk}_counts"))
            .unwrap()
            .as_chunks::<8>()
            .0
            .iter()
            .map(|b| i64::from_le_bytes(*b))
            .collect();
        assert_eq!(counts, want, "stream{chunk}: frames per call");
        t.check(&format!("stream{chunk}"), &all, TOL);
    }
}

#[test]
fn v4_full_context_matches_reference() {
    full_context("v4");
}

#[test]
fn ml_full_context_matches_reference() {
    full_context("ml");
}

#[test]
fn v4_chunked_and_streamed_match_reference() {
    chunked_and_streamed("v4");
}

#[test]
fn ml_chunked_and_streamed_match_reference() {
    chunked_and_streamed("ml");
}

#[test]
fn language_tags() {
    let t = tiny("ml");
    let l = t.lang.as_ref().unwrap();
    let w = |tag: Option<&str>| l.weights(tag).unwrap();
    assert_eq!(w(None)[..3], [1.0, 0.0, 0.0]);
    assert_eq!(w(Some("auto"))[0], 1.0);
    assert_eq!(w(Some("RU"))[1], 1.0);
    assert_eq!(w(Some("kz"))[3], 1.0, "kz is kk");
    assert_eq!(w(Some("ru-en"))[1..3], [0.5, 0.5]);
    assert_eq!(w(Some(r#"["ru","de"]"#))[1], 0.5);
    let m = w(Some(r#"{"ru": 3, "en": 1}"#));
    assert_eq!(m[1..3], [0.75, 0.25]);
    assert!(l.weights(Some("xx")).unwrap_err().to_string().contains("auto, ru, en, kk, de"));
}

#[test]
fn config_of_the_releases() {
    for (file, layers, film) in [
        ("GigaAM-v4.config.json", 19, false),
        ("GigaAM-Multilingual-v2.config.json", 25, true),
    ] {
        let v: Value = serde_json::from_str(include_str!("../../tests/data/gigaam_zap/release_configs.json")).unwrap();
        let c = &v[file]["cfg"];
        let cfg = ZapformerConfig::from_json(&c["encoder"]).unwrap();
        assert_eq!(cfg.layer_dims().len(), layers);
        assert_eq!(cfg.downsampling, [1, 2, 1]);
        assert_eq!(cfg.chunk_sizes(), [4, 8, 16]);
        assert_eq!(cfg.window(4, 32), (32, 0));
        assert_eq!(cfg.window(-1, 32), (-1, -1));
        assert_eq!(cfg.act, if film { Act::SwishR } else { Act::Silu });
        assert_eq!(cfg.frontend_bins(), 15);
        assert_eq!(c.get("language_conditioning").is_some(), film);
    }
}

/// A real checkpoint against the reference's outputs on the same features
/// (`tools/gigaam_zapformer_ref.py REPO AUDIO PREFIX`): `OXINFER_GIGAAM_REPO` (the HF revision
/// folder), `OXINFER_GIGAAM_REF` (PREFIX), optionally `OXINFER_GIGAAM_LANG`.
#[test]
#[ignore = "needs a real checkpoint and tools/gigaam_zapformer_ref.py's output"]
fn real_checkpoint_matches_reference() {
    let repo = PathBuf::from(std::env::var("OXINFER_GIGAAM_REPO").expect("OXINFER_GIGAAM_REPO"));
    let prefix = std::env::var("OXINFER_GIGAAM_REF").expect("OXINFER_GIGAAM_REF");
    let lang_tag = std::env::var("OXINFER_GIGAAM_LANG").ok();
    let config: Value = serde_json::from_str(&std::fs::read_to_string(repo.join("config.json")).unwrap()).unwrap();
    let c = &config["cfg"];
    let cfg = ZapformerConfig::from_json(&c["encoder"]).unwrap();
    let files = Weights::new(ModelFiles::open(&repo, true).unwrap(), "");
    let t0 = std::time::Instant::now();
    let mut enc = Zapformer::load(&files, "model.encoder.", &cfg).unwrap();
    let lang = Languages::load(&files, "model.", c.get("language_conditioning"), &cfg.layer_dims(), cfg.d_model())
        .unwrap()
        .map(|(l, film)| {
            enc.set_film(film);
            l
        });
    eprintln!("loaded in {:.2?}", t0.elapsed());
    let t = Tiny {
        enc,
        lang,
        refs: ModelFiles::open_file(&PathBuf::from(format!("{prefix}.safetensors")), true).unwrap(),
    };
    let cond = t.lang.as_ref().map(|l| l.condition(lang_tag.as_deref()).unwrap());
    let feats = t.refs.f32("features").unwrap();
    let frames = feats.len() / cfg.in_channels;
    let secs = (frames as f64 * 160.0 + 160.0) / 16000.0;
    let t0 = std::time::Instant::now();
    let (x, _, _) = t.enc.forward(&feats, frames, frames, cond.as_ref()).unwrap();
    let el = t0.elapsed().as_secs_f64();
    eprintln!("full context: {el:.3} s for {secs:.2} s of audio (RTF {:.4})", el / secs);
    t.check("full", &t.finish(x, cond.as_ref()), 1e-3);
    for ms in [160, 320, 640] {
        if t.refs.info(&format!("chunked{ms}")).is_none() {
            continue;
        }
        let chunk = ms / 40;
        let t0 = std::time::Instant::now();
        let (x, _, _) = t.enc.forward_chunked(&feats, frames, frames, chunk, 32, cond.as_ref()).unwrap();
        eprintln!("chunked {ms} ms: {:.3} s", t0.elapsed().as_secs_f64());
        t.check(&format!("chunked{ms}"), &t.finish(x, cond.as_ref()), 1e-3);
        // The same frames streamed 10 feature frames (100 ms) at a time.
        let mut state = t.enc.stream_state(chunk, 32);
        let mut all = Vec::new();
        let t0 = std::time::Instant::now();
        let mels = cfg.in_channels;
        for s in (0..frames).step_by(10) {
            let e = (s + 10).min(frames);
            all.extend(t.finish(
                t.enc.stream(&mut state, &feats[s * mels..e * mels], false, cond.as_ref()).unwrap(),
                cond.as_ref(),
            ));
        }
        all.extend(t.finish(t.enc.stream(&mut state, &[], true, cond.as_ref()).unwrap(), cond.as_ref()));
        let el = t0.elapsed().as_secs_f64();
        eprintln!("streamed {ms} ms: {el:.3} s (RTF {:.4})", el / secs);
        t.check(&format!("encstream{ms}"), &all, 1e-4);
    }
}

/// The recomputed rotary tables (for the conversions that leave them out) against the stored
/// ones of real checkpoints (`OXINFER_GIGAAM_ROPE`: folders separated by `:`): equal.
#[test]
#[ignore = "needs real checkpoints"]
fn rope_tables_match_the_checkpoints() {
    let Ok(dirs) = std::env::var("OXINFER_GIGAAM_ROPE") else {
        return;
    };
    for d in dirs.split(':') {
        let files = ModelFiles::open(std::path::Path::new(d), true).unwrap();
        for q in [32usize, 64] {
            let name = |w: &str| format!("model.encoder.encoder.rope_bank.tables.ed{q}_S10000_b10000.{w}");
            if files.info(&name("cos")).is_none() {
                continue;
            }
            let (cos, sin) = rope_table(q, 10000);
            assert!(files.f32(&name("cos")).unwrap() == cos, "{d}: cos of width {q}");
            assert!(files.f32(&name("sin")).unwrap() == sin, "{d}: sin of width {q}");
            eprintln!("{d}: width {q}, 10000 positions: equal");
        }
    }
}
