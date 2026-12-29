//! Parity with the reference on tiny random checkpoints (`tests/data/gigaam_tiny_*`, written
//! by `tools/gigaam_tiny.py` from the reference package), and checks against the real
//! checkpoints when they are given (`OXINFER_GIGAAM_REF`, see [`real_checkpoints`]).

use super::*;
use std::path::PathBuf;

fn data(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data").join(name)
}

/// The 16-bit mono WAV the fixtures were computed on, as floats (`int16 / 32768`).
fn wav(path: &std::path::Path) -> Vec<f32> {
    let b = std::fs::read(path).unwrap();
    // The `data` chunk.
    let mut p = 12;
    while p + 8 <= b.len() {
        let id = &b[p..p + 4];
        let n = u32::from_le_bytes(b[p + 4..p + 8].try_into().unwrap()) as usize;
        if id == b"data" {
            return b[p + 8..p + 8 + n]
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| i16::from_le_bytes(*c) as f32 / 32768.0)
                .collect();
        }
        p += 8 + n + (n & 1);
    }
    panic!("no data chunk in {}", path.display())
}

fn reference() -> serde_json::Value {
    serde_json::from_slice(&std::fs::read(data("gigaam_tiny.json")).unwrap()).unwrap()
}

fn floats(v: &serde_json::Value) -> Vec<f32> {
    v.as_array().unwrap().iter().map(|x| x.as_f64().unwrap() as f32).collect()
}

fn max_abs(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
}

fn tiny(name: &str) -> GigaAm {
    let ck = config::load_ckpt(&data(&format!("gigaam_tiny_{name}.ckpt"))).unwrap();
    GigaAm::from_checkpoint(ck, &data("")).unwrap()
}

/// Features, encoder output, head logits and the decoded tokens and frames of a tiny model.
fn check(name: &str) -> (GigaAm, serde_json::Value) {
    let r = &reference()[name];
    let m = tiny(name);
    let pcm = wav(&data("gigaam_tiny.wav"));
    let f = m.features.features(&pcm);
    assert_eq!(f.frames, r["frames"].as_u64().unwrap() as usize);
    let df = max_abs(&f.data, &floats(&r["features"]));
    assert!(df < 2e-4, "{name}: features differ by {df}");
    let e = m.encode(&pcm, &EncodeOptions::default()).unwrap();
    assert_eq!(e.frames, r["encoded_frames"].as_u64().unwrap() as usize);
    let de = max_abs(&e.data, &floats(&r["encoded"]));
    assert!(de < 2e-4, "{name}: encoder output differs by {de}");
    eprintln!("{name}: features max abs {df:.2e}, encoder {de:.2e}");
    if let Some(l) = r.get("logits") {
        let Head::Ctc(h) = &m.heads[0].head else { panic!("not CTC") };
        let dl = max_abs(&h.logits(&e), &floats(l));
        assert!(dl < 5e-4, "{name}: logits differ by {dl}");
    }
    if let Some(j) = r.get("first_joint") {
        let Head::Rnnt(h) = &m.heads[0].head else { panic!("not RNN-T") };
        let (g, _) = h.predict(None, None);
        let p = h.project_encoder(&e);
        let dj = max_abs(&h.joint(&p[..p.len() / e.frames], &g), &floats(j));
        assert!(dj < 5e-4, "{name}: joint differs by {dj}");
    }
    if let Some(t) = r.get("tokens") {
        let res = m.transcribe(&pcm, &TranscribeOptions::default()).unwrap();
        let toks: Vec<u32> = t.as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect();
        let frames: Vec<usize> = r["token_frames"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_u64().unwrap() as usize)
            .collect();
        assert_eq!(res[0].tokens, toks, "{name}: tokens");
        assert_eq!(res[0].frames, frames, "{name}: token frames");
        assert_eq!(res[0].text, r["text"].as_str().unwrap(), "{name}: text");
    }
    (m, r.clone())
}

#[test]
fn tiny_rotary_ctc_matches_the_reference() {
    let (m, _) = check("rotary_ctc");
    assert_eq!(m.kind, Kind::Asr);
    assert!(m.heads[0].tokenizer.is_charwise());
}

#[test]
fn tiny_relpos_conv2d_rnnt_matches_the_reference() {
    let (m, _) = check("relpos_rnnt");
    assert_eq!(m.heads[0].max_symbols, 3);
}

#[test]
fn tiny_rotary_after_projections_ssl_matches_the_reference() {
    let (m, _) = check("rotary_after_ssl");
    assert_eq!(m.kind, Kind::Ssl);
    assert!(m.transcribe(&[0.0; 16000], &TranscribeOptions::default()).is_err());
}

#[test]
fn tiny_vad_matches_the_reference() {
    let r = &reference()["vad"];
    let v = vad::Vad::from_checkpoint(config::load_ckpt(&data("gigaam_tiny_vad.ckpt")).unwrap()).unwrap();
    let pcm = wav(&data("gigaam_tiny.wav"));
    let p = v.speech_probs(&pcm).unwrap();
    let d = max_abs(&p, &floats(&r["probs"]));
    assert!(d < 1e-4, "VAD probabilities differ by {d}");
    assert!((v.step_sec - 0.04).abs() < 1e-12);
}

#[test]
fn decode_state_carries_across_calls() {
    // Decoding in two calls with a state gives the tokens of one call (frames offset).
    let m = tiny("rotary_ctc");
    let pcm = wav(&data("gigaam_tiny.wav"));
    let e = m.encode(&pcm, &EncodeOptions::default()).unwrap();
    let h = &m.heads[0].head;
    let whole = h.decode(&e, 10, None);
    let mut st = h.new_state();
    let half = e.frames / 2;
    let a = Encoded::new(e.data[..half * e.dim].to_vec(), e.dim);
    let b = Encoded::new(e.data[half * e.dim..].to_vec(), e.dim);
    let mut t = h.decode(&a, 10, Some(&mut st));
    let u = h.decode(&b, 10, Some(&mut st));
    t.tokens.extend(u.tokens);
    t.frames.extend(u.frames);
    assert_eq!(t, whole);
}

/// Real checkpoints against the reference's outputs (`tools/gigaam_ref.py`):
/// `OXINFER_GIGAAM_REF=ref.json cargo test --release --lib gigaam::tests::real_checkpoints --
/// --ignored`, where each entry of the JSON names a model folder, an audio file (16 kHz WAV) and
/// what the reference gave.
#[test]
#[ignore]
fn real_checkpoints() {
    let Some(path) = std::env::var_os("OXINFER_GIGAAM_REF") else {
        return;
    };
    let all: serde_json::Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    let mut failures = Vec::new();
    for (name, r) in all.as_object().unwrap() {
        let dir = PathBuf::from(r["dir"].as_str().unwrap());
        let t0 = std::time::Instant::now();
        let m = if r.get("vad").is_some() {
            None
        } else {
            Some(GigaAm::load(&dir).unwrap())
        };
        let load = t0.elapsed().as_secs_f64();
        for case in r["cases"].as_array().unwrap() {
            let pcm = wav(std::path::Path::new(case["audio"].as_str().unwrap()));
            let secs = pcm.len() as f64 / SAMPLE_RATE as f64;
            let t1 = std::time::Instant::now();
            let mut line = format!("{name} {}: ", case["audio"].as_str().unwrap());
            match &m {
                None => {
                    let v = vad::Vad::load(&dir).unwrap();
                    let p = v.speech_probs(&pcm).unwrap();
                    let d = max_abs(&p, &floats(&case["probs"]));
                    let b = v.segment(&pcm, &vad::SegmentOptions::default()).unwrap();
                    let rb: Vec<(f64, f64)> = case["boundaries"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|x| (x[0].as_f64().unwrap(), x[1].as_f64().unwrap()))
                        .collect();
                    let same = b.len() == rb.len() && b.iter().zip(&rb).all(|(a, c)| (a.0 - c.0).abs() < 1e-6 && (a.1 - c.1).abs() < 1e-6);
                    line += &format!("probs max abs {d:.2e}, {} segments, same boundaries {same}", b.len());
                    if !same {
                        failures.push(format!("{name}: boundaries {b:?} vs {rb:?}"));
                    }
                }
                Some(m) => {
                    let e = m.encode(&pcm, &EncodeOptions::default()).unwrap();
                    if let Some(enc) = case.get("encoded_head") {
                        // The first frames of the encoder output.
                        let want = floats(enc);
                        line += &format!("encoder max abs {:.2e}, ", max_abs(&e.data[..want.len()], &want));
                    }
                    match m.kind {
                        Kind::Emo => {
                            let p = m.emotions(&pcm).unwrap();
                            let want = floats(&case["probs"]);
                            let got: Vec<f32> = p.iter().map(|x| x.1).collect();
                            line += &format!("emotion probs max abs {:.2e} ({p:?})", max_abs(&got, &want));
                        }
                        Kind::Ssl => {
                            line += &format!("{} frames", e.frames);
                        }
                        Kind::Asr if case.get("segments").is_some() || case.get("segments_e2e").is_some() => {
                            // Long-form: the VAD of OXINFER_GIGAAM_VAD, segments' bounds and texts.
                            let vdir = std::env::var_os("OXINFER_GIGAAM_VAD").expect("OXINFER_GIGAAM_VAD for long-form cases");
                            let v = vad::Vad::load(std::path::Path::new(&vdir)).unwrap();
                            for h in &m.heads {
                                let key = if h.name.is_empty() {
                                    "segments".to_string()
                                } else {
                                    format!("segments_{}", h.name)
                                };
                                let o = TranscribeOptions {
                                    head: (!h.name.is_empty()).then(|| h.name.clone()),
                                    ..Default::default()
                                };
                                let segs = m
                                    .transcribe_longform(&pcm, &v, &vad::SegmentOptions::default(), &o, &mut |_| true)
                                    .unwrap();
                                let want = case[&key].as_array().unwrap();
                                let mut same = 0;
                                for (s, w) in segs.iter().zip(want) {
                                    let ok = (s.start - w[0].as_f64().unwrap()).abs() < 1e-6
                                        && (s.end - w[1].as_f64().unwrap()).abs() < 1e-6
                                        && s.heads[0].text == w[2].as_str().unwrap();
                                    if ok {
                                        same += 1;
                                    } else {
                                        failures.push(format!("{name} {key}: {:?} vs {w:?}", (s.start, s.end, &s.heads[0].text)));
                                    }
                                }
                                if segs.len() != want.len() {
                                    failures.push(format!("{name} {key}: {} segments vs {}", segs.len(), want.len()));
                                }
                                line += &format!("[{}] long-form {same}/{} segments identical; ", h.name, want.len());
                            }
                        }
                        Kind::Asr => {
                            for h in &m.heads {
                                let res = h.transcribe(&e, pcm.len(), true, None);
                                let key = if h.name.is_empty() {
                                    "text".to_string()
                                } else {
                                    format!("text_{}", h.name)
                                };
                                let want = case[&key].as_str().unwrap_or_default();
                                if let (Head::Ctc(c), Some(l)) = (&h.head, case.get("log_probs_head")) {
                                    let want_l = floats(l);
                                    line += &format!("log_probs max abs {:.2e}, ", max_abs(&c.log_probs(&e)[..want_l.len()], &want_l));
                                }
                                let same = res.text == want;
                                line += &format!("[{}] same text {same}; ", h.name);
                                if !same {
                                    failures.push(format!("{name} {}: {:?} vs {want:?}", h.name, res.text));
                                }
                                if let Some(ws) = case.get("words")
                                    && h.name.is_empty()
                                {
                                    let n = ws.as_array().unwrap().len();
                                    let ok = n == res.words.len()
                                        && ws.as_array().unwrap().iter().zip(&res.words).all(|(a, b)| {
                                            a[0].as_str() == Some(b.text.as_str())
                                                && (a[1].as_f64().unwrap() - b.start).abs() < 1e-6
                                                && (a[2].as_f64().unwrap() - b.end).abs() < 1e-6
                                        });
                                    line += &format!("words same {ok} ({n}); ");
                                    if !ok {
                                        let got: Vec<(String, f64, f64)> =
                                            res.words.iter().map(|w| (w.text.clone(), w.start, w.end)).collect();
                                        failures.push(format!("{name}: words differ: {got:?} vs {ws}"));
                                    }
                                }
                            }
                        }
                    }
                }
            }
            let el = t1.elapsed().as_secs_f64();
            eprintln!("{line} | load {load:.2}s, {secs:.1}s audio in {el:.3}s (RTF {:.4})", el / secs);
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

#[test]
fn tiny_through_the_transcriber() {
    // A CDN-style folder (config.json pointing at the checkpoint), loaded as any speech model.
    let dir = crate::testdir::path("gigaam-tiny-transcriber");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::copy(data("gigaam_tiny_relpos_rnnt.ckpt"), dir.join("tiny.ckpt")).unwrap();
    std::fs::write(
        dir.join("config.json"),
        r#"{"model_type": "gigaam", "model_name": "tiny_rnnt", "checkpoint": "tiny.ckpt"}"#,
    )
    .unwrap();
    assert!(is_gigaam_asr(&dir));
    let lo = crate::whisper::TranscriberOptions {
        device: crate::platform::DevicePref::Cpu,
        ..Default::default()
    };
    let t = crate::whisper::Transcriber::load_dir(&dir, &lo).unwrap();
    assert_eq!(t.info().family, "gigaam");
    let pcm = wav(&data("gigaam_tiny.wav"));
    let o = crate::whisper::TranscribeOptions {
        word_timestamps: true,
        ..Default::default()
    };
    let r = t.transcribe_with(&pcm, &o, &mut |_| crate::engine::Flow::Continue).unwrap();
    assert_eq!(r.text, reference()["relpos_rnnt"]["text"].as_str().unwrap());
    assert_eq!(r.segments.len(), 1);
    assert!(!r.segments[0].words.is_empty());
    let bad = crate::whisper::TranscribeOptions {
        transcript_mode: Some("raw".into()),
        ..Default::default()
    };
    assert!(t.transcribe_with(&pcm, &bad, &mut |_| crate::engine::Flow::Continue).is_err());
    let _ = std::fs::remove_dir_all(&dir);
}

/// The Zapformer models end to end against the reference's outputs (`tools/gigaam_zapformer_ref.py`):
/// `OXINFER_GIGAAM_ZAP="NAME=MODEL_DIR=REF.json;..." cargo test --release --lib
/// gigaam::tests::zapformer_real -- --ignored`, the audio in `OXINFER_GIGAAM_AUDIO`. Full-context
/// and chunked transcripts of every head, and the streamed pieces (100 ms pushes, then flush).
#[test]
#[ignore]
fn zapformer_real() {
    let Some(spec) = std::env::var_os("OXINFER_GIGAAM_ZAP") else {
        return;
    };
    let audio = std::env::var_os("OXINFER_GIGAAM_AUDIO").expect("OXINFER_GIGAAM_AUDIO");
    let pcm = wav(std::path::Path::new(&audio));
    let mut failures = Vec::new();
    for item in spec.to_str().unwrap().split(';').filter(|s| !s.is_empty()) {
        let mut parts = item.splitn(3, '=');
        let (name, dir, refp) = (parts.next().unwrap(), parts.next().unwrap(), parts.next().unwrap());
        let r: serde_json::Value = serde_json::from_slice(&std::fs::read(refp).unwrap()).unwrap();
        let m = GigaAm::load(std::path::Path::new(dir)).unwrap();
        let language = r["language"].as_str().map(str::to_string);
        let mut line = format!("{name}:");
        let run = |ms: Option<u32>| -> std::collections::BTreeMap<String, String> {
            let o = TranscribeOptions {
                encode: EncodeOptions {
                    language: language.clone(),
                    future_context_ms: ms,
                },
                ..Default::default()
            };
            m.transcribe(&pcm, &o).unwrap().into_iter().map(|h| (h.head, h.text)).collect()
        };
        for (key, ms) in [
            ("full", None),
            ("chunked160", Some(160)),
            ("chunked320", Some(320)),
            ("chunked640", Some(640)),
        ] {
            let Some(want) = r.get(key) else { continue };
            let t0 = std::time::Instant::now();
            let got = run(ms);
            let el = t0.elapsed().as_secs_f64();
            let mut ok = true;
            for (h, text) in &got {
                if want[h].as_str() != Some(text.as_str()) {
                    ok = false;
                    failures.push(format!("{name} {key} {h}: {text:?} vs {:?}", want[h]));
                }
            }
            line += &format!(" {key} {} ({el:.2}s)", if ok { "same" } else { "DIFFERENT" });
        }
        for ms in [160u32, 320, 640] {
            let Some(want) = r.get(format!("stream{ms}")).and_then(|v| v.as_array()) else {
                continue;
            };
            let t0 = std::time::Instant::now();
            let mut s = m.stream(ms, language.as_deref(), None).unwrap();
            let mut got = Vec::new();
            for piece in pcm.chunks(1600) {
                got.push(s.push(piece).unwrap());
            }
            got.push(s.flush().unwrap());
            let el = t0.elapsed().as_secs_f64();
            let same = got.len() == want.len()
                && got
                    .iter()
                    .zip(want)
                    .all(|(g, w)| g.iter().all(|p| w[&p.head].as_str() == Some(p.text.as_str())));
            if !same {
                failures.push(format!("{name} stream{ms}: pieces differ ({} vs {})", got.len(), want.len()));
            }
            line += &format!(" stream{ms} {} ({el:.2}s)", if same { "same" } else { "DIFFERENT" });
        }
        eprintln!("{line}");
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

/// A GGUF conversion against the checkpoint it was made from (`OXINFER_GIGAAM_GGUF`: lines of
/// `conversion.gguf original-dir [language]`, `OXINFER_GIGAAM_AUDIO`: WAV files separated by
/// `:`): the encoder outputs' largest difference and each head's transcript (full context,
/// and streamed at 160 ms for a Zapformer), the conversion's head named as the original's.
#[test]
#[ignore = "needs GGUF conversions and their original checkpoints"]
fn gguf_conversions() {
    let (Some(list), Some(audio)) = (std::env::var_os("OXINFER_GIGAAM_GGUF"), std::env::var("OXINFER_GIGAAM_AUDIO").ok()) else {
        return;
    };
    let audio: Vec<(String, Vec<f32>)> = audio.split(':').map(|p| (p.to_string(), wav(std::path::Path::new(p)))).collect();
    // (The last original only: they come in groups.)
    let mut original: Option<(String, GigaAm)> = None;
    let mut failures = Vec::new();
    for line in std::fs::read_to_string(list).unwrap().lines().filter(|l| !l.trim().is_empty()) {
        let mut parts = line.split_whitespace();
        let (conv, orig, language) = (parts.next().unwrap(), parts.next().unwrap(), parts.next().unwrap_or(""));
        // `conversion-tag:original-tag` (egorsok's `ru` row is the reference's `ru-en`).
        let (language, orig_language) = match language.split_once(':') {
            Some((a, b)) => (Some(a.to_string()), Some(b.to_string())),
            None if language.is_empty() => (None, None),
            None => (Some(language.to_string()), Some(language.to_string())),
        };
        let t0 = std::time::Instant::now();
        let g = GigaAm::load(std::path::Path::new(conv)).unwrap();
        let load = t0.elapsed().as_secs_f64();
        if original.as_ref().is_none_or(|(p, _)| p != orig) {
            // (The previous one dropped first.)
            drop(original.take());
            original = Some((orig.to_string(), GigaAm::load(std::path::Path::new(orig)).unwrap()));
        }
        let o = &original.as_ref().unwrap().1;
        let eo = EncodeOptions {
            language: language.clone(),
            future_context_ms: None,
        };
        let base = std::path::Path::new(conv).file_name().unwrap().to_string_lossy().to_string();
        for (name, pcm) in &audio {
            let oo = EncodeOptions {
                language: orig_language.clone(),
                future_context_ms: None,
            };
            let (a, b) = (g.encode(pcm, &eo).unwrap(), o.encode(pcm, &oo).unwrap());
            let d = max_abs(&a.data, &b.data);
            let scale = b.data.iter().fold(0f32, |m, v| m.max(v.abs()));
            let to = TranscribeOptions {
                encode: eo.clone(),
                ..Default::default()
            };
            let t1 = std::time::Instant::now();
            let got = g.transcribe(pcm, &to).unwrap();
            let el = t1.elapsed().as_secs_f64();
            let want = o
                .transcribe(
                    pcm,
                    &TranscribeOptions {
                        encode: oo.clone(),
                        ..Default::default()
                    },
                )
                .unwrap();
            let mut line = format!("{base} {name}: load {load:.2}s, encoder max abs {d:.2e} (of {scale:.2}), {el:.2}s");
            for h in &got {
                let w = want
                    .iter()
                    .find(|w| w.head == h.head || (w.head == "e2e" && h.head.is_empty()))
                    .unwrap();
                let (hw, ww): (Vec<&str>, Vec<&str>) = (h.text.split_whitespace().collect(), w.text.split_whitespace().collect());
                let diff = word_distance(&hw, &ww);
                line += &format!(
                    "; head {:?}: {}",
                    h.head,
                    if h.text == w.text {
                        "same text".to_string()
                    } else {
                        format!("{diff} of {} words differ: {:?} vs {:?}", ww.len(), h.text, w.text)
                    }
                );
                if h.text != w.text && std::env::var_os("OXINFER_GIGAAM_GGUF_EXACT").is_some() {
                    failures.push(format!("{base} {name} {}", h.head));
                }
            }
            if g.zapformer().is_some() {
                let stream = |m: &GigaAm, language: Option<&str>| -> String {
                    let mut s = m.stream(160, language, Some("e2e")).unwrap();
                    let mut text = String::new();
                    for piece in pcm.chunks(1600) {
                        for p in s.push(piece).unwrap() {
                            text += &p.text;
                        }
                    }
                    for p in s.flush().unwrap() {
                        text += &p.text;
                    }
                    text
                };
                let (sg, so) = (stream(&g, language.as_deref()), stream(o, orig_language.as_deref()));
                line += &format!("; streamed 160 ms {}", if sg == so { "same" } else { "DIFFERENT" });
            }
            eprintln!("{line}");
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

/// The word-level edit distance of two transcripts.
fn word_distance(a: &[&str], b: &[&str]) -> usize {
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    for (i, x) in a.iter().enumerate() {
        let mut cur = vec![i + 1; b.len() + 1];
        for (j, y) in b.iter().enumerate() {
            cur[j + 1] = (prev[j] + usize::from(x != y)).min(prev[j + 1] + 1).min(cur[j] + 1);
        }
        prev = cur;
    }
    prev[b.len()]
}

/// What batching the long-form segments through the encoder could save
/// (`OXINFER_GIGAAM_LONG="MODEL_DIR VAD_DIR WAV"`): the time of the segments encoded one by one,
/// against the same audio as one sequence (the most a batch of them could share, at more
/// attention work), medians of 5 interleaved runs.
#[test]
#[ignore = "needs a real checkpoint, the VAD and a long recording"]
fn longform_batch_probe() {
    let Some(spec) = std::env::var("OXINFER_GIGAAM_LONG").ok() else {
        return;
    };
    let mut p = spec.split_whitespace();
    let (m, vd, w) = (p.next().unwrap(), p.next().unwrap(), p.next().unwrap());
    let m = GigaAm::load(std::path::Path::new(m)).unwrap();
    let v = vad::Vad::load(std::path::Path::new(vd)).unwrap();
    let pcm = wav(std::path::Path::new(w));
    let bounds = v.segment(&pcm, &vad::SegmentOptions::default()).unwrap();
    let segs: Vec<&[f32]> = bounds
        .iter()
        .map(|&(s, e)| &pcm[(s * 16000.0).round() as usize..((e * 16000.0).round() as usize).min(pcm.len())])
        .collect();
    let joined: Vec<f32> = segs.concat();
    let o = EncodeOptions::default();
    let (mut one, mut all) = (Vec::new(), Vec::new());
    for _ in 0..5 {
        let t = std::time::Instant::now();
        for s in &segs {
            std::hint::black_box(m.encode(s, &o).unwrap());
        }
        one.push(t.elapsed().as_secs_f64());
        let t = std::time::Instant::now();
        std::hint::black_box(m.encode(&joined, &o).unwrap());
        all.push(t.elapsed().as_secs_f64());
    }
    let med = |v: &mut Vec<f64>| {
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        v[v.len() / 2]
    };
    let t = std::time::Instant::now();
    v.segment(&pcm, &vad::SegmentOptions::default()).unwrap();
    let vad_secs = t.elapsed().as_secs_f64();
    eprintln!(
        "{} segments ({:.1} s of {:.1} s): one by one {:.3}s, as one sequence {:.3}s, VAD {:.3}s",
        segs.len(),
        joined.len() as f64 / 16000.0,
        pcm.len() as f64 / 16000.0,
        med(&mut one),
        med(&mut all),
        vad_secs
    );
}
