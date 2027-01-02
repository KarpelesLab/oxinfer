//! Tests of Cohere Transcribe 2 on the tiny random checkpoint of [`super::tiny`] (no downloaded
//! weights needed), and of the pieces with known answers.

use super::*;
use crate::cohere_align::{alignment_normalize, forced_align, merge_tokens, place_word_boundaries};
use crate::platform::DevicePref;
use crate::whisper::{TranscribeOptions, Transcriber, TranscriberOptions};
use std::path::PathBuf;

/// A checkpoint folder removed when dropped.
struct TinyDir(PathBuf);

impl Drop for TinyDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn tiny_dir(name: &str) -> TinyDir {
    let dir = crate::testdir::path(&format!("cohere-tiny-{name}"));
    tiny::write(&dir).unwrap();
    TinyDir(dir)
}

fn tiny(name: &str) -> (Transcriber, TinyDir) {
    let dir = tiny_dir(name);
    let lo = TranscriberOptions {
        // Reuse the accelerator when these tests run together with
        // OXINFER_COHERE_DEVICE=1. Device choice is process-wide.
        device: if device_backend().is_some() {
            DevicePref::Auto
        } else {
            DevicePref::Cpu
        },
        ..Default::default()
    };
    (Transcriber::load_dir(&dir.0, &lo).unwrap(), dir)
}

/// `secs` of two gliding tones and noise, different for each `seed`.
fn audio(secs: f64, seed: u64) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let n = (secs * 16000.0) as usize;
    (0..n)
        .map(|i| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let noise = (s >> 40) as f32 / (1u64 << 23) as f32 - 1.0;
            let t = i as f32 / 16000.0;
            let f = 200.0 + 70.0 * seed as f32 + 30.0 * t;
            // Quiet stretches every 7 s, where long audio is split.
            let gate = if (t % 7.0) > 6.5 { 0.01 } else { 1.0 };
            gate * (0.3 * (std::f32::consts::TAU * f * t).sin() + 0.1 * (std::f32::consts::TAU * 2.7 * f * t).sin() + 0.05 * noise)
        })
        .collect()
}

/// The device these tests compare against the host: the one this process already runs on, or
/// with `OXINFER_COHERE_DEVICE=1` the machine's (installed for the process, so run them alone
/// then: `cargo test --lib cohere_asr::tests::...`). A library test does not install one on its
/// own: the backend is process-wide, and the tests that load with `device=cpu` would then be
/// refused ("this process already runs on cuda").
fn device_backend() -> Option<&'static dyn crate::gpu::Backend> {
    if crate::gpu::initialized() || std::env::var_os("OXINFER_COHERE_DEVICE").is_some_and(|v| v == "1") {
        crate::gpu::ensure(DevicePref::Auto).ok().flatten()
    } else {
        None
    }
}

#[test]
fn config_reads_the_release_layout() {
    let dir = tiny_dir("config");
    let c = CohereConfig::load(&dir.0).unwrap();
    assert_eq!(
        (c.encoder.hidden_size, c.encoder.head_dim, c.encoder.num_hidden_layers),
        (32, 16, 3)
    );
    assert_eq!(
        (c.decoder.num_attention_heads, c.decoder.num_key_value_heads, c.decoder.head_dim),
        (4, 2, 8)
    );
    assert_eq!(c.decoder_start_token_id, tiny::WORD_START);
    assert_eq!(c.max_length, 40);
    assert_eq!(c.languages, ["en", "ja"]);
    assert_eq!(c.transcript_modes, ["verbatim", "clean"]);
    let a = c.alignment.unwrap();
    assert_eq!(
        (a.word_timestamp_layer, a.word_boundary_layer, a.word_boundary_dilations),
        (0, 1, vec![1, 2])
    );
}

#[test]
fn prompt_follows_the_template() {
    let dir = tiny_dir("prompt");
    let m = CohereAsr::load(&dir.0, Quant::Bf16, Quant::Bf16, true).unwrap();
    // ▁ <|startofcontext|> <|startoftranscript|> <|pnc|> <|mode|> <|lang|>
    let p = m.prompt(&Request::default()).unwrap();
    assert_eq!(p, [12, 6, 4, 5, 7, 9]);
    let req = Request {
        language: Some("ja"),
        transcript_mode: Some("clean"),
        ..Default::default()
    };
    assert_eq!(m.prompt(&req).unwrap(), [12, 6, 4, 5, 8, 11]);
    let bad = Request {
        language: Some("fr"),
        ..Default::default()
    };
    assert!(m.prompt(&bad).is_err());
    let bad = Request {
        transcript_mode: Some("tidy"),
        ..Default::default()
    };
    assert!(m.prompt(&bad).is_err());
}

#[test]
fn features_are_normalized_per_bin() {
    let dir = tiny_dir("features");
    let m = CohereAsr::load(&dir.0, Quant::Bf16, Quant::Bf16, true).unwrap();
    let pcm = audio(2.03, 1);
    let f = m.feature_extractor().features(&pcm, 1e-5);
    assert_eq!((f.valid, f.frames), (pcm.len() / 160, pcm.len() / 160 + 1));
    for b in [0, 40, 127] {
        let col: Vec<f64> = (0..f.valid).map(|t| f.data[t * 128 + b] as f64).collect();
        let mean = col.iter().sum::<f64>() / col.len() as f64;
        let var = col.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (col.len() - 1) as f64;
        assert!(
            mean.abs() < 1e-4 && (var.sqrt() - 1.0).abs() < 1e-3,
            "bin {b}: mean {mean}, std {}",
            var.sqrt()
        );
    }
    assert!(
        f.data[f.valid * 128..].iter().all(|&v| v == 0.0),
        "the frame past the audio is padding"
    );
    // The dither is seeded by the length: the same features every time.
    assert_eq!(f.data, m.feature_extractor().features(&pcm, 1e-5).data);
    // The Slaney bank: every filter's area is 2 / its width in Hz, so the peak heights decrease.
    let fb = mel_filters(128, 512, 16000);
    assert!(fb[257..2 * 257].iter().cloned().fold(0f32, f32::max) > fb[127 * 257..].iter().cloned().fold(0f32, f32::max));
}

#[test]
fn long_audio_is_split_at_quiet_points() {
    let c = CohereConfig::load(&tiny_dir("split").0).unwrap().features;
    let short = audio(29.9, 2);
    assert_eq!(split_points(&short, &c), [(0, short.len())]);
    let long = audio(80.0, 2);
    let parts = split_points(&long, &c);
    assert!(parts.len() >= 3, "{parts:?}");
    assert_eq!(parts[0].0, 0);
    assert_eq!(parts.last().unwrap().1, long.len());
    for w in parts.windows(2) {
        assert_eq!(w[0].1, w[1].0);
    }
    for &(a, b) in &parts[..parts.len() - 1] {
        assert!(b - a <= 35 * 16000 && b - a >= 30 * 16000, "{a}..{b}");
    }
    // The first cut in the quiet stretch at 34.5-35 s (6.5-7 s of every 7 s).
    let t = parts[0].1 as f64 / 16000.0;
    assert!((34.5..35.0).contains(&t), "cut at {t} s");
}

#[test]
fn decoder_steps_match_one_pass() {
    let dir = tiny_dir("decoder");
    let m = CohereAsr::load(&dir.0, Quant::Bf16, Quant::Bf16, true).unwrap();
    let f = m.feature_extractor().features(&audio(1.5, 3), 1e-5);
    let enc = m.encode(&f, false);
    assert_eq!(enc.n, f.valid.div_ceil(8));
    let d = m.cfg.encoder.hidden_size;
    let seq = [12u32, 6, 4, 5, 7, 10, 13, 20, 33, 12, 18];
    // All at once vs. the prompt then one token at a time.
    let mut st = m.decoder.start(&enc.states, enc.n, d);
    let whole = m.decoder.step(&mut st, &seq);
    let mut st = m.decoder.start(&enc.states, enc.n, d);
    let mut last = m.decoder.step(&mut st, &seq[..6]);
    for &t in &seq[6..] {
        last = m.decoder.step(&mut st, &[t]);
    }
    let diff = whole.iter().zip(&last).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    assert!(diff < 1e-4, "cached decoding differs by {diff}");
}

#[test]
fn chunks_decoded_together_match_one_at_a_time() {
    // `generate_many` (the chunks' steps in one decoder pass) against `generate` per chunk.
    let dir = tiny_dir("many");
    let m = CohereAsr::load(&dir.0, Quant::Bf16, Quant::Bf16, true).unwrap();
    let encs: Vec<Encoded> = [(1.5, 11), (2.5, 12), (0.8, 13)]
        .iter()
        .map(|&(secs, seed)| m.encode(&m.feature_extractor().features(&audio(secs, seed), 1e-5), false))
        .collect();
    let prompt = m.prompt(&Request::default()).unwrap();
    let req = Request {
        max_new_tokens: Some(12),
        ..Default::default()
    };
    let mut s = crate::sampler::Sampler::new(0.0, 0, 1.0, 0);
    let refs: Vec<&Encoded> = encs.iter().collect();
    let many = m.generate_many(&refs, &prompt, &req, &mut s, &|| false);
    assert_eq!(many.len(), encs.len());
    for (enc, (toks, lp, stopped)) in encs.iter().zip(&many) {
        let (t1, lp1, st1) = m.generate(enc, &prompt, &req, &mut s, &mut |_| Flow::Continue);
        assert_eq!((toks, *stopped), (&t1, st1));
        assert!((lp - lp1).abs() < 1e-3, "{lp} vs {lp1}");
    }
    // Stopped before the first step: every chunk keeps its first token, marked stopped.
    let stopped = m.generate_many(&refs, &prompt, &req, &mut s, &|| true);
    assert!(stopped.iter().all(|(t, _, st)| *st && t.len() <= 1));
}

#[test]
fn encoder_ignores_the_padding_frames() {
    // More zero frames past the audio (a batch padded to a longer input): the same positions
    // and states, as the reference masks them out.
    let dir = tiny_dir("padding");
    let m = CohereAsr::load(&dir.0, Quant::Bf16, Quant::Bf16, true).unwrap();
    let f = m.feature_extractor().features(&audio(1.0, 4), 1e-5);
    let mut g = f.clone();
    g.data.resize((f.frames + 37) * 128, 0.0);
    g.frames += 37;
    let (a, b) = (m.encode(&f, false), m.encode(&g, false));
    assert_eq!(a.n, b.n);
    assert_eq!(a.states, b.states);
}

#[test]
fn metal_device_encoder_matches_host() {
    // The whole-pass encoder of the active backend (Metal: half GEMMs, f32 everything else)
    // against the host path on the same weights, taps included. Nothing to check without one.
    if device_backend().is_none() || crate::gpu::exact() {
        return;
    }
    let dir = crate::testdir::path("cohere-tiny-device");
    tiny::write_encoder(&dir, 320, 2, 256, 3, 9).unwrap();
    let dir = TinyDir(dir);
    let m = CohereAsr::load(&dir.0, Quant::Bf16, Quant::Bf16, true).unwrap();
    for (secs, seed) in [(3.0, 1), (9.5, 2)] {
        let f = m.feature_extractor().features(&audio(secs, seed), 1e-5);
        let host = crate::gpu::on_cpu(|| m.encode(&f, true));
        let dev = m.encode(&f, true);
        if m.encoder.gpu.lock().unwrap().is_none() {
            return; // the backend has no session
        }
        assert_eq!((dev.n, dev.taps.len()), (host.n, host.taps.len()));
        let rel = |a: &[f32], b: &[f32]| {
            let m = b.iter().fold(0f32, |m, v| m.max(v.abs()));
            a.iter().zip(b).fold(0f32, |e, (x, y)| e.max((x - y).abs())) / m
        };
        let e = rel(&dev.states, &host.states);
        assert!(e < 2e-2, "{secs} s: states differ by {e}");
        for ((li, a), (lj, b)) in dev.taps.iter().zip(&host.taps) {
            assert_eq!(li, lj);
            let e = rel(a, b);
            assert!(e < 2e-2, "{secs} s: tap {li} differs by {e}");
        }
    }
}

#[test]
fn device_decoder_matches_host() {
    // The decoder's steps on the active backend's session (Metal: the multi-token matvecs, f32
    // attention) against the host path's, three chunks at once and one alone: the same greedy
    // tokens, about the same mean log-probabilities. Nothing to check without a session.
    if device_backend().is_none() || crate::gpu::exact() {
        return;
    }
    let dir = crate::testdir::path("cohere-tiny-devdec");
    tiny::write_sized(&dir, (32, 2, 48, 3, 5), (128, 4, 2, 32, 192, 2)).unwrap();
    let dir = TinyDir(dir);
    let m = CohereAsr::load(&dir.0, Quant::Bf16, Quant::Bf16, true).unwrap();
    let encs: Vec<Encoded> = [(1.5, 21), (2.5, 22), (0.8, 23)]
        .iter()
        .map(|&(secs, seed)| crate::gpu::on_cpu(|| m.encode(&m.feature_extractor().features(&audio(secs, seed), 1e-5), false)))
        .collect();
    let prompt = m.prompt(&Request::default()).unwrap();
    let req = Request {
        max_new_tokens: Some(12),
        ..Default::default()
    };
    let mut s = crate::sampler::Sampler::new(0.0, 0, 1.0, 0);
    for refs in [encs.iter().collect::<Vec<_>>(), vec![&encs[1]]] {
        let host = crate::gpu::on_cpu(|| m.generate_many(&refs, &prompt, &req, &mut s, &|| false));
        let Some(dev) = m.generate_many_device(&refs, &prompt, &req, &mut s, &|| false) else {
            eprintln!("device_decoder_matches_host: no device session, nothing compared");
            return;
        };
        assert_eq!(dev.len(), host.len());
        for ((t1, lp1, _), (t2, lp2, _)) in dev.iter().zip(&host) {
            assert_eq!(t1, t2);
            assert!((lp1 - lp2).abs() < 1e-3, "{lp1} vs {lp2}");
        }
    }
}

#[test]
fn greedy_group_restarts_after_a_failed_decoder_step() {
    use crate::gpu::cohere::{DecSession, Decoder};
    use std::sync::{Arc, atomic::AtomicUsize};

    if device_backend().is_none() || crate::gpu::exact() || std::env::var("OXINFER_COHERE_DEC_DEVICE").is_ok_and(|v| v == "0") {
        return;
    }
    // The first logits force a token. A subsequent failure must discard
    // this partial group, leaving exactly the ordinary host result.
    struct FailAfterPrompt {
        start: bool,
        steps: Arc<AtomicUsize>,
    }
    impl DecSession for FailAfterPrompt {
        fn start(&mut self, _: &Decoder, _: &[Vec<(Vec<f32>, Vec<f32>)>], _: &[usize], _: usize) -> bool {
            self.start
        }

        fn step(&mut self, m: &Decoder, _: &[usize], _: &[f32], _: &[f32], _: &[f32], logits: Option<&mut [f32]>) -> bool {
            let Some(logits) = logits else { return true };
            if self.steps.fetch_add(1, Ordering::Relaxed) > 0 {
                return false;
            }
            for row in logits.chunks_exact_mut(m.vocab) {
                row.fill(-10.);
                row[0] = 10.;
            }
            true
        }
    }
    let dir = TinyDir(crate::testdir::path("cohere-tiny-restart"));
    tiny::write_sized(&dir.0, (32, 2, 48, 3, 5), (128, 4, 2, 32, 192, 2)).unwrap();
    let m = CohereAsr::load(&dir.0, Quant::Bf16, Quant::Bf16, true).unwrap();
    if m.decoder.device().is_none() {
        return; // This backend declined the decoder weights.
    }
    let enc = crate::gpu::on_cpu(|| m.encode(&m.feature_extractor().features(&audio(0.7, 7), 1e-5), false));
    let req = Request {
        max_new_tokens: Some(4),
        ..Default::default()
    };
    let prompt = m.prompt(&req).unwrap();
    let steps = Arc::new(AtomicUsize::new(0));
    let run = |start| {
        *m.decoder.gpu.lock().unwrap() = Some(Box::new(FailAfterPrompt {
            start,
            steps: Arc::clone(&steps),
        }));
        let mut sampler = crate::sampler::Sampler::new(0., 0, 1., 0);
        m.generate_many(&[&enc, &enc], &prompt, &req, &mut sampler, &|| false)
    };
    let host = run(false);
    assert_eq!(run(true), host);
    assert_eq!(steps.load(Ordering::Relaxed), 2);
}

#[cfg(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32"))))]
fn cuda_backend() -> Option<&'static dyn crate::gpu::Backend> {
    device_backend().filter(|be| !crate::gpu::exact() && be.as_any().is_some_and(|a| a.is::<crate::cuda::CudaBackend>()))
}

#[cfg(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32"))))]
#[test]
fn cuda_device_decoder_keeps_each_slots_history() {
    let Some(be) = cuda_backend() else { return };
    device_decoder_keeps_each_slots_history(be, &[128, 160]);
}

#[cfg(all(feature = "gpu", any(target_os = "macos", target_os = "ios"), target_arch = "aarch64"))]
#[test]
fn metal_device_decoder_keeps_each_slots_history() {
    let Some(be) = device_backend().filter(|_| !crate::gpu::exact()) else {
        return;
    };
    // One thread per head dimension. The emulated threadgroup cap can exclude wider heads.
    let widths = [32, 128, 160, 256];
    let cap = crate::metal::guard::cap().unwrap_or(256);
    device_decoder_keeps_each_slots_history(be, &widths[..widths.partition_point(|&w| w <= cap)]);
}

#[cfg(all(
    feature = "gpu",
    any(
        not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32")),
        all(any(target_os = "macos", target_os = "ios"), target_arch = "aarch64")
    )
))]
fn device_decoder_keeps_each_slots_history(be: &'static dyn crate::gpu::Backend, widths: &[usize]) {
    if std::env::var("OXINFER_COHERE_DEC_DEVICE").is_ok_and(|v| v == "0") {
        return;
    }
    // Real width heads, uneven cross lengths, both sides of an eight-row
    // weight sweep, and a wider head requiring two value reductions.
    let dir = TinyDir(crate::testdir::path("cohere-tiny-device-dec"));
    for &hd in widths {
        tiny::write_sized(&dir.0, (32, 2, 48, 3, 5), (hd * 2, 2, 1, hd, 384, 2)).unwrap();
        let m = CohereAsr::load(&dir.0, Quant::Bf16, Quant::Bf16, true).unwrap();
        let dec = &m.decoder;
        let dd = dec.device().unwrap();
        let mut sess = be.cohere_dec_session().expect("device decoder session");
        let ns = [1, 2, 17, 41, 3, 5, 32, 33, 9, 10, 12, 15, 16, 4, 11, 337];
        let (cross, mut states): (Vec<_>, Vec<_>) = crate::gpu::on_cpu(|| {
            ns.iter()
                .enumerate()
                .map(|(i, &n)| {
                    let x: Vec<f32> = (0..n * 32).map(|j| ((i * 167 + j * 47) % 251) as f32 / 125. - 1.).collect();
                    (dec.cross_kv(&x, n, 32), dec.start(&x, n, 32))
                })
                .unzip()
        });
        assert!(!sess.start(&dd, &cross, &ns, 0));
        assert!(!sess.start(&dd, &cross, &ns[1..], 6));
        assert!(sess.start(&dd, &cross, &ns, 6));
        let all = (0..16).collect::<Vec<_>>();
        let rev = (0..16).rev().collect::<Vec<_>>();
        let batch: &[&[usize]] = &[&all, &all, &rev, &rev[..9], &[15, 7, 0], &[2, 9, 15], &[0]];
        for (step, &slots) in batch.iter().enumerate() {
            let ids: Vec<u32> = slots.iter().map(|i| ((i * 5 + step) % tiny::VOCAB) as u32).collect();
            let x = dec.embed_rows(&ids);
            let pos = slots.iter().map(|&i| states[i].pos).collect::<Vec<_>>();
            let (cos, sin) = rope_tables(&pos, &dec.inv_freq);
            let mut logits = vec![f32::NAN; slots.len() * tiny::VOCAB];
            if step == 2 {
                let mut other = dec.device().unwrap();
                other.layers.swap(0, 1);
                assert!(!sess.step(&other, slots, &x, &cos, &sin, Some(&mut logits)));
            }
            if step == 0 {
                assert!(!sess.step(&dd, &[0; 16], &x, &cos, &sin, None));
                assert!(!sess.step(&dd, slots, &x, &cos, &sin, Some(&mut logits[1..])));
            }
            assert!(sess.step(&dd, slots, &x, &cos, &sin, (step > 0).then_some(&mut logits[..])));
            for ((&slot, &id), out) in slots.iter().zip(&ids).zip(logits.as_chunks::<{ tiny::VOCAB }>().0) {
                let host = crate::gpu::on_cpu(|| dec.step(&mut states[slot], &[id]));
                if step > 0 {
                    assert!(out.iter().all(|x| x.is_finite()));
                    let err = host.iter().zip(out).fold(0f32, |e, (a, b)| e.max((a - b).abs()));
                    assert!(err < 2e-4, "hd={hd}, step={step}, slot={slot}: {err}");
                }
            }
        }
        // Slot 15 has reached the six-row limit. A fresh group clears it.
        let row = dec.embed_rows(&[1]);
        let (cos, sin) = rope_tables(&[0], &dec.inv_freq);
        assert!(!sess.step(&dd, &[15], &row, &cos, &sin, None));
        assert!(sess.start(&dd, &cross[..1], &ns[..1], 1));
        assert!(sess.step(&dd, &[0], &row, &cos, &sin, Some(&mut [0.; tiny::VOCAB])));
        // A rejected start cannot leave the preceding group's cache usable.
        assert!(sess.start(&dd, &cross[..1], &ns[..1], 1));
        assert!(!sess.start(&dd, &cross, &ns[..1], 1));
        assert!(!sess.step(&dd, &[0], &row, &cos, &sin, None));
    }
}

#[cfg(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32"))))]
#[test]
fn cuda_device_decoder_projects_chunk_cross_keys() {
    let Some(be) = cuda_backend() else { return };
    device_decoder_projects_chunk_cross_keys(be);
}

#[cfg(all(feature = "gpu", any(target_os = "macos", target_os = "ios"), target_arch = "aarch64"))]
#[test]
fn metal_device_decoder_projects_chunk_cross_keys() {
    let Some(be) = device_backend().filter(|_| !crate::gpu::exact()) else {
        return;
    };
    device_decoder_projects_chunk_cross_keys(be);
}

#[cfg(all(
    feature = "gpu",
    any(
        not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32")),
        all(any(target_os = "macos", target_os = "ios"), target_arch = "aarch64")
    )
))]
fn device_decoder_projects_chunk_cross_keys(be: &'static dyn crate::gpu::Backend) {
    if std::env::var("OXINFER_COHERE_DEC_DEVICE").is_ok_and(|v| v == "0") {
        return;
    }
    let dir = TinyDir(crate::testdir::path("cohere-tiny-device-cross"));
    tiny::write_sized(&dir.0, (64, 2, 96, 3, 5), (256, 2, 1, 128, 384, 2)).unwrap();
    let m = CohereAsr::load(&dir.0, Quant::Bf16, Quant::Bf16, true).unwrap();
    let dec = &m.decoder;
    let mut sess = be.cohere_dec_session().expect("device decoder session");
    let dd = dec.device().unwrap();
    let cross = dec.device_cross(64).unwrap();
    assert!(sess.projects_cross());
    let ns = [1, 339, 17];
    let enc = ns
        .iter()
        .enumerate()
        .map(|(i, &n)| {
            (0..n * 64)
                .map(|j| (((j * 93 + i * 23) % 223) as f32 / 111. - 1.) * [0.01, 4., 0.5][i])
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let refs = enc.iter().map(Vec::as_slice).collect::<Vec<_>>();
    let host = crate::gpu::on_cpu(|| refs.iter().zip(ns).map(|(x, n)| dec.cross_kv(x, n, 64)).collect::<Vec<_>>());
    let slots = [2, 0, 1];
    let x = dec.embed_rows(&[1, 2, 3]);
    let (cos, sin) = rope_tables(&[0; 3], &dec.inv_freq);
    let mut reference = vec![f32::NAN; tiny::VOCAB * 3];
    let mut out = reference.clone();
    assert!(sess.start(&dd, &host, &ns, 8));
    assert!(sess.step(&dd, &slots, &x, &cos, &sin, Some(&mut reference)));
    assert!(!sess.start_encoded(&dd, &cross, &refs[..2], &ns, 8));
    assert!(!sess.step(&dd, &slots, &x, &cos, &sin, None));
    assert!(!sess.start_encoded(&dd, &cross, &refs, &[2, 339, 17], 8));
    assert!(sess.start_encoded(&dd, &cross, &refs, &ns, 8));
    assert!(sess.step(&dd, &slots, &x, &cos, &sin, Some(&mut out)));
    assert!(out.iter().chain(&reference).all(|x| x.is_finite()));
    let err = reference.iter().zip(&out).fold(0f32, |e, (a, b)| e.max((a - b).abs()));
    assert!(err < 2e-3, "projected logits differ by {err}");
}

#[cfg(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32"))))]
#[test]
fn cuda_device_subsampling_matches_host() {
    if cuda_backend().is_some() {
        device_subsampling_matches_host(32);
    }
}

#[cfg(all(feature = "gpu", any(target_os = "macos", target_os = "ios"), target_arch = "aarch64"))]
#[test]
fn metal_device_subsampling_matches_host() {
    if device_backend().is_some() && !crate::gpu::exact() {
        device_subsampling_matches_host(64);
    }
}

#[cfg(all(
    feature = "gpu",
    any(
        not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32")),
        all(any(target_os = "macos", target_os = "ios"), target_arch = "aarch64")
    )
))]
fn device_subsampling_matches_host(small: usize) {
    if std::env::var("OXINFER_COHERE_DEVICE").is_ok_and(|v| v == "0") {
        return;
    }
    let dir = TinyDir(crate::testdir::path("cohere-tiny-device-sub"));
    // All eight residues of the three stride-two stages. Include one input
    // with the full model's channel count and a partial final tile.
    for (channels, lengths) in [(small, &[1usize, 2, 3, 4, 5, 6, 7, 8, 111][..]), (256, &[73, 520][..])] {
        tiny::write_with_channels(&dir.0, (128, 2, 256, 3, 9), (32, 4, 2, 8, 48, 2), channels).unwrap();
        let m = CohereAsr::load(&dir.0, Quant::Bf16, Quant::Bf16, true).unwrap();
        let enc = &m.encoder;
        let taps = m.tap_blocks(true);
        for &frames in lengths {
            let x = (0..frames * 128)
                .map(|i| ((i * 137 + i / 29) % 253) as f32 / 125. - 1.)
                .collect::<Vec<_>>();
            let host = crate::gpu::on_cpu(|| enc.forward(&x, frames, frames, &taps));
            let dev = enc
                .forward_device(EncoderInput::Features(&x), host.n, &taps)
                .expect("device subsampling pass");
            assert_eq!(dev.n, frames.div_ceil(8));
            assert_eq!(dev.taps.len(), host.taps.len());
            let check = |a: &[f32], b: &[f32]| {
                assert_eq!(a.len(), b.len());
                assert!(a.iter().chain(b).all(|x| x.is_finite()));
                let scale = b.iter().fold(0f32, |v, x| v.max(x.abs()));
                let err = a.iter().zip(b).fold(0f32, |v, (a, b)| v.max((a - b).abs())) / scale;
                assert!(err < 0.01, "frames={frames}, channels={channels}, relative error={err}");
            };
            check(&dev.states, &host.states);
            for ((a, xa), (b, xb)) in dev.taps.iter().zip(&host.taps) {
                assert_eq!(a, b);
                check(xa, xb);
            }
        }
    }
}

#[cfg(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32"))))]
#[test]
fn cuda_device_encoder_matches_host() {
    // CUDA's whole-pass encoder (f16 GEMM rows with a scale per row, f32 everything else) against
    // the host path on the same weights, taps included: the pass must be taken. Nothing to check
    // without a CUDA device.
    if cuda_backend().is_none() {
        return;
    }
    let dir = crate::testdir::path("cohere-tiny-cuda");
    tiny::write_encoder(&dir, 320, 2, 256, 3, 9).unwrap();
    let dir = TinyDir(dir);
    let m = CohereAsr::load(&dir.0, Quant::Bf16, Quant::Bf16, true).unwrap();
    let rel = |a: &[f32], b: &[f32]| {
        let m = b.iter().fold(0f32, |m, v| m.max(v.abs()));
        a.iter().zip(b).fold(0f32, |e, (x, y)| e.max((x - y).abs())) / m
    };
    // 3 s: fewer positions than a GEMM tile; 9.5 s: more than the attention's key tiles hold.
    for (secs, seed) in [(3.0, 1), (9.5, 2)] {
        let f = m.feature_extractor().features(&audio(secs, seed), 1e-5);
        let host = crate::gpu::on_cpu(|| m.encode(&f, true));
        let x = m.encoder.subsample(&f.data, f.frames, f.valid);
        let dev = m
            .encoder
            .forward_device(EncoderInput::Subsampled(&x), host.n, &m.tap_blocks(true))
            .expect("the CUDA encoder pass was declined");
        assert_eq!((dev.n, dev.taps.len()), (host.n, host.taps.len()));
        let e = rel(&dev.states, &host.states);
        assert!(e < 5e-3, "{secs} s: states differ by {e}");
        for ((li, a), (lj, b)) in dev.taps.iter().zip(&host.taps) {
            assert_eq!(li, lj);
            let e = rel(a, b);
            assert!(e < 5e-3, "{secs} s: tap {li} differs by {e}");
        }
    }
}

#[test]
fn transcribes_through_the_transcriber() {
    let (asr, _dir) = tiny("transcriber");
    assert_eq!(asr.info().family, "cohere-transcribe");
    let pcm = audio(3.0, 5);
    let o = TranscribeOptions::default();
    let t = asr.transcribe(&pcm, &o).unwrap();
    assert_eq!(t.segments.len(), 1);
    assert_eq!(t.language, "");
    assert!(t.stats.tokens <= 40 - 6);
    let again = asr.transcribe(&pcm, &o).unwrap();
    assert_eq!(t.text, again.text);
    assert_eq!(t.segments[0].tokens, again.segments[0].tokens);
    // A batch gives each input what it gets alone.
    let other = audio(2.0, 6);
    let both = asr.transcribe_batch(&[&pcm, &other], &o).unwrap();
    assert_eq!(both[0].segments[0].tokens, t.segments[0].tokens);
    assert_eq!(both[1].segments[0].tokens, asr.transcribe(&other, &o).unwrap().segments[0].tokens);
    // The language by name; the clean mode.
    let o2 = TranscribeOptions {
        language: Some("english".into()),
        transcript_mode: Some("clean".into()),
        ..Default::default()
    };
    assert_eq!(asr.transcribe(&pcm, &o2).unwrap().language, "en");
    // Long audio: a segment per chunk, in order.
    let long = asr.transcribe(&audio(75.0, 7), &o).unwrap();
    assert!(long.segments.len() >= 3);
    assert!(long.segments.windows(2).all(|w| w[0].end == w[1].start));
    // What the model does not do.
    for bad in [
        TranscribeOptions {
            task: Some(crate::whisper::Task::Translate),
            ..Default::default()
        },
        TranscribeOptions {
            beam_size: Some(2),
            ..Default::default()
        },
        TranscribeOptions {
            transcript_mode: Some("tidy".into()),
            ..Default::default()
        },
        TranscribeOptions {
            language: Some("fr".into()),
            ..Default::default()
        },
    ] {
        assert!(asr.transcribe(&pcm, &bad).is_err());
    }
    assert!(asr.detect_language(&pcm).is_err());
}

#[test]
fn word_timestamps_are_ordered() {
    let (asr, _dir) = tiny("words");
    let o = TranscribeOptions {
        word_timestamps: true,
        max_new_tokens: Some(30),
        ..Default::default()
    };
    // A transcript of letters makes words (the random model may give few).
    let pcm = audio(4.0, 8);
    let t = asr.transcribe(&pcm, &o).unwrap();
    let words: Vec<_> = t.segments.iter().flat_map(|s| s.words.iter()).collect();
    for w in &words {
        assert!(w.start < w.end && w.end <= 4.0 + 1e-9, "{w:?}");
    }
    for p in words.windows(2) {
        assert!(p[0].end <= p[1].start + 1e-9, "{p:?}");
    }
    // Timing a given text directly: one span per word with letters.
    let m = asr.cohere().unwrap();
    let f = m.feature_extractor().features(&pcm, 1e-5);
    let enc = m.encode(&f, true);
    let al = m.aligner.as_ref().unwrap();
    let (w, err) = al.align(&m.tok, "hello big world.", false, &enc, &f).unwrap();
    assert_eq!(
        w.iter().map(|x| x.0.as_str()).collect::<Vec<_>>(),
        ["hello", "big", "world."],
        "{err:?}"
    );
    assert!(w.windows(2).all(|p| p[0].2 <= p[1].1));
}

#[test]
fn alignment_text_normalization() {
    assert_eq!(alignment_normalize("  Hello,   world!  "), "Hello world");
    assert_eq!(alignment_normalize("3.5 vs. 3,5 and .5"), "3.5 vs 35 and 5");
    assert_eq!(alignment_normalize("١٫٥"), "١.٥");
    assert_eq!(alignment_normalize("(RockTiv, 2002)"), "RockTiv 2002");
    assert_eq!(alignment_normalize("l'université"), "luniversité");
}

#[test]
fn forced_alignment_takes_the_best_path() {
    // Three frames, labels [1, 2] over classes {0: blank, 1, 2}: the frame most likely to be
    // each label takes it.
    let ln = |p: f32| p.ln();
    let lp = [
        ln(0.1),
        ln(0.8),
        ln(0.1), // frame 0: label 1
        ln(0.8),
        ln(0.1),
        ln(0.1), // frame 1: blank
        ln(0.1),
        ln(0.1),
        ln(0.8), // frame 2: label 2
    ];
    let path = forced_align(&lp, 3, &[1, 2], 0).unwrap();
    assert_eq!(path, [1, 0, 2]);
    assert_eq!(merge_tokens(&path, 0), [(0, 1), (2, 3)]);
    // A repeated label needs a blank between: two frames are too few.
    assert!(forced_align(&lp[..6], 3, &[1, 1], 0).is_none());
    assert_eq!(forced_align(&lp, 3, &[1, 1], 0).unwrap(), [1, 0, 1]);
}

#[test]
fn word_boundaries_move_to_the_scores() {
    // One word anchored at (10, 20): the start score peaks at 12, the end at 25.
    let mut s = vec![-5.0f64; 40];
    let mut e = vec![-5.0f64; 40];
    s[12] = 0.0;
    e[25] = 0.0;
    let b = place_word_boundaries(&s, &e, &[(10.0, 20.0)], 8.0, 0.05, 6).unwrap();
    assert_eq!(b, [(12, 25)]);
    // Two words cannot overlap: the second starts at or after the first's end.
    let mut e2 = e.clone();
    e2[30] = 0.0;
    let mut s2 = s.clone();
    s2[22] = 0.0;
    let b = place_word_boundaries(&s2, &e2, &[(10.0, 20.0), (21.0, 28.0)], 8.0, 0.05, 6).unwrap();
    assert!(b[0].0 < b[0].1 && b[0].1 <= b[1].0 && b[1].0 < b[1].1, "{b:?}");
    assert!(b.iter().all(|&(a, z)| z - a >= 6));
    // No room: two six-frame words in eight frames.
    assert!(place_word_boundaries(&s[..8], &e[..8], &[(1.0, 3.0), (4.0, 6.0)], 2.0, 0.05, 6).is_none());
}

#[test]
fn chinese_and_japanese_script() {
    assert!(is_chinese_or_japanese_script("ロスビー数が小さいほど"));
    assert!(is_chinese_or_japanese_script("社会化の重要性, 1つ"));
    assert!(!is_chinese_or_japanese_script("Hello 世界"));
    assert!(!is_chinese_or_japanese_script("에어로스미스는"));
}
