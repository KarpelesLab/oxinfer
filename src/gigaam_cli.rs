//! The command line of the GigaAM models (`model_type: gigaam`, [`oxinfer::gigaam`]):
//!
//! - speech recognition (`ai-sage/GigaAM-v3@e2e_rnnt`, `gigaam:v2_ctc`, ...): `--transcribe FILE`,
//!   through the Whisper command line ([`crate::whisper_cli`]) and its output formats;
//! - the SSL encoders (`@ssl`, `gigaam:v1_ssl`): `--audio FILE` (or `--transcribe FILE`) prints
//!   each file's embeddings, one `dim`-wide row per 40 ms frame, as a JSON line;
//! - the emotion classifier (`gigaam:emo`): `--audio FILE` prints the probability of each
//!   emotion.

use crate::Args;
use anyhow::{Result, bail};
use oxinfer::gigaam::{EncodeOptions, GigaAm, Kind};
use oxinfer::whisper::Transcriber;
use std::time::Instant;

pub fn run(args: &Args) -> Result<()> {
    let kind = oxinfer::gigaam::peek_kind(&args.model)?;
    if kind == Kind::Asr {
        if args.transcribe.is_none() {
            bail!(
                "{}: a GigaAM speech recognition model: transcribe with --transcribe FILE",
                args.model.display()
            );
        }
        return crate::whisper_cli::run(args);
    }
    let mut files = args.audios.clone();
    files.extend(args.transcribe.iter().cloned());
    files.extend(args.transcribe_more.iter().cloned());
    if files.is_empty() {
        bail!(
            "{}: give the audio with --audio FILE ({})",
            args.model.display(),
            if kind == Kind::Ssl {
                "its embeddings are printed"
            } else {
                "its emotion probabilities are printed"
            }
        );
    }
    if let Some(n) = args.threads {
        let mut o = oxinfer::pool::options();
        o.threads = n;
        oxinfer::pool::configure_with(o);
    }
    let t0 = Instant::now();
    let m = GigaAm::load(&args.model)?;
    eprintln!(
        "[GigaAM {}: {:?}, {} encoder dims; loaded in {:.2}s]",
        if m.name.is_empty() { "model" } else { &m.name },
        m.kind,
        oxinfer::gigaam::Encoder::dim(&*m.encoder),
        t0.elapsed().as_secs_f64()
    );
    for f in &files {
        let pcm = Transcriber::load_audio(f)?;
        let t1 = Instant::now();
        match m.kind {
            Kind::Emo => {
                let probs = m.emotions(&pcm)?;
                if args.format.as_deref() == Some("json") {
                    let o: serde_json::Map<String, serde_json::Value> =
                        probs.iter().map(|(k, v)| (k.clone(), serde_json::Value::from(*v as f64))).collect();
                    println!("{}", serde_json::json!({"file": f.display().to_string(), "emotions": o}));
                } else {
                    println!(
                        "{}: {}",
                        f.display(),
                        probs.iter().map(|(k, v)| format!("{k}: {v:.3}")).collect::<Vec<_>>().join(", ")
                    );
                }
            }
            _ => {
                let e = m.embed(&pcm, &EncodeOptions::default())?;
                let rows: Vec<&[f32]> = e.data.chunks(e.dim.max(1)).collect();
                println!(
                    "{}",
                    serde_json::json!({
                        "file": f.display().to_string(),
                        "frames": e.frames,
                        "dim": e.dim,
                        "frame_secs": 0.04,
                        "embeddings": rows,
                    })
                );
            }
        }
        let secs = pcm.len() as f64 / oxinfer::gigaam::SAMPLE_RATE as f64;
        let el = t1.elapsed().as_secs_f64();
        eprintln!(
            "[{}: {secs:.2} s of audio in {el:.2}s, RTF {:.3}]",
            f.display(),
            el / secs.max(1e-9)
        );
    }
    Ok(())
}
