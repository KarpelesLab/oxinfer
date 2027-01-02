//! Speech to text through the library:
//! `cargo run --release --example transcribe -- MODEL AUDIO [options]`
//! (MODEL is a local directory or a repo id such as openai/whisper-small; AUDIO is any file
//! oxideav decodes, or raw 16 kHz f32 samples with `--raw`).
//!
//! Options: `--language xx`, `--translate`, `--timestamps`, `--words`, `--fallback`,
//! `--beam N` (beam search; `--patience P`, `--length-penalty A`), `--best-of N` and `--temperature T` (sampling),
//! `--also AUDIO` (repeatable: more inputs, transcribed with the first as a batch of `--batch N`; `--json` then prints
//! an array), `--max-new N`,
//! `--prompt TEXT`, `--condition` (on previous text), `--json`, `--precision f32|f16|bf16`, `--quant q8|q4` (decoder),
//! `--device cpu|metal|...`, `--threads N`, `--profile`, `--dump DIR` (Whisper only, writes the first window's
//! log-mel features, encoder output and first-step logits as f32 files, plus the PCM, for reference comparisons).
//!
//! `--warmup N --reps N` times repeated transcriptions with the same loaded model and PCM. Defaults to zero
//! warm-ups and one timed run. The example prints only the last transcript and sends timings to stderr.
//! Batch timings measure the whole batch because some encoder and decoder passes serve several inputs.

use oxinfer::engine::Flow;
use oxinfer::whisper::{Segment, Task, TranscribeOptions, Transcriber, TranscriberOptions, mel};
use std::path::{Path, PathBuf};
use std::time::Instant;

fn write_f32(path: &Path, v: &[f32]) -> anyhow::Result<()> {
    std::fs::write(path, v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())?;
    Ok(())
}

fn show_segment(s: &Segment) {
    println!("[{:7.2} -> {:7.2}] {}", s.start, s.end, s.text);
    for w in &s.words {
        println!("    {:7.2} {:7.2} {:.2} {}", w.start, w.end, w.probability, w.word);
    }
}

fn median_ms(mut secs: Vec<f64>) -> f64 {
    secs.sort_unstable_by(f64::total_cmp);
    let mid = secs.len() / 2;
    500.0 * (secs[(secs.len() - 1) / 2] + secs[mid])
}

fn main() -> anyhow::Result<()> {
    let mut args = std::env::args().skip(1);
    let usage = "usage: transcribe MODEL AUDIO [--also AUDIO]... [--batch N] [--warmup N] [--reps N] [--language xx] [--translate] [--timestamps] [--words] [--fallback] [--beam N] [--patience P] [--length-penalty A] [--best-of N] [--temperature T] [--max-new N] [--prompt TEXT] [--condition] [--json] [--raw] [--precision P] [--quant Q] [--device D] [--threads N] [--dump DIR]";
    let model = args.next().expect(usage);
    let audio = PathBuf::from(args.next().expect(usage));
    let mut lo = TranscriberOptions::default();
    let mut o = TranscribeOptions::default();
    let (mut json, mut raw, mut dump, mut profile) = (false, false, None::<PathBuf>, false);
    let mut also: Vec<PathBuf> = Vec::new();
    let (mut warmup, mut reps) = (0usize, 1usize);
    while let Some(a) = args.next() {
        let mut val = || args.next().unwrap_or_else(|| panic!("{a} needs a value"));
        match a.as_str() {
            "--language" => o.language = Some(val()),
            "--translate" => o.task = Some(Task::Translate),
            "--timestamps" => o.timestamps = true,
            "--words" => o.word_timestamps = true,
            "--fallback" => o = o.with_fallback(),
            "--beam" => o.beam_size = Some(val().parse()?),
            "--patience" => o.patience = Some(val().parse()?),
            "--length-penalty" => o.length_penalty = Some(val().parse()?),
            "--best-of" => o.best_of = Some(val().parse()?),
            "--temperature" => o.temperatures = vec![val().parse()?],
            "--max-new" => o.max_new_tokens = Some(val().parse()?),
            "--batch" => o.batch_size = val().parse()?,
            "--also" => also.push(PathBuf::from(val())),
            "--prompt" => o.initial_prompt = Some(val()),
            "--condition" => o.condition_on_prev_tokens = true,
            "--warmup" => warmup = val().parse()?,
            "--reps" => reps = val().parse()?,
            "--json" => json = true,
            "--raw" => raw = true,
            "--precision" => lo.set("precision", &val())?,
            "--quant" => lo.set("decoder", &val())?,
            "--device" => lo.set("device", &val())?,
            "--threads" => lo.set("threads", &val())?,
            "--dump" => dump = Some(PathBuf::from(val())),
            "--profile" => profile = true,
            _ => panic!("unknown option {a}\n{usage}"),
        }
    }
    anyhow::ensure!(reps > 0, "--reps must be positive");
    oxinfer::hf::set_hub(oxinfer::hf::Hub::Auto);
    let asr = Transcriber::load(&model, &lo)?;
    let info = asr.info();
    anyhow::ensure!(dump.is_none() || info.family == "whisper", "--dump requires a Whisper model");
    eprintln!(
        "[{} d={} enc {}L dec {}L, {} mels, encoder {}, decoder {}, device {}, {:.2}s]",
        info.family,
        info.d_model,
        info.encoder_layers,
        info.decoder_layers,
        info.n_mels,
        info.encoder.as_str(),
        info.decoder.as_str(),
        info.device,
        info.load_secs
    );
    let load = |audio: &Path| -> anyhow::Result<Vec<f32>> {
        Ok(if raw {
            std::fs::read(audio)?
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect()
        } else {
            Transcriber::load_audio(audio)?
        })
    };
    let pcm: Vec<f32> = load(&audio)?;
    if let Some(d) = &dump {
        std::fs::create_dir_all(d)?;
        write_f32(&d.join("pcm.f32"), &pcm)?;
        let m = asr.model();
        let feats = mel::log_mel(&pcm, m.cfg.num_mel_bins);
        write_f32(&d.join("mel.f32"), &feats.data)?;
        let enc = m.encode(&feats.window(0));
        write_f32(&d.join("enc.f32"), &enc)?;
        // First-step logits after <|startoftranscript|> [<|en|> <|transcribe|>] <|notimestamps|>.
        let sp = asr.special();
        let mut ids = vec![sp.sot];
        if sp.multilingual {
            ids.push(sp.language_token(o.language.as_deref().unwrap_or("en"))?);
            ids.push(sp.transcribe.unwrap());
        }
        ids.push(sp.no_timestamps);
        let cross = m.cross_kv(&enc);
        let mut st = m.new_state();
        let h = m.decode(&ids, &mut st, &cross);
        let d_model = m.cfg.d_model;
        write_f32(&d.join("logits.f32"), &m.logits(&h[(ids.len() - 1) * d_model..]))?;
        eprintln!(
            "[dumped pcm, mel ({} frames), encoder output and logits to {}]",
            feats.frames,
            d.display()
        );
    }
    let others = also.iter().map(|a| load(a)).collect::<anyhow::Result<Vec<_>>>()?;
    let inputs: Vec<_> = std::iter::once(pcm.as_slice()).chain(others.iter().map(Vec::as_slice)).collect();
    for _ in 0..warmup {
        asr.transcribe_batch(&inputs, &o)?;
    }
    let timed = warmup > 0 || reps > 1;
    let show = !json && inputs.len() == 1 && (o.timestamps || o.word_timestamps);
    let mut wall = Vec::new();
    let mut encode = Vec::new();
    let mut decode = Vec::new();
    let ts = loop {
        oxinfer::prof::reset();
        let start = Instant::now();
        let ts = asr.transcribe_batch_with(&inputs, &o, &mut |_, s| {
            if show && !timed {
                show_segment(s);
            }
            Flow::Continue
        })?;
        wall.push(start.elapsed().as_secs_f64());
        if let [t] = ts.as_slice() {
            encode.push(t.stats.encode_secs);
            decode.push(t.stats.decode_secs);
        }
        if wall.len() == reps {
            break ts;
        }
    };
    if timed {
        let stages = if inputs.len() == 1 {
            format!(", encode {:.2} ms, decode {:.2} ms", median_ms(encode), median_ms(decode))
        } else {
            String::new()
        };
        eprintln!(
            "[inputs {}, warm-up {warmup}, timed {reps}, median wall {:.2} ms{stages}]",
            inputs.len(),
            median_ms(wall)
        );
    }
    if !also.is_empty() {
        if json {
            println!("{}", serde_json::to_string_pretty(&ts)?);
        }
        for (i, t) in ts.iter().enumerate() {
            if !json {
                println!("{i}: {}", t.text);
            }
            eprintln!(
                "[{i}: language {} | {:.1}s audio, {} windows, {} tokens]",
                t.language, t.stats.audio_secs, t.stats.windows, t.stats.tokens
            );
        }
        return Ok(());
    }
    let t = &ts[0];
    if timed && show {
        t.segments.iter().for_each(show_segment);
    }
    if json {
        println!("{}", serde_json::to_string_pretty(t)?);
    } else if !(o.timestamps || o.word_timestamps) {
        println!("{}", t.text);
    }
    let s = &t.stats;
    if profile {
        oxinfer::prof::report(s.total_secs, s.tokens);
        eprint!("[encoder attention]\n{}", oxinfer::sd::ops::timing::report());
    }
    if oxinfer::sd::ops::gpu_check::on() {
        eprintln!("[gpu check: {}]", oxinfer::sd::ops::gpu_check::summary());
    }
    eprintln!(
        "[language {}{} | {:.1}s audio, {} windows, {} tokens | mel {:.2}s, encode {:.2}s, decode {:.2}s, total {:.2}s, RTF {:.3}]",
        t.language,
        t.language_probability.map(|p| format!(" (p={p:.2})")).unwrap_or_default(),
        s.audio_secs,
        s.windows,
        s.tokens,
        s.mel_secs,
        s.encode_secs,
        s.decode_secs,
        s.total_secs,
        s.rtf
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn medians_in_milliseconds() {
        assert_eq!(median_ms(vec![0.25]), 250.0);
        assert_eq!(median_ms(vec![0.25, 1.0, 0.125]), 250.0);
        assert_eq!(median_ms(vec![0.25, 1.0, 0.125, 0.5]), 375.0);
    }
}
