//! `oxinfer separate IN [OUT_DIR]`: music source separation with Demucs
//! ([`oxinfer::demucs`]), as the reference's `demucs` command: one WAV per stem in OUT_DIR
//! (default `IN_stems`), stereo float32 at 44.1 kHz.

use anyhow::{Context, Result, bail};
use oxinfer::demucs::{self, ClipMode, Demucs, DemucsOptions, SeparateOptions};
use std::path::{Path, PathBuf};
use std::time::Instant;

pub const USAGE: &str = "usage: oxinfer separate IN [OUT_DIR] [options]\n\
\n\
Separates the stems of IN (WAV, or any audio file oxideav decodes) with Demucs v4 (Hybrid\n\
Transformer Demucs): OUT_DIR/STEM.wav for each stem (default OUT_DIR: IN_stems).\n\
\n\
  --model SPEC          htdemucs (default: drums, bass, other, vocals), htdemucs_ft (four\n\
                        fine-tuned models, one per stem: four times the work), htdemucs_6s\n\
                        (adds guitar and piano), a .th checkpoint or a .yaml bag\n\
  --stems A,B           write only these stems\n\
  --two-stems STEM      write STEM.wav and no_STEM.wav (the sum of the other stems)\n\
  --shifts N            average N separations of the track delayed by different amounts\n\
                        (default 0: once, as it is; N times the work)\n\
  --overlap F           overlap between segments (default 0.25)\n\
  --segment S           segment length in seconds (default and maximum: the model's, 7.8)\n\
  --no-split            the whole track as one segment (it must fit one)\n\
  --pcm16               16-bit PCM output instead of float32\n\
  --clip-mode M         with --pcm16: rescale (default: a stem that would clip is scaled down),\n\
                        clamp or none\n\
  --device D            cpu, gpu, cuda, metal, ... (default auto)\n\
  --threads N           CPU threads\n\
  --cache-dir DIR       download cache";

fn write(path: &Path, channels: &[Vec<f32>], rate: u32, pcm16: bool, clip: ClipMode) -> Result<()> {
    let clip = if pcm16 { clip } else { ClipMode::None };
    std::fs::write(path, demucs::wav_bytes(channels, rate, pcm16, clip)).with_context(|| format!("write {}", path.display()))
}

/// Runs the arguments after `separate`.
pub fn run(args: &[String]) -> Result<()> {
    let mut lo = DemucsOptions::default();
    let mut o = SeparateOptions::default();
    let mut model = demucs::DEFAULT_MODEL.to_string();
    let (mut stems, mut two, mut pcm16, mut clip) = (None::<Vec<String>>, None::<String>, false, ClipMode::Rescale);
    let mut pos = Vec::new();
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let (flag, inline) = match a.split_once('=') {
            Some((f, v)) if f.starts_with("--") => (f, Some(v.to_string())),
            _ => (a.as_str(), None),
        };
        let mut val = || -> Result<String> {
            match &inline {
                Some(v) => Ok(v.clone()),
                None => it.next().cloned().with_context(|| format!("{flag} needs a value")),
            }
        };
        match flag {
            "-h" | "--help" => {
                eprintln!("{USAGE}");
                return Ok(());
            }
            "--model" | "-m" | "-n" | "--name" => model = val()?,
            "--stems" => stems = Some(val()?.split(',').map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect()),
            "--two-stems" => two = Some(val()?),
            "--shifts" => o.set("shifts", &val()?)?,
            "--overlap" => o.set("overlap", &val()?)?,
            "--segment" => o.set("segment", &val()?)?,
            "--no-split" => o.split = false,
            "--pcm16" | "--int16" => pcm16 = true,
            "--clip-mode" => clip = ClipMode::parse(&val()?)?,
            "--device" | "-d" => lo.set("device", &val()?)?,
            "--threads" => lo.set("threads", &val()?)?,
            "--cache-dir" => lo.set("cache_dir", &val()?)?,
            s if s.starts_with('-') => bail!("unknown option {s}\n{USAGE}"),
            s => pos.push(PathBuf::from(s)),
        }
    }
    let (input, out_dir) = match pos.as_slice() {
        [i] => {
            let stem = i.file_stem().map_or_else(|| "out".into(), |s| s.to_string_lossy().to_string());
            (i.clone(), i.with_file_name(format!("{stem}_stems")))
        }
        [i, o] => (i.clone(), o.clone()),
        _ => bail!("{USAGE}"),
    };
    if stems.is_some() && two.is_some() {
        bail!("--stems and --two-stems are exclusive");
    }
    let t0 = Instant::now();
    let dm = Demucs::load(&model, &lo)?;
    let info = dm.info();
    eprintln!(
        "[loaded {} ({} model{}, {:.1}M parameters; stems: {}) on {} in {:.2}s]",
        info.name,
        info.models,
        if info.models == 1 { "" } else { "s" },
        info.params as f64 / 1e6,
        info.sources.join(", "),
        info.device,
        t0.elapsed().as_secs_f64()
    );
    for s in stems.iter().flatten().chain(&two) {
        if !info.sources.contains(s) {
            bail!("stem {s:?} is not one of this model's ({})", info.sources.join(", "));
        }
    }
    let (channels, rate) = demucs::load_audio(&input)?;
    let secs = channels.first().map_or(0, |c| c.len()) as f64 / rate.max(1) as f64;
    let t1 = Instant::now();
    let tty = {
        use std::io::IsTerminal;
        std::io::stderr().is_terminal()
    };
    let out = dm.separate_selected_with(
        &channels,
        rate,
        &o,
        stems.as_deref().unwrap_or(&info.sources),
        &mut |done, total| {
            if tty {
                eprint!("\r\x1b[K  segment {done}/{total}");
            }
        },
    )?;
    if tty {
        eprint!("\r\x1b[K");
    }
    let el = t1.elapsed().as_secs_f64();
    eprintln!("[separated {secs:.2}s of audio in {el:.2}s: {:.1}x real time]", secs / el.max(1e-9));
    std::fs::create_dir_all(&out_dir).with_context(|| format!("create {}", out_dir.display()))?;
    let sr = out.sample_rate;
    let mut wrote = Vec::new();
    let mut put = |name: &str, ch: &[Vec<f32>]| -> Result<()> {
        let p = out_dir.join(format!("{name}.wav"));
        write(&p, ch, sr, pcm16, clip)?;
        wrote.push(p.display().to_string());
        Ok(())
    };
    match &two {
        Some(s) => {
            put(s, out.get(s).unwrap())?;
            put(&format!("no_{s}"), &out.without(s).unwrap())?;
        }
        None => {
            for (name, stem) in out.sources.iter().zip(&out.stems) {
                put(name, stem)?;
            }
        }
    }
    eprintln!("[stems: {}]", wrote.join(", "));
    Ok(())
}
