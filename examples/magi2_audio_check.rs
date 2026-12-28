//! Runs MAGI-2's audio VAEs (`oxinfer::magi2::audio_vae`, `oxinfer::magi2::ear_vae`) on the
//! files `tools/magi2_audio_ref.py` writes and compares with the PyTorch reference:
//!
//! ```text
//! magi2_audio_check sao|ear MODEL DIR [RUNS]
//! ```
//!
//! `MODEL` is `stable-audio-open-1.0/` (sao) or `ear_vae_44k.pyt` (ear); `DIR` holds `wave.f32`,
//! `enc_mean.f32`, `decoded.f32` (and `preview.f32` for sao). Prints the encoder's and the
//! decoder's max abs difference and SNR against the reference, the round trip's SNR against the
//! clip, and the decode time (the median of `RUNS`, 3 by default).

use anyhow::{Context, Result, bail};
use oxinfer::magi2::audio_vae::SaoAudioVae;
use oxinfer::magi2::ear_vae::EarVae;
use std::path::Path;
use std::time::Instant;

fn read(p: &Path) -> Result<Vec<f32>> {
    let b = std::fs::read(p).with_context(|| p.display().to_string())?;
    Ok(b.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect())
}

/// Max abs difference and the SNR (dB) of `got` against `want`.
fn compare(got: &[f32], want: &[f32]) -> (f32, f64) {
    assert_eq!(got.len(), want.len(), "lengths differ");
    let (mut s, mut e, mut m) = (0f64, 0f64, 0f32);
    for (&g, &w) in got.iter().zip(want) {
        s += (w as f64).powi(2);
        e += ((g - w) as f64).powi(2);
        m = m.max((g - w).abs());
    }
    (m, 10.0 * (s / e.max(1e-30)).log10())
}

enum Vae {
    Sao(SaoAudioVae),
    Ear(EarVae),
}

impl Vae {
    fn encode(&self, pcm: &[f32]) -> Result<Vec<f32>> {
        match self {
            Self::Sao(v) => v.encode(pcm),
            Self::Ear(v) => v.encode(pcm),
        }
    }

    fn decode(&self, z: &[f32]) -> Result<Vec<f32>> {
        match self {
            Self::Sao(v) => v.decode(z),
            Self::Ear(v) => v.decode(z),
        }
    }
}

/// `[rows, cols]` to `[cols, rows]`.
fn transpose(x: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut y = vec![0f32; x.len()];
    for r in 0..rows {
        for c in 0..cols {
            y[c * rows + r] = x[r * cols + c];
        }
    }
    y
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let usage = "usage: magi2_audio_check sao|ear MODEL DIR [RUNS]";
    let (kind, model, dir) = (
        args.next().context(usage)?,
        args.next().context(usage)?,
        args.next().context(usage)?,
    );
    let runs: usize = args.next().map_or(Ok(3), |r| r.parse())?;
    let dir = Path::new(&dir);
    oxinfer::gpu::init(&oxinfer::platform::detect(), oxinfer::platform::DevicePref::Cpu)?;
    let t0 = Instant::now();
    let vae = match kind.as_str() {
        "sao" => Vae::Sao(SaoAudioVae::load(Path::new(&model))?),
        "ear" => Vae::Ear(EarVae::load(Path::new(&model))?),
        _ => bail!("{usage}"),
    };
    let (encode, decode) = (|w: &[f32]| vae.encode(w), |z: &[f32]| vae.decode(z));
    println!("loaded in {:.1}s", t0.elapsed().as_secs_f64());
    let wave = read(&dir.join("wave.f32"))?;
    let want_mean = read(&dir.join("enc_mean.f32"))?;
    let want_dec = read(&dir.join("decoded.f32"))?;
    let t = Instant::now();
    let mean = encode(&wave)?;
    let t_enc = t.elapsed().as_secs_f64();
    let (m, snr) = compare(&mean, &want_mean);
    println!("encode {:.2}s: posterior mean vs torch max abs {m:.3e}, SNR {snr:.1} dB", t_enc);
    // The decoder on the reference's latents (the same input as torch's).
    let mut times = Vec::new();
    let mut dec = Vec::new();
    for _ in 0..runs.max(1) {
        let t = Instant::now();
        dec = decode(&want_mean)?;
        times.push(t.elapsed().as_secs_f64());
    }
    times.sort_by(f64::total_cmp);
    let (m, snr) = compare(&dec, &want_dec);
    let secs = wave.len() as f64 / 2.0 / 44100.0;
    println!(
        "decode {secs:.2}s of audio: median {:.2}s of {:?}; vs torch max abs {m:.3e}, SNR {snr:.1} dB",
        times[times.len() / 2],
        times.iter().map(|t| (t * 100.0).round() / 100.0).collect::<Vec<_>>()
    );
    let own = decode(&mean)?;
    let (_, snr) = compare(&own, &wave);
    println!("round trip (our encode, our decode) vs the clip: SNR {snr:.2} dB");
    if let Vae::Sao(v) = &vae {
        let c = v.latent_channels();
        let rows = transpose(&want_mean, c, want_mean.len() / c);
        let t = Instant::now();
        let y = v.decode_preview(&rows)?;
        let (m, snr) = compare(&y, &read(&dir.join("preview.f32"))?);
        println!(
            "decode_preview {:.2}s ({} samples per channel): vs torch + scipy max abs {m:.3e}, SNR {snr:.1} dB",
            t.elapsed().as_secs_f64(),
            y.len() / 2
        );
    }
    Ok(())
}
