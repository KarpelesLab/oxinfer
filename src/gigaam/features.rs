//! GigaAM's feature extractor (`gigaam/preprocess.py`, `FeatureExtractor`): torchaudio's
//! `MelSpectrogram` (a periodic Hann window, power 2, the window centered in the transform when
//! it is shorter than it, reflection padding when `center`) then `ln(clamp(x, 1e-9, 1e9))`.
//!
//! The variants of the line differ by the configuration only: v1 and v2 (16 kHz, 64 mel bins,
//! a 400-sample window every 160 samples, centered), v3 / v4 / the multilingual models and the
//! VAD (320 samples, not centered). The checkpoints carry the window and the mel filter bank
//! (`preprocessor.featurizer.0.spectrogram.window`, `preprocessor.featurizer.0.mel_scale.fb`):
//! they are used when present, else computed as torchaudio does.

use super::weights::Weights;
use crate::kernels::{dot, for_chunks};
use anyhow::{Result, bail};
use serde_json::Value;

/// The model's sample rate (every GigaAM model).
pub const SAMPLE_RATE: usize = 16000;

/// Log-mel features: `data` is `[frames, n_mels]`, time-major.
#[derive(Clone, Debug, Default)]
#[non_exhaustive]
pub struct Features {
    pub data: Vec<f32>,
    pub frames: usize,
    pub n_mels: usize,
}

impl Features {
    /// Features from time-major values (`[frames, n_mels]`).
    pub fn new(data: Vec<f32>, n_mels: usize) -> Self {
        let frames = data.len() / n_mels.max(1);
        Self { data, frames, n_mels }
    }
    /// Frames `start..end` (clamped).
    pub fn slice(&self, start: usize, end: usize) -> Features {
        let (s, e) = (start.min(self.frames), end.min(self.frames));
        Features::new(self.data[s * self.n_mels..e * self.n_mels].to_vec(), self.n_mels)
    }
}

/// The settings of a `FeatureExtractor` (its constructor arguments).
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct FeatureConfig {
    pub sample_rate: usize,
    pub n_mels: usize,
    pub hop_length: usize,
    pub win_length: usize,
    pub n_fft: usize,
    pub center: bool,
    /// `htk` or `slaney`.
    pub mel_scale: String,
    /// `slaney` area normalization of the filters.
    pub slaney_norm: bool,
    pub f_min: f64,
    pub f_max: Option<f64>,
}

impl FeatureConfig {
    /// From the `preprocessor` section of a model configuration (defaults as the reference's).
    pub fn from_json(v: &Value) -> Result<Self> {
        let sr = v.get("sample_rate").and_then(Value::as_u64).unwrap_or(SAMPLE_RATE as u64) as usize;
        let int = |k: &str, d: usize| v.get(k).and_then(Value::as_u64).map_or(d, |x| x as usize);
        let c = Self {
            sample_rate: sr,
            n_mels: int("features", 64),
            hop_length: int("hop_length", sr / 100),
            win_length: int("win_length", sr / 40),
            n_fft: int("n_fft", sr / 40),
            center: v.get("center").and_then(Value::as_bool).unwrap_or(true),
            mel_scale: v.get("mel_scale").and_then(Value::as_str).unwrap_or("htk").to_string(),
            slaney_norm: match v.get("mel_norm") {
                None | Some(Value::Null) => false,
                Some(Value::String(s)) if s == "slaney" => true,
                Some(o) => bail!("preprocessor: mel_norm {o} is not supported (null or slaney)"),
            },
            f_min: v.get("lowfreq").and_then(Value::as_f64).unwrap_or(0.0),
            f_max: v.get("highfreq").and_then(Value::as_f64),
        };
        if c.sample_rate != SAMPLE_RATE {
            bail!("preprocessor: sample_rate {} (GigaAM models are 16 kHz)", c.sample_rate);
        }
        if c.win_length > c.n_fft || c.hop_length == 0 || c.n_mels == 0 {
            bail!(
                "preprocessor: unsupported window {} / n_fft {} / hop {}",
                c.win_length,
                c.n_fft,
                c.hop_length
            );
        }
        if c.mel_scale != "htk" && c.mel_scale != "slaney" {
            bail!("preprocessor: mel_scale {} is not supported (htk or slaney)", c.mel_scale);
        }
        Ok(c)
    }
}

/// The feature extractor.
#[derive(Clone, Debug)]
pub struct FeatureExtractor {
    pub cfg: FeatureConfig,
    /// `[win_length]`.
    window: Vec<f32>,
    /// `[n_mels, n_fft / 2 + 1]` (the transpose of torchaudio's `fb`).
    fb: Vec<f32>,
}

fn hz_to_mel(f: f64, htk: bool) -> f64 {
    if htk {
        return 2595.0 * (1.0 + f / 700.0).log10();
    }
    let (f_sp, min_log_hz, min_log_mel, logstep) = (200.0 / 3.0, 1000.0, 15.0, 6.4f64.ln() / 27.0);
    if f >= min_log_hz {
        min_log_mel + (f / min_log_hz).ln() / logstep
    } else {
        f / f_sp
    }
}

fn mel_to_hz(m: f64, htk: bool) -> f64 {
    if htk {
        return 700.0 * (10f64.powf(m / 2595.0) - 1.0);
    }
    let (f_sp, min_log_hz, min_log_mel, logstep) = (200.0 / 3.0, 1000.0, 15.0, 6.4f64.ln() / 27.0);
    if m >= min_log_mel {
        min_log_hz * (logstep * (m - min_log_mel)).exp()
    } else {
        f_sp * m
    }
}

/// torchaudio's `melscale_fbanks`, transposed to `[n_mels, n_freqs]`.
fn mel_filters(c: &FeatureConfig) -> Vec<f32> {
    let n_freqs = c.n_fft / 2 + 1;
    let htk = c.mel_scale == "htk";
    let f_max = c.f_max.unwrap_or(c.sample_rate as f64 / 2.0);
    let (m_min, m_max) = (hz_to_mel(c.f_min, htk), hz_to_mel(f_max, htk));
    let nm = c.n_mels;
    let f_pts: Vec<f64> = (0..nm + 2)
        .map(|i| mel_to_hz(m_min + (m_max - m_min) * i as f64 / (nm + 1) as f64, htk))
        .collect();
    let half = (c.sample_rate / 2) as f64;
    let mut fb = vec![0f32; nm * n_freqs];
    for k in 0..n_freqs {
        let f = if n_freqs > 1 { half * k as f64 / (n_freqs - 1) as f64 } else { 0.0 };
        for m in 0..nm {
            let down = (f - f_pts[m]) / (f_pts[m + 1] - f_pts[m]);
            let up = (f_pts[m + 2] - f) / (f_pts[m + 2] - f_pts[m + 1]);
            let mut v = down.min(up).max(0.0);
            if c.slaney_norm {
                v *= 2.0 / (f_pts[m + 2] - f_pts[m]);
            }
            fb[m * n_freqs + k] = v as f32;
        }
    }
    fb
}

impl FeatureExtractor {
    /// The extractor of `cfg`, with the window and filter bank computed.
    pub fn new(cfg: FeatureConfig) -> Self {
        let n = cfg.win_length;
        // torch.hann_window(n) (periodic).
        let window = (0..n)
            .map(|i| (0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / n as f64).cos()) as f32)
            .collect();
        let fb = mel_filters(&cfg);
        Self { cfg, window, fb }
    }

    /// The extractor of the `preprocessor` section, with the checkpoint's window and filter
    /// bank when `w` has them.
    pub fn load(section: &Value, w: Option<&Weights>) -> Result<Self> {
        let mut fe = Self::new(FeatureConfig::from_json(section)?);
        let Some(w) = w else { return Ok(fe) };
        let n_freqs = fe.cfg.n_fft / 2 + 1;
        let (wn, fbn) = (
            "preprocessor.featurizer.0.spectrogram.window",
            "preprocessor.featurizer.0.mel_scale.fb",
        );
        if w.has(wn) {
            fe.window = w.f32_shaped(wn, &[fe.cfg.win_length])?;
        }
        if w.has(fbn) {
            let fb = w.f32_shaped(fbn, &[n_freqs, fe.cfg.n_mels])?;
            let nm = fe.cfg.n_mels;
            for k in 0..n_freqs {
                for m in 0..nm {
                    fe.fb[m * n_freqs + k] = fb[k * nm + m];
                }
            }
        }
        Ok(fe)
    }

    pub fn n_mels(&self) -> usize {
        self.cfg.n_mels
    }

    /// Frames for `samples` samples (`FeatureExtractor.out_len`).
    pub fn out_len(&self, samples: usize) -> usize {
        let c = &self.cfg;
        if c.center {
            samples / c.hop_length + 1
        } else if samples < c.win_length {
            0
        } else {
            (samples - c.win_length) / c.hop_length + 1
        }
    }

    /// The fewest samples the transform accepts (a centered one reflects `n_fft / 2` samples).
    pub fn min_samples(&self) -> usize {
        if self.cfg.center { self.cfg.n_fft / 2 + 1 } else { self.cfg.n_fft }
    }

    /// The log-mel features of 16 kHz mono samples (empty when there are too few samples).
    pub fn features(&self, pcm: &[f32]) -> Features {
        self.frame_range(pcm, 0, self.frame_count(pcm.len()))
    }

    pub(super) fn frame_count(&self, samples: usize) -> usize {
        if samples < self.min_samples() {
            return 0;
        }
        let n = self.cfg.n_fft;
        let pad = if self.cfg.center { n / 2 } else { 0 };
        (samples + 2 * pad - n) / self.cfg.hop_length + 1
    }

    /// Materialize only these frames. Reflect at the ends of the whole
    /// recording, never at the boundaries between encoder windows.
    pub(super) fn frame_range(&self, pcm: &[f32], start: usize, end: usize) -> Features {
        debug_assert!(start <= end && end <= self.frame_count(pcm.len()));
        let c = &self.cfg;
        let (n_fft, hop, nm) = (c.n_fft, c.hop_length, c.n_mels);
        let n_freqs = n_fft / 2 + 1;
        if start == end {
            return Features::new(Vec::new(), nm);
        }
        let pad = if c.center { n_fft / 2 } else { 0 };
        let lo = start * hop;
        let hi = (end - 1) * hop + n_fft;
        let padded;
        let x = if lo >= pad && hi <= pcm.len() + pad {
            &pcm[lo - pad..hi - pad]
        } else {
            padded = (lo..hi)
                .map(|i| {
                    let j = i.abs_diff(pad);
                    pcm[if j >= pcm.len() { 2 * (pcm.len() - 1) - j } else { j }]
                })
                .collect::<Vec<_>>();
            &padded[..]
        };
        let frames = end - start;
        let off = (n_fft - c.win_length) / 2;
        let fft = crate::whisper::mel::Fft::new(n_fft);
        let mut data = vec![0f32; frames * nm];
        const GROUP: usize = 8;
        for_chunks(&mut data, GROUP * nm, frames > 16, |group, rows| {
            let mut buf = vec![(0f64, 0f64); n_fft];
            let mut out = vec![(0f64, 0f64); n_fft];
            let mut power = vec![0f32; n_freqs];
            for (j, row) in rows.chunks_mut(nm).enumerate() {
                let t = group * GROUP + j;
                for (i, &w) in self.window.iter().enumerate() {
                    buf[off + i].0 = (x[t * hop + off + i] * w) as f64;
                }
                fft.run(&buf, &mut out);
                for (p, &(re, im)) in power.iter_mut().zip(&out) {
                    *p = (re * re + im * im) as f32;
                }
                for (m, v) in row.iter_mut().enumerate() {
                    *v = dot(&self.fb[m * n_freqs..(m + 1) * n_freqs], &power).clamp(1e-9, 1e9).ln();
                }
            }
        });
        Features::new(data, nm)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn windowed_extraction_keeps_the_original_boundaries() {
        let pcm: Vec<_> = (0..48_001).map(|i| ((i * 41) % 173) as f32 / 173.).collect();
        for (n_fft, center) in [(320, false), (400, true), (512, true), (512, false)] {
            let cfg = serde_json::json!({"features":64,"win_length":320,"hop_length":160,"n_fft":n_fft,"center":center});
            let fe = FeatureExtractor::new(FeatureConfig::from_json(&cfg).unwrap());
            let all = fe.features(&pcm);
            let mut pieces = Vec::new();
            for start in (0..all.frames).step_by(33) {
                let end = (start + 33).min(all.frames);
                pieces.extend(fe.frame_range(&pcm, start, end).data);
            }
            assert_eq!(pieces.len(), all.data.len());
            assert!(pieces == all.data);
        }
    }

    #[test]
    fn frame_counts_follow_the_reference() {
        let v3 = FeatureExtractor::new(
            FeatureConfig::from_json(
                &serde_json::json!({"features": 64, "win_length": 320, "hop_length": 160, "n_fft": 320, "center": false}),
            )
            .unwrap(),
        );
        assert_eq!(v3.out_len(16000), 99);
        assert_eq!(v3.features(&vec![0.1; 16000]).frames, 99);
        let v2 = FeatureExtractor::new(FeatureConfig::from_json(&serde_json::json!({"features": 64})).unwrap());
        assert_eq!(v2.cfg.n_fft, 400);
        assert_eq!(v2.out_len(16000), 101);
        assert_eq!(v2.features(&vec![0.1; 16000]).frames, 101);
        assert_eq!(v2.features(&[0.0; 100]).frames, 0);
    }

    #[test]
    fn htk_filters_are_triangles() {
        let c = FeatureConfig::from_json(&serde_json::json!({"features": 64, "n_fft": 320, "win_length": 320})).unwrap();
        let fb = mel_filters(&c);
        assert!(fb.iter().all(|&v| (0.0..=1.0).contains(&v)));
        // The first frequency is 0 Hz, in no filter.
        assert_eq!(fb[0], 0.0);
    }
}
