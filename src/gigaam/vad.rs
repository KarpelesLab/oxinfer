//! GigaAM's VAD (`gigaam/vad_utils.py`, `GigaAMVAD`) and the long-form segmentation built on
//! it (`segment_audio_file`).
//!
//! The VAD is a small Conformer (5 layers of 128, rotary attention) over the ASR features with
//! a one-class pointwise head: one speech probability (a sigmoid) per 40 ms step. The recording
//! is cut into independent 10 s windows (and the tail), each encoded on its own. Released as
//! `vad.safetensors` + `vad_config.json` in `ai-sage/GigaAM-v4` (and `vad.ckpt` on the CDN).
//!
//! Segmentation: speech intervals by hysteresis (`threshold`, `neg_threshold`, minimum speech
//! and silence durations), long ones split at their least likely step (keeping 10% of the
//! limit from the edges), pieces closer than `merge_gap` merged, padded by `pad`, and merged
//! groups longer than `strict_limit_duration` (30 s) split at their longest pauses.

use super::config::{Checkpoint, load_ckpt, model_section};
use super::conformer::Conformer;
use super::features::{FeatureExtractor, SAMPLE_RATE};
use super::heads::CtcHead;
use super::weights::{Weights, sigmoid};
use super::{EncodeOptions, Encoder};
use anyhow::{Context, Result, bail};
use serde_json::Value;
use std::path::Path;

/// Standalone speech detector distributed by GigaAM.
pub const CDN_ID: &str = "gigaam:vad";
pub(crate) const CDN_BYTES: u64 = 5_417_979;
/// The repository whose `vad.safetensors` the long-form transcription uses.
pub const VAD_REPO: &str = "ai-sage/GigaAM-v4";
/// Its files.
pub const VAD_FILES: &[&str] = &["vad.safetensors", "vad_config.json"];

/// The VAD model.
pub struct Vad {
    pub features: FeatureExtractor,
    pub encoder: Conformer,
    head: CtcHead,
    /// Seconds per probability step (0.04).
    pub step_sec: f64,
    /// `vad.window_sec` (10).
    pub window_sec: f64,
}

impl Vad {
    /// The VAD of a configuration and its weights.
    pub fn from_checkpoint(ck: Checkpoint) -> Result<Self> {
        let cfg = &ck.cfg;
        let w = &ck.weights;
        let features = FeatureExtractor::load(cfg.get("preprocessor").context("VAD: no preprocessor")?, Some(w))?;
        let encoder = Conformer::load(cfg.get("encoder").context("VAD: no encoder")?, w, "encoder.")?;
        let head = CtcHead::load(w, "head.", cfg.get("head").context("VAD: no head")?)?;
        if head.classes() != 1 {
            bail!("VAD: the head has {} classes, expected 1", head.classes());
        }
        let step_sec = (encoder.cfg.subsampling_factor * features.cfg.hop_length) as f64 / SAMPLE_RATE as f64;
        let window_sec = cfg
            .get("vad")
            .and_then(|v| v.get("window_sec"))
            .and_then(Value::as_f64)
            .unwrap_or(10.0);
        Ok(Self {
            features,
            encoder,
            head,
            step_sec,
            window_sec,
        })
    }

    /// Loads `vad.safetensors` + `vad_config.json` from `dir`, or a `vad.ckpt` there.
    pub fn load(dir: &Path) -> Result<Self> {
        let cj = dir.join("vad_config.json");
        let st = dir.join("vad.safetensors");
        if crate::fsx::exists(&cj) && crate::fsx::exists(&st) {
            let raw: Value = serde_json::from_slice(&std::fs::read(&cj)?).with_context(|| cj.display().to_string())?;
            let cfg = model_section(&raw).context("vad_config.json: no encoder section")?.clone();
            return Self::from_checkpoint(Checkpoint {
                cfg,
                weights: Weights::open_file(&st)?,
            });
        }
        let ck = dir.join("vad.ckpt");
        if crate::fsx::exists(&ck) {
            return Self::from_checkpoint(load_ckpt(&ck)?);
        }
        bail!("{}: no vad.safetensors + vad_config.json and no vad.ckpt", dir.display())
    }

    /// The speech probability of each step (`speech_probs`).
    pub fn speech_probs(&self, pcm: &[f32]) -> Result<Vec<f32>> {
        self.speech_probs_with(pcm, &mut |_, _| Ok(()))
    }

    /// Like [`Self::speech_probs`], reporting completed encoder windows.
    /// The callback may stop work between windows by returning an error.
    pub fn speech_probs_with(&self, pcm: &[f32], progress: &mut dyn FnMut(usize, usize) -> Result<()>) -> Result<Vec<f32>> {
        let frames = self.features.frame_count(pcm.len());
        if frames == 0 {
            return Ok(Vec::new());
        }
        let sub = self.encoder.cfg.subsampling_factor;
        let step_samples = sub * self.features.cfg.hop_length;
        let window_steps = round_half_even(self.window_sec * SAMPLE_RATE as f64 / step_samples as f64) as usize;
        let window = window_steps
            .checked_mul(sub)
            .filter(|&n| n > 0)
            .context("VAD: invalid encoder window")?;
        let mut probs = Vec::with_capacity(frames.div_ceil(sub));
        for (i, start) in (0..frames).step_by(window).enumerate() {
            let end = start.saturating_add(window).min(frames);
            let features = self.features.frame_range(pcm, start, end);
            let enc = self.encoder.encode(&features, &EncodeOptions::default())?;
            probs.extend(self.head.logits(&enc).into_iter().map(sigmoid));
            progress(i + 1, frames.div_ceil(window))?;
        }
        Ok(probs)
    }

    /// The `(start, end)` seconds of the segments a long recording is transcribed in
    /// (`segment_audio_file`'s boundaries).
    pub fn segment(&self, pcm: &[f32], o: &SegmentOptions) -> Result<Vec<(f64, f64)>> {
        let probs = self.speech_probs(pcm)?;
        Ok(segment_boundaries(&probs, self.step_sec, pcm.len() as f64 / SAMPLE_RATE as f64, o))
    }
}

/// Python's `round` (half to even).
pub fn round_half_even(x: f64) -> f64 {
    let r = x.round();
    if (x - x.trunc()).abs() == 0.5 && r % 2.0 != 0.0 {
        r - x.signum()
    } else {
        r
    }
}

/// The segmentation's settings (`transcribe_longform`'s keyword arguments and defaults).
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct SegmentOptions {
    pub merge_gap: f64,
    pub pad: f64,
    pub strict_limit_duration: f64,
    pub threshold: f32,
    pub neg_threshold: f32,
    pub min_speech_duration: f64,
    pub min_silence_duration: f64,
}

impl Default for SegmentOptions {
    fn default() -> Self {
        Self {
            merge_gap: 0.7,
            pad: 0.2,
            strict_limit_duration: 30.0,
            threshold: 0.5,
            neg_threshold: 0.35,
            min_speech_duration: 0.1,
            min_silence_duration: 0.1,
        }
    }
}

/// Speech intervals in seconds (`speech_timestamps`), by hysteresis on the step grid.
pub fn speech_timestamps(probs: &[f32], step_sec: f64, duration: f64, o: &SegmentOptions) -> Vec<(f64, f64)> {
    let min_silence_steps = (o.min_silence_duration / step_sec - 1e-9).ceil() as i64;
    let sps = 1.0 / step_sec;
    let mut out = Vec::new();
    let (mut triggered, mut start, mut temp_end): (bool, i64, Option<i64>) = (false, 0, None);
    for (step, &p) in probs.iter().enumerate() {
        let step = step as i64;
        // (Float32 probabilities against float64 thresholds, as numpy compares them.)
        if p as f64 >= o.threshold as f64 {
            temp_end = None;
            if !triggered {
                triggered = true;
                start = step;
            }
            continue;
        }
        if (p as f64) < o.neg_threshold as f64 && triggered {
            let te = *temp_end.get_or_insert(step);
            if step - te + 1 < min_silence_steps {
                continue;
            }
            if (te - start) as f64 * step_sec > o.min_speech_duration {
                out.push((start as f64 / sps, te as f64 / sps));
            }
            temp_end = None;
            triggered = false;
        }
    }
    if triggered && duration - start as f64 / sps > o.min_speech_duration {
        out.push((start as f64 / sps, duration));
    }
    out
}

/// Cuts of a long speech interval at least-probability steps (`_min_prob_cuts`).
fn min_prob_cuts(start: f64, end: f64, probs: &[f32], sps: f64, limit: f64, margin: f64) -> Vec<f64> {
    // A continuous recording can need thousands of cuts. Keep the
    // pending intervals on the heap and select the first minimum in
    // step order, as in the recursive reference.
    let mut pending = vec![(start, end)];
    let mut out = Vec::new();
    while let Some((start, end)) = pending.pop() {
        if end - start <= limit || limit <= 0. || margin <= 0. {
            continue;
        }
        let parts = ((end - start) / limit).ceil() as i64;
        let lo = ((start + margin) * sps - 1e-9).ceil() as i64;
        let hi = ((end - margin) * sps - 1e-9).ceil() as i64;
        let mut best = None;
        for k in lo..hi {
            let t = k as f64 / sps;
            if t <= start || t >= end || ((t - start) / limit).ceil() as i64 + ((end - t) / limit).ceil() as i64 != parts {
                continue;
            }
            let i = if k < 0 { probs.len() as i64 + k } else { k };
            let p = probs.get(i as usize).copied().unwrap_or(f32::INFINITY);
            if best.is_none_or(|(_, prev)| p < prev) {
                best = Some((t, p));
            }
        }
        if let Some((cut, _)) = best {
            out.push(cut);
            pending.extend([(cut, end), (start, cut)]);
        } else {
            out.extend((1..parts).map(|q| start + (end - start) * q as f64 / parts as f64));
        }
    }
    out.sort_unstable_by(f64::total_cmp);
    out
}

/// The segments' boundaries (`segment_audio_file`) from the speech probabilities.
pub fn segment_boundaries(probs: &[f32], step_sec: f64, total: f64, o: &SegmentOptions) -> Vec<(f64, f64)> {
    let speech = speech_timestamps(probs, step_sec, total, o);
    let inner = o.strict_limit_duration - (2.0 * o.pad).max(o.merge_gap) - 1e-3;
    let margin = 0.1 * o.strict_limit_duration;
    let mut segs: Vec<(f64, f64)> = Vec::new();
    for (s, e) in speech {
        let cuts = min_prob_cuts(s, e, probs, 1.0 / step_sec, inner, margin);
        let mut edges = vec![s];
        edges.extend(cuts);
        edges.push(e);
        segs.extend(edges.windows(2).map(|w| (w[0], w[1])));
    }
    let mut groups: Vec<(usize, usize)> = Vec::new();
    for q in 0..segs.len() {
        match groups.last_mut() {
            Some(g) if segs[q].0 - segs[q - 1].1 <= o.merge_gap + 1e-9 => g.1 = q,
            _ => groups.push((q, q)),
        }
    }
    let lim = o.strict_limit_duration;
    let mut bounds = Vec::new();
    for (i, j) in groups {
        let (mut start, end) = ((segs[i].0 - o.pad).max(0.0), (segs[j].1 + o.pad).min(total));
        let mut k = i;
        while end - start > lim + 1e-9 {
            // (pause length, pause middle, piece before it); the largest, as Python's max.
            let mut best: Option<(f64, f64, usize)> = None;
            for m in k..j {
                let mid = (segs[m].1 + segs[m + 1].0) / 2.0;
                if mid - start > lim + 1e-9 {
                    break;
                }
                let c = (segs[m + 1].0 - segs[m].1, mid, m);
                if best.is_none_or(|b| (c.0, c.1, c.2).partial_cmp(&(b.0, b.1, b.2)) == Some(std::cmp::Ordering::Greater)) {
                    best = Some(c);
                }
            }
            // (Python's max of an empty list raises; the pieces always fit, see `inner`.)
            let Some((_, mid, m)) = best else { break };
            bounds.push((start, mid));
            start = mid;
            k = m + 1;
        }
        bounds.push((start, end));
    }
    bounds
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(has_test_data)]
    #[test]
    fn speech_windows_match_whole_track_features() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/gigaam_tiny_vad.ckpt");
        let mut v = Vad::from_checkpoint(load_ckpt(&path).unwrap()).unwrap();
        // Check multi-window progress, a partial final window and cancellation.
        v.window_sec = 0.12;
        let pcm: Vec<f32> = (0..32123).map(|i| (i % 103) as f32 / 103.).collect();
        let full = v.features.features(&pcm);
        let mut want = Vec::new();
        let step = 3 * v.encoder.cfg.subsampling_factor;
        for i in (0..full.frames).step_by(step) {
            let y = v.encoder.encode(&full.slice(i, i + step), &EncodeOptions::default()).unwrap();
            want.extend(v.head.logits(&y).into_iter().map(sigmoid));
        }
        let mut n = 0;
        let got = v
            .speech_probs_with(&pcm, &mut |done, total| {
                n += 1;
                assert_eq!(done, n);
                assert_eq!(total, full.frames.div_ceil(step));
                Ok(())
            })
            .unwrap();
        assert_eq!(n, full.frames.div_ceil(step));
        assert!(got == want);
        assert!(v.speech_probs_with(&pcm, &mut |_, _| anyhow::bail!("stop")).is_err());
        v.window_sec = 0.;
        assert!(v.speech_probs(&pcm).is_err());
    }

    #[test]
    fn hysteresis() {
        let o = SegmentOptions::default();
        // 40 ms steps: speech from step 2 to 10, silence, speech from 20 to the end.
        let mut p = vec![0.1f32; 30];
        for v in &mut p[2..10] {
            *v = 0.9;
        }
        for v in &mut p[20..] {
            *v = 0.9;
        }
        let s = speech_timestamps(&p, 0.04, 1.2, &o);
        assert_eq!(s.len(), 2);
        assert!((s[0].0 - 0.08).abs() < 1e-9 && (s[0].1 - 0.4).abs() < 1e-9);
        assert!((s[1].0 - 0.8).abs() < 1e-9 && (s[1].1 - 1.2).abs() < 1e-9);
        // Merged (gap 0.4 s <= 0.7 s) and padded.
        let b = segment_boundaries(&p, 0.04, 1.2, &o);
        assert_eq!(b.len(), 1);
        assert!((b[0].0 - 0.0).abs() < 1e-9 && (b[0].1 - 1.2).abs() < 1e-9);
    }

    #[test]
    fn long_speech_is_split_under_the_limit() {
        let o = SegmentOptions::default();
        let n = 2000; // 80 s of speech
        let mut p = vec![0.9f32; n];
        p[700] = 0.6;
        p[1400] = 0.55;
        let b = segment_boundaries(&p, 0.04, 80.0, &o);
        assert!(b.len() >= 3);
        assert!(b.iter().all(|(s, e)| e - s <= 30.0 + 1e-9));
        assert_eq!(round_half_even(2.5), 2.0);
        assert_eq!(round_half_even(3.5), 4.0);
        assert_eq!(round_half_even(-2.5), -2.0);
    }
}
