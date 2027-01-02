//! GigaAM voice activity detection, with optional clips for downstream tools.
use super::{Api, ApiError, ApiResponse, ApiResult, Arc, Fields, Kind, Loaded, Output, Value, json};
use crate::gigaam::{
    SAMPLE_RATE,
    vad::{self, SegmentOptions},
};
use crate::server::{activity, files};

const PAGE: usize = 4096;
const MAX_CLIPS: usize = 32;

struct Request {
    chunks: bool,
    options: SegmentOptions,
    probabilities: bool,
    clips: bool,
    offset: usize,
    clip_offset: usize,
    clip_limit: usize,
}

impl Request {
    fn parse(f: &Fields<'_>) -> ApiResult<Self> {
        let number = |k: &'static str, default: f64, min: f64, max: f64| {
            let Some(s) = f.get(k) else { return Ok(default) };
            s.parse::<f64>()
                .ok()
                .filter(|v| (min..=max).contains(v))
                .ok_or_else(|| ApiError::bad(format!("{k} must be between {min} and {max}")).param(k))
        };
        let flag = |k: &'static str| match f.get(k) {
            None | Some("false" | "0") => Ok(false),
            Some("true" | "1") => Ok(true),
            _ => Err(ApiError::bad(format!("{k} must be a boolean")).param(k)),
        };
        let count = |k: &'static str, default: usize| {
            let Some(s) = f.get(k) else { return Ok(default) };
            s.parse::<usize>()
                .map_err(|_| ApiError::bad(format!("{k} must be a nonnegative integer")).param(k))
        };
        let chunks = match f.get("mode") {
            None | Some("speech") => false,
            Some("chunks") => true,
            _ => return Err(ApiError::bad("mode must be speech or chunks").param("mode")),
        };
        let threshold = number("threshold", 0.5, 0., 1.)?;
        let options = SegmentOptions {
            threshold: threshold as f32,
            neg_threshold: number("neg_threshold", (threshold - 0.15).max(0.), 0., threshold)? as f32,
            min_speech_duration: number("min_speech_duration", 0.1, 0., 60.)?,
            min_silence_duration: number("min_silence_duration", 0.1, 0., 60.)?,
            merge_gap: number("merge_gap", 0.7, 0., 10.)?,
            pad: number("pad", 0.2, 0., 10.)?,
            strict_limit_duration: number("max_duration", 30., 1., 300.)?,
        };
        if chunks && options.strict_limit_duration < (2. * options.pad).max(options.merge_gap) + 0.5 {
            return Err(
                ApiError::bad("max_duration must allow at least 0.5 seconds beyond both twice pad and merge_gap").param("max_duration"),
            );
        }
        let offset = count("offset", 0)?;
        let clip_offset = count("clip_offset", offset)?;
        let clip_limit = count("clip_limit", MAX_CLIPS)?;
        if clip_offset < offset || clip_offset - offset >= PAGE {
            return Err(ApiError::bad("clip_offset must fall within the requested page of 4096 regions").param("clip_offset"));
        }
        if !(1..=MAX_CLIPS).contains(&clip_limit) {
            return Err(ApiError::bad("clip_limit must be between 1 and 32").param("clip_limit"));
        }
        Ok(Self {
            chunks,
            options,
            probabilities: flag("probabilities")?,
            clips: flag("clips")?,
            offset,
            clip_offset,
            clip_limit,
        })
    }

    fn response(&self, intervals: &[(f64, f64)], pcm: &[f32], files: &mut Option<files::Batch>) -> ApiResult<Value> {
        let total = intervals.len();
        let end = self.offset.saturating_add(PAGE).min(total);
        let clip_end = self.clip_offset.saturating_add(self.clip_limit).min(end);
        let mut regions = Vec::with_capacity(end.saturating_sub(self.offset));
        let sample = |s: f64| ((s * SAMPLE_RATE as f64).round() as usize).min(pcm.len());
        for (i, &(a, b)) in intervals.iter().enumerate().take(end).skip(self.offset) {
            let mut region = if self.clips && (self.clip_offset..clip_end).contains(&i) {
                if activity::cancelled() {
                    return Err(activity::cancelled_error());
                }
                let bytes = crate::tts::wav_bytes(&pcm[sample(a)..sample(b)], SAMPLE_RATE as u32);
                if let Some(f) = files {
                    f.wav(bytes)?
                } else {
                    json!({"b64_json":crate::b64::encode(&bytes)})
                }
            } else {
                json!({})
            };
            region["start"] = json!(a);
            region["end"] = json!(b);
            regions.push(region);
        }
        let mut out = json!({"segments":regions,"offset":self.offset,"next_offset":(end<total).then_some(end),"total":total});
        if self.clips {
            out["clip_offset"] = json!(self.clip_offset);
            out["next_clip_offset"] = json!((clip_end < total).then_some(clip_end));
        }
        Ok(out)
    }
}

pub(in crate::server) fn run(api: &Arc<Api>, inference: &mut files::Inference<'_>) -> ApiResult<Output> {
    let f = Fields::parse(inference.req, &inference.inputs, "file")?;
    let id = f.get("model").ok_or_else(|| ApiError::bad("model is required").param("model"))?;
    let file = f.file.as_ref().ok_or_else(|| ApiError::bad("file is required").param("file"))?;
    let r = Request::parse(&f)?;
    api.models.check(id, Kind::Vad)?;
    let start = std::time::Instant::now();
    let (audio, rate) = super::audio(file)?;
    let frames = audio.first().map_or(0, Vec::len);
    if !(4000..=384000).contains(&rate) || frames == 0 || audio.iter().flatten().any(|s| !s.is_finite()) {
        return Err(ApiError::bad("expected nonempty audio with finite samples at 4–384 kHz").param("file"));
    }
    if frames > 3600 * rate as usize {
        return Err(ApiError::new(413, "detect speech in up to one hour at a time").param("file"));
    }
    let channels = audio.len();
    let mut iter = audio.into_iter();
    let mut pcm = iter.next().unwrap();
    if channels > 1 {
        for track in iter {
            for (a, b) in pcm.iter_mut().zip(track) {
                *a += b;
            }
        }
        for x in &mut pcm {
            *x /= channels as f32;
        }
    }
    if rate as usize != SAMPLE_RATE {
        pcm = crate::audio::resample(&pcm, rate as usize, SAMPLE_RATE);
    }
    if pcm.is_empty() || pcm.iter().any(|v| !v.is_finite()) {
        return Err(ApiError::bad("audio must contain finite samples after conversion to 16 kHz").param("file"));
    }
    if activity::cancelled() {
        return Err(activity::cancelled_error());
    }
    let mut lease = api.models.acquire(id, Kind::Vad)?;
    let Loaded::Vad(vad) = lease.model() else { unreachable!() };
    let step = vad.step_sec;
    let probs = vad
        .speech_probs_with(&pcm, &mut |done, total| {
            activity::step(done, total);
            anyhow::ensure!(!activity::cancelled(), "cancelled");
            Ok(())
        })
        .map_err(|e| {
            if activity::cancelled() {
                activity::cancelled_error()
            } else {
                ApiError::new(500, format!("speech detection: {e:#}"))
            }
        })?;
    drop(lease);
    let duration = pcm.len() as f64 / SAMPLE_RATE as f64;
    let intervals = if r.chunks {
        vad::segment_boundaries(&probs, step, duration, &r.options)
    } else {
        vad::speech_timestamps(&probs, step, duration, &r.options)
    };
    let mut out = r.response(&intervals, &pcm, &mut inference.files)?;
    out["step_seconds"] = json!(step);
    out["duration"] = json!(duration);
    if r.probabilities {
        out["probabilities"] = json!(probs);
        if let Some(f) = &mut inference.files {
            f.probabilities(&mut out)?;
        }
    }
    out["seconds"] = json!(start.elapsed().as_secs_f64());
    Ok(Output::Full(ApiResponse::json(200, &out)))
}
