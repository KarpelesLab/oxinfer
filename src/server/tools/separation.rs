//! Demucs accepts a recording, never an input path or a model unlisted
//! by the registry. Keep large WAVs out of JSON on a local file request.
use super::{Api, ApiError, ApiRequest, ApiResponse, ApiResult, Arc, Fields, Kind, Loaded, Output, Part, Value, json};
use crate::demucs::{self, ClipMode, SeparateOptions};
use crate::server::{activity, files};

fn audio(file: &Part<'_>) -> ApiResult<(Vec<Vec<f32>>, u32)> {
    match crate::tts::read_wav_channels(&file.data) {
        Ok(a) => Ok(a),
        #[cfg(feature = "media")]
        Err(_) => {
            let ext = super::extension(&file.data, file.content_type.as_deref(), file.filename.as_deref());
            let mut temp = super::TempFiles::default();
            let path = temp.write(&file.data, &ext)?;
            crate::media::Media::new()
                .decode_audio(&path)
                .and_then(|a| a.to_channels())
                .map_err(|e| ApiError::bad(format!("decode audio: {e:#}")).param("file"))
        }
        #[cfg(not(feature = "media"))]
        Err(e) => Err(ApiError::bad(format!("expected WAV audio: {e:#}")).param("file")),
    }
}

fn selected(f: &Fields<'_>) -> ApiResult<Option<Vec<String>>> {
    let Some(s) = f.get("stems") else { return Ok(None) };
    if f.get("two_stems").is_some() {
        return Err(ApiError::bad("choose stems or two_stems, not both").param("stems"));
    }
    let names: Vec<String> = if s.trim_start().starts_with('[') {
        serde_json::from_str(s).map_err(|_| ApiError::bad("expected an array of stem names").param("stems"))?
    } else {
        s.split(',').map(|s| s.trim().to_owned()).collect()
    };
    if names.is_empty() || names.iter().any(|s| s.is_empty()) || names.iter().collect::<std::collections::HashSet<_>>().len() != names.len()
    {
        return Err(ApiError::bad("choose one or more distinct stem names").param("stems"));
    }
    Ok(Some(names))
}

fn options(f: &Fields<'_>) -> ApiResult<SeparateOptions> {
    let mut o = SeparateOptions::default();
    for &k in SeparateOptions::KEYS {
        if let Some(v) = f.get(k) {
            o.set(k, v).map_err(|e| ApiError::bad(format!("{e:#}")).param(k))?;
        }
    }
    if o.shifts > 10 {
        return Err(ApiError::bad("shifts must be between 0 and 10").param("shifts"));
    }
    if !(0.0..=0.9).contains(&o.overlap) {
        return Err(ApiError::bad("overlap must be between 0 and 0.9").param("overlap"));
    }
    if o.segment.is_some_and(|s| !s.is_finite() || s < 0.25) {
        return Err(ApiError::bad("segment must be at least 0.25 seconds").param("segment"));
    }
    Ok(o)
}

pub(in crate::server) fn run(api: &Arc<Api>, inference: &mut files::Inference<'_>) -> ApiResult<Output> {
    let req: &ApiRequest = inference.req;
    let f = Fields::parse(req, "file")?;
    let model = f.get("model").ok_or_else(|| ApiError::bad("model is required").param("model"))?;
    let file = f.file.as_ref().ok_or_else(|| ApiError::bad("file is required").param("file"))?;
    let selected = selected(&f)?;
    let two = f.get("two_stems");
    let o = options(&f)?;
    let pcm16 = match f.get("pcm16") {
        Some("true" | "1") => true,
        Some("false" | "0") | None => false,
        _ => return Err(ApiError::bad("pcm16 must be a boolean").param("pcm16")),
    };
    let clip = ClipMode::parse(f.get("clip_mode").unwrap_or("rescale")).map_err(|e| ApiError::bad(format!("{e:#}")).param("clip_mode"))?;
    api.models.check(model, Kind::Separation)?;
    let (audio, rate) = audio(file)?;
    let frames = audio.first().map_or(0, Vec::len);
    if !(4000..=384000).contains(&rate) || frames == 0 || audio.iter().flatten().any(|s| !s.is_finite()) {
        return Err(ApiError::bad("expected nonempty audio with finite samples at 4–384 kHz").param("file"));
    }
    if frames > 600 * rate as usize {
        return Err(ApiError::new(413, "separate recordings of up to 10 minutes at a time").param("file"));
    }
    let start = std::time::Instant::now();
    let mut lease = api.models.acquire(model, Kind::Separation)?;
    let Loaded::Separation(dm) = lease.model() else { unreachable!() };
    let info = dm.info();
    let wanted = selected.as_ref().unwrap_or(&info.sources);
    for name in wanted.iter().map(String::as_str).chain(two) {
        if !info.sources.iter().any(|s| s == name) {
            return Err(
                ApiError::bad(format!("unknown stem {name:?}, choose from {}", info.sources.join(", "))).param(if two.is_some() {
                    "two_stems"
                } else {
                    "stems"
                }),
            );
        }
    }
    let seg = o.segment.unwrap_or(info.segment);
    if seg > info.segment {
        return Err(ApiError::bad(format!("segment must be at most {} seconds", info.segment)).param("segment"));
    }
    let count = if two.is_some() { 2 } else { wanted.len() };
    let samples = (frames as u64 * info.sample_rate as u64).div_ceil(rate as u64);
    let bytes = 44 + samples * info.channels as u64 * if pcm16 { 2 } else { 4 };
    if bytes * count as u64 > files::MAX_BYTES as u64 {
        return Err(ApiError::new(
            413,
            "the stem WAVs would exceed 256 MiB. Choose pcm16, fewer stems or a shorter recording",
        )
        .param("file"));
    }
    // Bound very small strides, even for a short input with many shifts.
    let step = ((1.0 - o.overlap) * (seg * info.sample_rate as f64).floor()) as u64;
    let steps = (samples + if o.shifts == 0 { 0 } else { info.sample_rate as u64 / 2 }).div_ceil(step.max(1));
    if o.split && steps * info.models as u64 * o.shifts.max(1) as u64 > 4096 {
        return Err(ApiError::bad(
            "over 4096 model segments. Reduce shifts or overlap, increase segment length, or shorten the recording",
        ));
    }
    let channels = dm.channels();
    let cancel = dm.cancel_handle();
    let out = dm
        .separate_selected_with(&audio, rate, &o, wanted, &mut |done, total| {
            activity::step(done, total);
            if activity::cancelled() {
                cancel.store(true, std::sync::atomic::Ordering::Relaxed);
            }
        })
        .map_err(|e| {
            if activity::cancelled() {
                return activity::cancelled_error();
            }
            if !o.split && e.to_string().contains("split is off") {
                return ApiError::bad("the recording including any shifts must fit one segment when split is off").param("split");
            }
            ApiError::new(500, format!("separation: {e:#}"))
        })?;
    drop(lease);
    drop(audio);
    let mut data = Vec::with_capacity(count);
    let mut write = |stem: &str, samples: &[Vec<f32>]| -> ApiResult<()> {
        if activity::cancelled() {
            return Err(activity::cancelled_error());
        }
        let bytes = demucs::wav_bytes(samples, out.sample_rate, pcm16, clip);
        let mut item = if let Some(files) = &mut inference.files {
            files.wav(bytes)?
        } else {
            json!({"b64_json":crate::b64::encode(&bytes)})
        };
        item["stem"] = json!(stem);
        data.push(item);
        Ok(())
    };
    if let Some(name) = two {
        write(name, out.get(name).unwrap())?;
        write(&format!("no_{name}"), &out.without(name).unwrap())?;
    } else {
        for (name, stem) in out.sources.iter().zip(&out.stems) {
            write(name, stem)?;
        }
    }
    let mut result = json!({"object":"audio.separation","model":model,"sample_rate":out.sample_rate,"channels":channels,
        "pcm16":pcm16,"duration":out.mix[0].len() as f64 /out.sample_rate as f64,"seconds":start.elapsed().as_secs_f64()});
    result["data"] = Value::Array(data);
    Ok(Output::Full(ApiResponse::json(200, &result)))
}
