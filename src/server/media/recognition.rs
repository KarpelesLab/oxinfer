//! Request controls shared by speech recognition, language identification
//! and the Nemotron speech LM's audio questions.
use super::{
    Api, ApiError, ApiRequest, ApiResponse, ApiResult, Arc, Kind, Loaded, Output, Part, Value, decode_audio, field, json, multipart,
};
use crate::server::activity;
use crate::whisper::{TranscribeOptions, Transcriber};

struct Args<'a>(&'a [Part<'a>]);

impl Args<'_> {
    fn text(&self, key: &str) -> Option<String> {
        field(self.0, key).map(Part::text).filter(|s| !s.is_empty())
    }
    fn number(&self, key: &'static str, min: f32, max: f32) -> ApiResult<Option<f32>> {
        self.text(key)
            .map(|s| {
                s.parse::<f32>()
                    .ok()
                    .filter(|v| (min..=max).contains(v))
                    .ok_or_else(|| ApiError::bad(format!("invalid {key}")).param(key))
            })
            .transpose()
    }
    fn count(&self, key: &'static str, max: usize) -> ApiResult<Option<usize>> {
        self.text(key)
            .map(|s| {
                s.parse::<usize>()
                    .ok()
                    .filter(|v| (1..=max).contains(v))
                    .ok_or_else(|| ApiError::bad(format!("{key} must be an integer between 1 and {max}")).param(key))
            })
            .transpose()
    }
    fn seed(&self) -> ApiResult<u64> {
        self.text("seed").map_or(Ok(0), |s| {
            s.parse()
                .map_err(|_| ApiError::bad("seed must be a nonnegative 64-bit integer").param("seed"))
        })
    }
    fn flag(&self, key: &'static str, default: bool) -> ApiResult<bool> {
        match self.text(key).as_deref() {
            Some("true" | "1") => Ok(true),
            Some("false" | "0") => Ok(false),
            None => Ok(default),
            _ => Err(ApiError::bad(format!("{key} must be a boolean")).param(key)),
        }
    }
    // Accept a JSON array or a comma-separated list, including an explicit
    // [] to turn off the model's default token suppression.
    fn list<T: serde::de::DeserializeOwned>(&self, key: &'static str, max: usize) -> ApiResult<Option<Vec<T>>> {
        let Some(s) = self.text(key) else { return Ok(None) };
        if s.len() > max * 32 + 16 {
            return Err(ApiError::bad(format!("{key} is too long")).param(key));
        }
        let array = if s.starts_with('[') { s } else { format!("[{s}]") };
        serde_json::from_str::<Vec<T>>(&array)
            .ok()
            .filter(|v| v.len() <= max)
            .map(Some)
            .ok_or_else(|| ApiError::bad(format!("{key} must be a list of up to {max} numbers")).param(key))
    }
}

pub(super) fn options(parts: &[Part<'_>], translate: bool, format: &str, words: bool) -> ApiResult<TranscribeOptions> {
    let a = Args(parts);
    let mut o = TranscribeOptions {
        beam_size: a.count("beam_size", 32)?,
        patience: a.number("patience", f32::MIN_POSITIVE, 64.)?,
        length_penalty: a.number("length_penalty", 0., 1.)?,
        best_of: a.count("best_of", 32)?,
        language: a.text("language"),
        initial_prompt: a.text("prompt"),
        task: translate.then_some(crate::whisper::Task::Translate),
        timestamps: format != "json" && format != "text",
        word_timestamps: words,
        transcript_mode: a.text("transcript_mode"),
        prefix: a.text("prefix"),
        condition_on_prev_tokens: a.flag("condition_on_prev_tokens", false)?,
        suppress_blank: a.flag("suppress_blank", true)?,
        suppress_tokens: a.list("suppress_tokens", 4096)?,
        batch_size: a.count("batch_size", 32)?.unwrap_or(8),
        seed: a.seed()?,
        max_new_tokens: a.count("max_new_tokens", 4096)?,
        compression_ratio_threshold: a.number("compression_ratio_threshold", f32::MIN_POSITIVE, f32::MAX)?,
        logprob_threshold: a.number("logprob_threshold", f32::MIN, 0.)?,
        no_speech_threshold: a.number("no_speech_threshold", 0., 1.)?,
        ..Default::default()
    };
    if o.no_speech_threshold.is_some() && o.logprob_threshold.is_none() {
        return Err(ApiError::bad("no_speech_threshold needs logprob_threshold").param("no_speech_threshold"));
    }
    if o.patience.is_some() && o.beam_size.is_none() {
        return Err(ApiError::bad("patience needs beam_size").param("patience"));
    }
    if let Some(temps) = a.list::<f32>("temperatures", 10)? {
        if a.text("temperature").is_some() || temps.is_empty() || temps.iter().any(|t| !(0.0..=2.0).contains(t)) {
            return Err(ApiError::bad("use temperature or temperatures (1 to 10 values in 0–2)").param("temperatures"));
        }
        o.temperatures = temps;
    } else if let Some(t) = a.number("temperature", 0., 2.)? {
        o.temperatures = vec![t];
    }
    Ok(o)
}

pub(super) fn validate(t: &Transcriber, o: &TranscribeOptions) -> ApiResult<()> {
    if t.info().family == "whisper" {
        if o.max_new_tokens.is_some_and(|n| n > 448) {
            return Err(ApiError::bad("Whisper generates up to 448 tokens per window").param("max_new_tokens"));
        }
    } else {
        if o.temperatures.len() > 1
            || o.compression_ratio_threshold.is_some()
            || o.logprob_threshold.is_some()
            || o.condition_on_prev_tokens
            || !o.suppress_blank
            || o.prefix.is_some()
        {
            return Err(ApiError::bad(
                "temperature retries, silence thresholds, condition_on_prev_tokens, suppress_blank and prefix require Whisper",
            ));
        }
        if t.cohere().is_none() && o.suppress_tokens.is_some() {
            return Err(ApiError::bad("suppress_tokens requires Whisper or Cohere Transcribe").param("suppress_tokens"));
        }
        if t.gigaam().is_some() && o.max_new_tokens.is_some() {
            return Err(ApiError::bad("max_new_tokens is unavailable for GigaAM").param("max_new_tokens"));
        }
    }
    Ok(())
}

fn languages(t: &Transcriber, pcm: &[f32], limit: usize) -> ApiResult<Value> {
    if t.info().family != "whisper" || !t.info().multilingual {
        return Err(ApiError::bad("language detection requires a multilingual Whisper checkpoint").param("model"));
    }
    let first = &pcm[..pcm.len().min(30 * crate::whisper::mel::SAMPLE_RATE)];
    let values = t
        .detect_language(first)
        .map_err(|e| ApiError::bad(format!("{e:#}")).param("model"))?;
    let (language, p) = values
        .first()
        .ok_or_else(|| ApiError::bad("no languages on this checkpoint").param("model"))?;
    let choices: Vec<_> = values
        .iter()
        .take(limit)
        .map(|(l, p)| json!({"language":l,"probability":p}))
        .collect();
    Ok(json!({"language":language,"probability":p,"languages":choices}))
}

fn answer(t: &Transcriber, pcm: &[f32], request: &crate::nemotron_asr::Request<'_>) -> ApiResult<Value> {
    let lm = t
        .speech_lm()
        .ok_or_else(|| ApiError::bad("audio questions require Nemotron 3.5 Transcribe").param("model"))?;
    if lm.speech.num_tokens(pcm.len()) == 0 {
        return Err(ApiError::bad("recording is shorter than one frame").param("file"));
    }
    let _run = crate::engine::RUN.lock().unwrap_or_else(|e| e.into_inner());
    if activity::cancelled() {
        return Err(activity::cancelled_error());
    }
    let reply = lm
        .run(pcm, request, &mut |_| {
            if activity::cancelled() {
                crate::generate::Flow::Stop
            } else {
                crate::generate::Flow::Continue
            }
        })
        .map_err(|e| ApiError::new(500, format!("audio question: {e:#}")))?;
    if activity::cancelled() {
        return Err(activity::cancelled_error());
    }
    let generated = reply.tokens.len();
    Ok(
        json!({"text":reply.text,"duration":pcm.len() as f64 / crate::whisper::mel::SAMPLE_RATE as f64,
        "finish_reason":if reply.stopped{"length"}else{"stop"},
        "usage":{"prompt_tokens":reply.prompt_tokens,"audio_tokens":reply.audio_tokens,"completion_tokens":generated,"total_tokens":reply.prompt_tokens+generated},
        "timings":{"features":reply.feature_secs,"encode":reply.encode_secs,"prefill":reply.prefill_secs,"decode":reply.decode_secs}}),
    )
}

pub(in crate::server) fn run(api: &Arc<Api>, req: &ApiRequest, questions: bool) -> ApiResult<Output> {
    let parts = multipart(req.content_type.as_deref(), &req.body)?;
    let a = Args(&parts);
    let id = a.text("model").ok_or_else(|| ApiError::bad("model is required").param("model"))?;
    let files: Vec<_> = parts.iter().filter(|p| p.name == "file").collect();
    if files.is_empty() {
        return Err(ApiError::bad("file is required").param("file"));
    }
    if a.flag("stream", false)? {
        return Err(ApiError::bad("use async for a background job").param("stream"));
    }
    let prompt = a.text("prompt");
    let system = a.text("system");
    let request = if questions {
        let prompt = prompt
            .as_deref()
            .ok_or_else(|| ApiError::bad("prompt is required").param("prompt"))?;
        if prompt.len() + system.as_ref().map_or(0, String::len) > 65536 {
            return Err(ApiError::bad("prompt and system text exceed 64 KiB").param("prompt"));
        }
        Some(crate::nemotron_asr::Request {
            prompt,
            system: system.as_deref(),
            think: a.flag("think", false)?,
            temperature: a.number("temperature", 0., 2.)?.unwrap_or(0.),
            seed: a.seed()?,
            max_new_tokens: a.count("max_new_tokens", 4096)?,
            prefill_chunk: a.count("prefill_chunk", 1024)?.unwrap_or(256),
        })
    } else {
        None
    };
    let limit = a.count("top_k", 100)?.unwrap_or(5);
    api.models.check(&id, Kind::Transcription)?;
    let mut lease = api.models.acquire(&id, Kind::Transcription)?;
    let Loaded::Transcription(t) = lease.model() else { unreachable!() };
    let mut results = Vec::with_capacity(files.len());
    for (idx, file) in files.iter().enumerate() {
        if activity::cancelled() {
            return Err(activity::cancelled_error());
        }
        let started = std::time::Instant::now();
        let pcm = decode_audio(file)?;
        let mut out = if let Some(r) = &request {
            answer(t, &pcm, r)?
        } else {
            languages(t, &pcm, limit)?
        };
        out["seconds"] = json!(started.elapsed().as_secs_f64());
        results.push(out);
        activity::step(idx + 1, files.len());
    }
    let value = if results.len() == 1 {
        results.pop().unwrap()
    } else {
        Value::Array(results)
    };
    Ok(Output::Full(ApiResponse::json(200, &value)))
}
