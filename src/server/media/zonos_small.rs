//! ZONOS3-Small uses the same speech model for synthesis and audio understanding.
//! Keep the original sample rate until the wave encoder resamples the recording.
use super::{
    Api, ApiError, ApiResponse, ApiResult, Flow, Kind, Loaded, OPENAI_VOICES, Output, Part, Sink, TempFiles, extension, field, voice,
};
use crate::server::activity;
use crate::tts::{AudioChunk, Speech};
use crate::zonos::small::{Small, Speak, Text};
use serde_json::{Value, json};
use std::sync::Arc;

pub(super) fn speech_options(
    api: &Api,
    model: &str,
    body: &Value,
    voices: &[Option<&str>],
    seed: u64,
    refs: &voice::References,
) -> ApiResult<Option<Speak>> {
    if !api.models.zonos_small(model) {
        if body["generate"] == true {
            return Err(ApiError::bad("sound generation requires a text-to-audio model").param("generate"));
        }
        return Ok(None);
    }
    if voices.iter().flatten().any(|v| *v != "none" && !OPENAI_VOICES.contains(v)) || (!refs.is_empty() && !body["voice"].is_null()) {
        return Err(ApiError::bad("ZONOS3-Small has no stock voices. Omit voice and use instructions or voice_reference").param("voice"));
    }
    // Parse only generation settings. Never copy the base64 recordings or allow a path
    // supplied by the caller to become a local reference.
    let mut settings = json!({"seed":body["seed"].as_u64().unwrap_or(seed)});
    for k in [
        "temperature",
        "top_k",
        "top_p",
        "max_frames",
        "instructions",
        "generate",
        "repetition_penalty",
        "pauses",
        "reference_cfg",
        "instruction_cfg",
        "tag_cfg",
    ] {
        if !body[k].is_null() {
            settings[k] = body[k].clone();
        }
    }
    if !body["max_tokens"].is_null() && settings["max_frames"].is_null() {
        settings["max_frames"] = body["max_tokens"].clone();
    }
    let mut o: Speak = serde_json::from_value(settings).map_err(|e| ApiError::bad(format!("ZONOS3-Small speech options: {e}")))?;
    if o.generate && o.instructions.is_some() {
        return Err(ApiError::bad("sound generation takes a caption as input without voice instructions").param("instructions"));
    }
    if o.generate && !refs.is_empty() {
        return Err(ApiError::bad("sound generation takes a caption without voice references").param("voice_reference"));
    }
    if !(1..=9000).contains(&o.max_frames) {
        return Err(ApiError::bad("max_frames must be in 1..=9000").param("max_frames"));
    }
    if !o.temperature.is_finite()
        || o.temperature < 0.0
        || !(0.0..=1.0).contains(&o.top_p)
        || !o.repetition_penalty.is_finite()
        || o.repetition_penalty <= 0.0
    {
        return Err(ApiError::bad(
            "expected non-negative temperature, top_p between 0 and 1 and a positive repetition_penalty",
        ));
    }
    for (k, v) in [
        ("instruction_cfg", o.instruction_cfg),
        ("tag_cfg", o.tag_cfg),
        ("reference_cfg", o.reference_cfg),
    ] {
        if !(1.0..=5.0).contains(&v) {
            return Err(ApiError::bad("ZONOS3-Small guidance must be in 1..=5").param(k));
        }
    }
    refs.zonos_small(&mut o)?;
    Ok(Some(o))
}

fn check_cancelled() -> ApiResult<()> {
    if activity::cancelled() {
        return Err(activity::cancelled_error());
    }
    Ok(())
}

fn inference_error(e: anyhow::Error) -> ApiError {
    if activity::cancelled() {
        return activity::cancelled_error();
    }
    let message = format!("{e:#}");
    if message.starts_with("ZONOS3-Small instructions exceed")
        || message.starts_with("transcription instructions exceed")
        || message.starts_with("with pauses, speaker turns")
        || message.starts_with("a speaker turn has no text")
        || message.starts_with("ZONOS3-Small needs speech text")
        || message.starts_with("ZONOS3-Small speech exceeds")
    {
        return ApiError::bad(message);
    }
    ApiError::internal(e)
}

/// The codec decodes a complete utterance. Deliver that single chunk to PCM and SSE callers.
pub(super) fn speak(z: &Small, input: &str, o: Option<&Speak>, on: Option<&mut dyn FnMut(&AudioChunk) -> Flow>) -> ApiResult<Speech> {
    check_cancelled()?;
    let speech = z
        .speak(input, o.ok_or_else(|| ApiError::bad("missing ZONOS3-Small options"))?)
        .map_err(inference_error)?;
    if matches!(speech.finish, crate::engine::StopReason::Cancelled) {
        return Err(activity::cancelled_error());
    }
    check_cancelled()?;
    if let Some(on) = on
        && matches!(
            on(&AudioChunk {
                samples: &speech.audio.samples,
                start: 0,
                sample_rate: speech.audio.sample_rate,
                frames: speech.stats.frames,
                last: true,
            }),
            Flow::Stop
        )
    {
        return Err(activity::cancelled_error());
    }
    Ok(speech)
}

fn text_options(parts: &[Part<'_>], translate: bool) -> ApiResult<Text> {
    let text = |k: &str| field(parts, k).map(Part::text).filter(|s| !s.is_empty());
    if parts.iter().any(|p| {
        p.name.starts_with("timestamp_granularities")
            || matches!(
                p.name.as_str(),
                "beam_size" | "patience" | "length_penalty" | "best_of" | "transcript_mode" | "future_context_ms"
            )
    }) {
        return Err(ApiError::bad(
            "ZONOS3-Small transcribes a recording without timestamps, beam search or streaming lookahead",
        ));
    }
    if !translate && text("target_language").is_some() {
        return Err(ApiError::bad("target_language requires /v1/audio/translations").param("target_language"));
    }
    if text("language").is_some() {
        return Err(ApiError::bad("ZONOS3-Small detects the input language. Set target_language for translation").param("language"));
    }
    let mut o = Text {
        instructions: text("instructions").or_else(|| text("prompt")),
        language: translate.then(|| text("target_language").unwrap_or_else(|| "English".into())),
        ..Default::default()
    };
    fn number<T: std::str::FromStr>(parts: &[Part<'_>], name: &'static str, default: T) -> ApiResult<T> {
        field(parts, name).map_or(Ok(default), |p| {
            p.text().parse().map_err(|_| ApiError::bad(format!("invalid {name}")).param(name))
        })
    }
    o.max_tokens = number(parts, "max_tokens", o.max_tokens)?;
    o.temperature = number(parts, "temperature", o.temperature)?;
    o.top_p = number(parts, "top_p", o.top_p)?;
    o.top_k = number(parts, "top_k", o.top_k)?;
    o.seed = number(parts, "seed", o.seed)?;
    if !(1..16384).contains(&o.max_tokens) || !o.temperature.is_finite() || o.temperature < 0.0 || !(0.0..=1.0).contains(&o.top_p) {
        return Err(ApiError::bad(
            "expected max_tokens in 1..16384, non-negative temperature and top_p between 0 and 1",
        ));
    }
    Ok(o)
}

pub(super) fn transcriptions(
    api: &Arc<Api>,
    parts: &[Part<'_>],
    files: &[&Part<'_>],
    model: String,
    format: String,
    translate: bool,
) -> ApiResult<Output> {
    if matches!(format.as_str(), "srt" | "vtt") {
        return Err(ApiError::bad("ZONOS3-Small supports text, json and verbose_json without timestamps").param("response_format"));
    }
    let stream = matches!(field(parts, "stream").map(Part::text).as_deref(), Some("true" | "1"));
    if stream && files.len() != 1 {
        return Err(ApiError::bad("stream=true takes one file").param("stream"));
    }
    let o = text_options(parts, translate)?;
    api.models.check(&model, Kind::Speech)?;
    let mut clips = Vec::with_capacity(files.len());
    for f in files {
        check_cancelled()?;
        let ext = extension(&f.data, f.content_type.as_deref(), f.filename.as_deref());
        let mut temp = TempFiles::default();
        let path = temp.write(&f.data, &ext)?;
        let (pcm, rate) =
            crate::voice_isolator::load_audio(&path).map_err(|e| ApiError::bad(format!("decode audio: {e:#}")).param("file"))?;
        if rate == 0 || pcm.is_empty() || pcm.len() as f64 / rate as f64 > 300.0 {
            return Err(ApiError::bad("ZONOS3-Small needs a nonempty recording of up to 300 seconds").param("file"));
        }
        clips.push((pcm, rate));
    }
    let api = api.clone();
    let verbose = format == "verbose_json";
    let run = move || -> ApiResult<Vec<Value>> {
        let mut lease = api.models.acquire(&model, Kind::Speech)?;
        let Loaded::ZonosSmall(z) = lease.model() else {
            return Err(ApiError::bad("expected a ZONOS3-Small speech model").param("model"));
        };
        let mut results = Vec::with_capacity(clips.len());
        for (pcm, rate) in clips {
            check_cancelled()?;
            let text = z.transcribe(&pcm, rate, &o).map_err(inference_error)?;
            check_cancelled()?;
            let seconds = pcm.len() as f64 / rate as f64;
            let mut object = json!({"text":text.trim(),"usage":{"type":"duration","seconds":seconds.ceil()}});
            if verbose {
                object["duration"] = json!(seconds);
                object["task"] = json!(if translate { "translate" } else { "transcribe" });
                if let Some(lang) = &o.language {
                    object["target_language"] = json!(lang);
                }
            }
            results.push(object);
        }
        Ok(results)
    };
    if stream {
        let producer = move |sink: Sink| {
            let mut send = |v: Value| sink(format!("data: {v}\n\n").as_bytes());
            match run() {
                Ok(rows) => {
                    let text = &rows[0]["text"];
                    if send(json!({"type":"transcript.text.delta","delta":text})) {
                        send(json!({"type":"transcript.text.done","text":text}));
                    }
                }
                Err(e) => {
                    send(e.to_json());
                }
            }
        };
        return Ok(Output::Stream {
            content_type: "text/event-stream".into(),
            producer: Box::new(producer),
        });
    }
    let mut results = run()?;
    Ok(Output::Full(if results.len() > 1 {
        ApiResponse::json(200, &Value::Array(results))
    } else if format == "text" {
        ApiResponse {
            status: 200,
            content_type: "text/plain; charset=utf-8".into(),
            body: format!("{}\n", results[0]["text"].as_str().unwrap()).into_bytes(),
        }
    } else {
        ApiResponse::json(200, &results.pop().unwrap())
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::server::{ApiRequest, ServerOptions};

    #[test]
    fn zonos_small_alias_advertises_all_routes_without_loading_weights() {
        let opts = ServerOptions::from_pairs(
            "keys_dir=none; update_check=0; log=0; learn_dir=none; model=z=Zyphra/ZONOS3-Small:Q8_0; model=mini=Zyphra/ZONOS3-Mini",
        )
        .unwrap();
        let api = Api::new(opts).unwrap();
        assert!(api.models.zonos_small("z"));
        assert!(!api.models.zonos_small("mini"));
        let get = |url: &str| {
            let r = api.handle(&ApiRequest::new("GET", url, None, Vec::new())).collect();
            assert_eq!(r.status, 200, "{}", String::from_utf8_lossy(&r.body));
            serde_json::from_slice::<Value>(&r.body).unwrap()
        };
        let model = get("/v1/models/z");
        assert_eq!(model["kind"], "speech");
        assert_eq!(model["voice_reference_text"], false);
        let caps = model["capabilities"].as_array().unwrap();
        for name in [
            "text",
            "text-to-speech",
            "speech-to-text",
            "translation",
            "audio-input",
            "voice-cloning",
            "text-to-audio",
        ] {
            assert!(caps.contains(&json!(name)), "{model}");
        }
        let voices = get("/v1/audio/voices?model=z");
        assert_eq!(voices["family"], "zonos3_small");
        assert_eq!(voices["data"], json!([]));
        for (path, body) in [
            ("/v1/audio/speech", json!({"model":"z","input":"hello","voice":"Savannah"})),
            ("/v1/audio/speech", json!({"model":"z","input":["hello"],"voice":["Imogen"]})),
            (
                "/v1/chat/completions",
                json!({"model":"z","messages":[{"role":"user","content":"a"}],"think":true}),
            ),
        ] {
            let r = api.handle(&ApiRequest::post_json(path, &body.to_string())).collect();
            assert_eq!(r.status, 400, "{}", String::from_utf8_lossy(&r.body));
        }
        let sample = crate::b64::encode(&crate::tts::wav_bytes(&[0.05; 22050], 22050));
        let refs = voice::References::parse(&json!({"voice_reference":[sample,sample]})).unwrap();
        let o = speech_options(&api, "z", &json!({"max_tokens":33,"instructions":"calm"}), &[None], 42, &refs)
            .unwrap()
            .unwrap();
        assert_eq!(o.max_frames, 33);
        assert_eq!(o.seed, 42);
        assert_eq!(o.instructions.as_deref(), Some("calm"));
        assert_eq!(o.references.len(), 2);
        assert_eq!(o.references[0].1, 22050);
        assert!(o.transcripts.is_empty());
        assert!(speech_options(&api, "z", &json!({"generate":true}), &[None], 42, &refs).is_err());
        let empty = voice::References::default();
        assert!(speech_options(&api, "z", &json!({"generate":true,"instructions":"warm"}), &[None], 42, &empty).is_err());
        assert!(speech_options(&api, "z", &json!({"max_frames":9001}), &[None], 42, &empty).is_err());
        let o = speech_options(&api, "z", &json!({"generate":true}), &[None], 42, &empty)
            .unwrap()
            .unwrap();
        assert!(o.generate);
    }

    #[test]
    fn zonos_small_cancellation_stops_one_request_and_keeps_the_model_reusable() -> anyhow::Result<()> {
        let dir = crate::testdir::TestDir::new("zonos-small-cancel");
        crate::zonos::small::write_test_bundle(&dir)?;
        let model = Small::load(&dir.to_string_lossy(), &Default::default())?;
        let opts = Speak {
            max_frames: 2,
            ..Default::default()
        };
        let text = Text {
            max_tokens: 2,
            ..Default::default()
        };
        crate::gpu::on_cpu(|| -> anyhow::Result<()> {
            let activity = Arc::new(activity::Activity::new());
            let task = activity.start("speech", "/v1/audio/speech", Some("small".into()), None, None, None);
            {
                let _scope = activity::enter(&task.task);
                let cancel = model.cancel_handle();
                task.task.on_cancel(Box::new(move || cancel.cancel()));
                task.task.cancel();
                let error = speak(&model, "hi", Some(&opts), None).err().unwrap();
                assert_eq!(error.status, 499);
                // A request can be cancelled between acquiring the lease and the engine
                // resetting its flag. The client state remains cancelled.
                assert!(model.chat(&[], 0, "hi", &text).unwrap_err().to_string().contains("cancelled"));
            }
            model.chat(&[], 0, "hi", &text)?;
            let stopped = speak(&model, "hi", Some(&opts), Some(&mut |_| Flow::Stop)).err().unwrap();
            assert_eq!(stopped.status, 499);
            Ok(())
        })
    }

    #[test]
    fn zonos_small_translation_language_is_an_explicit_target() {
        let part = |name: &str, value: &str| Part {
            name: name.into(),
            filename: None,
            content_type: None,
            data: std::borrow::Cow::Owned(value.as_bytes().to_vec()),
        };
        assert_eq!(text_options(&[], true).unwrap().language.as_deref(), Some("English"));
        assert!(text_options(&[], false).unwrap().language.is_none());
        let parts = [
            part("target_language", "Japanese"),
            part("prompt", "Keep names"),
            part("max_tokens", "512"),
        ];
        assert!(text_options(&parts, false).is_err());
        let o = text_options(&parts, true).unwrap();
        assert_eq!(o.language.as_deref(), Some("Japanese"));
        assert_eq!(o.instructions.as_deref(), Some("Keep names"));
        assert_eq!(o.max_tokens, 512);
        assert!(text_options(&[part("timestamp_granularities[]", "word")], false).is_err());
        assert!(text_options(&[part("temperature", "NaN")], false).is_err());
    }
}
