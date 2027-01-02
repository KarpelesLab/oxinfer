//! Replace only engine-produced media, never user text or tool call payloads.
//! Publish a batch together, or release its slots if any item fails.
use super::*;
use crate::server::{Producer, Sink};
use std::io::Write;

pub(in crate::server) struct Batch {
    api: Arc<Api>,
    owner: Owner,
    unpublished: Vec<String>,
}

impl Drop for Batch {
    fn drop(&mut self) {
        if !self.unpublished.is_empty() {
            let mut entries = self.api.files.entries();
            for id in &self.unpublished {
                entries.items.remove(id);
            }
        }
    }
}

fn malformed() -> ApiError {
    ApiError::new(502, "invalid generated media response")
}

fn decode(value: &str) -> ApiResult<Vec<u8>> {
    let base = value.strip_prefix("data:image/png;base64,").unwrap_or(value);
    crate::b64::decode(base).ok_or_else(malformed)
}

fn audio_type(item: &Value) -> &'static str {
    if matches!(item["format"].as_str(), Some("pcm" | "pcm16")) {
        "audio/pcm"
    } else {
        "audio/wav"
    }
}

impl Batch {
    pub(super) fn new(api: &Arc<Api>, owner: Owner) -> Self {
        Self {
            api: api.clone(),
            owner,
            unpublished: Vec::new(),
        }
    }

    /// Publish only after the whole response or this event has succeeded.
    pub(in crate::server) fn commit(&mut self) {
        self.unpublished.clear();
    }

    pub(in crate::server) fn png(&mut self, bytes: Vec<u8>) -> ApiResult<Value> {
        self.save(bytes, "image/png")
    }

    pub(in crate::server) fn wav(&mut self, bytes: Vec<u8>) -> ApiResult<Value> {
        self.save_as(bytes, "audio/wav", "wav")
    }

    /// Keep probability traces out of the bounded background job result.
    pub(in crate::server) fn probabilities(&mut self, v: &mut Value) -> ApiResult<()> {
        if let Some(values) = v.get("probabilities") {
            let bytes = serde_json::to_vec(values).map_err(|_| malformed())?;
            if bytes.len() > 128 * 1024 {
                v.as_object_mut().unwrap().remove("probabilities");
                v["probabilities_file"] = self.save_as(bytes, "application/json", "json")?;
            }
        }
        Ok(())
    }

    fn save(&mut self, bytes: Vec<u8>, mime: &str) -> ApiResult<Value> {
        if bytes.is_empty() {
            return Err(malformed());
        }
        let ext = match mime {
            "audio/pcm" => "pcm".to_string(),
            "application/octet-stream" => "bin".to_string(),
            _ => super::super::world::extension(mime).map_or_else(|| media::extension(&bytes, Some(mime), None), String::from),
        };
        self.save_as(bytes, mime, &ext)
    }

    fn save_as(&mut self, bytes: Vec<u8>, mime: &str, ext: &str) -> ApiResult<Value> {
        let mut e = Entry::new(self.owner, &format!("output.{ext}"), mime, Some(bytes.len()))?;
        e.data = Some(Arc::new(bytes));
        let file = create(&self.api, e)?;
        self.unpublished.push(file["file_id"].as_str().unwrap().into());
        Ok(file)
    }

    fn extend(&mut self, item: &mut Value, bytes: Vec<u8>, mime: &str) -> ApiResult<()> {
        let Value::Object(mut fields) = self.save(bytes, mime)? else {
            unreachable!()
        };
        // Chat's audio.id identifies the audio turn. Preserve it independently.
        if item.get("id").is_some() {
            fields.remove("id");
        }
        item.as_object_mut().ok_or_else(malformed)?.extend(fields);
        Ok(())
    }

    fn replace(&mut self, item: &mut Value, key: &str, mime: &str, flatten: bool) -> ApiResult<()> {
        let Some(raw) = item.get(key).and_then(Value::as_str) else {
            return Ok(());
        };
        let bytes = decode(raw)?;
        if flatten {
            item.as_object_mut().unwrap().remove(key);
            self.extend(item, bytes, mime)
        } else {
            item[key] = self.save(bytes, mime)?;
            Ok(())
        }
    }

    fn image(&mut self, item: &mut Value) -> ApiResult<()> {
        self.replace(item, "b64_json", "image/png", true)?;
        self.replace(item, "url", "image/png", true)
    }

    fn transform(&mut self, path: &str, v: &mut Value) -> ApiResult<()> {
        match path {
            "/v1/audio/segments" => {
                if let Some(items) = v.get_mut("segments").and_then(Value::as_array_mut) {
                    for item in items {
                        self.replace(item, "b64_json", "audio/wav", true)?;
                    }
                }
                self.probabilities(v)?;
            }
            "/v1/images/generations" | "/v1/images/edits" | "/v1/audio/speech" | "/v1/audio/separations" | "/v1/embeddings" => {
                if let Some(items) = v.get_mut("data").and_then(Value::as_array_mut) {
                    for item in items {
                        match path {
                            "/v1/embeddings" => self.replace(item, "embedding", "application/octet-stream", false)?,
                            "/v1/audio/separations" => self.replace(item, "b64_json", "audio/wav", true)?,
                            "/v1/audio/speech" => self.replace(item, "audio", audio_type(item), true)?,
                            _ => self.image(item)?,
                        }
                    }
                }
            }
            "/v1/chat/completions" => {
                if let Some(choices) = v.get_mut("choices").and_then(Value::as_array_mut) {
                    for choice in choices {
                        if let Some(audio) = choice.pointer_mut("/message/audio") {
                            self.replace(audio, "data", audio_type(audio), true)?;
                        }
                    }
                }
            }
            "/v1/images/segment" => {
                if let Some(items) = v.get_mut("instances").and_then(Value::as_array_mut) {
                    for item in items {
                        self.replace(item, "mask", "image/png", false)?;
                    }
                }
            }
            "/v1/images/depth" | "/v1/videos/depth" => {
                self.replace(v, "png", "image/png", false)?;
                self.replace(v, "png16", "image/png", false)?;
                self.replace(v, "depth", "application/octet-stream", false)?;
            }
            "/v1/audio/isolations" => {
                self.replace(v, "voice", "audio/wav", false)?;
                self.replace(v, "background", "audio/wav", false)?;
            }
            _ => {}
        }
        Ok(())
    }
}

fn append(buf: &mut Vec<u8>, chunk: &[u8], limit: usize) -> ApiResult<()> {
    if chunk.len() > limit - buf.len() {
        return Err(too_large());
    }
    buf.extend_from_slice(chunk);
    Ok(())
}

// Native SSE has one JSON data line per event. Reassemble lines even when
// forwarded chunks split a UTF-8 codepoint or contain several events.
fn event(batch: &mut Batch, path: &str, pcm: &mut Vec<u8>, frame: &[u8], sink: Sink) -> ApiResult<bool> {
    let mut offset = 0;
    for line in frame.split_inclusive(|b| *b == b'\n') {
        if let Some(data) = line.strip_prefix(b"data:") {
            let data = data.trim_ascii();
            if data == b"[DONE]" || data.is_empty() {
                break;
            }
            let mut item: Value = serde_json::from_slice(data).map_err(|_| malformed())?;
            match path {
                "/v1/audio/speech" => match item["type"].as_str() {
                    Some("speech.audio.delta") => {
                        append(pcm, &decode(item["audio"].as_str().ok_or_else(malformed)?)?, MAX_BYTES)?;
                        return Ok(true);
                    }
                    Some("speech.audio.done") => batch.extend(&mut item, std::mem::take(pcm), "audio/pcm")?,
                    _ => break,
                },
                "/v1/chat/completions" => {
                    let Some(choice) = item.pointer_mut("/choices/0") else { break };
                    let done = !choice["finish_reason"].is_null();
                    let Some(audio) = choice.pointer_mut("/delta/audio") else { break };
                    if let Some(raw) = audio["data"].as_str() {
                        append(pcm, &decode(raw)?, MAX_BYTES)?;
                        audio.as_object_mut().unwrap().remove("data");
                    }
                    if done && !pcm.is_empty() {
                        batch.extend(audio, std::mem::take(pcm), "audio/pcm")?;
                    } else if audio.get("transcript").is_none() {
                        return Ok(true);
                    }
                }
                _ if item["type"].as_str().is_some_and(|t| t.ends_with(".completed")) => batch.image(&mut item)?,
                _ => break,
            }
            let mut bytes = frame[..offset].to_vec();
            writeln!(bytes, "data: {item}").unwrap();
            bytes.extend_from_slice(&frame[offset + line.len()..]);
            return Ok(sink(&bytes));
        }
        offset += line.len();
    }
    Ok(sink(frame))
}

fn stream(mut batch: Batch, path: &str, producer: Producer, sink: Sink) {
    let mut frame = Vec::new();
    let mut pcm = Vec::new();
    let mut active = true;
    let fail = |sink: Sink, e: ApiError| {
        let value = json!({"type":"error","error":e.to_json()["error"]});
        sink(format!("event: error\ndata: {value}\n\n").as_bytes());
    };
    producer(&mut |chunk| {
        if !active {
            return false;
        }
        for line in chunk.split_inclusive(|b| *b == b'\n') {
            let sent = append(&mut frame, line, MAX_BYTES * 2).and_then(|()| {
                if !frame.ends_with(b"\n\n") && !frame.ends_with(b"\r\n\r\n") {
                    return Ok(true);
                }
                let ok = event(&mut batch, path, &mut pcm, &frame, sink)?;
                frame.clear();
                if ok {
                    batch.commit();
                }
                Ok(ok)
            });
            active = match sent {
                Ok(ok) => ok,
                Err(e) => {
                    fail(sink, e);
                    false
                }
            };
            if !active {
                return false;
            }
        }
        true
    });
    if active && (!frame.is_empty() || !pcm.is_empty()) {
        fail(sink, malformed());
    }
}

fn binary(ct: &str) -> bool {
    super::super::world::extension(ct).is_some()
        || ct.starts_with("audio/")
        || ct.starts_with("image/")
        || ct.starts_with("video/")
        || ct.starts_with("application/octet-stream")
}

impl Batch {
    pub(super) fn respond(self, path: &str, request: &[u8], out: Output) -> ApiResult<Output> {
        self.respond_checked(path, request, out, None, |_, _| Ok(()))
    }

    // Short transcripts and pages remain directly readable by clients.
    // Large ones (especially word timestamps) use the same expiring files
    // as generated media, preserving the exact response bytes.
    fn document(&mut self, r: ApiResponse, format: &str) -> ApiResult<ApiResponse> {
        let (mime, extension) = match r.content_type.split(';').next().unwrap_or_default().trim() {
            "application/json" => {
                if r.body.len() <= jobs::MAX_RESULT {
                    return Ok(r);
                }
                ("application/json", "json")
            }
            mime @ ("text/plain" | "text/markdown") => {
                let text = std::str::from_utf8(&r.body).map_err(|_| malformed())?;
                if text.len() <= jobs::MAX_RESULT {
                    let inline = ApiResponse::json(r.status, &json!({"text":text, "response_format":format}));
                    if inline.body.len() <= jobs::MAX_RESULT {
                        return Ok(inline);
                    }
                }
                (
                    mime,
                    match format {
                        "srt" => "srt",
                        "vtt" => "vtt",
                        "markdown" => "md",
                        _ => "txt",
                    },
                )
            }
            _ => return Err(malformed()),
        };
        let mut file = self.save_as(r.body, mime, extension)?;
        file["response_format"] = format.into();
        Ok(ApiResponse::json(r.status, &file))
    }

    /// Let a job accept the complete result before committing its files.
    pub(super) fn respond_checked(
        mut self,
        path: &str,
        request: &[u8],
        out: Output,
        document: Option<&str>,
        check: impl FnOnce(&ApiResponse, &[String]) -> ApiResult<()>,
    ) -> ApiResult<Output> {
        // A local request already moved its media into the store. Keep
        // them only once the router has accepted the response (no late cancel).
        if !self.unpublished.is_empty() {
            if let Output::Full(r) = &out
                && (200..300).contains(&r.status)
            {
                check(r, &self.unpublished)?;
                self.commit();
            }
            return Ok(out);
        }
        // A worker or HTTP proxy can buffer events (Content-Length) or
        // return one JSON batch using chunked transfer. HTTP framing
        // must not change the file_mode the gateway promised the caller.
        let events = matches!(
            path,
            "/v1/images/generations" | "/v1/images/edits" | "/v1/chat/completions" | "/v1/audio/speech"
        );
        let media_json = events
            || matches!(
                path,
                "/v1/images/depth"
                    | "/v1/images/segment"
                    | "/v1/videos/depth"
                    | "/v1/audio/isolations"
                    | "/v1/audio/separations"
                    | "/v1/audio/segments"
                    | "/v1/embeddings"
            );
        let out = match out {
            Output::Full(r) if events && r.status == 200 && r.content_type.starts_with("text/event-stream") => Output::Stream {
                content_type: r.content_type,
                producer: Box::new(move |sink| {
                    sink(&r.body);
                }),
            },
            out => out,
        };
        // Forwarded responses and other media still arrive in the wire format.
        let r = match out {
            Output::Full(r) if (200..300).contains(&r.status) => r,
            Output::Stream { content_type, producer } if events && content_type.starts_with("text/event-stream") => {
                let path = path.to_string();
                return Ok(Output::Stream {
                    content_type,
                    producer: Box::new(move |sink| stream(self, &path, producer, sink)),
                });
            }
            Output::Stream { content_type, producer }
                if document.is_some() || binary(&content_type) || (media_json && content_type.starts_with("application/json")) =>
            {
                let limit = if document.is_some() || content_type.starts_with("application/json") {
                    super::super::peer::answer_cap(path, request).min(MAX_BYTES * 2)
                } else {
                    MAX_BYTES
                };
                let mut bytes = Vec::new();
                let mut result = Ok(());
                producer(&mut |b| {
                    if result.is_ok() {
                        result = append(&mut bytes, b, limit);
                    }
                    result.is_ok()
                });
                result?;
                ApiResponse::new(200, content_type, bytes)
            }
            other => return Ok(other),
        };
        if let Some(format) = document {
            let response = self.document(r, format)?;
            check(&response, &self.unpublished)?;
            self.commit();
            return Ok(Output::Full(response));
        }
        let value = if binary(&r.content_type) {
            self.save(r.body, &r.content_type)?
        } else if r.content_type.starts_with("application/json") {
            let mut v = serde_json::from_slice(&r.body).map_err(|_| malformed())?;
            self.transform(path, &mut v)?;
            if self.unpublished.is_empty() {
                // A segmentation with no matches still produced a valid result.
                check(&r, &[])?;
                return Ok(Output::Full(r));
            }
            v
        } else {
            return Ok(Output::Full(r));
        };
        let response = ApiResponse::json(r.status, &value);
        check(&response, &self.unpublished)?;
        self.commit();
        Ok(Output::Full(response))
    }
}
