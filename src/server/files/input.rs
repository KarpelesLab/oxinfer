//! Resolve file IDs at the authenticated gateway, before model routing.
//! Only native media slots are eligible. Text, model names, tool arguments,
//! arbitrary user JSON and previous assistant turns never request a file.
use super::*;
use std::borrow::Cow;
use std::io::Write;

struct Resolver<'a> {
    api: &'a Arc<Api>,
    req: &'a ApiRequest,
    remaining: usize,
    count: usize,
}

fn invalid() -> ApiError {
    ApiError::bad("expected one valid file_id without inline data").param("file_id")
}

fn id(v: &Value) -> ApiResult<Option<&str>> {
    if let Some(s) = v.as_str().filter(|s| node_of(s).is_some()) {
        return Ok(Some(s));
    }
    if let Some(id) = v.get("file_id").filter(|v| !v.is_null()) {
        if [
            "data",
            "file_data",
            "file_url",
            "b64_json",
            "url",
            "image_url",
            "video_url",
            "audio_url",
            "source",
        ]
        .iter()
        .any(|k| !v[*k].is_null())
        {
            return Err(invalid());
        }
        return id.as_str().filter(|s| node_of(s).is_some()).map(Some).ok_or_else(invalid);
    }
    Ok(None)
}

impl Resolver<'_> {
    fn get(&mut self, id: &str) -> ApiResult<ApiResponse> {
        if node_of(id).is_none() {
            return Err(invalid());
        }
        self.count += 1;
        if self.count > 64 || self.remaining == 0 {
            return Err(too_large());
        }
        let who = owner(self.api, self.req)?;
        let lookup = ApiRequest::new("GET", &format!("/v1/files/{id}/content"), None, vec![]);
        let res = route_id(self.api, &lookup, Some(who))?.collect();
        if res.status != 200 {
            return Err(match res.status {
                404 => missing(),
                409 => ApiError::new(409, "file upload is pending").code("file_pending"),
                _ => ApiError::new(res.status, "file content unavailable").param("file_id"),
            });
        }
        self.remaining = self.remaining.checked_sub(res.body.len()).ok_or_else(too_large)?;
        Ok(res)
    }

    fn encoded(&mut self, id: &str) -> ApiResult<String> {
        let file = self.get(id)?;
        let mut out = format!("data:{};base64,", file.content_type).into_bytes();
        crate::b64::encode_into(&file.body, &mut out);
        Ok(String::from_utf8(out).expect("ASCII MIME and base64"))
    }

    fn media(&mut self, slot: &mut Value) -> ApiResult<()> {
        let entries = match slot {
            Value::Array(a) => a.as_mut_slice(),
            _ => std::slice::from_mut(slot),
        };
        for item in entries {
            if let Some(file) = id(item)? {
                let data = self.encoded(file)?;
                // Keep the strength of an LTX conditioning object.
                if item.get("strength").is_some() {
                    item.as_object_mut().unwrap().remove("file_id");
                    item["url"] = Value::String(data);
                } else {
                    *item = Value::String(data);
                }
            } else {
                for k in ["url", "image_url", "video_url", "audio_url", "b64_json"] {
                    if let Some(field) = item.get_mut(k)
                        && let Some(file) = id(field)?
                    {
                        *field = Value::String(self.encoded(file)?);
                    }
                }
            }
        }
        Ok(())
    }

    fn part(&mut self, p: &mut Value) -> ApiResult<()> {
        let (keys, primary): (&[&str], &str) = match p["type"].as_str() {
            Some("file" | "input_file") => {
                let f = if p["file"].is_object() { &mut p["file"] } else { p };
                if let Some(file) = id(f)? {
                    let data = self.encoded(file)?;
                    f.as_object_mut().unwrap().remove("file_id");
                    f["file_data"] = Value::String(data);
                } else {
                    for k in ["file_data", "file_url", "url", "data"] {
                        if let Some(v) = f.get_mut(k) {
                            self.media(v)?;
                        }
                    }
                }
                return Ok(());
            }
            Some("input_audio") => {
                let a = if p.get("input_audio").is_some() { &p["input_audio"] } else { &*p };
                let file = match id(a)? {
                    Some(id) => Some(id),
                    None => id(&a["data"])?,
                };
                if let Some(file) = file {
                    let attachment = self.get(file)?;
                    let data = crate::b64::encode(&attachment.body);
                    let format = a["format"]
                        .as_str()
                        .map(String::from)
                        .unwrap_or_else(|| media::extension(&attachment.body, Some(&attachment.content_type), None));
                    p.as_object_mut().unwrap().remove("file_id");
                    p["input_audio"] = json!({"data":data,"format":format});
                }
                return Ok(());
            }
            Some("image") if !p["source"].is_null() => {
                let source = &mut p["source"];
                if let Some(file) = id(source)? {
                    *source = json!({"type":"url","url":self.encoded(file)?});
                } else if let Some(v) = source.get_mut("url") {
                    self.media(v)?;
                }
                return Ok(());
            }
            Some("image_url" | "input_image" | "image") => (&["image_url", "image", "url"], "image_url"),
            Some("video_url" | "input_video") => (&["video_url", "video"], "video_url"),
            Some("audio_url") => (&["audio_url"], "audio_url"),
            _ => return Ok(()),
        };
        if let Some(file) = id(p)? {
            let data = self.encoded(file)?;
            p.as_object_mut().unwrap().remove("file_id");
            p[primary] = Value::String(data);
        } else {
            for &k in keys {
                if let Some(v) = p.get_mut(k) {
                    self.media(v)?;
                }
            }
        }
        Ok(())
    }

    fn messages(&mut self, body: &mut Value, field: &str) -> ApiResult<()> {
        let Some(messages) = body.get_mut(field).and_then(Value::as_array_mut) else {
            return Ok(());
        };
        for message in messages {
            if !matches!(message["role"].as_str(), Some("user" | "tool")) {
                continue;
            }
            let Some(parts) = message.get_mut("content").and_then(Value::as_array_mut) else {
                continue;
            };
            for p in parts {
                self.part(p)?;
                if p["type"] == "tool_result"
                    && let Some(parts) = p.get_mut("content").and_then(Value::as_array_mut)
                {
                    for part in parts {
                        self.part(part)?;
                    }
                }
            }
        }
        Ok(())
    }

    fn json(&mut self, body: &mut Value, path: &str, fields: &[&str]) -> ApiResult<()> {
        match path {
            "/v1/chat/completions" | "/v1/messages" | "/v1/messages/count_tokens" => {
                self.messages(body, "messages")?;
                if path == "/v1/chat/completions" {
                    for k in ["/audio/reference", "/audio/voice_reference"] {
                        if let Some(slot) = body.pointer_mut(k) {
                            self.media(slot)?;
                        }
                    }
                }
            }
            "/v1/decide" => {
                if let Some(slot) = body.pointer_mut("/attachments/images") {
                    self.media(slot)?;
                }
                if let Some(parts) = body.get_mut("state").and_then(Value::as_array_mut) {
                    for part in parts {
                        if let Some(image) = part.get_mut("image") {
                            self.media(image)?;
                        } else if part["type"] == "image_url" {
                            self.part(part)?;
                        }
                    }
                }
            }
            "/v1/responses" | "/v1/responses/input_tokens" => self.messages(body, "input")?,
            "/v1/embeddings" => {
                if let Some(input) = body.get_mut("input") {
                    let items = match input {
                        Value::Array(a) => a.as_mut_slice(),
                        v => std::slice::from_mut(v),
                    };
                    for item in items {
                        if item["type"] == "input_audio" {
                            self.part(item)?;
                        }
                    }
                }
            }
            _ => {}
        }
        if fields.contains(&"file")
            && let Some(file) = body.as_object_mut().unwrap().remove("file_id")
        {
            if !body["file"].is_null() || !body["image"].is_null() {
                return Err(invalid());
            }
            body["file"] = json!({"file_id":file});
        }
        for &key in fields {
            if let Some(v) = body.get_mut(key) {
                self.media(v)?;
            }
        }
        Ok(())
    }

    // Rebuild the multipart body with a fresh boundary. Using the original
    // one could turn bytes in a stored file into extra model parameters.
    fn form(&mut self, parts: Vec<media::Part<'_>>, fields: &[&str]) -> ApiResult<(String, Vec<u8>)> {
        let boundary = format!("oxinfer-{}", random_id());
        let mut out = Vec::new();
        for mut p in parts {
            if p.name == "file_mode" {
                continue;
            }
            if fields.contains(&"file") && p.name == "file_id" {
                if node_of(&p.text()).is_none() {
                    return Err(invalid());
                }
                p.name = "file".into();
            }
            if p.filename.is_none() && p.data.len() <= 128 && fields.contains(&p.name.trim_end_matches("[]")) {
                let text = p.text();
                if node_of(&text).is_some() {
                    let file = self.get(&text)?;
                    let ext = media::extension(&file.body, Some(&file.content_type), None);
                    p.filename = Some(format!("file.{ext}"));
                    p.content_type = Some(file.content_type);
                    p.data = Cow::Owned(file.body);
                }
            }
            if [&p.name]
                .into_iter()
                .chain(p.filename.iter())
                .any(|v| v.contains(['\r', '\n', '"', ';']))
                || p.content_type.as_ref().is_some_and(|s| s.contains(['\r', '\n']))
            {
                return Err(ApiError::bad("invalid multipart headers"));
            }
            write!(out, "--{boundary}\r\nContent-Disposition: form-data; name=\"{}\"", p.name).unwrap();
            if let Some(name) = p.filename {
                write!(out, "; filename=\"{name}\"").unwrap();
            }
            if let Some(mime) = p.content_type {
                write!(out, "\r\nContent-Type: {mime}").unwrap();
            }
            out.extend_from_slice(b"\r\n\r\n");
            out.extend_from_slice(&p.data);
            out.extend_from_slice(b"\r\n");
            if out.len() > self.api.opts.max_body {
                return Err(too_large());
            }
        }
        write!(out, "--{boundary}--\r\n").unwrap();
        Ok((format!("multipart/form-data; boundary={boundary}"), out))
    }
}

fn audio_form(body: Value) -> ApiResult<Vec<media::Part<'static>>> {
    if body.get("file_id").is_some() && body.get("file").is_some() {
        return Err(invalid());
    }
    let mut parts = Vec::new();
    let Value::Object(fields) = body else { unreachable!() };
    for (key, v) in fields {
        let files = matches!(key.as_str(), "file" | "file_id");
        let name = if files { "file" } else { key.as_str() };
        let values = match v {
            Value::Array(a) => a,
            v => vec![v],
        };
        for v in values {
            let data = if files {
                id(&v)?.ok_or_else(invalid)?.as_bytes().to_vec()
            } else if let Value::String(s) = v {
                s.into_bytes()
            } else {
                v.to_string().into_bytes()
            };
            parts.push(media::Part {
                name: name.into(),
                filename: None,
                content_type: None,
                data: Cow::Owned(data),
            });
        }
    }
    Ok(parts)
}

fn fields(path: &str) -> Option<&'static [&'static str]> {
    Some(match path {
        "/v1/chat/completions"
        | "/v1/responses"
        | "/v1/responses/input_tokens"
        | "/v1/messages"
        | "/v1/messages/count_tokens"
        | "/v1/embeddings" => &[],
        "/v1/images/generations" | "/v1/images/edits" => &["image", "images", "mask", "control_image"],
        "/v1/audio/transcriptions" | "/v1/audio/translations" | "/v1/audio/isolations" => &["file"],
        "/v1/audio/speech" => &["voice_reference"],
        "/v1/images/world" => &["image", "foreground_masks", "sky_mask", "depth_map"],
        "/v1/images/depth" | "/v1/images/segment" | "/v1/ocr" => &["image", "file"],
        "/v1/cua/act" => &["image", "history_frames"],
        "/v1/videos/depth" => &["video", "file"],
        "/v1/videos" | "/v1/videos/generations" => &[
            "first_frame",
            "last_frame",
            "input_reference",
            "image",
            "references",
            "reference",
            "audio_input",
            "video_input",
            "video_conditioning",
            "conditioning_attention_mask",
            "dubit",
        ],
        "/v1/systemone" | "/v1/decide" => &["images", "videos"],
        p if p.starts_with("/v1/videos/") && p.ends_with("/content") => &[],
        _ => return None,
    })
}

fn mode(current: &mut Option<String>, next: &str) -> ApiResult<()> {
    if !matches!(next, "inline" | "reference") || current.as_deref().is_some_and(|s| s != next) {
        return Err(ApiError::bad("supply one file_mode, inline or reference").param("file_mode"));
    }
    *current = Some(next.into());
    Ok(())
}

pub(in crate::server) fn prepare(api: &Arc<Api>, req: &ApiRequest, path: &str) -> ApiResult<(Option<ApiRequest>, Option<Owner>)> {
    let Some(fields) = fields(path) else { return Ok((None, None)) };
    let mut setting = None;
    let mut query = Vec::new();
    if !req.query.is_empty() {
        for pair in req.query.split('&') {
            let (k, v) = pair.split_once('=').unwrap_or((pair, ""));
            if super::super::percent_decode(k) == "file_mode" {
                mode(&mut setting, &super::super::percent_decode(v))?;
            } else {
                query.push(pair);
            }
        }
    }
    let mut replacement = None;
    // Don't parse or copy ordinary inference traffic just to look for IDs.
    let may_contain = |needle: &[u8]| memchr::memmem::find(&req.body, needle).is_some();
    if !req.body.is_empty() && (may_contain(b"file-") || may_contain(b"file_mode") || may_contain(b"file_id") || may_contain(b"\\u")) {
        let mut resolver = Resolver {
            api,
            req,
            remaining: api.opts.max_body,
            count: 0,
        };
        if req.content_type.as_deref().is_some_and(|ct| ct.starts_with("multipart/")) {
            let parts = media::multipart(req.content_type.as_deref(), &req.body)?;
            for p in parts.iter().filter(|p| p.name == "file_mode") {
                mode(&mut setting, &p.text())?;
            }
            let form = resolver.form(parts, fields)?;
            if setting.is_some() || resolver.count != 0 {
                replacement = Some(form);
            }
        } else {
            let mut body = json_body(req)?;
            let field = body.as_object_mut().unwrap().remove("file_mode");
            if let Some(v) = &field {
                mode(&mut setting, v.as_str().unwrap_or_default())?;
            }
            if matches!(path, "/v1/audio/transcriptions" | "/v1/audio/translations")
                && (body.get("file_id").is_some() || body.get("file").is_some())
            {
                replacement = Some(resolver.form(audio_form(body)?, fields)?);
            } else {
                resolver.json(&mut body, path, fields)?;
                if resolver.count != 0 || field.is_some() {
                    replacement = Some(("application/json".to_string(), body.to_string().into_bytes()));
                }
            }
        }
    }
    let out = if setting.as_deref() == Some("reference") {
        Some(owner(api, req)?)
    } else {
        None
    };
    if replacement.is_none() && setting.is_none() {
        return Ok((None, out));
    }
    let mut sub = req.clone();
    if let Some((ct, bytes)) = replacement {
        if bytes.len() > api.opts.max_body {
            return Err(too_large());
        }
        sub.body = bytes;
        sub.content_type = Some(ct);
    }
    sub.query = query.join("&");
    Ok((Some(sub), out))
}
