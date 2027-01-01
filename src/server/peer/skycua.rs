//! SkyCUA v1 proposals. The operator starts the local policy service.
//! Only supplied screenshots cross this connection. Nothing executes the plan.

use super::super::ApiResult;
use super::{ApiError, Arc, Duration, Ended, Instant, LOOK, TcpStream, Value, Wire, json, request};

const MAX_BODY: usize = 96 << 20; // SkyCUA's JSON upload limit, including all ten possible frames.

fn invalid() -> ApiError {
    ApiError::new(502, "Invalid response from the local SkyCUA service")
}

fn large() -> ApiError {
    ApiError::new(413, "SkyCUA accepts up to 96 MiB of JSON including base64 screenshots")
}

// SkyCUA checks the image against these dimensions when decoding it. Read only
// the container headers here so a server without media support can use the model.
fn dimensions(data: &[u8]) -> Option<(&'static str, u32, u32)> {
    if let Some(ihdr) = data.strip_prefix(b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR") {
        let (w, rest) = ihdr.split_first_chunk::<4>()?;
        return Some(("png", u32::from_be_bytes(*w), u32::from_be_bytes(*rest.first_chunk()?)));
    }
    let mut rest = data.strip_prefix(b"\xff\xd8")?;
    loop {
        rest = rest.strip_prefix(&[0xff])?;
        let (&marker, segment) = rest.split_first()?;
        match marker {
            0xff => continue,                  // marker fill byte
            0x00 | 0xd8..=0xda => return None, // no frame before end of image or scan
            0x01 | 0xd0..=0xd7 => {
                rest = segment;
                continue;
            }
            _ => {}
        }
        let len = u16::from_be_bytes(*segment.first_chunk()?) as usize;
        let fields = segment.get(2..len)?;
        if matches!(marker, 0xc0..=0xc3 | 0xc5..=0xc7 | 0xc9..=0xcb | 0xcd..=0xcf) {
            let &[_, h1, h2, w1, w2, ..] = fields else { return None };
            return Some(("jpeg", u16::from_be_bytes([w1, w2]).into(), u16::from_be_bytes([h1, h2]).into()));
        }
        rest = &segment[len..];
    }
}

fn frame(image: Value, field: &'static str, left: &mut usize) -> ApiResult<Value> {
    let bad = || ApiError::bad("Expected a base64 PNG or JPEG screenshot of at most 16,777,216 pixels").param(field);
    let data = image.as_str().ok_or_else(bad)?;
    let data = match data.strip_prefix("data:") {
        Some(rest) => rest.split_once(";base64,").ok_or_else(bad)?.1,
        None => data,
    };
    *left = left.checked_sub(data.len()).ok_or_else(large)?;
    let bytes = crate::b64::decode(data).ok_or_else(bad)?;
    let (encoding, width, height) = dimensions(&bytes).ok_or_else(bad)?;
    if !(1..=16_777_216).contains(&(u64::from(width) * u64::from(height))) {
        return Err(bad());
    }
    // wire.py requires padded standard base64, even for a wrapped or URL-safe input.
    let mut out = json!({"encoding":encoding, "width":width, "height":height});
    out["data"] = Value::String(crate::b64::encode(&bytes));
    Ok(out)
}

fn valid_point(p: &Value) -> bool {
    p.is_null()
        || p.as_array()
            .is_some_and(|xy| xy.len() == 2 && xy.iter().all(|n| n.as_f64().is_some_and(|x| (0.0..=1.0).contains(&x))))
}

fn valid_plan(plan: &Value) -> bool {
    plan.get("coordinate_protocol").is_none_or(|v| v == "normalized_0_1")
        && plan["actions"].as_array().is_some_and(|actions| {
            actions
                .iter()
                .all(|a| a["kind"].is_string() && valid_point(&a["point"]) && valid_point(&a["end_point"]))
        })
}

fn prepare(body: Value) -> ApiResult<Value> {
    let Value::Object(mut b) = body else {
        return Err(ApiError::bad("Expected a SkyCUA request object"));
    };
    // No client-supplied transport settings, model name, observation paths or profile.
    b.retain(|k, _| {
        matches!(
            k.as_str(),
            "task"
                | "domain"
                | "image"
                | "mode"
                | "request_id"
                | "episode_id"
                | "step"
                | "history"
                | "history_frames"
                | "routing"
                | "context"
                | "capabilities"
                | "max_new_tokens"
        )
    });
    b.insert("version".into(), json!(1));
    if b.get("task").and_then(Value::as_str).is_none_or(|s| s.trim().is_empty()) {
        return Err(ApiError::bad("Supply a nonempty task").param("task"));
    }
    if !matches!(
        b.entry("domain").or_insert(json!("desktop")).as_str(),
        Some("desktop" | "browser" | "mobile" | "grounding")
    ) {
        return Err(ApiError::bad("Expected desktop, browser, mobile or grounding").param("domain"));
    }
    if !matches!(
        b.entry("mode").or_insert(json!("skycua_dual")).as_str(),
        Some("skycua_dual" | "skycua_fast" | "native_think" | "native_no_think")
    ) {
        return Err(ApiError::bad("Expected skycua_dual, skycua_fast, native_think or native_no_think").param("mode"));
    }
    if let Some(v) = b.get("max_new_tokens")
        && !matches!(v.as_u64(), Some(1..=16_384))
    {
        return Err(ApiError::bad("Expected 1 to 16384 new tokens").param("max_new_tokens"));
    }
    for k in ["request_id", "episode_id"] {
        if !b.entry(k).or_insert(json!("")).is_string() {
            return Err(ApiError::bad("Expected a string ID").param(k));
        }
    }
    // Match examples/decide.py. The caller alone records previous steps and
    // associates a pre-action screenshot with each of the most recent ones.
    let history = b
        .entry("history")
        .or_insert(json!([]))
        .as_array()
        .filter(|h| {
            h.iter().all(|event| {
                event["step"].is_u64() && matches!(event["accepted_route"].as_str(), Some("fast" | "native")) && valid_plan(&event["plan"])
            })
        })
        .ok_or_else(|| ApiError::bad("Expected prior steps with accepted_route and a normalized plan").param("history"))?
        .len();
    if !b.entry("step").or_insert(json!(history)).is_u64() {
        return Err(ApiError::bad("Expected a nonnegative step").param("step"));
    }
    if let Some(caps) = b.get("capabilities")
        && !caps.as_array().is_some_and(|list| list.iter().all(Value::is_string))
    {
        return Err(ApiError::bad("Expected an array of action names").param("capabilities"));
    }
    for (k, option, default) in [
        ("routing", "verify_before_finish", true),
        ("context", "slow_plan_handoff", true),
        ("context", "preserve_thinking", false),
    ] {
        let options = b
            .entry(k)
            .or_insert(json!({}))
            .as_object_mut()
            .ok_or_else(|| ApiError::bad("Expected an object").param(k))?;
        if !options.entry(option).or_insert(Value::Bool(default)).is_boolean() {
            return Err(ApiError::bad(format!("Expected a boolean for {option}")).param(k));
        }
    }
    let frames = b
        .entry("history_frames")
        .or_insert(json!([]))
        .as_array_mut()
        .filter(|frames| frames.len() <= history.min(9))
        .ok_or_else(|| ApiError::bad("Expected up to nine prior screenshots aligned with history").param("history_frames"))?;
    let mut left = MAX_BODY;
    for f in frames {
        *f = frame(f.take(), "history_frames", &mut left)?;
    }
    let observation = frame(b.remove("image").unwrap_or_default(), "image", &mut left)?;
    b.insert("observation".into(), observation);
    Ok(Value::Object(b))
}

fn result(data: &[u8], request_id: &str) -> ApiResult<Value> {
    let v: Value = serde_json::from_slice(data).map_err(|_| invalid())?;
    if v["version"] != 1
        || v["request_id"] != request_id
        || !matches!(v["status"].as_str(), Some("ok" | "error"))
        || !matches!(v["route"]["accepted"].as_str(), Some("fast" | "native"))
        || !v["timing_ms"].is_object()
        || !valid_plan(&v["plan"])
    {
        return Err(invalid());
    }
    Ok(v)
}

pub(in crate::server) fn act(port: u16, body: Value, cancelled: Ended) -> ApiResult<Value> {
    let end = Instant::now() + Duration::from_secs(300);
    let unavailable = |_| {
        if cancelled() {
            ApiError::new(499, "cancelled")
        } else if Instant::now() >= end {
            ApiError::new(504, "The local SkyCUA service timed out")
        } else {
            ApiError::new(503, "Cannot reach the local SkyCUA service. Check skycua-serve and --skycua-port.")
        }
    };
    let input = prepare(body)?;
    let id = input["request_id"].as_str().unwrap_or_default().to_owned();
    let data = serde_json::to_vec(&input).map_err(|_| invalid())?;
    drop(input);
    if data.len() > MAX_BODY {
        return Err(large());
    }
    if cancelled() {
        return Err(ApiError::new(499, "cancelled"));
    }
    let addr = std::net::SocketAddr::from(([127, 0, 0, 1], port));
    let tcp = TcpStream::connect_timeout(&addr, Duration::from_secs(3)).map_err(unavailable)?;
    tcp.set_write_timeout(Some(Duration::from_secs(30))).map_err(unavailable)?;
    tcp.set_read_timeout(Some(LOOK)).map_err(unavailable)?;
    let stop = cancelled.clone();
    let mut reply = request(
        Wire::Plain(tcp),
        "POST",
        "/v1/cua/act",
        &[
            ("Host", &addr.to_string()),
            ("Content-Type", "application/json"),
            ("Connection", "close"),
        ],
        data,
        Some(Arc::new(move || stop() || Instant::now() >= end)),
    )
    .map_err(unavailable)?;
    match reply.status {
        200 => {}
        400 | 413 | 422 => {
            return Err(ApiError::bad(
                "SkyCUA rejected the input. Check the screenshots, history, mode and settings.",
            ));
        }
        429 | 503 => return Err(ApiError::new(reply.status, "The local SkyCUA service is busy or still loading")),
        status => return Err(ApiError::new(502, format!("Local SkyCUA service returned HTTP {status}"))),
    }
    let mime = reply.content_type.split(';').next().unwrap_or_default().trim();
    if !mime.eq_ignore_ascii_case("application/json") {
        return Err(invalid());
    }
    let bytes = reply.read_all(4 << 20).map_err(|e| {
        if cancelled() || Instant::now() >= end {
            unavailable(e)
        } else {
            invalid()
        }
    })?;
    result(&bytes, &id)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn png() -> String {
        crate::b64::encode(&crate::png::encode_rgb(2, 1, &[255, 0, 0, 0, 0, 255]))
    }

    #[test]
    fn screenshots_and_history_produce_v1_frames() {
        let data = png();
        let image = format!("data:image/png;base64,{data}");
        let plan = json!({"actions":[{"kind":"click","point":[0.0,1.0]}],"coordinate_protocol":"normalized_0_1"});
        let history = json!([{"step":0,"plan":plan,"accepted_route":"fast","feedback":"opened"}]);
        let v = prepare(json!({
            "model":"sky","task":"Open the formatting menu","image":image,
            "history":history,"history_frames":[data],"routing":{"stall_detected":true},
            "context":{"slow_plan_handoff":false},
            "observation":{"path":"ignored"},"skycua_port":1,"extra_headers":{"X-Ignore":"ignored"}
        }))
        .unwrap();
        let expected = json!({"width":2,"height":1,"encoding":"png","data":data});
        assert_eq!(v["observation"], expected);
        assert_eq!(v["history_frames"][0], expected);
        assert_eq!(v["history"], history);
        assert_eq!(v["step"], 1);
        assert_eq!(v["domain"], "desktop");
        assert_eq!(v["mode"], "skycua_dual");
        assert_eq!(v["routing"], json!({"stall_detected":true, "verify_before_finish":true}));
        assert_eq!(v["context"], json!({"slow_plan_handoff":false, "preserve_thinking":false}));
        for k in ["image", "model", "extra_headers", "skycua_port"] {
            assert!(!v.as_object().unwrap().contains_key(k));
        }
    }

    #[test]
    fn jpeg_skips_app_data_and_handles_truncation() {
        // APP segment with an embedded SOF, fill byte, then progressive SOF.
        let header = b"\xff\xd8\xff\xe1\0\x04\xff\xc0\xff\xff\xc2\0\x0b\x08\x03\x00\x04\x00\x01\x01\x11\0";
        for end in 0..header.len() {
            assert_eq!(dimensions(&header[..end]), None);
        }
        assert_eq!(dimensions(header), Some(("jpeg", 1024, 768)));
        assert_eq!(dimensions(b"\xff\xd8\xff\xe0\0\x01"), None);
    }

    #[test]
    fn bad_inputs_are_rejected_before_contacting_the_service() {
        let body = json!({"image":png(),"task":"Read"});
        for (k, v) in [
            ("task", json!(" ")),
            ("domain", json!("unknown")),
            ("mode", json!(false)),
            ("image", json!("https://example.invalid/1.png")),
            ("image", json!({"path":"/screen.png"})),
            (
                "image",
                json!(crate::b64::encode(b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR\xff\xff\xff\xff\xff\xff\xff\xff")),
            ),
            ("max_new_tokens", json!(16_385)),
            ("history_frames", json!([png()])),
            (
                "history",
                json!([{"step":0,"accepted_route":"fast","plan":{"actions":[{"kind":"drag","end_point":[22,31]}]}}]),
            ),
        ] {
            let mut bad = body.clone();
            bad[k] = v;
            let e = prepare(bad).unwrap_err();
            assert_eq!((e.status, e.param), (400, Some(k)));
        }
        assert_eq!(frame(json!(png()), "image", &mut 1).unwrap_err().status, 413);
        assert_eq!(act(1, body, Arc::new(|| true)).unwrap_err().status, 499);
    }

    #[test]
    fn correlate_replies_and_preserve_fallbacks() {
        let mut reply = json!({"version":1,"request_id":"current","status":"ok","route":{"accepted":"fast","fallback":true},
            "failure_kind":"timeout","plan":{"actions":[{"kind":"select","index":0}]},"timing_ms":{"server_total":1.2}});
        let data = serde_json::to_vec(&reply).unwrap();
        assert_eq!(result(&data, "current").unwrap(), reply);
        assert_eq!(result(&data, "stale").unwrap_err().status, 502);
        reply["plan"]["coordinate_protocol"] = json!("pixels");
        assert_eq!(result(&serde_json::to_vec(&reply).unwrap(), "current").unwrap_err().status, 502);
    }
}
