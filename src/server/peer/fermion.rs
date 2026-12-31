//! Fixed, opt-in loopback transport for Fermion's Neutrino-2 runtime.
//! No URLs, credentials, forwarding headers or redirects from either side.

use super::super::{ApiResult, Sink, error_event};
use super::{ApiError, ApiResponse, Duration, Instant, LOOK, Output, Reply, TcpStream, Value, Wire, activity, json, request};

const MAX_RESPONSE: usize = 16 << 20;
const MAX_EVENT: usize = 1 << 20;

fn invalid() -> ApiError {
    ApiError::new(502, "Invalid response from the local Fermion server")
}

fn unavailable(_: std::io::Error) -> ApiError {
    if activity::cancelled() {
        activity::cancelled_error()
    } else {
        ApiError::new(
            503,
            "Local Fermion server unavailable. Check that fermion serve neutrino-2 is running on the configured port.",
        )
    }
}

fn start(port: u16, body: &Value) -> ApiResult<Reply> {
    let addr = std::net::SocketAddr::from(([127, 0, 0, 1], port));
    let tcp = TcpStream::connect_timeout(&addr, Duration::from_secs(3)).map_err(unavailable)?;
    tcp.set_write_timeout(Some(Duration::from_secs(10))).map_err(unavailable)?;
    tcp.set_read_timeout(Some(LOOK)).map_err(unavailable)?;
    let end = Instant::now() + Duration::from_secs(1800);
    let reply = request(
        Wire::Plain(tcp),
        "POST",
        "/v1/chat/completions",
        &[
            ("Host", &addr.to_string()),
            ("Content-Type", "application/json"),
            ("Connection", "close"),
        ],
        &serde_json::to_vec(body).map_err(|_| invalid())?,
        Some(std::sync::Arc::new(move || activity::cancelled() || Instant::now() >= end)),
    )
    .map_err(unavailable)?;
    match reply.status {
        200 => Ok(reply),
        400 | 413 | 422 => Err(ApiError::bad(
            "The local Fermion server rejected this request. Check the context length and generation settings.",
        )),
        429 => Err(ApiError::new(429, "The local Fermion server is busy")),
        _ => Err(ApiError::new(
            502,
            format!("The local Fermion server returned HTTP {}", reply.status),
        )),
    }
}

// Preserve tool calls, reasoning and usage, including a choices:[] usage chunk.
// The model ID on our side of the connection is the name the client chose.
fn completion(bytes: &[u8], name: &str) -> ApiResult<Value> {
    let mut v: Value = serde_json::from_slice(bytes).map_err(|_| invalid())?;
    if !v["choices"].is_array() {
        return Err(invalid());
    }
    v["model"] = json!(name);
    Ok(v)
}

fn relay(mut reply: Reply, name: &str, sink: Sink) -> ApiResult<()> {
    // Fermion writes OpenAI data-only SSE. A read can end anywhere, even
    // inside a UTF-8 character or between the CR and LF of a single line.
    let mut buf = Vec::new();
    let mut data = Vec::new();
    let mut checked = 0;
    while reply.read(&mut buf).map_err(unavailable)? {
        let mut start = 0;
        while let Some(n) = memchr::memchr(b'\n', &buf[checked..]) {
            let end = checked + n;
            let line = &buf[start..end];
            let line = line.strip_suffix(b"\r").unwrap_or(line);
            checked = end + 1;
            start = checked;
            if let Some(value) = line.strip_prefix(b"data:") {
                if !data.is_empty() {
                    data.push(b'\n');
                }
                data.extend_from_slice(value.trim_ascii());
                if data.len() > MAX_EVENT {
                    return Err(invalid());
                }
            } else if line.is_empty() && !data.is_empty() {
                if data == b"[DONE]" {
                    sink(b"data: [DONE]\n\n");
                    return Ok(());
                }
                let v = completion(&data, name)?;
                if !sink(format!("data: {v}\n\n").as_bytes()) {
                    return Ok(());
                }
                data.clear();
            }
        }
        buf.drain(..start);
        checked = buf.len();
        if checked > MAX_EVENT {
            return Err(invalid());
        }
    }
    // A dropped connection must not look like a finished answer.
    Err(invalid())
}

pub(in crate::server) fn chat(port: u16, name: String, body: &Value) -> ApiResult<Output> {
    let mut reply = start(port, body)?;
    let content = reply.content_type.split(';').next().unwrap_or_default().trim();
    if body["stream"] == true {
        if !content.eq_ignore_ascii_case("text/event-stream") {
            return Err(invalid());
        }
        Ok(Output::Stream {
            content_type: "text/event-stream".into(),
            producer: Box::new(move |sink| {
                if let Err(e) = relay(reply, &name, sink) {
                    sink(error_event(&e, "chat", false).as_bytes());
                }
            }),
        })
    } else {
        if !content.eq_ignore_ascii_case("application/json") {
            return Err(invalid());
        }
        let bytes = reply.read_all(MAX_RESPONSE).map_err(|_| invalid())?;
        let v = completion(&bytes, &name)?;
        Ok(Output::Full(ApiResponse::json(200, &v)))
    }
}
