//! Finite clips from Tencent's local Joi C1-Avatar service. Only an operator
//! chooses the port. The service owns its weights and prepared sample cache.

use super::super::ApiResult;
use super::{ApiError, Duration, Ended, Instant, LOOK, TcpStream, Value, Wire, json, request};
use std::io::Read;
use std::num::NonZeroU16;
use std::path::Path;
use std::sync::Arc;

const UPLOAD: usize = 70 << 20;
const VIDEO: usize = 256 << 20;

fn invalid() -> ApiError {
    ApiError::new(502, "Invalid response from the local Joi service")
}

fn unavailable(_: std::io::Error) -> ApiError {
    ApiError::new(
        503,
        "Cannot reach the local Joi service. Check the port and that python run.py serve is running.",
    )
}

struct Service {
    port: u16,
    cancelled: Ended,
}

impl Service {
    fn call(&self, path: &str, body: Option<Vec<u8>>) -> ApiResult<Vec<u8>> {
        if (self.cancelled)() {
            return Err(ApiError::new(499, "cancelled"));
        }
        let addr = std::net::SocketAddr::from(([127, 0, 0, 1], self.port));
        let tcp = TcpStream::connect_timeout(&addr, Duration::from_secs(3)).map_err(unavailable)?;
        tcp.set_write_timeout(Some(Duration::from_secs(30))).map_err(unavailable)?;
        tcp.set_read_timeout(Some(LOOK)).map_err(unavailable)?;
        let end = Instant::now() + Duration::from_secs(1800);
        let stop = self.cancelled.clone();
        let post = body.is_some();
        let mut reply = request(
            Wire::Plain(tcp),
            if post { "POST" } else { "GET" },
            path,
            &[
                ("Host", &addr.to_string()),
                ("Content-Type", "application/json"),
                ("Connection", "close"),
            ],
            body.as_deref().unwrap_or_default(),
            Some(Arc::new(move || stop() || Instant::now() >= end)),
        )
        .map_err(unavailable)?;
        drop(body);
        match reply.status {
            200 => {}
            400 | 413 | 422 => return Err(ApiError::bad("Joi rejected the input. Check the portrait, audio and duration.")),
            429 | 503 => return Err(ApiError::new(503, "The local Joi GPU is busy. Try again when it is free.")),
            status => {
                return Err(ApiError::new(
                    502,
                    format!("Local Joi service returned HTTP {status}. Check its assets and logs."),
                ));
            }
        }
        let mime = reply.content_type.split(';').next().unwrap_or_default().trim();
        if !mime.eq_ignore_ascii_case(if post { "application/json" } else { "video/mp4" }) {
            return Err(invalid());
        }
        reply.read_all(if post { 64 << 10 } else { VIDEO }).map_err(|_| invalid())
    }

    fn post(&self, path: &str, value: impl serde::Serialize) -> ApiResult<Value> {
        let body = serde_json::to_vec(&value).map_err(|_| invalid())?;
        drop(value);
        serde_json::from_slice(&self.call(path, Some(body))?).map_err(|_| invalid())
    }
}

// A result is always /outputs/<request ID>/<single MP4 filename> on the
// same port. Never dereference an arbitrary path or URL from a reply.
fn output_path(path: &str) -> bool {
    let Some((id, file)) = path.strip_prefix("/outputs/").and_then(|p| p.split_once('/')) else {
        return false;
    };
    let safe = |b: u8| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_');
    (1..=64).contains(&id.len())
        && id.bytes().all(safe)
        && (5..=255).contains(&file.len())
        && file.ends_with(".mp4")
        && file.bytes().all(|b| safe(b) || matches!(b, b'.' | b'+'))
}

fn encode(path: &Path, left: &mut usize, field: &'static str) -> ApiResult<String> {
    let mut bytes = Vec::new();
    std::fs::File::open(path)
        .and_then(|f| f.take(*left as u64 + 1).read_to_end(&mut bytes))
        .map_err(|_| ApiError::bad(format!("Unable to read {field}")).param(field))?;
    if bytes.is_empty() || bytes.len() > *left {
        return Err(ApiError::bad("Joi needs nonempty inputs of at most 70 MiB combined").param(field));
    }
    *left -= bytes.len();
    Ok(crate::b64::encode(&bytes))
}

#[derive(serde::Serialize)]
struct Prepare<'a> {
    image: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    audio: Option<String>,
    prompt: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    duration: Option<f64>,
}

pub(in crate::server) fn generate(
    port: u16,
    portrait: &Path,
    speech: Option<&Path>,
    prompt: &str,
    seconds: Option<f64>,
    cancelled: Ended,
    mut progress: impl FnMut(&'static str, Option<usize>),
) -> ApiResult<Vec<u8>> {
    let service = Service { port, cancelled };
    let mut left = UPLOAD;
    progress("preparing", None);
    let prepared = service.post(
        "/v1/prepare",
        Prepare {
            image: encode(portrait, &mut left, "first_frame")?,
            audio: speech.map(|p| encode(p, &mut left, "audio_input")).transpose()?,
            prompt,
            duration: seconds,
        },
    )?;
    let sample = prepared["sample"].as_str().ok_or_else(invalid)?;
    let cache = prepared["cache_dir"].as_str().ok_or_else(invalid)?;
    let valid_sample = sample
        .strip_prefix("sample-")
        .and_then(|s| s.strip_suffix(".pt"))
        .is_some_and(|s| s.len() == 8 && s.bytes().all(|b| b.is_ascii_digit()));
    if !valid_sample || cache.is_empty() || cache.len() > 2048 || cache.chars().any(char::is_control) {
        return Err(invalid());
    }
    let frames = prepared["frames"].as_u64().and_then(|n| usize::try_from(n).ok());
    progress("generating", frames);
    // Use the profile selected on the service host. Never pass caller-supplied
    // sample names, output paths, or options intended for other video models.
    let result = service.post("/v1/generate", json!({"sample":sample, "cache_dir":cache, "cycles":1}))?;
    let path = result["path"].as_str().filter(|s| output_path(s)).ok_or_else(invalid)?;
    progress("receiving", frames);
    let bytes = service.call(path, None)?;
    if bytes.get(4..8) != Some(b"ftyp") {
        return Err(invalid());
    }
    Ok(bytes)
}

/// Request one MP4 from an operator-started Joi C1-Avatar service on
/// 127.0.0.1. Without a speech file the service makes a silent clip.
pub fn generate_joi(
    port: NonZeroU16,
    portrait: &Path,
    speech: Option<&Path>,
    prompt: &str,
    seconds: Option<f64>,
) -> anyhow::Result<Vec<u8>> {
    anyhow::ensure!(
        seconds.is_none_or(|s| speech.is_none() && (0.1..=60.).contains(&s)),
        "Use --seconds between 0.1 and 60 only for a silent clip"
    );
    generate(port.get(), portrait, speech, prompt, seconds, Arc::new(|| false), |_, _| {}).map_err(|e| anyhow::anyhow!("{}", e.message))
}

#[test]
fn only_local_mp4_results() {
    assert!(output_path("/outputs/34cc-e1/v1.2_3+test.mp4"));
    for p in [
        "/outputs/../video.mp4",
        "/outputs/id/a/b.mp4",
        "/outputs/id/%2F.mp4",
        "/outputs/id/file.mp4\r\nX: v.mp4",
        "//host/outputs/id/f.mp4",
        "/outputs/id/log.json",
        "/v1/generate",
    ] {
        assert!(!output_path(p), "{p}");
    }
}
