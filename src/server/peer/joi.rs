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
            body.unwrap_or_default(),
            Some(Arc::new(move || stop() || Instant::now() >= end)),
        )
        .map_err(unavailable)?;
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

// Append directly to the JSON string. The base64 alphabet never needs JSON
// escaping. Keep reads a multiple of three so only the final chunk is padded.
fn append_media(out: &mut Vec<u8>, path: &Path, left: &mut usize, field: &'static str) -> ApiResult<()> {
    let unreadable = |_| ApiError::bad(format!("Unable to read {field}")).param(field);
    let mut file = std::fs::File::open(path).map_err(unreadable)?;
    let len = file.metadata().map_err(unreadable)?.len();
    if len == 0 || len > *left as u64 {
        return Err(ApiError::bad("Joi needs nonempty inputs of at most 70 MiB combined").param(field));
    }
    let mut remaining = len as usize;
    *left -= remaining;
    out.reserve_exact(remaining.div_ceil(3) * 4 + 32);
    let mut buf = [0u8; 48 << 10];
    while remaining > 0 {
        let take = remaining.min(buf.len());
        file.read_exact(&mut buf[..take]).map_err(unreadable)?;
        crate::b64::encode_into(&buf[..take], out);
        remaining -= take;
    }
    Ok(())
}

fn prepare(portrait: &Path, speech: Option<&Path>, prompt: &str, seconds: Option<f64>) -> ApiResult<Vec<u8>> {
    let mut left = UPLOAD;
    let mut body = br#"{"prompt":"#.to_vec();
    serde_json::to_writer(&mut body, prompt).map_err(|_| invalid())?;
    if let Some(duration) = seconds {
        body.extend_from_slice(br#","duration":"#);
        serde_json::to_writer(&mut body, &duration).map_err(|_| invalid())?;
    }
    body.extend_from_slice(br#","image":""#);
    append_media(&mut body, portrait, &mut left, "first_frame")?;
    if let Some(path) = speech {
        body.extend_from_slice(br#"","audio":""#);
        append_media(&mut body, path, &mut left, "audio_input")?;
    }
    body.extend_from_slice(br#""}"#);
    Ok(body)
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
    progress("preparing", None);
    let body = prepare(portrait, speech, prompt, seconds)?;
    let prepared: Value = serde_json::from_slice(&service.call("/v1/prepare", Some(body))?).map_err(|_| invalid())?;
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

#[test]
fn prepare_media_wraps_only_the_final_group() {
    use crate::server::keys::tests::TempDir;
    let dir = TempDir::new("joi-media");
    let image = dir.0.join("p");
    let speech = dir.0.join("s");
    let prompt = "smile \"gently\"\nこんにちは";
    for n in [1, 2, 3, 49151, 49152, 49153, 98306] {
        let bytes: Vec<_> = (0..n).map(|i| (i % 251) as u8).collect();
        std::fs::write(&image, &bytes).unwrap();
        std::fs::write(&speech, [1, 2, 3, 4]).unwrap();
        let expected = crate::b64::encode(&bytes);
        let read = |audio, seconds| serde_json::from_slice::<Value>(&prepare(&image, audio, prompt, seconds).unwrap()).unwrap();
        assert_eq!(read(None, Some(5.0)), json!({"image":expected,"prompt":prompt,"duration":5.0}));
        assert_eq!(
            read(Some(speech.as_path()), None),
            json!({"image":expected,"prompt":prompt,"audio":"AQIDBA=="})
        );
        assert!(append_media(&mut vec![], &image, &mut (n - 1), "first_frame").is_err());
    }
    std::fs::write(&speech, []).unwrap();
    assert!(prepare(&image, Some(&speech), prompt, None).is_err());
}
