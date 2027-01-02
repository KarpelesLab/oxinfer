//! Media in and out: image, audio and video references of requests (`data:` URLs, fetched URLs,
//! uploads), multipart bodies, and the image and audio endpoints.

mod control;
mod loras;
mod sd;
pub(super) use loras::{SdModel, check_registrations, lora_ids, requested_loras, valid_lora_id};
pub(super) use sd::SIZE_KEYS;
mod voice;
mod zonos_small;

use super::files::{Batch as FileBatch, ImageInputs, Inference};
use super::registry::{ImageModel, Kind, Loaded};
use super::{Api, ApiError, ApiRequest, ApiResponse, ApiResult, Output, Sink, now};
use crate::engine::Flow;
use crate::hunyuan_world::Mode as WorldMode;
use crate::video::RgbImage;
use serde_json::{Value, json};
use std::borrow::Cow;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

// ---- media references -------------------------------------------------------------------------

/// Files written for one request, removed when it is done.
#[derive(Default)]
pub(super) struct TempFiles(Vec<PathBuf>);

impl Drop for TempFiles {
    fn drop(&mut self) {
        for p in &self.0 {
            let _ = std::fs::remove_file(p);
        }
    }
}

impl TempFiles {
    /// Writes `bytes` to a new temporary file with extension `ext`.
    pub fn write(&mut self, bytes: &[u8], ext: &str) -> ApiResult<PathBuf> {
        static N: AtomicU64 = AtomicU64::new(0);
        let n = N.fetch_add(1, Ordering::Relaxed);
        let p = crate::testdir::runtime(&format!("{n}.{ext}")).map_err(|e| ApiError::new(500, format!("temporary directory: {e}")))?;
        std::fs::write(&p, bytes).map_err(|e| ApiError::new(500, format!("write {}: {e}", p.display())))?;
        self.0.push(p.clone());
        Ok(p)
    }
}

/// The file extension for the content of `bytes` (magic numbers), else from a MIME type or a
/// file name.
pub(super) fn extension(bytes: &[u8], mime: Option<&str>, name: Option<&str>) -> String {
    let b = bytes;
    let sniffed = if b.starts_with(b"\x89PNG") {
        Some("png")
    } else if b.starts_with(&[0xff, 0xd8, 0xff]) {
        Some("jpg")
    } else if b.starts_with(b"GIF8") {
        Some("gif")
    } else if b.starts_with(b"BM") {
        Some("bmp")
    } else if b.len() >= 12 && &b[..4] == b"RIFF" {
        match &b[8..12] {
            b"WAVE" => Some("wav"),
            b"WEBP" => Some("webp"),
            b"AVI " => Some("avi"),
            _ => None,
        }
    } else if b.starts_with(b"fLaC") {
        Some("flac")
    } else if b.starts_with(b"OggS") {
        Some("ogg")
    } else if b.starts_with(b"ID3") || (b.len() > 1 && b[0] == 0xff && b[1] & 0xe0 == 0xe0) {
        Some("mp3")
    } else if b.len() >= 8 && &b[4..8] == b"ftyp" {
        Some(if &b[8..b.len().min(12)] == b"M4A " { "m4a" } else { "mp4" })
    } else if b.starts_with(&[0x1a, 0x45, 0xdf, 0xa3]) {
        Some("mkv")
    } else {
        None
    };
    if let Some(s) = sniffed {
        return s.into();
    }
    let from_mime = mime.and_then(|m| {
        Some(match m.split(';').next()?.trim() {
            "image/png" => "png",
            "image/jpeg" | "image/jpg" => "jpg",
            "image/webp" => "webp",
            "image/gif" => "gif",
            "audio/wav" | "audio/x-wav" | "audio/wave" => "wav",
            "audio/mpeg" | "audio/mp3" => "mp3",
            "audio/flac" => "flac",
            "audio/ogg" | "audio/opus" => "ogg",
            "audio/aac" => "aac",
            "audio/mp4" | "audio/m4a" | "audio/x-m4a" => "m4a",
            "video/mp4" => "mp4",
            "video/webm" => "webm",
            "video/quicktime" => "mov",
            "video/x-matroska" => "mkv",
            "video/x-msvideo" => "avi",
            _ => return None,
        })
    });
    if let Some(s) = from_mime {
        return s.into();
    }
    name.and_then(|n| Path::new(n.split(['?', '#']).next().unwrap_or(n)).extension())
        .map(|e| e.to_string_lossy().to_ascii_lowercase())
        .filter(|e| e.len() <= 5 && e.chars().all(|c| c.is_ascii_alphanumeric()))
        .unwrap_or_else(|| "bin".into())
}

/// The bytes of a media reference: a `data:` URL, an `http(s)://` URL (when
/// [`super::ServerOptions::remote_media`]) or a local path / `file://` URL (when
/// [`super::ServerOptions::local_media`]; returned as a path). Also the MIME type when known.
pub(super) enum Fetched {
    Bytes(Vec<u8>, Option<String>),
    Path(PathBuf),
}

pub(super) fn fetch(api: &Api, url: &str) -> ApiResult<Fetched> {
    if let Some(d) = url.strip_prefix("data:") {
        let (meta, b64) = d
            .split_once(',')
            .ok_or_else(|| ApiError::bad("malformed data: URL (expected data:MIME;base64,DATA)"))?;
        let Some(mime) = meta.strip_suffix(";base64") else {
            return Err(ApiError::bad("only base64 data: URLs are supported"));
        };
        let bytes = crate::b64::decode(b64).ok_or_else(|| ApiError::bad("bad base64 in a data: URL"))?;
        return Ok(Fetched::Bytes(bytes, (!mime.is_empty()).then(|| mime.to_string())));
    }
    if url.starts_with("http://") || url.starts_with("https://") {
        if !api.opts.remote_media {
            return Err(ApiError::bad(
                "this server does not fetch media URLs; send the media as a data: URL",
            ));
        }
        #[cfg(feature = "hf")]
        {
            let bytes = crate::hf::http_get(url).map_err(|e| ApiError::bad(format!("fetch {url}: {e:#}")))?;
            return Ok(Fetched::Bytes(bytes, None));
        }
        #[cfg(not(feature = "hf"))]
        return Err(ApiError::bad(
            "built without the `hf` feature: media URLs cannot be fetched; use a data: URL",
        ));
    }
    if api.opts.local_media {
        let p = PathBuf::from(url.strip_prefix("file://").unwrap_or(url));
        if p.is_file() {
            return Ok(Fetched::Path(p));
        }
        return Err(ApiError::bad(format!("no such file: {}", p.display())));
    }
    Err(ApiError::bad(format!(
        "unsupported media reference {:?}: expected a data: or http(s):// URL",
        url.chars().take(64).collect::<String>()
    )))
}

/// A media reference as a local file (written to `temp` unless it is one already).
pub(super) fn to_file(api: &Api, url: &str, temp: &mut TempFiles) -> ApiResult<PathBuf> {
    match fetch(api, url)? {
        Fetched::Path(p) => Ok(p),
        Fetched::Bytes(b, mime) => {
            let ext = extension(&b, mime.as_deref(), Some(url).filter(|u| !u.starts_with("data:")));
            temp.write(&b, &ext)
        }
    }
}

/// Decodes encoded images (PNG, JPEG, WebP, GIF, BMP; the `media` feature).
fn decode_images(encoded: &[impl AsRef<[u8]>]) -> ApiResult<Vec<RgbImage>> {
    crate::mm::decode_image_bytes(encoded).map_err(|e| ApiError::bad(format!("decode image: {e:#}")))
}

// ---- multipart/form-data ----------------------------------------------------------------------

/// One field of a `multipart/form-data` body.
#[derive(Debug, PartialEq)]
pub(super) struct Part<'a> {
    pub name: String,
    pub filename: Option<String>,
    pub content_type: Option<String>,
    pub data: Cow<'a, [u8]>,
}

impl Part<'_> {
    pub fn text(&self) -> String {
        String::from_utf8_lossy(&self.data).trim().to_string()
    }
}

/// Parses a `multipart/form-data` body. The request outlives the fields.
/// Borrow even large media parts for both model routing and inference.
pub(super) fn multipart<'a>(content_type: Option<&str>, body: &'a [u8]) -> ApiResult<Vec<Part<'a>>> {
    use memchr::memmem;
    let ct = content_type.unwrap_or_default();
    if !ct.starts_with("multipart/form-data") {
        return Err(ApiError::new(415, "this endpoint takes a multipart/form-data body"));
    }
    let boundary = ct
        .split(';')
        .filter_map(|p| p.trim().strip_prefix("boundary="))
        .next()
        .map(|b| b.trim_matches('"'))
        .filter(|b| !b.is_empty())
        .ok_or_else(|| ApiError::bad("multipart body without a boundary"))?;
    let delim = format!("--{boundary}").into_bytes();
    let next_delim = [b"\r\n".as_slice(), &delim].concat();
    let bad = || ApiError::bad("malformed multipart body");
    let mut pos = memmem::find(body, &delim).ok_or_else(bad)?;
    let next = memmem::Finder::new(&next_delim);
    let mut parts = Vec::new();
    loop {
        let after = pos + delim.len();
        if body[after..].starts_with(b"--") {
            break;
        }
        let start = after + if body[after..].starts_with(b"\r\n") { 2 } else { 0 };
        // A boundary prefix inside binary data is not a delimiter.
        let end = next
            .find_iter(&body[start..])
            .map(|i| i + start)
            .find(|&i| {
                let tail = &body[i + next_delim.len()..];
                tail.starts_with(b"\r\n") || tail.starts_with(b"--")
            })
            .ok_or_else(bad)?;
        let part = &body[start..end];
        let h_end = memmem::find(part, b"\r\n\r\n").ok_or_else(bad)?;
        let headers = String::from_utf8_lossy(&part[..h_end]);
        let (mut name, mut filename, mut content_type) = (None, None, None);
        for line in headers.split("\r\n") {
            let Some((k, v)) = line.split_once(':') else { continue };
            match k.trim().to_ascii_lowercase().as_str() {
                "content-disposition" => {
                    for p in v.split(';').map(str::trim) {
                        if let Some(n) = p.strip_prefix("name=") {
                            name = Some(n.trim_matches('"').to_string());
                        } else if let Some(f) = p.strip_prefix("filename=") {
                            filename = Some(f.trim_matches('"').to_string());
                        }
                    }
                }
                "content-type" => content_type = Some(v.trim().to_string()),
                _ => {}
            }
        }
        parts.push(Part {
            name: name.ok_or_else(bad)?,
            filename,
            content_type,
            data: Cow::Borrowed(&part[h_end + 4..]),
        });
        pos = end + 2;
    }
    Ok(parts)
}

/// The form fields (all parts without a file name, and every part as text) by name.
fn field<'a, 'b>(parts: &'a [Part<'b>], name: &str) -> Option<&'a Part<'b>> {
    parts.iter().find(|p| p.name == name)
}

// ---- images -----------------------------------------------------------------------------------

/// An image generation or edit request.
#[derive(Default)]
struct ImageJob {
    model: String,
    prompt: String,
    prompt_missing: bool,
    negative: Option<String>,
    n: usize,
    /// Qwen-Image-Layered decomposes one image into a joint set of layers.
    layers: Option<usize>,
    resolution: Option<usize>,
    size: Option<(usize, usize)>,
    seed: Option<u64>,
    steps: Option<usize>,
    guidance: Option<f32>,
    true_cfg: Option<f32>,
    strength: Option<f32>,
    as_url: bool,
    /// Qwen-Image-2.1 output. None keeps transparency when the model
    /// draws a transparent region, as on the command line.
    transparent: Option<bool>,
    /// Server-sent events with the progress and the images (`stream: true`).
    stream: bool,
    images: Vec<RgbImage>,
    mask: Option<RgbImage>,
    control: control::Controls,
    loras: Vec<loras::Selection>,
    /// Pipeline-specific settings by name (MOSS-Image: `sampler`, `scheduler`,
    /// `uncond_skip_layers`, ...; see `crate::moss_image::Params::KEYS`).
    extra: Vec<(String, Value)>,
}

impl ImageJob {
    /// From the fields of a JSON body or a form (`get` returns a field as JSON).
    fn parse(get: &dyn Fn(&str) -> Option<Value>) -> ApiResult<Self> {
        let s = |k: &str| get(k).and_then(|v| v.as_str().map(str::to_string));
        let num = |k: &'static str| -> ApiResult<Option<f64>> {
            match get(k) {
                None | Some(Value::Null) => Ok(None),
                Some(Value::Number(n)) => Ok(n.as_f64()),
                Some(Value::String(t)) => t
                    .trim()
                    .parse()
                    .map(Some)
                    .map_err(|_| ApiError::bad(format!("{k} must be a number")).param(k)),
                Some(_) => Err(ApiError::bad(format!("{k} must be a number")).param(k)),
            }
        };
        let model = s("model").ok_or_else(|| ApiError::bad("model is required").param("model"))?;
        // Only Layered can omit a prompt. Check that after model selection.
        let prompt = match get("prompt") {
            None | Some(Value::Null) => None,
            Some(Value::String(t)) => Some(t),
            _ => return Err(ApiError::bad("prompt must be a string").param("prompt")),
        };
        let integer = |key: &'static str| -> ApiResult<Option<usize>> {
            let Some(n) = num(key)? else { return Ok(None) };
            if n < 0.0 || n.fract() != 0.0 || n >= usize::MAX as f64 {
                return Err(ApiError::bad(format!("{key} must be a nonnegative integer")).param(key));
            }
            Ok(Some(n as usize))
        };
        if get("lora").is_some() {
            return Err(ApiError::bad("lora is a model setting. Select registered adapters with loras.").param("lora"));
        }
        if get("world_mode").is_some_and(|v| !v.is_null()) {
            return Err(ApiError::bad("world_mode is a model setting. Choose the configured panorama model by id.").param("world_mode"));
        }
        let n = num("n")?.unwrap_or(1.0);
        if !(1.0..=10.0).contains(&n) || n.fract() != 0.0 {
            return Err(ApiError::bad("n must be an integer between 1 and 10").param("n"));
        }
        let size = match s("size").as_deref() {
            None | Some("auto") | Some("") => None,
            Some(sz) => {
                let (w, h) = sz
                    .split_once(['x', 'X'])
                    .and_then(|(w, h)| Some((w.trim().parse().ok()?, h.trim().parse().ok()?)))
                    .ok_or_else(|| ApiError::bad(format!("size {sz:?}: expected WIDTHxHEIGHT")).param("size"))?;
                if !(64..=4096).contains(&w) || !(64..=4096).contains(&h) {
                    return Err(ApiError::bad("size: each side must be between 64 and 4096").param("size"));
                }
                Some((w, h))
            }
        };
        let as_url = match s("response_format").as_deref() {
            None | Some("b64_json") => false,
            Some("url") => true,
            Some(f) => return Err(ApiError::bad(format!("response_format {f:?}: expected b64_json or url")).param("response_format")),
        };
        if let Some(f) = s("output_format")
            && f != "png"
        {
            return Err(ApiError::bad("output_format: only png is supported").param("output_format"));
        }
        let stream = match get("stream") {
            None | Some(Value::Null) => false,
            Some(Value::Bool(b)) => b,
            Some(Value::String(t)) => match t.trim() {
                "true" | "1" => true,
                "false" | "0" | "" => false,
                _ => return Err(ApiError::bad("stream must be a boolean").param("stream")),
            },
            Some(_) => return Err(ApiError::bad("stream must be a boolean").param("stream")),
        };
        // Previews of the steps are not made (decoding the latents at every step costs a VAE
        // pass): partial images are accepted and none is sent.
        if let Some(k) = num("partial_images")?
            && !(0.0..=3.0).contains(&k)
        {
            return Err(ApiError::bad("partial_images must be between 0 and 3").param("partial_images"));
        }
        let seed = parse_seed(get("seed").as_ref())?;
        Ok(Self {
            model,
            prompt_missing: prompt.is_none(),
            loras: loras::parse(get("loras"))?,
            prompt: prompt.unwrap_or_default(),
            layers: integer("layers")?,
            resolution: integer("resolution")?,
            negative: s("negative_prompt").or_else(|| s("negative")),
            n: n as usize,
            size,
            seed,
            steps: integer("steps")?.or(integer("num_inference_steps")?),
            guidance: num("guidance")?.or(num("guidance_scale")?).map(|v| v as f32),
            true_cfg: num("true_cfg_scale")?.or(num("true_cfg")?).map(|v| v as f32),
            strength: num("strength")?.map(|v| v as f32),
            as_url,
            transparent: match s("background").as_deref() {
                None | Some("auto") => None,
                Some("transparent") => Some(true),
                Some("opaque") => Some(false),
                Some(_) => return Err(ApiError::bad("background must be auto, transparent or opaque").param("background")),
            },
            extra: EXTRA_KEYS
                .iter()
                .chain(SIZE_KEYS)
                .filter_map(|k| get(k).filter(|v| !v.is_null()).map(|v| (k.to_string(), v)))
                .collect(),
            stream,
            ..Self::default()
        })
    }

    /// One joint denoising run. The caption and aspect ratio apply to all layers.
    fn layered_options(&self) -> ApiResult<crate::qwen_image::Params> {
        let [image] = self.images.as_slice() else {
            return Err(ApiError::bad("Qwen-Image-Layered needs one image at /v1/images/edits").param("image"));
        };
        if self.n != 1 {
            return Err(ApiError::bad("Qwen-Image-Layered requires n=1. Use layers to choose the output count.").param("n"));
        }
        if self.mask.is_some() {
            return Err(ApiError::bad("layer decomposition does not take a mask").param("mask"));
        }
        if self.strength.is_some() {
            return Err(ApiError::bad("layer decomposition does not take strength").param("strength"));
        }
        if self.transparent == Some(false) {
            return Err(ApiError::bad("layer decomposition always returns transparent PNGs").param("background"));
        }
        if self.size.is_some() {
            return Err(ApiError::bad("layer decomposition uses resolution and the input aspect ratio").param("size"));
        }
        let layers = self.layers.unwrap_or(4);
        if !(1..=8).contains(&layers) {
            return Err(ApiError::bad("layers must be between 1 and 8").param("layers"));
        }
        let mut p = crate::qwen_image::Params::layered(&self.prompt, layers);
        p.resolution = self.resolution.unwrap_or(p.resolution);
        if !matches!(p.resolution, 640 | 1024) {
            return Err(ApiError::bad("resolution must be 640 or 1024").param("resolution"));
        }
        // Rounding a very narrow side to zero would produce an empty latent grid.
        let (w, h) =
            crate::qwen_image::calculate_dimensions((p.resolution * p.resolution) as f64, image.width as f64 / image.height as f64);
        if !(32..=4096).contains(&w) || !(32..=4096).contains(&h) {
            return Err(ApiError::bad("the input aspect ratio would produce a layer side outside 32 to 4096 pixels").param("image"));
        }
        p.steps = self.steps.unwrap_or(p.steps);
        if !(1..=200).contains(&p.steps) {
            return Err(ApiError::bad("layer decomposition needs between 1 and 200 steps").param("steps"));
        }
        p.true_cfg = self.true_cfg.or(self.guidance).unwrap_or(p.true_cfg);
        if !p.true_cfg.is_finite() {
            return Err(ApiError::bad("layer decomposition guidance must be finite").param("guidance"));
        }
        p.negative = self.negative.clone().or(p.negative);
        Ok(p)
    }

    /// Check the inputs before loading a FLUX base. A mask means the input is
    /// already projected and supplies the default output size, as in the CLI.
    fn panorama_options(&self, mode: WorldMode) -> ApiResult<crate::flux::Options> {
        let image = self.images.first();
        match mode {
            WorldMode::Text if image.is_some() || self.mask.is_some() => {
                return Err(ApiError::bad("PanoDiT-Text takes only a prompt").param("image"));
            }
            WorldMode::Text if self.prompt.trim().is_empty() => {
                return Err(ApiError::bad("PanoDiT-Text needs a nonempty prompt").param("prompt"));
            }
            WorldMode::Text => {}
            _ if self.images.len() != 1 => {
                return Err(ApiError::bad("HunyuanWorld needs exactly one image at /v1/images/edits").param("image"));
            }
            WorldMode::Scene | WorldMode::Sky if self.mask.is_none() => {
                return Err(ApiError::bad("PanoInpaint needs a panorama and a white-to-repaint mask").param("mask"));
            }
            _ => {}
        }
        let mut o = mode.options();
        if let (Some(im), Some(mask)) = (image, &self.mask) {
            if im.height.checked_mul(2) != Some(im.width) {
                return Err(ApiError::bad("expected a 2:1 panorama with a mask").param("image"));
            }
            if (im.width, im.height) != (mask.width, mask.height) {
                return Err(ApiError::bad("mask dimensions must match the panorama").param("mask"));
            }
            o.width = Some(im.width);
            o.height = Some(im.height);
        }
        if let Some((w, h)) = self.size {
            o.width = Some(w);
            o.height = Some(h);
        }
        if let (Some(w), Some(h)) = (o.width, o.height)
            && (!(64..=2048).contains(&h) || !h.is_multiple_of(16) || h * 2 != w)
        {
            return Err(ApiError::bad("HunyuanWorld needs a 2:1 size, height 64 to 2048 and divisible by 16").param("size"));
        }
        if self.strength.is_some_and(|s| s != 1.) {
            return Err(ApiError::bad("HunyuanWorld requires full strength (1)").param("strength"));
        }
        if self.steps == Some(0) {
            return Err(ApiError::bad("HunyuanWorld needs at least one step").param("steps"));
        }
        if self.guidance.is_some_and(|g| !g.is_finite()) || self.true_cfg.is_some_and(|g| !g.is_finite()) {
            return Err(ApiError::bad("guidance and true_cfg_scale must be finite"));
        }
        o.seed = self.seed.unwrap_or(o.seed);
        o.steps = self.steps.or(o.steps);
        o.guidance = self.guidance.or(o.guidance);
        o.true_cfg_scale = self.true_cfg.unwrap_or(o.true_cfg_scale);
        o.negative_prompt = self.negative.clone().filter(|s| !s.is_empty());
        Ok(o)
    }
}

/// Request fields beyond the OpenAI API that some pipelines read (MOSS-Image).
const EXTRA_KEYS: &[&str] = &[
    "uncond_skip_layers",
    "slg_layers",
    "slg_scale",
    "slg_start",
    "slg_stop",
    "shift",
    "schedule",
    "scheduler",
    "sampler",
    "trigger",
    "noise",
    // Nemotron-Labs-Image.
    "temperature",
    "top_p",
    "top_k",
    "structure",
    "system_prompt",
    "max_tokens",
    "image_guidance",
    "source_layout",
    "source_prompt",
    // Kandinsky ImageSR.
    "scale",
    "upscale_factor",
    "creativity",
    "one_step_t",
    "overlap",
    // Stable Diffusion: how the prompts are read (plain, compel, compel-truncate).
    "prompt_syntax",
];

/// The keys of [`EXTRA_KEYS`] that Kandinsky ImageSR reads.
const SR_KEYS: &[&str] = &["scale", "upscale_factor", "creativity", "one_step_t", "overlap"];

/// The keys of [`EXTRA_KEYS`] that Nemotron-Labs-Image reads (the others are MOSS-Image's).
const NEMO_KEYS: &[&str] = &[
    "temperature",
    "top_p",
    "top_k",
    "structure",
    "system_prompt",
    "max_tokens",
    "image_guidance",
    "source_layout",
    "source_prompt",
];

/// A JSON value as a `key=value` setting (arrays comma-joined).
fn setting(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Array(a) => a.iter().map(setting).collect::<Vec<_>>().join(","),
        other => other.to_string(),
    }
}

/// `POST /v1/images/generations`.
pub(super) fn image_generations(api: &Arc<Api>, body: &Value, inference: &mut Inference<'_>) -> ApiResult<Output> {
    let mut job = ImageJob::parse(&|k| body.get(k).cloned())?;
    job.control = control::Controls::json(body, &inference.images)?;
    if !job.control.images.is_empty() {
        if !body["image"].is_null() || !body["images"].is_null() {
            return Err(ApiError::bad("send starting images to /v1/images/edits").param("image"));
        }
        if !body["mask"].is_null() {
            job.mask = Some(input_image(&body["mask"], "mask", &inference.images)?);
        }
    }
    if let Some(key) = ["image", "images", "mask"].into_iter().find(|k| !body[*k].is_null())
        && api.models.check_image(&job.model)?.is_some()
    {
        return Err(ApiError::bad("send panorama images and masks to /v1/images/edits").param(key));
    }
    run_images(api, job, "image_generation", &mut inference.files)
}

/// A JSON image edit carries the same bytes as a file part. Accept a
/// generation result, inline OpenAI image, or already-authorized file.
/// Never interpret these fields as filenames or fetch remote URLs.
fn input_image(value: &Value, key: &'static str, inputs: &ImageInputs) -> ApiResult<RgbImage> {
    let invalid = || ApiError::bad(format!("{key} requires inline base64 or a base64 data URL")).param(key);
    let data = if let Some(s) = value.as_str() {
        s
    } else {
        let mut refs = ["image_url", "b64_json", "url"].into_iter().filter_map(|k| value.get(k));
        let v = refs.next().ok_or_else(invalid)?;
        if refs.next().is_some() || !value["file_id"].is_null() {
            return Err(invalid());
        }
        v.as_str().ok_or_else(invalid)?
    };
    let bytes = if let Some(file) = inputs.bytes(data) {
        Cow::Borrowed(file)
    } else {
        let encoded = match data.strip_prefix("data:") {
            Some(rest) => rest.split_once(";base64,").ok_or_else(invalid)?.1,
            None => data,
        };
        Cow::Owned(crate::b64::decode(encoded).filter(|b| !b.is_empty()).ok_or_else(invalid)?)
    };
    Ok(decode_images(&[bytes]).map_err(|e| e.param(key))?.pop().unwrap())
}

fn json_edit(body: &Value, inputs: &ImageInputs) -> ApiResult<ImageJob> {
    let mut job = ImageJob::parse(&|k| body.get(k).cloned())?;
    job.control = control::Controls::json(body, inputs)?;
    let (key, input) = match (body["image"].is_null(), body["images"].is_null()) {
        (false, true) => ("image", &body["image"]),
        (true, false) => ("images", &body["images"]),
        (true, true) => return Err(ApiError::bad("image is required").param("image")),
        (false, false) => return Err(ApiError::bad("supply either image or images").param("image")),
    };
    let images = input.as_array().map(Vec::as_slice).unwrap_or_else(|| std::slice::from_ref(input));
    if images.is_empty() {
        return Err(ApiError::bad("expected at least one image").param(key));
    }
    job.images = images.iter().map(|v| input_image(v, key, inputs)).collect::<ApiResult<_>>()?;
    if !body["mask"].is_null() {
        job.mask = Some(input_image(&body["mask"], "mask", inputs)?);
    }
    Ok(job)
}

/// `POST /v1/images/edits` (JSON or multipart, with an optional mask).
pub(super) fn image_edits(api: &Arc<Api>, inference: &mut Inference<'_>) -> ApiResult<Output> {
    let req = inference.req;
    if req.content_type.as_deref().is_none_or(|ct| ct.starts_with("application/json")) {
        return run_images(
            api,
            json_edit(&super::json_body(req)?, &inference.images)?,
            "image_edit",
            &mut inference.files,
        );
    }
    let parts = multipart(req.content_type.as_deref(), &req.body)?;
    let get = |k: &str| field(&parts, k).map(|p| Value::String(p.text()));
    let loras = loras::form(&parts)?;
    let mut job = ImageJob::parse(&|key| if key == "loras" { loras.clone() } else { get(key) })?;
    let images: Vec<&[u8]> = parts
        .iter()
        .filter(|p| p.name == "image" || p.name == "image[]" || p.name == "images[]" || p.name == "images")
        .map(|p| p.data.as_ref())
        .collect();
    if images.is_empty() {
        return Err(ApiError::bad("image is required").param("image"));
    }
    job.images = decode_images(&images)?;
    let controls = parts
        .iter()
        .filter(|p| matches!(p.name.as_str(), "control_image" | "control_image[]"))
        .map(|p| p.data.as_ref())
        .collect::<Vec<_>>();
    let controls = if controls.is_empty() {
        Vec::new()
    } else {
        decode_images(&controls).map_err(|e| e.param("control_image"))?
    };
    job.control = control::Controls::parse(controls, &get)?;
    let mut masks = parts.iter().filter(|p| p.name == "mask");
    if let Some(m) = masks.next() {
        if masks.next().is_some() {
            return Err(ApiError::bad("edits take a single mask").param("mask"));
        }
        job.mask = decode_images(&[m.data.as_ref()])?.pop();
    }
    run_images(api, job, "image_edit", &mut inference.files)
}

/// Move the PNG into the gateway's file store or encode it for an inline
/// response. Release each pixel buffer as soon as the PNG is ready.
fn image_json(job: &ImageJob, (w, h, rgb): &mut (usize, usize, Vec<u8>), files: Option<&mut FileBatch>) -> ApiResult<Value> {
    let png = if rgb.len() == *w * *h * 4 {
        crate::png::encode_rgba(*w, *h, rgb)
    } else {
        crate::png::encode_rgb(*w, *h, rgb)
    };
    *rgb = Vec::new();
    if let Some(files) = files {
        return files.png(png);
    }
    let mut item = json!({});
    if job.as_url {
        let prefix = b"data:image/png;base64,";
        let mut url = Vec::with_capacity(prefix.len() + png.len().div_ceil(3) * 4);
        url.extend_from_slice(prefix);
        crate::b64::encode_into(&png, &mut url);
        item["url"] = Value::String(String::from_utf8(url).expect("base64 is ASCII"));
    } else {
        item["b64_json"] = Value::String(crate::b64::encode(&png));
    }
    Ok(item)
}

/// Values from the machine that actually ran the batch. Both transports
/// report the same timing, up to completion of the images before PNG encoding.
struct ImageBatch {
    sd: Option<sd::Settings>,
    images: Vec<(usize, usize, Vec<u8>)>,
    seed: Option<u64>,
    shared_seed: bool,
    layered: bool,
    caption: Option<String>,
    steps: Vec<usize>,
    step_unit: &'static str,
    node: String,
    node_id: String,
    elapsed_seconds: f64,
    generation_seconds: f64,
}

impl ImageBatch {
    fn generate(
        api: &Api,
        m: &mut ImageModel,
        job: &ImageJob,
        started: std::time::Instant,
        on_step: &mut dyn FnMut(usize, usize, usize) -> bool,
    ) -> ApiResult<Self> {
        job.validate_pipeline(m)?;
        let seed = match m {
            ImageModel::KandinskySr(_) => None,
            ImageModel::HunyuanWorld(_, mode) => Some(job.seed.unwrap_or_else(|| mode.options().seed)),
            _ => Some(job.seed.unwrap_or_else(random_seed)),
        };
        let step_unit = match m {
            ImageModel::KandinskySr(_) => "tiles",
            ImageModel::NemotronImage(_) => "tokens",
            ImageModel::Janus(j) if j.variant == crate::janus::Variant::Pro => "tokens",
            _ => "denoising",
        };
        // Janus batches and Qwen layers use one RNG and report joint progress.
        let layered = matches!(m, ImageModel::QwenImage(pipe) if pipe.kind == crate::qwen_image::Kind::Layered);
        let shared_seed = layered || matches!(m, ImageModel::Janus(_));
        let mut steps = vec![0; job.n];
        // The public member name and ID, as in /v1/cluster/models for a user
        // key. No peer address, model source or private server options.
        let node_id = api.cluster.node_id();
        let node = super::web::hostname().unwrap_or_else(|| node_id.chars().take(8).collect());
        let t0 = std::time::Instant::now();
        let sd = sd::Settings::resolve(job, m, seed.unwrap_or_default())?;
        let images = generate_images(m, job, sd.as_ref(), seed.unwrap_or_default(), &mut |i, step, total| {
            // One callback per completed step. Nemotron's free-form progress
            // saturates at the estimated grid size even if more tokens follow.
            steps[i] += 1;
            on_step(i, step, total)
        })?;
        let generation_seconds = t0.elapsed().as_secs_f64();
        let elapsed_seconds = started.elapsed().as_secs_f64();
        if shared_seed {
            steps = vec![steps[0]; images.len()];
        }
        // A caption belongs only to the request that generated it.
        let caption = match m {
            ImageModel::QwenImage(pipe) if layered && job.prompt.trim().is_empty() => pipe.caption.take(),
            _ => None,
        };
        Ok(Self {
            images,
            sd,
            seed,
            shared_seed,
            layered,
            caption,
            steps,
            step_unit,
            node,
            node_id,
            elapsed_seconds,
            generation_seconds,
        })
    }

    fn item(&mut self, job: &ImageJob, i: usize, files: Option<&mut FileBatch>) -> ApiResult<Value> {
        let mut item = image_json(job, &mut self.images[i], files)?;
        let image = &self.images[i];
        let seed = self
            .seed
            .map(|base| if self.shared_seed { base } else { base.wrapping_add(i as u64) });
        item["model"] = json!(job.model);
        if !job.loras.is_empty() {
            item["loras"] = json!(job.loras);
        }
        item["image_index"] = json!(i);
        item["n"] = json!(self.images.len());
        item["seed"] = json!(seed);
        // A JS client can copy even u64::MAX back verbatim.
        item["seed_str"] = json!(seed.map(|s| s.to_string()));
        if self.shared_seed {
            item["batch_seed"] = json!(true);
        }
        if self.layered {
            item["layers"] = json!(self.images.len());
            item["layer_index"] = json!(i);
            item["layer_order"] = json!("back_to_front");
            item["resolution"] = json!(job.resolution.unwrap_or(640));
            item["background"] = json!("transparent");
            if let Some(caption) = &self.caption {
                item["caption"] = json!(caption);
            }
        }
        item["steps"] = json!(self.steps[i]);
        item["step_unit"] = json!(self.step_unit);
        if let Some(requested) = job.steps {
            // An image-to-image scheduler can skip part of the schedule.
            item["requested_steps"] = json!(requested);
        }
        if let Some(sd) = &self.sd {
            sd.annotate(&mut item);
        }
        item["size"] = json!(format!("{}x{}", image.0, image.1));
        item["node"] = json!(self.node);
        item["node_id"] = json!(self.node_id);
        item["elapsed_seconds"] = json!(self.elapsed_seconds);
        item["generation_seconds"] = json!(self.generation_seconds);
        Ok(item)
    }

    fn response(mut self, job: &ImageJob, mut files: Option<&mut FileBatch>) -> ApiResult<Output> {
        let mut body = json!({ "created": now(), "output_format": "png" });
        body["data"] = Value::Array(
            (0..self.images.len())
                .map(|i| self.item(job, i, files.as_deref_mut()))
                .collect::<ApiResult<_>>()?,
        );
        Ok(Output::Full(ApiResponse::json(200, &body)))
    }
}

/// Runs an image request: one JSON response, or with `stream` server-sent events
/// ([`stream_images`]). `event` is OpenAI's event prefix (`image_generation`, `image_edit`).
fn run_images(api: &Arc<Api>, job: ImageJob, event: &'static str, files: &mut Option<FileBatch>) -> ApiResult<Output> {
    let panorama = api.models.check_image(&job.model)?;
    job.check_loras(api)?;
    if !job.control.images.is_empty()
        && let Some(caps) = api.models.image_capabilities(&job.model)
    {
        use crate::advisor::Cap::Control;
        // A FLUX control LoRA can widen the transformer at load. Until then
        // its channel count is unknown. Validate again with the actual model.
        if caps.contains(&Control) {
            job.check_controls(api.models.is_flux(&job.model))?;
        } else if !api.models.is_flux(&job.model) {
            return Err(
                ApiError::bad("control_image needs a model configured with ControlNet or FLUX control weights").param("control_image"),
            );
        }
    }
    if api.models.is_layered(&job.model) {
        job.layered_options()?;
    } else {
        if job.prompt_missing {
            return Err(ApiError::bad("prompt is required").param("prompt"));
        }
        if job.layers.is_some() || job.resolution.is_some() {
            let key = if job.layers.is_some() { "layers" } else { "resolution" };
            return Err(ApiError::bad("layers and resolution require Qwen-Image-Layered").param(key));
        }
        if let Some(mode) = panorama {
            job.panorama_options(mode)?;
        }
    }
    if job.stream {
        let api = api.clone();
        let files = files.take();
        return Ok(Output::Stream {
            content_type: "text/event-stream".into(),
            producer: Box::new(move |sink| stream_images(&api, &job, event, files, sink)),
        });
    }
    let started = std::time::Instant::now();
    let mut lease = api.models.acquire(&job.model, Kind::Image)?;
    let Loaded::Image(m) = lease.model() else { unreachable!() };
    let batch = ImageBatch::generate(api, m, &job, started, &mut |_, _, _| true)?;
    drop(lease);
    batch.response(&job, files.as_mut())
}

/// One server-sent event: `event: TYPE` and the JSON (which has the same `type`).
fn sse_event(sink: Sink, v: &Value) -> bool {
    let kind = v["type"].as_str().unwrap_or("message");
    sink(format!("event: {kind}\ndata: {v}\n\n").as_bytes())
}

/// The streamed form of an image request (OpenAI's `stream: true`, with progress events of
/// its own): `{event}.progress` events while the request waits for the model, the model
/// downloads or loads (`stage`: `waiting`, `downloading` with `file` / `done` / `total`,
/// `loading`), then one per denoising step (`stage: "generating"`, `image_index` of `n`, `step`
/// of `steps`); then `{event}.completed` per image with its PNG or file descriptor, or an
/// `error` event. The client going away stops the pipelines that can be stopped between steps.
fn stream_images(api: &Arc<Api>, job: &ImageJob, event: &'static str, mut files: Option<FileBatch>, sink: Sink) {
    let t0 = std::time::Instant::now();
    let progress = format!("{event}.progress");
    let elapsed = || (t0.elapsed().as_secs_f64() * 10.0).round() / 10.0;
    let mut last = std::time::Instant::now() - std::time::Duration::from_secs(1);
    let mut gone = false;
    let mut on_stage = |st: &super::registry::Stage| {
        use super::registry::Stage;
        let v = match st {
            Stage::Waiting => json!({ "type": progress, "stage": "waiting", "elapsed": elapsed() }),
            Stage::Loading => json!({ "type": progress, "stage": "loading", "elapsed": elapsed() }),
            Stage::Downloading {
                file,
                index,
                count,
                done,
                total,
            } => {
                // At most five a second, and the one completing a file.
                if last.elapsed() < std::time::Duration::from_millis(200) && total.is_none_or(|t| *done < t) {
                    return true;
                }
                last = std::time::Instant::now();
                json!({ "type": progress, "stage": "downloading", "file": file, "index": index, "count": count, "done": done, "total": total, "elapsed": elapsed() })
            }
            Stage::Prompt { .. } => return true,
        };
        sse_event(&mut *sink, &v)
    };
    let mut lease = match api.models.acquire_with(&job.model, Kind::Image, Some(&mut on_stage)) {
        Ok(l) => l,
        Err(e) => {
            sse_event(sink, &json!({ "type": "error", "error": e.to_json()["error"] }));
            return;
        }
    };
    let Loaded::Image(m) = lease.model() else { unreachable!() };
    let n = job.n;
    let mut on_step = |i: usize, step: usize, steps: usize| {
        if gone {
            return false;
        }
        let v = json!({ "type": progress, "stage": "generating", "image_index": i, "n": n, "step": step, "steps": steps, "elapsed": elapsed() });
        gone = !sse_event(&mut *sink, &v);
        !gone
    };
    let r = ImageBatch::generate(api, m, job, t0, &mut on_step);
    drop(lease);
    match r {
        Ok(mut batch) => {
            for i in 0..batch.images.len() {
                let img = &batch.images[i];
                let alpha = img.2.len() == img.0 * img.1 * 4;
                let mut v = match batch.item(job, i, files.as_mut()) {
                    Ok(v) => v,
                    Err(e) => {
                        sse_event(sink, &json!({ "type": "error", "error": e.to_json()["error"] }));
                        return;
                    }
                };
                v["type"] = json!(format!("{event}.completed"));
                v["created_at"] = json!(now());
                v["output_format"] = json!("png");
                v["quality"] = json!("auto");
                v["background"] = json!(if alpha { "transparent" } else { "opaque" });
                if !sse_event(sink, &v) {
                    return;
                }
                if let Some(files) = &mut files {
                    files.commit();
                }
            }
        }
        Err(_) if gone => {}
        Err(e) => {
            sse_event(sink, &json!({ "type": "error", "error": e.to_json()["error"] }));
        }
    }
}

/// Parse a JSON number or decimal string without losing precision through f64.
/// This also handles multipart fields and seed_str from a previous result.
pub(super) fn parse_seed(value: Option<&Value>) -> ApiResult<Option<u64>> {
    match value {
        None | Some(Value::Null) => Ok(None),
        Some(v) => v
            .as_u64()
            .or_else(|| v.as_str()?.trim().parse::<u64>().ok())
            .map(Some)
            .ok_or_else(|| ApiError::bad("seed must be an unsigned 64-bit integer").param("seed")),
    }
}

pub(super) fn random_seed() -> u64 {
    let t = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default();
    (t.as_nanos() as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 16
}

/// Keep transparent regions by default, ignoring stray alpha deviations
/// in opaque pictures. The caller can also select the exact output format.
fn qwen_pixels(img: crate::qwen_image::RgbaImage, transparent: Option<bool>) -> (usize, usize, Vec<u8>) {
    let pixels = img.rgba.as_chunks::<4>().0;
    let keep = transparent.unwrap_or_else(|| pixels.iter().filter(|p| p[3] < 128).count() * 1000 >= pixels.len());
    let data = if keep {
        img.rgba
    } else {
        pixels.iter().flat_map(|p| [p[0], p[1], p[2]]).collect()
    };
    (img.width, img.height, data)
}

/// Generates `n` images (seeds `seed`, `seed + 1`, ...; one RNG for a Janus batch,
/// no seed for Kandinsky ImageSR) or one set of Qwen layers with one RNG.
/// Qwen-Image-2.1 shares its prefix. `on_step`
/// receives `(image, step, steps)` after each denoising step (Janus: each image token row);
/// false stops the pipelines that can stop between steps (the request then fails).
///
/// A new image backend is one more [`ImageModel`] variant (loaded in the registry's
/// `load_image`) and one more arm here, reporting its steps through `step`.
fn generate_images(
    m: &mut ImageModel,
    job: &ImageJob,
    settings: Option<&sd::Settings>,
    seed: u64,
    on_step: &mut dyn FnMut(usize, usize, usize) -> bool,
) -> anyhow::Result<Vec<(usize, usize, Vec<u8>)>> {
    use anyhow::bail;
    // The status page sees the steps, and a cancel from it stops the pipelines between steps.
    let on_step = &mut |i: usize, k: usize, n: usize| {
        super::activity::step(k, n);
        !super::activity::cancelled() && on_step(i, k, n)
    };
    let (w, h) = (job.size.map(|s| s.0), job.size.map(|s| s.1));
    let first = job.images.first();
    if job.mask.is_some()
        && !matches!(
            m,
            ImageModel::Sd(_) | ImageModel::Flux(_) | ImageModel::QwenImage(_) | ImageModel::HunyuanWorld(..)
        )
    {
        bail!("masks require Stable Diffusion, FLUX, Qwen-Image or HunyuanWorld");
    }
    let mut out = Vec::new();
    if let ImageModel::Sd(sd) = m {
        let settings = settings.expect("settings resolved for this SD pipeline");
        return sd.run(job, |pipe| {
            let edit = first.map(|im| {
                let mut e = crate::sd::EditInput::new(im.clone());
                if let Some(mk) = &job.mask {
                    e = e.with_mask(mk.clone());
                }
                e.strength = settings.strength;
                e.image_guidance = settings.image_guidance;
                e
            });
            if super::activity::cancelled() {
                bail!("cancelled");
            }
            let images = pipe.generate_batch(&settings.params, edit.as_ref(), job.n, on_step)?;
            Ok(images.into_iter().map(|(img, _)| (img.width, img.height, img.rgb)).collect())
        });
    }
    if !job.loras.is_empty() {
        bail!("loras requires Stable Diffusion 1.x, 2.x or XL");
    }
    if let ImageModel::NemotronImage(nm) = m {
        // Source images (edits) go into the prompt; the size is the request's, else the first
        // source's, else 1024x1024.
        let mut o = crate::nemotron_image::GenerateOptions {
            seed,
            num_images: job.n,
            guidance: job.guidance,
            ..Default::default()
        };
        if let (Some(w), Some(h)) = (w, h) {
            (o.width, o.height) = (w, h);
        } else if !job.images.is_empty() {
            (o.width, o.height) = (0, 0);
        }
        for (k, v) in job.extra.iter().filter(|(k, _)| NEMO_KEYS.contains(&k.as_str())) {
            o.set(k, &setting(v))?;
        }
        let (imgs, _) = nm.generate(&job.prompt, &job.images, &o, &mut |p| {
            if on_step(p.image, p.step, p.steps) {
                Flow::Continue
            } else {
                Flow::Stop
            }
        })?;
        return Ok(imgs.into_iter().map(|g| (g.image.width, g.image.height, g.image.rgb)).collect());
    }
    if let ImageModel::Janus(j) = m {
        if first.is_some() {
            bail!("Janus models generate images from text only (no edits)");
        }
        let mut o = crate::janus::ImageOptions {
            seed,
            parallel_size: job.n,
            ..Default::default()
        };
        o.cfg_weight = job.guidance;
        if let Some(n) = job.steps {
            o.steps = n;
        }
        if let (Some(w), Some(h)) = (w, h) {
            (o.width, o.height) = (w, h);
        }
        let (imgs, _) = j.generate_images(&job.prompt, &o, &mut |p| {
            if on_step(0, p.step, p.steps) { Flow::Continue } else { Flow::Stop }
        })?;
        return Ok(imgs.into_iter().map(|i| (i.width, i.height, i.rgb)).collect());
    }
    if let ImageModel::QwenImage(pipe) = m
        && pipe.kind == crate::qwen_image::Kind::Layered
    {
        let mut p = job.layered_options().map_err(|e| anyhow::anyhow!(e.message))?;
        p.seed = seed;
        let cancel = pipe.cancel_handle();
        let (layers, _) = pipe.decompose(&job.images[0], &p, &mut |step, total| {
            if !on_step(0, step, total) {
                cancel.store(true, Ordering::Relaxed);
            }
        })?;
        return Ok(layers.into_iter().map(|img| (img.width, img.height, img.rgba)).collect());
    }
    let qwen_params = |pipe: &crate::qwen_image::Pipeline, seed: u64| {
        let r = crate::qwen_image::Request {
            prompt: job.prompt.clone(),
            negative: job.negative.clone(),
            steps: job.steps,
            true_cfg: job.true_cfg.or(job.guidance),
            seed: Some(seed),
            width: w,
            height: h,
            ..Default::default()
        };
        let mut p = pipe.params(&r);
        p.strength = job.strength;
        p.mask = job.mask.clone();
        p.control = job.control.images.clone();
        p.control_start = job.control.start.unwrap_or(p.control_start);
        p.control_end = job.control.end.unwrap_or(p.control_end);
        p
    };
    if let ImageModel::QwenImage(pipe) = m
        && pipe.kind == crate::qwen_image::Kind::V21
    {
        let (images, _) = pipe.batch21(&job.images, &qwen_params(pipe, seed), job.n, on_step)?;
        return Ok(images.into_iter().map(|img| qwen_pixels(img, job.transparent)).collect());
    }
    for i in 0..job.n {
        let seed = seed.wrapping_add(i as u64);
        let mut step = |k: usize, n: usize| on_step(i, k, n);
        let img = match m {
            ImageModel::Sd(_) => unreachable!("handled above"),
            ImageModel::Flux(pipe) => {
                let o = crate::flux::Options {
                    steps: job.steps,
                    guidance: job.guidance,
                    width: w.or(first.map(|i| i.width)),
                    height: h.or(first.map(|i| i.height)),
                    seed,
                    negative_prompt: job.negative.clone(),
                    strength: job.strength,
                    ..Default::default()
                };
                // With no strength or control fields, preserve Kontext edits.
                let control = job.control.images.first().map(|c| &c.image);
                let init = job.strength.is_some() || job.mask.is_some() || control.is_some();
                let inputs = crate::flux::Inputs {
                    references: if init { &[] } else { &job.images },
                    init: if init { first } else { None },
                    mask: job.mask.as_ref(),
                    control,
                    ..Default::default()
                };
                let (img, _) = pipe.render(&job.prompt, &inputs, &o, &mut step)?;
                (img.width, img.height, img.rgb)
            }
            ImageModel::HunyuanWorld(pipe, mode) => {
                let mut o = job.panorama_options(*mode).map_err(|e| anyhow::anyhow!(e.message))?;
                o.seed = seed;
                let inputs = crate::flux::Inputs {
                    init: first,
                    mask: job.mask.as_ref(),
                    ..Default::default()
                };
                let (img, _) = pipe.panorama(*mode, job.prompt.trim(), &inputs, &o, &mut step)?;
                (img.width, img.height, img.rgb)
            }
            ImageModel::QwenImage(pipe) => {
                let p = qwen_params(pipe, seed);
                let (img, _) = if job.images.is_empty() {
                    pipe.generate(&p, &mut |k, n| {
                        step(k, n);
                    })?
                } else {
                    pipe.edit(&job.images, &p, &mut |k, n| {
                        step(k, n);
                    })?
                };
                (img.width, img.height, img.rgb)
            }
            ImageModel::OmniGen2(pipe) => {
                let r = crate::omnigen2::Request {
                    prompt: job.prompt.clone(),
                    negative: job.negative.clone(),
                    steps: job.steps,
                    text_guidance: job.guidance,
                    seed: Some(seed),
                    width: w,
                    height: h,
                    ..Default::default()
                };
                let p = r.params();
                let (img, _) = if job.images.is_empty() {
                    pipe.generate(&p, &mut |k, n| {
                        step(k, n);
                    })?
                } else {
                    pipe.edit(&job.images, &p, &mut |k, n| {
                        step(k, n);
                    })?
                };
                (img.width, img.height, img.rgb)
            }
            ImageModel::Step1x(pipe) => {
                let r = crate::step1x::Request {
                    prompt: job.prompt.clone(),
                    negative: job.negative.clone(),
                    steps: job.steps,
                    true_cfg: job.guidance,
                    seed: Some(seed),
                    width: w,
                    height: h,
                    ..Default::default()
                };
                let p = r.params();
                let (img, _) = match first {
                    Some(im) => pipe.edit(im, &p, &mut |k, n| {
                        step(k, n);
                    })?,
                    None => pipe.generate(&p, &mut |k, n| {
                        step(k, n);
                    })?,
                };
                (img.width, img.height, img.rgb)
            }
            ImageModel::Bagel(b) => {
                let mut o = crate::bagel::ImageOptions {
                    width: w,
                    height: h,
                    seed,
                    cfg_text_scale: job.guidance,
                    ..Default::default()
                };
                if let Some(s) = job.steps {
                    o.steps = s;
                }
                let (img, _) = match first {
                    Some(im) => b.edit(im, &job.prompt, &o, &mut step)?,
                    None => b.generate(&job.prompt, &o, &mut step)?,
                };
                (img.width, img.height, img.rgb)
            }
            ImageModel::Moss(pipe) => {
                if first.is_some() {
                    bail!("MOSS-Image models generate images from text only (no edits)");
                }
                let mut p = pipe.params(&job.prompt);
                if let Some(n) = &job.negative {
                    p.negative = n.clone();
                }
                if let Some(s) = job.steps {
                    p.steps = s;
                }
                if let Some(g) = job.guidance {
                    p.guidance = g;
                }
                if let (Some(w), Some(h)) = (w, h) {
                    (p.width, p.height) = (w, h);
                }
                p.seed = seed;
                let moss = |k: &str| !NEMO_KEYS.contains(&k) && !SR_KEYS.contains(&k) && k != "prompt_syntax";
                for (k, v) in job.extra.iter().filter(|(k, _)| moss(k)) {
                    p.set(k, &setting(v))?;
                }
                let (img, _) = pipe.generate(&p, &mut |k, n| {
                    step(k, n);
                })?;
                (img.width, img.height, img.rgb)
            }
            ImageModel::Flux2(pipe) => {
                // Every input image is a reference; the size is the request's, else the first
                // reference's, else 1024x1024.
                let mut p = pipe.params(&job.prompt);
                if let Some(n) = &job.negative {
                    p.negative = n.clone();
                }
                if let Some(s) = job.steps {
                    p.steps = s;
                }
                if let Some(g) = job.guidance {
                    p.guidance = g;
                }
                if let (Some(w), Some(h)) = (w, h) {
                    (p.width, p.height) = (w, h);
                }
                p.seed = seed;
                if let Some((_, v)) = job.extra.iter().find(|(k, _)| k == "noise") {
                    p.set("noise", &setting(v))?;
                }
                p.references = job.images.clone();
                let (img, _) = pipe.generate(&p, &mut step)?;
                (img.width, img.height, img.rgb)
            }
            ImageModel::Sd3(pipe) => {
                let o = crate::sd3::Options {
                    steps: job.steps,
                    guidance: job.guidance,
                    negative_prompt: job.negative.clone(),
                    width: w,
                    height: h,
                    strength: job.strength.unwrap_or(0.6),
                    seed,
                    ..Default::default()
                };
                let (img, _) = match first {
                    Some(im) => pipe.img2img(im, &job.prompt, &o, &mut step)?,
                    None => pipe.generate(&job.prompt, &o, &mut step)?,
                };
                (img.width, img.height, img.rgb)
            }
            ImageModel::H3Image(pipe) => {
                if first.is_some() {
                    bail!("MiniMax-H3-Image generates images from text only (no edits)");
                }
                let mut p = crate::minimax_h3::Params::new(&job.prompt);
                if let (Some(w), Some(h)) = (w, h) {
                    (p.width, p.height) = (w, h);
                }
                p.seed = seed;
                // The smallest canvas, as the command line (default 2048 x 2048).
                if let Some(a) = std::env::var("OXINFER_H3_MIN_AREA").ok().and_then(|a| a.parse().ok()) {
                    p.min_area = a;
                }
                if job.steps.is_some() || job.guidance.is_some() {
                    bail!("MiniMax-H3-Image is distilled to its own steps without guidance: leave steps and guidance out");
                }
                let img = pipe.generate(&p, &mut |k, n| {
                    step(k, n);
                })?;
                (img.width, img.height, img.rgb)
            }
            ImageModel::KandinskySr(pipe) => {
                // The uploaded image at `scale` times its size (the route's `prompt` and
                // `size` are not read: the model takes no text, and the scale sets the size).
                let Some(image) = first else {
                    bail!("Kandinsky ImageSR upscales an image: send it to /v1/images/edits");
                };
                if job.images.len() > 1 {
                    bail!("Kandinsky ImageSR takes one image");
                }
                if job.steps.is_some() || job.guidance.is_some() || job.negative.is_some() || job.strength.is_some() {
                    bail!("Kandinsky ImageSR runs one pass per tile without text: leave steps, guidance, negative_prompt and strength out");
                }
                let mut p = pipe.params();
                for (k, v) in job.extra.iter().filter(|(k, _)| SR_KEYS.contains(&k.as_str())) {
                    p.set(k, &setting(v))?;
                }
                let (img, _) = pipe.upscale(image, &p, &mut step)?;
                (img.width, img.height, img.rgb)
            }
            ImageModel::Janus(_) | ImageModel::NemotronImage(_) => unreachable!(),
        };
        out.push(img);
    }
    Ok(out)
}

// ---- speech to text ---------------------------------------------------------------------------

/// `POST /v1/audio/transcriptions` and `/v1/audio/translations` (multipart: `file`, `model`,
/// `language`, `prompt`, `response_format`, `temperature`, `timestamp_granularities[]`).
/// Beyond the OpenAI API: `beam_size`, `patience`, `length_penalty` and `best_of` (beam search
/// and best-of-n sampling, as openai-whisper), `transcript_mode` (Cohere Transcribe: `verbatim`
/// or `clean`), and several `file` parts, transcribed together
/// as a batch and answered with a JSON array of the per-file results, in order (`json` and
/// `verbose_json` only).
pub(super) fn transcriptions(api: &Arc<Api>, req: &ApiRequest, translate: bool) -> ApiResult<Output> {
    let parts = multipart(req.content_type.as_deref(), &req.body)?;
    let text = |k: &str| field(&parts, k).map(Part::text).filter(|s| !s.is_empty());
    let model = text("model").ok_or_else(|| ApiError::bad("model is required").param("model"))?;
    let files: Vec<&Part> = parts.iter().filter(|p| p.name == "file").collect();
    if files.is_empty() {
        return Err(ApiError::bad("file is required").param("file"));
    }
    let format = text("response_format").unwrap_or_else(|| "json".into());
    if !["json", "text", "verbose_json", "srt", "vtt"].contains(&format.as_str()) {
        return Err(
            ApiError::bad(format!("response_format {format:?}: expected json, text, verbose_json, srt or vtt")).param("response_format"),
        );
    }
    let words = parts
        .iter()
        .filter(|p| p.name.starts_with("timestamp_granularities"))
        .any(|p| p.text() == "word");
    if files.len() > 1 && !["json", "verbose_json"].contains(&format.as_str()) {
        return Err(
            ApiError::bad("several files are answered as a JSON array: response_format must be json or verbose_json")
                .param("response_format"),
        );
    }
    if api.models.zonos_small(&model) {
        return zonos_small::transcriptions(api, &parts, &files, model, format, translate);
    }
    if text("target_language").is_some() {
        return Err(
            ApiError::bad("target_language is supported by ZONOS3-Small. Omit it to translate into English").param("target_language"),
        );
    }
    let number = |k: &'static str| -> ApiResult<Option<f32>> {
        text(k)
            .map(|v| {
                v.parse::<f32>()
                    .map_err(|_| ApiError::bad(format!("{k} must be a number")).param(k))
            })
            .transpose()
    };
    let count = |k: &'static str| -> ApiResult<Option<usize>> {
        text(k)
            .map(|v| {
                v.parse::<usize>()
                    .map_err(|_| ApiError::bad(format!("{k} must be a positive integer")).param(k))
            })
            .transpose()
    };
    let mut o = crate::whisper::TranscribeOptions {
        beam_size: count("beam_size")?,
        patience: number("patience")?,
        length_penalty: number("length_penalty")?,
        best_of: count("best_of")?,
        language: text("language"),
        initial_prompt: text("prompt"),
        task: translate.then_some(crate::whisper::Task::Translate),
        timestamps: format != "json" && format != "text",
        word_timestamps: words,
        transcript_mode: text("transcript_mode"),
        ..Default::default()
    };
    if let Some(t) = text("temperature") {
        let t: f32 = t
            .parse()
            .map_err(|_| ApiError::bad("temperature must be a number").param("temperature"))?;
        if t > 0.0 {
            o.temperatures = vec![t];
        }
    }
    api.models.check(&model, Kind::Transcription)?;
    let stream = matches!(text("stream").as_deref(), Some("true" | "1"));
    if stream {
        if files.len() > 1 {
            return Err(ApiError::bad("stream=true takes one file").param("stream"));
        }
        let ms = text("future_context_ms")
            .map(|v| {
                v.parse::<u32>()
                    .map_err(|_| ApiError::bad("future_context_ms must be a positive integer").param("future_context_ms"))
            })
            .transpose()?;
        let pcm = decode_audio(files[0])?;
        let api = api.clone();
        let producer = move |sink: Sink| {
            if let Err(e) = stream_transcription(&api, &model, &pcm, &o, ms, sink) {
                sink(format!("data: {}\n\n", e.to_json()).as_bytes());
            }
        };
        return Ok(Output::Stream {
            content_type: "text/event-stream".into(),
            producer: Box::new(producer),
        });
    }
    let pcms: Vec<Vec<f32>> = files.iter().map(|f| decode_audio(f)).collect::<ApiResult<_>>()?;
    let refs: Vec<&[f32]> = pcms.iter().map(|p| &p[..]).collect();
    let mut lease = api.models.acquire(&model, Kind::Transcription)?;
    let Loaded::Transcription(t) = lease.model() else { unreachable!() };
    // GigaAM's emotion classifier: its probabilities (the SSL encoders: /v1/embeddings).
    if let Some(g) = t.gigaam().filter(|g| g.model.kind != crate::gigaam::Kind::Asr) {
        let out = gigaam_emotions(&g.model, &refs, &format);
        drop(lease);
        return out;
    }
    // Bad search options (patience without beam_size, ...) are the request's fault.
    let mut trs = t.transcribe_batch(&refs, &o).map_err(|e| {
        let bad = [
            "beam_size",
            "patience",
            "best_of",
            "length_penalty",
            "word timestamps",
            "prefix",
            "prompt",
            "transcript_mode",
            "language",
            "Cohere Transcribe",
            "GigaAM",
            "condition_on_prev_tokens",
        ];
        let msg = format!("{e:#}");
        ApiError::new(if bad.iter().any(|k| msg.starts_with(k)) { 400 } else { 500 }, msg)
    })?;
    drop(lease);
    let text_body = |s: String, ct: &str| ApiResponse {
        status: 200,
        content_type: ct.into(),
        body: s.into_bytes(),
    };
    let object = |tr: &crate::whisper::Transcript| -> Value {
        if format != "verbose_json" {
            return json!({ "text": tr.text.trim(), "usage": { "type": "duration", "seconds": tr.stats.audio_secs.ceil() } });
        }
        let segments: Vec<Value> = tr
            .segments
            .iter()
            .map(|s| {
                json!({
                    "id": s.id, "seek": 0, "start": s.start, "end": s.end, "text": s.text, "tokens": s.tokens,
                    "temperature": s.temperature, "avg_logprob": s.avg_logprob,
                    "compression_ratio": s.compression_ratio, "no_speech_prob": s.no_speech_prob,
                })
            })
            .collect();
        let mut v = json!({
            "task": if translate { "translate" } else { "transcribe" },
            "language": tr.language,
            "duration": tr.stats.audio_secs,
            "text": tr.text.trim(),
            "segments": segments,
            "usage": { "type": "duration", "seconds": tr.stats.audio_secs.ceil() },
        });
        if words {
            let w: Vec<Value> = tr
                .segments
                .iter()
                .flat_map(|s| s.words.iter())
                .map(|w| json!({ "word": w.word.trim(), "start": w.start, "end": w.end }))
                .collect();
            v["words"] = Value::Array(w);
        }
        v
    };
    if trs.len() > 1 {
        return Ok(Output::Full(ApiResponse::json(
            200,
            &Value::Array(trs.iter().map(object).collect()),
        )));
    }
    let tr = trs.pop().unwrap();
    Ok(Output::Full(match format.as_str() {
        "text" => text_body(format!("{}\n", tr.text.trim()), "text/plain; charset=utf-8"),
        "srt" | "vtt" => text_body(subtitles(&tr.segments, format == "vtt"), "text/plain; charset=utf-8"),
        _ => ApiResponse::json(200, &object(&tr)),
    }))
}

/// `/v1/audio/transcriptions` with GigaAM's emotion classifier (`gigaam:emo`): per file, the
/// most likely emotion as the `text` and every emotion's probability in `emotions` (`json`,
/// `verbose_json` with the `duration` too; `text` gives the label alone). An SSL encoder is
/// refused here: its embeddings are at `/v1/embeddings`.
fn gigaam_emotions(m: &crate::gigaam::GigaAm, pcms: &[&[f32]], format: &str) -> ApiResult<Output> {
    if m.kind == crate::gigaam::Kind::Ssl {
        return Err(ApiError::bad(format!(
            "GigaAM {} is an SSL encoder: its embeddings are at /v1/embeddings (input as input_audio parts)",
            m.name
        ))
        .param("model"));
    }
    if !["json", "verbose_json", "text"].contains(&format) {
        return Err(ApiError::bad(format!(
            "response_format {format:?}: the emotion classifier answers json, verbose_json or text"
        ))
        .param("response_format"));
    }
    let mut out = Vec::with_capacity(pcms.len());
    for pcm in pcms {
        let probs = m.emotions(pcm).map_err(|e| ApiError::new(500, format!("{e:#}")))?;
        let top = probs
            .iter()
            .fold(None::<&(String, f32)>, |b, p| if b.is_none_or(|b| p.1 > b.1) { Some(p) } else { b })
            .map(|p| p.0.clone())
            .unwrap_or_default();
        let secs = pcm.len() as f64 / crate::gigaam::SAMPLE_RATE as f64;
        let emotions: serde_json::Map<String, Value> = probs.iter().map(|(k, v)| (k.clone(), json!(*v as f64))).collect();
        let mut v = json!({"text": top, "emotions": emotions, "usage": {"type": "duration", "seconds": secs.ceil()}});
        if format == "verbose_json" {
            v["task"] = json!("classify");
            v["duration"] = json!(secs);
        }
        out.push(v);
    }
    if out.len() > 1 {
        return Ok(Output::Full(ApiResponse::json(200, &Value::Array(out))));
    }
    let v = out.pop().unwrap_or_default();
    Ok(Output::Full(if format == "text" {
        ApiResponse {
            status: 200,
            content_type: "text/plain; charset=utf-8".into(),
            body: format!("{}\n", v["text"].as_str().unwrap_or_default()).into_bytes(),
        }
    } else {
        ApiResponse::json(200, &v)
    }))
}

/// Whether a `/v1/embeddings` request's `input` is audio (`input_audio` parts, as the chat
/// messages give it): the GigaAM SSL encoders' embeddings ([`audio_embeddings`]).
pub(super) fn is_audio_input(body: &Value) -> bool {
    let part = |v: &Value| v.get("type").and_then(Value::as_str) == Some("input_audio");
    match body.get("input") {
        Some(Value::Array(a)) => a.iter().any(part),
        Some(v) => part(v),
        None => false,
    }
}

/// `POST /v1/embeddings` with audio: a GigaAM encoder's output for each `input_audio` part of
/// `input` (`{"type": "input_audio", "input_audio": {"data": BASE64, "format": "wav"}}`, one or
/// a list). The encoder gives a `dim`-wide vector per 40 ms frame: `pooling` `mean` (the
/// default) averages them into one embedding per input (as the emotion classifier pools them),
/// `none` gives the frames (`embedding` a list of vectors; with `encoding_format: base64`, their
/// float32 values row after row). Each item also has `frames` and `frame_secs`; `usage` counts
/// the frames.
pub(super) fn audio_embeddings(api: &Arc<Api>, body: &Value) -> ApiResult<Output> {
    let s = |k: &str| body.get(k).and_then(Value::as_str);
    let model = s("model")
        .ok_or_else(|| ApiError::bad("model is required").param("model"))?
        .to_string();
    let base64 = match s("encoding_format") {
        None | Some("float") => false,
        Some("base64") => true,
        Some(f) => return Err(ApiError::bad(format!("encoding_format {f:?}: expected float or base64")).param("encoding_format")),
    };
    let pooled = match s("pooling") {
        None | Some("mean") => true,
        Some("none") => false,
        Some(p) => return Err(ApiError::bad(format!("pooling {p:?}: expected mean or none")).param("pooling")),
    };
    let items: Vec<&Value> = match &body["input"] {
        Value::Array(a) => a.iter().collect(),
        v => vec![v],
    };
    let mut pcms = Vec::with_capacity(items.len());
    for it in items {
        let a = it
            .get("input_audio")
            .filter(|_| it.get("type").and_then(Value::as_str) == Some("input_audio"))
            .ok_or_else(|| ApiError::bad("audio embeddings: every input is an input_audio part").param("input"))?;
        let data = a
            .get("data")
            .and_then(Value::as_str)
            .ok_or_else(|| ApiError::bad("input_audio part without data").param("input"))?;
        let bytes = crate::b64::decode(data).ok_or_else(|| ApiError::bad("input_audio: bad base64").param("input"))?;
        let format = a.get("format").and_then(Value::as_str);
        pcms.push(decode_audio(&Part {
            name: "file".into(),
            filename: format.map(|f| format!("audio.{f}")),
            content_type: None,
            data: Cow::Owned(bytes),
        })?);
    }
    api.models.check(&model, Kind::Transcription)?;
    let mut lease = api.models.acquire(&model, Kind::Transcription)?;
    let Loaded::Transcription(t) = lease.model() else { unreachable!() };
    let g = t.gigaam().ok_or_else(|| {
        ApiError::bad(format!(
            "{model}: audio embeddings are the GigaAM encoders' (this is not a GigaAM model)"
        ))
        .param("model")
    })?;
    let (mut data, mut frames_total) = (Vec::new(), 0usize);
    for (i, pcm) in pcms.iter().enumerate() {
        let e = g
            .model
            .embed(pcm, &crate::gigaam::EncodeOptions::default())
            .map_err(|e| ApiError::new(500, format!("{e:#}")))?;
        frames_total += e.frames;
        let dim = e.dim.max(1);
        let values: Vec<f32> = if pooled {
            let mut m = vec![0f32; dim];
            for row in e.data.chunks(dim) {
                for (a, b) in m.iter_mut().zip(row) {
                    *a += b;
                }
            }
            let n = e.frames.max(1) as f32;
            m.iter_mut().for_each(|v| *v /= n);
            m
        } else {
            e.data.clone()
        };
        let embedding = if base64 {
            let bytes: Vec<u8> = values.iter().flat_map(|x| x.to_le_bytes()).collect();
            Value::String(crate::b64::encode(&bytes))
        } else if pooled {
            json!(values)
        } else {
            json!(values.chunks(dim).collect::<Vec<_>>())
        };
        data.push(json!({"object": "embedding", "index": i, "embedding": embedding, "frames": e.frames, "frame_secs": 0.04}));
    }
    drop(lease);
    Ok(Output::Full(ApiResponse::json(
        200,
        &json!({"object": "list", "data": data, "model": model, "usage": {"prompt_tokens": frames_total, "total_tokens": frames_total}}),
    )))
}

fn segment_delta(text: &str, first: bool, cohere: bool, language: Option<&str>) -> String {
    if first || cohere && crate::cohere_asr::no_space(language.and_then(crate::whisper::language_code), text) {
        text.to_owned()
    } else {
        format!(" {text}")
    }
}

/// The streamed form of a transcription (`stream=true`, OpenAI's events): a
/// `transcript.text.delta` per new piece of text, then `transcript.text.done` with the whole.
/// A streaming GigaAM model (v4, multilingual v2) transcribes the audio as a stream at
/// `future_context_ms` (160 by default; 320, 640), fed 100 ms at a time; the other models give a
/// delta per segment as each is final.
fn stream_transcription(
    api: &Arc<Api>,
    model: &str,
    pcm: &[f32],
    o: &crate::whisper::TranscribeOptions,
    ms: Option<u32>,
    sink: Sink,
) -> ApiResult<()> {
    let err = |e: anyhow::Error| ApiError::new(500, format!("{e:#}"));
    let mut lease = api.models.acquire(model, Kind::Transcription)?;
    let Loaded::Transcription(t) = lease.model() else { unreachable!() };
    let mut send = |v: Value| sink(format!("data: {v}\n\n").as_bytes());
    if let Some(g) = t.gigaam().filter(|g| g.model.zapformer().is_some()) {
        let head = g
            .head_for(o.transcript_mode.as_deref())
            .map_err(|e| ApiError::bad(format!("{e:#}")))?;
        let language = o.language.as_deref();
        let mut s = g
            .model
            .stream(ms.unwrap_or(160), language, head.as_deref())
            .map_err(|e| ApiError::bad(format!("{e:#}")))?;
        let mut all = String::new();
        let mut pieces = pcm.chunks(1600).map(Some).chain(std::iter::once(None));
        for p in &mut pieces {
            let out = match p {
                Some(p) => s.push(p).map_err(err)?,
                None => s.flush().map_err(err)?,
            };
            let delta: String = out.into_iter().next().map(|p| p.text).unwrap_or_default();
            if !delta.is_empty() {
                all.push_str(&delta);
                if !send(json!({ "type": "transcript.text.delta", "delta": delta })) {
                    return Ok(());
                }
            }
        }
        send(json!({ "type": "transcript.text.done", "text": all }));
        return Ok(());
    }
    if ms.is_some() {
        return Err(
            ApiError::bad("future_context_ms: only the streaming GigaAM models (v4, multilingual v2) take it").param("future_context_ms"),
        );
    }
    let cohere = t.cohere().is_some();
    let mut first = true;
    let tr = t
        .transcribe_with(pcm, o, &mut |seg| {
            let text = seg.text.trim();
            if text.is_empty() {
                return Flow::Continue;
            }
            let delta = segment_delta(text, first, cohere, o.language.as_deref());
            first = false;
            if send(json!({ "type": "transcript.text.delta", "delta": delta })) {
                Flow::Continue
            } else {
                Flow::Stop
            }
        })
        .map_err(err)?;
    drop(lease);
    send(json!({ "type": "transcript.text.done", "text": tr.text.trim() }));
    Ok(())
}

/// An uploaded audio file as 16 kHz mono samples.
fn decode_audio(file: &Part) -> ApiResult<Vec<f32>> {
    let ext = extension(&file.data, file.content_type.as_deref(), file.filename.as_deref());
    #[cfg(feature = "media")]
    {
        let mut temp = TempFiles::default();
        let p = temp.write(&file.data, &ext)?;
        crate::whisper::Transcriber::load_audio(&p).map_err(|e| ApiError::bad(format!("decode audio: {e:#}")))
    }
    #[cfg(not(feature = "media"))]
    {
        if ext != "wav" {
            return Err(ApiError::bad("built without the `media` feature: only WAV audio can be decoded"));
        }
        let a = crate::tts::read_wav(&file.data).map_err(|e| ApiError::bad(format!("decode audio: {e:#}")))?;
        Ok(crate::audio::resample(
            &a.samples,
            a.sample_rate as usize,
            crate::whisper::mel::SAMPLE_RATE,
        ))
    }
}

fn subtitles(segments: &[crate::whisper::Segment], vtt: bool) -> String {
    let ts = |t: f64| {
        let ms = (t * 1000.0).round() as u64;
        let sep = if vtt { '.' } else { ',' };
        format!(
            "{:02}:{:02}:{:02}{sep}{:03}",
            ms / 3_600_000,
            ms / 60_000 % 60,
            ms / 1000 % 60,
            ms % 1000
        )
    };
    let mut s = String::new();
    if vtt {
        s.push_str("WEBVTT\n\n");
    }
    for (i, seg) in segments.iter().enumerate() {
        if !vtt {
            s.push_str(&format!("{}\n", i + 1));
        }
        s.push_str(&format!("{} --> {}\n{}\n\n", ts(seg.start), ts(seg.end), seg.text.trim()));
    }
    s
}

// ---- text to speech ---------------------------------------------------------------------------

/// OpenAI's voice names, which map to the model's default voice.
pub(super) const OPENAI_VOICES: [&str; 13] = [
    "alloy", "ash", "ballad", "cedar", "coral", "echo", "fable", "marin", "nova", "onyx", "sage", "shimmer", "verse",
];

fn haru_is_not_tts(model: &str) -> ApiError {
    ApiError::bad(format!(
        "the model {model:?} (Haru) is speech to speech: send a recording to /v1/chat/completions with modalities [\"text\", \"audio\"]"
    ))
    .param("model")
}

/// The model's voice for a request's `voice` (OpenAI's names take the default one).
fn speech_voice(info: &crate::tts::SpeakerInfo, voice: Option<&str>) -> ApiResult<Option<String>> {
    Ok(match voice {
        Some(v) if info.voices.iter().any(|x| x == v) => Some(v.to_string()),
        Some(v) if !OPENAI_VOICES.contains(&v) && !info.voices.is_empty() => {
            return Err(ApiError::bad(format!("voice {v:?}: this model's voices are {}", info.voices.join(", "))).param("voice"));
        }
        Some(v) if info.voices.is_empty() && !OPENAI_VOICES.contains(&v) => Some(v.to_string()),
        _ if info.voices.iter().any(|x| x == "tara") => Some("tara".into()),
        _ => info.voices.first().cloned(),
    })
}

/// The options of a Drama 3 request: `voice` is a speaker tag (`0` to `15`; anything else, such
/// as OpenAI's names, is speaker 0); `temperature`, `top_p`, `top_k` and `max_tokens` (frames per
/// chunk of text) as in [`crate::fish::DramaSpeak`].
fn drama_options(body: &Value, voice: Option<&str>, seed: u64, refs: &voice::References) -> crate::fish::DramaSpeak {
    let mut o = crate::fish::DramaSpeak::default();
    let num = |k: &str| body.get(k).and_then(Value::as_f64);
    if let Some(v) = num("temperature") {
        o.temperature = v as f32;
    }
    if let Some(v) = num("top_p") {
        o.top_p = v as f32;
    }
    if let Some(v) = num("top_k") {
        o.top_k = (v as usize).max(1);
    }
    if let Some(v) = num("max_tokens") {
        o.max_tokens = v as usize;
    }
    o.seed = seed;
    o.references = refs.drama();
    o.speaker = voice.and_then(|v| v.parse().ok()).filter(|n| *n <= 15).unwrap_or(0);
    o
}

/// The options of a ZONOS3 request: `voice` is one of the model's voices (OpenAI's names take the
/// default voice, `none` no speaker); `temperature`, `top_p`, `top_k`, `repetition_penalty`,
/// `max_tokens`, `speaker_mode`, `speaker_cfg_scale`, `loudness`, `fmax` and `speaking_rate` as
/// in [`crate::zonos::ZonosSpeak`].
fn zonos_options(
    z: &crate::zonos::Zonos,
    body: &Value,
    voice: Option<&str>,
    seed: u64,
    refs: &voice::References,
) -> ApiResult<crate::zonos::ZonosSpeak> {
    let mut o = crate::zonos::ZonosSpeak::default();
    let num = |k: &str| body.get(k).and_then(Value::as_f64);
    if let Some(v) = num("temperature") {
        o.temperature = v as f32;
    }
    if let Some(v) = num("top_p") {
        o.top_p = v as f32;
    }
    if let Some(v) = num("top_k") {
        o.top_k = v as usize;
    }
    if let Some(v) = num("repetition_penalty") {
        o.repetition_penalty = v as f32;
    }
    if let Some(v) = num("max_tokens") {
        o.max_tokens = v as usize;
    }
    if let Some(v) = num("speaker_cfg_scale") {
        o.speaker_cfg_scale = v as f32;
    }
    (o.loudness, o.fmax, o.speaking_rate) = (num("loudness"), num("fmax"), num("speaking_rate"));
    match body.get("speaker_mode").and_then(Value::as_str) {
        None | Some("embedding") => {}
        Some("reference") => o.speaker_mode = crate::zonos::SpeakerMode::Reference,
        Some(m) => return Err(ApiError::bad(format!("speaker_mode {m:?}: expected embedding or reference")).param("speaker_mode")),
    }
    o.seed = seed;
    if !refs.is_empty() {
        o.voice = refs.clip();
        return Ok(o);
    }
    o.voice = match voice {
        Some(v) if v == "none" => Some(v.to_string()),
        Some(v)
            if z.voices()
                .iter()
                .any(|x| x.name.eq_ignore_ascii_case(v) || x.label.eq_ignore_ascii_case(v)) =>
        {
            Some(v.to_string())
        }
        Some(v) if !OPENAI_VOICES.contains(&v) => {
            let names: Vec<&str> = z.voices().iter().map(|x| x.name.as_str()).collect();
            return Err(ApiError::bad(format!("voice {v:?}: this model's voices are {}", names.join(", "))).param("voice"));
        }
        _ => None,
    };
    Ok(o)
}

/// The options of an Audio8 TTS request: `voice` is one of the clips of the model's voices folder
/// (OpenAI's names and `none`: no reference, the model picks a voice); `temperature`, `top_p`,
/// `top_k` and `max_tokens` as in [`crate::arktts::ArkttsSpeak`].
fn arktts_options(
    m: &crate::arktts::Arktts,
    body: &Value,
    voice: Option<&str>,
    seed: u64,
    refs: &voice::References,
) -> ApiResult<crate::arktts::ArkttsSpeak> {
    let mut o = crate::arktts::ArkttsSpeak::default();
    let num = |k: &str| body.get(k).and_then(Value::as_f64);
    o.temperature = num("temperature").map(|v| v as f32);
    o.top_p = num("top_p").map(|v| v as f32);
    o.top_k = num("top_k").map(|v| v as usize);
    o.max_tokens = num("max_tokens").map(|v| v as usize);
    o.seed = seed;
    if !refs.is_empty() {
        o.voice = refs.clip();
        o.voice_text = refs.transcript();
        return Ok(o);
    }
    o.voice = match voice {
        Some(v) if m.voices().iter().any(|x| x.name.eq_ignore_ascii_case(v)) => Some(v.to_string()),
        Some(v) if v != "none" && !OPENAI_VOICES.contains(&v) => {
            let names: Vec<&str> = m.voices().iter().map(|x| x.name.as_str()).collect();
            return Err(ApiError::bad(format!(
                "voice {v:?}: this model's voices are the clips of its voices folder ({})",
                if names.is_empty() {
                    "none yet".to_string()
                } else {
                    names.join(", ")
                }
            ))
            .param("voice"));
        }
        _ => None,
    };
    Ok(o)
}

/// `POST /v1/audio/speech` with an array as `input` (an extension): the utterances are generated
/// as one batch ([`crate::tts::Speaker::speak_batch`]) and returned as JSON, `data[i].audio` the
/// base64 WAV (or 16-bit PCM) of `input[i]`. `voice` is one name or an array, one per input.
fn speech_batch(
    api: &Arc<Api>,
    body: &Value,
    model: &str,
    inputs: &[Value],
    format: &str,
    mut o: crate::tts::SpeakOptions,
) -> ApiResult<Output> {
    let texts: Vec<&str> = inputs
        .iter()
        .map(|v| v.as_str().filter(|t| !t.trim().is_empty()))
        .collect::<Option<_>>()
        .ok_or_else(|| ApiError::bad("input: an array of non-empty strings").param("input"))?;
    if texts.is_empty() || texts.len() > 64 {
        return Err(ApiError::bad("input: 1 to 64 utterances").param("input"));
    }
    if body.get("stream_format").and_then(Value::as_str).is_some_and(|f| f != "audio") {
        return Err(ApiError::bad("stream_format: a batch is not streamed").param("stream_format"));
    }
    let voices: Vec<Option<&str>> = match body.get("voice") {
        Some(Value::Array(a)) if a.len() == texts.len() => a.iter().map(Value::as_str).collect(),
        Some(Value::Array(_)) => return Err(ApiError::bad("voice: one voice, or one per input").param("voice")),
        v => vec![v.and_then(Value::as_str); texts.len()],
    };
    api.models.check(model, Kind::Speech)?;
    let refs = voice::References::parse(body)?;
    let small = zonos_small::speech_options(api, model, body, &voices, o.seed, &refs)?;
    let mut lease = api.models.acquire(model, Kind::Speech)?;
    refs.check(lease.model(), body)?;
    let speeches = match lease.model() {
        Loaded::ZonosSmall(z) => texts
            .iter()
            .map(|t| zonos_small::speak(z, t, small.as_ref(), None))
            .collect::<ApiResult<Vec<_>>>()?,
        // ZONOS3: one utterance after the other.
        Loaded::Zonos(z) => texts
            .iter()
            .zip(&voices)
            .map(|(t, v)| {
                let zo = zonos_options(z, body, *v, o.seed, &refs)?;
                z.speak(t, &zo).map_err(|e| ApiError::new(500, format!("{e:#}")))
            })
            .collect::<ApiResult<Vec<_>>>()?,
        Loaded::Drama(d) => texts
            .iter()
            .zip(&voices)
            .map(|(t, v)| {
                d.speak(t, &drama_options(body, *v, o.seed, &refs))
                    .map_err(|e| ApiError::new(500, format!("{e:#}")))
            })
            .collect::<ApiResult<Vec<_>>>()?,
        Loaded::Arktts(m) => texts
            .iter()
            .zip(&voices)
            .map(|(t, v)| {
                m.speak(t, &arktts_options(m, body, *v, o.seed, &refs)?)
                    .map_err(|e| ApiError::new(500, format!("{e:#}")))
            })
            .collect::<ApiResult<Vec<_>>>()?,
        Loaded::Speech(sp) => {
            o.references = refs.orpheus(sp)?;
            let opts: Vec<crate::tts::SpeakOptions> = voices
                .iter()
                .map(|v| {
                    let mut o = o.clone();
                    o.voice = speech_voice(sp.info(), *v)?;
                    Ok(o)
                })
                .collect::<ApiResult<_>>()?;
            let items: Vec<crate::tts::Utterance> = texts.iter().zip(&opts).map(|(t, o)| crate::tts::Utterance::new(t, o)).collect();
            sp.speak_batch(&items).map_err(|e| ApiError::new(500, format!("{e:#}")))?
        }
        Loaded::Haru(_) => return Err(haru_is_not_tts(model)),
        _ => unreachable!(),
    };
    let (mut tin, mut tout) = (0, 0);
    let data: Vec<Value> = speeches
        .iter()
        .enumerate()
        .map(|(i, s)| {
            tin += s.stats.prompt_tokens;
            tout += s.stats.tokens;
            let bytes = if format == "pcm" {
                s.audio.to_i16().iter().flat_map(|v| v.to_le_bytes()).collect()
            } else {
                s.audio.to_wav()
            };
            json!({
                "index": i, "audio": crate::b64::encode(&bytes), "format": format, "sample_rate": s.audio.sample_rate,
                "duration": s.audio.duration_secs(),
                "usage": { "input_tokens": s.stats.prompt_tokens, "output_tokens": s.stats.tokens },
            })
        })
        .collect();
    let out = json!({
        "object": "list", "model": model, "data": data,
        "usage": { "input_tokens": tin, "output_tokens": tout, "total_tokens": tin + tout },
    });
    Ok(Output::Full(ApiResponse {
        status: 200,
        content_type: "application/json".into(),
        body: out.to_string().into_bytes(),
    }))
}

/// `POST /v1/audio/speech`: `wav` (default) or `pcm` (16-bit little-endian mono, streamed as it
/// is generated); `stream_format: "sse"` streams base64 PCM in `speech.audio.delta` events. An
/// array as `input` is a batch, answered as JSON (see [`speech_batch`]).
pub(super) fn speech(api: &Arc<Api>, body: &Value) -> ApiResult<Output> {
    let s = |k: &str| body.get(k).and_then(Value::as_str).map(str::to_string);
    let model = s("model").ok_or_else(|| ApiError::bad("model is required").param("model"))?;
    let batch = body.get("input").and_then(Value::as_array);
    let input = match batch {
        Some(_) => String::new(),
        None => s("input")
            .filter(|t| !t.trim().is_empty())
            .ok_or_else(|| ApiError::bad("input is required").param("input"))?,
    };
    let format = s("response_format").unwrap_or_else(|| "wav".into());
    if format != "wav" && format != "pcm" {
        return Err(ApiError::bad(format!("response_format {format:?}: this server writes wav or pcm")).param("response_format"));
    }
    if let Some(sp) = body.get("speed").and_then(Value::as_f64)
        && (sp - 1.0).abs() > 1e-6
    {
        return Err(ApiError::bad("speed: only 1.0 is supported").param("speed"));
    }
    let sse = match s("stream_format").as_deref() {
        None | Some("audio") => false,
        Some("sse") => true,
        Some(f) => return Err(ApiError::bad(format!("stream_format {f:?}: expected audio or sse")).param("stream_format")),
    };
    let mut o = crate::tts::SpeakOptions::default();
    let num = |k: &str| body.get(k).and_then(Value::as_f64);
    if let Some(v) = num("temperature") {
        o.temperature = v as f32;
    }
    if let Some(v) = num("top_p") {
        o.top_p = v as f32;
    }
    if let Some(v) = num("repetition_penalty") {
        o.repetition_penalty = v as f32;
    }
    if let Some(v) = num("max_tokens") {
        o.max_tokens = v as usize;
    }
    o.seed = num("seed").map(|v| v as u64).unwrap_or_else(random_seed);
    if let Some(inputs) = batch {
        return speech_batch(api, body, &model, inputs, &format, o);
    }
    let voice = s("voice");
    let refs = voice::References::parse(body)?;
    if super::speech::speech_goes_to_omni(api, &model) {
        if !refs.is_empty() {
            return Err(ApiError::bad("LFM3-Omni uses named voices only").param("voice_reference"));
        }
        if sse {
            return Err(ApiError::bad("stream_format: LFM3-Omni's speech is not streamed").param("stream_format"));
        }
        return super::speech::omni_speech(api, body, &model, &input, &format);
    }
    api.models.check(&model, Kind::Speech)?;
    let small = zonos_small::speech_options(api, &model, body, &[voice.as_deref()], o.seed, &refs)?;
    let api2 = api.clone();
    // Keep only inference settings in the streaming closure once clips are on disk.
    let body2 = Value::Object(
        body.as_object()
            .unwrap()
            .iter()
            .filter(|(k, _)| !matches!(k.as_str(), "voice_reference" | "voice_reference_text"))
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect(),
    );
    let mut run = move |sink: Option<Sink>| -> ApiResult<Option<crate::tts::Speech>> {
        let mut lease = api2.models.acquire(&model, Kind::Speech)?;
        let loaded = lease.model();
        refs.check(loaded, &body2)?;
        let zo = match loaded {
            Loaded::Zonos(z) => Some(zonos_options(z, &body2, voice.as_deref(), o.seed, &refs)?),
            Loaded::Drama(_) | Loaded::ZonosSmall(_) => None,
            Loaded::Arktts(_) => None,
            Loaded::Speech(sp) => {
                o.references = refs.orpheus(sp)?;
                o.voice = speech_voice(sp.info(), voice.as_deref())?;
                None
            }
            Loaded::Haru(_) => return Err(haru_is_not_tts(&model)),
            _ => unreachable!(),
        };
        let dro = drama_options(&body2, voice.as_deref(), o.seed, &refs);
        let ao = match loaded {
            Loaded::Arktts(m) => Some(arktts_options(m, &body2, voice.as_deref(), o.seed, &refs)?),
            _ => None,
        };
        // Each model sends audio through `on` when streaming.
        let speak = |on: Option<&mut dyn FnMut(&crate::tts::AudioChunk) -> Flow>| {
            match (&*loaded, &zo, on) {
                (Loaded::ZonosSmall(z), _, on) => return zonos_small::speak(z, &input, small.as_ref(), on),
                (Loaded::Zonos(z), Some(zo), Some(on)) => z.speak_stream(&input, zo, on),
                (Loaded::Zonos(z), Some(zo), None) => z.speak(&input, zo),
                (Loaded::Drama(d), _, Some(on)) => d.speak_stream(&input, &dro, on),
                (Loaded::Drama(d), _, None) => d.speak(&input, &dro),
                (Loaded::Arktts(m), _, Some(on)) => m.speak_stream(&input, ao.as_ref().expect("set above"), on),
                (Loaded::Arktts(m), _, None) => m.speak(&input, ao.as_ref().expect("set above")),
                (Loaded::Speech(sp), _, Some(on)) => sp.speak_stream(&input, &o, on),
                (Loaded::Speech(sp), _, None) => sp.speak_detailed(&input, &o),
                _ => unreachable!(),
            }
            .map_err(ApiError::internal)
        };
        match sink {
            None => Ok(Some(speak(None)?)),
            Some(sink) => {
                let r = speak(Some(&mut |c| {
                    let pcm: Vec<u8> = c
                        .samples
                        .iter()
                        .flat_map(|&x| ((x.clamp(-1.0, 1.0) * 32767.0).round() as i16).to_le_bytes())
                        .collect();
                    let ok = if sse {
                        let ev = json!({
                            "type": "speech.audio.delta",
                            "sample_rate": c.sample_rate,
                            "audio": crate::b64::encode(&pcm),
                        });
                        sink(format!("data: {ev}\n\n").as_bytes())
                    } else {
                        sink(&pcm)
                    };
                    if ok { Flow::Continue } else { Flow::Stop }
                }));
                match r {
                    Ok(speech) if sse => {
                        let ev = json!({
                            "type": "speech.audio.done",
                            // A file-mode stream combines the PCM in this event.
                            "sample_rate": speech.audio.sample_rate,
                            "usage": { "input_tokens": speech.stats.prompt_tokens, "output_tokens": speech.stats.tokens,
                                       "total_tokens": speech.stats.prompt_tokens + speech.stats.tokens },
                        });
                        sink(format!("data: {ev}\n\n").as_bytes());
                    }
                    Ok(_) => {}
                    Err(e) => return Err(e),
                }
                Ok(None)
            }
        }
    };
    if format == "pcm" || sse {
        let producer = move |sink: Sink| {
            if let Err(e) = run(Some(&mut *sink)) {
                if sse {
                    sink(format!("data: {}\n\n", e.to_json()).as_bytes());
                } else {
                    eprintln!("[speech: {}]", e.message);
                }
            }
        };
        return Ok(Output::Stream {
            content_type: if sse { "text/event-stream" } else { "audio/pcm" }.into(),
            producer: Box::new(producer),
        });
    }
    let speech = run(None)?.expect("a complete utterance");
    Ok(Output::Full(ApiResponse {
        status: 200,
        content_type: "audio/wav".into(),
        body: speech.audio.to_wav(),
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cohere_stream_preserves_word_boundaries() {
        assert_eq!(segment_delta("first", true, true, Some("en")), "first");
        assert_eq!(segment_delta("again", false, true, Some("English")), " again");
        assert_eq!(segment_delta("東京", false, true, None), "東京");
        assert_eq!(segment_delta("Tokyo", false, true, Some("Japanese")), "Tokyo");
        assert_eq!(segment_delta("北京", false, true, Some("zh")), "北京");
        assert_eq!(segment_delta("東京", false, false, Some("ja")), " 東京");
    }

    #[test]
    fn media_with_a_boundary_prefix_round_trips() {
        let body = b"--B\r\nContent-Disposition: form-data; name=\"file\"\r\n\r\n\x00\r\n--Binary\x01\r\n--B--\r\n";
        let parts = multipart(Some("multipart/form-data; boundary=B"), body).unwrap();
        assert_eq!(parts.len(), 1);
        assert_eq!(parts[0].data.as_ref(), b"\x00\r\n--Binary\x01");
        assert!(body.as_ptr_range().contains(&parts[0].data.as_ptr()));
    }
    #[test]
    fn multipart_fields_and_files() {
        let body = b"--XyZ\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nwhisper\r\n--XyZ\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\nContent-Type: audio/wav\r\n\r\nRIFF\x00\r\n\x01\r\n--XyZ--\r\n";
        let parts = multipart(Some("multipart/form-data; boundary=XyZ"), body).unwrap();
        assert_eq!(parts.len(), 2);
        assert_eq!(parts[0].text(), "whisper");
        assert_eq!(parts[1].filename.as_deref(), Some("a.wav"));
        assert_eq!(parts[1].content_type.as_deref(), Some("audio/wav"));
        assert!(matches!(parts[1].data, Cow::Borrowed(_)));
        assert_eq!(parts[1].data.as_ref(), b"RIFF\x00\r\n\x01");
        assert!(multipart(Some("application/json"), body).is_err());
        assert!(multipart(Some("multipart/form-data; boundary=other"), body).is_err());
    }

    #[test]
    fn extensions() {
        assert_eq!(extension(b"\x89PNG\r\n", None, None), "png");
        assert_eq!(extension(b"RIFF\0\0\0\0WAVEfmt ", None, None), "wav");
        assert_eq!(extension(b"????", Some("audio/mpeg"), None), "mp3");
        assert_eq!(extension(b"????", None, Some("https://x/y/clip.webm?a=1")), "webm");
        assert_eq!(extension(b"????", None, None), "bin");
    }

    #[test]
    fn subtitle_formats() {
        let seg = crate::whisper::Segment {
            id: 0,
            start: 1.5,
            end: 62.25,
            text: " Hello.".into(),
            tokens: Vec::new(),
            temperature: 0.0,
            avg_logprob: 0.0,
            compression_ratio: 0.0,
            no_speech_prob: 0.0,
            words: Vec::new(),
        };
        assert_eq!(
            subtitles(std::slice::from_ref(&seg), false),
            "1\n00:00:01,500 --> 00:01:02,250\nHello.\n\n"
        );
        assert_eq!(subtitles(&[seg], true), "WEBVTT\n\n00:00:01.500 --> 00:01:02.250\nHello.\n\n");
    }

    #[test]
    fn image_job_fields() {
        for key in NEMO_KEYS.iter().chain(SR_KEYS) {
            assert!(EXTRA_KEYS.contains(key), "missing inference field {key}");
        }
        let body = json!({"model": "sd", "prompt": "a cat", "size": "512x384", "n": 2, "seed": "7", "response_format": "url"});
        let j = ImageJob::parse(&|k| body.get(k).cloned()).unwrap();
        assert_eq!((j.size, j.n, j.seed, j.as_url), (Some((512, 384)), 2, Some(7), true));
        for seed in [0, (1 << 53) + 1, u64::MAX] {
            for repr in [json!(seed), json!(seed.to_string())] {
                let body = json!({"model":"sd", "prompt":"x", "seed":repr});
                let job = ImageJob::parse(&|k| body.get(k).cloned()).unwrap();
                assert_eq!(job.seed, Some(seed));
            }
        }
        for seed in [json!(-1), json!(2.5), json!("18446744073709551616"), json!("NaN")] {
            let body = json!({"model":"sd", "prompt":"x", "seed":seed});
            assert_eq!(ImageJob::parse(&|k| body.get(k).cloned()).err().unwrap().param, Some("seed"));
        }
        let bad = json!({"model": "sd", "prompt": "x", "size": "huge"});
        assert_eq!(ImageJob::parse(&|k| bad.get(k).cloned()).err().unwrap().param, Some("size"));
        let bad = json!({"model": "sd", "prompt": "x", "n": 0});
        assert!(ImageJob::parse(&|k| bad.get(k).cloned()).is_err());
    }

    #[test]
    fn layered_defaults_and_limits() {
        let body = json!({"model":"layers"});
        let mut job = ImageJob::parse(&|k| body.get(k).cloned()).unwrap();
        job.images.push(RgbImage {
            width: 1,
            height: 1,
            data: vec![0; 3],
        });
        let p = job.layered_options().unwrap();
        assert!(p.prompt.is_empty());
        assert_eq!((p.layers, p.resolution, p.steps, p.true_cfg), (4, 640, 50, 4.0));
        job.layers = Some(8);
        job.resolution = Some(1024);
        job.steps = Some(200);
        let p = job.layered_options().unwrap();
        assert_eq!((p.layers, p.resolution, p.steps), (8, 1024, 200));
        job.images[0].height = 4096;
        assert_eq!(job.layered_options().err().unwrap().param, Some("image"));
    }

    #[cfg(feature = "media")]
    #[test]
    fn inline_edit_references_and_mask() {
        let red = crate::b64::encode(&crate::png::encode_rgb(1, 1, &[255, 0, 0]));
        let blue = crate::b64::encode(&crate::png::encode_rgb(1, 1, &[0, 0, 255]));
        let url = format!("data:image/png;base64,{blue}");
        let body = json!({"model":"q","prompt":"edit","images":[{"b64_json":red},{"image_url":url},red],"mask":{"url":url}});
        let job = json_edit(&body, &ImageInputs::default()).unwrap();
        assert_eq!(job.images.len(), 3);
        assert_eq!(job.images[0].data, [255, 0, 0]);
        assert_eq!(job.images[1].data, [0, 0, 255]);
        assert_eq!(job.images[2].data, [255, 0, 0]);
        assert_eq!(job.mask.unwrap().data, [0, 0, 255]);
        for (args, param) in [
            (json!({}), "image"),
            (json!({"images":[]}), "images"),
            (json!({"image":red,"images":[red]}), "image"),
            (json!({"image":{"image_url":"https://example.org/x.png"}}), "image"),
            (json!({"image":{"file_id":"file-abc"}}), "image"),
            (json!({"image":"/tmp/local.png"}), "image"),
            (json!({"image":{"b64_json":red,"url":url}}), "image"),
            (json!({"image":[red, "data:image/png,123"]}), "image"),
            (json!({"image":red,"mask":[red,red]}), "mask"),
            (json!({"image":red,"mask":"AA=="}), "mask"),
        ] {
            let mut body = json!({"model":"q","prompt":"edit"});
            body.as_object_mut().unwrap().extend(args.as_object().unwrap().clone());
            assert_eq!(
                json_edit(&body, &ImageInputs::default()).err().unwrap().param,
                Some(param),
                "{body}"
            );
        }
    }

    #[test]
    fn qwen_image_alpha_and_background() {
        let image = |a| crate::qwen_image::RgbaImage {
            width: 2,
            height: 1,
            rgba: vec![1, 2, 3, a, 4, 5, 6, 255],
        };
        for (setting, a, channels) in [
            ("auto", 255, 3),
            ("auto", 127, 4),
            ("auto", 128, 3),
            ("transparent", 255, 4),
            ("opaque", 0, 3),
        ] {
            let body = json!({"model":"q","prompt":"a","background":setting});
            let job = ImageJob::parse(&|k| body.get(k).cloned()).unwrap();
            let mut pixels = qwen_pixels(image(a), job.transparent);
            assert_eq!(pixels.2, if channels == 4 { image(a).rgba } else { vec![1, 2, 3, 4, 5, 6] });
            let json = image_json(&job, &mut pixels, None).unwrap();
            let png = crate::b64::decode(json["b64_json"].as_str().unwrap()).unwrap();
            assert_eq!(png[25], if channels == 4 { 6 } else { 2 });
        }
        for (key, value) in [("background", json!("purple")), ("n", json!(1.5))] {
            let body = json!({"model":"q","prompt":"a",(key):value});
            assert_eq!(ImageJob::parse(&|k| body.get(k).cloned()).err().unwrap().param, Some(key));
        }
    }

    #[test]
    fn panorama_settings() {
        let image = |w, h| RgbImage {
            width: w,
            height: h,
            data: vec![127; w * h * 3],
        };
        let mut job = ImageJob::parse(&|k| json!({"model":"world","prompt":"lake"}).get(k).cloned()).unwrap();
        let o = job.panorama_options(WorldMode::Text).unwrap();
        assert_eq!((o.width, o.height, o.steps, o.seed), (Some(1920), Some(960), Some(50), 42));
        assert!(job.panorama_options(WorldMode::Image).is_err());
        job.images.push(image(128, 96));
        let o = job.panorama_options(WorldMode::Image).unwrap();
        assert_eq!((o.width, o.height, o.true_cfg_scale), (Some(1920), Some(960), 2.));
        assert!(job.panorama_options(WorldMode::Text).is_err());
        assert!(job.panorama_options(WorldMode::Scene).is_err());
        job.mask = Some(image(128, 96));
        assert!(job.panorama_options(WorldMode::Image).is_err());
        job.images[0] = image(128, 64);
        assert!(job.panorama_options(WorldMode::Sky).is_err());
        job.mask = Some(image(128, 64));
        job.prompt.clear();
        for mode in [WorldMode::Image, WorldMode::Scene, WorldMode::Sky] {
            let o = job.panorama_options(mode).unwrap();
            assert_eq!((o.width, o.height), (Some(128), Some(64)));
            if mode != WorldMode::Image {
                assert_eq!((o.seed, o.true_cfg_scale), (25, 5.));
            }
        }
        assert_eq!(job.panorama_options(WorldMode::Sky).unwrap().guidance, Some(20.));
        job.images.push(image(128, 64));
        assert!(job.panorama_options(WorldMode::Sky).is_err());
        let body = json!({"model":"world","prompt":"", "size":"256x128","guidance":"7.5","steps":4,"true_cfg_scale":"3",
                          "seed":"17","negative_prompt":"fog"});
        let mut edit = ImageJob::parse(&|k| body.get(k).cloned()).unwrap();
        edit.images.push(image(128, 64));
        edit.mask = job.mask;
        let o = edit.panorama_options(WorldMode::Scene).unwrap();
        assert_eq!((o.width, o.height, o.steps, o.seed), (Some(256), Some(128), Some(4), 17));
        assert_eq!(
            (o.guidance, o.true_cfg_scale, o.negative_prompt.as_deref()),
            (Some(7.5), 3., Some("fog"))
        );
        edit.strength = Some(0.5);
        assert!(edit.panorama_options(WorldMode::Scene).is_err());
    }

    #[cfg(feature = "media")]
    #[test]
    fn panorama_routes_validate_before_load() {
        let dir = crate::testdir::TestDir::new("server-panorama");
        let adapter = dir.join(WorldMode::Sky.adapter());
        std::fs::create_dir_all(adapter.parent().unwrap()).unwrap();
        std::fs::write(adapter, []).unwrap();
        let opts = format!(
            "keys_dir=none; update_check=0; log=0; model=pano={0}; model=sky={0},world_mode=sky",
            dir.display()
        );
        let api = Api::new(super::super::ServerOptions::from_pairs(&opts).unwrap()).unwrap();
        let models = api.models_local_json();
        for (id, mode) in [("pano", "text"), ("sky", "sky")] {
            let m = models.iter().find(|m| m["id"] == id).unwrap();
            assert_eq!(m["world_mode"], mode);
            assert_eq!(m["loaded"], false);
        }
        let check = |req: ApiRequest, param: &str| {
            let r = api.handle(&req).collect();
            let v: Value = serde_json::from_slice(&r.body).unwrap();
            assert_eq!(r.status, 400, "{v}");
            assert_eq!(v["error"]["param"], param, "{v}");
        };
        for (body, param) in [
            (json!({"model":"pano","prompt":"lake","size":"512x512","stream":true}), "size"),
            (json!({"model":"pano","prompt":" "}), "prompt"),
            (json!({"model":"pano","prompt":"lake","mask":"not a file"}), "mask"),
            (json!({"model":"sky","prompt":""}), "image"),
            (json!({"model":"pano","prompt":"lake","world_mode":"sky"}), "world_mode"),
        ] {
            check(ApiRequest::post_json("/v1/images/generations", &body.to_string()), param);
        }
        let png = crate::png::encode_rgb(128, 64, &vec![127; 128 * 64 * 3]);
        let mut body = b"--XyZ\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nsky\r\n--XyZ\r\nContent-Disposition: form-data; name=\"prompt\"\r\n\r\n\r\n--XyZ\r\nContent-Disposition: form-data; name=\"image\"; filename=\"p.png\"\r\n\r\n".to_vec();
        body.extend_from_slice(&png);
        body.extend_from_slice(b"\r\n--XyZ--\r\n");
        check(
            ApiRequest::new("POST", "/v1/images/edits", Some("multipart/form-data; boundary=XyZ"), body),
            "mask",
        );
    }

    #[test]
    fn panorama_steps_on_tiny_flux() -> anyhow::Result<()> {
        let dir = crate::testdir::TestDir::new("server-tiny-world");
        crate::flux::tiny::write_pipeline(&dir, false)?;
        let body = json!({"model":"pano","prompt":"lake","size":"128x64","steps":1});
        let api = Api::new(super::super::ServerOptions::from_pairs("keys_dir=none; update_check=0; log=0").unwrap()).unwrap();
        let job = ImageJob::parse(&|k| body.get(k).cloned()).unwrap();
        crate::gpu::on_cpu(|| {
            let opts = crate::flux::LoadOptions {
                device: crate::platform::DevicePref::Cpu,
                ..Default::default()
            };
            let pipe = crate::flux::Pipeline::load(dir.to_str().unwrap(), &opts)?;
            let mut model = ImageModel::HunyuanWorld(pipe, WorldMode::Text);
            let mut calls = Vec::new();
            let mut batch = ImageBatch::generate(&api, &mut model, &job, std::time::Instant::now(), &mut |i, k, n| {
                calls.push((i, k, n));
                true
            })
            .unwrap();
            assert_eq!(calls, [(0, 1, 1)]);
            assert_eq!(batch.images.len(), 1);
            let (w, h, rgb) = &batch.images[0];
            assert_eq!((*w, *h, rgb.len()), (128, 64, 128 * 64 * 3));
            let item = batch.item(&job, 0, None).unwrap();
            assert!(item["b64_json"].as_str().unwrap().starts_with("iVBOR"));
            assert_eq!(item["seed"], WorldMode::Text.options().seed);
            Ok(())
        })
    }

    #[test]
    fn janus_flow_batch_seed_and_steps() -> anyhow::Result<()> {
        let dir = crate::testdir::TestDir::new("server-tiny-janus");
        crate::janus::tiny::write_flow(&dir)?;
        let body = json!({"model":"janus","prompt":"lake","steps":2,"n":2,"seed":u64::MAX.to_string()});
        let job = ImageJob::parse(&|k| body.get(k).cloned()).unwrap();
        let api = Api::new(super::super::ServerOptions::from_pairs("keys_dir=none; update_check=0; log=0").unwrap()).unwrap();
        crate::gpu::on_cpu(|| {
            let opts = crate::janus::JanusOptions {
                device: crate::platform::DevicePref::Cpu,
                understanding: false,
                ..Default::default()
            };
            let mut model = ImageModel::Janus(crate::janus::Janus::load(dir.to_str().unwrap(), &opts)?);
            let mut batch = ImageBatch::generate(&api, &mut model, &job, std::time::Instant::now(), &mut |_, _, _| true).unwrap();
            assert_eq!(batch.images.len(), 2);
            for i in 0..2 {
                let item = batch.item(&job, i, None).unwrap();
                assert_eq!(item["image_index"], i);
                assert_eq!(item["seed"], u64::MAX);
                assert_eq!(item["seed_str"], u64::MAX.to_string());
                assert_eq!(item["batch_seed"], true);
                assert_eq!(item["steps"], 2);
                assert_eq!(item["step_unit"], "denoising");
            }
            Ok(())
        })
    }

    /// The GigaAM encoders' embeddings at `/v1/embeddings` (audio in `input_audio` parts) and
    /// the emotion classifier's probabilities at `/v1/audio/transcriptions`, on the tiny SSL
    /// checkpoint (and an emotion model made of it and a random head).
    #[cfg(has_test_data)]
    #[test]
    fn gigaam_embeddings_and_emotions() {
        let data = |n: &str| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data").join(n);
        let root = crate::testdir::path("gigaam-server");
        let _ = std::fs::remove_dir_all(&root);
        let (ssl, emo) = (root.join("ssl"), root.join("emo"));
        std::fs::create_dir_all(&ssl).unwrap();
        std::fs::create_dir_all(&emo).unwrap();
        std::fs::copy(data("gigaam_tiny_rotary_after_ssl.ckpt"), ssl.join("tiny.ckpt")).unwrap();
        std::fs::write(
            ssl.join("config.json"),
            r#"{"model_type": "gigaam", "model_name": "tiny_ssl", "checkpoint": "tiny.ckpt"}"#,
        )
        .unwrap();
        // The emotion model: the SSL weights, a linear head, a Hugging Face style folder.
        let ck = crate::gigaam::config::load_ckpt(&data("gigaam_tiny_rotary_after_ssl.ckpt")).unwrap();
        let w = &ck.weights;
        let mut tensors: Vec<(String, Vec<usize>, Vec<f32>)> = w
            .names()
            .filter(|n| !n.ends_with("num_batches_tracked"))
            .map(|n| (n.to_string(), w.shape(n).unwrap(), w.f32(n).unwrap()))
            .collect();
        let d = ck.cfg["encoder"]["d_model"].as_u64().unwrap() as usize;
        tensors.push((
            "head.weight".into(),
            vec![4, d],
            (0..4 * d).map(|i| ((i * 7 % 13) as f32 - 6.0) * 0.1).collect(),
        ));
        tensors.push(("head.bias".into(), vec![4], vec![0.1, -0.2, 0.3, 0.0]));
        let mut header = serde_json::Map::new();
        let mut off = 0;
        for (n, shape, v) in &tensors {
            header.insert(
                n.clone(),
                json!({"dtype": "F32", "shape": shape, "data_offsets": [off, off + 4 * v.len()]}),
            );
            off += 4 * v.len();
        }
        let h = Value::Object(header).to_string();
        let mut bytes = (h.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(h.as_bytes());
        for (_, _, v) in &tensors {
            bytes.extend(v.iter().flat_map(|x| x.to_le_bytes()));
        }
        std::fs::write(emo.join("model.safetensors"), bytes).unwrap();
        let mut cfg = ck.cfg.clone();
        cfg["model_name"] = json!("tiny_emo");
        cfg["id2name"] = json!(["angry", "sad", "neutral", "positive"]);
        std::fs::write(emo.join("config.json"), json!({"model_type": "gigaam", "cfg": cfg}).to_string()).unwrap();
        let opts = format!(
            "keys_dir=none; update_check=0; log=0; threads=2; model=ssl={},device=cpu; model=emo={},device=cpu",
            ssl.display(),
            emo.display()
        );
        let api = Api::new(super::super::ServerOptions::from_pairs(&opts).unwrap()).unwrap();
        let wav = std::fs::read(data("gigaam_tiny.wav")).unwrap();
        let ask = |req: ApiRequest| -> (u16, Value) {
            let r = api.handle(&req).collect();
            (r.status, serde_json::from_slice(&r.body).unwrap_or(Value::Null))
        };
        let audio = json!({"type": "input_audio", "input_audio": {"data": crate::b64::encode(&wav), "format": "wav"}});
        // Mean-pooled: one vector per input; the frames as they are with `pooling: none`.
        let (st, v) = ask(ApiRequest::post_json(
            "/v1/embeddings",
            &json!({"model": "ssl", "input": [audio, audio]}).to_string(),
        ));
        assert_eq!(st, 200, "{v}");
        let e = &v["data"][0];
        let frames = e["frames"].as_u64().unwrap() as usize;
        assert!(frames > 0 && e["embedding"].as_array().unwrap().len() == d, "{e}");
        assert_eq!(v["data"][1]["embedding"], e["embedding"]);
        assert_eq!(v["usage"]["prompt_tokens"], json!(2 * frames));
        let (st, v) = ask(ApiRequest::post_json(
            "/v1/embeddings",
            &json!({"model": "ssl", "input": audio, "pooling": "none"}).to_string(),
        ));
        assert_eq!(st, 200, "{v}");
        let rows = v["data"][0]["embedding"].as_array().unwrap();
        assert_eq!((rows.len(), rows[0].as_array().unwrap().len()), (frames, d));
        let mean: f64 = rows.iter().map(|r| r[0].as_f64().unwrap()).sum::<f64>() / frames as f64;
        assert!((mean - e["embedding"][0].as_f64().unwrap()).abs() < 1e-5);
        let (st, v) = ask(ApiRequest::post_json(
            "/v1/embeddings",
            &json!({"model": "ssl", "input": audio, "pooling": "max"}).to_string(),
        ));
        assert_eq!((st, v["error"]["param"].as_str()), (400, Some("pooling")));
        // The emotions at the transcription endpoint; the SSL encoder is refused there.
        let form = |model: &str, format: &str| {
            let mut b = Vec::new();
            for (k, v) in [("model", model), ("response_format", format)] {
                b.extend_from_slice(format!("--B\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n").as_bytes());
            }
            b.extend_from_slice(b"--B\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\n\r\n");
            b.extend_from_slice(&wav);
            b.extend_from_slice(b"\r\n--B--\r\n");
            ApiRequest::new("POST", "/v1/audio/transcriptions", Some("multipart/form-data; boundary=B"), b)
        };
        let (st, v) = ask(form("emo", "verbose_json"));
        assert_eq!(st, 200, "{v}");
        let probs = v["emotions"].as_object().unwrap();
        assert_eq!(probs.len(), 4);
        let total: f64 = probs.values().map(|p| p.as_f64().unwrap()).sum();
        assert!((total - 1.0).abs() < 1e-5, "{v}");
        let top = probs
            .iter()
            .max_by(|a, b| a.1.as_f64().partial_cmp(&b.1.as_f64()).unwrap())
            .unwrap()
            .0;
        assert_eq!(v["text"].as_str(), Some(top.as_str()));
        assert_eq!(v["task"], "classify");
        assert_eq!(ask(form("emo", "srt")).0, 400);
        assert_eq!(ask(form("ssl", "json")).0, 400);
        let models = api.models_local_json();
        let caps = |id: &str| &models.iter().find(|m| m["id"] == id).unwrap()["capabilities"];
        assert_eq!(caps("ssl"), &json!(["audio-input", "embeddings"]));
        assert_eq!(caps("emo"), &json!(["audio-input", "embeddings", "emotion-recognition"]));
        let _ = std::fs::remove_dir_all(&root);
    }
}
