//! Video generation (MiniMax-H3) as asynchronous jobs, in the shape of OpenAI's videos API
//! (`/v1/videos`, Sora's): a request creates a job and answers at once with its `video` object;
//! the job then waits for the model, loads it, encodes the prompt, denoises (`progress` 0 to
//! 100, `step` of `steps`) and decodes the frames and the soundtrack; its files are downloaded
//! once it is `completed`.
//!
//! | Endpoint | |
//! |---|---|
//! | `POST /v1/videos` (also `/v1/videos/generations`) | JSON or multipart: creates a job |
//! | `GET /v1/videos` | the jobs, newest first |
//! | `GET /v1/videos/{id}` | one job |
//! | `GET /v1/videos/{id}/events` | the job as server-sent events until it ends (an extension) |
//! | `GET /v1/videos/{id}/content?variant=video\|audio\|thumbnail` | the video (MP4: H.264 and AAC, by default), the WAV soundtrack, the first frame as PNG |
//! | `POST /v1/videos/{id}/cancel` | stops it between two steps (an extension) |
//! | `DELETE /v1/videos/{id}` | cancels it if it runs and forgets it |
//!
//! Request fields: `model`, `prompt` (required); `seconds` (OpenAI's: a number or a string; the
//! frame count at 24 fps, rounded up to `17 n + 5`) or `frames`; `size` (`WxH`, multiples of 32;
//! default 16:9 at a 768 short edge, or the first frame's aspect ratio); `steps` (points of the
//! sigma grid, default 50, or a turbo LoRA's); `seed`; `input_reference` or `first_frame`, and
//! `last_frame`: images (first / last frame to video); `references`: images, audio clips and
//! videos for ref2va (a model whose folder is the release's `Ref2VA/`); `ref_image_edge`;
//! `still_prompt`, `motion_scale`, `stg_scale`, `stg_layers`, `guidance_until`: the motion /
//! structure guidance of Sulphur-3's ComfyUI pack (`crate::minimax_h3::video::MotionGuidance`). In
//! JSON the media are `data:` or `http(s)://` URLs (as the chat endpoint takes them); in a
//! multipart body files (`references[]` repeated).

use super::media::{TempFiles, extension, multipart, to_file};
use super::registry::{Kind, Loaded, Stage, VideoModel};

#[cfg(feature = "media")]
pub(super) mod avatar;
use super::{Api, ApiError, ApiRequest, ApiResponse, ApiResult, Output, cluster, keys, now};
#[cfg(feature = "media")]
pub(super) mod magi;
use serde_json::{Value, json};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|p| p.into_inner())
}

/// Finished jobs are kept this long (their `expires_at`), and at most this many jobs.
const KEEP_SECS: u64 = 3600;
const KEEP_JOBS: usize = 32;

/// What a job makes: the files of a completed one.
#[derive(Default)]
struct Files {
    /// The video file in the request's format (the `media` feature).
    video: Option<(Vec<u8>, &'static str)>,
    wav: Option<Vec<u8>>,
    thumbnail: Option<Vec<u8>>,
}

struct State {
    /// `queued`, `in_progress`, `completed`, `failed`, `cancelled`.
    status: &'static str,
    /// What it is doing: `queued`, `waiting`, `downloading`, `loading`, `generating`,
    /// `decoding`, `encoding`, then the status.
    stage: &'static str,
    progress: f64,
    step: usize,
    steps: usize,
    download: Option<Value>,
    error: Option<String>,
    started: Option<Instant>,
    finished: Option<Instant>,
    completed_at: Option<u64>,
    /// The canvas, frame count and rate, once known.
    size: Option<(usize, usize)>,
    frames: Option<usize>,
    fps: Option<f64>,
    has_audio: bool,
    files: Files,
}

/// One video job.
pub(crate) struct Job {
    pub id: String,
    owner: [u8; 32],
    model: String,
    prompt: String,
    created_at: u64,
    seconds: f64,
    requested_size: Option<(usize, usize)>,
    requested_steps: Option<usize>,
    seed: Option<u64>,
    node: String,
    node_id: String,
    cancel: Arc<AtomicBool>,
    st: Mutex<State>,
    receipt: Option<super::callback::Receipt>,
}

impl Job {
    fn running(&self) -> bool {
        matches!(lock(&self.st).status, "queued" | "in_progress")
    }

    pub fn to_json(&self) -> Value {
        let s = lock(&self.st);
        let size = s.size.or(self.requested_size).map(|(w, h)| format!("{w}x{h}"));
        let fps = s.fps.unwrap_or(crate::minimax_h3::video::FPS as f64);
        let seconds = s.frames.map_or(self.seconds, |f| f as f64 / fps);
        let elapsed = s
            .started
            .map(|t| s.finished.unwrap_or_else(Instant::now).duration_since(t).as_secs_f64());
        let mut value = json!({
            "id": self.id,
            "object": "video",
            "model": self.model,
            "status": s.status,
            "progress": s.progress.floor() as u64,
            "created_at": self.created_at,
            "completed_at": s.completed_at,
            "expires_at": s.completed_at.map(|t| t + KEEP_SECS),
            "size": size,
            "seconds": format!("{:.2}", seconds).trim_end_matches('0').trim_end_matches('.').to_string(),
            "prompt": self.prompt,
            "error": s.error.as_ref().map(|m| json!({"code": if s.status == "cancelled" { "cancelled" } else { "generation_failed" }, "message": m})),
            "remixed_from_video_id": null,
            // Extensions.
            "seed": self.seed,
            "seed_str": self.seed.map(|v| v.to_string()),
            "node": self.node,
            "node_id": self.node_id,
            "requested_steps": self.requested_steps,
            "stage": s.stage,
            "step": s.step,
            "steps": s.steps,
            "frames": s.frames,
            "fps": fps,
            "has_audio": s.has_audio,
            "download": s.download,
            "elapsed": elapsed.map(|e| (e * 10.0).round() / 10.0),
            "variants": {
                "video": s.files.video.as_ref().map(|b| b.0.len()),
                "audio": s.files.wav.as_ref().map(|b| b.len()),
                "thumbnail": s.files.thumbnail.as_ref().map(|b| b.len()),
            },
        });
        if let Some(receipt) = &self.receipt {
            value["callback_status"] = receipt.status().into();
        }
        value
    }

    fn set(&self, f: impl FnOnce(&mut State)) {
        f(&mut lock(&self.st))
    }
}

/// The jobs of an [`Api`].
#[derive(Default)]
pub(crate) struct Videos {
    jobs: Mutex<Vec<Arc<Job>>>,
    // Recent submissions through this gateway. Keep only owner digests and
    // IDs. The worker remains authoritative for progress, cancellation and expiry.
    remote: Mutex<Vec<([u8; 32], String)>>,
}

impl Videos {
    fn find(&self, id: &str) -> ApiResult<Arc<Job>> {
        lock(&self.jobs)
            .iter()
            .find(|j| j.id == id)
            .cloned()
            .ok_or_else(|| ApiError::new(404, format!("no video {id:?}")).code("video_not_found"))
    }

    /// Cancels job `id` if it is running (as `POST /v1/videos/{id}/cancel`): false when there
    /// is no such running job.
    pub fn cancel(&self, id: &str) -> bool {
        let Ok(j) = self.find(id) else { return false };
        if !j.running() {
            return false;
        }
        j.cancel.store(true, Ordering::Relaxed);
        j.set(|s| {
            if s.status == "queued" || s.stage == "waiting" {
                s.stage = "cancelling";
            }
        });
        true
    }

    /// The running jobs (the status page).
    pub fn running(&self) -> Vec<Value> {
        lock(&self.jobs).iter().filter(|j| j.running()).map(|j| j.to_json()).collect()
    }

    /// Drops expired files and the oldest finished jobs beyond [`KEEP_JOBS`].
    fn prune(&self) {
        let mut jobs = lock(&self.jobs);
        let t = now();
        for j in jobs.iter() {
            let mut s = lock(&j.st);
            if s.completed_at.is_some_and(|c| c + KEEP_SECS < t) {
                s.files = Files::default();
            }
        }
        while jobs.len() > KEEP_JOBS {
            match jobs.iter().position(|j| !j.running()) {
                Some(i) => {
                    jobs.remove(i);
                }
                None => break,
            }
        }
    }
}

/// A video request's settings (from JSON or a form).
struct Request {
    model: String,
    prompt: String,
    frames: Option<usize>,
    seconds: Option<f64>,
    size: Option<(usize, usize)>,
    steps: Option<usize>,
    seed: Option<u64>,
    #[cfg(feature = "media")]
    ref_image_edge: Option<usize>,
    /// Motion / structure guidance and its still caption
    /// ([`crate::minimax_h3::video::MotionGuidance`]).
    guidance: Option<crate::minimax_h3::video::MotionGuidance>,
    still_prompt: Option<String>,
    /// The video file's format: `mp4` (H.264 and AAC, the default), `webm` (VP9 and Opus), `avi`
    /// (Motion JPEG and PCM).
    format: crate::minimax_h3::video::VideoFormat,
    /// Local files of the first / last frame and of the references (`temp` owns them).
    first: Option<std::path::PathBuf>,
    last: Option<std::path::PathBuf>,
    refs: Vec<std::path::PathBuf>,
    /// LTX (2.5, 2.3): the soundtrack of audio to video (`audio_input`) and the source of a retake
    /// (`video_input`).
    audio_input: Option<std::path::PathBuf>,
    video_input: Option<std::path::PathBuf>,
    /// LTX-2.3's IC-LoRA: the reference videos (`video_conditioning`, with their strengths) and
    /// the attention mask video (`conditioning_attention_mask`).
    video_conditioning: Vec<(std::path::PathBuf, f32)>,
    attention_mask: Option<std::path::PathBuf>,
    /// DubIt's video (`dubit`).
    dubit: Option<std::path::PathBuf>,
    /// Non-media fields of the request (LTX reads its own: `fps`, `one_stage`,
    /// `temporal_upscale`, `audio`, `eta`, `sigmas`, `stage2_sigmas`, `noise`, `strength`).
    fields: Value,
    _temp: TempFiles,
}

fn parse_size(sz: &str) -> ApiResult<(usize, usize)> {
    let (w, h) = sz
        .split_once(['x', 'X'])
        .and_then(|(w, h)| Some((w.trim().parse().ok()?, h.trim().parse().ok()?)))
        .ok_or_else(|| ApiError::bad(format!("size {sz:?}: expected WIDTHxHEIGHT")).param("size"))?;
    if !(32..=4096).contains(&w) || !(32..=4096).contains(&h) || w % 32 != 0 || h % 32 != 0 {
        return Err(ApiError::bad("size: each side a multiple of 32, between 32 and 4096").param("size"));
    }
    Ok((w, h))
}

impl Request {
    fn parse(api: &Api, req: &ApiRequest) -> ApiResult<Self> {
        let mut temp = TempFiles::default();
        let multipart_body = req.content_type.as_deref().is_some_and(|c| c.starts_with("multipart/"));
        // Fields as JSON values, media as local files.
        let (mut audio_input, mut video_input) = (None, None);
        let (mut conditioning, mut attention_mask, mut dubit) = (Vec::new(), None, None);
        // (Multipart: the `video_conditioning_strength` field, one value or a comma list.)
        let mut conditioning_strengths: Vec<f32> = Vec::new();
        let (fields, first, last, refs) = if multipart_body {
            let parts = multipart(req.content_type.as_deref(), &req.body)?;
            let mut fields = serde_json::Map::new();
            let (mut first, mut last, mut refs) = (None, None, Vec::new());
            for p in &parts {
                let ext = || extension(&p.data, p.content_type.as_deref(), p.filename.as_deref());
                match p.name.as_str() {
                    "input_reference" | "first_frame" | "image" => first = Some(media_part(api, p, &ext(), &mut temp)?),
                    "last_frame" => last = Some(media_part(api, p, &ext(), &mut temp)?),
                    "references" | "references[]" | "reference" | "reference[]" => refs.push(media_part(api, p, &ext(), &mut temp)?),
                    "audio_input" => audio_input = Some(media_part(api, p, &ext(), &mut temp)?),
                    "video_input" => video_input = Some(media_part(api, p, &ext(), &mut temp)?),
                    "video_conditioning" | "video_conditioning[]" => conditioning.push(media_part(api, p, &ext(), &mut temp)?),
                    "conditioning_attention_mask" => attention_mask = Some(media_part(api, p, &ext(), &mut temp)?),
                    "dubit" => dubit = Some(media_part(api, p, &ext(), &mut temp)?),
                    name => {
                        fields.insert(name.to_string(), Value::String(p.text()));
                    }
                }
            }
            (Value::Object(fields), first, last, refs)
        } else {
            let mut v = super::json_body(req)?;
            let url = |k: &'static str| -> ApiResult<Option<&str>> {
                match v.get(k) {
                    None | Some(Value::Null) => Ok(None),
                    Some(Value::String(s)) => Ok(Some(s)),
                    // OpenAI's image references: {"image_url": "..."} or {"url": "..."}.
                    Some(Value::Object(o)) => Ok(o
                        .get("image_url")
                        .or_else(|| o.get("url"))
                        .and_then(|u| u.as_str().or_else(|| u.get("url").and_then(Value::as_str)))),
                    Some(_) => Err(ApiError::bad(format!("{k}: a data: or http(s):// URL")).param(k)),
                }
            };
            let first = match url("input_reference")?.or(url("first_frame")?) {
                Some(u) => Some(to_file(api, u, &mut temp)?),
                None => None,
            };
            let last = match url("last_frame")? {
                Some(u) => Some(to_file(api, u, &mut temp)?),
                None => None,
            };
            if let Some(u) = url("audio_input")? {
                audio_input = Some(to_file(api, u, &mut temp)?);
            }
            if let Some(u) = url("video_input")? {
                video_input = Some(to_file(api, u, &mut temp)?);
            }
            if let Some(u) = url("conditioning_attention_mask")? {
                attention_mask = Some(to_file(api, u, &mut temp)?);
            }
            if let Some(u) = url("dubit")? {
                dubit = Some(to_file(api, u, &mut temp)?);
            }
            // IC-LoRA's references: a URL, or an array of URLs or `{"url", "strength"}` objects.
            let entries = match v.get("video_conditioning") {
                None | Some(Value::Null) => &[][..],
                Some(Value::Array(a)) => a.as_slice(),
                Some(x) => std::slice::from_ref(x),
            };
            for e in entries {
                let bad = || {
                    ApiError::bad("video_conditioning: data: or http(s):// URLs, or {\"url\", \"strength\"} objects")
                        .param("video_conditioning")
                };
                let u = e.as_str().or_else(|| e.get("url").and_then(Value::as_str)).ok_or_else(bad)?;
                let st = match e.get("strength") {
                    None | Some(Value::Null) => 1.0,
                    Some(x) => x.as_f64().ok_or_else(bad)? as f32,
                };
                conditioning_strengths.push(st);
                conditioning.push(to_file(api, u, &mut temp)?);
            }
            let mut refs = Vec::new();
            match v.get("references") {
                None | Some(Value::Null) => {}
                Some(Value::Array(a)) => {
                    for r in a {
                        let u = r
                            .as_str()
                            .or_else(|| r.get("url").and_then(Value::as_str))
                            .ok_or_else(|| ApiError::bad("references: an array of data: or http(s):// URLs").param("references"))?;
                        refs.push(to_file(api, u, &mut temp)?);
                    }
                }
                Some(_) => return Err(ApiError::bad("references: an array of URLs").param("references")),
            }
            // The temp files now own the inputs. A queued job needs the
            // remaining options, but no copies of the data URLs.
            let fields = v.as_object_mut().unwrap();
            for key in [
                "input_reference",
                "first_frame",
                "last_frame",
                "audio_input",
                "video_input",
                "conditioning_attention_mask",
                "dubit",
                "video_conditioning",
                "references",
            ] {
                fields.remove(key);
            }
            (v, first, last, refs)
        };
        let s = |k: &str| fields.get(k).and_then(|v| v.as_str().map(str::to_string));
        let num = |k: &'static str| -> ApiResult<Option<f64>> {
            match fields.get(k) {
                None | Some(Value::Null) => Ok(None),
                Some(Value::Number(n)) => Ok(n.as_f64()),
                Some(Value::String(t)) if t.trim().is_empty() => Ok(None),
                Some(Value::String(t)) => t
                    .trim()
                    .parse()
                    .map(Some)
                    .map_err(|_| ApiError::bad(format!("{k} must be a number")).param(k)),
                Some(_) => Err(ApiError::bad(format!("{k} must be a number")).param(k)),
            }
        };
        let model = s("model")
            .filter(|m| !m.is_empty())
            .ok_or_else(|| ApiError::bad("model is required").param("model"))?;
        let prompt = if api.joi(&model).is_some() {
            match fields.get("prompt") {
                None | Some(Value::Null) => String::new(),
                Some(Value::String(s)) => s.clone(),
                _ => return Err(ApiError::bad("prompt must be a string").param("prompt")),
            }
        } else {
            s("prompt")
                .filter(|m| !m.trim().is_empty())
                .ok_or_else(|| ApiError::bad("prompt is required").param("prompt"))?
        };
        let seconds = num("seconds")?;
        if let Some(sec) = seconds
            && !(0.1..=60.0).contains(&sec)
        {
            return Err(ApiError::bad("seconds must be between 0.1 and 60").param("seconds"));
        }
        let frames = num("frames")?.map(|f| f as usize);
        if frames.is_some_and(|f| !(1..=1441).contains(&f)) {
            return Err(ApiError::bad("frames must be between 1 and 1441").param("frames"));
        }
        let steps = num("steps")?.or(num("num_inference_steps")?).map(|v| v as usize);
        if steps.is_some_and(|v| !(2..=200).contains(&v)) {
            return Err(ApiError::bad("steps must be between 2 and 200").param("steps"));
        }
        let size = match s("size").as_deref() {
            None | Some("") | Some("auto") => None,
            Some(sz) => Some(parse_size(sz)?),
        };
        let format = match s("response_format").or_else(|| s("format")).as_deref() {
            None | Some("") => crate::minimax_h3::video::VideoFormat::Mp4,
            Some(f) => crate::minimax_h3::video::VideoFormat::parse(f)
                .ok_or_else(|| ApiError::bad(format!("response_format {f:?}: mp4, webm or avi")).param("response_format"))?,
        };
        if !refs.is_empty() && (first.is_some() || last.is_some()) {
            return Err(ApiError::bad("references (ref2va) and first / last frames (fl2va) are different tasks").param("references"));
        }
        if refs.len() > crate::minimax_h3::ref2va::MAX_REFERENCES {
            return Err(ApiError::bad(format!("at most {} references", crate::minimax_h3::ref2va::MAX_REFERENCES)).param("references"));
        }
        if multipart_body && let Some(v) = s("video_conditioning_strength") {
            conditioning_strengths = v
                .split(',')
                .map(|x| x.trim().parse::<f32>())
                .collect::<Result<_, _>>()
                .map_err(|_| ApiError::bad("video_conditioning_strength: numbers").param("video_conditioning_strength"))?;
        }
        let strength_of = |i: usize| match conditioning_strengths.len() {
            0 => 1.0,
            1 => conditioning_strengths[0],
            _ => conditioning_strengths.get(i).copied().unwrap_or(1.0),
        };
        if conditioning_strengths.len() > 1 && conditioning_strengths.len() != conditioning.len() {
            return Err(ApiError::bad("video_conditioning_strength: one value, or one per reference").param("video_conditioning_strength"));
        }
        if (0..conditioning.len()).any(|i| !(0.0..=1.0).contains(&strength_of(i))) {
            return Err(ApiError::bad("video_conditioning: each strength in [0, 1]").param("video_conditioning"));
        }
        let video_conditioning: Vec<(std::path::PathBuf, f32)> =
            conditioning.into_iter().enumerate().map(|(i, f)| (f, strength_of(i))).collect();
        let (guidance, still_prompt) = crate::minimax_h3::video::guidance_fields(&|k| crate::minimax_h3::video::json_field(fields.get(k)))
            .map_err(|e| ApiError::bad(format!("{e:#}")))?;
        #[cfg(not(feature = "media"))]
        num("ref_image_edge")?;
        Ok(Self {
            model,
            prompt,
            frames,
            seconds,
            size,
            steps,
            seed: super::media::parse_seed(fields.get("seed").filter(|v| !v.as_str().is_some_and(|s| s.trim().is_empty())))?,
            #[cfg(feature = "media")]
            ref_image_edge: num("ref_image_edge")?.map(|v| v as usize),
            guidance,
            still_prompt,
            format,
            first,
            last,
            refs,
            audio_input,
            video_input,
            video_conditioning,
            attention_mask,
            dubit,
            fields,
            _temp: temp,
        })
    }
}

/// A media part of a form: an uploaded file, or a text field holding a URL.
fn media_part(api: &Api, p: &super::media::Part, ext: &str, temp: &mut TempFiles) -> ApiResult<std::path::PathBuf> {
    if p.filename.is_none() {
        let t = p.text();
        if !t.is_empty() && !t.contains('\n') && t.len() < 1 << 20 && (t.starts_with("data:") || t.contains("://")) {
            return to_file(api, &t, temp);
        }
    }
    if p.data.is_empty() {
        return Err(ApiError::bad(format!("{}: an empty file", p.name)));
    }
    temp.write(&p.data, ext)
}

/// `POST /v1/videos`: checks the request, starts the job and answers with it.
pub(super) fn create(api: &Arc<Api>, req: &ApiRequest) -> ApiResult<Output> {
    if let Some(to) = cluster::videos::worker(api, req) {
        let output = cluster::videos::relay(api, req, &to, "")?;
        if let Output::Full(r) = &output
            && r.status == 200
            && let Ok(job) = serde_json::from_slice::<Value>(&r.body)
            && let Some(id) = job["id"].as_str()
            && cluster::videos::origin(id) == Some(to.as_str())
        {
            let mut recent = lock(&api.videos.remote);
            if recent.len() >= KEEP_JOBS {
                recent.remove(0);
            }
            recent.push((keys::hash_of(req.bearer()), id.to_string()));
        }
        return Ok(output);
    }
    create_local(api, req, keys::hash_of(req.bearer()))
}

pub(super) fn create_local(api: &Arc<Api>, req: &ApiRequest, owner: [u8; 32]) -> ApiResult<Output> {
    let mut r = Request::parse(api, req)?;
    let callback = api.callbacks.take(&mut r.fields)?;
    api.models.check(&r.model, Kind::Video)?;
    let joi = api.joi(&r.model);
    if joi.is_some() {
        if r.first.is_none() {
            return Err(ApiError::bad("Joi requires one portrait in first_frame or input_reference").param("first_frame"));
        }
        if r.audio_input.is_some() && r.seconds.is_some() {
            return Err(ApiError::bad("For Joi the speech sets the duration. Use seconds only without audio_input.").param("seconds"));
        }
        if r.last.is_some()
            || !r.refs.is_empty()
            || r.video_input.is_some()
            || !r.video_conditioning.is_empty()
            || r.attention_mask.is_some()
            || r.dubit.is_some()
            || r.size.is_some()
            || r.frames.is_some()
            || r.steps.is_some()
            || r.seed.is_some()
            || r.guidance.is_some()
            || r.still_prompt.is_some()
            || !matches!(r.format, crate::minimax_h3::video::VideoFormat::Mp4)
        {
            return Err(ApiError::bad(
                "Joi takes a portrait, optional audio_input or seconds, and an optional prompt. Its local service chooses the settings and writes MP4.",
            ));
        }
    } else if crate::joi::is_repo(&api.models.find(&r.model)?.spec.source) {
        return Err(ApiError::bad(crate::joi::STATUS).param("model"));
    }
    #[cfg(feature = "media")]
    let magi_seconds = if magi::is_source(&api.models.find(&r.model)?.spec.source) {
        let params = magi::params(&r)?;
        r.seed = Some(params.seed);
        Some(f64::from(params.seconds))
    } else {
        None
    };
    #[cfg(not(feature = "media"))]
    let magi_seconds = None;
    let seconds = r
        .seconds
        .or(magi_seconds)
        .or(r.frames.map(|f| f as f64 / crate::minimax_h3::video::FPS as f64))
        .unwrap_or(if joi.is_some() { 5.0 } else { 124.0 / 24.0 });
    #[cfg(feature = "media")]
    let avatar_frames = if avatar::is_source(&api.models.find(&r.model)?.spec.source) {
        Some(avatar::check(&r)?)
    } else {
        None
    };
    #[cfg(not(feature = "media"))]
    let avatar_frames = None::<usize>;
    // Resolve once on the worker, before reporting a queued job. LongCat
    // defaults to 42, MAGI uses its own pipeline defaults above, and Joi
    // chooses settings in its external runtime.
    if joi.is_none() && r.seed.is_none() {
        r.seed = Some(if avatar_frames.is_some() { 42 } else { super::media::random_seed() });
    }
    let node_id = api.cluster.node_id();
    let job = Arc::new(Job {
        id: cluster::videos::new_id(api),
        owner,
        model: r.model.clone(),
        prompt: r.prompt.clone(),
        created_at: now(),
        seconds,
        requested_size: r.size,
        requested_steps: r.steps,
        seed: r.seed,
        node: super::web::hostname().unwrap_or_else(|| node_id.chars().take(8).collect()),
        node_id,
        cancel: Arc::new(AtomicBool::new(false)),
        receipt: callback.as_ref().map(|t| t.receipt.clone()),
        st: Mutex::new(State {
            status: "queued",
            stage: "queued",
            progress: 0.0,
            step: 0,
            steps: 0,
            download: None,
            error: None,
            started: None,
            finished: None,
            completed_at: None,
            size: None,
            frames: avatar_frames,
            fps: avatar_frames.map(|_| crate::longcat_avatar::FPS as f64),
            has_audio: false,
            files: Files::default(),
        }),
    });
    api.videos.prune();
    lock(&api.videos.jobs).push(job.clone());
    // As created: the job may have moved on by the time the thread below has started.
    let created = job.to_json();
    let (api2, j) = (api.clone(), job.clone());
    // (A user key's job fetches nothing, on its own thread as on the request's.)
    let no_fetch = super::keys::no_fetch_now();
    std::thread::Builder::new()
        .name("oxinfer-video".into())
        .spawn(move || {
            let log = api2.opts.log;
            if log {
                eprintln!("[video {}: {}]", j.id, j.model);
            }
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                super::keys::no_fetch_if(no_fetch, || run(&api2, &j, r))
            }))
            .unwrap_or_else(|panic| Err(super::panic_error(panic)));
            let cancelled = j.cancel.load(Ordering::Relaxed);
            j.set(|s| {
                s.finished = Some(Instant::now());
                match &r {
                    Ok(()) => {
                        s.status = "completed";
                        s.stage = "completed";
                        s.progress = 100.0;
                        s.completed_at = Some(now());
                    }
                    Err(_) if cancelled => {
                        s.status = "cancelled";
                        s.stage = "cancelled";
                        s.error = Some("cancelled".into());
                    }
                    Err(e) => {
                        s.status = "failed";
                        s.stage = "failed";
                        s.error = Some(e.message.clone());
                    }
                }
            });
            if let Some(ticket) = callback {
                let status = lock(&j.st).status;
                ticket.finish("video", &j.id, status);
            }
            if log {
                match &r {
                    Ok(()) => eprintln!("[video {}: done]", j.id),
                    Err(e) => eprintln!("[video {}: {}]", j.id, e.message),
                }
            }
        })
        .map_err(|e| {
            lock(&api.videos.jobs).retain(|j| !Arc::ptr_eq(j, &job));
            ApiError::internal(e.into())
        })?;
    Ok(Output::Full(ApiResponse::json(200, &created)))
}

/// The job's work, on its own thread.
fn run(api: &Api, j: &Job, r: Request) -> ApiResult<()> {
    if let Some(port) = api.joi(&r.model) {
        let cancel = j.cancel.clone();
        let video = super::peer::joi::generate(
            port,
            r.first.as_deref().ok_or_else(|| ApiError::bad("missing portrait"))?,
            r.audio_input.as_deref(),
            &r.prompt,
            r.seconds,
            Arc::new(move || cancel.load(Ordering::Relaxed)),
            |stage, frames| {
                j.set(|s| {
                    s.started.get_or_insert_with(Instant::now);
                    s.status = "in_progress";
                    s.stage = stage;
                    s.frames = frames;
                    s.fps = Some(24.0);
                    s.progress = match stage {
                        "preparing" => 2.,
                        "generating" => 25.,
                        _ => 95.,
                    };
                })
            },
        )?;
        if j.cancel.load(Ordering::Relaxed) {
            return Err(ApiError::new(499, "cancelled"));
        }
        j.set(|s| {
            s.has_audio = r.audio_input.is_some();
            s.files.video = Some((video, "video/mp4"));
        });
        return Ok(());
    }
    let cancelled = || j.cancel.load(Ordering::Relaxed);
    let mut last = Instant::now() - Duration::from_secs(1);
    let mut on = |st: &Stage| {
        j.set(|s| match st {
            Stage::Waiting => s.stage = "waiting",
            Stage::Loading => {
                s.stage = "loading";
                s.status = "in_progress";
                s.download = None;
            }
            Stage::Downloading {
                file,
                index,
                count,
                done,
                total,
            } => {
                if last.elapsed() < Duration::from_millis(200) && total.is_none_or(|t| *done < t) {
                    return;
                }
                last = Instant::now();
                s.stage = "downloading";
                s.status = "in_progress";
                s.download = Some(json!({"file": file, "index": index, "count": count, "done": done, "total": total}));
            }
            Stage::Prompt { .. } => {}
        });
        !cancelled()
    };
    let mut lease = api.models.acquire_with(&r.model, Kind::Video, Some(&mut on))?;
    if cancelled() {
        return Err(ApiError::new(499, "cancelled"));
    }
    let Loaded::Video(m) = lease.model() else { unreachable!() };
    let video = match m {
        VideoModel::H3 { pipe, steps } => run_h3(j, &r, pipe, *steps)?,
        VideoModel::Ltx(l) => run_ltx(j, &r, l)?,
        #[cfg(feature = "media")]
        VideoModel::Avatar(model) => avatar::run(j, &r, model)?,
        #[cfg(feature = "media")]
        VideoModel::Magi(model) => magi::run(j, &r, model)?,
    };
    let format = r.format;
    drop(lease);
    drop(r);
    finish(j, video, format)
}

fn run_h3(
    j: &Job,
    r: &Request,
    pipe: &crate::minimax_h3::video::VideoPipeline,
    steps: Option<usize>,
) -> ApiResult<crate::minimax_h3::video::Video> {
    j.set(|s| {
        s.status = "in_progress";
        s.stage = "generating";
        s.started = Some(Instant::now());
        s.download = None;
        s.progress = 2.0;
    });
    let mut p = crate::minimax_h3::video::VideoParams::new(&r.prompt);
    p.size = r.size;
    if let Some(f) = r.frames {
        p.frames = f;
    } else if let Some(sec) = r.seconds {
        p.frames = (sec * crate::minimax_h3::video::FPS as f64).round().max(1.0) as usize;
    }
    if let Some(s) = r.steps.or(steps) {
        p.steps = s;
    }
    p.seed = r.seed.unwrap_or(p.seed);
    p.cancel = Some(j.cancel.clone());
    p.guidance = r.guidance.clone();
    p.still_prompt = r.still_prompt.clone();
    let bad = |e: anyhow::Error| ApiError::bad(format!("{e:#}"));
    #[cfg(feature = "media")]
    let load_image = |f: &std::path::Path| crate::minimax_h3::encode::load_image(f).map_err(bad);
    #[cfg(not(feature = "media"))]
    let load_image = |_: &std::path::Path| -> ApiResult<crate::sd::Image> {
        Err(ApiError::bad("built without the `media` feature: images cannot be decoded"))
    };
    if let Some(f) = &r.first {
        p.first = Some(load_image(f)?);
    }
    if let Some(f) = &r.last {
        p.last = Some(load_image(f)?);
    }
    let (h, w, frames, _) = pipe.geometry(&p).map_err(bad)?;
    j.set(|s| {
        s.size = Some((w, h));
        s.frames = Some(frames);
        s.steps = p.steps.saturating_sub(1);
        s.has_audio = pipe.audio_vae.is_some();
    });
    let mut progress = |i: usize, n: usize| {
        j.set(|s| {
            s.step = i;
            s.steps = n;
            s.progress = 2.0 + 88.0 * i as f64 / n.max(1) as f64;
            if i == n {
                s.stage = "decoding";
            }
        })
    };
    let fail = |e: anyhow::Error| {
        if j.cancel.load(Ordering::Relaxed) {
            ApiError::new(499, "cancelled")
        } else {
            ApiError::internal(e)
        }
    };
    let video = if r.refs.is_empty() {
        pipe.generate(&p, None, &mut progress).map_err(fail)?
    } else {
        #[cfg(feature = "media")]
        {
            use crate::minimax_h3::ref2va::{RefOptions, normalize};
            let inputs = r
                .refs
                .iter()
                .map(|f| crate::minimax_h3::encode::load_reference(f))
                .collect::<anyhow::Result<Vec<_>>>()
                .map_err(bad)?;
            let mut o = RefOptions {
                short_edge: p.short_edge,
                max_pixels: p.max_pixels,
                ..Default::default()
            };
            if let Some(e) = r.ref_image_edge {
                o.image_short_edge = e;
            }
            let rate = pipe.audio_vae.as_ref().map_or(32000, |a| a.cfg.sampling_rate);
            let refs = normalize(inputs, frames, rate, &o).map_err(bad)?;
            pipe.generate_ref(&p, &refs, None, &mut progress).map_err(fail)?
        }
        #[cfg(not(feature = "media"))]
        return Err(ApiError::bad("built without the `media` feature: references cannot be decoded"));
    };
    Ok(video)
}

/// An LTX job (LTX-2.5, LTX-2.3): the request's fields as [`crate::ltx::api::params_from_json`] reads them.
fn run_ltx(j: &Job, r: &Request, pipe: &crate::ltx::Pipeline) -> ApiResult<crate::minimax_h3::video::Video> {
    let cancelled = || j.cancel.load(Ordering::Relaxed);
    let bad = |e: anyhow::Error| ApiError::bad(format!("{e:#}"));
    let mut o = r.fields.clone();
    o["prompt"] = Value::String(r.prompt.clone());
    if let Some((w, h)) = r.size {
        o["size"] = Value::String(format!("{w}x{h}"));
    }
    let mut p = crate::ltx::api::params_from_json(&o).map_err(bad)?;
    if let Some(f) = r.frames {
        p.frames = Some(f);
    } else if let Some(sec) = r.seconds {
        p.frames = Some((sec * p.fps as f64).round().max(1.0) as usize);
    }
    p.seed = r.seed.unwrap_or(p.seed);
    p.cancel = Some(j.cancel.clone());
    let mut imgs = Vec::new();
    if let Some(f) = &r.first {
        imgs.push((f.clone(), Some(0), p.images.first().map_or(1.0, |i| i.strength)));
    }
    if let Some(f) = &r.last {
        imgs.push((f.clone(), None, 1.0));
    }
    #[cfg(feature = "media")]
    let load = |f: &std::path::Path| crate::minimax_h3::encode::load_image(f);
    #[cfg(not(feature = "media"))]
    let load = |_: &std::path::Path| -> anyhow::Result<crate::sd::Image> {
        anyhow::bail!("built without the `media` feature: images cannot be decoded")
    };
    crate::ltx::api::add_images(&mut p, imgs, &load).map_err(bad)?;
    // Media only from the request's own files (never a path the client names).
    let path = |f: &Option<std::path::PathBuf>| f.as_ref().map_or(Value::Null, |f| Value::String(f.to_string_lossy().into_owned()));
    o["audio_input"] = path(&r.audio_input);
    o["video_input"] = path(&r.video_input);
    o["conditioning_attention_mask"] = path(&r.attention_mask);
    o["dubit"] = path(&r.dubit);
    o["video_conditioning"] = Value::Array(
        r.video_conditioning
            .iter()
            .map(|(f, st)| serde_json::json!({"path": f.to_string_lossy(), "strength": st}))
            .collect(),
    );
    crate::ltx::api::add_media(&mut p, &o).map_err(bad)?;
    j.set(|s| {
        s.status = "in_progress";
        s.stage = "generating";
        s.started = Some(Instant::now());
        s.download = None;
        s.progress = 2.0;
        s.size = Some((p.width, p.height));
        s.fps = Some(p.fps as f64);
    });
    // Progress: the text encoder, then the stages' steps (2 to 90 %), then the decoders.
    let mut progress = |stage: &str, i: usize, n: usize| {
        j.set(|s| {
            let (lo, hi) = match stage {
                "stage 1" => (2.0, 60.0),
                "stage 2" => (60.0, 85.0),
                "temporal" => (85.0, 90.0),
                _ => (90.0, 95.0),
            };
            s.step = i;
            s.steps = n;
            s.stage = if stage == "vae" { "decoding" } else { "generating" };
            s.progress = lo + (hi - lo) * i as f64 / n.max(1) as f64;
        })
    };
    let video = pipe.generate(&p, &mut progress).map_err(|e| {
        if cancelled() {
            ApiError::new(499, "cancelled")
        } else {
            ApiError::internal(e)
        }
    })?;
    j.set(|s| {
        s.size = Some((video.width, video.height));
        s.frames = Some(video.frames.len());
        s.fps = Some(video.fps_f64());
    });
    Ok(video)
}

/// The job's files from its video.
fn finish(j: &Job, video: crate::minimax_h3::video::Video, format: crate::minimax_h3::video::VideoFormat) -> ApiResult<()> {
    let _ = format;
    j.set(|s| {
        s.stage = "encoding";
        s.progress = 95.0;
        s.has_audio = video.audio.as_ref().is_some_and(|a| !a.is_empty());
    });
    // Audio alone (LTX-2.5's text to audio): the WAV only.
    #[cfg(feature = "media")]
    let encoded = if video.frames.is_empty() {
        None
    } else {
        let bytes = crate::minimax_h3::encode::encode_video(&video, format).map_err(ApiError::internal)?;
        Some((bytes, format.mime()))
    };
    let files = Files {
        wav: video.audio.as_ref().filter(|a| !a.is_empty()).map(|a| a.to_wav()),
        thumbnail: video.frames.first().map(|f| crate::png::encode_rgb(video.width, video.height, f)),
        #[cfg(feature = "media")]
        video: encoded,
        #[cfg(not(feature = "media"))]
        video: None,
    };
    j.set(|s| s.files = files);
    Ok(())
}

pub(super) fn local_jobs(api: &Api, owner: [u8; 32]) -> Vec<Value> {
    api.videos.prune();
    lock(&api.videos.jobs)
        .iter()
        .filter(|j| j.owner == owner)
        .map(|j| j.to_json())
        .collect()
}

/// `GET /v1/videos`: newest first (`limit`, `after`, `order=asc|desc`).
pub(super) fn list(api: &Api, req: &ApiRequest) -> ApiResult<Output> {
    let owner = keys::hash_of(req.bearer());
    let mut jobs = local_jobs(api, owner);
    // One lookup per worker, outside the lock. An unavailable worker does
    // not prevent the client seeing its local jobs or another worker's jobs.
    let mut workers = std::collections::BTreeMap::<String, Vec<String>>::new();
    for (who, id) in lock(&api.videos.remote).iter() {
        if *who == owner
            && let Some(to) = cluster::videos::origin(id)
        {
            workers.entry(to.to_string()).or_default().push(id.clone());
        }
    }
    for (to, ids) in workers {
        if let Ok(Output::Full(r)) = cluster::videos::relay(api, req, &to, "")
            && r.status == 200
            && let Ok(rows) = serde_json::from_slice::<Vec<Value>>(&r.body)
        {
            jobs.extend(rows.into_iter().filter(|row| ids.iter().any(|id| row["id"] == *id)));
        }
    }
    jobs.sort_by_key(|j| j["created_at"].as_u64());
    if req.query_param("order").as_deref() != Some("asc") {
        jobs.reverse();
    }
    if let Some(after) = req.query_param("after")
        && let Some(i) = jobs.iter().position(|j| j["id"] == after)
    {
        jobs.drain(..=i);
    }
    let limit = req
        .query_param("limit")
        .and_then(|l| l.parse().ok())
        .unwrap_or(100usize)
        .clamp(1, 100);
    let more = jobs.len() > limit;
    jobs.truncate(limit);
    Ok(Output::Full(ApiResponse::json(
        200,
        &json!({
            "object": "list", "data": jobs, "has_more": more,
            "first_id": jobs.first().map(|j| &j["id"]), "last_id": jobs.last().map(|j| &j["id"]),
        }),
    )))
}

/// `/v1/videos/{id}...`.
pub(super) fn route(api: &Arc<Api>, req: &ApiRequest, rest: &str) -> ApiResult<Output> {
    if let Some(to) = cluster::videos::origin(rest)
        && cluster::files::node(api).is_some_and(|here| to != here)
    {
        return cluster::videos::relay(api, req, to, rest);
    }
    local(api, req, rest, keys::hash_of(req.bearer()))
}

pub(super) fn local(api: &Arc<Api>, req: &ApiRequest, rest: &str, owner: [u8; 32]) -> ApiResult<Output> {
    let find = |id: &str| {
        let job = api.videos.find(id)?;
        if job.owner != owner {
            return Err(ApiError::new(404, format!("no video {id:?}")).code("video_not_found"));
        }
        Ok(job)
    };
    let get = req.method.eq_ignore_ascii_case("GET") || req.method.eq_ignore_ascii_case("HEAD");
    let post = req.method.eq_ignore_ascii_case("POST");
    let delete = req.method.eq_ignore_ascii_case("DELETE");
    let segs: Vec<&str> = rest.split('/').collect();
    let wrong = || ApiError::new(405, format!("{} is not allowed on {}", req.method, req.path));
    match segs.as_slice() {
        [id] if get => Ok(Output::Full(ApiResponse::json(200, &find(id)?.to_json()))),
        [id] if delete => {
            let j = find(id)?;
            j.cancel.store(true, Ordering::Relaxed);
            lock(&api.videos.jobs).retain(|x| x.id != j.id);
            Ok(Output::Full(ApiResponse::json(
                200,
                &json!({"id": j.id, "object": "video.deleted", "deleted": true}),
            )))
        }
        [id, "cancel"] if post => {
            let j = find(id)?;
            if j.running() {
                j.cancel.store(true, Ordering::Relaxed);
                // A job still waiting for the model stops at its next report; say so now.
                j.set(|s| {
                    if s.status == "queued" || s.stage == "waiting" {
                        s.stage = "cancelling";
                    }
                });
            }
            Ok(Output::Full(ApiResponse::json(200, &j.to_json())))
        }
        [id, "events"] if get => {
            let j = find(id)?;
            Ok(Output::Stream {
                content_type: "text/event-stream".into(),
                producer: Box::new(move |sink| {
                    let mut last = String::new();
                    loop {
                        let running = j.running();
                        let v = j.to_json().to_string();
                        if v != last {
                            if !sink(format!("event: video\ndata: {v}\n\n").as_bytes()) {
                                return;
                            }
                            last = v;
                        } else if !sink(b": waiting\n\n") {
                            return;
                        }
                        if !running {
                            return;
                        }
                        std::thread::sleep(Duration::from_millis(500));
                    }
                }),
            })
        }
        [id, "content"] if get => {
            let j = find(id)?;
            let variant = req.query_param("variant").unwrap_or_else(|| "video".into());
            let s = lock(&j.st);
            if s.status != "completed" {
                return Err(ApiError::new(
                    409,
                    format!("video {id} is {}: its content is ready once it is completed", s.status),
                )
                .code("video_not_ready"));
            }
            let (bytes, ct, what) = match variant.as_str() {
                "video" => (
                    s.files.video.as_ref().map(|v| &v.0),
                    s.files.video.as_ref().map_or("video/mp4", |v| v.1),
                    "a video file (built without the `media` feature, or expired)",
                ),
                "audio" | "wav" => (
                    s.files.wav.as_ref(),
                    "audio/wav",
                    "a soundtrack (the model has no audio VAE, or it expired)",
                ),
                "thumbnail" | "png" => (s.files.thumbnail.as_ref(), "image/png", "a thumbnail (expired)"),
                v => return Err(ApiError::bad(format!("variant {v:?}: video, audio or thumbnail")).param("variant")),
            };
            let b = bytes.ok_or_else(|| ApiError::new(404, format!("video {id} has no {what}")))?;
            Ok(Output::Full(ApiResponse {
                status: 200,
                content_type: ct.into(),
                body: b.clone(),
            }))
        }
        [_] | [_, "cancel" | "events" | "content"] => Err(wrong()),
        _ => Err(ApiError::new(404, format!("unknown endpoint {}", req.path))),
    }
}
