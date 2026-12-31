//! LongCat-Video-Avatar jobs. Keep the encoder outputs for the last prompt
//! and soundtrack on each loaded model. Changing either need not re-encode
//! the other one. No cache files, media bytes or paths survive an unload.

use super::{ApiError, ApiResult, Instant, Job, Ordering, Request};
use crate::longcat_avatar::pipeline::{COND_FRAMES, Conditioning, SPEECH_RATE};
use crate::longcat_avatar::{self as avatar, AvatarParams, AvatarPipeline, FPS, Sources, Stage};
use crate::minimax_h3::video::{Soundtrack, Video};
use crate::model::Quant;
use crate::platform::{DevicePref, GpuKind};
use crate::server::ModelSpec;
use anyhow::{Context, Result, bail};
use purecrypto::hash::{Digest, Sha256};
use std::path::Path;

pub(in crate::server) fn is_source(source: &str) -> bool {
    source.eq_ignore_ascii_case(avatar::AVATAR_REPO) || (Path::new(source).is_dir() && avatar::is_avatar(Path::new(source)))
}

pub(in crate::server) fn int8(spec: &ModelSpec) -> bool {
    match spec.option("transformer") {
        Some("base_model_int8") => true,
        Some("base_model") => false,
        _ if spec.option("preset") == Some("longcat-avatar") => false,
        _ if spec.option("preset") == Some("longcat-avatar-int8") => true,
        _ => !Path::new(&spec.source).join("base_model/config.json").is_file(),
    }
}

pub(in crate::server) fn cached(spec: &ModelSpec, cache: Option<&Path>) -> Option<Sources> {
    avatar::cached(&spec.source, spec.option("avatar_base"), int8(spec), cache)
}

fn options(spec: &ModelSpec) -> Result<(Quant, DevicePref, bool)> {
    let mut quant = Quant::Bf16;
    let mut pref = DevicePref::Auto;
    let mut reuse = true;
    for (key, v) in &spec.options {
        match key.as_str() {
            k if ModelSpec::KEYS.contains(&k) => {}
            "preset" if matches!(v.as_str(), "longcat-avatar" | "longcat-avatar-int8") => {}
            "transformer" if matches!(v.as_str(), "base_model" | "base_model_int8") => {}
            "avatar_base" => {}
            "quant" | "text_quant" => quant = Quant::parse(v).context("LongCat text_quant: bf16, q8 or q4")?,
            "device" => {
                pref = match DevicePref::parse(v) {
                    Some(p @ (DevicePref::Cpu | DevicePref::Auto | DevicePref::Gpu(GpuKind::Cuda))) => p,
                    _ => bail!("LongCat avatar device: cpu, auto or cuda"),
                }
            }
            "avatar_cache" => reuse = crate::sd::parse_flag(key, v)?,
            _ => bail!("unsupported LongCat avatar option {key}={v}"),
        }
    }
    Ok((quant, pref, reuse))
}

pub(in crate::server) fn resolve(spec: &ModelSpec, cache: Option<&Path>) -> Result<Sources> {
    let (quant, _, _) = options(spec)?;
    avatar::resolve(&spec.source, spec.option("avatar_base"), int8(spec), quant, cache)
}

pub(in crate::server) struct Model {
    pipe: AvatarPipeline,
    cpu: bool,
    reuse: bool,
    text: Option<[u8; 32]>,
    audio: Option<[u8; 32]>,
    conditioning: Conditioning,
}

impl Model {
    pub(in crate::server) fn load(spec: &ModelSpec, cache: Option<&Path>) -> Result<Self> {
        let (_, device, reuse) = options(spec)?;
        let cpu = device == DevicePref::Cpu;
        if !cpu {
            crate::gpu::ensure(device)?;
        }
        let src = resolve(spec, cache)?;
        let _scope = crate::gpu::cpu_scope(cpu);
        Ok(Self {
            pipe: AvatarPipeline::load(&src)?,
            cpu,
            reuse,
            text: None,
            audio: None,
            conditioning: Conditioning::default(),
        })
    }

    fn prepare_cache(&mut self, p: &AvatarParams, frames: usize) {
        if !self.reuse {
            return;
        }
        let text = Sha256::digest(p.prompt.as_bytes());
        if self.text != Some(text) {
            self.text = Some(text);
            self.conditioning.text = None;
        }
        let mut h = Sha256::new();
        h.update(&frames.to_le_bytes());
        for track in &p.speech {
            h.update(&track.len().to_le_bytes());
            for chunk in track.chunks(1024) {
                let mut buffer = [0; 4096];
                for (dst, sample) in buffer.as_chunks_mut::<4>().0.iter_mut().zip(chunk) {
                    *dst = sample.to_le_bytes();
                }
                h.update(&buffer[..chunk.len() * 4]);
            }
        }
        let audio = h.finalize();
        if self.audio != Some(audio) {
            self.audio = Some(audio);
            self.conditioning.audio = None;
        }
    }
}

struct Layout {
    frames: usize,
    segments: usize,
    total: usize,
}

fn layout(r: &Request) -> ApiResult<Layout> {
    if r.audio_input.is_none() {
        return Err(ApiError::bad("LongCat avatar requires audio_input (speech)").param("audio_input"));
    }
    if r.last.is_some()
        || !r.refs.is_empty()
        || r.video_input.is_some()
        || !r.video_conditioning.is_empty()
        || r.attention_mask.is_some()
        || r.dubit.is_some()
        || r.guidance.is_some()
        || r.still_prompt.is_some()
    {
        return Err(ApiError::bad("LongCat avatar takes speech, a prompt and an optional first_frame"));
    }
    if r.first.is_some() && r.size.is_some() {
        return Err(ApiError::bad("The reference image sets the LongCat avatar canvas. Omit size.").param("size"));
    }
    if r.size.is_some_and(|(w, h)| w * h > 1280 * 768) {
        return Err(ApiError::bad("LongCat avatar size exceeds the 720p canvas").param("size"));
    }
    if r.steps.is_some_and(|s| s != 8) {
        return Err(ApiError::bad("The distilled LongCat avatar schedule takes 8 steps").param("steps"));
    }
    if r.seconds.is_some() && r.frames.is_some() {
        return Err(ApiError::bad("Use seconds or frames for a LongCat avatar clip").param("seconds"));
    }
    let frames = r
        .frames
        .or_else(|| r.seconds.map(|s| ((s * FPS as f64 - 1.) / 4.).round() as usize * 4 + 1))
        .unwrap_or(93);
    if !(5..=93).contains(&frames) || !(frames - 1).is_multiple_of(4) {
        return Err(
            ApiError::bad("A LongCat avatar clip has 4n+1 frames (5 to 93 at 25 fps). Use segments for longer videos.").param("frames"),
        );
    }
    let bad = || {
        ApiError::bad("segments must be a positive integer. A continuation needs more than 13 frames per clip, at most 1441 frames total.")
            .param("segments")
    };
    let segments = match r.fields.get("segments") {
        None | Some(serde_json::Value::Null) => 1,
        Some(serde_json::Value::String(s)) => s.parse::<usize>().map_err(|_| bad())?,
        Some(v) => v.as_u64().and_then(|n| usize::try_from(n).ok()).ok_or_else(bad)?,
    };
    if !(1..=1441).contains(&segments) || (segments > 1 && frames <= COND_FRAMES) {
        return Err(bad());
    }
    let total = frames + (segments - 1) * frames.saturating_sub(COND_FRAMES);
    if total > 1441 {
        return Err(bad());
    }
    Ok(Layout { frames, segments, total })
}

pub(super) fn check(r: &Request) -> ApiResult<usize> {
    Ok(layout(r)?.total)
}

pub(super) fn run(j: &Job, r: &Request, model: &mut Model) -> ApiResult<Video> {
    let Layout { frames, segments, total } = layout(r)?;
    let _scope = crate::gpu::cpu_scope(model.cpu);
    j.set(|s| {
        s.started = Some(Instant::now());
        s.status = "in_progress";
        s.download = None;
        s.stage = "preparing";
        s.fps = Some(FPS as f64);
        s.frames = Some(total);
        s.steps = 8 * segments;
        s.progress = 1.;
    });
    let speech = crate::media::Media::new()
        .decode_audio(r.audio_input.as_deref().unwrap())
        .map_err(|_| ApiError::bad("Cannot decode LongCat speech").param("audio_input"))?;
    let mono = |rate| {
        speech
            .to_mono(rate)
            .map_err(|_| ApiError::bad("Cannot resample LongCat speech").param("audio_input"))
    };
    let p = AvatarParams {
        prompt: r.prompt.clone(),
        image: r
            .first
            .as_deref()
            .map(crate::minimax_h3::encode::load_image)
            .transpose()
            .map_err(|_| ApiError::bad("Cannot decode LongCat portrait").param("first_frame"))?,
        speech: vec![mono(SPEECH_RATE)?],
        frames,
        segments,
        size: r.size,
        seed: r.seed.unwrap_or(42),
        cancel: Some(j.cancel.clone()),
        ..Default::default()
    };
    let canvas = model.pipe.canvas(&p).map_err(|e| ApiError::bad(e.to_string()))?;
    j.set(|s| s.size = Some(canvas));
    model.prepare_cache(&p, total);
    let mut report = |progress| {
        j.set(|s| {
            s.stage = match progress {
                Stage::Text => "text",
                Stage::Audio { .. } => "audio",
                Stage::Encode => "preparing",
                Stage::Step { segment, step, steps, .. } => {
                    s.step = (segment - 1) * steps + step;
                    s.progress = 5. + 88. * s.step as f64 / s.steps as f64;
                    "generating"
                }
                Stage::Decode { .. } => "decoding",
            }
        })
    };
    let clip = if model.reuse {
        model.pipe.generate_with(&p, &mut model.conditioning, &mut report)
    } else {
        model.pipe.generate(&p, &mut report)
    }
    .map_err(ApiError::internal)?;
    if j.cancel.load(Ordering::Relaxed) {
        return Err(ApiError::new(499, "cancelled"));
    }
    const RATE: usize = 48_000;
    let mut track = mono(RATE)?;
    track.resize(clip.frames.len() * RATE / FPS, 0.);
    track.iter_mut().for_each(|v| *v = v.clamp(-1., 1.));
    Ok(Video {
        width: clip.width,
        height: clip.height,
        frames: clip.frames,
        fps: FPS,
        rate: None,
        audio: Some(Soundtrack {
            sample_rate: RATE as u32,
            channels: vec![track.clone(), track],
        }),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::server::keys::tests::TempDir;

    #[test]
    fn separate_prompt_and_speech_cache_keys() {
        let root = TempDir::new("avatar-cache");
        let (avatar, _) = avatar::tiny::write_tiny_release(&root.0).unwrap();
        let spec = ModelSpec::parse(&format!("m={},device=cpu", avatar.display())).unwrap();
        let mut model = Model::load(&spec, None).unwrap();
        let mut p = AvatarParams {
            prompt: "a".into(),
            speech: vec![vec![0.125; 2049]],
            ..Default::default()
        };
        model.prepare_cache(&p, 9);
        model.conditioning.text = Some((vec![], None));
        model.conditioning.audio = Some((vec![], 0));
        p.seed += 1;
        model.prepare_cache(&p, 9);
        assert!(model.conditioning.text.is_some() && model.conditioning.audio.is_some());
        p.prompt = "b".into();
        model.prepare_cache(&p, 9);
        assert!(model.conditioning.text.is_none() && model.conditioning.audio.is_some());
        model.conditioning.text = Some((vec![], None));
        p.speech[0][2048] = 0.25;
        model.prepare_cache(&p, 9);
        assert!(model.conditioning.text.is_some() && model.conditioning.audio.is_none());
        model.conditioning.audio = Some((vec![], 0));
        model.prepare_cache(&p, 13);
        assert!(model.conditioning.audio.is_none());
    }
}
