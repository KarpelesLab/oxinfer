//! LTX (LTX-2.5, LTX-2.3) for the server and the C API: loading from a name with `KEY=VALUE`
//! options, and the generation parameters from a JSON object (the same fields everywhere).

use super::dit::Blocks;
use super::{FetchOptions, Guidance, GuidanceMode, ImageCond, Noise, Params, Pipeline, Variant, VideoVae};
use anyhow::{Context, Result, bail};
use std::path::{Path, PathBuf};

/// A part named in an option: a local path or `org/name/path/in/repo.safetensors`.
fn part(v: &str, cache_dir: Option<&Path>) -> Result<PathBuf> {
    let p = Path::new(v);
    if p.exists() {
        return Ok(p.to_path_buf());
    }
    crate::engine::resolve_file(v, cache_dir)
}

/// Whether `src` (a repo id, folder or file) is LTX (LTX-2.5 or LTX-2.3).
pub fn is_ltx_source(src: &str) -> bool {
    super::is_repo(src) || super::is_ltx(Path::new(src))
}

/// Loads LTX from `src` (`Lightricks/LTX-2.5` or its mirror, `Lightricks/LTX-2.3` (`-fp8`,
/// `-nvfp4`): the parts a run reads are fetched; a release folder; a transformer file) with
/// options: `transformer` (LTX-2.5: `int8`, `bf16`, `nvfp4`, `dev`, `dev-bf16`; LTX-2.3:
/// `distilled`, `distilled-1.0`, `fp8`, `dev`, `dev-fp8`, `dev-nvfp4`; or a file), `vae`
/// (`conv`, `diff`: LTX-2.5's diffusion decoder, or a file), `text_encoder` (a file, or LTX-2.3's
/// Gemma 3 folder), `audio_vae`, `upsampler` (a file, or `x2` / `x1.5`: LTX-2.3's),
/// `temporal_upsampler`, `duration_head` (files), `text_bf16` (fetch LTX-2.5's bf16 text
/// encoder), `temporal` (fetch the temporal upsampler), `distilled_lora` (the release's, on the
/// dev transformer; LTX-2.3: `1.0` or `1.1` (true) for its version), `lora` (`FILE[:SCALE]`,
/// repeatable), `device` (auto, cpu, cuda, metal or vulkan), `exact_attention` (the device's
/// video attention on float32 operands).
pub fn load_with_options(src: &str, opts: &[(&str, &str)], cache_dir: Option<&Path>) -> Result<Pipeline> {
    let device = crate::gpu::media_device(opts)?;
    let _scope = crate::gpu::cpu_scope(!device);
    let flag = |v: &str| matches!(v, "1" | "true" | "yes" | "on");
    let mut fo = FetchOptions::default();
    let mut transformer_file = None;
    for (k, v) in opts {
        match *k {
            "transformer" => match Variant::parse(v) {
                Some(x) => fo.variant = x,
                None => transformer_file = Some(part(v, cache_dir)?),
            },
            "text_bf16" => fo.text_bf16 = flag(v),
            "temporal" => fo.temporal_upsampler = flag(v),
            "distilled_lora" => {
                fo.distilled_lora = flag(v) || matches!(*v, "1.0" | "1.1");
                fo.distilled_lora_10 = *v == "1.0";
            }
            "upsampler" => {
                if let Some(s) = super::v23::Spatial::parse(v) {
                    fo.spatial = s;
                }
            }
            "text_encoder" => fo.own_text_encoder = true,
            "vae" => {
                if let Some(x) = VideoVae::parse(v) {
                    fo.vae = x;
                }
            }
            _ => {}
        }
    }
    let variant = opts.iter().find(|(k, _)| *k == "transformer").and_then(|(_, v)| Variant::parse(v));
    // An LTX-2.3 checkpoint file named as the transformer holds the other parts: it is the source.
    let mut src = src.to_string();
    if super::v23::is_repo(&src)
        && let Some(t) = transformer_file.take()
    {
        src = t.to_string_lossy().to_string();
    }
    let mut paths = super::locate(&src, variant, &fo, cache_dir)?;
    if let Some(t) = transformer_file {
        paths.transformer = t;
    }
    let mut exact = false;
    for (k, v) in opts {
        match *k {
            "transformer" | "text_bf16" | "distilled_lora" | "temporal" => {}
            "text_encoder" => paths.text_encoder = Some(part(v, cache_dir)?),
            "vae" if VideoVae::parse(v).is_some() => {}
            "vae" => paths.video_vae = Some(part(v, cache_dir)?),
            "audio_vae" => paths.audio_vae = Some(part(v, cache_dir)?),
            "upsampler" if super::v23::Spatial::parse(v).is_some() => {}
            "upsampler" => paths.spatial_upsampler = Some(part(v, cache_dir)?),
            "temporal_upsampler" => paths.temporal_upsampler = Some(part(v, cache_dir)?),
            "duration_head" => paths.duration_head = Some(part(v, cache_dir)?),
            "lora" => {
                let l = crate::sd::lora::LoraSpec::parse(v)?;
                paths.loras.push((part(&l.path.to_string_lossy(), cache_dir)?, l.scale));
            }
            "device" => {}
            "exact_attention" => exact = flag(v),
            k => bail!(
                "unknown LTX option {k:?} (transformer, text_encoder, vae, audio_vae, upsampler, temporal_upsampler, \
                 duration_head, text_bf16, temporal, distilled_lora, lora, device, exact_attention)"
            ),
        }
    }
    let mut pipe = Pipeline::load(paths)?;
    pipe.dit.device = device;
    pipe.dit.exact_attention = exact;
    Ok(pipe)
}

/// `WxH`.
pub fn parse_size(s: &str) -> Result<(usize, usize)> {
    s.split_once(['x', 'X'])
        .and_then(|(w, h)| Some((w.trim().parse().ok()?, h.trim().parse().ok()?)))
        .with_context(|| format!("size {s:?}: expected WIDTHxHEIGHT"))
}

fn floats(v: &serde_json::Value) -> Option<Vec<f32>> {
    match v {
        serde_json::Value::Array(a) => a.iter().map(|x| x.as_f64().map(|f| f as f32)).collect(),
        serde_json::Value::String(s) => s.split(',').map(|x| x.trim().parse().ok()).collect(),
        _ => None,
    }
}

/// The guidance keys ([`guidance_option`]).
pub const GUIDANCE_KEYS: [&str; 14] = [
    "cfg",
    "audio_cfg",
    "stg",
    "audio_stg",
    "stg_blocks",
    "audio_stg_blocks",
    "rescale",
    "audio_rescale",
    "modality",
    "audio_modality",
    "skip_step",
    "audio_skip_step",
    "steps",
    "negative_prompt",
];

/// `all`, `none` or a comma list of block indices.
pub fn parse_blocks(v: &str) -> Result<Blocks> {
    Ok(match v.trim() {
        "all" => Blocks::All,
        "" | "none" => Blocks::None,
        l => Blocks::List(
            l.split(',')
                .map(|x| x.trim().parse().with_context(|| format!("block index {x:?}")))
                .collect::<Result<_>>()?,
        ),
    })
}

/// Sets one guidance setting of `g` (the release's names: `cfg` / `audio_cfg` (1: off),
/// `stg` / `audio_stg` (0: off), `stg_blocks` / `audio_stg_blocks` (`all`, `none` or a list),
/// `rescale` / `audio_rescale`, `modality` / `audio_modality` (the a2v / v2a scale, 1: off),
/// `skip_step` / `audio_skip_step`, `steps`, `negative_prompt`); false when `key` is not one.
pub fn guidance_option(g: &mut Guidance, key: &str, v: &str) -> Result<bool> {
    let f = || -> Result<f32> { v.trim().parse().with_context(|| format!("{key}: not a number: {v}")) };
    let n = || -> Result<usize> { v.trim().parse().with_context(|| format!("{key}: not a count: {v}")) };
    match key {
        "cfg" | "guidance_scale" | "video_cfg" => g.video.cfg = f()?,
        "audio_cfg" | "audio_guidance_scale" => g.audio.cfg = f()?,
        "stg" | "stg_scale" | "video_stg" => g.video.stg = f()?,
        "audio_stg" | "audio_stg_scale" => g.audio.stg = f()?,
        "stg_blocks" | "video_stg_blocks" => g.video.stg_blocks = parse_blocks(v)?,
        "audio_stg_blocks" => g.audio.stg_blocks = parse_blocks(v)?,
        "rescale" | "video_rescale" => g.video.rescale = f()?,
        "audio_rescale" => g.audio.rescale = f()?,
        "modality" | "modality_scale" | "a2v_scale" => g.video.modality = f()?,
        "audio_modality" | "audio_modality_scale" | "v2a_scale" => g.audio.modality = f()?,
        "skip_step" | "video_skip_step" => g.video.skip_step = n()?,
        "audio_skip_step" => g.audio.skip_step = n()?,
        "steps" | "num_inference_steps" => g.steps = n()?.max(1),
        "negative_prompt" | "negative" => g.negative_prompt = v.to_string(),
        _ => return Ok(false),
    }
    Ok(true)
}

/// The guidance mode of `mode` (`auto` / none, `on`, `off`) and the release's guidance with
/// `opts` ([`guidance_option`]) on top; a scale or block setting (not `steps` or
/// `negative_prompt`) turns `auto` into `on`.
pub fn guidance_from(mode: Option<&str>, opts: &[(&str, String)]) -> Result<(GuidanceMode, Guidance)> {
    guidance_from_base(Guidance::default(), mode, opts)
}

/// [`guidance_from`] on top of `g` (the HQ pipeline's settings: [`Params::hq`]).
pub fn guidance_from_base(mut g: Guidance, mode: Option<&str>, opts: &[(&str, String)]) -> Result<(GuidanceMode, Guidance)> {
    let mut m = match mode {
        None => GuidanceMode::Auto,
        Some(x) => GuidanceMode::parse(x).with_context(|| format!("guidance {x:?}: auto, on or off"))?,
    };
    for (k, v) in opts {
        if !guidance_option(&mut g, k, v)? {
            bail!("unknown guidance setting {k:?}");
        }
        if m == GuidanceMode::Auto && !matches!(*k, "steps" | "num_inference_steps" | "negative_prompt" | "negative") {
            m = GuidanceMode::On;
        }
    }
    Ok((m, g))
}

/// [`Params`] from a JSON object: `prompt` (required), `size` (`"WxH"`) or `width` / `height`,
/// `frames` or `seconds`, `fps`, `seed`, `one_stage`, `temporal_upscale` (true or the rounds,
/// up to 2), `audio` (false: no
/// soundtrack), `eta`, `sigmas` / `stage2_sigmas` (arrays or comma lists), `noise`
/// (`oxinfer` / `torch`), `strength` (of the first frame), `guidance` (`auto`, `on`, `off`) and
/// the guidance settings of [`guidance_option`] (`cfg`, `stg`, `steps`, `negative_prompt`, ...;
/// any of them but `steps` and `negative_prompt` turns guidance on), `refine_audio` (IC-LoRA:
/// false keeps the first stage's audio), `stage2_ic_lora`, `conditioning_attention_strength`,
/// `tile` (IC-LoRA's spatial windows; `tile_height`, `tile_width` in pixels),
/// `enhance_prompt` (true: the reference's enhancer, LTX-2.5's Gemma 4 E2B-it or LTX-2.3's text
/// encoder; or an instruct model), `image_crf`
/// (the H.264 CRF conditioning images are re-compressed at; 0: as they are). Images are the
/// caller's to load ([`images_from_json`]).
pub fn params_from_json(o: &serde_json::Value) -> Result<Params> {
    let prompt = o["prompt"].as_str().context("no prompt")?;
    let mut p = Params::new(prompt);
    let bo = |k: &str| o[k].as_bool().or_else(|| o[k].as_str().map(|s| matches!(s, "1" | "true" | "yes")));
    if bo("hq") == Some(true) {
        p = p.hq();
    }
    if let Some(s) = o["size"].as_str().filter(|s| !s.is_empty() && *s != "auto") {
        (p.width, p.height) = parse_size(s)?;
    }
    if let (Some(w), Some(h)) = (o["width"].as_u64(), o["height"].as_u64()) {
        (p.width, p.height) = (w as usize, h as usize);
    }
    let num = |k: &str| o[k].as_f64().or_else(|| o[k].as_str().and_then(|s| s.trim().parse().ok()));
    if let Some(f) = num("fps") {
        p.fps = f as f32;
    }
    if let Some(f) = num("frames") {
        p.frames = Some(f as usize);
    } else if let Some(s) = num("seconds") {
        p.frames = Some((s * p.fps as f64).round().max(1.0) as usize);
    }
    if let Some(s) = o["seed"].as_u64() {
        p.seed = s;
    }
    let b = |k: &str| o[k].as_bool().or_else(|| o[k].as_str().map(|s| matches!(s, "1" | "true" | "yes")));
    if let Some(x) = b("one_stage") {
        p.two_stage = !x;
    }
    // `temporal_upscale`: true (one round) or the rounds (0 to 2).
    match &o["temporal_upscale"] {
        serde_json::Value::Bool(x) => p.temporal_upscale = *x as usize,
        serde_json::Value::Null => {}
        _ => {
            if let Some(n) = num("temporal_upscale") {
                p.temporal_upscale = n.max(0.0) as usize;
            } else if let Some(x) = b("temporal_upscale") {
                p.temporal_upscale = x as usize;
            }
        }
    }
    if p.temporal_upscale > super::dfr::MAX_ROUNDS {
        bail!("temporal_upscale: at most {} rounds", super::dfr::MAX_ROUNDS);
    }
    if let Some(x) = b("audio") {
        p.audio = x;
    }
    if let Some(e) = num("eta") {
        p.eta = Some(e as f32);
    }
    if let Some(s) = floats(&o["sigmas"]) {
        p.stage1_sigmas = Some(s);
    }
    let mut gopts: Vec<(&str, String)> = Vec::new();
    for k in GUIDANCE_KEYS {
        match &o[k] {
            serde_json::Value::Null => {}
            serde_json::Value::String(v) => gopts.push((k, v.clone())),
            serde_json::Value::Array(a) => gopts.push((
                k,
                a.iter()
                    .map(|x| x.to_string().trim_matches('"').to_string())
                    .collect::<Vec<_>>()
                    .join(","),
            )),
            v => gopts.push((k, v.to_string())),
        }
    }
    let gmode = match &o["guidance"] {
        serde_json::Value::Bool(b) => Some(if *b { "on".to_string() } else { "off".to_string() }),
        serde_json::Value::String(s) => Some(s.clone()),
        _ => None,
    };
    (p.guidance_mode, p.guidance) = guidance_from_base(p.guidance.clone(), gmode.as_deref(), &gopts)?;
    if let Some(s) = o["sampler"].as_str() {
        p.sampler = super::Sampler::parse(s).with_context(|| format!("sampler {s:?}: euler or res2s"))?;
    }
    if let Some(s) = floats(&o["distilled_lora_strengths"]) {
        let [a, b] = s[..] else {
            bail!("distilled_lora_strengths: two values")
        };
        p.distilled_lora_strengths = Some((a, b));
    }
    if let Some(x) = b("audio_only") {
        p.audio_only = x;
    }
    if let Some(x) = b("refine_audio") {
        p.refine_audio = x;
        // (IC-LoRA refines by default: false keeps the first stage's audio.)
        p.ic_keep_audio = !x;
    }
    if let Some(x) = b("stage2_ic_lora") {
        p.stage2_ic_lora = x;
    }
    if b("tile") == Some(true) {
        let d = super::ic_lora::Tiling::DEFAULT;
        let side = |k: &str, v: usize| num(k).map_or(v, |x| x.max(0.0) as usize);
        p.ic_tiling = Some(super::ic_lora::Tiling {
            height: side("tile_height", d.height),
            width: side("tile_width", d.width),
        });
    }
    if let Some(s) = num("conditioning_attention_strength") {
        if !(0.0..=1.0).contains(&s) {
            bail!("conditioning_attention_strength: in [0, 1]");
        }
        p.ic_attention_strength = s as f32;
    }
    p.enhance_prompt = match &o["enhance_prompt"] {
        // (Empty: the release's own enhancer, [`Pipeline::enhancer`].)
        serde_json::Value::Bool(true) => Some(String::new()),
        serde_json::Value::String(s) if !s.is_empty() && !matches!(s.as_str(), "0" | "false" | "no") => Some(match s.as_str() {
            "1" | "true" | "yes" => String::new(),
            m => m.to_string(),
        }),
        _ => None,
    };
    if let Some(c) = num("image_crf") {
        p.image_crf = Some(c.max(0.0) as u32);
    }
    if let Some(s) = floats(&o["stage2_sigmas"]) {
        p.stage2_sigmas = s;
    }
    p.noise = match o["noise"].as_str() {
        None => Noise::Oxinfer,
        Some(n) => Noise::parse(n)?,
    };
    for s in p.stage1_sigmas.iter().chain([&p.stage2_sigmas]) {
        if s.len() < 2 || s.last() != Some(&0.0) {
            bail!("a sigma schedule needs at least two values and ends at 0");
        }
    }
    Ok(p)
}

/// IC-LoRA's reference videos of a JSON object (`video_conditioning`): one or an array of
/// `FILE[:STRENGTH]` strings or `{"path", "strength"}` objects (strength 1 when not given).
pub fn references_from_json(o: &serde_json::Value) -> Result<Vec<(PathBuf, f32)>> {
    let one = |v: &serde_json::Value| -> Result<(PathBuf, f32)> {
        let (f, s) = match v {
            serde_json::Value::String(s) => match s.rsplit_once(':') {
                Some((f, st)) if st.parse::<f32>().is_ok() => (f.to_string(), st.parse::<f32>()?),
                _ => (s.clone(), 1.0),
            },
            x => (
                x["path"]
                    .as_str()
                    .context("video_conditioning: each a FILE[:STRENGTH] string or a {\"path\", \"strength\"} object")?
                    .to_string(),
                x["strength"].as_f64().unwrap_or(1.0) as f32,
            ),
        };
        if !(0.0..=1.0).contains(&s) {
            bail!("video_conditioning {f:?}: the strength must be in [0, 1]");
        }
        Ok((PathBuf::from(f), s))
    };
    match &o["video_conditioning"] {
        serde_json::Value::Null => Ok(Vec::new()),
        serde_json::Value::Array(a) => a.iter().map(one).collect(),
        v => Ok(vec![one(v)?]),
    }
}

/// The media of a JSON object, loaded into `p`: `audio_input` (a file: audio to video, with
/// `audio_start` and `audio_max_duration` in seconds; with references, IC-LoRA's source audio),
/// `video_input` (a file: the source of a retake over `retake_start` to `retake_end` seconds,
/// both streams regenerated unless `regenerate_video` / `regenerate_audio` is false),
/// `video_conditioning` (IC-LoRA's reference videos, [`references_from_json`]: the IC-LoRA is
/// among the pipeline's LoRAs) and `conditioning_attention_mask` (a file: their attention per
/// region, times `conditioning_attention_strength`), `dubit` (a video file with its soundtrack:
/// DubIt, `dubit_strength`).
pub fn add_media(p: &mut Params, o: &serde_json::Value) -> Result<()> {
    let num = |k: &str| o[k].as_f64().or_else(|| o[k].as_str().and_then(|s| s.trim().parse().ok()));
    let b = |k: &str| o[k].as_bool().or_else(|| o[k].as_str().map(|s| matches!(s, "1" | "true" | "yes")));
    if let Some(f) = o["audio_input"].as_str() {
        let a = super::AudioInput::load(Path::new(f))?;
        p.audio_input = Some(a.window(num("audio_start").unwrap_or(0.0), num("audio_max_duration")));
    }
    if let Some(f) = o["video_input"].as_str() {
        let (start, end) = (num("retake_start").unwrap_or(0.0), num("retake_end"));
        let end = end.context("video_input: a retake needs retake_end (seconds)")?;
        p.retake = Some(super::Retake {
            source: super::VideoInput::load(Path::new(f))?,
            start: start as f32,
            end: end as f32,
            video: b("regenerate_video").unwrap_or(true),
            audio: b("regenerate_audio").unwrap_or(true),
        });
    }
    for (f, strength) in references_from_json(o)? {
        p.references
            .push(super::ic_lora::Reference::new(super::VideoInput::load(&f)?, strength));
    }
    if let Some(f) = o["conditioning_attention_mask"].as_str() {
        p.ic_attention_mask = Some(super::VideoInput::load(Path::new(f))?);
    }
    if let Some(f) = o["dubit"].as_str() {
        let s = num("dubit_strength").unwrap_or(1.0) as f32;
        if !(0.0..=1.0).contains(&s) {
            bail!("dubit_strength: in [0, 1]");
        }
        p.dubit = Some(super::ic_lora::DubIt::new(super::VideoInput::load(Path::new(f))?, s));
    }
    Ok(())
}

/// The image conditionings of a JSON object, as `(file, frame, strength)`: `first_frame` /
/// `input_reference` (frame 0, strength `strength` or 1), `last_frame` (the clip's last frame),
/// `images` (an array of `{"path", "frame", "strength"}` or of `FILE@FRAME[:STRENGTH]`).
pub fn images_from_json(o: &serde_json::Value) -> Result<Vec<(PathBuf, Option<usize>, f32)>> {
    let mut v = Vec::new();
    let strength = o["strength"].as_f64().unwrap_or(1.0) as f32;
    for k in ["first_frame", "input_reference"] {
        if let Some(f) = o[k].as_str() {
            v.push((PathBuf::from(f), Some(0), strength));
            break;
        }
    }
    if let Some(f) = o["last_frame"].as_str() {
        v.push((PathBuf::from(f), None, 1.0));
    }
    if let Some(a) = o["images"].as_array() {
        for i in a {
            match i {
                serde_json::Value::String(s) => {
                    let (f, frame, st) = parse_image(s)?;
                    v.push((f, Some(frame), st));
                }
                x => v.push((
                    PathBuf::from(x["path"].as_str().context("images: each needs a path")?),
                    Some(x["frame"].as_u64().unwrap_or(0) as usize),
                    x["strength"].as_f64().unwrap_or(1.0) as f32,
                )),
            }
        }
    }
    Ok(v)
}

/// `FILE[@FRAME[:STRENGTH]]`.
pub fn parse_image(s: &str) -> Result<(PathBuf, usize, f32)> {
    let (file, rest) = match s.rsplit_once('@') {
        Some((f, r)) if !r.contains('/') => (f, Some(r)),
        _ => (s, None),
    };
    let (frame, strength) = match rest {
        Some(r) => match r.split_once(':') {
            Some((f, st)) => (f.parse().context("image frame")?, st.parse().context("image strength")?),
            None => (r.parse().context("image frame")?, 1.0),
        },
        None => (0, 1.0),
    };
    Ok((PathBuf::from(file), frame, strength))
}

/// Adds the images (loaded by `load`) to `p`; a frame of None is the clip's last (resolved with
/// the pipeline's frame count: `p.frames`, else 121).
pub fn add_images(p: &mut Params, imgs: Vec<(PathBuf, Option<usize>, f32)>, load: &dyn Fn(&Path) -> Result<super::Image>) -> Result<()> {
    for (f, frame, strength) in imgs {
        let frame = match frame {
            Some(x) => x,
            None => super::snap_frames(p.frames.unwrap_or(super::DEFAULT_FRAMES)) - 1,
        };
        p.images.push(ImageCond {
            image: load(&f)?,
            frame,
            strength,
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// IC-LoRA's request fields: the references (strings or objects), their strengths, the
    /// stage-2 switch, the attention strength and `refine_audio`.
    #[test]
    fn ic_lora_fields() {
        let o = json!({"prompt": "x", "video_conditioning": ["a.mp4", "b.mp4:0.5", {"path": "c:d.mp4", "strength": 0.25}],
                       "stage2_ic_lora": true, "conditioning_attention_strength": 0.75, "refine_audio": false});
        assert_eq!(
            references_from_json(&o).unwrap(),
            vec![("a.mp4".into(), 1.0), ("b.mp4".into(), 0.5), ("c:d.mp4".into(), 0.25)]
        );
        let p = params_from_json(&o).unwrap();
        assert!(p.stage2_ic_lora && p.ic_keep_audio);
        assert_eq!(p.ic_attention_strength, 0.75);
        assert_eq!(
            references_from_json(&json!({"video_conditioning": "e.mp4"})).unwrap(),
            vec![("e.mp4".into(), 1.0)]
        );
        assert!(references_from_json(&json!({"video_conditioning": ["e.mp4:2"]})).is_err());
        assert!(references_from_json(&json!({"video_conditioning": [{"strength": 1}]})).is_err());
        assert!(params_from_json(&json!({"prompt": "x", "conditioning_attention_strength": 1.5})).is_err());
    }

    /// The C API end to end on the tiny LTX-2.3 release with an in-context LoRA: a reference
    /// video file (`video_conditioning`), a mask video, the attention strength, the second stage
    /// with the LoRA; a strength out of range fails.
    #[cfg(all(feature = "media", feature = "capi", not(target_arch = "wasm32")))]
    #[test]
    fn c_api_ic_lora() {
        use crate::capi::{oxi_video_free, oxi_video_generate, oxi_video_load};
        use std::ffi::CString;
        let err = || {
            unsafe { std::ffi::CStr::from_ptr(crate::capi::oxi_last_error()) }
                .to_string_lossy()
                .into_owned()
        };
        let dir = crate::testdir::path("ltx-capi-ic");
        let _ = std::fs::remove_dir_all(&dir);
        super::super::tiny::write_tiny_release_23(&dir).unwrap();
        let lora = dir.join("ic.safetensors");
        super::super::tiny::write_lora_sized(&lora, 16, 16).unwrap();
        let clip = |v: u8| crate::minimax_h3::video::Video {
            width: 48,
            height: 40,
            frames: (0..9)
                .map(|f| (0..48 * 40 * 3).map(|i| ((i * 5 + f * 11) % 256) as u8 | v).collect())
                .collect(),
            fps: 24,
            rate: None,
            audio: None,
        };
        let refv = dir.join("ref.avi");
        let mask = dir.join("mask.avi");
        let avi = crate::minimax_h3::encode::VideoFormat::Avi;
        std::fs::write(&refv, crate::minimax_h3::encode::encode_video(&clip(0), avi).unwrap()).unwrap();
        std::fs::write(&mask, crate::minimax_h3::encode::encode_video(&clip(128), avi).unwrap()).unwrap();
        let model = CString::new(dir.to_string_lossy().as_bytes()).unwrap();
        let opts = CString::new(format!("lora={};device=cpu", lora.display())).unwrap();
        let v = unsafe { oxi_video_load(model.as_ptr(), opts.as_ptr(), None, std::ptr::null_mut()) };
        assert!(!v.is_null(), "{}", err());
        let out = dir.join("out.avi");
        let out_c = CString::new(out.to_string_lossy().as_bytes()).unwrap();
        let params = json!({"prompt": "edges", "size": "64x64", "frames": 9, "seed": 3,
                            "video_conditioning": [{"path": refv.to_string_lossy(), "strength": 1.0}],
                            "conditioning_attention_mask": mask.to_string_lossy(), "conditioning_attention_strength": 0.5,
                            "stage2_ic_lora": true});
        let pj = CString::new(params.to_string()).unwrap();
        let r = unsafe { oxi_video_generate(v, pj.as_ptr(), None, std::ptr::null_mut(), out_c.as_ptr(), std::ptr::null()) };
        assert_eq!(r, 0, "{}", err());
        assert!(std::fs::metadata(&out).unwrap().len() > 0);
        let bad = json!({"prompt": "edges", "size": "64x64", "frames": 9, "video_conditioning": [format!("{}:2", refv.display())]});
        let pj = CString::new(bad.to_string()).unwrap();
        let r = unsafe { oxi_video_generate(v, pj.as_ptr(), None, std::ptr::null_mut(), out_c.as_ptr(), std::ptr::null()) };
        assert_eq!(r, -1);
        unsafe { oxi_video_free(v) };
        let _ = std::fs::remove_dir_all(&dir);
    }
}
