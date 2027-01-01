//! MAGI-2-preview video jobs. The release loads and releases the encoder,
//! transformer, optional refiner and decoders in succession for each job.
use super::{ApiError, ApiResult, Instant, Job, Ordering, Request};
use crate::magi2::{
    self,
    config::SampleConfig,
    pipeline::{Params, Release},
};
use crate::minimax_h3::video::{Soundtrack, Video, rational_rate};
use crate::model::Quant;
use crate::platform::DevicePref;
use anyhow::{Context, Result, bail};
use std::path::{Path, PathBuf};

pub(in crate::server) const PIPELINE: &str = "magi2-preview";

pub(in crate::server) fn is_source(source: &str) -> bool {
    source.trim_end_matches('/').eq_ignore_ascii_case(magi2::PREVIEW_REPO) || magi2::is_preview_dir(Path::new(source))
}

pub(in crate::server) fn cached(source: &str, cache: Option<&Path>) -> Option<PathBuf> {
    let dir = if Path::new(source).is_dir() {
        PathBuf::from(source)
    } else {
        crate::model_cache::folder_of(magi2::PREVIEW_REPO, cache)?
    };
    magi2::preview_ready(&dir).then_some(dir)
}

pub(in crate::server) struct Model {
    release: Release,
    quant: Quant,
    text_quant: Quant,
    steps: Option<usize>,
    cpu: bool,
}

impl Model {
    pub(in crate::server) fn load(source: &str, opts: &[(&str, &str)], cache: Option<&Path>) -> Result<Self> {
        let (mut quant, mut text_quant, mut steps, mut device) = (Quant::Q4, Quant::Bf16, None, DevicePref::Auto);
        for &(k, v) in opts {
            let precision = || Quant::parse(v).with_context(|| format!("MAGI-2-preview {k}: expected q4, q8 or bf16"));
            match k {
                "quant" => quant = precision()?,
                "text_quant" => text_quant = precision()?,
                "steps" => {
                    steps = Some(
                        v.parse()
                            .ok()
                            .filter(|n| (2..=200).contains(n))
                            .context("MAGI-2-preview steps: 2 to 200")?,
                    )
                }
                "device" => device = DevicePref::parse(v).context("MAGI-2-preview: invalid device")?,
                _ => bail!("MAGI-2-preview: expected quant, text_quant, steps or device"),
            }
        }
        let cpu = device == DevicePref::Cpu;
        if !cpu {
            crate::gpu::ensure(device)?;
        }
        let dir = match cached(source, cache) {
            Some(d) => d,
            None if source.trim_end_matches('/').eq_ignore_ascii_case(magi2::PREVIEW_REPO) => {
                crate::engine::resolve_model(magi2::PREVIEW_REPO, cache)?
            }
            None => PathBuf::from(source),
        };
        if !magi2::preview_ready(&dir) {
            bail!("MAGI-2-preview needs preview/, text_encoder/, turbo_vae/ and stable-audio-open-1.0/ in its release folder");
        }
        Ok(Self {
            release: Release::new(&dir),
            quant,
            text_quant,
            steps,
            cpu,
        })
    }
}

pub(super) fn params(r: &Request) -> ApiResult<Params> {
    if r.frames.is_some()
        || r.last.is_some()
        || r.audio_input.is_some()
        || r.video_input.is_some()
        || !r.video_conditioning.is_empty()
        || r.attention_mask.is_some()
        || r.dubit.is_some()
        || r.guidance.is_some()
        || r.still_prompt.is_some()
        || r.ref_image_edge.is_some()
    {
        return Err(ApiError::bad(
            "MAGI-2-preview takes prompt, seconds, size, steps, seed, negative_prompt, optional first_frame or image references and optional refine and refiner_steps",
        ));
    }
    let mut p = Params::new(&r.prompt);
    p.steps = r.steps;
    p.seed = r.seed.unwrap_or(p.seed);
    p.seconds = r.seconds.map_or(p.seconds, |s| s as f32);
    if let Some((w, h)) = r.size {
        (p.width, p.height) = (w, h);
    }
    let field = |k: &'static str| r.fields.get(k).filter(|v| !v.is_null());
    if let Some(v) = field("negative_prompt") {
        p.negative = Some(
            v.as_str()
                .ok_or_else(|| ApiError::bad("negative_prompt must be text").param("negative_prompt"))?
                .to_owned(),
        );
    }
    if let Some(v) = field("refine") {
        let size = v
            .as_str()
            .ok_or_else(|| ApiError::bad("refine must be WIDTHxHEIGHT").param("refine"))?;
        p.refine = Some(super::parse_size(size).map_err(|e| e.param("refine"))?);
    }
    if let Some(v) = field("refiner_steps") {
        p.refiner_steps = Some(
            v.as_u64()
                .or_else(|| v.as_str()?.parse().ok())
                .filter(|n| (1..=200).contains(n) && p.refine.is_some())
                .ok_or_else(|| ApiError::bad("refiner_steps requires refine and an integer from 1 to 200").param("refiner_steps"))?
                as usize,
        );
    }
    Ok(p)
}

pub(super) fn run(j: &Job, r: &Request, m: &Model) -> ApiResult<Video> {
    let mut p = params(r)?;
    let cfg = SampleConfig::preview();
    p.steps = p.steps.or(m.steps);
    p.expert_quant = m.quant;
    p.text_quant = m.text_quant;
    let steps = p.steps.unwrap_or(cfg.steps);
    let total = steps
        + if p.refine.is_some() {
            p.refiner_steps.unwrap_or(cfg.refiner_steps)
        } else {
            0
        };
    j.set(|s| {
        s.started = Some(Instant::now());
        s.status = "in_progress";
        s.stage = "preparing";
        s.download = None;
        s.size = Some(p.refine.unwrap_or((p.width, p.height)));
        s.steps = total;
        s.fps = Some(f64::from(cfg.fps) * if p.refine.is_some() { 2. } else { 1. });
        s.progress = 1.;
    });
    if p.refine.is_some() && !m.release.dir.join("refiner").is_dir() {
        return Err(ApiError::bad("this MAGI-2-preview release lacks refiner/").param("refine"));
    }
    for path in r.first.iter().chain(&r.refs) {
        if !magi2::has_image_encoder(&m.release.dir) {
            return Err(ApiError::bad("this MAGI-2-preview release lacks the Wan2.2 image encoder").param("references"));
        }
        p.images.push(
            crate::media::Media::new()
                .load_image(path)
                .map_err(|_| ApiError::bad("MAGI-2-preview references must be images").param("references"))?,
        );
    }
    let _scope = crate::gpu::cpu_scope(m.cpu);
    let cancelled = || j.cancel.load(Ordering::Relaxed);
    let mut report = |stage: &str, i: usize, _n: usize| {
        j.set(|s| {
            s.stage = match stage {
                "text" => "text",
                "image" => "preparing",
                _ => {
                    s.step = if stage == "refiner" { steps + i } else { i };
                    s.progress = 3. + 89. * s.step as f64 / total as f64;
                    if s.step == total { "decoding" } else { "generating" }
                }
            }
        })
    };
    let g = m.release.generate_cancellable(&p, &mut report, &cancelled).map_err(|e| {
        if cancelled() {
            ApiError::new(499, "cancelled")
        } else {
            ApiError::internal(e)
        }
    })?;
    if cancelled() {
        return Err(ApiError::new(499, "cancelled"));
    }
    if let Some(error) = g.decode_error {
        return Err(ApiError::internal(anyhow::anyhow!("MAGI-2-preview decode: {error}")));
    }
    let frames = g.frames.ok_or_else(|| ApiError::new(500, "MAGI-2-preview returned no frames"))?;
    j.set(|s| s.frames = Some(frames.frames.len()));
    Ok(Video {
        width: frames.width,
        height: frames.height,
        frames: frames.frames,
        fps: g.fps.round() as usize,
        rate: Some(rational_rate(f64::from(g.fps))),
        audio: g.audio.map(|a| Soundtrack {
            sample_rate: a.rate,
            channels: a.channels,
        }),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::server::{Api, ApiRequest, ServerOptions};
    use crate::testdir::TestDir;

    #[test]
    fn release_and_cancellation_before_any_weights() {
        let dir = TestDir::new("magi-release");
        let root = dir.path().join("sand-ai--MAGI-2-preview");
        let names = [
            "preview/model.safetensors.index.json",
            "preview/part.safetensors",
            "text_encoder/config.json",
            "text_encoder/tokenizer.json",
            "text_encoder/model.safetensors",
            "stable-audio-open-1.0/model_config.json",
            "stable-audio-open-1.0/model.safetensors",
            "turbo_vae/TurboV3-Wan22-TinyShallow_7_7.json",
            "turbo_vae/checkpoint.ckpt",
        ];
        for file in names {
            let p = root.join(file);
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            let data = if file.ends_with(".index.json") {
                r#"{"weight_map":{"layer":"part.safetensors"}}"#
            } else {
                ""
            };
            std::fs::write(p, data).unwrap();
        }
        #[cfg(feature = "hf")]
        {
            let mut listing = names.to_vec();
            listing.extend(["vae/Wan2.2_VAE.pth", "refiner/model.safetensors", "other/ignore.bin"]);
            let files = magi2::repo_files(&listing).unwrap();
            assert_eq!(files, listing[..listing.len() - 1]);
            assert!(magi2::repo_files(&listing[1..]).is_none());
        }
        assert!(is_source(root.to_str().unwrap()));
        assert!(magi2::preview_ready(&root));
        let entry = crate::model_cache::entry_at(&root).unwrap();
        let mut row = serde_json::json!({});
        crate::server::capabilities::describe_cache(&mut row, &entry);
        assert_eq!(row["video_pipeline"], PIPELINE);
        assert_eq!(row["capabilities"], serde_json::json!(["text-to-video"]));
        std::fs::create_dir_all(root.join("vae")).unwrap();
        std::fs::write(root.join("vae/Wan2.2_VAE.pth"), "").unwrap();
        crate::server::capabilities::describe_cache(&mut row, &entry);
        assert_eq!(
            row["capabilities"],
            serde_json::json!(["text-to-video", "image-to-video", "image-input"])
        );
        let m = Model::load(
            magi2::PREVIEW_REPO,
            &[("device", "cpu"), ("text_quant", "q8"), ("steps", "20")],
            Some(dir.path()),
        )
        .unwrap();
        assert_eq!((m.quant, m.text_quant, m.steps), (Quant::Q4, Quant::Q8, Some(20)));
        assert_eq!(m.release.dir, root);
        let stopped = m
            .release
            .generate_cancellable(&Params::new("a tree"), &mut |_, _, _| panic!(), &|| true);
        assert_eq!(stopped.err().unwrap().to_string(), "cancelled");
        std::fs::remove_file(root.join("preview/part.safetensors")).unwrap();
        assert!(!magi2::preview_ready(&root));
        assert!(cached(magi2::PREVIEW_REPO, Some(dir.path())).is_none());
    }

    #[test]
    fn request_defaults_and_refinement() {
        let dir = TestDir::new("magi-request");
        let opts = ServerOptions::from_pairs(&format!(
            "web=0;log=0;learn_dir=none;update_check=0;cache_dir={0}/cache;keys_dir={0}/keys;model=movie=sand-ai/MAGI-2-preview",
            dir.path().display()
        ))
        .unwrap();
        let api = Api::new(opts).unwrap();
        let request = |extra: &str| {
            let body = format!(r#"{{"model":"movie","prompt":"a tree"{extra}}}"#);
            Request::parse(&api, &ApiRequest::post_json("/v1/videos", &body)).unwrap()
        };
        let p = params(&request("")).unwrap();
        assert_eq!((p.width, p.height, p.seconds, p.seed, p.refine), (896, 512, 10., 42, None));
        let p = params(&request(
            r#","size":"448x256","seconds":"2","steps":"8","refine":"896x512","refiner_steps":"3","negative_prompt":"mist""#,
        ))
        .unwrap();
        assert_eq!(
            (p.width, p.height, p.seconds, p.steps, p.refine, p.refiner_steps),
            (448, 256, 2., Some(8), Some((896, 512)), Some(3))
        );
        assert_eq!(p.negative.as_deref(), Some("mist"));
        for extra in [r#","frames":33"#, r#","refine":"65x64""#, r#","refiner_steps":3"#] {
            assert!(params(&request(extra)).is_err());
        }
    }
}
