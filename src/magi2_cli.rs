//! `oxinfer --model sand-ai/MAGI-2-preview -p "..." -o clip.mp4`: MAGI-2-preview text (or image)
//! to video with its soundtrack (`oxinfer::magi2`; docs/magi2.md).
//!
//! ```text
//! oxinfer --model sand-ai/MAGI-2-preview -p "A red fox in snow" --size 896x512 -o fox.mp4
//! oxinfer --model sand-ai/MAGI-2-preview -p "..." --refine 1920x1088 -o fox_1080p.mp4
//! oxinfer --model sand-ai/MAGI-2-preview --image first.png -p "The fox looks up" -o i2v.mp4
//! oxinfer --model sand-ai/MAGI-2-preview -p "..." --seconds 4 --steps 30 --quant q4 \
//!     --save-latents lat.safetensors -o fox.mp4
//! ```
//!
//! Only the parts a run reads are fetched: `preview/`, `text_encoder/`, `turbo_vae/`,
//! `stable-audio-open-1.0/`, with `--refine` `refiner/`, with `--image` `vae/` (the Wan2.2
//! encoder). `sand-ai/MAGI-2` (full) is not
//! runnable here (see docs/magi2.md).

use crate::Args;
use anyhow::{Context, Result, bail};
use oxinfer::clock::Instant;
use oxinfer::magi2::{self, pipeline};
use std::path::{Path, PathBuf};

/// The MAGI-2 flags.
#[derive(Default, Clone)]
pub struct Magi2Args {
    /// `--seconds S` (default 10).
    pub seconds: Option<f32>,
    /// `--refine WxH`: the refiner to that size (the reference's 1080p preset: 1920x1088).
    pub refine: Option<(usize, usize)>,
    /// `--refiner-steps N` (default 5).
    pub refiner_steps: Option<usize>,
    /// `--save-latents FILE`: the final latents as safetensors (`video` `[48, t, h, w]`,
    /// `audio` `[l, 64]`).
    pub save_latents: Option<PathBuf>,
}

fn size(v: &str) -> Result<(usize, usize)> {
    let (w, h) = v.split_once('x').with_context(|| format!("{v:?}: expected WxH"))?;
    Ok((w.trim().parse()?, h.trim().parse()?))
}

impl Magi2Args {
    pub fn parse(&mut self, flag: &str, val: &mut dyn FnMut() -> Result<String>) -> Result<bool> {
        match flag {
            "--seconds" => self.seconds = Some(val()?.parse()?),
            "--refine" => self.refine = Some(size(&val()?)?),
            "--refiner-steps" => self.refiner_steps = Some(val()?.parse()?),
            "--save-latents" => self.save_latents = Some(PathBuf::from(val()?)),
            _ => return Ok(false),
        }
        Ok(true)
    }
}

pub fn wants(args: &Args) -> bool {
    magi2::is_repo(&args.model.to_string_lossy()) || magi2::is_release_dir(&args.model) || magi2::is_w3a8(&args.model)
}

/// The release folder: a local one as is, else the parts a run reads fetched from the hub.
fn locate(args: &Args) -> Result<PathBuf> {
    let spec = args.model.to_string_lossy().to_string();
    if magi2::is_w3a8(&args.model) {
        bail!("{}", magi2::W3A8_STATUS);
    }
    if args.model.is_dir() {
        return Ok(args.model.clone());
    }
    if spec.trim_end_matches('/').eq_ignore_ascii_case(magi2::FULL_REPO) {
        bail!(
            "{}: MAGI-2 (full, 965 GB bf16, non-commercial license) is not runnable here; see docs/magi2.md",
            magi2::FULL_REPO
        );
    }
    #[cfg(feature = "hf")]
    {
        let mut parts = vec!["preview", "text_encoder", "turbo_vae", "stable-audio-open-1.0"];
        if args.magi2.refine.is_some() {
            parts.push("refiner");
        }
        if !images(args).is_empty() {
            parts.push("vae");
        }
        let mut dir = PathBuf::new();
        for p in parts {
            dir = oxinfer::hf::resolve_prefix(magi2::PREVIEW_REPO, p, args.cache_dir.as_deref())?;
        }
        Ok(dir)
    }
    #[cfg(not(feature = "hf"))]
    bail!("{spec}: built without the `hf` feature; give the release folder")
}

/// The image-to-video references: `--init-image` then `--image` files (`<Figure 1>`, ...).
fn images(args: &Args) -> Vec<&Path> {
    args.init_images.iter().chain(&args.images).map(PathBuf::as_path).collect()
}

fn save_latents(path: &Path, g: &pipeline::Generated) -> Result<()> {
    let mut t = magi2::tiny::Tensors::default();
    t.put("video", &g.latent_shape, g.video_latent.clone());
    let l = g.audio_latent.len() / 64;
    t.put("audio", &[l, 64], g.audio_latent.clone());
    t.write(path)
}

pub fn run(args: &Args) -> Result<()> {
    let t0 = Instant::now();
    let a = &args.magi2;
    let dir = locate(args)?;
    if args.download_only {
        eprintln!("[MAGI-2 parts: {}]", dir.display());
        return Ok(());
    }
    let prompt = args.prompt.clone().context("--prompt is required")?;
    let mut p = pipeline::Params::new(&prompt);
    if let Some((w, h)) = args.size {
        p.width = w;
        p.height = h;
    }
    if let Some(s) = a.seconds {
        p.seconds = s;
    }
    p.refine = a.refine;
    p.steps = args.steps;
    p.refiner_steps = a.refiner_steps;
    p.seed = args.seed;
    // `--quant`: the routed experts (default Q4; bf16 keeps them as stored); the dense
    // projections stay bf16.
    if args.quant_given {
        p.expert_quant = args.quant;
    }
    for f in images(args) {
        p.images.push(crate::flux_cli::load_image(f)?);
    }
    if !args.negative.is_empty() {
        p.negative = Some(args.negative.clone());
    }
    let tp = Instant::now();
    let mut progress = |stage: &str, i: usize, n: usize| eprint!("\r[{stage}: {i}/{n}, {:.1}s]   ", tp.elapsed().as_secs_f64());
    let g = magi2::pipeline::Release::new(&dir).generate(&p, &mut progress)?;
    eprintln!();
    if let Some(f) = &a.save_latents {
        save_latents(f, &g)?;
        eprintln!("[latents {:?} written to {}]", g.latent_shape, f.display());
    }
    let Some(frames) = &g.frames else {
        // The soundtrack alone, when only the audio decoder could load.
        if let Some(a) = &g.audio {
            let out = args
                .output
                .clone()
                .unwrap_or_else(|| PathBuf::from("video.mp4"))
                .with_extension("wav");
            let s = oxinfer::minimax_h3::video::Soundtrack {
                sample_rate: a.rate,
                channels: a.channels.clone(),
            };
            std::fs::write(&out, s.to_wav()).with_context(|| format!("write {}", out.display()))?;
            eprintln!("[the soundtrack written to {}]", out.display());
        }
        bail!(
            "MAGI-2: the clip was not decoded ({}); --save-latents FILE keeps the latents",
            g.decode_error.as_deref().unwrap_or("no decoder")
        );
    };
    let mut v = oxinfer::minimax_h3::video::Video::default();
    v.width = frames.width;
    v.height = frames.height;
    v.frames = frames.frames.clone();
    v.fps = g.fps.round() as usize;
    v.rate = Some(oxinfer::minimax_h3::video::rational_rate(g.fps as f64));
    v.audio = g.audio.as_ref().map(|s| oxinfer::minimax_h3::video::Soundtrack {
        sample_rate: s.rate,
        channels: s.channels.clone(),
    });
    let default = if cfg!(feature = "media") { "video.mp4" } else { "video.png" };
    let out = args.output.clone().unwrap_or_else(|| PathBuf::from(default));
    let what = crate::minimax_h3_video_cli::write_video(&v, &out)?;
    eprintln!(
        "[{}x{}, {} frames at {} fps | {:.1}s | wrote {what}]",
        v.width,
        v.height,
        v.frames.len(),
        g.fps,
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}
