//! MAGI-2-preview's refiner stage from saved preview latents (the CLI's `--save-latents`), as
//! the pipeline's `--refine` runs it: the prompt and the negative prompt through the text
//! encoder, the latents upscaled and renoised, the refiner's guided steps, TurboVAED's decode;
//! the clip written through `ffmpeg` (H.264, no sound):
//!
//! ```text
//! cargo run --release --example magi2_refine -- RELEASE_DIR preview.safetensors "PROMPT" 1920x1088 out.mp4 [steps] [seed]
//! ```
//!
//! `seed`: the preview run's (its noise stream continues into the refiner's renoising as in one
//! run of the CLI).

use anyhow::{Context, Result, bail};
use oxinfer::magi2::config::{RefinerConfig, SampleConfig};
use oxinfer::magi2::data::Dims;
use oxinfer::magi2::dit::Packed;
use oxinfer::magi2::pipeline::{self, Noise};
use oxinfer::magi2::refiner::Refiner;
use oxinfer::model::Quant;
use oxinfer::safetensors::ModelFiles;
use std::io::Write;
use std::path::Path;
use std::time::Instant;

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let dir = Path::new(a.get(1).context("RELEASE_DIR")?);
    let lat = Path::new(a.get(2).context("latents")?);
    let prompt = a.get(3).context("PROMPT")?;
    let (rw, rh) = a
        .get(4)
        .context("WxH")?
        .split_once('x')
        .map(|(w, h)| (w.parse::<usize>(), h.parse::<usize>()))
        .context("WxH")?;
    let (rw, rh) = (rw?, rh?);
    let out = Path::new(a.get(5).context("out.mp4")?);
    let mut s = SampleConfig::preview();
    if let Some(n) = a.get(6) {
        s.refiner_steps = n.parse()?;
    }
    let seed: u64 = a.get(7).map_or(Ok(42), |v| v.parse())?;
    if rw % s.refiner_spatial_stride != 0 || rh % s.refiner_spatial_stride != 0 {
        bail!("the size must be a multiple of {}", s.refiner_spatial_stride);
    }
    oxinfer::gpu::init(&oxinfer::platform::detect(), oxinfer::platform::DevicePref::Auto)?;
    eprintln!("[device: {}]", oxinfer::gpu::active().map_or("cpu", |b| b.name()));
    let t0 = Instant::now();
    let lf = ModelFiles::open_file(lat, false)?;
    let shape = lf.info("video").context("no video latents")?.shape.clone();
    let video = lf.f32("video")?;
    let audio_rows = lf.info("audio").map_or(0, |i| i.shape[0]);
    let [c, t, h, w] = shape[..] else {
        bail!("video latents of shape {shape:?}")
    };
    // 1. Text (the encoder is freed before the refiner loads).
    let (text, null) = {
        let te = oxinfer::magi2::text::TextEncoder::new(&dir.join("text_encoder"))?;
        let mut enc = te.encode(&[prompt, pipeline::NEGATIVE_PROMPT], Quant::Bf16)?;
        let null = enc.pop().unwrap();
        (enc.pop().unwrap(), null)
    };
    eprintln!("[text encoded in {:.1}s]", t0.elapsed().as_secs_f64());
    // 2. The refiner.
    let files = ModelFiles::open(&dir.join("refiner"), false)?;
    let rc = RefinerConfig::from_files(&files, RefinerConfig::release())?;
    let tl = Instant::now();
    let rf = Refiner::load(rc.clone(), &files, Quant::Bf16)?;
    eprintln!("[refiner loaded in {:.1}s]", tl.elapsed().as_secs_f64());
    let d = Dims {
        c,
        t,
        h,
        w,
        audio_c: rc.audio_in,
        text_dim: rc.text_in,
        time_channels: 0,
    };
    // The preview's draws first: the renoising continues the run's stream.
    let mut noise = Noise::new(seed);
    noise.gauss(c * t * h * w);
    noise.gauss(audio_rows * rc.audio_in);
    let (gh, gw) = (rh / s.refiner_spatial_stride, rw / s.refiner_spatial_stride);
    let grid = [2 * t - 1, gh, gw];
    eprintln!(
        "[refining {t}x{h}x{w} latents to {grid:?}: {} video tokens a pass, {} steps]",
        grid.iter().product::<usize>(),
        s.refiner_steps
    );
    let f = |x: &Packed| rf.forward(x, grid);
    let cout = rc.video_in.max(rc.audio_in);
    let ts = Instant::now();
    let mut last = Instant::now();
    let refined = pipeline::refine(&f, cout, &text, &null, &video, &d, (gh, gw), &s, &mut noise, &mut |i, n| {
        eprintln!("[refiner step {i}/{n}: {:.1}s]", last.elapsed().as_secs_f64());
        last = Instant::now();
    })?;
    let dt = ts.elapsed().as_secs_f64();
    eprintln!(
        "[refined in {dt:.1}s ({:.1}s a step); device memory {:?}]",
        dt / s.refiner_steps as f64,
        rf.device_bytes()
            .map(|(w, b)| format!("{:.2} GB weights + {:.2} GB rows", w as f64 / 1e9, b as f64 / 1e9))
    );
    drop(rf);
    drop(files);
    let mut tz = oxinfer::magi2::tiny::Tensors::default();
    tz.put("video", &[c, grid[0], gh, gw], refined.clone());
    tz.write(&out.with_extension("safetensors"))?;
    // 3. The decode.
    let td = Instant::now();
    let dec = oxinfer::magi2::load_video_decoder(dir, oxinfer::magi2::VideoDecoderKind::TurboPreview)?;
    let fr = dec.decode(&refined, grid[0], gh, gw)?;
    eprintln!(
        "[decoded {} frames of {}x{} in {:.1}s]",
        fr.frames.len(),
        fr.width,
        fr.height,
        td.elapsed().as_secs_f64()
    );
    let fps = format!("{}", s.fps * 2.0);
    let size = format!("{}x{}", fr.width, fr.height);
    let mut ff = std::process::Command::new("ffmpeg")
        .args([
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            &size,
            "-r",
            &fps,
            "-i",
            "-",
        ])
        .args(["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "16"])
        .arg(out)
        .stdin(std::process::Stdio::piped())
        .spawn()
        .context("ffmpeg")?;
    {
        let mut si = ff.stdin.take().context("ffmpeg stdin")?;
        for f in &fr.frames {
            si.write_all(f)?;
        }
    }
    if !ff.wait()?.success() {
        bail!("ffmpeg failed");
    }
    eprintln!("[wrote {} | {:.1}s]", out.display(), t0.elapsed().as_secs_f64());
    Ok(())
}
