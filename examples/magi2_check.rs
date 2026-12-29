//! A few layers of MAGI-2-preview's real transformer against the reference
//! (`tools/magi2_real_ref.py` writes the inputs and its output):
//!
//! ```text
//! cargo run --release --example magi2_check -- PREVIEW_DIR ref.safetensors 0,2,39 [cpu|auto] [bf16|q8|q4]
//! ```
//!
//! The last argument is the routed experts' format (the dense projections stay bf16).

use anyhow::{Context, Result};
use oxinfer::magi2::config::DitConfig;
use oxinfer::magi2::data::{self, Dims, Item};
use oxinfer::magi2::dit::Dit;
use oxinfer::model::Quant;
use oxinfer::safetensors::ModelFiles;
use std::path::Path;

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let dir = Path::new(a.get(1).context("PREVIEW_DIR")?);
    let reff = Path::new(a.get(2).context("ref.safetensors")?);
    let layers: Vec<usize> = a
        .get(3)
        .map_or("0,2,39", String::as_str)
        .split(',')
        .map(|x| x.parse().unwrap())
        .collect();
    let dev = match a.get(4).map(String::as_str) {
        Some("cpu") | None => oxinfer::platform::DevicePref::Cpu,
        _ => oxinfer::platform::DevicePref::Auto,
    };
    let q = match a.get(5).map(String::as_str) {
        Some("q8") => Quant::Q8,
        Some("q4") => Quant::Q4,
        _ => Quant::Bf16,
    };
    oxinfer::gpu::init(&oxinfer::platform::detect(), dev)?;
    eprintln!("[device: {}]", oxinfer::gpu::active().map_or("cpu", |b| b.name()));
    let r = ModelFiles::open_file(reff, false)?;
    let get = |n: &str| r.f32(n).with_context(|| n.to_string());
    let (video, audio, text, null, t, want) = (get("video")?, get("audio")?, get("text")?, get("null")?, get("t")?[0], get("out")?);
    let vs = r.info("video").unwrap().shape.clone();
    let files = ModelFiles::open(dir, false)?;
    let cfg = DitConfig::from_files(&files, DitConfig::preview())?;
    let t0 = std::time::Instant::now();
    let dit = Dit::load_with(cfg.clone(), &files, Quant::Bf16, q, Some(&layers))?;
    eprintln!("[loaded layers {layers:?} in {:.1}s]", t0.elapsed().as_secs_f64());
    let d = Dims {
        c: vs[0],
        t: vs[1],
        h: vs[2],
        w: vs[3],
        audio_c: cfg.audio_in,
        text_dim: cfg.text_in,
        time_channels: cfg.time_channels,
    };
    let items = [
        Item {
            video: &video,
            audio: &audio,
            text: &text,
            images: &[],
            t,
        },
        Item {
            video: &video,
            audio: &audio,
            text: &null,
            images: &[],
            t,
        },
    ];
    let p = data::pack_preview(&items, &d);
    let t1 = std::time::Instant::now();
    let out = dit.forward(&p)?;
    let dt = t1.elapsed().as_secs_f64();
    let m = want.iter().fold(0f32, |m, v| m.max(v.abs()));
    let e = out.iter().zip(&want).fold(0f32, |e, (x, y)| e.max((x - y).abs()));
    let num: f64 = out.iter().zip(&want).map(|(x, y)| ((x - y) as f64).powi(2)).sum();
    let den: f64 = want.iter().map(|y| (*y as f64).powi(2)).sum();
    println!(
        "magi2 check: {} tokens, layers {layers:?}, experts {q:?}: max abs {e:.3e} ({:.3e} of max {m:.3}), rel L2 {:.3e}, forward {dt:.2}s",
        p.len(),
        e / m,
        (num / den).sqrt()
    );
    Ok(())
}
