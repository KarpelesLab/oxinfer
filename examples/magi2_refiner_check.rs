//! MAGI-2-preview's real refiner on the card against its CPU path, on random latents and text
//! rows (one sequence: `T x H x W` video tokens, then `N` text rows):
//!
//! ```text
//! cargo run --release --example magi2_refiner_check -- REFINER_DIR T,H,W N [both|device] [passes]
//! ```
//!
//! `device`: the device forward alone (`passes` times), for its time and memory at sizes the CPU
//! path does not reach.

use anyhow::{Context, Result, bail};
use oxinfer::magi2::config::RefinerConfig;
use oxinfer::magi2::data::{self, Dims};
use oxinfer::magi2::pipeline::Noise;
use oxinfer::magi2::refiner::Refiner;
use oxinfer::model::Quant;
use oxinfer::safetensors::ModelFiles;
use std::path::Path;
use std::time::Instant;

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let dir = Path::new(a.get(1).context("REFINER_DIR")?);
    let g: Vec<usize> = a.get(2).context("T,H,W")?.split(',').map(|x| x.parse()).collect::<Result<_, _>>()?;
    if g.len() != 3 {
        bail!("T,H,W");
    }
    let grid = [g[0], g[1], g[2]];
    let nt: usize = a.get(3).map_or(Ok(64), |s| s.parse())?;
    let both = a.get(4).is_none_or(|m| m == "both");
    let passes: usize = a.get(5).map_or(Ok(1), |s| s.parse())?;
    oxinfer::gpu::init(&oxinfer::platform::detect(), oxinfer::platform::DevicePref::Auto)?;
    eprintln!("[device: {}]", oxinfer::gpu::active().map_or("cpu", |b| b.name()));
    let files = ModelFiles::open(dir, false)?;
    let cfg = RefinerConfig::from_files(&files, RefinerConfig::release())?;
    let t0 = Instant::now();
    let rf = Refiner::load(cfg.clone(), &files, Quant::Bf16)?;
    eprintln!("[refiner loaded in {:.1}s]", t0.elapsed().as_secs_f64());
    let d = Dims {
        c: cfg.video_in,
        t: grid[0],
        h: grid[1],
        w: grid[2],
        audio_c: cfg.audio_in,
        text_dim: cfg.text_in,
        time_channels: 0,
    };
    let nv: usize = grid.iter().product();
    let mut noise = Noise::new(7);
    let video = noise.gauss(nv * cfg.video_in);
    // Text rows of about the size of Qwen3.5's hidden states.
    let text: Vec<f32> = noise.gauss(nt * cfg.text_in).iter().map(|v| v * 2.0).collect();
    let p = data::pack_refiner(&video, &[], &text, &d);
    let mut dev = Vec::new();
    for i in 0..passes {
        let t1 = Instant::now();
        dev = rf.forward(&p, grid)?;
        eprintln!(
            "[pass {i}: {} tokens in {:.2}s; device memory {:?}]",
            p.len(),
            t1.elapsed().as_secs_f64(),
            rf.device_bytes()
                .map(|(w, b)| format!("{:.2} GB weights + {:.2} GB rows", w as f64 / 1e9, b as f64 / 1e9))
        );
    }
    if !both {
        return Ok(());
    }
    let t2 = Instant::now();
    let host = oxinfer::gpu::on_cpu(|| rf.forward_host(&p, grid))?;
    let dt = t2.elapsed().as_secs_f64();
    let cout = dev.len() / p.len();
    let vel = |y: &[f32]| y[..nv * cout].to_vec();
    let (a, b) = (vel(&dev), vel(&host));
    let m = b.iter().fold(0f32, |m, v| m.max(v.abs()));
    let e = a.iter().zip(&b).fold(0f32, |e, (x, y)| e.max((x - y).abs()));
    let num: f64 = a.iter().zip(&b).map(|(x, y)| ((x - y) as f64).powi(2)).sum();
    let den: f64 = b.iter().map(|y| (*y as f64).powi(2)).sum();
    let dot: f64 = a.iter().zip(&b).map(|(x, y)| *x as f64 * *y as f64).sum();
    let na: f64 = a.iter().map(|x| (*x as f64).powi(2)).sum();
    println!(
        "magi2 refiner check: {} tokens ({grid:?} + {nt} text), {} layers: max abs {e:.3e} ({:.3e} of max {m:.3}), rel L2 {:.3e}, cosine {:.6}; CPU forward {dt:.1}s",
        p.len(),
        cfg.layers,
        e / m,
        (num / den).sqrt(),
        dot / (na.sqrt() * den.sqrt())
    );
    Ok(())
}
