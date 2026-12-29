//! A few layers of MAGI-2-preview's real transformer: the device's whole-pass session against
//! the layer-by-layer path (and the CPU's), on a guided packed batch of random latents and text
//! rows:
//!
//! ```text
//! cargo run --release --example magi2_dev_check -- PREVIEW_DIR 0,2,39 [q4|q8|bf16] [T H W] [cpu]
//! ```
//!
//! `T H W`: the latent grid (default 7 16 28, the docs' 448x256 2 s run); audio rows `25 s`
//! with `s = (4 (T - 1) + 1) / 25`; text rows 300 and 400. `cpu`: also the CPU path.

use anyhow::{Context, Result};
use oxinfer::magi2::config::DitConfig;
use oxinfer::magi2::data::{self, Dims, Item};
use oxinfer::magi2::dit::{Dit, dev::Opts};
use oxinfer::model::Quant;
use oxinfer::safetensors::ModelFiles;
use std::path::Path;
use std::time::Instant;

struct Rng(u64);

impl Rng {
    /// About N(0, 1) (a sum of four uniforms).
    fn n(&mut self) -> f32 {
        let mut s = 0f32;
        for _ in 0..4 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            s += (self.0 >> 40) as f32 / (1u64 << 24) as f32 - 0.5;
        }
        s * 1.732
    }
    fn v(&mut self, n: usize, s: f32) -> Vec<f32> {
        (0..n).map(|_| self.n() * s).collect()
    }
}

fn rel(a: &[f32], b: &[f32]) -> (f64, f64) {
    let (mut d, mut w, mut mx, mut mb) = (0f64, 0f64, 0f64, 0f64);
    for (&x, &y) in a.iter().zip(b) {
        d += ((x - y) as f64).powi(2);
        w += (y as f64).powi(2);
        mx = mx.max((x - y).abs() as f64);
        mb = mb.max(y.abs() as f64);
    }
    ((d / w.max(1e-30)).sqrt(), mx / mb.max(1e-30))
}

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let dir = Path::new(a.get(1).context("PREVIEW_DIR")?);
    let layers: Option<Vec<usize>> = match a.get(2).map(String::as_str) {
        None | Some("all") => None,
        Some(s) => Some(s.split(',').map(|x| x.parse().unwrap()).collect()),
    };
    let q = match a.get(3).map(String::as_str) {
        Some("q8") => Quant::Q8,
        Some("bf16") => Quant::Bf16,
        _ => Quant::Q4,
    };
    let num = |i: usize, d: usize| a.get(i).and_then(|v| v.parse().ok()).unwrap_or(d);
    let (lt, lh, lw) = (num(4, 7), num(5, 16), num(6, 28));
    let cpu = a.iter().any(|v| v == "cpu");
    oxinfer::gpu::init(&oxinfer::platform::detect(), oxinfer::platform::DevicePref::Auto)?;
    eprintln!("[device: {}]", oxinfer::gpu::active().map_or("cpu", |b| b.name()));
    let files = ModelFiles::open(dir, false)?;
    let cfg = DitConfig::from_files(&files, DitConfig::preview())?;
    let t0 = Instant::now();
    let dit = Dit::load_with(cfg.clone(), &files, Quant::Bf16, q, layers.as_deref())?;
    eprintln!("[loaded layers {layers:?} in {:.1}s]", t0.elapsed().as_secs_f64());
    let d = Dims {
        c: cfg.video_in,
        t: lt,
        h: lh,
        w: lw,
        audio_c: cfg.audio_in,
        text_dim: cfg.text_in,
        time_channels: cfg.time_channels,
    };
    let frames = 4 * (lt - 1) + 1;
    let na = frames;
    let mut r = Rng(42);
    let video = r.v(cfg.video_in * lt * lh * lw, 1.0);
    let audio = r.v(na * cfg.audio_in, 1.0);
    let (text, null) = (r.v(300 * cfg.text_in, 2.0), r.v(400 * cfg.text_in, 2.0));
    let t = 0.8;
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
    let env = Opts::from_env();
    let time = |o: Option<Opts>| -> Result<(Vec<f32>, bool, f64)> {
        let t1 = Instant::now();
        let (out, on) = dit.forward_on(&p, o)?;
        Ok((out, on, t1.elapsed().as_secs_f64()))
    };
    // The first device pass uploads; time the second.
    let _ = time(Some(env))?;
    let (dev, on, td) = time(Some(env))?;
    let (host, _, th) = time(None)?;
    let (l2, mx) = rel(&dev, &host);
    println!(
        "magi2 dev check: {} tokens, layers {layers:?}, experts {q:?}: session {on} {td:.2}s, layer by layer {th:.2}s; rel L2 {l2:.3e}, max {mx:.3e} of the largest",
        p.len()
    );
    // The network's own sensitivity: the session with the other attention operands (pairs of
    // halves, about float32), against the first session and the layer-by-layer path.
    if a.iter().any(|v| v == "split") {
        let o = Opts {
            split_attention: !env.split_attention,
            ..env
        };
        let (other, _, ts) = time(Some(o))?;
        let (l2s, mxs) = rel(&other, &dev);
        let (l2h, mxh) = rel(&other, &host);
        println!(
            "  session, split attention {} ({ts:.2}s): against the other session rel L2 {l2s:.3e} max {mxs:.3e}; against layer by layer rel L2 {l2h:.3e} max {mxh:.3e}",
            o.split_attention
        );
    }
    if cpu {
        let t1 = Instant::now();
        let (c, _) = oxinfer::gpu::on_cpu(|| dit.forward_on(&p, None))?;
        let tc = t1.elapsed().as_secs_f64();
        let (l2c, mxc) = rel(&dev, &c);
        let (l2h, mxh) = rel(&host, &c);
        println!("  against the CPU ({tc:.2}s): session rel L2 {l2c:.3e} max {mxc:.3e}; layer by layer rel L2 {l2h:.3e} max {mxh:.3e}");
    }
    print!(
        "{}",
        oxinfer::gpu::active().and_then(|b| b.stats()).map(|s| s + "\n").unwrap_or_default()
    );
    Ok(())
}
