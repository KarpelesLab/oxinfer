//! MAGI-2's video VAEs on the released weights against the PyTorch reference's outputs
//! (`tools/magi2_vae_real.py`; docs/magi2.md, "Video VAE"):
//!
//! ```text
//! magi2_vae_check REF_DIR WAN_PTH TURBO_DIR   # encode, Wan2.2 decode, TurboVAED decode
//! magi2_vae_check turbo TURBO_DIR T H W       # TurboVAED decode speed of random latents
//! magi2_vae_check wan WAN_PTH T H W           # Wan2.2 encode + decode speed of a random clip
//! ```
//!
//! `MAGI2_COMPARE_CPU=1`: the speed modes also run the CPU path and compare; `MAGI2_REPEAT=n`:
//! the `wan` mode's encode and decode n times; `MAGI2_COMPARE_TILES=1`: it also decodes with the
//! tiling switched (`OXINFER_MAGI2_WAN_TILING` sets it) and compares; `MAGI2_SMOOTH=1`: its clip
//! is the reference script's synthetic one instead of noise (and the decode is compared with it).
//!
//! REF_DIR holds the script's outputs; TURBO_DIR is the preview's `turbo_vae/` or
//! sand-ai/MAGI-2-TurboVAED. `MAGI2_SKIP_WAN_DECODE=1` leaves the (slow) Wan2.2 decode out.
//! The accelerator is the platform's default (`MAGI2_CPU=1`: none). TurboVAED's decode runs on
//! CUDA when it is active; the Wan2.2 VAE's convolutions go to the accelerator layer by layer.

use anyhow::{Context, Result, bail};
use oxinfer::magi2::turbo_vaed::TurboVaed;
use oxinfer::magi2::wan_vae::{Clip, Latents, Tiling, WanVae};
use std::path::Path;
use std::time::Instant;

fn read(dir: &Path, name: &str) -> Result<(Vec<f32>, Vec<usize>)> {
    let case: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.join("case.json"))?)?;
    let shape: Vec<usize> = case[name]
        .as_array()
        .context("shape")?
        .iter()
        .map(|v| v.as_u64().unwrap() as usize)
        .collect();
    let b = std::fs::read(dir.join(format!("{name}.bin")))?;
    let v: Vec<f32> = b.chunks(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
    if v.len() != shape.iter().product::<usize>() {
        bail!("{name}: {} values for {shape:?}", v.len());
    }
    Ok((v, shape))
}

/// `[3, t, h, w]` to `[t, h, w, 3]`.
fn channels_last(v: &[f32], s: &[usize]) -> Vec<f32> {
    let (t, h, w) = (s[1], s[2], s[3]);
    let mut out = vec![0f32; v.len()];
    for c in 0..3 {
        for p in 0..t * h * w {
            out[p * 3 + c] = v[c * t * h * w + p];
        }
    }
    out
}

/// Max abs difference, rel L2 and PSNR (on `[0, 1]`, the values being in `[-1, 1]`).
fn compare(name: &str, ours: &[f32], want: &[f32]) {
    let (mut d2, mut w2, mut mx) = (0f64, 0f64, 0f64);
    for (&a, &b) in ours.iter().zip(want) {
        let d = (a - b) as f64;
        d2 += d * d;
        w2 += (b as f64) * (b as f64);
        mx = mx.max(d.abs());
    }
    let mse01 = d2 / 4.0 / ours.len() as f64;
    println!(
        "{name}: max abs {mx:.3e}, rel L2 {:.3e}, PSNR {:.1} dB",
        (d2 / w2.max(1e-30)).sqrt(),
        10.0 * (1.0 / mse01.max(1e-30)).log10()
    );
}

/// `tools/magi2_vae_real.py`'s synthetic clip (`[t, h, w, 3]`): drifting colour gradients, a
/// moving disc, fine stripes.
fn smooth(t: usize, h: usize, w: usize) -> Vec<f32> {
    let lin = |i: usize, n: usize| -1.0 + 2.0 * i as f32 / (n.max(2) - 1) as f32;
    let mut out = Vec::with_capacity(t * h * w * 3);
    for f in 0..t {
        let tf = f as f32;
        let (cx, cy) = (0.5 * (0.2 * tf).sin(), 0.4 * (0.17 * tf).cos());
        for yi in 0..h {
            let y = lin(yi, h);
            for xi in 0..w {
                let x = lin(xi, w);
                let disc = if (x - cx).powi(2) + (y - cy).powi(2) < 0.1 { 1.0 } else { 0.0 };
                let r = 0.6 * (2.0 * x + 0.15 * tf).sin() * (1.5 * y).cos();
                let g = 0.5 * (3.0 * y - 0.1 * tf).cos() + 0.2 * (20.0 * x).sin();
                let b = 0.7 * (1.2 * (x + y) + 0.2 * tf).sin();
                out.extend([
                    (r + 0.8 * disc).clamp(-1.0, 1.0),
                    (g - 0.6 * disc).clamp(-1.0, 1.0),
                    (b + 0.3 * disc).clamp(-1.0, 1.0),
                ]);
            }
        }
    }
    out
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if std::env::var("MAGI2_CPU").is_err() {
        oxinfer::gpu::init(&oxinfer::platform::detect(), oxinfer::platform::DevicePref::Auto)?;
    }
    println!(
        "accelerator: {}",
        oxinfer::gpu::active().map_or("none".to_string(), |b| b.name().to_string())
    );
    let cmp = std::env::var("MAGI2_COMPARE_CPU").is_ok();
    if args.first().map(String::as_str) == Some("turbo") {
        let [_, dir, t, h, w] = &args[..] else {
            bail!("usage: magi2_vae_check turbo TURBO_DIR T H W")
        };
        let (t, h, w): (usize, usize, usize) = (t.parse()?, h.parse()?, w.parse()?);
        let v = TurboVaed::load_dir(Path::new(dir))?;
        let mut rng = oxinfer::sd::ops::Rng::new(7);
        let z = Latents::new(48, t, h, w, rng.normals(48 * t * h * w))?;
        let mut last = Vec::new();
        for i in 0..2 {
            let t0 = Instant::now();
            let mut n = 0;
            last.clear();
            v.decode_with(&z, &mut |_, f, _, _| {
                n += 1;
                if cmp {
                    last.extend_from_slice(f);
                }
                Ok(())
            })?;
            println!(
                "TurboVAED decode {t} x {h} x {w} -> {n} frames of {}x{}{}: {:.2} s",
                16 * w,
                16 * h,
                if i == 0 { " (first)" } else { "" },
                t0.elapsed().as_secs_f64()
            );
        }
        if cmp {
            let t0 = Instant::now();
            let host = oxinfer::gpu::on_cpu(|| v.decode(&z))?;
            println!("TurboVAED decode on the CPU: {:.2} s", t0.elapsed().as_secs_f64());
            compare("TurboVAED decode vs the CPU", &last, &host.data);
        }
        return Ok(());
    }
    if args.first().map(String::as_str) == Some("wan") {
        let [_, pth, t, h, w] = &args[..] else {
            bail!("usage: magi2_vae_check wan WAN_PTH T H W")
        };
        let (t, h, w): (usize, usize, usize) = (t.parse()?, h.parse()?, w.parse()?);
        let mut vae = WanVae::load(Path::new(pth), true)?;
        let mut rng = oxinfer::sd::ops::Rng::new(9);
        let clip = Clip::new(
            t,
            h,
            w,
            if std::env::var("MAGI2_SMOOTH").is_ok() {
                smooth(t, h, w)
            } else {
                rng.normals(t * h * w * 3).into_iter().map(|v| (v * 0.5).clamp(-1.0, 1.0)).collect()
            },
        )?;
        let runs: usize = std::env::var("MAGI2_REPEAT").ok().and_then(|v| v.parse().ok()).unwrap_or(1).max(1);
        let (mut lat, mut dec) = (None, None);
        for _ in 0..runs {
            let t0 = Instant::now();
            lat = Some(vae.encode(&clip)?);
            println!("Wan2.2 encode of {t} frames of {w}x{h}: {:.2} s", t0.elapsed().as_secs_f64());
            if std::env::var("MAGI2_SKIP_WAN_DECODE").is_err() {
                let t0 = Instant::now();
                let l = lat.as_ref().unwrap();
                dec = Some(vae.decode(l, &mut |_, _| {})?);
                println!("Wan2.2 decode of {} latent frames: {:.2} s", l.t, t0.elapsed().as_secs_f64());
            }
        }
        let lat = lat.unwrap();
        if let (Some(dec), Ok(_)) = (&dec, std::env::var("MAGI2_SMOOTH")) {
            compare("Wan2.2 encode + decode against the input clip", &dec.data, &clip.data);
        }
        if let (Some(dec), Ok(_)) = (&dec, std::env::var("MAGI2_COMPARE_TILES")) {
            let tiled = vae.tiled(&lat);
            vae.tiling = if tiled { Tiling::Off } else { Tiling::On };
            let t0 = Instant::now();
            let other = vae.decode(&lat, &mut |_, _| {})?;
            println!(
                "Wan2.2 decode {}: {:.2} s",
                if tiled { "untiled" } else { "tiled" },
                t0.elapsed().as_secs_f64()
            );
            compare(
                "Wan2.2 decode, tiled vs untiled",
                if tiled { &dec.data } else { &other.data },
                if tiled { &other.data } else { &dec.data },
            );
        }
        if cmp {
            let host = oxinfer::gpu::on_cpu(|| vae.encode(&clip))?;
            compare("Wan2.2 encode vs the CPU", &lat.data, &host.data);
            if let Some(dec) = &dec {
                let host = oxinfer::gpu::on_cpu(|| vae.decode(&lat, &mut |_, _| {}))?;
                compare("Wan2.2 decode vs the CPU", &dec.data, &host.data);
            }
        }
        return Ok(());
    }
    let [refd, wan, turbo] = &args[..] else {
        bail!("usage: magi2_vae_check REF_DIR WAN_PTH TURBO_DIR")
    };
    let refd = Path::new(refd);
    let (clip, cs) = read(refd, "clip")?;
    let clip = Clip::new(cs[1], cs[2], cs[3], channels_last(&clip, &cs))?;
    let t0 = Instant::now();
    let vae = WanVae::load(Path::new(wan), true)?;
    println!("Wan2.2 VAE loaded in {:.2} s", t0.elapsed().as_secs_f64());
    let t0 = Instant::now();
    let lat = vae.encode(&clip)?;
    println!(
        "Wan2.2 encode of {} frames of {}x{}: {:.2} s",
        clip.t,
        clip.w,
        clip.h,
        t0.elapsed().as_secs_f64()
    );
    let (want, ls) = read(refd, "wan_latents")?;
    if [lat.c, lat.t, lat.h, lat.w] != ls[..] {
        bail!("latents {:?} vs {ls:?}", [lat.c, lat.t, lat.h, lat.w]);
    }
    compare("Wan2.2 encode (latents)", &lat.data, &want);
    // The decoders take the reference's latents, so that they are compared alone.
    let zref = Latents::new(ls[0], ls[1], ls[2], ls[3], want)?;
    if std::env::var("MAGI2_SKIP_WAN_DECODE").is_err() {
        let t0 = Instant::now();
        let dec = vae.decode(&zref, &mut |_, _| {})?;
        println!("Wan2.2 decode of {} latent frames: {:.2} s", zref.t, t0.elapsed().as_secs_f64());
        let (want, s) = read(refd, "wan_decode")?;
        compare("Wan2.2 decode", &dec.data, &channels_last(&want, &s));
        compare("Wan2.2 decode against the input clip", &dec.data, &clip.data);
    }
    drop(vae);
    let t0 = Instant::now();
    let tv = TurboVaed::load_dir(Path::new(turbo))?;
    println!("TurboVAED loaded in {:.2} s", t0.elapsed().as_secs_f64());
    let t0 = Instant::now();
    let dec = tv.decode(&zref)?;
    println!("TurboVAED decode of {} latent frames: {:.2} s", zref.t, t0.elapsed().as_secs_f64());
    for (name, what) in [("turbo_f32", "float32, bf16 weights"), ("turbo_bf16", "bfloat16 (the pipeline)")] {
        let (want, s) = read(refd, name)?;
        compare(
            &format!("TurboVAED decode vs the reference in {what}"),
            &dec.data,
            &channels_last(&want, &s),
        );
    }
    let clamped: Vec<f32> = dec.data.iter().map(|v| v.clamp(-1.0, 1.0)).collect();
    compare("TurboVAED decode against the input clip", &clamped, &clip.data);
    Ok(())
}
