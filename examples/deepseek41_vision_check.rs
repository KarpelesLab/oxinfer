//! Compares DeepSeek V4.1's vision tower as oxinfer runs it with DeepSeek's own code, on the
//! reference outputs `tools/ref_deepseek41_vision.py` writes (per image `I`: `rgbI`, the decoded
//! pixels; `gridI`; `patchesI`, the preprocessed patches; `embedsI`, the embeddings of the whole
//! image span):
//!
//! ```text
//! deepseek41_vision_check MODEL_DIR|MMPROJ.gguf REF.safetensors [--cpu] [--files IMAGE...]
//! deepseek41_vision_check MODEL_DIR|MMPROJ.gguf --load
//! ```
//!
//! `--load` only loads the tower (every tensor mapped and of the expected size), to try a file
//! whose tensor data was not downloaded (a sparse file with the real header).
//!
//! `MODEL_DIR`: a checkpoint folder with the tower in the official names (and `config.json`);
//! `MMPROJ.gguf`: llama.cpp's `deepseek41v` projector file. Prints, per image, the size of the
//! span, how many patch values differ from the reference's (they are expected to be equal bit
//! for bit) and the largest difference, then for the embeddings the largest absolute error, that
//! error over the largest reference value, the relative L2 error, and the cosine (of the whole
//! span and the smallest of a position). `--files`: the files the first images of `REF` were
//! read from; each is decoded by oxinfer too, and its pixels and resulting embeddings compared
//! with Pillow's (decoders differ in their rounding).

use anyhow::{Context, Result, bail};
use oxinfer::deepseek41_vision as dv;
use oxinfer::safetensors::{ModelFiles, SafeTensors};
use std::path::{Path, PathBuf};

fn f32s(st: &SafeTensors, name: &str) -> Result<Vec<f32>> {
    Ok(st.bytes(name)?.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect())
}

fn i64s(st: &SafeTensors, name: &str) -> Result<Vec<usize>> {
    Ok(st
        .bytes(name)?
        .as_chunks::<8>()
        .0
        .iter()
        .map(|c| i64::from_le_bytes(*c) as usize)
        .collect())
}

/// Largest |a - b|, that over the largest |b|, relative L2 error, cosine, smallest cosine of a row.
fn errors(a: &[f32], b: &[f32], width: usize) -> (f32, f32, f64, f64, f64) {
    let max = a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
    let top = b.iter().map(|x| x.abs()).fold(0f32, f32::max);
    let dot = |x: &[f32], y: &[f32]| x.iter().zip(y).map(|(p, q)| *p as f64 * *q as f64).sum::<f64>();
    let cos = |x: &[f32], y: &[f32]| dot(x, y) / (dot(x, x).sqrt() * dot(y, y).sqrt());
    let d2: f64 = a.iter().zip(b).map(|(x, y)| ((x - y) as f64).powi(2)).sum();
    let row = a
        .chunks(width)
        .zip(b.chunks(width))
        .map(|(x, y)| cos(x, y))
        .fold(f64::INFINITY, f64::min);
    (max, max / top, (d2 / dot(b, b)).sqrt(), cos(a, b), row)
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let usage = "usage: deepseek41_vision_check MODEL_DIR|MMPROJ.gguf REF.safetensors [--cpu] [--files IMAGE...]";
    let model = PathBuf::from(args.next().context(usage)?);
    let refp = args.next().context(usage)?;
    let (mut cpu, mut paths) = (false, Vec::new());
    while let Some(a) = args.next() {
        match a.as_str() {
            "--cpu" => cpu = true,
            "--files" => paths.extend(args.by_ref().map(PathBuf::from)),
            other => bail!("unknown argument {other}"),
        }
    }
    let dev = if cpu {
        oxinfer::platform::DevicePref::Cpu
    } else {
        oxinfer::platform::DevicePref::Auto
    };
    let gpu = oxinfer::gpu::init(&oxinfer::platform::detect(), dev)?;
    println!("device: {}", gpu.map_or("cpu", |g| g.name()));
    let t0 = std::time::Instant::now();
    let (cfg, files) = if oxinfer::gguf::is_gguf(&model) {
        (dv::from_mmproj(&model)?, dv::open_mmproj(&model)?)
    } else {
        let (c, _) = dv::load(&model)?.context("no vision_config in the checkpoint's config.json")?;
        (c, ModelFiles::open(&model, true)?)
    };
    let text_hidden = files.info("aligner.w2.weight").context("no aligner.w2.weight")?.shape[0];
    let tower = dv::DeepSeek41Vision::load(cfg, &files, text_hidden)?;
    println!(
        "tower of {}: {} layers of {} ({} heads, MLP {}), patches of {}, {} x {} merged, at most {} positions an image, at least {} pixels; {} tensors ({}), text width {text_hidden}, loaded in {:.2}s",
        model.display(),
        tower.cfg.num_hidden_layers,
        tower.cfg.hidden_size,
        tower.cfg.num_attention_heads,
        tower.cfg.intermediate_size,
        tower.cfg.patch_size,
        tower.cfg.downsample_ratio,
        tower.cfg.downsample_ratio,
        tower.cfg.max_image_tokens,
        tower.cfg.min_pixels,
        files.names().count(),
        files.info("aligner.w2.weight").map_or("?", |i| i.dtype.as_str()),
        t0.elapsed().as_secs_f64()
    );
    if refp == "--load" {
        return Ok(());
    }
    let st = SafeTensors::open(Path::new(&refp), true)?;
    for i in 0.. {
        let Some(info) = st.info(&format!("rgb{i}")) else { break };
        let (h, w) = (info.shape[0], info.shape[1]);
        let rgb = st.bytes(&format!("rgb{i}"))?;
        let grid = i64s(&st, &format!("grid{i}"))?;
        let want_px = f32s(&st, &format!("patches{i}"))?;
        let want = f32s(&st, &format!("embeds{i}"))?;
        let img = tower.preprocess(rgb, w, h, 0)?;
        let got_grid = [img.n_vit_h, img.n_vit_w, img.plan.n_llm_h, img.plan.n_llm_w];
        if got_grid[..] != grid[..] {
            bail!("image {i} ({w}x{h}): grid {got_grid:?}, the reference's {grid:?}");
        }
        if img.patches.len() != want_px.len() {
            bail!("image {i}: {} patch values, the reference's {}", img.patches.len(), want_px.len());
        }
        let differ = img.patches.iter().zip(&want_px).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
        let px_max = img.patches.iter().zip(&want_px).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        let t = std::time::Instant::now();
        let emb = tower.encode(&img);
        let secs = t.elapsed().as_secs_f64();
        if emb.len() != want.len() || emb.len() != img.plan.tokens() * text_hidden {
            bail!(
                "image {i}: a span of {} positions, the reference's {}",
                emb.len() / text_hidden,
                want.len() / text_hidden
            );
        }
        let (max, rel, l2, cos, row) = errors(&emb, &want, text_hidden);
        println!(
            "image {i}: {w}x{h} -> {}x{} patches, {}x{} cells, {} positions ({secs:.2}s); patches: {differ} of {} differ (max {px_max:.1e}); embeddings: max abs {max:.2e}, / max |ref| {rel:.2e}, rel L2 {l2:.2e}, cosine {cos:.8}, min position cosine {row:.8}",
            img.n_vit_w,
            img.n_vit_h,
            img.plan.n_llm_w,
            img.plan.n_llm_h,
            img.plan.tokens(),
            want_px.len()
        );
        #[cfg(feature = "media")]
        if let Some(p) = paths.get(i) {
            let dec = oxinfer::media::Media::new().load_image(p)?;
            if (dec.width, dec.height) != (w, h) {
                bail!("{}: decoded as {}x{}, the reference's {w}x{h}", p.display(), dec.width, dec.height);
            }
            let dmax = dec.data.iter().zip(rgb).map(|(a, b)| a.abs_diff(*b)).max().unwrap_or(0);
            let dmean = dec.data.iter().zip(rgb).map(|(a, b)| a.abs_diff(*b) as f64).sum::<f64>() / rgb.len() as f64;
            let emb = tower.encode(&tower.preprocess(&dec.data, w, h, 0)?);
            let (max, rel, l2, cos, row) = errors(&emb, &want, text_hidden);
            println!(
                "  {} decoded here: pixels differ from Pillow's by at most {dmax} (mean {dmean:.3}); embeddings: max abs {max:.2e}, / max |ref| {rel:.2e}, rel L2 {l2:.2e}, cosine {cos:.8}, min position cosine {row:.8}",
                p.display()
            );
        }
    }
    let _ = &paths;
    Ok(())
}
