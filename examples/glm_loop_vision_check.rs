//! Compares GLM-5.4's vision tower and image processor in oxinfer with a reference written by
//! `tools/glm_loop_vision_real.py` (the real weights) or `tools/glm_loop_tiny.py --vision`:
//! `image_rgb` `[h, w, 3]` (U8), `pixel_values`, `image_features`.
//!
//! ```text
//! glm_loop_vision_check MODEL REF.safetensors
//! ```

use anyhow::{Context, Result};
use oxinfer::glm_loop_vision::{GlmVisionConfig, GlmVisionTower, preprocess_image};
use oxinfer::safetensors::{ModelFiles, SafeTensors};
use std::path::Path;

fn f32s(st: &SafeTensors, name: &str) -> Result<Vec<f32>> {
    Ok(st.bytes(name)?.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect())
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let usage = "usage: glm_loop_vision_check MODEL REF.safetensors";
    let dir = std::path::PathBuf::from(args.next().context(usage)?);
    let refp = args.next().context(usage)?;
    oxinfer::gpu::init(&oxinfer::platform::detect(), oxinfer::platform::DevicePref::Cpu)?;
    let files = ModelFiles::open(&dir, false)?;
    let vc = GlmVisionConfig::load(&dir)?.context("not a GLM-5.4 checkpoint with a vision_config")?;
    let tower = GlmVisionTower::load(vc.clone(), &files)?;
    let st = SafeTensors::open(Path::new(&refp), true)?;
    let info = st.info("image_rgb").context("image_rgb")?;
    let (h, w) = (info.shape[0], info.shape[1]);
    let px = preprocess_image(st.bytes("image_rgb")?, w, h, &vc, 0)?;
    let pref = f32s(&st, "pixel_values")?;
    let pd = pref.iter().zip(&px.data).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    println!(
        "pixels: {w}x{h} -> grid {:?}, {} values (reference {}), max diff {pd:.3e}",
        px.grid,
        px.data.len(),
        pref.len()
    );
    let t0 = std::time::Instant::now();
    let feats = tower.encode(&px);
    let secs = t0.elapsed().as_secs_f64();
    let fref = f32s(&st, "image_features")?;
    let (mut max, mut num, mut den) = (0f32, 0f64, 0f64);
    for (a, b) in feats.iter().zip(&fref) {
        max = max.max((a - b).abs());
        num += ((a - b) as f64).powi(2);
        den += (*b as f64).powi(2);
    }
    let n = fref.len() as f64;
    println!(
        "features: {} tokens ({:.2}s), max diff {max:.3e}, rms {:.3}, relative L2 {:.3e}",
        feats.len() / vc.out_hidden_size,
        secs,
        (den / n).sqrt(),
        (num / den).sqrt()
    );
    Ok(())
}
