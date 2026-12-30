//! HunyuanWorld-1.0 panorama and layered scene generation.
//!
//! The panorama, per-pixel distances and masks share a 2:1 equirectangular
//! grid. Distances are measured from the camera centre along each ray.

pub mod depth;
pub mod mesh;
pub mod moge;
pub mod scene;
pub mod segment;
pub mod sr;

use crate::video::RgbImage;
use anyhow::{Result, ensure};

fn check_panorama(pano: &RgbImage) -> Result<()> {
    let (w, h) = (pano.width, pano.height);
    ensure!(
        h >= 2 && h.checked_mul(2) == Some(w),
        "expected a 2:1 equirectangular panorama, got {w}x{h}"
    );
    ensure!(
        w.checked_mul(h).and_then(|n| n.checked_mul(3)) == Some(pano.data.len()),
        "invalid RGB buffer for {w}x{h} panorama"
    );
    Ok(())
}

pub use crate::flux::panorama::Mode;
use crate::flux::{self, LoadOptions, Pipeline};
use anyhow::Context;
use std::path::{Path, PathBuf};

/// Tencent's Hugging Face repository. The FLUX bases are separate downloads.
pub const REPO: &str = "tencent/HunyuanWorld-1";

const MODES: [Mode; 4] = [Mode::Text, Mode::Image, Mode::Scene, Mode::Sky];

impl Mode {
    /// Path within the Tencent release.
    pub fn adapter(self) -> &'static str {
        match self {
            Self::Text => "HunyuanWorld-PanoDiT-Text/lora.safetensors",
            Self::Image => "HunyuanWorld-PanoDiT-Image/lora.safetensors",
            Self::Scene => "HunyuanWorld-PanoInpaint-Scene/lora.safetensors",
            Self::Sky => "HunyuanWorld-PanoInpaint-Sky/lora.safetensors",
        }
    }

    /// Official FLUX pipeline compatible with this adapter.
    pub fn base(self) -> &'static str {
        match self {
            Self::Text => "black-forest-labs/FLUX.1-dev",
            _ => "black-forest-labs/FLUX.1-Fill-dev",
        }
    }
}

fn is_id(spec: &str) -> bool {
    [REPO, "tencent/HunyuanWorld-1.0", "HunyuanWorld-1.0", "HunyuanWorld-1"]
        .iter()
        .any(|id| spec.eq_ignore_ascii_case(id))
}

/// A model id or a directory containing at least one official adapter.
/// An existing local directory takes precedence over an id of the same name.
pub fn is_world(path: &Path) -> bool {
    if path.exists() {
        return path.is_dir() && MODES.iter().any(|mode| path.join(mode.adapter()).is_file());
    }
    path.to_str().is_some_and(is_id)
}

/// Files used by the hub's download planner and verifier. Inference resolves
/// only the modes it uses, including when the cache is offline.
pub fn repo_files(names: &[&str]) -> Option<Vec<String>> {
    let files: Vec<_> = MODES
        .iter()
        .map(|m| m.adapter())
        .filter(|p| names.contains(p))
        .map(String::from)
        .collect();
    (!files.is_empty()).then_some(files)
}

/// Resolve and check an official adapter before loading the larger FLUX model.
pub fn resolve_adapter(model: &Path, mode: Mode, cache: Option<&Path>) -> Result<PathBuf> {
    let file = if model.is_dir() {
        let file = model.join(mode.adapter());
        ensure!(file.is_file(), "missing {mode:?} adapter {}", file.display());
        file
    } else {
        ensure!(
            model.to_str().is_some_and(is_id),
            "expected {REPO} or a local HunyuanWorld-1 directory, got {}",
            model.display()
        );
        crate::engine::resolve_file(&format!("{REPO}/{}", mode.adapter()), cache)?
    };
    let rank = flux::lora::check_hunyuan_world(&file)?;
    let expected = if mode == Mode::Sky { 32 } else { 128 };
    ensure!(
        rank == expected,
        "{}: expected rank {expected} for {mode:?}, got {rank}",
        file.display()
    );
    Ok(file)
}

/// Load a panorama pipeline with its adapter and matching FLUX variant.
/// Set `options.base` to a diffusers folder or repo to override the default.
/// A GGUF or single-file transformer can be specified via `options.transformer`.
pub fn load(model: &Path, mode: Mode, mut options: LoadOptions) -> Result<Pipeline> {
    let file = resolve_adapter(model, mode, options.cache_dir.as_deref())?;
    options.loras.insert(0, flux::lora::LoraSpec::new(file, 1.));
    options.vae_encoder = mode != Mode::Text;
    let base = options.base.take().unwrap_or_else(|| mode.base().into());
    let pipe = Pipeline::load(&base, &options)
        .with_context(|| format!("HunyuanWorld {mode:?} needs {} or compatible weights (base {base})", mode.base()))?;
    let c = &pipe.transformer.cfg;
    let channels = if mode == Mode::Text { 64 } else { 384 };
    ensure!(
        c.in_channels == channels && c.guidance_embeds && !pipe.is_chroma(),
        "HunyuanWorld {mode:?} needs {} (guidance-distilled, {channels} input channels), got {} channels",
        mode.base(),
        c.in_channels
    );
    Ok(pipe)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn world_ids_and_checkpoint_layout() {
        for id in [REPO, "tencent/HunyuanWorld-1.0", "hunyuanworld-1.0"] {
            assert!(is_id(id));
        }
        for id in ["tencent/HunyuanVideo", "org/HunyuanWorld-1", "HunyuanWorld-2.0"] {
            assert!(!is_id(id));
        }
        assert_eq!(repo_files(&["lora.safetensors"]), None);
        let names = [Mode::Image.adapter(), "assets/teaser.png", Mode::Sky.adapter()];
        assert_eq!(repo_files(&names).unwrap(), [Mode::Image.adapter(), Mode::Sky.adapter()]);
        assert_ne!(Mode::Text.base(), Mode::Image.base());
        assert_eq!(Mode::Image.base(), Mode::Sky.base());
    }
}
