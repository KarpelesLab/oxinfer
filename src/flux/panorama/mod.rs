//! HunyuanWorld-1.0 equirectangular panoramas. The text adapter runs on FLUX.1 dev,
//! the other three on FLUX.1 Fill dev. In all four cases the output is a 2:1
//! longitude/latitude map with the horizon at the equator.

mod projection;

pub use projection::perspective;

use super::Options;
use anyhow::{Result, bail};

/// Which HunyuanWorld-1.0 adapter the pipeline was loaded with.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    /// PanoDiT-Text, text to panorama.
    Text,
    /// PanoDiT-Image, a perspective photo to panorama.
    Image,
    /// PanoInpaint-Scene, complete a scene behind foreground objects.
    Scene,
    /// PanoInpaint-Sky, complete the sky behind the scene.
    Sky,
}

impl Mode {
    /// Generation settings from the PanoDiT and PanoInpaint demos. For a smaller
    /// panorama, set both dimensions, keeping the 2:1 aspect ratio.
    pub fn options(self) -> Options {
        let (guidance, true_cfg_scale, seed) = match self {
            Self::Text => (30., 1., 42),
            Self::Image => (30., 2., 42),
            Self::Scene => (30., 5., 25),
            Self::Sky => (20., 5., 25),
        };
        Options {
            width: Some(1920),
            height: Some(960),
            steps: Some(50),
            max_sequence_length: Some(512),
            guidance: Some(guidance),
            true_cfg_scale,
            seed,
            ..Default::default()
        }
    }
}

fn check_size(w: usize, h: usize) -> Result<()> {
    if h == 0 || !h.is_multiple_of(16) || h.checked_mul(2) != Some(w) {
        bail!("HunyuanWorld expects a 2:1 panorama with height a multiple of 16, got {w}x{h}");
    }
    // Cap runaway allocations before projecting the input or preparing transformer
    // activations. At 8192 x 4096, even an f32 image alone takes 384 MiB.
    if h > 4096 {
        bail!("panorama size {w}x{h} exceeds 8192x4096");
    }
    Ok(())
}
