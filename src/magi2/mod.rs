//! Sand AI's MAGI-2 audio-video diffusion models (docs/magi2.md):
//!
//! - `sand-ai/MAGI-2-preview` (Apache-2.0): a 114B / 6B-active MoE transformer ([`dit`]) that
//!   generates a clip with its soundtrack at low resolution (100 steps, guided), then a dense
//!   6.7B refiner ([`refiner`], 5 steps) that takes it to 1088x1920; Qwen3.5-27B as the text
//!   encoder ([`text`]), the Wan2.2 VAE (48 latent channels, 16x space, 4x time), a TurboVAED
//!   fast decoder, and Stable Audio Open's VAE for the sound.
//! - `sand-ai/MAGI-2` (MAGI license, non-commercial): 482B / 27B active, the same layout with
//!   wider layers, 256 experts per head and fused mHC weights ([`magi2_full`]), 16 steps without
//!   guidance, no refiner, the MAGI-2-TurboVAED decoder and the EAR VAE. Built from the preview's
//!   code, the model card and the weight index: not run with weights.
//!
//! The transformers, the text encoding, the sampler ([`sampler`]), the packing of the sequence
//! ([`data`]) and the two-stage pipeline ([`pipeline`]) live here; the video and audio VAEs are
//! reached through [`VideoDecoder`], [`ImageEncoder`] and [`AudioDecoder`] (their ports in
//! `wan_vae`, `turbo_vaed`, [`audio_vae`] and [`ear_vae`]).
//!
//! Ported from the preview's reference (`SandAI-org/MAGI-2-preview`, Apache-2.0, Copyright 2026
//! SandAI).

pub mod audio_vae;
pub mod config;
pub mod data;
pub mod dit;
pub mod ear_vae;
pub mod magi2_full;
pub mod nn;
pub mod pipeline;
pub mod refiner;
pub mod sampler;
pub mod text;
#[doc(hidden)]
pub mod tiny;
pub mod wan_vae;
pub mod turbo_vaed;

use anyhow::{Result, bail};
use std::path::Path;

/// The two Hugging Face repositories.
pub const PREVIEW_REPO: &str = "sand-ai/MAGI-2-preview";
pub const FULL_REPO: &str = "sand-ai/MAGI-2";
/// MAGI-2's own text encoder and video decoder repositories.
pub const FULL_TEXT_REPO: &str = "Qwen/Qwen3.5-27B";
pub const FULL_DECODER_REPO: &str = "sand-ai/MAGI-2-TurboVAED";
pub const FULL_AUDIO_REPO: &str = "earlab/EAR_VAE";

/// Whether `spec` names one of MAGI-2's repositories.
pub fn is_repo(spec: &str) -> bool {
    let s = spec.trim_end_matches('/').to_ascii_lowercase();
    s == PREVIEW_REPO.to_ascii_lowercase() || s == FULL_REPO.to_ascii_lowercase()
}

/// Whether `dir` holds a MAGI-2 release in the preview's layout (a `preview/` transformer and a
/// `text_encoder/`), or MAGI-2's (`model.safetensors.index.json` with `block.layers` names and
/// `pre_adapter` tensors at the top).
pub fn is_release_dir(dir: &Path) -> bool {
    dir.join("preview").join("model.safetensors.index.json").is_file()
        || (dir.join("model.safetensors.index.json").is_file()
            && std::fs::read_to_string(dir.join("model.safetensors.index.json")).is_ok_and(|s| s.contains("pre_adapter.video_embedder")))
}

/// Decoded video: RGB8 frames.
#[derive(Clone, Debug, Default)]
pub struct Frames {
    pub width: usize,
    pub height: usize,
    /// `height * width * 3` bytes each.
    pub frames: Vec<Vec<u8>>,
}

/// A decoded soundtrack.
#[derive(Clone, Debug, Default)]
pub struct Audio {
    pub rate: u32,
    /// One plane per channel.
    pub channels: Vec<Vec<f32>>,
}

/// A video latent decoder (the Wan2.2 VAE's decoder, TurboVAED).
pub trait VideoDecoder {
    /// `latent`: `[48, t, h, w]` (channel-major, as the sampler holds it). Frames of
    /// `16 h x 16 w`, `4 (t - 1) + 1` of them.
    fn decode(&self, latent: &[f32], t: usize, h: usize, w: usize) -> Result<Frames>;
}

/// The Wan2.2 VAE's encoder for a still image (an image-to-video reference).
pub trait ImageEncoder {
    /// `rgb`: `[3, h, w]` in `[-1, 1]`; returns `[48, h / 16, w / 16]`.
    fn encode_image(&self, rgb: &[f32], h: usize, w: usize) -> Result<Vec<f32>>;
}

/// An audio latent decoder (Stable Audio Open's Oobleck VAE: [`audio_vae::SaoAudioVae`], the
/// EAR VAE: [`ear_vae::EarVae`]).
pub trait AudioDecoder {
    /// `rows`: `[l, c]` (the audio tokens as the sampler holds them); returns the soundtrack at
    /// 44.1 kHz (the preview's: decoded at 25 latents per second, then stretched by 441 / 512).
    fn decode(&self, rows: &[f32], l: usize) -> Result<Audio>;
}

fn planar(pcm: Vec<f32>, rate: u32) -> Audio {
    let n = pcm.len() / 2;
    Audio {
        rate,
        channels: pcm.chunks(n.max(1)).map(<[f32]>::to_vec).collect(),
    }
}

impl AudioDecoder for audio_vae::SaoAudioVae {
    fn decode(&self, rows: &[f32], _l: usize) -> Result<Audio> {
        Ok(planar(self.decode_preview(rows)?, 44100))
    }
}

impl AudioDecoder for ear_vae::EarVae {
    fn decode(&self, rows: &[f32], l: usize) -> Result<Audio> {
        // `[l, c]` to `[c, l]`, then the latent statistics' de-normalization (inferred, see
        // docs/magi2.md) and the decoder.
        let c = self.latent_channels();
        let mut z = vec![0f32; rows.len()];
        for i in 0..l {
            for ch in 0..c {
                z[ch * l + i] = rows[i * c + ch];
            }
        }
        Ok(planar(self.decode_normalized(&z)?, self.sample_rate()))
    }
}

/// Which video decoder to load for a release folder.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VideoDecoderKind {
    /// The Wan2.2 VAE's full decoder (`vae/Wan2.2_VAE.pth`).
    Wan,
    /// The preview's TurboV3 fast decoder (`turbo_vae/`).
    TurboPreview,
    /// `sand-ai/MAGI-2-TurboVAED` (diffusers-style `config.json` + `model.safetensors`).
    TurboFull,
}

/// The video decoder of a release folder. The VAE ports live in `wan_vae` / `turbo_vaed`.
pub fn load_video_decoder(dir: &Path, kind: VideoDecoderKind) -> Result<Box<dyn VideoDecoder>> {
    // STUB until `src/magi2/turbo_vaed.rs` and `src/magi2/wan_vae.rs` land: wire them here.
    let _ = (dir, kind);
    bail!("MAGI-2: the video decoder ({kind:?}) is not part of this build yet (src/magi2/turbo_vaed.rs, src/magi2/wan_vae.rs)")
}

/// The Wan2.2 VAE's encoder of a release folder (`vae/Wan2.2_VAE.pth`).
pub fn load_image_encoder(dir: &Path) -> Result<Box<dyn ImageEncoder>> {
    // STUB until `src/magi2/wan_vae.rs` lands.
    let _ = dir;
    bail!("MAGI-2: the Wan2.2 VAE encoder is not part of this build yet (src/magi2/wan_vae.rs)")
}

/// Which audio decoder.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AudioDecoderKind {
    /// Stable Audio Open 1.0's VAE (`stable-audio-open-1.0/`).
    StableAudio,
    /// `earlab/EAR_VAE` (`ear_vae_44k.pyt`).
    Ear,
}

/// The audio decoder: `dir` is the preview's `stable-audio-open-1.0/` folder, or EAR VAE's
/// checkpoint (`ear_vae_44k.pyt`, or a folder holding it).
pub fn load_audio_decoder(dir: &Path, kind: AudioDecoderKind) -> Result<Box<dyn AudioDecoder>> {
    Ok(match kind {
        AudioDecoderKind::StableAudio => Box::new(audio_vae::SaoAudioVae::load_decoder(dir)?),
        AudioDecoderKind::Ear => Box::new(ear_vae::EarVae::load(dir)?),
    })
}
