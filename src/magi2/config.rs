//! The sizes of MAGI-2's transformers and the settings of its two-stage sampler.
//!
//! Neither Hugging Face repository ships an architecture file: the values here are those of the
//! preview's reference configs (`configs/magi2_preview.json`, `configs/magi2_refiner.json` of
//! `SandAI-org/MAGI-2-preview`, Apache-2.0), checked against the checkpoint's tensor shapes at
//! load ([`DitConfig::from_files`]). MAGI-2 (full) gets its own from its public model card and weight
//! index ([`DitConfig::magi2`], docs/magi2.md).

use crate::safetensors::ModelFiles;
use anyhow::{Context, Result, bail};

/// How a layer's hyper-connection (mHC) weights are stored.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MhcLayout {
    /// The preview's: `mhc_alpha_{pre,post,res}_{attn,mlp}` (scalars), `mhc_bias_*`,
    /// `mhc_phi_fused_{attn,mlp}` (`[n C, 2n + n^2]`) and one `mhc_norm` for both.
    Preview,
    /// MAGI-2's (inferred from names and shapes, see docs/magi2.md): `mhc_attn.proj`,
    /// `mhc_attn.bias`, `mhc_mlp.proj`, `mhc_mlp.bias`.
    Fused,
}

/// The multi-head MoE of the middle layers.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct MoeConfig {
    /// Experts per head.
    pub experts: usize,
    pub top_k: usize,
    /// Heads the MoE input is cut into (each routed on its own).
    pub heads: usize,
    pub expert_inter: usize,
    pub shared_inter: usize,
    /// The per-modality shared expert's width.
    pub modality_inter: usize,
    pub route_scale: f32,
    pub route_norm: bool,
    /// Sigmoid scores (else softmax).
    pub sigmoid: bool,
    pub layers: Vec<usize>,
}

/// The audio-video transformer (the preview's 114B MoE, MAGI-2's 482B one).
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct DitConfig {
    pub layers: usize,
    pub hidden: usize,
    pub head_dim: usize,
    pub kv_heads: usize,
    pub video_in: usize,
    pub audio_in: usize,
    pub text_in: usize,
    /// The dense layers' SwiGLU width.
    pub ffn: usize,
    /// Layers whose norms and projections have one set of weights per modality.
    pub mm_layers: Vec<usize>,
    /// Hyper-connection streams (the residual is `streams * hidden` wide).
    pub streams: usize,
    pub sink_tokens: usize,
    pub moe: MoeConfig,
    pub mhc: MhcLayout,
    /// The dense layers' fused input projection: `up_gate_proj` (preview) or `gate_up_proj`.
    pub dense_up: &'static str,
    /// Sinusoidal width of the per-token diffusion time written over the first channels of
    /// every row (0: none).
    pub time_channels: usize,
}

impl DitConfig {
    /// `configs/magi2_preview.json`.
    pub fn preview() -> Self {
        Self {
            layers: 40,
            hidden: 3072,
            head_dim: 128,
            kv_heads: 24,
            video_in: 48,
            audio_in: 64,
            text_in: 5120,
            ffn: 3072 * 4 * 2 / 3 / 128 * 128,
            mm_layers: vec![0, 1, 38, 39],
            streams: 4,
            sink_tokens: 1,
            moe: MoeConfig {
                experts: 256,
                top_k: 6,
                heads: 12,
                expert_inter: 1280,
                shared_inter: 1280,
                modality_inter: 1280,
                route_scale: 4.9,
                route_norm: true,
                sigmoid: true,
                layers: (2..38).collect(),
            },
            mhc: MhcLayout::Preview,
            dense_up: "up_gate_proj",
            time_channels: 64,
        }
    }

    /// MAGI-2 (full) as its model card and weight index describe it: 40 layers of 6144, the
    /// first two and last two dense, 256 experts per head and 8 active. The sizes that the
    /// card does not state are read from the checkpoint's shapes by [`Self::from_files`].
    pub fn magi2() -> Self {
        let mut c = Self::preview();
        c.hidden = 6144;
        c.kv_heads = 48;
        c.ffn = 6144 * 4 * 2 / 3 / 128 * 128;
        c.moe.top_k = 8;
        c.mhc = MhcLayout::Fused;
        c.dense_up = "gate_up_proj";
        c
    }

    pub fn heads(&self) -> usize {
        self.hidden / self.head_dim
    }

    /// The residual stream's width (`streams * hidden`).
    pub fn width(&self) -> usize {
        self.streams * self.hidden
    }

    pub fn is_mm(&self, l: usize) -> bool {
        self.mm_layers.contains(&l)
    }

    pub fn is_moe(&self, l: usize) -> bool {
        self.moe.layers.contains(&l)
    }

    /// Modalities with weights of their own in layer `l` (3 or 1).
    pub fn modalities(&self, l: usize) -> usize {
        if self.is_mm(l) { 3 } else { 1 }
    }

    /// The rotary width per head (three axes of `head_dim / 8` frequencies, sine and cosine).
    pub fn rope_dim(&self) -> usize {
        self.head_dim / 8 * 6
    }

    /// This config with the sizes read from the checkpoint's shapes (layer count, widths, the
    /// MoE's experts and widths, dense / MoE layers, the mHC layout): what the reference's
    /// config would say, for checkpoints whose config is not known.
    pub fn from_files(files: &ModelFiles, base: Self) -> Result<Self> {
        let mut c = base;
        let shape = |n: &str| files.info(n).map(|i| i.shape.clone());
        let v = shape("pre_adapter.video_embedder.weight").context("MAGI-2: no pre_adapter.video_embedder.weight")?;
        let a = shape("pre_adapter.audio_embedder.weight").context("MAGI-2: no pre_adapter.audio_embedder.weight")?;
        let t = shape("pre_adapter.text_embedder.weight").context("MAGI-2: no pre_adapter.text_embedder.weight")?;
        let width = v[0];
        c.video_in = v[1];
        c.audio_in = a[1];
        c.text_in = t[1];
        let bands = shape("pre_adapter.rope.bands").map_or(c.head_dim / 8, |s| s[0]);
        c.head_dim = bands * 8;
        let mut layers = 0;
        while files.has(&format!("block.layers.{layers}.attention.linear_qkv.weight")) {
            layers += 1;
        }
        if layers == 0 {
            bail!("MAGI-2: no transformer layers in the checkpoint");
        }
        c.layers = layers;
        c.mhc = if files.has("block.layers.0.mhc_phi_fused_attn") {
            MhcLayout::Preview
        } else if files.has("block.layers.0.mhc_attn.proj") || files.has("block.layers.0.mhc_attn.proj.weight") {
            MhcLayout::Fused
        } else {
            bail!("MAGI-2: no hyper-connection weights in layer 0")
        };
        // The hidden size: a non-mm layer's pre-norm, else the attention output's columns.
        let proj = shape("block.layers.0.attention.linear_proj.weight").context("MAGI-2: no linear_proj")?;
        c.hidden = proj[1];
        if !width.is_multiple_of(c.hidden) {
            bail!("MAGI-2: adapter width {width} is not a multiple of the hidden size {}", c.hidden);
        }
        c.streams = width / c.hidden;
        let mut mm = Vec::new();
        let mut moe = Vec::new();
        for l in 0..layers {
            let pn = shape(&format!("block.layers.{l}.attention.pre_norm.weight")).context("MAGI-2: no attention.pre_norm")?;
            if pn[0] == 3 * c.hidden {
                mm.push(l);
            }
            if files.has(&format!("block.layers.{l}.mlp.moe_mlp.gate")) {
                moe.push(l);
            }
        }
        c.mm_layers = mm;
        c.moe.layers = moe;
        let nm0 = c.modalities(0);
        let qkv = shape("block.layers.0.attention.linear_qkv.weight").context("MAGI-2: no linear_qkv")?;
        let kv = (qkv[0] / nm0 - c.hidden) / 2;
        c.kv_heads = kv / c.head_dim;
        if let Some(&l) = (0..layers).find(|l| !c.moe.layers.contains(l)).as_ref() {
            for up in ["up_gate_proj", "gate_up_proj"] {
                if let Some(s) = shape(&format!("block.layers.{l}.mlp.{up}.weight")) {
                    c.dense_up = up;
                    c.ffn = s[0] / c.modalities(l) / 2;
                }
            }
        }
        if let Some(&l) = c.moe.layers.first() {
            let g = shape(&format!("block.layers.{l}.mlp.moe_mlp.gate")).context("MAGI-2: no moe gate")?;
            let wd = shape(&format!("block.layers.{l}.mlp.moe_mlp.W_down")).context("MAGI-2: no W_down")?;
            let d_head = g[1];
            c.moe.heads = c.hidden / d_head;
            c.moe.experts = g[0] / c.moe.heads;
            c.moe.expert_inter = wd[1];
            if let Some(s) = shape(&format!("block.layers.{l}.mlp.shared_expert_fc2.weight")) {
                c.moe.shared_inter = s[1];
            }
            if let Some(s) = shape(&format!("block.layers.{l}.mlp.modality_specific_shared_expert_fc2.weight")) {
                c.moe.modality_inter = s[1];
            }
        }
        if let Some(s) = shape("block.layers.0.attention.sinks") {
            c.sink_tokens = s[0];
        }
        Ok(c)
    }
}

/// The dense refiner (`magi2_refiner`).
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct RefinerConfig {
    pub layers: usize,
    pub hidden: usize,
    pub head_dim: usize,
    pub kv_heads: usize,
    pub video_in: usize,
    pub audio_in: usize,
    pub text_in: usize,
    pub ffn: usize,
    pub mm_layers: Vec<usize>,
    pub gating: bool,
    /// The window attention: block of `(t, h, w)` latent positions, and the neighbourhood of
    /// blocks each video block attends to (`radius` blocks each way per axis); text and audio rows
    /// attend to every row and every row attends to them.
    pub block: [usize; 3],
    pub radius: [usize; 3],
    /// Window attention in every layer (else full attention).
    pub window: bool,
}

impl RefinerConfig {
    /// `configs/magi2_refiner.json`.
    pub fn release() -> Self {
        Self {
            layers: 30,
            hidden: 4096,
            head_dim: 128,
            kv_heads: 8,
            video_in: 48,
            audio_in: 64,
            text_in: 5120,
            ffn: 4096 * 4 * 2 / 3 / 4 * 4,
            mm_layers: vec![0, 1, 28, 29],
            gating: true,
            block: [8, 4, 4],
            radius: [2, 2, 2],
            window: true,
        }
    }

    pub fn heads(&self) -> usize {
        self.hidden / self.head_dim
    }

    pub fn modalities(&self, l: usize) -> usize {
        if self.mm_layers.contains(&l) { 3 } else { 1 }
    }

    /// This config with the sizes read from the checkpoint.
    pub fn from_files(files: &ModelFiles, base: Self) -> Result<Self> {
        let mut c = base;
        let shape = |n: &str| files.info(n).map(|i| i.shape.clone());
        let v = shape("pre_adapter.video_embedder.weight").context("MAGI-2 refiner: no video_embedder")?;
        c.hidden = v[0];
        c.video_in = v[1];
        if let Some(a) = shape("pre_adapter.audio_embedder.weight") {
            c.audio_in = a[1];
        }
        if let Some(t) = shape("pre_adapter.text_embedder.weight") {
            c.text_in = t[1];
        }
        if let Some(b) = shape("pre_adapter.rope.bands") {
            c.head_dim = b[0] * 8;
        }
        let mut layers = 0;
        while files.has(&format!("block.layers.{layers}.attention.linear_qkv.weight")) {
            layers += 1;
        }
        if layers == 0 {
            bail!("MAGI-2 refiner: no transformer layers");
        }
        c.layers = layers;
        c.mm_layers = (0..layers)
            .filter(|l| shape(&format!("block.layers.{l}.attention.pre_norm.weight")).is_some_and(|s| s[0] == 3 * c.hidden))
            .collect();
        let nm0 = c.modalities(0);
        let qkv = shape("block.layers.0.attention.linear_qkv.weight").context("MAGI-2 refiner: no linear_qkv")?;
        c.kv_heads = (qkv[0] / nm0 - c.hidden) / 2 / c.head_dim;
        let up = shape("block.layers.0.mlp.up_gate_proj.weight").context("MAGI-2 refiner: no up_gate_proj")?;
        c.ffn = up[0] / nm0 / 2;
        c.gating = files.has("block.layers.0.attention.linear_g.weight");
        Ok(c)
    }
}

/// The sampler's settings (`evaluation_config` of the reference configs).
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct SampleConfig {
    pub steps: usize,
    pub shift: f32,
    pub video_cfg: f32,
    pub audio_cfg: f32,
    /// The unconditional branch reads the negative prompt (else an empty text).
    pub negative_prompt: bool,
    /// Output frames per second of the first stage (the refiner doubles it).
    pub fps: f32,
    /// Audio latents per second.
    pub audio_latent_fps: f32,
    /// Latent frames: `(seconds * fps * 2 - 1) / stride + 1`.
    pub temporal_stride: usize,
    pub spatial_stride: usize,
    pub refiner_steps: usize,
    pub refiner_shift: f32,
    pub refiner_video_cfg: f32,
    /// The index into the zero-SNR DDPM schedule of the noise added to the upscaled latents.
    pub refiner_noise_value: usize,
    pub refiner_spatial_stride: usize,
}

impl SampleConfig {
    pub fn preview() -> Self {
        Self {
            steps: 100,
            shift: 7.0,
            video_cfg: 5.0,
            audio_cfg: 7.0,
            negative_prompt: true,
            fps: 12.5,
            audio_latent_fps: 25.0,
            temporal_stride: 8,
            spatial_stride: 16,
            refiner_steps: 5,
            refiner_shift: 5.0,
            refiner_video_cfg: 2.0,
            refiner_noise_value: 220,
            refiner_spatial_stride: 16,
        }
    }

    /// MAGI-2 (full): 16 steps without guidance (its model card), 25 fps. The shift is the
    /// preview's (the card does not give one).
    pub fn magi2() -> Self {
        let mut s = Self::preview();
        s.steps = 16;
        s.video_cfg = 1.0;
        s.audio_cfg = 1.0;
        s.negative_prompt = false;
        s.fps = 12.5;
        s
    }

    /// Video and audio latent lengths of a clip of `seconds`.
    pub fn lengths(&self, seconds: f32) -> (usize, usize) {
        let frames = (seconds * self.fps * 2.0).round() as usize;
        let video = (frames.max(1) - 1) / self.temporal_stride + 1;
        let audio = (seconds * self.audio_latent_fps).round() as usize;
        (video, audio)
    }
}
