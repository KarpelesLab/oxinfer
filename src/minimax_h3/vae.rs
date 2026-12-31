//! MiniMax-H3-Image's VAE decoder (diffusers' `AutoencoderKLMiniMaxH3Image.decode`): a 1x1
//! `post_quant_conv`, then a ViT over the latent pixels: `proj_in`, four learned register tokens and
//! one all-zero token appended (at position 0), blocks of RMSNorm + attention (affine-free per-head
//! RMSNorm on queries and keys; 2D RoPE on the first half of each head: coordinates in `[-1, 1)`
//! scaled by `2 pi`, `theta` 100) and RMSNorm + SwiGLU, each output scaled by a learned vector,
//! then LayerNorm and `proj_out` to a 16x16 RGB patch per latent pixel.
//!
//! Decoding is tiled as released: 256-pixel tiles overlapping by at least 64 (the slack spread in
//! whole 16-pixel steps), each decoded on its own and blended linearly with the *undecoded order's*
//! neighbours (`_stitch_tiles` blends a tile with the original tile above and the original tile to
//! its left).
//!
//! The release's layout (`decoder.x_embedder`, `attn.to_qkv` interleaved per head, `ff.w1` as
//! `[gate; value]`) loads as stored, as does diffusers'.

use super::dit::DLin;
use super::taeh3::Taeh3;
use crate::kernels::*;
use crate::safetensors::ModelFiles;
use anyhow::{Context, Result, bail};

#[non_exhaustive]
pub struct VaeConfig {
    pub latent_channels: usize,
    pub dim: usize,
    pub heads: usize,
    pub layers: usize,
    pub registers: usize,
    pub patch: usize,
    pub rope_theta: f64,
    pub rope_ratio: f64,
    pub eps: f32,
    pub latents_mean: Vec<f32>,
    pub latents_std: Vec<f32>,
    pub tile: usize,
    pub overlap: usize,
    /// Rotary axes: 2 (`(h, w)`, the image decoder) or 3 (`(t, h, w)`, the video decoder).
    pub axes: usize,
    /// Pixel frames per latent frame (1 for the image decoder).
    pub patch_t: usize,
    /// The video VAE's temporal chunking: pixel frames per encoded clip and the latent frames
    /// dropped at the end of an encode.
    pub clip_length: usize,
    pub token_drop: usize,
}

impl VaeConfig {
    /// The temporal chunking (`AutoencoderKLMiniMaxH3`): latent frames per clip, the latent frames a
    /// decoded clip overlaps the next one by, the pixel frames cut at the start of a clip and the
    /// pixel frames two clips cross-fade over.
    fn chunking(&self) -> (usize, usize, usize, usize) {
        let (clip, drop, r) = (self.clip_length, self.token_drop, self.patch_t);
        let pre = (r - clip % r) % r;
        let tcs = clip.div_ceil(r);
        let token_overlap = (tcs - drop % tcs) % tcs;
        (tcs, token_overlap, pre, (token_overlap * r).saturating_sub(pre))
    }

    /// `vae/config.json` (the release's `MiniMaxH3ImageVAE` keys or diffusers').
    pub fn load(dir: &std::path::Path) -> Result<Self> {
        Self::from_json(&crate::config::read_config(&dir.join("config.json"))?)
    }

    /// The configuration of ComfyUI's single-file video VAE (`minimax_h3_video_vae_fp16.safetensors`),
    /// in diffusers' keys: the file's `minimax_h3_video_vae` header entry holds the latent
    /// statistics, the clip geometry and MiniMax's original configuration (`source_config`:
    /// `ch`, `ch_mult`, `space_down`, `time_down`, `vit_decoder_kwargs`, ...). None: not such a file.
    pub fn comfy_json(files: &ModelFiles) -> Option<Result<serde_json::Value>> {
        let meta = files.metadata("minimax_h3_video_vae")?;
        Some((|| {
            let m: serde_json::Value = crate::config::parse_config(meta.as_bytes()).context("the minimax_h3_video_vae header entry")?;
            let src = m.get("source_config").context("minimax_h3_video_vae: no source_config")?;
            let mut c = src.clone();
            let o = c.as_object_mut().context("minimax_h3_video_vae: source_config is not an object")?;
            for (to, from) in [
                ("latents_mean", "latents_mean"),
                ("latents_std", "latents_std"),
                ("clip_length", "vae_clip_length"),
                ("token_drop", "vae_token_drop"),
            ] {
                if let Some(v) = m.get(from) {
                    o.insert(to.into(), v.clone());
                }
            }
            for (to, from) in [
                ("latent_channels", "z_channels"),
                ("layers_per_block", "num_res_blocks"),
                ("spatial_downsample_factors", "space_down"),
                ("temporal_downsample_factors", "time_down"),
                ("spatial_padding_mode", "padding_mode"),
            ] {
                if let Some(v) = src.get(from) {
                    o.insert(to.into(), v.clone());
                }
            }
            let ch = src.get("ch").and_then(|v| v.as_u64()).context("minimax_h3_video_vae: no ch")?;
            let mult = src
                .get("ch_mult")
                .and_then(|v| v.as_array())
                .context("minimax_h3_video_vae: no ch_mult")?;
            let widths: Vec<u64> = mult.iter().filter_map(|v| v.as_u64().map(|m| m * ch)).collect();
            o.insert("block_out_channels".into(), widths.into());
            Ok(c)
        })())
    }

    /// [`VaeConfig::load`] of a parsed `config.json`.
    pub fn from_json(c: &serde_json::Value) -> Result<Self> {
        let k = c.get("vit_decoder_kwargs");
        let u = |a: &str, b: &str, d: usize| {
            c.get(a)
                .or_else(|| k.and_then(|k| k.get(b)))
                .and_then(|v| v.as_u64())
                .map_or(d, |v| v as usize)
        };
        let f = |a: &str, b: &str, d: f64| c.get(a).or_else(|| k.and_then(|k| k.get(b))).and_then(|v| v.as_f64()).unwrap_or(d);
        let vec = |n: &str| -> Result<Vec<f32>> {
            Ok(c.get(n)
                .and_then(|v| v.as_array())
                .with_context(|| format!("VAE config has no {n}"))?
                .iter()
                .map(|v| v.as_f64().unwrap_or(0.0) as f32)
                .collect())
        };
        // The video VAE (`AutoencoderKLMiniMaxH3`) states its temporal geometry.
        // The image VAE's config lists `temporal_downsample_factors` too (its decoder writes
        // one frame per latent whatever they say): the class name tells them apart when given
        // (diffusers' `AutoencoderKLMiniMaxH3Image`, the release's own `MiniMaxH3ImageVAE`).
        let video = match c.get("_class_name").and_then(|v| v.as_str()) {
            Some(name) => !name.contains("Image"),
            None => c.get("clip_length").is_some() || c.get("temporal_downsample_factors").is_some(),
        };
        let patch_t = c
            .get("temporal_downsample_factors")
            .and_then(|v| v.as_array())
            .map_or(if video { 4 } else { 1 }, |a| {
                // (Checked: a damaged factor gives 0, which `check` refuses for a video.)
                a.iter()
                    .filter_map(|v| v.as_u64())
                    .try_fold(1u64, |p, v| p.checked_mul(v))
                    .unwrap_or(0) as usize
            });
        let heads = u("decoder_num_attention_heads", "heads", 16);
        let hd = u("decoder_attention_head_dim", "dim_head", 64);
        let c = Self {
            latent_channels: u("latent_channels", "latent_channels", 24),
            dim: heads * hd,
            heads,
            layers: u("decoder_num_layers", "num_layers", 24),
            registers: u("decoder_num_register_tokens", "num_register_tokens", 4),
            patch: 16,
            rope_theta: f("decoder_rope_theta", "rope_theta", 100.0),
            rope_ratio: f("decoder_rope_dim_ratio", "rope_dim_ratio", 0.5),
            eps: f("decoder_norm_eps", "norm_eps", 1e-5) as f32,
            latents_mean: vec("latents_mean")?,
            latents_std: vec("latents_std")?,
            tile: c.get("vae_tile_size").and_then(|v| v.as_u64()).map_or(256, |v| v as usize),
            overlap: c.get("vae_tile_overlap_min").and_then(|v| v.as_u64()).map_or(64, |v| v as usize),
            axes: if video { 3 } else { 2 },
            patch_t: if video { patch_t } else { 1 },
            clip_length: u("clip_length", "clip_length", 17),
            token_drop: u("token_drop", "token_drop", 3),
        };
        c.check(hd)?;
        Ok(c)
    }

    /// What the decoder divides by, slices with and loops over (`hd`: the heads' width).
    fn check(&self, hd: usize) -> Result<()> {
        if self.heads == 0 || hd == 0 || self.latent_channels == 0 {
            bail!("VAE config: {} heads of {hd}, {} latent channels", self.heads, self.latent_channels);
        }
        crate::config::check_layer_count(self.layers)?;
        if !(0.0..=1.0).contains(&self.rope_ratio) {
            bail!("VAE config: a RoPE share of {} of the heads", self.rope_ratio);
        }
        if self.latents_mean.len() != self.latent_channels || self.latents_std.len() != self.latent_channels {
            bail!("VAE config: latents_mean / latents_std are not one per latent channel");
        }
        // (The tiles step by their width less the overlap.)
        if self.tile <= self.overlap {
            bail!("VAE config: tiles of {} with an overlap of {}", self.tile, self.overlap);
        }
        // (A clip spans more latent frames than one, fewer than its pixel frames.)
        if self.axes == 3
            && (self.patch_t < 2
                || !(2..=1 << 10).contains(&self.clip_length)
                || self.token_drop >= self.clip_length.div_ceil(self.patch_t))
        {
            bail!(
                "VAE config: clips of {} frames, {} per latent frame, {} dropped",
                self.clip_length,
                self.patch_t,
                self.token_drop
            );
        }
        Ok(())
    }
}

enum Qkv<'a> {
    Split(Box<[DLin<'a>; 3]>),
    /// `[q k v]` per head.
    Interleaved(Box<DLin<'a>>),
}

struct Block<'a> {
    norm1: Vec<f32>,
    qkv: Qkv<'a>,
    out: DLin<'a>,
    scale1: Vec<f32>,
    norm2: Vec<f32>,
    fc1: DLin<'a>,
    gate_first: bool,
    fc2: DLin<'a>,
    scale2: Vec<f32>,
}

pub struct VaeDecoder<'a> {
    pub cfg: VaeConfig,
    /// Allow an accelerator for whole-pass sessions and the compact video VAE.
    pub gpu: bool,
    model: Decoder<'a>,
    // The mapping must outlive the private weights and the session.
    _source: Option<std::sync::Arc<ModelFiles>>,
}

enum Decoder<'a> {
    Vit(Box<VitWeights<'a>>),
    Compact(Box<Taeh3>),
}

struct VitWeights<'a> {
    post_quant: DLin<'a>,
    proj_in: DLin<'a>,
    registers: Vec<f32>,
    blocks: Vec<Block<'a>>,
    norm_out: (Vec<f32>, Vec<f32>),
    proj_out: DLin<'a>,
    inv_freq: Vec<f32>,
    /// The engine that runs the block stack on an accelerator, if any.
    device: super::stack_dev::Device,
    twins: std::sync::OnceLock<crate::ltx::device::Twins<'a>>,
    session: std::sync::Mutex<Option<Box<dyn crate::gpu::dit::H3Session>>>,
    /// The query / key norms' weights (none stored: ones).
    ones: Vec<f32>,
}

struct VitPass<'s, 'a> {
    cfg: &'s VaeConfig,
    weights: &'s VitWeights<'a>,
    gpu: bool,
}

impl super::stack_dev::Source for VitPass<'_, '_> {
    fn spec(&self) -> super::stack_dev::StackSpec {
        let c = self.cfg;
        super::stack_dev::StackSpec {
            hidden: c.dim,
            heads: c.heads,
            head_dim: c.dim / c.heads,
            ffn: 4 * c.dim,
            half: c.axes * self.weights.inv_freq.len(),
            norm_eps: c.eps,
            qk_eps: c.eps,
            stacked: false,
            gate_first: self.weights.blocks.first().is_some_and(|b| b.gate_first),
        }
    }
    fn n_blocks(&self) -> usize {
        self.weights.blocks.len()
    }
    fn block(&self, i: usize) -> Option<super::stack_dev::BlockSpec<'_>> {
        let b = &self.weights.blocks[i];
        let Qkv::Interleaved(qkv) = &b.qkv else { return None };
        if b.gate_first != self.weights.blocks[0].gate_first {
            return None;
        }
        Some(super::stack_dev::BlockSpec {
            lins: [qkv.dev_spec()?, b.out.dev_spec()?, b.fc1.dev_spec()?, b.fc2.dev_spec()?],
            norm1: &b.norm1,
            norm2: &b.norm2,
            norm_qk: None,
            scale: Some((&b.scale1, &b.scale2)),
        })
    }
}

impl VaeDecoder<'static> {
    pub(super) fn load_owned(cfg: VaeConfig, source: std::sync::Arc<ModelFiles>) -> Result<Self> {
        // SAFETY: the stable allocation is retained by the decoder itself.
        // Only its private Vit weights borrow it. No borrowed layer escapes.
        let mut vae = Self::load(cfg, unsafe { &*std::sync::Arc::as_ptr(&source) })?;
        vae._source = Some(source);
        Ok(vae)
    }
}

impl<'a> VaeDecoder<'a> {
    pub fn load(mut cfg: VaeConfig, files: &'a ModelFiles) -> Result<Self> {
        let original = files.has("decoder.x_embedder.weight");
        // The release's config does not state the register count: the tensor does.
        if let Some(i) = files.info("decoder.register_tokens") {
            cfg.registers = i.shape.iter().product::<usize>() / cfg.dim;
        }
        let (d, c) = (cfg.dim, cfg.latent_channels);
        let hd = d / cfg.heads;
        let ffn = 4 * d;
        let v = |n: &str, len: usize| -> Result<Vec<f32>> {
            let x = files.f32(n)?;
            if x.len() != len {
                bail!("{n}: {} values, expected {len}", x.len());
            }
            Ok(x)
        };
        let mut blocks = Vec::with_capacity(cfg.layers);
        for l in 0..cfg.layers {
            let p = format!("decoder.transformer_blocks.{l}.");
            let (qkv, out, fc1, gate_first, fc2) = if original {
                (
                    Qkv::Interleaved(Box::new(DLin::load(files, &format!("{p}attn.to_qkv"), 3 * d, d, true)?)),
                    DLin::load(files, &format!("{p}attn.to_out"), d, d, true)?,
                    DLin::load(files, &format!("{p}ff.w1"), 2 * ffn, d, true)?,
                    true,
                    DLin::load(files, &format!("{p}ff.w2"), d, ffn, true)?,
                )
            } else {
                (
                    Qkv::Split(Box::new([
                        DLin::load(files, &format!("{p}attn.to_q"), d, d, true)?,
                        DLin::load(files, &format!("{p}attn.to_k"), d, d, true)?,
                        DLin::load(files, &format!("{p}attn.to_v"), d, d, true)?,
                    ])),
                    DLin::load(files, &format!("{p}attn.to_out.0"), d, d, true)?,
                    DLin::load(files, &format!("{p}ff.net.0.proj"), 2 * ffn, d, true)?,
                    false,
                    DLin::load(files, &format!("{p}ff.net.2"), d, ffn, true)?,
                )
            };
            blocks.push(Block {
                norm1: v(&format!("{p}norm1.weight"), d)?,
                qkv,
                out,
                scale1: v(&format!("{p}scale1"), d)?,
                norm2: v(&format!("{p}norm2.weight"), d)?,
                fc1,
                gate_first,
                fc2,
                scale2: v(&format!("{p}scale2"), d)?,
            });
        }
        let rd = (hd as f64 * cfg.rope_ratio) as usize;
        // inv_freq = 1 / theta ** arange(0, 1, 2 * axes / dim): rd / (2 * axes) frequencies per axis.
        let step = (2 * cfg.axes) as f64 / rd as f64;
        let inv_freq = (0..rd / (2 * cfg.axes))
            .map(|i| (1.0 / cfg.rope_theta.powf(i as f64 * step)) as f32)
            .collect();
        let post_quant = {
            let w = files.f32("post_quant_conv.weight")?;
            if w.len() != c * c {
                bail!("post_quant_conv: unexpected size");
            }
            DLin::from_f32(&w, Some(v("post_quant_conv.bias", c)?), c, c)?
        };
        let pin = if original { "decoder.x_embedder" } else { "decoder.proj_in" };
        let weights = VitWeights {
            post_quant,
            proj_in: DLin::load(files, pin, d, c, true)?,
            registers: v("decoder.register_tokens", cfg.registers * d)?,
            blocks,
            norm_out: (v("decoder.norm_out.weight", d)?, v("decoder.norm_out.bias", d)?),
            proj_out: DLin::load(files, "decoder.proj_out", 3 * cfg.patch_t * cfg.patch * cfg.patch, d, true)?,
            inv_freq,
            device: Default::default(),
            twins: Default::default(),
            session: Default::default(),
            ones: vec![1.0; hd],
        };
        Ok(Self {
            cfg,
            gpu: true,
            model: Decoder::Vit(Box::new(weights)),
            _source: None,
        })
    }

    pub(super) fn compact(model: Taeh3) -> Self {
        Self {
            cfg: Taeh3::config(),
            gpu: true,
            model: Decoder::Compact(Box::new(model)),
            _source: None,
        }
    }

    /// The optional compact encoder and decoder share a checkpoint.
    pub fn taeh3(&self) -> Option<&Taeh3> {
        match &self.model {
            Decoder::Compact(tae) => Some(tae),
            Decoder::Vit(_) => None,
        }
    }

    fn vit<'s>(&'s self, weights: &'s VitWeights<'a>) -> VitPass<'s, 'a> {
        VitPass {
            cfg: &self.cfg,
            weights,
            gpu: self.gpu,
        }
    }

    /// Frees the device memory held by a full decoder's transformer stack.
    pub fn release_device(&self) {
        if let Decoder::Vit(v) = &self.model {
            v.device.release();
            *v.session.lock().unwrap_or_else(|e| e.into_inner()) = None;
        }
    }

    /// Decodes normalized image latents `[C, h, w]` into ImageNet-normalized RGB.
    pub fn decode(&self, latents: &[f32], h: usize, w: usize) -> Vec<f32> {
        match &self.model {
            Decoder::Vit(v) => self.vit(v).decode(latents, h, w),
            Decoder::Compact(_) => self.decode_video(latents, 1, h, w).expect("invalid TAEH3 keyframe").0,
        }
    }

    /// Decodes normalized video latents `[C, t, h, w]` into ImageNet-normalized
    /// `[3, F, 16h, 16w]` and the output frame count `F`.
    pub fn decode_video(&self, latents: &[f32], t: usize, h: usize, w: usize) -> Result<(Vec<f32>, usize)> {
        match &self.model {
            Decoder::Vit(v) => self.vit(v).decode_frames(
                latents,
                t,
                h,
                w,
                |nf, plane| (vec![0.0; 3 * nf * plane], nf),
                |(out, nf), f, channels| {
                    for (ch, src) in channels.into_iter().enumerate() {
                        let i = (ch * *nf + f) * src.len();
                        out[i..i + src.len()].copy_from_slice(src);
                    }
                },
            ),
            Decoder::Compact(tae) => {
                let _scope = crate::gpu::cpu_scope(!self.gpu);
                let frames = tae.decode(latents, t, h, w)?;
                let rgb: Vec<&[u8]> = frames.iter().map(Vec::as_slice).collect();
                Ok((super::video::normalize_rgb(&rgb, h * w * self.cfg.patch.pow(2))?, frames.len()))
            }
        }
    }

    /// Convert each completed frame straight to RGB8. A long video never
    /// has to fit in memory as a three-channel float tensor.
    pub fn decode_rgb8(&self, latents: &[f32], t: usize, h: usize, w: usize) -> Result<Vec<Vec<u8>>> {
        use super::video::{PIXEL_MEAN, PIXEL_STD};
        match &self.model {
            Decoder::Compact(tae) => {
                let _scope = crate::gpu::cpu_scope(!self.gpu);
                tae.decode(latents, t, h, w)
            }
            Decoder::Vit(v) => self.vit(v).decode_frames(
                latents,
                t,
                h,
                w,
                |nf, _| Vec::with_capacity(nf),
                |frames, _, channels| {
                    let mut rgb = vec![0; channels[0].len() * 3];
                    for (ch, src) in channels.into_iter().enumerate() {
                        for (i, &v) in src.iter().enumerate() {
                            rgb[i * 3 + ch] = ((v * PIXEL_STD[ch] + PIXEL_MEAN[ch]).clamp(0.0, 1.0) * 255.0).round_ties_even() as u8;
                        }
                    }
                    frames.push(rgb);
                },
            ),
        }
    }

    /// Latent frames per clip, latent overlap, pixel prefix and pixel overlap.
    pub fn chunking(&self) -> (usize, usize, usize, usize) {
        self.cfg.chunking()
    }
}

impl VitPass<'_, '_> {
    /// The block stack over `x` on the accelerator's whole-pass session (`OXINFER_H3_GPU=0` or
    /// [`VaeDecoder::gpu`] false: never); false when there is none or it declined.
    fn blocks_session(&self, x: &mut [f32], cos: &[f32], sin: &[f32]) -> bool {
        use crate::gpu::dit::{AttnPrecision, H3Block, H3In, H3Model};
        if !self.gpu || std::env::var("OXINFER_H3_GPU").is_ok_and(|v| v == "0") {
            return false;
        }
        let Some(be) = crate::gpu::active() else { return false };
        let twins = self.weights.twins.get_or_init(|| {
            let mut t = crate::ltx::device::Twins::default();
            for b in &self.weights.blocks {
                if let Qkv::Interleaved(w) = &b.qkv {
                    t.add(w, false);
                }
                for l in [&b.out, &b.fc1, &b.fc2] {
                    t.add(l, false);
                }
            }
            t
        });
        let c = self.cfg;
        let Some(first) = self.weights.blocks.first() else { return false };
        let mut blocks = Vec::with_capacity(self.weights.blocks.len());
        for b in &self.weights.blocks {
            let Qkv::Interleaved(qkv) = &b.qkv else { return false };
            if b.gate_first != first.gate_first {
                return false;
            }
            let (Some(qkv), Some(out), Some(fc1), Some(fc2)) = (twins.lin(qkv), twins.lin(&b.out), twins.lin(&b.fc1), twins.lin(&b.fc2))
            else {
                return false;
            };
            blocks.push(H3Block {
                norm1: &b.norm1,
                norm2: &b.norm2,
                q_norm: &self.weights.ones,
                k_norm: &self.weights.ones,
                qkv,
                out,
                fc1,
                fc2,
                scale: Some((&b.scale1, &b.scale2)),
                out_scale: [None; 4],
            });
        }
        let model = H3Model {
            hidden: c.dim,
            heads: c.heads,
            head_dim: c.dim / c.heads,
            ffn: 4 * c.dim,
            rope_half: c.axes * self.weights.inv_freq.len(),
            eps: c.eps,
            qk_eps: c.eps,
            stacked: false,
            gate_first: first.gate_first,
            blocks,
            attention: AttnPrecision::F32,
            inputs: crate::gpu::dit::InputPrecision::Half,
        };
        let n = x.len() / c.dim;
        let inp = H3In {
            x,
            rows: n,
            key: &[],
            sets: 0,
            tables: &[],
            cos,
            sin,
            skip: &[],
        };
        let mut sess = self.weights.session.lock().unwrap_or_else(|e| e.into_inner());
        if sess.is_none() {
            *sess = be.h3_session();
        }
        let Some(s) = sess.as_mut() else { return false };
        let mut out = Vec::new();
        if !s.forward(&model, &inp, &mut out) {
            return false;
        }
        x.copy_from_slice(&out);
        true
    }

    /// Decodes one `[C, h, w]` latent tile into `[3, 16h, 16w]` (no tiling).
    fn decode_tile(&self, z: &[f32], h: usize, w: usize) -> Vec<f32> {
        self.decode_block(z, 1, h, w)
    }

    /// Decodes one `[C, t, h, w]` latent block into `[3, t * patch_t, 16h, 16w]` (no tiling): every
    /// latent voxel is one token.
    fn decode_block(&self, z: &[f32], t: usize, h: usize, w: usize) -> Vec<f32> {
        let cfg = self.cfg;
        let (c, d, nh) = (cfg.latent_channels, cfg.dim, cfg.heads);
        let hd = d / nh;
        let np = t * h * w;
        // Channels-last pixels through the 1x1 conv.
        let mut px = vec![0f32; np * c];
        for (i, row) in px.chunks_mut(c).enumerate() {
            for ch in 0..c {
                row[ch] = z[ch * np + i];
            }
        }
        let px = self.weights.post_quant.forward(&px, np);
        let n = np + cfg.registers + 1;
        let mut x = vec![0f32; n * d];
        x[..np * d].copy_from_slice(&self.weights.proj_in.forward(&px, np));
        x[np * d..(np + cfg.registers) * d].copy_from_slice(&self.weights.registers);
        // RoPE: (h, w) or (t, h, w) in [-1, 1), the extra tokens at 0; angles [t | h | w] duplicated.
        let f = self.weights.inv_freq.len();
        let half = cfg.axes * f;
        let centre = |i: usize, size: usize| 2.0 * ((i as f32 + 0.5) / size as f32) - 1.0;
        let (mut cos, mut sin) = (vec![1f32; n * half], vec![0f32; n * half]);
        let two_pi = 2.0 * std::f32::consts::PI;
        for i in 0..np {
            let (fr, r, col) = (i / (h * w), i / w % h, i % w);
            let pos3 = [centre(fr, t), centre(r, h), centre(col, w)];
            for (axis, &p) in pos3[3 - cfg.axes..].iter().enumerate() {
                for (j, &fr) in self.weights.inv_freq.iter().enumerate() {
                    let a = two_pi * p * fr;
                    cos[i * half + axis * f + j] = a.cos();
                    sin[i * half + axis * f + j] = a.sin();
                }
            }
        }
        let scale = (hd as f32).powf(-0.5);
        // The whole stack on the accelerator when it takes it.
        let on_device = self.blocks_session(&mut x, &cos, &sin)
            || self
                .weights
                .device
                .get(self, "video VAE")
                .is_some_and(|dev| dev.stack(self, &mut x, None, &cos, &sin));
        for b in self.weights.blocks.iter().filter(|_| !on_device) {
            let mut hn = x.clone();
            rmsnorm_f32w_rows_inplace(&mut hn, d, &b.norm1, cfg.eps);
            let (mut q, mut k, v) = match &b.qkv {
                Qkv::Split(w) => (w[0].forward(&hn, n), w[1].forward(&hn, n), w[2].forward(&hn, n)),
                Qkv::Interleaved(wq) => {
                    let fused = wq.forward(&hn, n);
                    let (mut q, mut k, mut v) = (vec![0f32; n * d], vec![0f32; n * d], vec![0f32; n * d]);
                    for r in 0..n {
                        for hh in 0..nh {
                            let s = (r * nh + hh) * 3 * hd;
                            let o = r * d + hh * hd;
                            q[o..o + hd].copy_from_slice(&fused[s..s + hd]);
                            k[o..o + hd].copy_from_slice(&fused[s + hd..s + 2 * hd]);
                            v[o..o + hd].copy_from_slice(&fused[s + 2 * hd..s + 3 * hd]);
                        }
                    }
                    (q, k, v)
                }
            };
            for buf in [&mut q, &mut k] {
                for_chunks(buf, hd, true, |i, head| {
                    rmsnorm_inplace(head, None, cfg.eps);
                    let r = i / nh;
                    apply_rope(
                        &mut head[..2 * half],
                        &cos[r * half..(r + 1) * half],
                        &sin[r * half..(r + 1) * half],
                    );
                });
            }
            q.iter_mut().for_each(|v| *v *= scale);
            let mut att = vec![0f32; n * d];
            crate::vision::attention_bidirectional(&q, &k, &v, n, nh, hd, &mut att);
            let y = b.out.forward(&att, n);
            for_chunks(&mut x, d, true, |r, row| {
                for ((xv, &yv), &s) in row.iter_mut().zip(&y[r * d..(r + 1) * d]).zip(&b.scale1) {
                    *xv += yv * s;
                }
            });
            let mut hn = x.clone();
            rmsnorm_f32w_rows_inplace(&mut hn, d, &b.norm2, cfg.eps);
            let gu = b.fc1.forward(&hn, n);
            let ffn = 4 * d;
            let mut act = vec![0f32; n * ffn];
            for_chunks(&mut act, ffn, true, |r, row| {
                let src = &gu[r * 2 * ffn..(r + 1) * 2 * ffn];
                let (g, u) = if b.gate_first {
                    (&src[..ffn], &src[ffn..])
                } else {
                    (&src[ffn..], &src[..ffn])
                };
                for ((o, &gv), &uv) in row.iter_mut().zip(g).zip(u) {
                    *o = uv * gv / (1.0 + (-gv).exp());
                }
            });
            let y = b.fc2.forward(&act, n);
            for_chunks(&mut x, d, true, |r, row| {
                for ((xv, &yv), &s) in row.iter_mut().zip(&y[r * d..(r + 1) * d]).zip(&b.scale2) {
                    *xv += yv * s;
                }
            });
        }
        // LayerNorm, the patch head over the latent voxels, then [3, t * pt, 16h, 16w].
        let (nw, nb) = &self.weights.norm_out;
        for_chunks(&mut x[..np * d], d, true, |_, r| {
            let mean = r.iter().sum::<f32>() / d as f32;
            let var = r.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / d as f32;
            let inv = (var + cfg.eps).sqrt().recip();
            for ((v, w), b) in r.iter_mut().zip(nw).zip(nb) {
                *v = (*v - mean) * inv * w + b;
            }
        });
        let (p, pt) = (cfg.patch, cfg.patch_t);
        let out = self.weights.proj_out.forward(&x[..np * d], np);
        let (of, oh, ow) = (t * pt, h * p, w * p);
        let row = 3 * pt * p * p;
        let mut img = vec![0f32; 3 * of * oh * ow];
        for i in 0..np {
            let (fr, r, col) = (i / (h * w), i / w % h, i % w);
            for ch in 0..3 {
                for tt in 0..pt {
                    for y in 0..p {
                        let src = i * row + ((ch * pt + tt) * p + y) * p;
                        let dst = ((ch * of + fr * pt + tt) * oh + r * p + y) * ow + col * p;
                        img[dst..dst + p].copy_from_slice(&out[src..src + p]);
                    }
                }
            }
        }
        img
    }

    /// `_split_tiles`: tile starts and overlaps over `length` pixels.
    fn split(&self, length: usize) -> (Vec<usize>, usize, Vec<usize>) {
        let (tile, min_ov, ratio) = (self.cfg.tile, self.cfg.overlap, self.cfg.patch);
        if tile >= length {
            return (vec![0], length, Vec::new());
        }
        let mut n = length.div_ceil(tile);
        while (tile * n) < min_ov * (n - 1) + length {
            n += 1;
        }
        let mut ov = vec![min_ov; n - 1];
        let remaining = tile * n - ov.iter().sum::<usize>() - length;
        for i in 0..remaining / ratio {
            ov[i % (n - 1)] += ratio;
        }
        let mut starts = vec![0];
        for i in 0..n - 1 {
            let s = starts[i] + tile - ov[i];
            starts.push(s);
        }
        (starts, tile, ov)
    }

    /// Decodes normalized latents `[C, h, w]` (denormalized here) into RGB `[3, 16h, 16w]` in the
    /// VAE's output range (ImageNet-normalized), tiled as released.
    fn decode(&self, latents: &[f32], h: usize, w: usize) -> Vec<f32> {
        let cfg = self.cfg;
        let c = cfg.latent_channels;
        let np = h * w;
        let z: Vec<f32> = latents
            .iter()
            .enumerate()
            .map(|(i, &v)| v * cfg.latents_std[i / np] + cfg.latents_mean[i / np])
            .collect();
        let p = cfg.patch;
        let (ys, th, yov) = self.split(h * p);
        let (xs, tw, xov) = self.split(w * p);
        if ys.len() == 1 && xs.len() == 1 {
            return self.decode_tile(&z, h, w);
        }
        // Every tile decoded on its own.
        let tiles: Vec<Vec<Vec<f32>>> = ys
            .iter()
            .map(|&y0| {
                xs.iter()
                    .map(|&x0| {
                        let (lh, lw) = (th / p, tw / p);
                        let (ly, lx) = (y0 / p, x0 / p);
                        let mut t = vec![0f32; c * lh * lw];
                        for ch in 0..c {
                            for r in 0..lh {
                                t[(ch * lh + r) * lw..(ch * lh + r + 1) * lw]
                                    .copy_from_slice(&z[(ch * h + ly + r) * w + lx..(ch * h + ly + r) * w + lx + lw]);
                            }
                        }
                        self.decode_tile(&t, lh, lw)
                    })
                    .collect()
            })
            .collect();
        stitch(&tiles, 3, th, tw, &yov, &xov, h * p, w * p)
    }

    /// `_decode_clip`: one temporal clip `[C, t, h, w]` (denormalized) into `[3, t * patch_t, 16h,
    /// 16w]`, spatially tiled like [`VaeDecoder::decode`].
    fn decode_clip(&self, z: &[f32], t: usize, h: usize, w: usize) -> Vec<f32> {
        let cfg = self.cfg;
        let (c, p) = (cfg.latent_channels, cfg.patch);
        let (ys, th, yov) = self.split(h * p);
        let (xs, tw, xov) = self.split(w * p);
        if ys.len() == 1 && xs.len() == 1 {
            return self.decode_block(z, t, h, w);
        }
        let (lh, lw) = (th / p, tw / p);
        let of = t * cfg.patch_t;
        let tiles: Vec<Vec<Vec<f32>>> = ys
            .iter()
            .map(|&y0| {
                xs.iter()
                    .map(|&x0| {
                        let (ly, lx) = (y0 / p, x0 / p);
                        let mut tile = vec![0f32; c * t * lh * lw];
                        for cf in 0..c * t {
                            for r in 0..lh {
                                let src = (cf * h + ly + r) * w + lx;
                                tile[(cf * lh + r) * lw..(cf * lh + r + 1) * lw].copy_from_slice(&z[src..src + lw]);
                            }
                        }
                        self.decode_block(&tile, t, lh, lw)
                    })
                    .collect()
            })
            .collect();
        // `[3, F, th, tw]` tiles stitch as `3 * F` planes.
        stitch(&tiles, 3 * of, th, tw, &yov, &xov, h * p, w * p)
    }

    /// Decode [C, t, h, w] a clip at a time. The consumer receives the
    /// final frame count and plane size at initialization, then a view
    /// of each frame's three planes after cross-fading.
    fn decode_frames<T>(
        &self,
        latents: &[f32],
        t: usize,
        h: usize,
        w: usize,
        init: impl FnOnce(usize, usize) -> T,
        mut emit: impl FnMut(&mut T, usize, [&[f32]; 3]),
    ) -> Result<T> {
        let cfg = self.cfg;
        let (c, r, drop) = (cfg.latent_channels, cfg.patch_t, cfg.token_drop);
        let (tcs, token_overlap, pre, frame_overlap) = self.cfg.chunking();
        if cfg.axes != 3 || latents.len() != c * t * h * w {
            bail!("video decode: {} latent values for [{c}, {t}, {h}, {w}]", latents.len());
        }
        let vol = t * h * w;
        let plane = h * w;
        let pad = (tcs - (t + drop) % tcs) % tcs;
        let chunks = ((t + drop + pad) / tcs).saturating_sub(usize::from(drop > 0));
        if chunks == 0 {
            bail!(
                "video decode: {t} latent frames are fewer than one clip ({} needed)",
                2 * tcs - drop
            );
        }
        // Discard the pixels from padding the final clip with repeated latents.
        let tail = cfg.clip_length % r;
        let cut: usize = (0..pad)
            .map(|k| if tail != 0 && (t + k).is_multiple_of(tcs) { tail } else { r })
            .sum();
        let frames = (chunks * cfg.clip_length + frame_overlap).saturating_sub(cut);
        let fplane = h * w * cfg.patch * cfg.patch;
        let mut out = init(frames, fplane);
        let tl = tcs + token_overlap;
        let nf = tl * r;
        let mut clip = vec![0f32; c * tl * plane];
        let mut overlap = Vec::new();
        for i in 0..chunks {
            // Denormalize only this clip, repeating the last latent if padded.
            for ch in 0..c {
                for f in 0..tl {
                    let src = ch * vol + (i * tcs + f).min(t - 1) * plane;
                    let dst = (ch * tl + f) * plane;
                    for k in 0..plane {
                        clip[dst + k] = latents[src + k] * cfg.latents_std[ch] + cfg.latents_mean[ch];
                    }
                }
            }
            let mut dec = self.decode_clip(&clip, tl, h, w);
            // Keep just the previous clip's trailing overlap. Blend into
            // this clip before conversion so even RGB8 uses float weights.
            if i > 0 {
                for k in 0..frame_overlap {
                    let wb = k as f32 / frame_overlap as f32;
                    for ch in 0..3 {
                        let a = (ch * frame_overlap + k) * fplane;
                        let b = (ch * nf + pre + k) * fplane;
                        for (bv, &av) in dec[b..b + fplane].iter_mut().zip(&overlap[a..a + fplane]) {
                            *bv = av * (1.0 - wb) + *bv * wb;
                        }
                    }
                }
            }
            let last = i + 1 == chunks;
            let start = i * cfg.clip_length;
            let count = if last { frames.saturating_sub(start) } else { cfg.clip_length };
            for f in 0..count {
                // Skip the prefix at the start of each decoded segment.
                let offset = pre + f + if f >= cfg.clip_length { pre } else { 0 };
                emit(
                    &mut out,
                    start + f,
                    std::array::from_fn(|ch| {
                        let idx = (ch * nf + offset) * fplane;
                        &dec[idx..idx + fplane]
                    }),
                );
            }
            if !last && frame_overlap > 0 {
                overlap.clear();
                for ch in 0..3 {
                    let end = (ch + 1) * nf * fplane;
                    overlap.extend_from_slice(&dec[end - frame_overlap * fplane..end]);
                }
            }
        }
        Ok(out)
    }
}

/// `_stitch_tiles` over `planes` planes per tile: each tile blended with the original tile above and the original tile to its
/// left over the overlap, trimmed of its trailing overlaps, then laid out.
#[allow(clippy::too_many_arguments)]
pub(crate) fn stitch(
    tiles: &[Vec<Vec<f32>>],
    planes: usize,
    th: usize,
    tw: usize,
    yov: &[usize],
    xov: &[usize],
    oh: usize,
    ow: usize,
) -> Vec<f32> {
    let mut out = vec![0f32; planes * oh * ow];
    let mut oy = 0;
    for (i, row) in tiles.iter().enumerate() {
        let keep_h = if i + 1 < tiles.len() { th - yov[i] } else { th };
        let mut ox = 0;
        for (j, tile) in row.iter().enumerate() {
            let mut t = tile.clone();
            if i > 0 {
                let e = yov[i - 1].min(th);
                let above = &tiles[i - 1][j];
                for ch in 0..planes {
                    for y in 0..e {
                        let wb = y as f32 / e as f32;
                        for x in 0..tw {
                            let a = above[(ch * th + th - e + y) * tw + x];
                            let b = &mut t[(ch * th + y) * tw + x];
                            *b = a * (1.0 - wb) + *b * wb;
                        }
                    }
                }
            }
            if j > 0 {
                let e = xov[j - 1].min(tw);
                let left = &row[j - 1];
                for ch in 0..planes {
                    for y in 0..th {
                        for x in 0..e {
                            let wb = x as f32 / e as f32;
                            let a = left[(ch * th + y) * tw + tw - e + x];
                            let b = &mut t[(ch * th + y) * tw + x];
                            *b = a * (1.0 - wb) + *b * wb;
                        }
                    }
                }
            }
            let keep_w = if j + 1 < row.len() { tw - xov[j] } else { tw };
            for ch in 0..planes {
                for y in 0..keep_h.min(oh - oy) {
                    for x in 0..keep_w.min(ow - ox) {
                        out[(ch * oh + oy + y) * ow + ox + x] = t[(ch * th + y) * tw + x];
                    }
                }
            }
            ox += keep_w;
        }
        oy += keep_h;
    }
    out
}
