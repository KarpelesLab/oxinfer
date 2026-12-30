//! GLM-5.4's vision tower (transformers' `GlmLoopVisionModel`, `model.visual.*`) and its image
//! processor (`Glm5NextImageProcessor`, the torchvision backend):
//!
//! - Preprocessing: the image is scaled (aspect kept, never up unless below the minimum
//!   budget) into a canvas of whole 28-pixel cells sized for `min_image_tokens..max_image_tokens`
//!   merged tokens (the processor's `smart_resize`), the rest of the canvas black; normalized
//!   with the CLIP mean and std, cut into 14-pixel patches in merge-block order, each patch the
//!   frame twice along the temporal axis.
//! - The patch embedding (a `Conv3d` over `3 x 2 x 14 x 14`), then blocks of RMS norm, attention
//!   (q / k RMS-normed per head, 2-D rotary positions: the first quarter of each half by the
//!   patch's row, the second by its column, rotate-half, theta 10000) within each image, and a
//!   biased SwiGLU; a final RMS norm.
//! - Each 2 x 2 block of patches goes through a `Conv2d` (the `downsample`) to the text width,
//!   then the merger: a projection, LayerNorm, exact GELU, a SwiGLU. One token per block.
//!
//! The language model places the tokens with MRoPE ([`crate::glm5::Glm5Session::add_vision_span`]).

use crate::bert::LayerNorm;
use crate::kernels::*;
use crate::model::{Lin, Quant, linear, load_lin};
use crate::qwen_vision::{Pixels, VLin, attention_chunked};
use crate::safetensors::ModelFiles;
use anyhow::{Context, Result, bail};
use serde_json::Value;
use std::path::Path;

/// The tower's settings (`vision_config`) and the image processor's (`processor_config.json`).
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct GlmVisionConfig {
    pub depth: usize,
    pub hidden_size: usize,
    pub num_heads: usize,
    pub intermediate_size: usize,
    pub out_hidden_size: usize,
    pub projection_intermediate_size: usize,
    pub patch_size: usize,
    pub temporal_patch_size: usize,
    pub spatial_merge_size: usize,
    pub in_channels: usize,
    pub rms_norm_eps: f64,
    pub rope_theta: f64,
    pub attention_bias: bool,
    /// The image processor's normalization.
    pub mean: [f32; 3],
    pub std: [f32; 3],
    /// Merged tokens an image gets at least and at most.
    pub min_image_tokens: usize,
    pub max_image_tokens: usize,
    /// The video processor's frames per second, merged tokens of a whole video at most, and
    /// frames at most.
    pub video_fps: f64,
    pub video_max_tokens: usize,
    pub video_max_frames: usize,
    /// The placeholder token of a merged token (in videos too), and the tokens around an image.
    pub image_token_id: u32,
    pub image_start: &'static str,
    pub image_end: &'static str,
}

impl GlmVisionConfig {
    /// The tower of a `glm_loop` checkpoint folder (None: another model, or no `vision_config`).
    pub fn load(dir: &Path) -> Result<Option<Self>> {
        if crate::gguf::is_gguf(dir) {
            return Ok(None);
        }
        let Ok(bytes) = crate::fsx::read(&dir.join("config.json")) else {
            return Ok(None);
        };
        let root: Value = serde_json::from_slice(&bytes)?;
        if root.get("model_type").and_then(Value::as_str) != Some("glm_loop") {
            return Ok(None);
        }
        let Some(v) = root.get("vision_config").filter(|v| v.is_object()) else {
            return Ok(None);
        };
        let us = |o: &Value, k: &str, d: usize| o.get(k).and_then(Value::as_u64).map_or(d, |x| x as usize);
        let proc: Value = crate::fsx::read(&dir.join("processor_config.json"))
            .ok()
            .and_then(|b| serde_json::from_slice(&b).ok())
            .unwrap_or(Value::Null);
        let ip = proc.get("image_processor").unwrap_or(&Value::Null);
        let vp = proc.get("video_processor").unwrap_or(&Value::Null);
        let three = |k: &str, d: [f32; 3]| -> [f32; 3] {
            match ip.get(k).and_then(Value::as_array) {
                Some(a) if a.len() == 3 => [0, 1, 2].map(|i| a[i].as_f64().unwrap_or(d[i] as f64) as f32),
                _ => d,
            }
        };
        // (The processor's defaults, `OPENAI_CLIP_MEAN` / `OPENAI_CLIP_STD`, as f32.)
        #[allow(clippy::excessive_precision)]
        let clip = ([0.48145466f32, 0.4578275, 0.40821073], [0.26862954f32, 0.26130258, 0.27577711]);
        let c = Self {
            depth: us(v, "depth", 24),
            hidden_size: us(v, "hidden_size", 1024),
            num_heads: us(v, "num_heads", 16),
            intermediate_size: us(v, "intermediate_size", 4096),
            out_hidden_size: us(v, "out_hidden_size", 6144),
            projection_intermediate_size: us(v, "projection_intermediate_size", 10240),
            patch_size: us(v, "patch_size", 14),
            temporal_patch_size: us(v, "temporal_patch_size", 2),
            spatial_merge_size: us(v, "spatial_merge_size", 2),
            in_channels: us(v, "in_channels", 3),
            rms_norm_eps: v.get("rms_norm_eps").and_then(Value::as_f64).unwrap_or(1e-5),
            rope_theta: v
                .get("rope_parameters")
                .and_then(|r| r.get("rope_theta"))
                .and_then(Value::as_f64)
                .unwrap_or(10000.0),
            attention_bias: v.get("attention_bias").and_then(Value::as_bool).unwrap_or(true),
            mean: three("image_mean", clip.0),
            std: three("image_std", clip.1),
            min_image_tokens: us(ip, "min_image_tokens", 16),
            max_image_tokens: us(ip, "max_image_tokens", 8000),
            video_fps: vp.get("fps").and_then(Value::as_f64).unwrap_or(2.0),
            video_max_tokens: us(vp, "max_image_tokens", 240000),
            video_max_frames: us(vp, "max_frames", 2048),
            image_token_id: root.get("image_token_id").and_then(Value::as_u64).unwrap_or(154854) as u32,
            image_start: "<|begin_of_image|>",
            image_end: "<|end_of_image|>",
        };
        if let Some(l) = v.get("swiglu_limit").and_then(Value::as_f64)
            && l > 0.0
        {
            bail!("GLM-5.4 vision: swiglu_limit {l} is not supported");
        }
        if c.in_channels != 3 || !c.hidden_size.is_multiple_of(c.num_heads) || !(c.hidden_size / c.num_heads).is_multiple_of(4) {
            bail!("GLM-5.4 vision: unsupported tower shape");
        }
        Ok(Some(c))
    }

    fn head_dim(&self) -> usize {
        self.hidden_size / self.num_heads
    }
}

/// The processor's canvas `(height, width)` for `num_frames` frames of `height` x `width`
/// (`smart_resize` of `image_processing_glm5_next.py`): whole `factor` cells, within
/// `min_tokens..max_tokens` merged tokens of `temporal_factor` frames.
pub fn smart_resize(
    num_frames: usize,
    height: usize,
    width: usize,
    temporal_factor: usize,
    factor: usize,
    min_tokens: usize,
    max_tokens: usize,
) -> Result<(usize, usize)> {
    let per_token = temporal_factor * factor * factor;
    let (min_pixels, max_pixels) = (min_tokens * per_token, max_tokens * per_token);
    let align = |v: usize| v.div_ceil(factor) * factor;
    // Python's `round` (half to even) of num_frames / temporal_factor.
    let q = num_frames as f64 / temporal_factor as f64;
    let r = q.round();
    let r = if (q - q.trunc() - 0.5).abs() < 1e-12 && r % 2.0 != 0.0 {
        r - 1.0
    } else {
        r
    };
    let frames = temporal_factor.max(r as usize * temporal_factor);
    let (mut ah, mut aw) = (align(height), align(width));
    if frames * ah * aw < min_pixels {
        let scale = (min_pixels as f64 / (num_frames * height * width) as f64).sqrt();
        ah = align(((height as f64 * scale).ceil() as usize).max(1));
        aw = align(((width as f64 * scale).ceil() as usize).max(1));
    }
    if frames * ah * aw > max_pixels {
        if max_pixels < frames * factor * factor {
            bail!("max_image_tokens {max_tokens} is below one cell of {factor} pixels");
        }
        let (mut low, mut high) = (1usize, height);
        let (mut bh, mut bw) = (factor, factor);
        while low <= high {
            let ch = (low + high) / 2;
            let cw = (width * ch / height).max(1);
            let (th, tw) = (align(ch), align(cw));
            if frames * th * tw <= max_pixels {
                (bh, bw) = (th, tw);
                low = ch + 1;
            } else {
                high = ch - 1;
            }
        }
        (ah, aw) = (bh, bw);
    }
    Ok((ah, aw))
}

/// The image processor on one RGB8 image: scaled into its canvas (the rest black), normalized,
/// patches in merge-block order (each frame twice along the temporal axis); grid `(1, h, w)`.
pub fn preprocess_image(rgb: &[u8], w: usize, h: usize, cfg: &GlmVisionConfig, max_tokens: usize) -> Result<Pixels> {
    let (p, m, tp) = (cfg.patch_size, cfg.spatial_merge_size, cfg.temporal_patch_size);
    let factor = p * m;
    let max_tokens = if max_tokens > 0 { max_tokens } else { cfg.max_image_tokens };
    let (th, tw) = smart_resize(tp, h, w, tp, factor, cfg.min_image_tokens, max_tokens)?;
    let mut scale = (th as f64 / h as f64).min(tw as f64 / w as f64);
    if tp * h * w >= tp * factor * factor * cfg.min_image_tokens {
        scale = scale.min(1.0);
    }
    let ch = ((h as f64 * scale).floor() as usize).clamp(1, th);
    let cw = ((w as f64 * scale).floor() as usize).clamp(1, tw);
    let content = if (ch, cw) != (h, w) {
        crate::resample::resize_bicubic_rgb8_torchvision(rgb, w, h, cw, ch)
    } else {
        rgb.to_vec()
    };
    let mut canvas = vec![0u8; th * tw * 3];
    for y in 0..ch {
        canvas[y * tw * 3..(y * tw + cw) * 3].copy_from_slice(&content[y * cw * 3..(y + 1) * cw * 3]);
    }
    Ok(patchify(&[canvas.as_slice()], tw, th, cfg))
}

/// The frames the video processor samples (`Glm5NextVideoProcessor.sample_frames`) of a clip
/// of `total` frames at `fps`: one at each `1 / target_fps` second, spread evenly when there are
/// too few or too many, distinct, and an even count (the last repeated).
pub fn sample_frames(total: usize, fps: f64, target_fps: f64, max_frames: usize) -> Vec<usize> {
    if total == 0 {
        return Vec::new();
    }
    let duration = total as f64 / fps;
    let max_seconds = duration.trunc();
    let extract = ((duration * target_fps) as usize).min(max_frames);
    // `np.linspace(a, b, n, dtype=int)`: evenly spaced, truncated.
    let linspace = |a: usize, b: usize, n: usize| -> Vec<usize> {
        (0..n)
            .map(|i| match n {
                1 => a,
                _ => (a as f64 + (b as f64 - a as f64) * i as f64 / (n - 1) as f64) as usize,
            })
            .collect()
    };
    let mut idx = if total < extract {
        linspace(0, total - 1, extract)
    } else {
        let mut v = Vec::new();
        let mut current = 0f64;
        let inv = 1.0 / target_fps;
        for f in 0..total {
            if f as f64 * (1.0 / fps) >= current {
                current += inv;
                v.push(f);
                if current >= max_seconds {
                    break;
                }
            }
        }
        v
    };
    if idx.len() < extract {
        let (a, b) = match (idx.first(), idx.last()) {
            (Some(&a), Some(&b)) => (a, b),
            _ => (0, total - 1),
        };
        idx = linspace(a, b, extract);
    } else if idx.len() > extract {
        idx = linspace(0, total - 1, extract);
    }
    let mut uniq: Vec<usize> = Vec::with_capacity(idx.len() + 1);
    for i in idx {
        if !uniq.contains(&i) {
            uniq.push(i);
        }
    }
    if uniq.len() % 2 == 1 {
        uniq.push(*uniq.last().unwrap());
    }
    uniq
}

/// The video processor on sampled frames (RGB8, `w` x `h` each): one canvas for the clip
/// (`smart_resize` over all its frames), each frame scaled into it as an image is, pairs of
/// frames a temporal patch (grid `(frames / 2, h, w)`).
pub fn preprocess_video(frames: &[&[u8]], w: usize, h: usize, cfg: &GlmVisionConfig, max_tokens: usize) -> Result<Pixels> {
    let (p, m, tp) = (cfg.patch_size, cfg.spatial_merge_size, cfg.temporal_patch_size);
    let factor = p * m;
    let max_tokens = if max_tokens > 0 { max_tokens } else { cfg.video_max_tokens };
    let n = frames.len();
    if n == 0 {
        bail!("the video is too short: the processor samples no frame of it");
    }
    let (th, tw) = smart_resize(n, h, w, tp, factor, cfg.min_image_tokens, max_tokens)?;
    let mut scale = (th as f64 / h as f64).min(tw as f64 / w as f64);
    if n * h * w >= tp * factor * factor * cfg.min_image_tokens {
        scale = scale.min(1.0);
    }
    let ch = ((h as f64 * scale).floor() as usize).clamp(1, th);
    let cw = ((w as f64 * scale).floor() as usize).clamp(1, tw);
    let canvases: Vec<Vec<u8>> = frames
        .iter()
        .map(|f| {
            let content = if (ch, cw) != (h, w) {
                crate::resample::resize_bicubic_rgb8_torchvision(f, w, h, cw, ch)
            } else {
                f.to_vec()
            };
            let mut canvas = vec![0u8; th * tw * 3];
            for y in 0..ch {
                canvas[y * tw * 3..(y * tw + cw) * 3].copy_from_slice(&content[y * cw * 3..(y + 1) * cw * 3]);
            }
            canvas
        })
        .collect();
    let refs: Vec<&[u8]> = canvases.iter().map(|c| c.as_slice()).collect();
    Ok(patchify(&refs, tw, th, cfg))
}

/// Frames of `w` x `h` (RGB8), `T` a temporal patch (a short last group repeats the last frame),
/// into patches in merge-block order.
fn patchify(frames: &[&[u8]], w: usize, h: usize, cfg: &GlmVisionConfig) -> Pixels {
    let (p, tp, m) = (cfg.patch_size, cfg.temporal_patch_size, cfg.spatial_merge_size);
    let (gh, gw) = (h / p, w / p);
    let gt = frames.len().div_ceil(tp);
    let d = 3 * tp * p * p;
    let per_t = gh * gw;
    let mut data = vec![0f32; gt * per_t * d];
    let mean: [f32; 3] = cfg.mean.map(|v| v * 255.0);
    let std: [f32; 3] = cfg.std.map(|v| v * 255.0);
    for_chunks(&mut data, d, true, |i, dst| {
        let (ti, k) = (i / per_t, i % per_t);
        let bw = gw / m;
        let (blk, inb) = (k / (m * m), k % (m * m));
        let (py, px) = ((blk / bw) * m + inb / m, (blk % bw) * m + inb % m);
        for c in 0..3 {
            for tt in 0..tp {
                let f = frames[(ti * tp + tt).min(frames.len() - 1)];
                for y in 0..p {
                    let row = &f[((py * p + y) * w + px * p) * 3..];
                    let o = ((c * tp + tt) * p + y) * p;
                    for x in 0..p {
                        dst[o + x] = (row[x * 3 + c] as f32 - mean[c]) / std[c];
                    }
                }
            }
        }
    });
    Pixels { data, grid: (gt, gh, gw) }
}

struct Block<'a> {
    norm1: Vec<f32>,
    norm2: Vec<f32>,
    qkv: VLin<'a>,
    proj: VLin<'a>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    gate: VLin<'a>,
    up: VLin<'a>,
    down: VLin<'a>,
}

/// The tower's weights.
pub struct GlmVisionTower<'a> {
    pub cfg: GlmVisionConfig,
    patch_w: Lin<'a>, // [H, 3 * T * p * p]
    patch_b: Vec<f32>,
    blocks: Vec<Block<'a>>,
    post_norm: Vec<f32>,
    /// The `Conv2d` over each 2 x 2 block as `[O, m * m * H]` (input: the block's patches).
    down_w: Lin<'a>,
    down_b: Vec<f32>,
    merger_proj: Lin<'a>,
    merger_norm: LayerNorm,
    merger_gate: Lin<'a>,
    merger_up: Lin<'a>,
    merger_down: Lin<'a>,
    inv_freq: Vec<f32>,
}

impl<'a> GlmVisionTower<'a> {
    /// Loads `model.visual.*` (bf16 as stored).
    pub fn load(cfg: GlmVisionConfig, files: &'a ModelFiles) -> Result<Self> {
        let p = if files.has("model.visual.patch_embed.proj.weight") {
            "model.visual."
        } else if files.has("visual.patch_embed.proj.weight") {
            "visual."
        } else {
            bail!("the checkpoint has no vision tower (model.visual.patch_embed)");
        };
        let (h, o, pi) = (cfg.hidden_size, cfg.out_hidden_size, cfg.projection_intermediate_size);
        let hd = cfg.head_dim();
        let pd = cfg.in_channels * cfg.temporal_patch_size * cfg.patch_size * cfg.patch_size;
        let mm = cfg.spatial_merge_size * cfg.spatial_merge_size;
        let getf = |n: &str, len: usize| -> Result<Vec<f32>> {
            let v = files.f32(n).with_context(|| format!("missing tensor {n}"))?;
            if v.len() != len {
                bail!("tensor {n} has {} values, expected {len}", v.len());
            }
            Ok(v)
        };
        // A matrix stored with more axes (the convolutions): its bf16 values as `[o, rest]`.
        let flat = |n: &str, rows: usize, cols: usize| -> Result<&'a [u16]> {
            let info = files.info(n).with_context(|| format!("missing tensor {n}"))?;
            if info.shape.iter().product::<usize>() != rows * cols || info.shape.first() != Some(&rows) {
                bail!("tensor {n} has shape {:?}, expected [{rows}, ..{cols}]", info.shape);
            }
            files.note_use(n, true, false);
            files.bf16(n)
        };
        let lin = |n: &str, r: usize, c: usize| load_lin(files, &format!("{p}{n}.weight"), r, c, Quant::Bf16);
        let vlin = |n: &str, r: usize, c: usize| -> Result<VLin<'a>> {
            if cfg.attention_bias {
                VLin::load(files, &format!("{p}{n}"), (r, c), (r, c))
            } else {
                bail!("GLM-5.4 vision: attention_bias = false is not supported")
            }
        };
        let mut blocks = Vec::with_capacity(cfg.depth);
        for b in 0..cfg.depth {
            let bp = format!("blocks.{b}.");
            blocks.push(Block {
                norm1: getf(&format!("{p}{bp}norm1.weight"), h)?,
                norm2: getf(&format!("{p}{bp}norm2.weight"), h)?,
                qkv: vlin(&format!("{bp}attn.qkv"), 3 * h, h)?,
                proj: vlin(&format!("{bp}attn.proj"), h, h)?,
                q_norm: getf(&format!("{p}{bp}attn.q_norm.weight"), hd)?,
                k_norm: getf(&format!("{p}{bp}attn.k_norm.weight"), hd)?,
                gate: vlin(&format!("{bp}mlp.gate_proj"), cfg.intermediate_size, h)?,
                up: vlin(&format!("{bp}mlp.up_proj"), cfg.intermediate_size, h)?,
                down: vlin(&format!("{bp}mlp.down_proj"), h, cfg.intermediate_size)?,
            });
        }
        // `[O, H, kh, kw]` to `[O, (kh, kw), H]`: the block's patches one after the other.
        let dw = flat(&format!("{p}downsample.weight"), o, h * mm)?;
        let mut down = crate::quant::PageVec::<u16>::zeroed(o * mm * h);
        for r in 0..o {
            for c in 0..h {
                for k in 0..mm {
                    down[r * mm * h + k * h + c] = dw[r * h * mm + c * mm + k];
                }
            }
        }
        let half = hd / 2;
        let q4 = half / 2;
        let inv_freq = (0..q4)
            .map(|j| (1.0 / cfg.rope_theta.powf((2 * j) as f64 / half as f64)) as f32)
            .collect();
        Ok(Self {
            patch_w: Lin::bf16(flat(&format!("{p}patch_embed.proj.weight"), h, pd)?),
            patch_b: getf(&format!("{p}patch_embed.proj.bias"), h)?,
            blocks,
            post_norm: getf(&format!("{p}post_layernorm.weight"), h)?,
            down_w: Lin::bf16_owned(down),
            down_b: getf(&format!("{p}downsample.bias"), o)?,
            merger_proj: lin("merger.proj", o, o)?,
            merger_norm: LayerNorm::load(files, &format!("{p}merger.post_projection_norm"), o)?,
            merger_gate: lin("merger.gate_proj", pi, o)?,
            merger_up: lin("merger.up_proj", pi, o)?,
            merger_down: lin("merger.down_proj", o, pi)?,
            inv_freq,
            cfg,
        })
    }

    /// The language-model embeddings `[tokens, out_hidden_size]` of preprocessed pixels: one
    /// token per 2 x 2 block, temporal group after temporal group (each group attends within
    /// itself).
    pub fn encode(&self, px: &Pixels) -> Vec<f32> {
        let cfg = &self.cfg;
        let (gt, gh, gw) = px.grid;
        let per_t = gh * gw;
        let n = gt * per_t;
        let (h, nh, hd) = (cfg.hidden_size, cfg.num_heads, cfg.head_dim());
        let pd = cfg.in_channels * cfg.temporal_patch_size * cfg.patch_size * cfg.patch_size;
        assert_eq!(px.data.len(), n * pd, "pixel buffer does not match the grid");
        let eps = cfg.rms_norm_eps as f32;
        let m = cfg.spatial_merge_size;

        let mut x = vec![0f32; n * h];
        linear(&self.patch_w, h, pd, &px.data, n, &mut x);
        for_chunks(&mut x, h, true, |_, r| add_inplace(r, &self.patch_b));

        // Rotary angles per patch (merge-block order): row frequencies, then column ones.
        let q4 = self.inv_freq.len();
        let half = 2 * q4;
        let (mut cos, mut sin) = (vec![0f32; per_t * half], vec![0f32; per_t * half]);
        for k in 0..per_t {
            let (blk, inb) = (k / (m * m), k % (m * m));
            let bw = gw / m;
            let (r, c) = ((blk / bw) * m + inb / m, (blk % bw) * m + inb % m);
            for (j, &f) in self.inv_freq.iter().enumerate() {
                let (a, b) = (f64::from(r as f32 * f), f64::from(c as f32 * f));
                cos[k * half + j] = a.cos() as f32;
                sin[k * half + j] = a.sin() as f32;
                cos[k * half + q4 + j] = b.cos() as f32;
                sin[k * half + q4 + j] = b.sin() as f32;
            }
        }

        let inter = cfg.intermediate_size;
        let mut hn = vec![0f32; n * h];
        let mut qkv = vec![0f32; n * 3 * h];
        let mut att = vec![0f32; n * h];
        let mut y = vec![0f32; n * h];
        let (mut g, mut u) = (vec![0f32; n * inter], vec![0f32; n * inter]);
        for b in &self.blocks {
            rmsnorm_f32w_rows(&x, h, &b.norm1, eps, &mut hn);
            b.qkv.forward(&hn, n, &mut qkv);
            let (mut q, mut k, mut v) = (vec![0f32; n * h], vec![0f32; n * h], vec![0f32; n * h]);
            for_chunks(&mut q, h, true, |i, row| row.copy_from_slice(&qkv[i * 3 * h..i * 3 * h + h]));
            for_chunks(&mut k, h, true, |i, row| {
                row.copy_from_slice(&qkv[i * 3 * h + h..i * 3 * h + 2 * h])
            });
            for_chunks(&mut v, h, true, |i, row| {
                row.copy_from_slice(&qkv[i * 3 * h + 2 * h..(i + 1) * 3 * h])
            });
            for (buf, w) in [(&mut q, &b.q_norm), (&mut k, &b.k_norm)] {
                for_chunks(buf, hd, true, |i, head| {
                    rmsnorm_f32w_inplace(head, w, eps);
                    let pk = (i / nh) % per_t;
                    apply_rope(head, &cos[pk * half..(pk + 1) * half], &sin[pk * half..(pk + 1) * half]);
                });
            }
            for t in 0..gt {
                let r = t * per_t * h..(t + 1) * per_t * h;
                let o = attention_chunked(&q[r.clone()], &k[r.clone()], &v[r.clone()], per_t, nh, hd);
                att[r].copy_from_slice(&o);
            }
            b.proj.forward(&att, n, &mut y);
            add_inplace(&mut x, &y);
            rmsnorm_f32w_rows(&x, h, &b.norm2, eps, &mut hn);
            b.gate.forward(&hn, n, &mut g);
            b.up.forward(&hn, n, &mut u);
            for_chunks(&mut g, inter, true, |i, r| {
                for (gv, &uv) in r.iter_mut().zip(&u[i * inter..(i + 1) * inter]) {
                    *gv = *gv / (1.0 + (-*gv).exp()) * uv;
                }
            });
            b.down.forward(&g, n, &mut y);
            add_inplace(&mut x, &y);
        }
        rmsnorm_f32w_rows_inplace(&mut x, h, &self.post_norm, eps);

        let (o, pi, mm) = (cfg.out_hidden_size, cfg.projection_intermediate_size, m * m);
        let tokens = n / mm;
        let mut d = vec![0f32; tokens * o];
        linear(&self.down_w, o, mm * h, &x, tokens, &mut d);
        for_chunks(&mut d, o, true, |_, r| add_inplace(r, &self.down_b));
        let mut e = vec![0f32; tokens * o];
        linear(&self.merger_proj, o, o, &d, tokens, &mut e);
        self.merger_norm.apply_rows(&mut e, eps);
        for_chunks(&mut e, o, true, |_, r| r.iter_mut().for_each(|v| *v = crate::bert::gelu_erf(*v)));
        let (mut g, mut u) = (vec![0f32; tokens * pi], vec![0f32; tokens * pi]);
        linear(&self.merger_gate, pi, o, &e, tokens, &mut g);
        linear(&self.merger_up, pi, o, &e, tokens, &mut u);
        for (gv, &uv) in g.iter_mut().zip(&u) {
            *gv = *gv / (1.0 + (-*gv).exp()) * uv;
        }
        let mut out = vec![0f32; tokens * o];
        linear(&self.merger_down, o, pi, &g, tokens, &mut out);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Canvases of transformers' `smart_resize` (`image_processing_glm5_next.py`, factor 28,
    /// two frames, 16..8000 tokens).
    #[test]
    fn canvas_sizes() {
        let s = |h, w| smart_resize(2, h, w, 2, 28, 16, 8000).unwrap();
        assert_eq!(s(100, 77), (140, 112));
        assert_eq!(s(480, 640), (504, 644));
        assert_eq!(s(3000, 4000), (2156, 2884));
        assert_eq!(s(1080, 1920), (1092, 1932));
        assert_eq!(s(10, 2000), (28, 2016));
    }

    /// A `glm_loop` checkpoint's attachments go to this tower, not to Qwen's, whose loader
    /// refuses the SiLU of GLM-5.4's `vision_config` (the releases' config.json: the engine's
    /// images failed on it).
    #[cfg(has_test_data)]
    #[test]
    fn glm_loop_attachments_take_this_tower() {
        let dir = crate::testdir::path("glm-loop-vision-dispatch");
        std::fs::create_dir_all(&dir).unwrap();
        let cfg = serde_json::json!({
            "model_type": "glm_loop", "image_token_id": 7,
            "vision_config": {"model_type": "glm_loop_vision", "hidden_act": "silu", "depth": 1, "hidden_size": 32,
                "num_heads": 2, "intermediate_size": 64, "out_hidden_size": 64, "patch_size": 14,
                "spatial_merge_size": 2, "temporal_patch_size": 2, "in_channels": 3},
        });
        std::fs::write(dir.join("config.json"), cfg.to_string()).unwrap();
        // (A checkpoint without the tower's tensors: the GLM path says so.)
        let head = br#"{"x":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#;
        let mut file = (head.len() as u64).to_le_bytes().to_vec();
        file.extend_from_slice(head);
        file.extend_from_slice(&[0; 4]);
        std::fs::write(dir.join("model.safetensors"), file).unwrap();
        let files = ModelFiles::open(&dir, true).unwrap();
        let images = [std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/jpeg_420.jpg")];
        let req = crate::mm::MmRequest {
            model: &dir,
            images: &images,
            audios: &[],
            videos: &[],
            video: Default::default(),
            max_soft_tokens: 0,
            dump_mm: None,
            mmproj: crate::pixtral::Mmproj::Auto,
            pan_and_scan: false,
        };
        let Err(e) = crate::mm::prepare(&req, &files, 64) else {
            panic!("a tower without its tensors loaded")
        };
        let err = format!("{e:#}");
        std::fs::remove_dir_all(&dir).ok();
        assert!(err.contains("model.visual.patch_embed"), "{err}");
    }

    /// The frames `Glm5NextVideoProcessor.sample_frames` picks (2 a second).
    #[test]
    fn sampled_frames() {
        let f = |n, fps| sample_frames(n, fps, 2.0, 2048);
        assert_eq!(f(11, 4.0), [0, 1, 3, 4, 6, 6]);
        let v = f(300, 30.0);
        assert_eq!((v.len(), &v[..3], &v[17..]), (20, &[0, 15, 30][..], &[255, 270, 285][..]));
        let v = f(7201, 29.97);
        assert_eq!((v.len(), &v[..3], &v[477..]), (480, &[0, 15, 30][..], &[7148, 7163, 7178][..]));
        assert!(f(3, 24.0).is_empty());
    }
}
