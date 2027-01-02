//! Muse Glimmer's vision tower (`model.vision_tower.*`, `model.vision_adapter.*`,
//! `model.vision_projection` of `MuseGlimmerForConditionalGeneration`): a ViT over patches
//! of 14 pixels whose image is resized to a grid of at most 4096 tokens of 2 x 2 patches.
//!
//! - The patch embedding is a linear layer over two frames of a patch (an image is its frame
//!   twice), plus a table of `side` x `side` positions resampled to the image's grid
//!   (bilinear, zeros outside), then a LayerNorm.
//! - Pre-norm blocks with biases, rotary angles of the patch's column and row (from 1) on the
//!   halves of each head, GELU MLPs. A `window_attention` layer attends inside windows of
//!   `side` x `side` patches, a `full_attention` one over the image.
//! - After a last LayerNorm the 2 x 2 patches of a token are laid side by side (channel by
//!   channel), then two GELU layers and the projection to the text width. The weightless RMS
//!   norm that follows is the text model's, on every row that enters it (`Model::embed_in`).
//!
//! The matrices are read as each release stores them: bf16; the INT4 release's 4-bit codes
//! with a scale and a minimum per 32 weights, and its int8 ones with a scale (both give the
//! bf16 values that release defines); the NVFP4 release's NVFP4 blocks and its MXFP8 ones
//! (E4M3 weights with a power of two per 32); llama.cpp's `mmproj` file (`clip` projector
//! `muse-glimmer-1.5`, [`mmproj_name`]). Images only: video frames are not read.
//!
//! `tools/ref_glimmer.py --image` is the same computation in numpy.

use crate::kernels::*;
use crate::model::{Lin, Quant, linear, linear_multi, load_lin};
use crate::safetensors::ModelFiles;
use anyhow::{Context, Result, bail};
use serde_json::Value;
use std::path::{Path, PathBuf};

const P: &str = "model.vision_tower.";
/// The projector type of the release's `mmproj` files.
pub const PROJECTOR: &str = "muse-glimmer-1.5";

#[derive(Clone, Debug)]
pub struct GlimmerVisionConfig {
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub intermediate_size: usize,
    pub patch_size: usize,
    /// Frames a patch spans (an image is its frame repeated).
    pub patch_temporal: usize,
    /// The side of the position table and of an attention window, in patches.
    pub side: usize,
    pub merge_size: usize,
    pub layer_norm_eps: f64,
    pub rope_theta: f64,
    /// Per layer: attention over the whole image (else inside its window).
    pub full: Vec<bool>,
    pub projector_hidden_size: usize,
    pub image_token_id: u32,
    /// Most tokens of an image (`max_image_tokens` of the processor).
    pub max_image_tokens: usize,
}

impl GlimmerVisionConfig {
    /// The vision settings of the checkpoint in `dir`, None when it is not a Muse Glimmer
    /// model with a vision tower.
    pub fn load(dir: &Path) -> Result<Option<Self>> {
        let Ok(bytes) = crate::fsx::read(&dir.join("config.json")) else {
            return Ok(None);
        };
        let raw: Value = serde_json::from_slice(&bytes)?;
        crate::config::check_sizes(&raw)?;
        if !raw
            .get("model_type")
            .and_then(Value::as_str)
            .is_some_and(crate::glimmer::is_model_type)
        {
            return Ok(None);
        }
        // Ora retains the multimodal configuration, but ships only the text weights.
        if crate::glimmer::ora::is_ora(&raw) {
            return Ok(None);
        }
        let Some(v) = raw.get("vision_config").filter(|v| v.is_object()) else {
            return Ok(None);
        };
        let max = crate::fsx::read(&dir.join("processor_config.json"))
            .ok()
            .and_then(|b| serde_json::from_slice::<Value>(&b).ok())
            .and_then(|p| p["image_processor"]["max_image_tokens"].as_u64())
            .unwrap_or(4096) as usize;
        Self::from_json(&raw, v, max).map(Some)
    }

    fn from_json(raw: &Value, v: &Value, max_image_tokens: usize) -> Result<Self> {
        let n = |k: &str| v[k].as_u64().map(|x| x as usize).with_context(|| format!("vision_config: no {k}"));
        let layers = n("num_hidden_layers")?;
        let full: Vec<bool> = match v["layer_types"].as_array() {
            Some(a) => a.iter().map(|t| t.as_str() == Some("full_attention")).collect(),
            None => default_full(layers),
        };
        let side = n("pos_emb_height")?;
        if full.len() != layers || v["pos_emb_width"].as_u64() != Some(side as u64) {
            bail!(
                "vision_config: {} layer types for {layers} layers, or a position table that is not square",
                full.len()
            );
        }
        let c = Self {
            hidden_size: n("hidden_size")?,
            num_hidden_layers: layers,
            num_attention_heads: n("num_attention_heads")?,
            intermediate_size: n("intermediate_size")?,
            patch_size: n("patch_size")?,
            patch_temporal: v["patch_temporal"].as_u64().unwrap_or(2) as usize,
            side,
            merge_size: n("merge_size")?,
            layer_norm_eps: v["layer_norm_eps"].as_f64().unwrap_or(1e-5),
            rope_theta: v["rope_parameters"]["rope_theta"].as_f64().unwrap_or(10000.0),
            full,
            projector_hidden_size: raw["projector_hidden_size"].as_u64().context("config: no projector_hidden_size")? as usize,
            image_token_id: raw["image_token_id"].as_u64().context("config: no image_token_id")? as u32,
            max_image_tokens,
        };
        c.check()?;
        Ok(c)
    }

    fn check(&self) -> Result<()> {
        let hd = self.hidden_size / self.num_attention_heads.max(1);
        if self.num_attention_heads == 0 || hd * self.num_attention_heads != self.hidden_size || !hd.is_multiple_of(4) {
            bail!("vision tower: {} heads over {} values", self.num_attention_heads, self.hidden_size);
        }
        if self.merge_size == 0 || self.patch_size == 0 || self.side == 0 || self.patch_temporal == 0 {
            bail!("vision tower: an empty patch, window or merge");
        }
        Ok(())
    }

    /// [`Self::load`] with the `mmproj` choice of a request: for a GGUF model the tower of the
    /// `mmproj` file beside it (or the one given), returned with the settings.
    pub fn load_with(dir: &Path, mmproj: &crate::pixtral::Mmproj) -> Result<Option<(Self, Option<PathBuf>)>> {
        use crate::pixtral::{Mmproj, projector_type};
        let ours = |p: &Path| projector_type(p).as_deref() == Some(PROJECTOR);
        match mmproj {
            Mmproj::None => return Ok(None),
            Mmproj::File(p) if !ours(p) => return Ok(None),
            Mmproj::File(p) => return Ok(Some((Self::from_mmproj(p)?, Some(p.clone())))),
            Mmproj::Auto => {}
        }
        if crate::gguf::is_gguf(dir) {
            return match crate::pixtral::mmproj_for(dir) {
                Some(p) if ours(&p) => Ok(Some((Self::from_mmproj(&p)?, Some(p)))),
                _ => Ok(None),
            };
        }
        Ok(Self::load(dir)?.map(|c| (c, None)))
    }

    /// The settings of a llama.cpp `mmproj` file (`clip.vision.*`). What the file does not say
    /// is the release's: which layers attend over the whole image (`default_full`), two
    /// frames a patch, the angles' base, the image token.
    pub fn from_mmproj(path: &Path) -> Result<Self> {
        let h = crate::gguf::header(path)?;
        let int = |k: &str| {
            h.get(&format!("clip.vision.{k}"))
                .and_then(|v| v.as_u64())
                .map(|v| v as usize)
                .with_context(|| format!("{}: no clip.vision.{k}", path.display()))
        };
        let ne = |name: &str, i: usize| {
            h.tensors
                .iter()
                .find(|t| t.name == name)
                .and_then(|t| t.ne.get(i).copied())
                .with_context(|| format!("{}: no {name}", path.display()))
        };
        let layers = int("block_count")?;
        let positions = ne("v.position_embd.weight", 1)?;
        let side = positions.isqrt();
        if side * side != positions {
            bail!("{}: {positions} positions are not a square table", path.display());
        }
        let c = Self {
            hidden_size: int("embedding_length")?,
            num_hidden_layers: layers,
            num_attention_heads: int("attention.head_count")?,
            intermediate_size: int("feed_forward_length")?,
            patch_size: int("patch_size")?,
            patch_temporal: 1 + h.tensors.iter().filter(|t| t.name.starts_with("v.patch_embd.weight.")).count(),
            side,
            merge_size: int("spatial_merge_size")?,
            layer_norm_eps: h
                .get("clip.vision.attention.layer_norm_epsilon")
                .and_then(|v| v.as_f64())
                .unwrap_or(1e-5),
            rope_theta: 10000.0,
            full: default_full(layers),
            projector_hidden_size: ne("mm.1.weight", 1)?,
            image_token_id: 200092,
            max_image_tokens: 4096,
        };
        c.check()?;
        Ok(c)
    }

    pub fn head_dim(&self) -> usize {
        self.hidden_size / self.num_attention_heads
    }

    /// The grid in patches (rows, columns; multiples of the merge) an image of `w` x `h`
    /// pixels is resized to, of at most `max_tokens` tokens: the grid of whole tokens nearest
    /// to the image's shape (the release's `smart_resize`).
    pub fn grid(&self, w: usize, h: usize, max_tokens: usize) -> (usize, usize) {
        let cell = (self.patch_size * self.merge_size) as f64;
        let max = max_tokens.max(1) as f64;
        let (mut ih, mut iw) = (h as f64 / cell, w as f64 / cell);
        let ratio = if ih > 0.0 { iw / ih } else { 1.0 };
        if ih * iw > max {
            ih = (max / ratio).sqrt();
            iw = ih * ratio;
        }
        let shape = h as f64 / w as f64;
        let mut best: Option<((usize, usize), f64)> = None;
        // (Python's `min` keeps the first of equals: floor before ceil, rows before columns.)
        for gh in [ih.floor(), ih.ceil()] {
            for gw in [iw.floor(), iw.ceil()] {
                if gh < 1.0 || gw < 1.0 || gh * gw > max {
                    continue;
                }
                let d = (gh / gw - shape).abs();
                if best.is_none_or(|b| d < b.1) {
                    best = Some(((gh as usize, gw as usize), d));
                }
            }
        }
        let (gh, gw) = best.map_or(
            ((ih.round_ties_even() as usize).max(1), (iw.round_ties_even() as usize).max(1)),
            |b| b.0,
        );
        (gh * self.merge_size, gw * self.merge_size)
    }
}

/// The layers of the release's tower that attend over the whole image: every fourth and the
/// last (3, 7, .. 47 and 49 of 50).
fn default_full(layers: usize) -> Vec<bool> {
    (0..layers).map(|i| i % 4 == 3 || i + 1 == layers).collect()
}

/// The checkpoint's name of a tensor of llama.cpp's `muse-glimmer-1.5` `mmproj` file (None:
/// not read). The patch embedding, one convolution a frame there, goes under `...weight@N`.
pub fn mmproj_name(name: &str) -> Option<String> {
    let pe = "patch_embedder.patch_embedding.weight";
    let top = match name {
        "v.patch_embd.weight" => format!("{P}{pe}@0"),
        "v.position_embd.weight" => format!("{P}patch_embedder.position_embedding_table.weight"),
        "v.pre_ln.weight" => format!("{P}ln_pre.weight"),
        "v.pre_ln.bias" => format!("{P}ln_pre.bias"),
        "v.post_ln.weight" => format!("{P}ln_post.weight"),
        "v.post_ln.bias" => format!("{P}ln_post.bias"),
        "mm.0.weight" => "model.vision_adapter.fc1.weight".into(),
        "mm.1.weight" => "model.vision_adapter.fc2.weight".into(),
        "mm.2.weight" => "model.vision_projection.weight".into(),
        n => {
            if let Some(t) = n.strip_prefix("v.patch_embd.weight.") {
                return t.parse::<usize>().ok().map(|t| format!("{P}{pe}@{t}"));
            }
            let (l, rest) = n.strip_prefix("v.blk.")?.split_once('.')?;
            let (base, suffix) = rest.rsplit_once('.')?;
            let m = match base {
                "ln1" => "norm1",
                "ln2" => "norm2",
                "ffn_up" => "mlp.fc1",
                "ffn_down" => "mlp.fc2",
                "attn_q" => "attn.q_proj",
                "attn_k" => "attn.k_proj",
                "attn_v" => "attn.v_proj",
                "attn_out" => "attn.proj",
                _ => return None,
            };
            format!("{P}layers.{l}.{m}.{suffix}")
        }
    };
    Some(top)
}

/// An `mmproj` file opened under the checkpoint's names ([`mmproj_name`]), for
/// [`GlimmerVision::load`].
pub fn open_mmproj(path: &Path) -> Result<ModelFiles> {
    let mut f = ModelFiles::open(path, true)?;
    f.rename(mmproj_name);
    Ok(f)
}

/// A linear layer with a bias.
struct Affine<'a> {
    w: Lin<'a>,
    b: Vec<f32>,
}

impl Affine<'_> {
    fn add_bias(&self, y: &mut [f32]) {
        let n = self.b.len();
        for_chunks(y, n, y.len() > 64 * n, |_, r| add_inplace(r, &self.b));
    }
}

struct Block<'a> {
    norm1: (Vec<f32>, Vec<f32>),
    norm2: (Vec<f32>, Vec<f32>),
    q: Affine<'a>,
    k: Affine<'a>,
    v: Affine<'a>,
    o: Affine<'a>,
    fc1: Affine<'a>,
    fc2: Affine<'a>,
}

pub struct GlimmerVision<'a> {
    pub cfg: GlimmerVisionConfig,
    /// The patch embedding of an image: `[hidden, 3 * p * p]` (channel, row, column), the sum
    /// of its frames' parts.
    patch: Vec<f32>,
    /// `[side * side, hidden]`.
    position: Vec<f32>,
    ln_pre: (Vec<f32>, Vec<f32>),
    ln_post: (Vec<f32>, Vec<f32>),
    blocks: Vec<Block<'a>>,
    fc1: Lin<'a>,
    fc2: Lin<'a>,
    proj: Lin<'a>,
    text_hidden: usize,
    /// An `mmproj` file's query and key rows: the two halves of a head side by side, pair by
    /// pair (llama.cpp's rotary embedding turns adjacent values), as the text model's are in
    /// its GGUF file.
    interleaved: bool,
}

/// A preprocessed image: a grid of `rows` x `cols` patches, each `[3 * p * p]` normalized
/// values (channel, row, column), in raster order.
pub struct GlimmerImage {
    pub patches: Vec<f32>,
    pub rows: usize,
    pub cols: usize,
}

/// LayerNorm with weight and bias over each row of `x` (`n` wide) into `y`.
fn layer_norm_rows(x: &[f32], n: usize, wb: &(Vec<f32>, Vec<f32>), eps: f32, y: &mut [f32]) {
    for_chunks(y, n, x.len() > 16 * n, |i, o| {
        let r = &x[i * n..(i + 1) * n];
        let mean = r.iter().sum::<f32>() / n as f32;
        let var = r.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n as f32;
        let inv = 1.0 / (var + eps).sqrt();
        for (((o, &v), &w), &b) in o.iter_mut().zip(r).zip(&wb.0).zip(&wb.1) {
            *o = (v - mean) * inv * w + b;
        }
    });
}

fn gelu_rows(x: &mut [f32], n: usize) {
    for_chunks(x, n, true, |_, r| r.iter_mut().for_each(|v| *v = crate::bert::gelu_erf(*v)));
}

/// bf16 values as a matrix of its own memory.
fn owned<'a>(vals: impl Iterator<Item = f32>, len: usize) -> Lin<'a> {
    let mut w = crate::quant::PageVec::<u16>::zeroed(len);
    for (o, v) in w.iter_mut().zip(vals) {
        *o = half::bf16::from_f32(v).to_bits();
    }
    Lin::bf16_owned(w)
}

/// The matrix `full` (`<base>.weight`, `[n_out, n_in]`) of the tower in the layout its
/// release stores:
///
/// - the INT4 release's 4-bit codes (`<base>.weight_packed`, the even column in the low
///   nibble) with `<base>.weight_scale` and `<base>.weight_min` (float16, one per group of a
///   row): `code * scale + min`, rounded to bf16 as that release defines it;
/// - its int8 weights (`I8`) with `<base>.weight_scale`: `code * scale`, rounded to bf16;
/// - the NVFP4 release's MXFP8 (`F8_E4M3` with `<base>.weight_scale_inv`, a power of two as an
///   E8M0 byte per 32 weights): `weight * 2^(byte - 127)`, exact in bf16;
/// - anything else as the text model's matrices ([`load_lin`]: bf16, NVFP4 blocks, a GGUF
///   file's types, an EXL3 trellis).
fn matrix<'a>(files: &'a ModelFiles, full: &str, n_out: usize, n_in: usize) -> Result<Lin<'a>> {
    let base = full.strip_suffix(".weight").unwrap_or(full);
    let groups_of = |name: &str| -> Result<(Vec<f32>, usize)> {
        let i = files.info(name).with_context(|| format!("missing tensor {name}"))?;
        let g = i.shape.last().copied().unwrap_or(0);
        if i.shape != [n_out, g] || g == 0 || !n_in.is_multiple_of(g) {
            bail!("{name}: shape {:?} for rows of {n_in}", i.shape);
        }
        Ok((files.f32(name)?, n_in / g))
    };
    let packed = format!("{base}.weight_packed");
    if let Some(pi) = files.info(&packed).filter(|_| files.has(&format!("{base}.weight_min"))) {
        if pi.dtype != "U8" || pi.shape != [n_out, n_in / 2] {
            bail!("{packed}: {} {:?} for [{n_out}, {n_in}]", pi.dtype, pi.shape);
        }
        let (scale, group) = groups_of(&format!("{base}.weight_scale"))?;
        let (min, g2) = groups_of(&format!("{base}.weight_min"))?;
        if g2 != group {
            bail!("{packed}: scales per {group} and minimums per {g2}");
        }
        let codes = files.bytes(&packed)?;
        let vals = (0..n_out * n_in).map(|i| {
            let c = (codes[i / 2] >> (4 * (i & 1))) & 15;
            let g = i / n_in * (n_in / group) + i % n_in / group;
            c as f32 * scale[g] + min[g]
        });
        return Ok(owned(vals, n_out * n_in));
    }
    // (An EXL3 tower: `<base>.trellis` in place of the weight, decoded by `load_lin`.)
    if crate::exl3::is_exl3(files, full) {
        return load_lin(files, full, n_out, n_in, Quant::Bf16);
    }
    let info = files.info(full).with_context(|| format!("missing tensor {full}"))?;
    if info.dtype == "I8" {
        if info.shape != [n_out, n_in] {
            bail!("{full}: shape {:?} for [{n_out}, {n_in}]", info.shape);
        }
        let (scale, group) = groups_of(&format!("{base}.weight_scale"))?;
        let codes = files.bytes(full)?;
        let vals = (0..n_out * n_in).map(|i| codes[i] as i8 as f32 * scale[i / n_in * (n_in / group) + i % n_in / group]);
        return Ok(owned(vals, n_out * n_in));
    }
    let inv = format!("{base}.weight_scale_inv");
    if info.dtype == "F8_E4M3" && files.has(&inv) {
        let si = files.info(&inv).unwrap();
        let g = si.shape.last().copied().unwrap_or(0);
        if info.shape != [n_out, n_in] || si.dtype != "U8" || si.shape != [n_out, g] || g == 0 || !n_in.is_multiple_of(g) {
            bail!(
                "{full}: MXFP8 parts {:?} / {} {:?} for [{n_out}, {n_in}]",
                info.shape,
                si.dtype,
                si.shape
            );
        }
        let group = n_in / g;
        let (w, e) = (files.bytes(full)?, files.bytes(&inv)?);
        let vals = (0..n_out * n_in).map(|i| {
            let p = e[i / n_in * g + i % n_in / group] as i32 - 127;
            crate::ggml::e4m3_to_f32(w[i]) * 2f32.powi(p)
        });
        return Ok(owned(vals, n_out * n_in));
    }
    load_lin(files, full, n_out, n_in, Quant::Bf16)
}

impl<'a> GlimmerVision<'a> {
    /// The tower of `files`: a checkpoint's, or an `mmproj` file opened under the checkpoint's
    /// names ([`mmproj_name`]).
    pub fn load(cfg: GlimmerVisionConfig, files: &'a ModelFiles, text_hidden: usize) -> Result<Self> {
        let (h, inter, m) = (cfg.hidden_size, cfg.intermediate_size, cfg.merge_size);
        let getf = |full: &str, n: usize| -> Result<Vec<f32>> {
            let info = files.info(full).with_context(|| format!("missing tensor {full}"))?;
            if info.shape.iter().product::<usize>() != n {
                bail!("tensor {full} has shape {:?}, expected {n} values", info.shape);
            }
            files.f32(full)
        };
        let affine = |name: &str, n_out: usize, n_in: usize| -> Result<Affine<'a>> {
            Ok(Affine {
                w: matrix(files, &format!("{P}{name}.weight"), n_out, n_in)?,
                b: getf(&format!("{P}{name}.bias"), n_out)?,
            })
        };
        let norm = |name: &str| -> Result<(Vec<f32>, Vec<f32>)> {
            Ok((getf(&format!("{P}{name}.weight"), h)?, getf(&format!("{P}{name}.bias"), h)?))
        };
        // The patch embedding of an image: its frames' parts added (the frame is repeated).
        let d = 3 * cfg.patch_size * cfg.patch_size;
        let pe = format!("{P}patch_embedder.patch_embedding.weight");
        let mut patch = vec![0f32; h * d];
        if files.has(&pe) {
            let w = getf(&pe, h * d * cfg.patch_temporal)?;
            for (o, r) in patch.chunks_mut(d).zip(w.chunks(d * cfg.patch_temporal)) {
                for f in r.chunks(d) {
                    add_inplace(o, f);
                }
            }
        } else if files.has(&format!("{pe}@0")) {
            for t in 0..cfg.patch_temporal {
                add_inplace(&mut patch, &getf(&format!("{pe}@{t}"), h * d)?);
            }
        } else {
            bail!("this checkpoint has no vision tower ({P}*)");
        }
        let mut blocks = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            let p = format!("layers.{l}.");
            blocks.push(Block {
                norm1: norm(&format!("{p}norm1"))?,
                norm2: norm(&format!("{p}norm2"))?,
                q: affine(&format!("{p}attn.q_proj"), h, h)?,
                k: affine(&format!("{p}attn.k_proj"), h, h)?,
                v: affine(&format!("{p}attn.v_proj"), h, h)?,
                o: affine(&format!("{p}attn.proj"), h, h)?,
                fc1: affine(&format!("{p}mlp.fc1"), inter, h)?,
                fc2: affine(&format!("{p}mlp.fc2"), h, inter)?,
            });
        }
        let ph = cfg.projector_hidden_size;
        Ok(Self {
            patch,
            position: getf(
                &format!("{P}patch_embedder.position_embedding_table.weight"),
                cfg.side * cfg.side * h,
            )?,
            ln_pre: norm("ln_pre")?,
            ln_post: norm("ln_post")?,
            blocks,
            fc1: load_lin(files, "model.vision_adapter.fc1.weight", ph, h * m * m, Quant::Bf16)?,
            fc2: load_lin(files, "model.vision_adapter.fc2.weight", ph, ph, Quant::Bf16)?,
            proj: load_lin(files, "model.vision_projection.weight", text_hidden, ph, Quant::Bf16)?,
            text_hidden,
            interleaved: files.metadata("format") == Some("gguf"),
            cfg,
        })
    }

    /// Resizes an RGB image (`[h][w][3]` bytes) to its grid of at most `max_tokens` tokens (0:
    /// the model's limit) with Pillow's Lanczos filter and normalizes it to -1 .. 1.
    pub fn preprocess(&self, rgb: &[u8], w: usize, h: usize, max_tokens: usize) -> Result<GlimmerImage> {
        if w == 0 || h == 0 || rgb.len() != w * h * 3 {
            bail!("image: {} bytes for {w}x{h} pixels", rgb.len());
        }
        let c = &self.cfg;
        let max = if max_tokens == 0 {
            c.max_image_tokens
        } else {
            max_tokens.min(c.max_image_tokens)
        };
        let (rows, cols) = c.grid(w, h, max);
        let p = c.patch_size;
        let (th, tw) = (rows * p, cols * p);
        let px = if (tw, th) == (w, h) {
            rgb.to_vec()
        } else {
            crate::resample::resize_lanczos_rgb8(rgb, w, h, tw, th)
        };
        let d = 3 * p * p;
        let mut patches = vec![0f32; rows * cols * d];
        for_chunks(&mut patches, d, true, |i, o| {
            let (r, col) = (i / cols, i % cols);
            for ch in 0..3 {
                for y in 0..p {
                    for x in 0..p {
                        let v = px[((r * p + y) * tw + col * p + x) * 3 + ch];
                        o[(ch * p + y) * p + x] = (v as f32 * (1.0 / 255.0) - 0.5) / 0.5;
                    }
                }
            }
        });
        Ok(GlimmerImage { patches, rows, cols })
    }

    /// The soft tokens of an image, `[rows * cols / merge^2, text hidden]`, before the RMS norm
    /// the text model applies to every row that enters it (`Model::embed_in`).
    pub fn encode(&self, img: &GlimmerImage) -> Vec<f32> {
        let c = &self.cfg;
        let (h, nh, hd, m, side) = (c.hidden_size, c.num_attention_heads, c.head_dim(), c.merge_size, c.side);
        let (gh, gw) = (img.rows, img.cols);
        let n = gh * gw;
        let d = 3 * c.patch_size * c.patch_size;
        let eps = c.layer_norm_eps as f32;
        // The taps of a position on the table: bilinear, corners not aligned, zeros outside.
        let taps = |i: usize, size: usize| -> [(isize, f32); 2] {
            let src = (i as f32 + 0.5) * side as f32 / size as f32 - 0.5;
            let lo = src.floor();
            [(lo as isize, 1.0 - (src - lo)), (lo as isize + 1, src - lo)]
        };
        let inside = |t: isize| (0..side as isize).contains(&t);
        let mut x = vec![0f32; n * h];
        for_chunks(&mut x, h, true, |i, row| {
            let px = &img.patches[i * d..(i + 1) * d];
            for (o, w) in row.iter_mut().zip(self.patch.chunks(d)) {
                *o = dot(w, px);
            }
            // (Patch (row, column) reads the table at column `row` and row `column`: the
            // reference's sampler takes its first coordinate as the width.)
            let (r, col) = (i / gw, i % gw);
            for (tc, wc) in taps(r, gh) {
                for (tr, wr) in taps(col, gw) {
                    if inside(tc) && inside(tr) {
                        let at = (tr as usize * side + tc as usize) * h;
                        axpy(row, wc * wr, &self.position[at..at + h]);
                    }
                }
            }
        });
        let mut y = vec![0f32; n * h];
        layer_norm_rows(&x, h, &self.ln_pre, eps, &mut y);
        std::mem::swap(&mut x, &mut y);

        // Rotary angles over a head's halves (element i with i + hd / 2): the column's on the
        // first quarter of the pairs, the row's on the second, positions from 1.
        let half = hd / 2;
        let quarter = half / 2;
        let inv: Vec<f32> = (0..quarter)
            .map(|j| 1.0 / (c.rope_theta as f32).powf((2 * j) as f32 / half as f32))
            .collect();
        let (mut cos, mut sin) = (vec![0f32; n * half], vec![0f32; n * half]);
        for i in 0..n {
            let (r, col) = (i / gw, i % gw);
            for j in 0..half {
                let a = if j < quarter {
                    (col + 1) as f32 * inv[j]
                } else {
                    (r + 1) as f32 * inv[j - quarter]
                };
                cos[i * half + j] = a.cos();
                sin[i * half + j] = a.sin();
            }
        }
        // The patches of each window of `side` x `side`, ragged at the far edges.
        let wc = gw.div_ceil(side);
        let mut windows: Vec<Vec<usize>> = vec![Vec::new(); gh.div_ceil(side) * wc];
        for i in 0..n {
            windows[(i / gw / side) * wc + i % gw / side].push(i);
        }

        let inter = c.intermediate_size;
        let mut hn = vec![0f32; n * h];
        let (mut q, mut k, mut v) = (vec![0f32; n * h], vec![0f32; n * h], vec![0f32; n * h]);
        let mut a = vec![0f32; n * inter];
        let rot: fn(&mut [f32], &[f32], &[f32]) = if self.interleaved {
            crate::kernels::apply_rope_interleaved
        } else {
            apply_rope
        };
        for (b, &full) in self.blocks.iter().zip(&c.full) {
            layer_norm_rows(&x, h, &b.norm1, eps, &mut hn);
            linear_multi(
                &mut [(&b.q.w, h, &mut q[..]), (&b.k.w, h, &mut k[..]), (&b.v.w, h, &mut v[..])],
                h,
                &hn,
                n,
            );
            b.q.add_bias(&mut q);
            b.k.add_bias(&mut k);
            b.v.add_bias(&mut v);
            for buf in [&mut q, &mut k] {
                for_chunks(buf, hd, true, |i, head| {
                    let j = i / nh;
                    rot(head, &cos[j * half..(j + 1) * half], &sin[j * half..(j + 1) * half]);
                });
            }
            let att = if full || windows.len() == 1 {
                crate::sd::ops::attention(&q, &k, &v, n, n, nh, hd, false)
            } else {
                let mut att = vec![0f32; n * h];
                let rows = |x: &[f32], w: &[usize]| -> Vec<f32> { w.iter().flat_map(|&i| x[i * h..(i + 1) * h].iter().copied()).collect() };
                for w in &windows {
                    let (wq, wk, wv) = (rows(&q, w), rows(&k, w), rows(&v, w));
                    let o = crate::sd::ops::attention(&wq, &wk, &wv, w.len(), w.len(), nh, hd, false);
                    for (r, &i) in o.chunks(h).zip(w) {
                        att[i * h..(i + 1) * h].copy_from_slice(r);
                    }
                }
                att
            };
            linear(&b.o.w, h, h, &att, n, &mut y);
            b.o.add_bias(&mut y);
            add_inplace(&mut x, &y);
            layer_norm_rows(&x, h, &b.norm2, eps, &mut hn);
            linear(&b.fc1.w, inter, h, &hn, n, &mut a);
            b.fc1.add_bias(&mut a);
            gelu_rows(&mut a, inter);
            linear(&b.fc2.w, h, inter, &a, n, &mut y);
            b.fc2.add_bias(&mut y);
            add_inplace(&mut x, &y);
        }
        layer_norm_rows(&x, h, &self.ln_post, eps, &mut y);

        // The patches of a token side by side: value `ch` of patch (dy, dx) at
        // `ch * m * m + dy * m + dx`.
        let (th, tw) = (gh / m, gw / m);
        let nt = th * tw;
        let wide = h * m * m;
        let mut merged = vec![0f32; nt * wide];
        for_chunks(&mut merged, wide, true, |t, o| {
            let (ty, tx) = (t / tw, t % tw);
            for dy in 0..m {
                for dx in 0..m {
                    let src = &y[((ty * m + dy) * gw + tx * m + dx) * h..][..h];
                    for (ch, &s) in src.iter().enumerate() {
                        o[ch * m * m + dy * m + dx] = s;
                    }
                }
            }
        });
        let ph = c.projector_hidden_size;
        let mut u = vec![0f32; nt * ph];
        linear(&self.fc1, ph, wide, &merged, nt, &mut u);
        gelu_rows(&mut u, ph);
        let mut u2 = vec![0f32; nt * ph];
        linear(&self.fc2, ph, ph, &u, nt, &mut u2);
        gelu_rows(&mut u2, ph);
        let mut out = vec![0f32; nt * self.text_hidden];
        linear(&self.proj, self.text_hidden, ph, &u2, nt, &mut out);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grids_follow_the_release_s_resize() {
        let c = GlimmerVisionConfig::from_json(
            &serde_json::json!({"projector_hidden_size": 48, "image_token_id": 7, "text_config": {}}),
            &serde_json::json!({
                "hidden_size": 32, "num_hidden_layers": 2, "num_attention_heads": 2, "intermediate_size": 64,
                "patch_size": 14, "pos_emb_height": 32, "pos_emb_width": 32, "merge_size": 2,
            }),
            4096,
        )
        .unwrap();
        assert_eq!(c.full, [false, true]);
        // (w, h) -> rows, columns in patches. Values of `smart_resize(h, w, 28, 4096)`.
        assert_eq!(c.grid(224, 224, 4096), (16, 16));
        assert_eq!(c.grid(640, 480, 4096), (34, 46));
        assert_eq!(c.grid(100, 30, 4096), (2, 6));
        assert_eq!(c.grid(10, 10, 4096), (2, 2));
        // Above the cap: 4096 tokens of the image's shape.
        assert_eq!(c.grid(4000, 3000, 4096), (110, 146));
        assert_eq!(c.grid(4000, 3000, 1024), (54, 72));
        let (r, k) = c.grid(4000, 3000, 4096);
        assert!(r * k / 4 <= 4096);
    }

    #[test]
    fn mmproj_names() {
        let n = |s: &str| mmproj_name(s).unwrap();
        assert_eq!(n("v.blk.7.attn_out.bias"), "model.vision_tower.layers.7.attn.proj.bias");
        assert_eq!(n("v.blk.49.ffn_up.weight"), "model.vision_tower.layers.49.mlp.fc1.weight");
        assert_eq!(
            n("v.patch_embd.weight.1"),
            "model.vision_tower.patch_embedder.patch_embedding.weight@1"
        );
        assert_eq!(n("mm.2.weight"), "model.vision_projection.weight");
        assert!(mmproj_name("v.class_embd").is_none());
    }

    /// The tower of an `mmproj` file (query and key rows in llama.cpp's order, a patch
    /// embedding per frame) gives the checkpoint's own tower's vectors.
    #[test]
    fn an_mmproj_file_is_the_checkpoint_s_tower() {
        use crate::glimmer::tiny;
        let dir = crate::testdir::path("glimmer-vision-mmproj");
        let mut vision = tiny::tiny_vision();
        // (The file does not say which layers see the whole image: the release's rule.)
        vision["num_hidden_layers"] = 4.into();
        vision["layer_types"] = serde_json::json!(["window_attention", "window_attention", "window_attention", "full_attention"]);
        let config = tiny::tiny_config(tiny::TINY_VOCAB, serde_json::json!({"vision_config": vision}));
        tiny::write_tiny(&dir, &config).unwrap();
        let side = dir.join("mmproj-tiny.gguf");
        tiny::write_tiny_mmproj(&dir, &side).unwrap();
        assert_eq!(crate::pixtral::projector_type(&side).as_deref(), Some(PROJECTOR));

        let own = GlimmerVisionConfig::load(&dir).unwrap().unwrap();
        let theirs = GlimmerVisionConfig::from_mmproj(&side).unwrap();
        assert_eq!(theirs.full, own.full);
        assert_eq!(
            (theirs.hidden_size, theirs.patch_temporal, theirs.side, theirs.projector_hidden_size),
            (own.hidden_size, own.patch_temporal, own.side, own.projector_hidden_size)
        );
        let files = ModelFiles::open(&dir, true).unwrap();
        let other = open_mmproj(&side).unwrap();
        let a = GlimmerVision::load(own, &files, 64).unwrap();
        let b = GlimmerVision::load(theirs, &other, 64).unwrap();
        let (w, h) = (24, 16);
        let rgb: Vec<u8> = (0..w * h * 3).map(|i| (i * 37 % 251) as u8).collect();
        let img = a.preprocess(&rgb, w, h, 0).unwrap();
        let (x, y) = (a.encode(&img), b.encode(&img));
        assert_eq!(x.len(), y.len());
        let top = x.iter().fold(0f32, |m, v| m.max(v.abs()));
        let diff = x.iter().zip(&y).fold(0f32, |m, (p, q)| m.max((p - q).abs()));
        assert!(top > 0.1 && diff <= 1e-4 * top, "vectors differ by {diff} (up to {top})");
        // Read as a checkpoint's rows, the same file is another tower.
        let mut wrong = GlimmerVision::load(GlimmerVisionConfig::from_mmproj(&side).unwrap(), &other, 64).unwrap();
        wrong.interleaved = false;
        let z = wrong.encode(&img);
        let off = x.iter().zip(&z).fold(0f32, |m, (p, q)| m.max((p - q).abs()));
        assert!(off > 1e-2 * top, "the row order makes no difference here ({off} of {top})");
    }
}
