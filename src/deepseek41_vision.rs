//! DeepSeek V4.1's vision tower, as DeepSeek's `inference/vision.py` and `image_processor.py`
//! (the text model is [`crate::deepseek4`]).
//!
//! An image is resized so that it costs at most `max_image_tokens` positions of the language
//! model (1024), keeping its aspect ratio: a small image is first scaled up to `min_pixels`, each
//! side is rounded up to whole patches of `patch_size` pixels (14), and an image over the budget
//! gets the largest size whose token grid fits. The picture is fitted into that size with
//! Pillow's bicubic resize and centered on gray (127), as `ImageOps.pad`. The pixels are
//! `(x / 255 - 0.5) / 0.5`, rounded to bf16 as the reference stores them.
//!
//! The encoder is a pre-norm ViT over the patches of one image (a linear patch embedding, RMS
//! norms, a fused query / key / value projection with biases, SwiGLU MLPs without) with 2D
//! rotary positions: of the 32 pairs of a 64-wide head (the two halves of the head, pair `j`
//! being elements `j` and `j + 32`), the first 16 turn with the patch's row and the last 16 with
//! its column. The aligner concatenates each `downsample_ratio` x `downsample_ratio` block of
//! patches (3 x 3, channel-major, the grid padded with zeros on the right and at the bottom)
//! and maps it through a two-layer GELU MLP to the text width.
//!
//! The language model sees an image as
//! `[start] ([image] * n_llm_w [newline]) * n_llm_h [end]`: every position carries
//! `image_token_id`, the cells take the aligner's rows in reading order and the three delimiters
//! learned embeddings ([`DeepSeek41Vision::encode`] returns the whole block).
//!
//! The tower is read from the checkpoint (`vision.*`, `aligner.*`, `image_start` / `image_end` /
//! `image_newline`) or, for a GGUF model, from llama.cpp's `mmproj` file (projector
//! `deepseek41v`), renamed to the checkpoint's names ([`mmproj_name`]; the fused SwiGLU input
//! projection is split in two there).

use crate::config::Ds41VisionConfig;
use crate::kernels::*;
use crate::model::{Lin, Quant, linear, linear_multi, load_lin};
use crate::safetensors::ModelFiles;
use anyhow::{Context, Result, bail};
use serde_json::Value;
use std::path::{Path, PathBuf};

/// The text of one position of an image span (token `image_token_id`).
pub const IMAGE_PLACEHOLDER: &str = "<｜deepseek_image｜>";
/// The id of [`IMAGE_PLACEHOLDER`] when the checkpoint does not give it (a GGUF model).
pub const IMAGE_TOKEN_ID: u32 = 129264;
/// llama.cpp's projector type of this tower.
pub const PROJECTOR: &str = "deepseek41v";
/// The epsilon of the tower's RMS norms (`vision.py`'s default, not the text model's 1e-20).
const EPS: f32 = 1e-6;
/// The smallest image budget `max_tokens` can set (as llama.cpp).
const MIN_BUDGET: usize = 16;

/// The vision settings of the DeepSeek V4.1 checkpoint folder `dir` and its image token id; None
/// when it is not one or has no vision tower.
pub fn load(dir: &Path) -> Result<Option<(Ds41VisionConfig, u32)>> {
    let Ok(bytes) = crate::fsx::read(&dir.join("config.json")) else {
        return Ok(None);
    };
    let raw: Value = serde_json::from_slice(&bytes)?;
    if raw.get("model_type").and_then(Value::as_str) != Some("deepseek_v41") {
        return Ok(None);
    }
    let Some(v) = raw.get("vision_config").filter(|v| v.is_object()) else {
        return Ok(None);
    };
    let c: Ds41VisionConfig = serde_json::from_value(v.clone()).context("deepseek_v41: vision_config")?;
    if c.num_hidden_layers == 0 {
        return Ok(None);
    }
    check(&c)?;
    let id = raw
        .get("image_token_id")
        .and_then(Value::as_u64)
        .map_or(IMAGE_TOKEN_ID, |x| x as u32);
    Ok(Some((c, id)))
}

/// [`load`] with the `mmproj` choice of a request: for a GGUF model the tower of the `mmproj`
/// file beside it (or the one given), returned with the settings.
pub fn load_with(dir: &Path, mmproj: &crate::pixtral::Mmproj) -> Result<Option<(Ds41VisionConfig, u32, Option<PathBuf>)>> {
    use crate::pixtral::{Mmproj, projector_type};
    let ours = |p: &Path| projector_type(p).as_deref() == Some(PROJECTOR);
    // The placeholder's id: the model's own (its config, or the vocabulary of a GGUF file).
    let id = || match load(dir) {
        Ok(Some((_, id))) => id,
        _ => gguf_image_token(dir).unwrap_or(IMAGE_TOKEN_ID),
    };
    match mmproj {
        Mmproj::None => return Ok(None),
        Mmproj::File(p) if !ours(p) => return Ok(None),
        Mmproj::File(p) => return Ok(Some((from_mmproj(p)?, id(), Some(p.clone())))),
        Mmproj::Auto => {}
    }
    if crate::gguf::is_gguf(dir) {
        return match crate::pixtral::mmproj_for(dir) {
            Some(p) if ours(&p) => Ok(Some((from_mmproj(&p)?, id(), Some(p)))),
            _ => Ok(None),
        };
    }
    Ok(load(dir)?.map(|(c, id)| (c, id, None)))
}

/// The id of [`IMAGE_PLACEHOLDER`] in the vocabulary of the GGUF model `path` (a file, or the
/// folder of one); None when it is not a GGUF model or has no such token.
fn gguf_image_token(path: &Path) -> Option<u32> {
    let file = if path.is_dir() {
        crate::gguf::model_in_dir(path)?
    } else {
        path.to_path_buf()
    };
    if !crate::gguf::is_gguf(&file) {
        return None;
    }
    let h = crate::gguf::header(&file).ok()?;
    let tokens = h.get("tokenizer.ggml.tokens")?.as_array()?;
    tokens.iter().position(|t| t.as_str() == Some(IMAGE_PLACEHOLDER)).map(|i| i as u32)
}

/// The settings of a llama.cpp `deepseek41v` `mmproj` file (`clip.vision.*`; the image budget
/// and the rotary base are not in the file: 1024 and 10000, as llama.cpp has them).
pub fn from_mmproj(path: &Path) -> Result<Ds41VisionConfig> {
    let h = crate::gguf::header(path)?;
    let int = |k: &str| {
        h.get(&format!("clip.vision.{k}"))
            .and_then(|v| v.as_u64())
            .map(|v| v as usize)
            .with_context(|| format!("{}: no clip.vision.{k}", path.display()))
    };
    let c = Ds41VisionConfig {
        num_hidden_layers: int("block_count")?,
        hidden_size: int("embedding_length")?,
        num_attention_heads: int("attention.head_count")?,
        intermediate_size: int("feed_forward_length")?,
        patch_size: int("patch_size")?,
        rope_theta: 10000.0,
        downsample_ratio: int("projector.scale_factor")?,
        max_image_tokens: 1024,
        min_pixels: int("image_min_pixels").unwrap_or(0),
        max_wh_ratio: None,
    };
    check(&c)?;
    Ok(c)
}

fn check(c: &Ds41VisionConfig) -> Result<()> {
    if c.num_attention_heads == 0
        || !c.hidden_size.is_multiple_of(c.num_attention_heads)
        || !(c.hidden_size / c.num_attention_heads).is_multiple_of(4)
    {
        bail!(
            "DeepSeek V4.1 vision: {} heads over a width of {}",
            c.num_attention_heads,
            c.hidden_size
        );
    }
    if c.patch_size == 0 || c.downsample_ratio == 0 || c.max_image_tokens < 4 || c.max_wh_ratio == Some(0) {
        bail!("DeepSeek V4.1 vision: bad patch, downsample or token settings");
    }
    Ok(())
}

/// The checkpoint's name of a tensor of llama.cpp's `deepseek41v` `mmproj` file (None: not
/// read). The two halves of a block's fused SwiGLU input projection go under `mlp.w1_gate` and
/// `mlp.w1_up`.
pub fn mmproj_name(name: &str) -> Option<String> {
    let top = match name {
        "v.patch_embd.weight" => "vision.patch_embed.proj.weight",
        "v.patch_embd.bias" => "vision.patch_embed.proj.bias",
        "v.post_ln.weight" => "vision.norm.weight",
        "mm.1.weight" => "aligner.w1.weight",
        "mm.1.bias" => "aligner.w1.bias",
        "mm.2.weight" => "aligner.w2.weight",
        "mm.2.bias" => "aligner.w2.bias",
        "v.token_embd.img_start" => "image_start",
        "v.token_embd.img_end" => "image_end",
        "v.image_newline" => "image_newline",
        n => {
            let (l, rest) = n.strip_prefix("v.blk.")?.split_once('.')?;
            let m = match rest {
                "ln1.weight" => "norm1.weight",
                "ln2.weight" => "norm2.weight",
                "attn_qkv.weight" => "attn.wqkv.weight",
                "attn_qkv.bias" => "attn.wqkv.bias",
                "attn_out.weight" => "attn.wo.weight",
                "attn_out.bias" => "attn.wo.bias",
                "ffn_gate.weight" => "mlp.w1_gate.weight",
                "ffn_up.weight" => "mlp.w1_up.weight",
                "ffn_down.weight" => "mlp.w2.weight",
                _ => return None,
            };
            return Some(format!("vision.blocks.{l}.{m}"));
        }
    };
    Some(top.to_string())
}

/// llama.cpp's `mmproj` file `path`, its tensors under the checkpoint's names
/// ([`mmproj_name`]), for [`DeepSeek41Vision::load`].
pub fn open_mmproj(path: &Path) -> Result<ModelFiles> {
    let mut f = ModelFiles::open(path, true)?;
    f.rename(mmproj_name);
    Ok(f)
}

/// The size an image is brought to and its token grid.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Plan {
    /// Pixels of the padded picture (multiples of the patch size).
    pub width: usize,
    pub height: usize,
    /// The language model's grid: `n_llm_h` rows of `n_llm_w` cells.
    pub n_llm_h: usize,
    pub n_llm_w: usize,
}

impl Plan {
    /// Positions of the image span: the cells, a newline per row, start and end.
    pub fn tokens(&self) -> usize {
        block_tokens(self.n_llm_h, self.n_llm_w)
    }
}

/// Positions of the span of an `n_llm_h` x `n_llm_w` grid (`num_image_tokens`).
pub fn block_tokens(n_llm_h: usize, n_llm_w: usize) -> usize {
    n_llm_h * (n_llm_w + 1) + 2
}

/// `plan_image_grid`: the resize plan of an image of `width` x `height` pixels, a pure function
/// of the size (`max_tokens`: the budget instead of the config's, 0 for the config's).
pub fn plan(c: &Ds41VisionConfig, width: usize, height: usize, max_tokens: usize) -> Result<Plan> {
    let (p, r) = (c.patch_size, c.downsample_ratio);
    let max_n = if max_tokens > 0 {
        max_tokens.max(MIN_BUDGET)
    } else {
        c.max_image_tokens
    };
    let (mut width, mut height) = (width, height);
    if let Some(m) = c.max_wh_ratio
        && width > height * m
    {
        width = height * m;
    }
    if width * height > 0 && width * height < c.min_pixels {
        let ratio = (c.min_pixels as f64 / (width * height) as f64).sqrt();
        width = (width as f64 * ratio) as usize;
        height = (height as f64 * ratio) as usize;
    }
    if width == 0 || height == 0 {
        bail!("an image of {width}x{height} pixels cannot be encoded");
    }
    let grid = |bh: usize, bw: usize| ((bh / p).div_ceil(r), (bw / p).div_ceil(r));
    let (mut bw, mut bh) = (width.div_ceil(p) * p, height.div_ceil(p) * p);
    let (mut gh, mut gw) = grid(bh, bw);
    if block_tokens(gh, gw) > max_n {
        // `solve_resize_ratio`: the largest size of the same aspect ratio whose grid fits.
        let ratio = height as f64 / width as f64;
        let max_w = ((max_n - 2) as f64 / ratio + 0.25).sqrt() - 0.5;
        let max_h = max_w * ratio;
        let cell = p * r;
        (bh, bw) = if max_w < 1.0 {
            // Very tall: a single column.
            ((max_n - 2) / 2 * cell, cell)
        } else if max_h < 1.0 {
            // Very wide: a single row.
            (cell, (max_n - 3) * cell)
        } else {
            let beta = ((max_w.floor() * cell as f64) / width as f64).min((max_h.floor() * cell as f64) / height as f64);
            (
                (height as f64 * beta / p as f64).floor() as usize * p,
                (width as f64 * beta / p as f64).floor() as usize * p,
            )
        };
        (gh, gw) = grid(bh, bw);
        if bh == 0 || bw == 0 || block_tokens(gh, gw) > max_n {
            bail!("an image of {width}x{height} pixels does not fit in {max_n} tokens");
        }
    }
    Ok(Plan {
        width: bw,
        height: bh,
        n_llm_h: gh,
        n_llm_w: gw,
    })
}

/// Python's `round` of a non-negative value (ties to even).
fn round_even(x: f64) -> usize {
    x.round_ties_even() as usize
}

/// The picture of `load_image` as RGB bytes of `plan.width` x `plan.height`: `rgb` (`[h][w][3]`)
/// resized to fit (Pillow's bicubic) and centered on gray, as `ImageOps.pad`; with a
/// `max_wh_ratio`, an image at least that wide is stretched to the size instead.
pub fn fit(c: &Ds41VisionConfig, rgb: &[u8], w: usize, h: usize, plan: &Plan) -> Vec<u8> {
    let (bw, bh) = (plan.width, plan.height);
    let resize = |tw: usize, th: usize| {
        if (tw, th) == (w, h) {
            rgb.to_vec()
        } else {
            crate::resample::resize_bicubic_rgb8(rgb, w, h, tw, th)
        }
    };
    if c.max_wh_ratio.is_some_and(|m| w >= m * h) {
        return resize(bw, bh);
    }
    // `ImageOps.contain`: the side that does not fill the frame is rounded from the ratio.
    let (mut tw, mut th) = (bw, bh);
    let (im_ratio, dest_ratio) = (w as f64 / h as f64, bw as f64 / bh as f64);
    if im_ratio > dest_ratio {
        th = round_even(h as f64 / w as f64 * bw as f64);
    } else if im_ratio < dest_ratio {
        tw = round_even(w as f64 / h as f64 * bh as f64);
    }
    if (tw, th) == (bw, bh) {
        return resize(bw, bh);
    }
    let mut out = vec![127u8; bw * bh * 3];
    let (tw, th) = (tw.min(bw), th.min(bh));
    if tw == 0 || th == 0 {
        return out;
    }
    let small = resize(tw, th);
    let (x0, y0) = if tw != bw {
        (round_even((bw - tw) as f64 * 0.5), 0)
    } else {
        (0, round_even((bh - th) as f64 * 0.5))
    };
    for y in 0..th {
        out[((y0 + y) * bw + x0) * 3..][..tw * 3].copy_from_slice(&small[y * tw * 3..][..tw * 3]);
    }
    out
}

/// A float rounded to the nearest bf16 value (ties to even), as `Tensor.to(torch.bfloat16)`.
fn bf16_round(x: f32) -> f32 {
    let b = x.to_bits();
    f32::from_bits(b.wrapping_add(0x7fff + ((b >> 16) & 1)) & 0xffff_0000)
}

/// A preprocessed image: the normalized patches (`[3 * p * p]` each: channel, row, column) of
/// an `n_vit_h` x `n_vit_w` grid in reading order.
pub struct DeepSeek41Image {
    pub patches: Vec<f32>,
    pub n_vit_h: usize,
    pub n_vit_w: usize,
    pub plan: Plan,
}

/// `load_image`: an RGB image (`[h][w][3]` bytes) as the tower's patches.
pub fn preprocess(c: &Ds41VisionConfig, rgb: &[u8], w: usize, h: usize, max_tokens: usize) -> Result<DeepSeek41Image> {
    if w == 0 || h == 0 || rgb.len() != w * h * 3 {
        bail!("image of {w}x{h} with {} bytes", rgb.len());
    }
    let plan = plan(c, w, h, max_tokens)?;
    let img = fit(c, rgb, w, h, &plan);
    let p = c.patch_size;
    let (n_vit_h, n_vit_w) = (plan.height / p, plan.width / p);
    let d = 3 * p * p;
    let bw = plan.width;
    let mut patches = vec![0f32; n_vit_h * n_vit_w * d];
    for_chunks(&mut patches, d, true, |i, row| {
        let (pr, pc) = (i / n_vit_w, i % n_vit_w);
        for ch in 0..3 {
            for y in 0..p {
                for x in 0..p {
                    let v = img[((pr * p + y) * bw + pc * p + x) * 3 + ch] as f32 / 255.0;
                    row[(ch * p + y) * p + x] = bf16_round((v - 0.5) / 0.5);
                }
            }
        }
    });
    Ok(DeepSeek41Image {
        patches,
        n_vit_h,
        n_vit_w,
        plan,
    })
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

/// The input projection of a SwiGLU MLP: `[2 * inter, H]` (gate rows, then up rows) in the
/// checkpoint, two matrices in an `mmproj` file.
// (One per layer: the size does not matter.)
#[allow(clippy::large_enum_variant)]
enum GateUp<'a> {
    Fused(Lin<'a>),
    Split(Lin<'a>, Lin<'a>),
}

struct Block<'a> {
    norm1: Vec<f32>,
    norm2: Vec<f32>,
    qkv: Affine<'a>, // [3 H, H]
    o: Affine<'a>,
    w1: GateUp<'a>,
    w2: Lin<'a>, // [H, inter]
}

pub struct DeepSeek41Vision<'a> {
    pub cfg: Ds41VisionConfig,
    patch: Affine<'a>, // [H, 3 * p * p]
    blocks: Vec<Block<'a>>,
    norm: Vec<f32>,
    w1: Affine<'a>, // [text, r * r * H]
    w2: Affine<'a>, // [text, text]
    start: Vec<f32>,
    end: Vec<f32>,
    newline: Vec<f32>,
    text_hidden: usize,
}

impl<'a> DeepSeek41Vision<'a> {
    /// Loads the tower from `files` (the checkpoint, or an opened `mmproj` file renamed with
    /// [`mmproj_name`]), producing `text_hidden`-wide tokens.
    pub fn load(cfg: Ds41VisionConfig, files: &'a ModelFiles, text_hidden: usize) -> Result<Self> {
        check(&cfg)?;
        let (h, inter) = (cfg.hidden_size, cfg.intermediate_size);
        if !files.has("vision.patch_embed.proj.weight") {
            bail!("this checkpoint has no vision tower (vision.*)");
        }
        let getf = |name: &str, n: usize| -> Result<Vec<f32>> {
            let info = files.info(name).with_context(|| format!("missing tensor {name}"))?;
            if info.shape.iter().product::<usize>() != n {
                bail!("tensor {name} has shape {:?}, expected {n} values", info.shape);
            }
            files.f32(name)
        };
        let lin = |name: &str, n_out: usize, n_in: usize| -> Result<Lin<'a>> {
            let info = files.info(name).with_context(|| format!("missing tensor {name}"))?;
            if info.shape.iter().product::<usize>() != n_out * n_in {
                bail!("tensor {name} has shape {:?}, expected [{n_out}, {n_in}]", info.shape);
            }
            // Float32 and float16 matrices (an mmproj file's patch embedding, a float16 or
            // float32 conversion) are used as stored, not rounded to bf16.
            let kind = match info.dtype.as_str() {
                "F32" => Some(crate::ggml::GgmlType::F32),
                "F16" => Some(crate::ggml::GgmlType::F16),
                _ => None,
            };
            if let (Some(kind), None, None) = (kind, info.ggml, info.mlx) {
                files.note_use(name, true, false);
                let m = crate::ggml::GgufMatrix::from_bytes(kind, files.bytes(name)?, n_out, n_in)?;
                return Ok(Lin::gguf(m));
            }
            load_lin(files, name, n_out, n_in, Quant::Bf16)
        };
        let affine = |name: &str, n_out: usize, n_in: usize| -> Result<Affine<'a>> {
            Ok(Affine {
                w: lin(&format!("{name}.weight"), n_out, n_in)?,
                b: getf(&format!("{name}.bias"), n_out)?,
            })
        };
        let d = 3 * cfg.patch_size * cfg.patch_size;
        let mut blocks = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            let p = format!("vision.blocks.{l}.");
            let w1 = if files.has(&format!("{p}mlp.w1.weight")) {
                GateUp::Fused(lin(&format!("{p}mlp.w1.weight"), 2 * inter, h)?)
            } else {
                GateUp::Split(
                    lin(&format!("{p}mlp.w1_gate.weight"), inter, h)?,
                    lin(&format!("{p}mlp.w1_up.weight"), inter, h)?,
                )
            };
            blocks.push(Block {
                norm1: getf(&format!("{p}norm1.weight"), h)?,
                norm2: getf(&format!("{p}norm2.weight"), h)?,
                qkv: affine(&format!("{p}attn.wqkv"), 3 * h, h)?,
                o: affine(&format!("{p}attn.wo"), h, h)?,
                w1,
                w2: lin(&format!("{p}mlp.w2.weight"), h, inter)?,
            });
        }
        let r2 = cfg.downsample_ratio * cfg.downsample_ratio;
        Ok(Self {
            patch: affine("vision.patch_embed.proj", h, d)?,
            blocks,
            norm: getf("vision.norm.weight", h)?,
            w1: affine("aligner.w1", text_hidden, r2 * h)?,
            w2: affine("aligner.w2", text_hidden, text_hidden)?,
            start: getf("image_start", text_hidden)?,
            end: getf("image_end", text_hidden)?,
            newline: getf("image_newline", text_hidden)?,
            text_hidden,
            cfg,
        })
    }

    /// [`preprocess`] with the tower's settings.
    pub fn preprocess(&self, rgb: &[u8], w: usize, h: usize, max_tokens: usize) -> Result<DeepSeek41Image> {
        preprocess(&self.cfg, rgb, w, h, max_tokens)
    }

    /// The aligner's rows of one image, `[n_llm_h * n_llm_w, text_hidden]` in reading order.
    ///
    /// With exact products on the GPU ([`crate::gpu::exact_here`]): each block's four
    /// projections with half-precision operands add their rounding to the residual, over 32
    /// layers up to 5.1e-2 of the embeddings (a position's cosine with the reference down to
    /// 0.987, Metal on an M3 Ultra) against 7.1e-5 exact, for 8% of the tower's time on its
    /// largest image. No single projection carries it: any one made exact leaves most of it.
    /// CUDA has one GEMM per weight format whatever this says: the same bits and the same time
    /// with and without it there (a DGX Spark, docs/deepseek-v4.md).
    pub fn encode_grid(&self, img: &DeepSeek41Image) -> Vec<f32> {
        crate::gpu::exact_here(|| self.grid(img))
    }

    fn grid(&self, img: &DeepSeek41Image) -> Vec<f32> {
        let c = &self.cfg;
        let (h, nh) = (c.hidden_size, c.num_attention_heads);
        let hd = h / nh;
        let (gh, gw) = (img.n_vit_h, img.n_vit_w);
        let n = gh * gw;
        let d = 3 * c.patch_size * c.patch_size;
        let mut x = vec![0f32; n * h];
        linear(&self.patch.w, h, d, &img.patches, n, &mut x);
        self.patch.add_bias(&mut x);

        // 2D rotary angles: the first half of a head's pairs turns with the row, the second
        // with the column, both over `hd / 4` frequencies.
        let half = hd / 2;
        let quarter = half / 2;
        let inv: Vec<f32> = (0..quarter)
            .map(|j| 1.0 / (c.rope_theta as f32).powf((2 * j) as f32 / half as f32))
            .collect();
        let (mut cos, mut sin) = (vec![0f32; n * half], vec![0f32; n * half]);
        for i in 0..n {
            let (r, col) = ((i / gw) as f32, (i % gw) as f32);
            for j in 0..half {
                let a = if j < quarter { r * inv[j] } else { col * inv[j - quarter] };
                cos[i * half + j] = a.cos();
                sin[i * half + j] = a.sin();
            }
        }

        let inter = c.intermediate_size;
        let mut hn = vec![0f32; n * h];
        let mut y = vec![0f32; n * h];
        let mut qkv = vec![0f32; n * 3 * h];
        let (mut q, mut k, mut v) = (vec![0f32; n * h], vec![0f32; n * h], vec![0f32; n * h]);
        let (mut g, mut u) = (vec![0f32; n * inter], vec![0f32; n * inter]);
        let mut gu = match self.blocks.first().map(|b| &b.w1) {
            Some(GateUp::Fused(_)) => vec![0f32; n * 2 * inter],
            _ => Vec::new(),
        };
        for b in &self.blocks {
            rmsnorm_f32w_rows(&x, h, &b.norm1, EPS, &mut hn);
            linear(&b.qkv.w, 3 * h, h, &hn, n, &mut qkv);
            for (part, buf) in [&mut q, &mut k, &mut v].into_iter().enumerate() {
                let bias = &b.qkv.b[part * h..(part + 1) * h];
                for_chunks(buf, h, true, |i, row| {
                    let src = &qkv[i * 3 * h + part * h..][..h];
                    for ((o, &s), &bv) in row.iter_mut().zip(src).zip(bias) {
                        *o = s + bv;
                    }
                    if part < 2 {
                        let (cs, sn) = (&cos[i * half..(i + 1) * half], &sin[i * half..(i + 1) * half]);
                        for head in row.chunks_exact_mut(hd) {
                            apply_rope(head, cs, sn);
                        }
                    }
                });
            }
            let att = crate::sd::ops::attention(&q, &k, &v, n, n, nh, hd, false);
            linear(&b.o.w, h, h, &att, n, &mut y);
            b.o.add_bias(&mut y);
            add_inplace(&mut x, &y);
            rmsnorm_f32w_rows(&x, h, &b.norm2, EPS, &mut hn);
            match &b.w1 {
                GateUp::Fused(w) => {
                    if gu.len() != n * 2 * inter {
                        gu.resize(n * 2 * inter, 0.0);
                    }
                    linear(w, 2 * inter, h, &hn, n, &mut gu);
                    for_chunks(&mut g, inter, true, |i, row| row.copy_from_slice(&gu[i * 2 * inter..][..inter]));
                    for_chunks(&mut u, inter, true, |i, row| {
                        row.copy_from_slice(&gu[i * 2 * inter + inter..][..inter])
                    });
                }
                GateUp::Split(wg, wu) => {
                    linear_multi(&mut [(wg, inter, &mut g[..]), (wu, inter, &mut u[..])], h, &hn, n);
                }
            }
            silu_mul(&mut g, &u);
            linear(&b.w2, h, inter, &g, n, &mut y);
            add_inplace(&mut x, &y);
        }
        rmsnorm_f32w_rows_inplace(&mut x, h, &self.norm, EPS);

        // The aligner: blocks of r x r patches (zeros past the grid), channel-major.
        let r = c.downsample_ratio;
        let (lh, lw) = (gh.div_ceil(r), gw.div_ceil(r));
        debug_assert_eq!((lh, lw), (img.plan.n_llm_h, img.plan.n_llm_w));
        let (t, md, th) = (lh * lw, h * r * r, self.text_hidden);
        let mut merged = vec![0f32; t * md];
        for_chunks(&mut merged, md, true, |ti, row| {
            let (pr, pc) = (ti / lw, ti % lw);
            for ki in 0..r {
                for kj in 0..r {
                    let (sy, sx) = (pr * r + ki, pc * r + kj);
                    if sy >= gh || sx >= gw {
                        continue;
                    }
                    let src = &x[(sy * gw + sx) * h..][..h];
                    for (ch, &val) in src.iter().enumerate() {
                        row[ch * r * r + ki * r + kj] = val;
                    }
                }
            }
        });
        let mut a = vec![0f32; t * th];
        linear(&self.w1.w, th, md, &merged, t, &mut a);
        self.w1.add_bias(&mut a);
        for_chunks(&mut a, th, true, |_, row| {
            row.iter_mut().for_each(|v| *v = crate::bert::gelu_erf(*v))
        });
        let mut out = vec![0f32; t * th];
        linear(&self.w2.w, th, th, &a, t, &mut out);
        self.w2.add_bias(&mut out);
        out
    }

    /// The embeddings of the image's whole span, `[plan.tokens(), text_hidden]`: the start
    /// embedding, each row of the grid followed by the newline embedding, the end embedding.
    pub fn encode(&self, img: &DeepSeek41Image) -> Vec<f32> {
        let grid = self.encode_grid(img);
        let th = self.text_hidden;
        let (lh, lw) = (img.plan.n_llm_h, img.plan.n_llm_w);
        let mut out = Vec::with_capacity(img.plan.tokens() * th);
        out.extend_from_slice(&self.start);
        for r in 0..lh {
            out.extend_from_slice(&grid[r * lw * th..(r + 1) * lw * th]);
            out.extend_from_slice(&self.newline);
        }
        out.extend_from_slice(&self.end);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn real() -> Ds41VisionConfig {
        Ds41VisionConfig {
            num_hidden_layers: 32,
            hidden_size: 1024,
            num_attention_heads: 16,
            intermediate_size: 2816,
            patch_size: 14,
            rope_theta: 10000.0,
            downsample_ratio: 3,
            max_image_tokens: 1024,
            min_pixels: 295936,
            max_wh_ratio: None,
        }
    }

    /// `plan_image_grid` of `image_processor.py` with the released settings, on sizes that take
    /// each branch (values from the reference).
    #[test]
    fn plan_matches_reference() {
        let c = real();
        let at = |w: usize, h: usize| {
            let p = plan(&c, w, h, 0).unwrap();
            (p.n_llm_h, p.n_llm_w, p.height, p.width)
        };
        for (w, h, want) in REFERENCE_PLANS {
            assert_eq!(at(*w, *h), *want, "{w}x{h}");
        }
    }

    /// `(width, height, (n_llm_h, n_llm_w, best_height, best_width))`.
    type PlanCase = (usize, usize, (usize, usize, usize, usize));
    const REFERENCE_PLANS: &[PlanCase] = &[
        (1024, 701, (17, 25, 714, 1036)),
        (450, 308, (11, 16, 462, 658)),
        (126, 84, (11, 16, 448, 672)),
        (3000, 2000, (25, 38, 1050, 1568)),
        (200, 1900, (46, 5, 1904, 210)),
        (4000, 90, (3, 96, 98, 4004)),
        (640, 480, (12, 16, 490, 644)),
        (1, 1, (13, 13, 546, 546)),
        (14, 14, (13, 13, 546, 546)),
        (544, 544, (13, 13, 546, 546)),
        (545, 543, (13, 13, 546, 546)),
        (1302, 1302, (31, 31, 1302, 1302)),
        (1303, 1302, (31, 31, 1288, 1302)),
        (9000, 20, (1, 275, 28, 11550)),
        (20, 9000, (275, 1, 11550, 28)),
        (100000, 30, (1, 1021, 42, 42882)),
        (30, 100000, (511, 1, 21462, 42)),
        (1920, 1080, (23, 41, 966, 1708)),
        (1080, 1920, (41, 23, 1708, 966)),
        (4032, 3024, (27, 36, 1134, 1512)),
        (333, 777, (20, 9, 840, 364)),
        (2, 5000, (511, 1, 21462, 42)),
        (7, 3, (9, 20, 364, 840)),
    ];

    /// A picture of `w` x `h` pixels: gradients with an edge, shifted by `seed`.
    fn picture(w: usize, h: usize, seed: usize) -> Vec<u8> {
        let mut v = Vec::with_capacity(w * h * 3);
        for y in 0..h {
            for x in 0..w {
                let edge = if (x + seed) % 11 < 4 { 90 } else { 0 };
                v.extend([
                    (x * 9 + y * 5 + seed * 31 + edge) as u8,
                    (x * 3 + y * 17 + seed) as u8,
                    (x * y + seed * 7) as u8,
                ]);
            }
        }
        v
    }

    /// A 24-bit BMP of [`picture`] (for the reference, which reads files).
    fn bmp(w: usize, h: usize, rgb: &[u8]) -> Vec<u8> {
        let row = (w * 3).next_multiple_of(4);
        let mut b = b"BM".to_vec();
        b.extend(((54 + row * h) as u32).to_le_bytes());
        b.extend([0; 4]);
        b.extend(54u32.to_le_bytes());
        b.extend(40u32.to_le_bytes());
        b.extend((w as i32).to_le_bytes());
        b.extend((h as i32).to_le_bytes());
        b.extend(1u16.to_le_bytes());
        b.extend(24u16.to_le_bytes());
        b.extend([0; 4]);
        b.extend(((row * h) as u32).to_le_bytes());
        b.extend([0; 16]);
        for y in (0..h).rev() {
            for px in rgb[y * w * 3..(y + 1) * w * 3].as_chunks::<3>().0 {
                b.extend([px[2], px[1], px[0]]);
            }
            b.resize(b.len() + row - w * 3, 0);
        }
        b
    }

    /// The pictures of [`tiny_tower_matches_the_reference`]: `(width, height, seed)`. The first
    /// is kept as it is, the second shrunk to the budget of 40 positions and padded, the third
    /// (a single column) padded on both sides.
    const PICTURES: [(usize, usize, usize); 3] = [(24, 16, 1), (50, 31, 2), (5, 44, 3)];

    /// The tiny tower ([`crate::deepseek4::tiny::write_chat_vision`]) against DeepSeek's code on
    /// the same checkpoint and pictures: the token grids, the preprocessed patches (their sum
    /// and three of them) and the span's embeddings (three values of each kind of position).
    /// The reference values are `tools/ref_deepseek41_vision.py` on the folder this test writes
    /// when `OXINFER_DS41_VISION_DUMP` names one (the checkpoint and the pictures as BMP files),
    /// printed by `--golden`.
    #[test]
    fn tiny_tower_matches_the_reference() {
        let dump = std::env::var_os("OXINFER_DS41_VISION_DUMP").map(std::path::PathBuf::from);
        let dir = dump
            .clone()
            .unwrap_or_else(|| std::env::temp_dir().join(format!("oxinfer-ds41-vision-ref-{}", std::process::id())));
        // The vocabulary the reference values were made with (the weights are drawn in order, so
        // the embedding's size moves the tower's): 264, before the tiny tokenizer's marked tokens.
        let over = serde_json::json!({"vocab_size": 264, "engram_token_map": (0..264).map(|i| i % 20).collect::<Vec<i32>>()});
        let c = crate::deepseek4::tiny::write_chat_vision(&dir, over).unwrap();
        if dump.is_some() {
            for (i, (w, h, seed)) in PICTURES.iter().enumerate() {
                std::fs::write(dir.join(format!("pic{i}.bmp")), bmp(*w, *h, &picture(*w, *h, *seed))).unwrap();
            }
            return;
        }
        let (vc, id) = load(&dir).unwrap().unwrap();
        assert_eq!(id, crate::deepseek4::tiny::IMAGE_TOKEN);
        let files = ModelFiles::open(&dir, true).unwrap();
        let th = c.hidden_size;
        let tower = DeepSeek41Vision::load(vc, &files, th).unwrap();
        for (i, (w, h, seed)) in PICTURES.iter().enumerate() {
            let img = tower.preprocess(&picture(*w, *h, *seed), *w, *h, 0).unwrap();
            let g = &GOLDEN[i];
            assert_eq!(
                [img.n_vit_h, img.n_vit_w, img.plan.n_llm_h, img.plan.n_llm_w],
                g.grid,
                "picture {i}"
            );
            let sum: f64 = img.patches.iter().map(|&x| x as f64).sum();
            assert!(
                (sum - g.patch_sum).abs() < 1e-6,
                "picture {i}: patch sum {sum}, the reference's {}",
                g.patch_sum
            );
            for (k, want) in g.patches {
                assert_eq!(img.patches[*k], *want, "picture {i}: patch value {k}");
            }
            let emb = tower.encode(&img);
            assert_eq!(emb.len(), img.plan.tokens() * th);
            for (k, want) in g.embeds {
                let got = emb[*k];
                assert!(
                    (got - want).abs() < 2e-4,
                    "picture {i}: embedding value {k}: {got}, the reference's {want}"
                );
            }
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    struct Golden {
        grid: [usize; 4],
        patch_sum: f64,
        patches: &'static [(usize, f32)],
        embeds: &'static [(usize, f32)],
    }

    // (The values as `ref_deepseek41_vision.py --golden` prints them.)
    #[allow(clippy::excessive_precision)]
    const GOLDEN: [Golden; 3] = [
        Golden {
            grid: [8, 12, 3, 4],
            patch_sum: -118.81671142578125,
            patches: &[(0, -0.051025390625), (577, 0.333984375), (1151, -0.2470703125)],
            embeds: &[(1, 0.686345), (18, -0.348694), (131, -3.148693), (244, 0.864650), (261, 0.832644)],
        },
        Golden {
            grid: [12, 19, 4, 7],
            patch_sum: -115.80789184570312,
            patches: &[(0, 0.255859375), (1369, 0.5703125), (2735, 0.498046875)],
            embeds: &[(1, 0.686345), (18, -1.746731), (275, 2.748779), (516, 0.864650), (533, 0.832644)],
        },
        Golden {
            grid: [22, 3, 8, 1],
            patch_sum: -110.3636474609375,
            patches: &[(0, 0.435546875), (397, 0.6640625), (791, -0.003936767578125)],
            embeds: &[(1, 0.686345), (18, -0.666460), (147, -4.262542), (260, 0.864650), (277, 0.832644)],
        },
    ];

    /// The span's layout, and the tower from llama.cpp's `mmproj` file: the same embeddings as
    /// from the checkpoint, found beside a GGUF model or given, never with `mmproj none`.
    #[test]
    fn tiny_tower_layout_and_mmproj() {
        use crate::pixtral::Mmproj;
        let dir = std::env::temp_dir().join(format!("oxinfer-ds41-vision-mmproj-{}", std::process::id()));
        let c = crate::deepseek4::tiny::write_chat_vision(&dir, serde_json::json!({})).unwrap();
        let th = c.hidden_size;
        let (vc, id, side) = load_with(&dir, &Mmproj::Auto).unwrap().unwrap();
        assert!(side.is_none() && id == crate::deepseek4::tiny::IMAGE_TOKEN);
        assert!(load_with(&dir, &Mmproj::None).unwrap().is_none());
        let files = ModelFiles::open(&dir, true).unwrap();
        let tower = DeepSeek41Vision::load(vc.clone(), &files, th).unwrap();
        // 26 x 16 pixels: 13 x 8 patches, 5 x 3 cells whose last column and row are part padding.
        let (w, h) = (26, 16);
        let img = tower.preprocess(&picture(w, h, 4), w, h, 0).unwrap();
        assert_eq!((img.n_vit_h, img.n_vit_w, img.plan.n_llm_h, img.plan.n_llm_w), (8, 13, 3, 5));
        assert_eq!(img.plan.tokens(), 20);
        let emb = tower.encode(&img);
        let row = |i: usize| &emb[i * th..(i + 1) * th];
        assert_eq!(row(0), &files.f32("image_start").unwrap()[..]);
        assert_eq!(row(19), &files.f32("image_end").unwrap()[..]);
        let newline = files.f32("image_newline").unwrap();
        for r in 0..3 {
            assert_eq!(row(1 + r * 6 + 5), &newline[..], "row {r}");
        }
        assert_eq!(&emb[th..6 * th], &tower.encode_grid(&img)[..5 * th]);
        assert!(emb.iter().all(|x| x.is_finite()));
        assert!(row(1) != row(2) && row(1) != row(7));
        // Another picture, other embeddings; a budget, a smaller grid.
        let other = tower.encode(&tower.preprocess(&picture(w, h, 5), w, h, 0).unwrap());
        assert!(emb.iter().zip(&other).any(|(a, b)| (a - b).abs() > 1e-3));
        let small = tower.preprocess(&picture(w, h, 4), w, h, 16).unwrap();
        assert!(small.plan.tokens() <= 16 && small.plan.tokens() < img.plan.tokens());

        // The same tower as an mmproj file beside a GGUF model (here any GGUF file).
        let sub = dir.join("gguf").join("Q4");
        std::fs::create_dir_all(&sub).unwrap();
        let proj = dir.join("gguf").join("mmproj-tiny-F32.gguf");
        crate::deepseek4::tiny::write_mmproj(&dir, &proj).unwrap();
        let model = sub.join("model-Q4.gguf");
        std::fs::copy(&proj, &model).unwrap();
        assert_eq!(crate::pixtral::projector_type(&proj).as_deref(), Some(PROJECTOR));
        let (pc, pid, pside) = load_with(&model, &Mmproj::Auto).unwrap().unwrap();
        assert_eq!((pid, pside.as_deref()), (IMAGE_TOKEN_ID, Some(proj.as_path())));
        assert!(load_with(&model, &Mmproj::None).unwrap().is_none());
        assert!(load_with(&dir, &Mmproj::File(proj.clone())).unwrap().is_some());
        assert_eq!(
            (pc.num_hidden_layers, pc.hidden_size, pc.num_attention_heads, pc.intermediate_size),
            (vc.num_hidden_layers, vc.hidden_size, vc.num_attention_heads, vc.intermediate_size)
        );
        assert_eq!(
            (pc.patch_size, pc.downsample_ratio, pc.max_image_tokens),
            (vc.patch_size, vc.downsample_ratio, 1024)
        );
        let pfiles = open_mmproj(&proj).unwrap();
        let ptower = DeepSeek41Vision::load(pc, &pfiles, th).unwrap();
        let pemb = ptower.encode(&ptower.preprocess(&picture(w, h, 4), w, h, 0).unwrap());
        assert_eq!(pemb.len(), emb.len());
        let max = emb.iter().zip(&pemb).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        assert!(max < 1e-5, "mmproj tower differs by {max}");
        // A projector of another model is not this tower's.
        assert!(mmproj_name("v.class_embd").is_none());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn bf16_rounding() {
        // 1 + 2^-8 is a tie between 1 and 1 + 2^-7: to even (1).
        assert_eq!(bf16_round(1.0 + 1.0 / 256.0), 1.0);
        assert_eq!(bf16_round(1.0 + 3.0 / 256.0), 1.0 + 4.0 / 256.0);
        assert_eq!(bf16_round(-0.5), -0.5);
        assert_eq!(bf16_round(0.0), 0.0);
    }

    #[test]
    fn mmproj_names() {
        assert_eq!(
            mmproj_name("v.blk.31.ffn_gate.weight").as_deref(),
            Some("vision.blocks.31.mlp.w1_gate.weight")
        );
        assert_eq!(
            mmproj_name("v.blk.0.attn_qkv.bias").as_deref(),
            Some("vision.blocks.0.attn.wqkv.bias")
        );
        assert_eq!(mmproj_name("v.token_embd.img_start").as_deref(), Some("image_start"));
        assert_eq!(mmproj_name("mm.2.weight").as_deref(), Some("aligner.w2.weight"));
        assert_eq!(mmproj_name("v.blk.0.ls1.weight"), None);
    }
}
