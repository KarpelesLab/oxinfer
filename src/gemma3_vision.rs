//! Gemma 3's vision tower and projector (`Gemma3ForConditionalGeneration`: gemma-3-4b / 12b /
//! 27b-it): a SigLIP ViT (so400m-patch14 at 896 x 896 in the releases: 27 pre-norm layers of
//! 1152, biases everywhere, GELU in its tanh form, a learned position per patch, a last
//! LayerNorm), then `Gemma3MultiModalProjector`: the 64 x 64 patch grid averaged in squares to
//! 16 x 16 = 256 soft tokens, Gemma's RMS norm (`1 + weight`) and a matrix into the text width
//! (`mm_input_projection_weight`, stored `[vision, text]`).
//!
//! An image is resized to the tower's square with Pillow's bilinear filter (the release's
//! `Gemma3ImageProcessor`; pan-and-scan, off by default there, is not done), scaled to 0 .. 1
//! and normalized with mean and deviation 0.5. In the prompt it is `<start_of_image>`, a
//! placeholder per soft token and `<end_of_image>`, with a blank line on each side (the
//! processor's `full_image_sequence`, [`crate::chat::Gemma3Chat`] writes the blank lines); the
//! text model attends both ways among an image's soft tokens (`TextConfig::image_blocks`).
//! The placeholder is `<image_soft_token>`; llama.cpp's GGUF files have no such token (the
//! converter keeps the 262,144 pieces of `tokenizer.model`, and their embedding's rows), so
//! there it is the vocabulary's last `<unusedN>` token ([`placeholder_token`]): its embedding
//! is replaced as the release's placeholder's is, and the ids around it are the same.
//!
//! The tower is read from the checkpoint in both of its layouts (`vision_tower.vision_model.*`
//! and `multi_modal_projector.*` as transformers before 4.52 and Google's release save it,
//! `model.vision_tower.*` / `model.multi_modal_projector.*` after; an MLX copy's, whose patch
//! embedding has its channels last) or from llama.cpp's `mmproj` file (`clip.projector_type`
//! `gemma3`: the norm's `1 +` stored added, [`mmproj_name`]).

use crate::kernels::*;
use crate::model::{Lin, Quant, linear, linear_multi, load_lin};
use crate::safetensors::ModelFiles;
use anyhow::{Context, Result, bail};
use serde_json::Value;
use std::path::{Path, PathBuf};

/// llama.cpp's projector type of Gemma 3's `mmproj` files.
pub const PROJECTOR: &str = "gemma3";
/// The placeholder of a soft token, `<start_of_image>` and `<end_of_image>`.
pub const IMAGE_TOKEN: &str = "<image_soft_token>";
pub const IMAGE_START: &str = "<start_of_image>";
pub const IMAGE_END: &str = "<end_of_image>";

/// The names an `mmproj` file's tensors are read under ([`mmproj_name`]).
const T: &str = "vision_tower.vision_model.";
const M: &str = "multi_modal_projector.";

#[derive(Clone, Debug)]
pub struct Gemma3VisionConfig {
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub intermediate_size: usize,
    pub patch_size: usize,
    /// The side of the square an image is resized to, in pixels.
    pub image_size: usize,
    pub layer_norm_eps: f64,
    /// Soft tokens per image (a square number: 256).
    pub mm_tokens_per_image: usize,
    /// The soft tokens' placeholder ([`IMAGE_TOKEN`], or a GGUF file's stand-in for it,
    /// [`placeholder_token`]) and its id.
    pub image_token: String,
    pub image_token_id: u32,
}

impl Gemma3VisionConfig {
    /// The vision settings of the checkpoint in `dir`, None when it is not a Gemma 3 model with
    /// a vision tower.
    pub fn load(dir: &Path) -> Result<Option<Self>> {
        let Ok(bytes) = crate::fsx::read(&dir.join("config.json")) else {
            return Ok(None);
        };
        let raw: Value = serde_json::from_slice(&bytes)?;
        crate::config::check_sizes(&raw)?;
        if raw.get("model_type").and_then(Value::as_str) != Some("gemma3") {
            return Ok(None);
        }
        let Some(v) = raw.get("vision_config").filter(|v| v.is_object()) else {
            return Ok(None);
        };
        Self::from_json(&raw, v).map(Some)
    }

    fn from_json(raw: &Value, v: &Value) -> Result<Self> {
        // (transformers' defaults: `SiglipVisionConfig` and `Gemma3Config`.)
        let n = |o: &Value, k: &str, d: usize| o.get(k).and_then(Value::as_u64).map_or(d, |x| x as usize);
        let c = Self {
            hidden_size: n(v, "hidden_size", 768),
            num_hidden_layers: n(v, "num_hidden_layers", 12),
            num_attention_heads: n(v, "num_attention_heads", 12),
            intermediate_size: n(v, "intermediate_size", 3072),
            patch_size: n(v, "patch_size", 16),
            image_size: n(v, "image_size", 224),
            layer_norm_eps: v.get("layer_norm_eps").and_then(Value::as_f64).unwrap_or(1e-6),
            mm_tokens_per_image: n(raw, "mm_tokens_per_image", 256),
            image_token: IMAGE_TOKEN.to_string(),
            image_token_id: n(raw, "image_token_index", 262_144) as u32,
        };
        if let Some(a) = v.get("hidden_act").and_then(Value::as_str)
            && a != "gelu_pytorch_tanh"
        {
            bail!("Gemma 3 vision tower with activation {a:?} is not supported (gelu_pytorch_tanh is)");
        }
        c.check()?;
        Ok(c)
    }

    fn check(&self) -> Result<()> {
        let hd = self.hidden_size / self.num_attention_heads.max(1);
        if self.num_attention_heads == 0 || hd * self.num_attention_heads != self.hidden_size {
            bail!("vision tower: {} heads over {} values", self.num_attention_heads, self.hidden_size);
        }
        let side = self.patches_per_side();
        let ts = self.tokens_per_side();
        if self.patch_size == 0 || side * self.patch_size != self.image_size || ts == 0 || ts * ts != self.mm_tokens_per_image {
            bail!(
                "vision tower: {} x {} pixels in patches of {} into {} tokens",
                self.image_size,
                self.image_size,
                self.patch_size,
                self.mm_tokens_per_image
            );
        }
        if !side.is_multiple_of(ts) {
            bail!("vision tower: a grid of {side} patches does not pool into {ts} tokens a side");
        }
        Ok(())
    }

    /// [`Self::load`] with the `mmproj` choice of a request: for a GGUF model the tower of the
    /// `mmproj` file beside it (or the one given), returned with the settings.
    pub fn load_with(dir: &Path, mmproj: &crate::pixtral::Mmproj) -> Result<Option<(Self, Option<PathBuf>)>> {
        use crate::pixtral::{Mmproj, projector_type};
        let ours = |p: &Path| projector_type(p).as_deref() == Some(PROJECTOR);
        let gemma3 = || crate::config::model_type(dir).is_ok_and(|m| m == "gemma3" || m == "gemma3_text");
        match mmproj {
            Mmproj::None => return Ok(None),
            Mmproj::File(p) if !ours(p) || !gemma3() => return Ok(None),
            Mmproj::File(p) => return Ok(Some((Self::from_mmproj(p, dir)?, Some(p.clone())))),
            Mmproj::Auto => {}
        }
        if crate::gguf::is_gguf(dir) {
            return match crate::pixtral::mmproj_for(dir) {
                Some(p) if ours(&p) && gemma3() => Ok(Some((Self::from_mmproj(&p, dir)?, Some(p)))),
                _ => Ok(None),
            };
        }
        Ok(Self::load(dir)?.map(|c| (c, None)))
    }

    /// The settings of a llama.cpp `mmproj` file (`clip.vision.*`; the pooling of
    /// `clip.vision.projector.scale_factor`, 4 when absent) for the GGUF model `model`, whose
    /// vocabulary gives the placeholder ([`placeholder_token`]).
    pub fn from_mmproj(path: &Path, model: &Path) -> Result<Self> {
        let h = crate::gguf::header(path)?;
        let int = |k: &str| {
            h.get(&format!("clip.vision.{k}"))
                .and_then(|v| v.as_u64())
                .map(|v| v as usize)
                .with_context(|| format!("{}: no clip.vision.{k}", path.display()))
        };
        let (image_size, patch_size) = (int("image_size")?, int("patch_size")?);
        let scale = h
            .get("clip.vision.projector.scale_factor")
            .and_then(|v| v.as_u64())
            .map_or(4, |v| v as usize)
            .max(1);
        let ts = image_size / patch_size.max(1) / scale;
        let mut c = Self {
            hidden_size: int("embedding_length")?,
            num_hidden_layers: int("block_count")?,
            num_attention_heads: int("attention.head_count")?,
            intermediate_size: int("feed_forward_length")?,
            patch_size,
            image_size,
            layer_norm_eps: h
                .get("clip.vision.attention.layer_norm_epsilon")
                .and_then(|v| v.as_f64())
                .unwrap_or(1e-6),
            mm_tokens_per_image: ts * ts,
            image_token: String::new(),
            image_token_id: 0,
        };
        (c.image_token, c.image_token_id) = placeholder_token(model)?;
        c.check()?;
        Ok(c)
    }

    pub fn head_dim(&self) -> usize {
        self.hidden_size / self.num_attention_heads
    }

    pub fn patches_per_side(&self) -> usize {
        self.image_size / self.patch_size.max(1)
    }

    pub fn tokens_per_side(&self) -> usize {
        self.mm_tokens_per_image.isqrt()
    }

    /// The placeholder text of one image (without the blank lines around it).
    pub fn placeholder(&self) -> String {
        format!("{IMAGE_START}{}{IMAGE_END}", self.image_token.repeat(self.mm_tokens_per_image))
    }

    /// The placeholder text of an image and its `crops` pan-and-scan crops, as the release's
    /// processor writes them (`Gemma3Processor.replace_image_token`; the blank lines around
    /// each image are [`crate::chat::Gemma3Chat`]'s): the image alone without crops.
    pub fn placeholder_with_crops(&self, crops: usize) -> String {
        let one = self.placeholder();
        if crops == 0 {
            return one;
        }
        format!("{PAS_BEFORE}{one}{PAS_BETWEEN}{}", vec![one.as_str(); crops].join(" "))
    }
}

/// What the release's processor writes before an image with pan-and-scan crops, and between it
/// and its crops ([`Gemma3VisionConfig::placeholder_with_crops`]).
pub const PAS_BEFORE: &str = "Here is the original image ";
pub const PAS_BETWEEN: &str = " and here are some crops to help you see better ";

/// The crops pan-and-scan takes of a `w` x `h` image (the release's processor with
/// `do_pan_and_scan`, its defaults: crops of 256 pixels at least, 4 at most, an aspect ratio
/// of 1.2 at least): `(x, y, width, height)` in raster order, none when the image is not
/// elongated enough or its crops would be too small. As `Gemma3ImageProcessor.pan_and_scan`:
/// about one crop per square of the long side (rounded half up, 2 to 4), each `ceil(side / n)`
/// long, the last one cut at the image's edge.
pub fn pan_and_scan_crops(w: usize, h: usize) -> Vec<(usize, usize, usize, usize)> {
    const MIN_CROP: usize = 256;
    const MAX_CROPS: usize = 4;
    const MIN_RATIO: f64 = 1.2;
    if w == 0 || h == 0 {
        return Vec::new();
    }
    let crops = |long: usize, short: usize| -> Option<usize> {
        let ratio = long as f64 / short as f64;
        if ratio < MIN_RATIO {
            return None;
        }
        Some(((ratio + 0.5).floor() as usize).min(long / MIN_CROP).clamp(2, MAX_CROPS))
    };
    let (nw, nh) = if w >= h {
        match crops(w, h) {
            Some(n) => (n, 1),
            None => return Vec::new(),
        }
    } else {
        match crops(h, w) {
            Some(n) => (1, n),
            None => return Vec::new(),
        }
    };
    let (cw, ch) = (w.div_ceil(nw), h.div_ceil(nh));
    if cw.min(ch) < MIN_CROP {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(nw * nh);
    for j in 0..nh {
        for i in 0..nw {
            let (x, y) = (i * cw, j * ch);
            out.push((x, y, cw.min(w - x), ch.min(h - y)));
        }
    }
    out
}

/// The `cw` x `ch` pixels at `(x, y)` of an RGB image `w` pixels wide.
pub fn crop_rgb(rgb: &[u8], w: usize, (x, y, cw, ch): (usize, usize, usize, usize)) -> Vec<u8> {
    let mut out = Vec::with_capacity(cw * ch * 3);
    for r in y..y + ch {
        out.extend_from_slice(&rgb[(r * w + x) * 3..(r * w + x + cw) * 3]);
    }
    out
}

/// The soft tokens' placeholder in the vocabulary of GGUF model `model`, and its id:
/// [`IMAGE_TOKEN`] when the file has it, else the last `<unusedN>` token. llama.cpp's
/// converter leaves `<image_soft_token>` out (an added token after the 262,144 pieces of the
/// release's `tokenizer.model`, past the embedding rows it keeps): a token of the vocabulary
/// that no text uses stands in for it, its embedding replaced as the release's is.
pub fn placeholder_token(model: &Path) -> Result<(String, u32)> {
    let h = crate::gguf::header(model)?;
    let tokens = h
        .get("tokenizer.ggml.tokens")
        .and_then(crate::gguf::Value::as_array)
        .context("GGUF has no tokenizer.ggml.tokens")?;
    let unused = |t: &str| {
        t.strip_prefix("<unused")
            .and_then(|r| r.strip_suffix('>'))
            .is_some_and(|n| n.parse::<u32>().is_ok())
    };
    let at = tokens
        .iter()
        .position(|t| t.as_str() == Some(IMAGE_TOKEN))
        .or_else(|| tokens.iter().rposition(|t| t.as_str().is_some_and(unused)))
        .context("the GGUF vocabulary has neither <image_soft_token> nor an <unusedN> token for the images")?;
    Ok((tokens[at].as_str().unwrap_or_default().to_string(), u32::try_from(at)?))
}

/// The checkpoint's name (the layout of transformers before 4.52) of a tensor of llama.cpp's
/// `gemma3` `mmproj` file (None: not read).
pub fn mmproj_name(name: &str) -> Option<String> {
    let top = match name {
        "v.patch_embd.weight" => format!("{T}embeddings.patch_embedding.weight"),
        "v.patch_embd.bias" => format!("{T}embeddings.patch_embedding.bias"),
        "v.position_embd.weight" => format!("{T}embeddings.position_embedding.weight"),
        "v.post_ln.weight" => format!("{T}post_layernorm.weight"),
        "v.post_ln.bias" => format!("{T}post_layernorm.bias"),
        "mm.input_projection.weight" => format!("{M}mm_input_projection_weight"),
        "mm.soft_emb_norm.weight" => format!("{M}mm_soft_emb_norm.weight"),
        n => {
            let (l, rest) = n.strip_prefix("v.blk.")?.split_once('.')?;
            let (base, suffix) = rest.rsplit_once('.')?;
            let m = match base {
                "ln1" => "layer_norm1",
                "ln2" => "layer_norm2",
                "ffn_up" => "mlp.fc1",
                "ffn_down" => "mlp.fc2",
                "attn_q" => "self_attn.q_proj",
                "attn_k" => "self_attn.k_proj",
                "attn_v" => "self_attn.v_proj",
                "attn_out" => "self_attn.out_proj",
                _ => return None,
            };
            format!("{T}encoder.layers.{l}.{m}.{suffix}")
        }
    };
    Some(top)
}

/// An `mmproj` file opened under the checkpoint's names ([`mmproj_name`]), for
/// [`Gemma3Vision::load`].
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
    ln1: (Vec<f32>, Vec<f32>),
    ln2: (Vec<f32>, Vec<f32>),
    q: Affine<'a>,
    k: Affine<'a>,
    v: Affine<'a>,
    o: Affine<'a>,
    fc1: Affine<'a>,
    fc2: Affine<'a>,
}

pub struct Gemma3Vision<'a> {
    pub cfg: Gemma3VisionConfig,
    /// The patch embedding `[hidden, 3 * p * p]` (channel, row, column) and its bias.
    patch: Vec<f32>,
    patch_bias: Vec<f32>,
    /// `[patches, hidden]`.
    position: Vec<f32>,
    blocks: Vec<Block<'a>>,
    post_ln: (Vec<f32>, Vec<f32>),
    /// The soft-token norm's gain with its `1 +`.
    norm: Vec<f32>,
    /// The projection `[text hidden, hidden]` (the stored matrix transposed), float32.
    proj: Lin<'a>,
    text_hidden: usize,
    /// The MLP's width as its matrices are held (padded for an accelerator).
    inter_p: usize,
    /// The device session of whole tower passes ([`crate::gpu::unet::Session::vit`]), made by
    /// the first encode on an accelerator that has one.
    gpu: std::sync::Mutex<Option<Box<dyn crate::gpu::unet::Session>>>,
}

/// A preprocessed image: `[patches, 3 * p * p]` normalized values (channel, row, column), the
/// patches in raster order.
pub struct Gemma3Image {
    pub patches: Vec<f32>,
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

/// The matrix `full` (`[n_out, n_in]`) zero-padded to `[po, pi]`, in its own memory: bf16 as
/// stored, a float16 one (an `mmproj` file's) in float16, anything else in float32.
fn padded<'a>(files: &ModelFiles, full: &str, n_out: usize, n_in: usize, po: usize, pi: usize) -> Result<Lin<'a>> {
    use crate::ggml::{GgmlType, GgufMatrix};
    let info = files.info(full).with_context(|| format!("missing tensor {full}"))?;
    if info.shape != [n_out, n_in] {
        bail!("tensor {full} has shape {:?}, expected [{n_out}, {n_in}]", info.shape);
    }
    let dtype = info.dtype.clone();
    let vals = files.f32(full)?;
    let rows = || {
        vals.chunks(n_in)
            .flat_map(|r| r.iter().copied().chain(std::iter::repeat_n(0.0, pi - n_in)))
    };
    let fill = po * pi;
    Ok(match dtype.as_str() {
        "BF16" => {
            let mut w = crate::quant::PageVec::<u16>::zeroed(fill);
            for (o, v) in w.iter_mut().zip(rows()) {
                *o = half::bf16::from_f32(v).to_bits();
            }
            Lin::bf16_owned(w)
        }
        "F16" => {
            let mut w = crate::quant::PageVec::<u8>::zeroed(fill * 2);
            for (o, v) in w.as_chunks_mut::<2>().0.iter_mut().zip(rows()) {
                *o = half::f16::from_f32(v).to_le_bytes();
            }
            Lin::gguf(GgufMatrix::new(GgmlType::F16, w.into(), po, pi)?)
        }
        _ => {
            let mut w = crate::quant::PageVec::<u8>::zeroed(fill * 4);
            for (o, v) in w.as_chunks_mut::<4>().0.iter_mut().zip(rows()) {
                *o = v.to_le_bytes();
            }
            Lin::gguf(GgufMatrix::new(GgmlType::F32, w.into(), po, pi)?)
        }
    })
}

/// The tower's prefix in `files` (`model.vision_tower.vision_model.` or
/// `vision_tower.vision_model.`) and the projector's.
fn prefixes(files: &ModelFiles) -> Result<(&'static str, &'static str)> {
    for (t, m) in [("model.vision_tower.vision_model.", "model.multi_modal_projector."), (T, M)] {
        if files.has(&format!("{t}embeddings.patch_embedding.weight")) {
            return Ok((t, m));
        }
    }
    bail!("this checkpoint has no Gemma 3 vision tower (vision_tower.vision_model.*)")
}

impl<'a> Gemma3Vision<'a> {
    /// The tower of `files`: a checkpoint's, or an `mmproj` file opened under the checkpoint's
    /// names ([`open_mmproj`]).
    pub fn load(cfg: Gemma3VisionConfig, files: &'a ModelFiles, text_hidden: usize) -> Result<Self> {
        let (h, inter) = (cfg.hidden_size, cfg.intermediate_size);
        let (tp, mp) = prefixes(files)?;
        let getf = |full: &str, n: usize| -> Result<Vec<f32>> {
            let info = files.info(full).with_context(|| format!("missing tensor {full}"))?;
            if info.shape.iter().product::<usize>() != n {
                bail!("tensor {full} has shape {:?}, expected {n} values", info.shape);
            }
            files.f32(full)
        };
        let affine = |name: &str, n_out: usize, n_in: usize| -> Result<Affine<'a>> {
            Ok(Affine {
                w: load_lin(files, &format!("{tp}{name}.weight"), n_out, n_in, Quant::Bf16)?,
                b: getf(&format!("{tp}{name}.bias"), n_out)?,
            })
        };
        // With an accelerator, the MLP's width (4304: not a whole number of its tiles) is
        // zero-padded so that its matmuls run there (copies of those matrices, 0.5 GB for the
        // release's tower). The padded outputs are GELU(0) = 0 and meet zero weights.
        let inter_p = match crate::gpu::active() {
            Some(_) => inter.next_multiple_of(64),
            None => inter,
        };
        let mlp_affine = |name: &str, n_out: usize, n_in: usize| -> Result<Affine<'a>> {
            let (po, pi) = (
                if n_out == inter { inter_p } else { n_out },
                if n_in == inter { inter_p } else { n_in },
            );
            if (po, pi) == (n_out, n_in) {
                return affine(name, n_out, n_in);
            }
            let mut b = getf(&format!("{tp}{name}.bias"), n_out)?;
            b.resize(po, 0.0);
            Ok(Affine {
                w: padded(files, &format!("{tp}{name}.weight"), n_out, n_in, po, pi)?,
                b,
            })
        };
        let norm = |name: &str| -> Result<(Vec<f32>, Vec<f32>)> {
            Ok((getf(&format!("{tp}{name}.weight"), h)?, getf(&format!("{tp}{name}.bias"), h)?))
        };
        let d = 3 * cfg.patch_size * cfg.patch_size;
        let n = cfg.patches_per_side() * cfg.patches_per_side();
        // (The first mmproj files, of llama.cpp's `gemma3_convert_encoder_to_gguf.py`, name the
        // MLP's matrices the other way round, as its llava converters did: `ffn_down` the first,
        // `[intermediate, hidden]`.)
        let fc1 = format!("{tp}encoder.layers.0.mlp.fc1.weight");
        let swapped = files.info(&fc1).is_some_and(|i| i.shape == [h, inter] && h != inter);
        let mlp = if swapped { ("fc2", "fc1") } else { ("fc1", "fc2") };
        let mut blocks = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            let p = format!("encoder.layers.{l}.");
            blocks.push(Block {
                ln1: norm(&format!("{p}layer_norm1"))?,
                ln2: norm(&format!("{p}layer_norm2"))?,
                q: affine(&format!("{p}self_attn.q_proj"), h, h)?,
                k: affine(&format!("{p}self_attn.k_proj"), h, h)?,
                v: affine(&format!("{p}self_attn.v_proj"), h, h)?,
                o: affine(&format!("{p}self_attn.out_proj"), h, h)?,
                fc1: mlp_affine(&format!("{p}mlp.{}", mlp.0), inter, h)?,
                fc2: mlp_affine(&format!("{p}mlp.{}", mlp.1), h, inter)?,
            });
        }
        // The soft-token norm: Gemma's `1 + weight` (an mmproj file stores the sum).
        let gguf = files.metadata("format") == Some("gguf");
        let mut norm_w = getf(&format!("{mp}mm_soft_emb_norm.weight"), h)?;
        if !gguf {
            norm_w.iter_mut().for_each(|w| *w += 1.0);
        }
        // `mm_input_projection_weight` is `[vision, text]` (`x @ W`): its transpose, in float32.
        let stored = getf(&format!("{mp}mm_input_projection_weight"), h * text_hidden)?;
        let mut t = crate::quant::PageVec::<u8>::zeroed(h * text_hidden * 4);
        for (o, row) in t.as_chunks_mut::<4>().0.chunks_mut(h).enumerate() {
            for (i, v) in row.iter_mut().enumerate() {
                *v = stored[i * text_hidden + o].to_le_bytes();
            }
        }
        let proj = Lin::gguf(crate::ggml::GgufMatrix::new(crate::ggml::GgmlType::F32, t.into(), text_hidden, h)?);
        // The patch embedding `[hidden, 3, p, p]`; an MLX checkpoint (mlx-vlm) stores the
        // convolution channels last, `[hidden, p, p, 3]`.
        let pe = format!("{tp}embeddings.patch_embedding.weight");
        let mut patch = getf(&pe, h * d)?;
        let ps = cfg.patch_size;
        if files.info(&pe).is_some_and(|i| i.shape == [h, ps, ps, 3]) {
            let hwc = patch.clone();
            for (o, w) in patch.chunks_mut(d).zip(hwc.chunks(d)) {
                for (i, v) in w.iter().enumerate() {
                    let (yx, c) = (i / 3, i % 3);
                    o[c * ps * ps + yx] = *v;
                }
            }
        }
        Ok(Self {
            patch,
            patch_bias: getf(&format!("{tp}embeddings.patch_embedding.bias"), h)?,
            position: getf(&format!("{tp}embeddings.position_embedding.weight"), n * h)?,
            blocks,
            post_ln: norm("post_layernorm")?,
            norm: norm_w,
            proj,
            text_hidden,
            inter_p,
            gpu: std::sync::Mutex::new(None),
            cfg,
        })
    }

    /// Resizes an RGB image (`[h][w][3]` bytes) to the tower's square with Pillow's bilinear
    /// filter and normalizes it to -1 .. 1, in patches.
    pub fn preprocess(&self, rgb: &[u8], w: usize, h: usize) -> Result<Gemma3Image> {
        if w == 0 || h == 0 || rgb.len() != w * h * 3 {
            bail!("image: {} bytes for {w}x{h} pixels", rgb.len());
        }
        let (s, p) = (self.cfg.image_size, self.cfg.patch_size);
        let px = if (w, h) == (s, s) {
            rgb.to_vec()
        } else {
            crate::resample::resize_bilinear_rgb8(rgb, w, h, s, s)
        };
        let side = self.cfg.patches_per_side();
        let d = 3 * p * p;
        let mut patches = vec![0f32; side * side * d];
        // (The processor's float32 steps: times 1/255, then minus 0.5 over 0.5.)
        let rescale = (1.0f64 / 255.0) as f32;
        for_chunks(&mut patches, d, true, |i, o| {
            let (r, col) = (i / side, i % side);
            for ch in 0..3 {
                for y in 0..p {
                    for x in 0..p {
                        let v = px[((r * p + y) * s + col * p + x) * 3 + ch];
                        o[(ch * p + y) * p + x] = (v as f32 * rescale - 0.5) / 0.5;
                    }
                }
            }
        });
        Ok(Gemma3Image { patches })
    }

    /// The soft tokens of an image, `[mm_tokens_per_image, text hidden]`.
    pub fn encode(&self, img: &Gemma3Image) -> Vec<f32> {
        self.encode_many(&[img]).pop().unwrap()
    }

    /// The soft tokens of several images (`[mm_tokens_per_image, text hidden]` each), their
    /// patches through the tower together: on CUDA, whole tower passes
    /// ([`crate::gpu::unet::Session::vit`]) run every layer with the activations on the device,
    /// [`MAX_BATCH`] images a pass; else layer by layer, the linear layers over all the images'
    /// patches at once, the attention within each image. An image gets the values it gets
    /// alone.
    pub fn encode_many(&self, imgs: &[&Gemma3Image]) -> Vec<Vec<f32>> {
        let c = &self.cfg;
        let n = c.patches_per_side() * c.patches_per_side();
        let eps = c.layer_norm_eps as f32;
        let mut out = Vec::with_capacity(imgs.len());
        for group in imgs.chunks(MAX_BATCH) {
            let xs: Vec<Vec<f32>> = group.iter().map(|img| self.embed(img)).collect();
            let ys = match self.tower_device(&xs) {
                Some(ys) => ys,
                None => {
                    let _exact = crate::gpu::exact_scope(tower_exact());
                    self.tower_host(xs, n, &mut |_, _| {})
                }
            };
            out.extend(ys.iter().map(|y| self.project(y, eps)));
        }
        out
    }

    /// The layers and the last norm over each image's patch rows on the device, None when it
    /// has no whole tower passes or declines.
    fn tower_device(&self, xs: &[Vec<f32>]) -> Option<Vec<Vec<f32>>> {
        use crate::gpu::unet::{Attn, Lin, Norm, Vit, VitLayer};
        // (CUDA's sessions run them; Metal's run its UNets only, and its tower runs layer by
        // layer: no session is made there for nothing.)
        let be = crate::gpu::active().filter(|b| b.name().starts_with("cuda"))?;
        let mut sess = self.gpu.lock().unwrap_or_else(|e| e.into_inner());
        if sess.is_none() {
            *sess = Some(be.unet_session()?);
        }
        let c = &self.cfg;
        let (h, eps) = (c.hidden_size, c.layer_norm_eps as f32);
        fn lin<'s>(a: &'s Affine, n_out: usize, n_in: usize) -> Option<Lin<'s>> {
            Some(Lin {
                w: a.w.as_ref(),
                dev: a.w.device_weight(n_out, n_in)?,
                n_out,
                n_in,
                bias: Some(&a.b),
            })
        }
        fn norm(wb: &(Vec<f32>, Vec<f32>), eps: f32) -> Norm<'_> {
            Norm {
                gamma: &wb.0,
                beta: &wb.1,
                eps,
                groups: 0,
            }
        }
        let mut layers = Vec::with_capacity(self.blocks.len());
        for b in &self.blocks {
            layers.push(VitLayer {
                ln1: norm(&b.ln1, eps),
                attn: Attn {
                    q: lin(&b.q, h, h)?,
                    k: lin(&b.k, h, h)?,
                    v: lin(&b.v, h, h)?,
                    o: lin(&b.o, h, h)?,
                    heads: c.num_attention_heads,
                },
                ln2: norm(&b.ln2, eps),
                fc1: lin(&b.fc1, self.inter_p, h)?,
                fc2: lin(&b.fc2, h, self.inter_p)?,
            });
        }
        let m = Vit {
            dim: h,
            layers,
            final_norm: norm(&self.post_ln, eps),
        };
        let refs: Vec<&[f32]> = xs.iter().map(|x| &x[..]).collect();
        let mut out = vec![Vec::new(); xs.len()];
        sess.as_mut()?.vit(&m, &refs, &mut out).then_some(out)
    }

    /// An image's patch rows embedded, `[patches, hidden]`: the patch embedding (a convolution
    /// of stride `patch_size`, as a product over each patch's pixels) and the positions.
    fn embed(&self, img: &Gemma3Image) -> Vec<f32> {
        let c = &self.cfg;
        let (h, d) = (c.hidden_size, 3 * c.patch_size * c.patch_size);
        let n = c.patches_per_side() * c.patches_per_side();
        assert_eq!(img.patches.len(), n * d, "image of another size");
        let mut x = vec![0f32; n * h];
        for_chunks(&mut x, h, true, |i, row| {
            let px = &img.patches[i * d..(i + 1) * d];
            for ((o, w), b) in row.iter_mut().zip(self.patch.chunks(d)).zip(&self.patch_bias) {
                *o = dot(w, px) + b;
            }
            add_inplace(row, &self.position[i * h..(i + 1) * h]);
        });
        x
    }

    /// The hidden states of one image through the tower layer by layer (the path Metal and the
    /// CPU take): after the patch and position embeddings, after each layer, after the last
    /// norm, then the soft tokens. Tests and measurements (`gemma3_vision_check --layers`).
    #[doc(hidden)]
    pub fn trace(&self, img: &Gemma3Image) -> Vec<Vec<f32>> {
        let c = &self.cfg;
        let n = c.patches_per_side() * c.patches_per_side();
        let x = self.embed(img);
        let mut states = vec![x.clone()];
        let _exact = crate::gpu::exact_scope(tower_exact());
        let y = self.tower_host(vec![x], n, &mut |_, s| states.push(s.to_vec())).pop().unwrap();
        states.push(y.clone());
        states.push(self.project(&y, c.layer_norm_eps as f32));
        states
    }

    /// The layers and the last norm over each image's patch rows (`n` each) layer by layer,
    /// `seen` given each layer's index and output (all the images' rows).
    fn tower_host(&self, xs: Vec<Vec<f32>>, n: usize, seen: &mut dyn FnMut(usize, &[f32])) -> Vec<Vec<f32>> {
        let c = &self.cfg;
        let (h, nh, hd) = (c.hidden_size, c.num_attention_heads, c.head_dim());
        let eps = c.layer_norm_eps as f32;
        let nb = xs.len();
        let rows = nb * n;
        let mut x: Vec<f32> = xs.into_iter().flatten().collect();
        let inter = self.inter_p;
        let mut hn = vec![0f32; rows * h];
        let mut y = vec![0f32; rows * h];
        let (mut q, mut k, mut v) = (vec![0f32; rows * h], vec![0f32; rows * h], vec![0f32; rows * h]);
        let mut att = vec![0f32; rows * h];
        let mut a = vec![0f32; rows * inter];
        for (l, b) in self.blocks.iter().enumerate() {
            layer_norm_rows(&x, h, &b.ln1, eps, &mut hn);
            linear_multi(
                &mut [(&b.q.w, h, &mut q[..]), (&b.k.w, h, &mut k[..]), (&b.v.w, h, &mut v[..])],
                h,
                &hn,
                rows,
            );
            b.q.add_bias(&mut q);
            b.k.add_bias(&mut k);
            b.v.add_bias(&mut v);
            for i in 0..nb {
                let r = i * n * h..(i + 1) * n * h;
                let o = crate::sd::ops::attention(&q[r.clone()], &k[r.clone()], &v[r.clone()], n, n, nh, hd, false);
                att[r].copy_from_slice(&o);
            }
            linear(&b.o.w, h, h, &att, rows, &mut y);
            b.o.add_bias(&mut y);
            add_inplace(&mut x, &y);
            layer_norm_rows(&x, h, &b.ln2, eps, &mut hn);
            linear(&b.fc1.w, inter, h, &hn, rows, &mut a);
            b.fc1.add_bias(&mut a);
            for_chunks(&mut a, inter, true, |_, r| r.iter_mut().for_each(|v| *v = gelu_tanh(*v)));
            linear(&b.fc2.w, h, inter, &a, rows, &mut y);
            b.fc2.add_bias(&mut y);
            add_inplace(&mut x, &y);
            seen(l, &x);
        }
        layer_norm_rows(&x, h, &self.post_ln, eps, &mut y);
        y.chunks(n * h).map(<[f32]>::to_vec).collect()
    }

    /// The soft tokens of one image's tower output `y` (`[patches, hidden]`): squares of `k` x
    /// `k` patches averaged (`AvgPool2d`), Gemma's RMS norm, the projection.
    fn project(&self, y: &[f32], eps: f32) -> Vec<f32> {
        let c = &self.cfg;
        let h = c.hidden_size;
        let side = c.patches_per_side();
        let ts = c.tokens_per_side();
        let kk = side / ts;
        let nt = ts * ts;
        let mut pooled = vec![0f32; nt * h];
        for_chunks(&mut pooled, h, true, |t, o| {
            let (ty, tx) = (t / ts, t % ts);
            for dy in 0..kk {
                for dx in 0..kk {
                    add_inplace(o, &y[((ty * kk + dy) * side + tx * kk + dx) * h..][..h]);
                }
            }
            scale_inplace(o, 1.0 / (kk * kk) as f32);
            let ms = o.iter().map(|v| v * v).sum::<f32>() / h as f32;
            let inv = 1.0 / (ms + eps).sqrt();
            for (v, w) in o.iter_mut().zip(&self.norm) {
                *v = *v * inv * w;
            }
        });
        let mut out = vec![0f32; nt * self.text_hidden];
        linear(&self.proj, self.text_hidden, h, &pooled, nt, &mut out);
        out
    }
}

/// Whether the tower's products run in float32 where it runs layer by layer on a device
/// ([`crate::gpu::exact_here`]): by default on a Metal GPU without matrix units (M1 to M4),
/// whose half-precision operands put the soft tokens 0.15 from the CPU's (the 27 layers'
/// residual runs up to 3500 in the last; float32 ones: 3e-4) at no cost in time there
/// (docs/multimodal-input.md, "Gemma 3 images"). `OXINFER_GEMMA3_TOWER_EXACT=0` keeps the half
/// operands, `=1` asks for float32 ones anywhere.
fn tower_exact() -> bool {
    static SET: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    SET.get_or_init(|| std::env::var("OXINFER_GEMMA3_TOWER_EXACT").ok().map(|v| v.trim() != "0"))
        .unwrap_or_else(crate::gpu::metal_half_gemms_without_units)
}

/// Images a whole tower pass takes at most (the release's tower: about 0.4 GB of device
/// activations an image).
pub const MAX_BATCH: usize = 4;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mmproj_names() {
        let n = |s: &str| mmproj_name(s).unwrap();
        assert_eq!(
            n("v.blk.7.attn_out.bias"),
            "vision_tower.vision_model.encoder.layers.7.self_attn.out_proj.bias"
        );
        assert_eq!(
            n("v.blk.26.ffn_up.weight"),
            "vision_tower.vision_model.encoder.layers.26.mlp.fc1.weight"
        );
        assert_eq!(n("v.blk.0.ln2.bias"), "vision_tower.vision_model.encoder.layers.0.layer_norm2.bias");
        assert_eq!(n("mm.input_projection.weight"), "multi_modal_projector.mm_input_projection_weight");
        assert_eq!(n("mm.soft_emb_norm.weight"), "multi_modal_projector.mm_soft_emb_norm.weight");
        assert!(mmproj_name("v.class_embd").is_none());
    }

    /// The crops of transformers' `Gemma3ImageProcessor.pan_and_scan` (5.27.1, its defaults) for
    /// landscape, portrait and square images, and its refusals.
    #[test]
    fn pan_and_scan_crops_as_the_processor() {
        // (The documentation's bee, 5184 x 3456; its Pallas's cat, 960 x 686; a 1100-wide strip
        // of the bee: 3 crops cut from its 3456 rows.)
        assert_eq!(pan_and_scan_crops(5184, 3456), [(0, 0, 2592, 3456), (2592, 0, 2592, 3456)]);
        assert_eq!(pan_and_scan_crops(960, 686), [(0, 0, 480, 686), (480, 0, 480, 686)]);
        assert_eq!(
            pan_and_scan_crops(1100, 3456),
            [(0, 0, 1100, 1152), (0, 1152, 1100, 1152), (0, 2304, 1100, 1152)]
        );
        // The last crop cut at the edge (ceil(1000 / 3) = 334), at most 4 crops, the count
        // bounded by crops of 256 (1100 / 256: 4) and rounded half up (2.5: 3).
        assert_eq!(
            pan_and_scan_crops(1000, 300),
            [(0, 0, 334, 300), (334, 0, 334, 300), (668, 0, 332, 300)]
        );
        assert_eq!(pan_and_scan_crops(4000, 500).len(), 4);
        assert_eq!(pan_and_scan_crops(1100, 200).len(), 0);
        assert_eq!(pan_and_scan_crops(1250, 500).len(), 3);
        // Not elongated enough (below 1.2), crops narrower than 256, squares.
        assert!(pan_and_scan_crops(1190, 1000).is_empty());
        assert!(pan_and_scan_crops(1000, 1190).is_empty());
        assert!(pan_and_scan_crops(500, 300).is_empty());
        assert!(pan_and_scan_crops(200, 1000).is_empty());
        assert!(pan_and_scan_crops(896, 896).is_empty());
        assert!(pan_and_scan_crops(0, 0).is_empty());
    }

    /// An image with its crops in a user message: the text of transformers' processor
    /// (`replace_image_token`, each image as `full_image_sequence`) after the template.
    #[test]
    fn pan_and_scan_prompt_as_the_processor() {
        use crate::chat::ChatFormat;
        let c = Gemma3VisionConfig {
            hidden_size: 32,
            num_hidden_layers: 1,
            num_attention_heads: 2,
            intermediate_size: 64,
            patch_size: 2,
            image_size: 8,
            layer_norm_eps: 1e-6,
            mm_tokens_per_image: 4,
            image_token: IMAGE_TOKEN.into(),
            image_token_id: 262_144,
        };
        let full = format!("\n\n{}\n\n", c.placeholder());
        let text = format!("{}Describe this image.", c.placeholder_with_crops(2));
        let ours = crate::chat::Gemma3Chat.first_turn(None, false, &[], &text);
        // The template's `<start_of_image>Describe this image.`, the processor's expansion.
        let theirs = format!(
            "<bos><start_of_turn>user\nHere is the original image {full} and here are some crops to help you see better {full} {full}Describe this image.<end_of_turn>\n<start_of_turn>model\n"
        );
        assert_eq!(ours, theirs);
        // Two images, the second with crops: the first's blank lines, then the processor's words.
        let text = format!("{}{} what?", c.placeholder(), c.placeholder_with_crops(1));
        let theirs = format!(
            "<bos><start_of_turn>user\n{full}Here is the original image {full} and here are some crops to help you see better {full}what?<end_of_turn>\n<start_of_turn>model\n"
        );
        assert_eq!(crate::chat::Gemma3Chat.first_turn(None, false, &[], &text), theirs);
    }
}
