//! The FLUX.2 transformer (diffusers `Flux2Transformer2DModel`; Black Forest Labs' `Flux2`).
//!
//! A FLUX.1-shaped rectified-flow transformer with these differences:
//!
//! - one set of modulation layers for all blocks (`double_stream_modulation_img`,
//!   `double_stream_modulation_txt`, `single_stream_modulation`: SiLU of the timestep embedding
//!   through one matrix each), not one per block;
//! - no biases anywhere, SwiGLU feed-forwards (`silu(gate) * value`, three times the hidden
//!   size wide), and single blocks whose q / k / v and MLP input are one matrix;
//! - no pooled-text vector: the conditioning vector is the timestep embedding, plus a guidance
//!   embedding in the guidance-distilled FLUX.2 \[dev\] (not in the Klein models);
//! - four rotary axes of equal width (`[t, y, x, l]`, 32 each of a 128-wide head) at theta 2000.
//!
//! The blocks are [`crate::flux::transformer`]'s ([`DoubleBlock::load_flux2`],
//! [`SingleBlock::load_flux2`]) run with the shared modulations
//! ([`DoubleBlock::forward_mods`]); weights load through [`Loader`] from a diffusers
//! `transformer/` folder, a single safetensors file (diffusers names, or BFL names as
//! `flux-2-klein-4b.safetensors`, with or without ComfyUI's `model.diffusion_model.` prefix) or a
//! GGUF file in BFL layout.

use crate::flux::rope::Rope;
use crate::flux::transformer::{DoubleBlock, Layout, SingleBlock, dit_lin, forward_vecs, ln_mod, silu, timestep_proj};
use crate::flux::weights::{Dense, Loader};
use crate::model::Quant;
use crate::safetensors::ModelFiles;
use anyhow::{Context, Result, bail};
use std::path::Path;

/// `transformer/config.json` (diffusers defaults for missing keys: FLUX.2 \[dev\]'s).
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct Config {
    /// Channels of a latent token (the VAE's 32 in 2 x 2 patches: 128).
    pub in_channels: usize,
    pub out_channels: usize,
    pub num_layers: usize,
    pub num_single_layers: usize,
    pub heads: usize,
    pub head_dim: usize,
    /// Width of a text token: three hidden layers of the text encoder side by side.
    pub joint_dim: usize,
    /// Sinusoidal features of the timestep (and guidance) embedders.
    pub time_channels: usize,
    pub axes: Vec<usize>,
    pub theta: f64,
    /// The guidance embedder (FLUX.2 \[dev\]; the Klein models have none).
    pub guidance_embeds: bool,
}

impl Config {
    pub fn hidden(&self) -> usize {
        self.heads * self.head_dim
    }

    pub fn from_json(c: &serde_json::Value) -> Result<Self> {
        let u = |k: &str, d: usize| c[k].as_u64().map_or(d, |v| v as usize);
        if u("patch_size", 1) != 1 {
            bail!("FLUX.2 transformer: patch_size {} is not supported", u("patch_size", 1));
        }
        let in_channels = u("in_channels", 128);
        let head_dim = u("attention_head_dim", 128);
        let axes: Vec<usize> = match c["axes_dims_rope"].as_array() {
            Some(a) => a.iter().filter_map(|v| v.as_u64().map(|x| x as usize)).collect(),
            None => vec![32; 4],
        };
        if axes.iter().sum::<usize>() != head_dim || axes.iter().any(|a| a % 2 != 0) {
            bail!("FLUX.2 transformer: rotary axes {axes:?} do not fill a head of {head_dim}");
        }
        Ok(Self {
            in_channels,
            out_channels: u("out_channels", in_channels),
            num_layers: u("num_layers", 8),
            num_single_layers: u("num_single_layers", 48),
            heads: u("num_attention_heads", 48),
            head_dim,
            joint_dim: u("joint_attention_dim", 15360),
            time_channels: u("timestep_guidance_channels", 256),
            axes,
            theta: c["rope_theta"].as_f64().unwrap_or(2000.0),
            guidance_embeds: c["guidance_embeds"].as_bool().unwrap_or(true),
        })
    }
}

/// The prefix of the transformer's tensors in ComfyUI checkpoints.
const COMFY_PREFIX: &str = "model.diffusion_model.";

/// The tensor only a FLUX.2 transformer has, in BFL's and in diffusers' names.
const PROBES: [&str; 2] = [
    "double_stream_modulation_img.lin.weight",
    "double_stream_modulation_img.linear.weight",
];

/// True for a single file holding a FLUX.2 transformer: safetensors (either naming, with or
/// without ComfyUI's prefix) or GGUF.
pub fn is_flux2_file(path: &Path) -> bool {
    if !path.is_file() {
        return false;
    }
    if crate::gguf::is_gguf(path) {
        return crate::gguf::header(path).is_ok_and(|h| {
            h.tensors
                .iter()
                .any(|t| PROBES.iter().any(|p| t.name == *p || t.name.strip_prefix(COMFY_PREFIX) == Some(p)))
        });
    }
    path.extension().is_some_and(|e| e == "safetensors")
        && crate::safetensors::SafeTensors::open(path, false).is_ok_and(|st| {
            PROBES
                .iter()
                .any(|p| st.info(p).is_some() || st.info(&format!("{COMFY_PREFIX}{p}")).is_some())
        })
}

/// Optional `OXINFER_FLUX2_LAYERS=D,S`: run only the first D double and S single blocks (for
/// reference checks against a truncated model).
fn layer_limit() -> Option<(usize, usize)> {
    let v = std::env::var("OXINFER_FLUX2_LAYERS").ok()?;
    let (a, b) = v.split_once(',')?;
    Some((a.trim().parse().ok()?, b.trim().parse().ok()?))
}

pub struct Flux2Transformer {
    pub cfg: Config,
    pub layout: Layout,
    x_emb: Dense<'static>,
    ctx_emb: Dense<'static>,
    time: [Dense<'static>; 2],
    guide: Option<[Dense<'static>; 2]>,
    /// The modulation layers every block shares: image and text streams of the double blocks
    /// (`6 d` each), the single blocks (`3 d`).
    mod_img: Dense<'static>,
    mod_txt: Dense<'static>,
    mod_single: Dense<'static>,
    /// The output modulation: (scale, shift) halves.
    norm_out: [Dense<'static>; 2],
    proj_out: Dense<'static>,
    pub doubles: Vec<DoubleBlock<'static>>,
    pub singles: Vec<SingleBlock<'static>>,
    /// Bytes of weights held (borrowed from the mapped checkpoint or quantized copies).
    pub weight_bytes: usize,
    /// Whole passes on the device (FLUX.1's plan, `crate::gpu::dit::FluxSession`) where it has
    /// one; `OXINFER_FLUX_DEVICE_PASS=0` turns them off.
    device_passes: std::sync::atomic::AtomicBool,
    gpu: std::sync::Mutex<Option<Box<dyn crate::gpu::dit::FluxSession>>>,
    // Declared last: dropped after every layer borrowing it.
    _files: Box<ModelFiles>,
}

impl Flux2Transformer {
    /// Loads a diffusers `transformer/` folder, a single safetensors file or a GGUF file (see
    /// the module docs). Float weights are quantized to `quant` (bf16 keeps them as stored,
    /// borrowed from the mapping); GGUF weights run in their own format whatever `quant` says.
    pub fn load(path: &Path, quant: Quant) -> Result<Self> {
        Self::from_files(Self::open(path)?, &path.join("config.json"), quant).with_context(|| format!("{}", path.display()))
    }

    fn open(path: &Path) -> Result<ModelFiles> {
        let in_memory = cfg!(target_arch = "wasm32");
        if crate::gguf::is_gguf(path) || !path.is_file() {
            return ModelFiles::open(path, in_memory);
        }
        let mut f = ModelFiles::open_file(path, in_memory)?;
        if f.names().any(|n| n.starts_with(COMFY_PREFIX)) {
            // A checkpoint that bundles other models: only the transformer's tensors.
            f.rename(|n| Some(n.strip_prefix(COMFY_PREFIX).map_or_else(|| format!("other.{n}"), str::to_string)));
        }
        Ok(f)
    }

    /// The transformer of opened `files`, with the configuration of `config` (a `config.json`)
    /// when it exists, else the one the tensors' shapes imply.
    pub fn from_files(files: ModelFiles, config: &Path, quant: Quant) -> Result<Self> {
        let layout = if files.has("img_in.weight") {
            Layout::Bfl
        } else {
            Layout::Diffusers
        };
        let probe = if layout == Layout::Bfl {
            "img_in.weight"
        } else {
            "x_embedder.weight"
        };
        match files.info(probe) {
            None => bail!("not a FLUX.2 transformer (no {probe})"),
            Some(i) if !matches!(i.dtype.as_str(), "BF16" | "F16" | "F32") && files.ggml(probe).is_none() => bail!(
                "weights stored as {} are not supported (fp8 / nvfp4 single files: use the bf16 file or a GGUF quant)",
                i.dtype
            ),
            Some(_) => {}
        }
        let files = Box::new(files);
        // SAFETY: the box's heap block does not move, and every layer borrowing it is dropped
        // before `_files` (field order).
        let fs: &'static ModelFiles = unsafe { &*(files.as_ref() as *const ModelFiles) };
        let ld = Loader { files: fs, quant };
        let mut cfg = if crate::fsx::exists(config) {
            Config::from_json(&crate::config::read_config(config)?)?
        } else {
            Self::infer_config(&ld, layout)?
        };
        if let Some((d, s)) = layer_limit() {
            cfg.num_layers = cfg.num_layers.min(d);
            cfg.num_single_layers = cfg.num_single_layers.min(s);
        }
        let d = cfg.hidden();
        let bfl = layout == Layout::Bfl;
        let top = |dn: &str, bn: &str, quantize: bool| ld.dense(if bfl { bn } else { dn }, quantize);
        let x_emb = top("x_embedder", "img_in", false)?;
        let ctx_emb = top("context_embedder", "txt_in", false)?;
        if (x_emb.n_out, x_emb.n_in, ctx_emb.n_in) != (d, cfg.in_channels, cfg.joint_dim) {
            bail!(
                "the embedders ({} from {}, text from {}) do not match the configuration ({d} from {}, text from {})",
                x_emb.n_out,
                x_emb.n_in,
                ctx_emb.n_in,
                cfg.in_channels,
                cfg.joint_dim
            );
        }
        let time = [
            top("time_guidance_embed.timestep_embedder.linear_1", "time_in.in_layer", false)?,
            top("time_guidance_embed.timestep_embedder.linear_2", "time_in.out_layer", false)?,
        ];
        // (The sinusoidal embedding is the first layer's input.)
        if time[0].n_in != cfg.time_channels || cfg.time_channels % 2 != 0 {
            bail!(
                "timestep_guidance_channels {} is not the timestep embedder's input ({})",
                cfg.time_channels,
                time[0].n_in
            );
        }
        let guide = if cfg.guidance_embeds {
            Some([
                top("time_guidance_embed.guidance_embedder.linear_1", "guidance_in.in_layer", false)?,
                top("time_guidance_embed.guidance_embedder.linear_2", "guidance_in.out_layer", false)?,
            ])
        } else {
            None
        };
        // One input row each: kept at the stored precision.
        let mod_img = top("double_stream_modulation_img.linear", "double_stream_modulation_img.lin", false)?;
        let mod_txt = top("double_stream_modulation_txt.linear", "double_stream_modulation_txt.lin", false)?;
        let mod_single = top("single_stream_modulation.linear", "single_stream_modulation.lin", false)?;
        let norm_out = {
            let name = if bfl { "final_layer.adaLN_modulation.1" } else { "norm_out.linear" };
            let mut v = ld.split(name, &[d, d], false)?;
            let (b, a) = (v.pop().unwrap(), v.pop().unwrap());
            // diffusers stores (scale, shift); BFL (shift, scale).
            if bfl { [b, a] } else { [a, b] }
        };
        let proj_out = top("proj_out", "final_layer.linear", false)?;
        // The layers around the blocks at the transformer's width `d` (the passes chunk the
        // modulations by it).
        let fits = |l: &Dense, o: usize, i: usize| (l.n_out, l.n_in) == (o, i);
        let t = time[0].n_out;
        if ctx_emb.n_out != d
            || !fits(&time[1], d, t)
            || guide
                .as_ref()
                .is_some_and(|g| !fits(&g[0], t, cfg.time_channels) || !fits(&g[1], d, t))
            || !fits(&mod_img, 6 * d, d)
            || !fits(&mod_txt, 6 * d, d)
            || !fits(&mod_single, 3 * d, d)
            || !fits(&proj_out, cfg.out_channels, d)
        {
            bail!("the embedders, modulations or output layer do not fit the width {d}");
        }
        let (heads, hd) = (cfg.heads, cfg.head_dim);
        let doubles = (0..cfg.num_layers)
            .map(|i| DoubleBlock::load_flux2(&ld, layout, i, heads, hd))
            .collect::<Result<Vec<_>>>()?;
        let singles = (0..cfg.num_single_layers)
            .map(|i| SingleBlock::load_flux2(&ld, layout, i, heads, hd))
            .collect::<Result<Vec<_>>>()?;
        // (Each block's weights at the shapes the passes read them as.)
        for (i, b) in doubles.iter().enumerate() {
            b.check(&format!("double block {i}"))?;
        }
        for (i, b) in singles.iter().enumerate() {
            b.check(&format!("single block {i}"))?;
        }
        let weight_bytes = [&x_emb, &ctx_emb, &proj_out, &mod_img, &mod_txt, &mod_single]
            .into_iter()
            .chain(&time)
            .chain(&norm_out)
            .chain(guide.iter().flatten())
            .map(|l| l.bytes())
            .sum::<usize>()
            + doubles.iter().map(|b| b.bytes()).sum::<usize>()
            + singles.iter().map(|b| b.bytes()).sum::<usize>();
        Ok(Self {
            cfg,
            layout,
            x_emb,
            ctx_emb,
            time,
            guide,
            mod_img,
            mod_txt,
            mod_single,
            norm_out,
            proj_out,
            doubles,
            singles,
            weight_bytes,
            device_passes: std::sync::atomic::AtomicBool::new(crate::flux::transformer::device_passes_default()),
            gpu: std::sync::Mutex::new(None),
            _files: files,
        })
    }

    /// The configuration of a checkpoint without `config.json` (single files, GGUF).
    fn infer_config(ld: &Loader, layout: Layout) -> Result<Config> {
        let bfl = layout == Layout::Bfl;
        let n = |dn: &'static str, bn: &'static str| if bfl { bn } else { dn };
        let count = |p: &str, probe: &str| (0..).take_while(|i| ld.has(&format!("{p}.{i}.{probe}"))).count();
        let (num_layers, num_single_layers) = if bfl {
            (
                count("double_blocks", "img_attn.proj.weight"),
                count("single_blocks", "linear2.weight"),
            )
        } else {
            (
                count("transformer_blocks", "attn.to_out.0.weight"),
                count("single_transformer_blocks", "attn.to_out.weight"),
            )
        };
        let (d, in_channels) = ld
            .shape2(&format!("{}.weight", n("x_embedder", "img_in")))
            .context("not a FLUX.2 transformer")?;
        let (_, joint_dim) = ld.shape2(&format!("{}.weight", n("context_embedder", "txt_in")))?;
        let (_, time_channels) = ld.shape2(&format!(
            "{}.weight",
            n("time_guidance_embed.timestep_embedder.linear_1", "time_in.in_layer")
        ))?;
        // The QK norm scales are one head wide.
        let qn = n(
            "transformer_blocks.0.attn.norm_q.weight",
            "double_blocks.0.img_attn.norm.query_norm.scale",
        );
        let head_dim = ld
            .files
            .info(qn)
            .and_then(|i| i.shape.first().copied())
            .filter(|&h| h > 0)
            .unwrap_or(128);
        if !d.is_multiple_of(head_dim) || !head_dim.is_multiple_of(8) || num_layers + num_single_layers == 0 {
            bail!("unexpected FLUX.2 transformer shape (hidden {d}, heads of {head_dim}, {num_layers} + {num_single_layers} blocks)");
        }
        let pn = n("proj_out.weight", "final_layer.linear.weight");
        Ok(Config {
            in_channels,
            out_channels: ld.shape2(pn).map_or(in_channels, |s| s.0),
            num_layers,
            num_single_layers,
            heads: d / head_dim,
            head_dim,
            joint_dim,
            time_channels,
            axes: vec![head_dim / 4; 4],
            theta: 2000.0,
            guidance_embeds: ld.has(&format!(
                "{}.weight",
                n("time_guidance_embed.guidance_embedder.linear_1", "guidance_in.in_layer")
            )),
        })
    }

    /// The text tokens (`[n, joint_dim]`: the text encoder's stacked hidden states) in the
    /// transformer's width (`context_embedder`): the same at every step.
    pub fn embed_text(&self, text: &[f32]) -> Result<Vec<f32>> {
        let j = self.cfg.joint_dim;
        if text.is_empty() || !text.len().is_multiple_of(j) {
            bail!("text conditioning of {} values is not rows of {j}", text.len());
        }
        Ok(self.ctx_emb.forward(text, text.len() / j))
    }

    /// The rotary tables of a call: `n_txt` text tokens at `[0, 0, 0, i]`, then the image tokens
    /// of `grids` in order, grid `(t, h, w)` at `[t, y, x, 0]` (the output's latent grid at
    /// `t = 0`, reference image `k` at `t = 10 (k + 1)`).
    pub fn rope(&self, n_txt: usize, grids: &[(usize, usize, usize)]) -> Rope {
        Rope::new(&token_ids(n_txt, grids), &self.cfg.axes, self.cfg.theta)
    }

    /// The conditioning vector: the embedding of `t` (the timestep, `1000 sigma`) plus, in a
    /// model with a guidance embedder, that of `1000 guidance`.
    pub fn temb(&self, t: f32, guidance: Option<f32>) -> Vec<f32> {
        let emb = |l: &[Dense<'static>; 2], v: f32| {
            let mut h = l[0].forward_vec(&timestep_proj(v, self.cfg.time_channels));
            h.iter_mut().for_each(|x| *x = silu(*x));
            l[1].forward_vec(&h)
        };
        let mut e = emb(&self.time, t);
        if let (Some(g), Some(l)) = (guidance, &self.guide) {
            for (a, b) in e.iter_mut().zip(emb(l, g * 1000.0)) {
                *a += b;
            }
        }
        e
    }

    /// One denoising call. `img` is `[n_img, in_channels]` (the noisy latent's tokens, then any
    /// reference tokens), `txt` `[n_txt, hidden]` ([`Self::embed_text`]), `rope` covers the
    /// `n_txt + n_img` tokens in that order ([`Self::rope`]), `t` is the timestep
    /// (`1000 sigma`). Returns `[n_img, out_channels]`: the velocity of every image token
    /// (the caller keeps the output's).
    #[allow(clippy::too_many_arguments)]
    pub fn forward(&self, img: &[f32], n_img: usize, txt: &[f32], n_txt: usize, t: f32, guidance: Option<f32>, rope: &Rope) -> Vec<f32> {
        let d = self.cfg.hidden();
        let nt = n_txt + n_img;
        assert_eq!(img.len(), n_img * self.cfg.in_channels, "image tokens");
        assert_eq!(txt.len(), n_txt * d, "text tokens");
        assert_eq!(rope.rows, nt, "rope table rows");
        let st: Vec<f32> = self.temb(t, guidance).iter().map(|&v| silu(v)).collect();
        if let Some(v) = self.forward_device(img, n_img, txt, n_txt, &st, rope) {
            return v;
        }
        let (mi, mt, ms) = (
            self.mod_img.forward_vec(&st),
            self.mod_txt.forward_vec(&st),
            self.mod_single.forward_vec(&st),
        );
        let mut hi = self.x_emb.forward(img, n_img);
        let mut ht = txt.to_vec();
        for b in &self.doubles {
            b.forward_mods(&mut hi, n_img, &mut ht, n_txt, &mi, &mt, None, rope);
        }
        // Single-stream blocks over the joint sequence [text; image].
        let mut h = ht;
        h.extend_from_slice(&hi);
        drop(hi);
        for b in &self.singles {
            b.forward_mods(&mut h, nt, &ms, None, rope);
        }
        let x = ln_mod(
            &h[n_txt * d..],
            n_img,
            &self.norm_out[0].forward_vec(&st),
            &self.norm_out[1].forward_vec(&st),
        );
        self.proj_out.forward(&x, n_img)
    }
}

impl Flux2Transformer {
    /// Whole transformer passes on the device where it has a plan for them (CUDA: FLUX.1's,
    /// with SwiGLU MLPs); on by default (`OXINFER_FLUX_DEVICE_PASS=0` turns them off). Off, each
    /// matmul and attention is offered to the device on its own and the rest runs on the CPU.
    pub fn set_device_passes(&self, on: bool) {
        self.device_passes.store(on, std::sync::atomic::Ordering::Relaxed);
        if !on {
            self.release_device();
        }
    }

    /// Drops the device session's buffers (made again on the next device pass).
    pub fn release_device(&self) {
        *self.gpu.lock().unwrap_or_else(|e| e.into_inner()) = None;
    }

    /// [`Self::forward`] as one device pass (`st`: SiLU of the conditioning vector); None when
    /// the device has no plan for it or declines this call (a layer without a device copy, an
    /// activation out of the plan's range).
    fn forward_device(&self, img: &[f32], n_img: usize, txt: &[f32], n_txt: usize, st: &[f32], rope: &Rope) -> Option<Vec<f32>> {
        use crate::gpu::dit::{FluxInput, FluxModel};
        if !self.device_passes.load(std::sync::atomic::Ordering::Relaxed) {
            return None;
        }
        let be = crate::gpu::active()?;
        let c = &self.cfg;
        let d = c.hidden();
        if c.head_dim != 128 || rope.dim != 128 {
            return None;
        }
        let _t = crate::prof::start(crate::prof::Cat::Matmul);
        let doubles = self.doubles.iter().map(|b| b.device_block()).collect::<Option<Vec<_>>>();
        let singles = self.singles.iter().map(|b| b.device_block()).collect::<Option<Vec<_>>>();
        let (Some(doubles), Some(singles), Some(x_emb), Some(proj_out)) = (doubles, singles, dit_lin(&self.x_emb), dit_lin(&self.proj_out))
        else {
            device_note(be.name());
            return None;
        };
        let model = FluxModel {
            dim: d,
            heads: c.heads,
            head_dim: c.head_dim,
            x_emb,
            // The text comes in embedded (`embed_text`).
            ctx_emb: None,
            doubles,
            singles,
            proj_out,
            half_attention: !crate::gpu::exact_attention(),
            split_attention: false,
            inputs: None,
            swiglu: true,
        };
        let mut sess = self.gpu.lock().unwrap_or_else(|e| e.into_inner());
        if sess.is_none() {
            *sess = Some(be.flux_session()?);
        }
        let _tp = crate::sd::ops::timing::start(crate::sd::ops::timing::PASS);
        // The modulations of this timestep in the plan's layout: every double block the shared
        // image and text sets, every single block the shared single set, then the head's
        // (scale, shift).
        let ys = forward_vecs(
            be,
            &[&self.mod_img, &self.mod_txt, &self.mod_single, &self.norm_out[0], &self.norm_out[1]],
            st,
        );
        let mut mods = Vec::with_capacity((12 * self.doubles.len() + 3 * self.singles.len() + 2) * d);
        for _ in &self.doubles {
            mods.extend_from_slice(&ys[0]);
            mods.extend_from_slice(&ys[1]);
        }
        for _ in &self.singles {
            mods.extend_from_slice(&ys[2]);
        }
        mods.extend_from_slice(&ys[3]);
        mods.extend_from_slice(&ys[4]);
        // One angle per rotary pair.
        let half = |t: &[f32]| t.iter().step_by(2).copied().collect::<Vec<f32>>();
        let (cos, sin) = (half(&rope.cos), half(&rope.sin));
        let inp = FluxInput {
            img,
            n_img,
            txt,
            n_txt,
            cos: &cos,
            sin: &sin,
            mods: &mods,
            img_split: n_img,
            mods2: &[],
            n_out: n_img,
            mask: None,
        };
        let mut out = Vec::new();
        sess.as_mut()?.forward(&model, &inp, &mut out).then_some(out)
    }
}

/// Says once why a device with whole-pass plans runs this transformer operation by operation.
fn device_note(device: &str) {
    static SAID: std::sync::Once = std::sync::Once::new();
    SAID.call_once(|| {
        eprintln!(
            "[flux2: no whole passes on {device}: a layer has no device copy (device memory short, or a weight format without device kernels); running operation by operation]"
        )
    });
}

/// The `[t, y, x, l]` position of every token of a call (see [`Flux2Transformer::rope`]).
pub fn token_ids(n_txt: usize, grids: &[(usize, usize, usize)]) -> Vec<f32> {
    let mut ids = Vec::with_capacity((n_txt + grids.iter().map(|g| g.1 * g.2).sum::<usize>()) * 4);
    for i in 0..n_txt {
        ids.extend_from_slice(&[0.0, 0.0, 0.0, i as f32]);
    }
    for &(t, h, w) in grids {
        for y in 0..h {
            for x in 0..w {
                ids.extend_from_slice(&[t as f32, y as f32, x as f32, 0.0]);
            }
        }
    }
    ids
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn config_defaults_and_klein() {
        let dev = Config::from_json(&serde_json::json!({})).unwrap();
        assert_eq!(
            (dev.num_layers, dev.num_single_layers, dev.hidden(), dev.joint_dim),
            (8, 48, 6144, 15360)
        );
        assert!(dev.guidance_embeds);
        let klein = Config::from_json(&serde_json::json!({
            "attention_head_dim": 128, "axes_dims_rope": [32, 32, 32, 32], "guidance_embeds": false, "in_channels": 128,
            "joint_attention_dim": 7680, "num_attention_heads": 24, "num_layers": 5, "num_single_layers": 20,
            "out_channels": null, "patch_size": 1, "rope_theta": 2000, "timestep_guidance_channels": 256
        }))
        .unwrap();
        assert_eq!(
            (klein.num_layers, klein.num_single_layers, klein.hidden(), klein.out_channels),
            (5, 20, 3072, 128)
        );
        assert!(!klein.guidance_embeds);
        assert!(Config::from_json(&serde_json::json!({"axes_dims_rope": [16, 56, 56]})).is_ok());
        assert!(Config::from_json(&serde_json::json!({"axes_dims_rope": [32, 32]})).is_err());
    }

    #[test]
    fn ids_of_text_output_and_references() {
        let ids = token_ids(2, &[(0, 1, 2), (10, 2, 1), (20, 1, 1)]);
        #[rustfmt::skip]
        let want = [
            0., 0., 0., 0.,   0., 0., 0., 1.,
            0., 0., 0., 0.,   0., 0., 1., 0.,
            10., 0., 0., 0.,  10., 1., 0., 0.,
            20., 0., 0., 0.,
        ];
        assert_eq!(ids, want);
    }
}
