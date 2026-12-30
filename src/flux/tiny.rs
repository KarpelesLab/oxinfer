//! A tiny random FLUX.1 (or Chroma) transformer in diffusers' layout (uniform noise from a
//! fixed-seed generator: deterministic, meaningless) for the tests of the loaders without a
//! released one: [`write_transformer`] writes a `transformer/` folder, [`run_transformer`] loads
//! it on the CPU and runs one denoising call; [`write_pipeline`] writes a whole pipeline around
//! one (the tiny SD 3.5's T5, CLIP-L and VAE), [`run_pipeline`] generates and edits with it.

use super::rope::Rope;
use super::transformer::FluxTransformer;
use crate::model::Quant;
use anyhow::{Context, Result};
use serde_json::json;
use std::path::Path;

/// The tiny transformer: two heads of 16 (width 32), one double and one single block.
pub const HEADS: usize = 2;
pub const HEAD_DIM: usize = 16;
pub const IN: usize = 16;
pub const JOINT: usize = 24;
pub const POOLED: usize = 12;

/// Tensors being written: name, shape, values.
pub(crate) struct Tensors {
    pub list: Vec<(String, Vec<usize>, Vec<f32>)>,
    seed: u64,
}

impl Tensors {
    pub fn new(seed: u64) -> Self {
        Self { list: Vec::new(), seed }
    }

    /// `scale` times uniform noise in [-0.5, 0.5) plus `offset`.
    pub fn add(&mut self, name: &str, shape: &[usize], scale: f32, offset: f32) {
        let n: usize = shape.iter().product();
        let v = (0..n)
            .map(|_| {
                self.seed = self.seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                offset + scale * (((self.seed >> 40) as f32 / (1u64 << 24) as f32) - 0.5)
            })
            .collect();
        self.list.push((name.to_string(), shape.to_vec(), v));
    }

    /// A linear layer `{p}.weight` `[n_out, n_in]` and its bias.
    pub fn linear(&mut self, p: &str, n_out: usize, n_in: usize) {
        self.add(&format!("{p}.weight"), &[n_out, n_in], 2.0 / (n_in as f32).sqrt(), 0.0);
        self.add(&format!("{p}.bias"), &[n_out], 0.1, 0.0);
    }

    pub fn write(&self, path: &Path) -> Result<()> {
        crate::cellgemma::tiny::write_safetensors(path, &self.list)
    }
}

/// The blocks of a FLUX.1 transformer of width `d` and heads of `hd` (diffusers' names), shared
/// with the families built on them (Step1X-Edit). `modulated`: FLUX.1's per-block modulation
/// layers (Chroma has none).
pub(crate) fn blocks(t: &mut Tensors, d: usize, hd: usize, doubles: usize, singles: usize, modulated: bool) {
    for i in 0..doubles {
        let p = format!("transformer_blocks.{i}");
        if modulated {
            t.linear(&format!("{p}.norm1.linear"), 6 * d, d);
            t.linear(&format!("{p}.norm1_context.linear"), 6 * d, d);
        }
        for n in ["to_q", "to_k", "to_v", "add_q_proj", "add_k_proj", "add_v_proj", "to_add_out"] {
            t.linear(&format!("{p}.attn.{n}"), d, d);
        }
        t.linear(&format!("{p}.attn.to_out.0"), d, d);
        for n in ["norm_q", "norm_k", "norm_added_q", "norm_added_k"] {
            t.add(&format!("{p}.attn.{n}.weight"), &[hd], 0.2, 1.0);
        }
        for f in ["ff", "ff_context"] {
            t.linear(&format!("{p}.{f}.net.0.proj"), 4 * d, d);
            t.linear(&format!("{p}.{f}.net.2"), d, 4 * d);
        }
    }
    for i in 0..singles {
        let p = format!("single_transformer_blocks.{i}");
        if modulated {
            t.linear(&format!("{p}.norm.linear"), 3 * d, d);
        }
        for n in ["to_q", "to_k", "to_v"] {
            t.linear(&format!("{p}.attn.{n}"), d, d);
        }
        t.linear(&format!("{p}.proj_mlp"), 4 * d, d);
        t.add(&format!("{p}.attn.norm_q.weight"), &[hd], 0.2, 1.0);
        t.add(&format!("{p}.attn.norm_k.weight"), &[hd], 0.2, 1.0);
        t.linear(&format!("{p}.proj_out"), d, 5 * d);
    }
}

/// Writes the transformer folder `dir` (`config.json`, `diffusion_pytorch_model.safetensors`):
/// FLUX.1 with a guidance embedding, or (`chroma`) Chroma with its approximator.
pub fn write_transformer(dir: &Path, chroma: bool) -> Result<()> {
    write_transformer_sized(dir, chroma, IN, IN, JOINT, POOLED)
}

/// [`write_transformer`] with `in_ch` latent channels (packed: 4 per latent channel), a text
/// width of `joint` and a pooled embedding of `pooled`.
pub(super) fn write_transformer_sized(dir: &Path, chroma: bool, in_ch: usize, out_ch: usize, joint: usize, pooled: usize) -> Result<()> {
    let d = HEADS * HEAD_DIM;
    let mut cfg = json!({
        "_class_name": "FluxTransformer2DModel", "patch_size": 1, "in_channels": in_ch, "num_layers": 1,
        "num_single_layers": 1, "attention_head_dim": HEAD_DIM, "num_attention_heads": HEADS,
        "joint_attention_dim": joint, "pooled_projection_dim": pooled, "guidance_embeds": true,
        "axes_dims_rope": [4, 6, 6],
    });
    let mut t = Tensors::new(0xf1);
    t.linear("x_embedder", d, in_ch);
    t.linear("context_embedder", d, joint);
    if in_ch != out_ch {
        cfg["out_channels"] = json!(out_ch);
    }
    t.linear("proj_out", out_ch, d);
    if chroma {
        let (ch, hid) = (16, 24);
        cfg["_class_name"] = json!("ChromaTransformer2DModel");
        cfg["guidance_embeds"] = json!(false);
        cfg["approximator_num_channels"] = json!(ch);
        cfg["approximator_hidden_dim"] = json!(hid);
        cfg["approximator_layers"] = json!(2);
        t.linear("distilled_guidance_layer.in_proj", hid, ch);
        t.linear("distilled_guidance_layer.out_proj", d, hid);
        for i in 0..2 {
            t.add(&format!("distilled_guidance_layer.norms.{i}.weight"), &[hid], 0.2, 1.0);
            t.linear(&format!("distilled_guidance_layer.layers.{i}.linear_1"), hid, hid);
            t.linear(&format!("distilled_guidance_layer.layers.{i}.linear_2"), hid, hid);
        }
    } else {
        for e in ["timestep_embedder", "guidance_embedder"] {
            t.linear(&format!("time_text_embed.{e}.linear_1"), d, 256);
            t.linear(&format!("time_text_embed.{e}.linear_2"), d, d);
        }
        t.linear("time_text_embed.text_embedder.linear_1", d, pooled);
        t.linear("time_text_embed.text_embedder.linear_2", d, d);
        t.linear("norm_out.linear", 2 * d, d);
    }
    blocks(&mut t, d, HEAD_DIM, 1, 1, !chroma);
    std::fs::create_dir_all(dir)?;
    std::fs::write(dir.join("config.json"), serde_json::to_vec(&cfg)?)?;
    t.write(&dir.join("diffusion_pytorch_model.safetensors"))
}

/// Loads the transformer folder `dir` on the CPU and runs one denoising call: three text
/// tokens and a 2 x 3 latent.
pub fn run_transformer(dir: &Path) -> Result<()> {
    let m = FluxTransformer::load(dir, Quant::Bf16)?;
    let c = &m.cfg;
    let (n_txt, h, w) = (3, 2, 3);
    let rope = Rope::new(&Rope::flux_ids(n_txt, h, w, &[]), &c.axes, c.theta);
    let img: Vec<f32> = (0..h * w * c.in_channels).map(|i| (i % 7) as f32 * 0.1).collect();
    let txt: Vec<f32> = (0..n_txt * c.joint_dim).map(|i| (i % 5) as f32 * 0.1).collect();
    crate::gpu::on_cpu(|| {
        if m.is_chroma() {
            m.forward_mods(&img, h * w, &txt, n_txt, &m.chroma_mods(500.0), None, &rope);
        } else {
            let pooled = vec![0.1f32; c.pooled_dim];
            m.forward(&img, h * w, &txt, n_txt, &pooled, 500.0, Some(3.5), &rope);
        }
    });
    Ok(())
}

/// Writes a whole tiny FLUX.1 (or, `chroma`, Chroma) diffusers pipeline folder: the transformer
/// sized for the tiny SD 3.5's T5 and 16-channel VAE, CLIP-L with its tokenizer (FLUX.1 only)
/// and the flow-matching scheduler.
pub fn write_pipeline(dir: &Path, chroma: bool) -> Result<()> {
    use crate::sd3::tiny as s3;
    std::fs::create_dir_all(dir)?;
    let (class, t5_dir, t5_tok) = if chroma {
        ("ChromaPipeline", "text_encoder", "tokenizer")
    } else {
        ("FluxPipeline", "text_encoder_2", "tokenizer_2")
    };
    let mut index = json!({
        "_class_name": class, "_diffusers_version": "0.31.0",
        "scheduler": ["diffusers", "FlowMatchEulerDiscreteScheduler"],
        "transformer": ["diffusers", if chroma { "ChromaTransformer2DModel" } else { "FluxTransformer2DModel" }],
        "vae": ["diffusers", "AutoencoderKL"],
    });
    index[t5_dir] = json!(["transformers", "T5EncoderModel"]);
    index[t5_tok] = json!(["transformers", "T5TokenizerFast"]);
    if !chroma {
        index["text_encoder"] = json!(["transformers", "CLIPTextModel"]);
        index["tokenizer"] = json!(["transformers", "CLIPTokenizer"]);
        s3::clip_tokenizer(&dir.join("tokenizer"), "<|endoftext|>")?;
        s3::clip_encoder(&dir.join("text_encoder"), s3::CLIP_L, "quick_gelu", 0xf1c1)?;
    }
    s3::write_json(&dir.join("model_index.json"), &index)?;
    s3::t5(&dir.join(t5_dir), &dir.join(t5_tok), 0xf175)?;
    s3::vae(&dir.join("vae"), 0xf1fa)?;
    write_transformer_sized(
        &dir.join("transformer"),
        chroma,
        4 * s3::LATENT,
        4 * s3::LATENT,
        s3::JOINT,
        s3::CLIP_L,
    )?;
    std::fs::create_dir_all(dir.join("scheduler"))?;
    s3::write_json(
        &dir.join("scheduler/scheduler_config.json"),
        &json!({
            "_class_name": "FlowMatchEulerDiscreteScheduler", "num_train_timesteps": 1000, "shift": 3.0,
            "use_dynamic_shifting": true, "base_shift": 0.5, "max_shift": 1.15,
            "base_image_seq_len": 256, "max_image_seq_len": 4096,
        }),
    )
}

/// Loads the pipeline folder `dir` on the CPU, generates a 64 x 48 image in two steps and, for
/// FLUX.1, edits it (image to image, the VAE's encoder).
pub fn run_pipeline(dir: &Path) -> Result<()> {
    let mut lo = super::LoadOptions::default();
    (lo.device, lo.vae_encoder) = (crate::platform::DevicePref::Cpu, true);
    crate::gpu::on_cpu(|| {
        let p = super::Pipeline::load(dir.to_str().context("path")?, &lo)?;
        let mut o = super::Options::default();
        (o.steps, o.width, o.height, o.max_sequence_length) = (Some(2), Some(64), Some(48), Some(16));
        let (img, _) = p.generate("a cat", &o, &mut |_, _| true)?;
        // (Chroma only generates here.)
        if p.is_chroma() {
            return Ok(());
        }
        o.strength = Some(0.6);
        o.steps = Some(4);
        p.edit(&img.into_rgb(), "a dog", &o, &mut |_, _| true)?;
        Ok(())
    })
}
