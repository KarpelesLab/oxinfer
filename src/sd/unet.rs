//! The Stable Diffusion 1.x / 2.x denoiser (diffusers `UNet2DConditionModel`): ResNet blocks with
//! timestep conditioning, spatial transformers with self- and cross-attention to the text
//! embedding, and skip connections from the down path to the up path. Channel counts are taken
//! from the weight shapes, so the same code loads SD 1.5, SD 2.1, SD-Turbo and SDXL (several
//! transformer layers per block, none at the top level, and the added size / pooled-text
//! conditioning of `xl.rs`).

use super::ops::{
    Conv, GroupNorm, LayerNorm, Linear, Pre, Tensors, attention, concat_channels, gelu_slice, silu_inplace, timestep_embedding,
};
use crate::kernels::{add_inplace, for_chunks};
use anyhow::{Context, Result, bail};
use std::path::Path;
use std::sync::{Arc, OnceLock};

pub struct Resnet {
    n1: GroupNorm,
    c1: Arc<Conv>,
    temb: Option<Arc<Linear>>,
    n2: GroupNorm,
    c2: Arc<Conv>,
    short: Option<Arc<Linear>>,
    pub cout: usize,
}

impl Resnet {
    pub fn load(t: &Tensors, p: &str, eps: f32) -> Result<Self> {
        let c1 = t.shared_conv(&format!("{p}.conv1"))?;
        let cout = c1.cout;
        Ok(Self {
            n1: GroupNorm::load(t, &format!("{p}.norm1"), 32, eps)?,
            c1,
            temb: if t.has(&format!("{p}.time_emb_proj.weight")) {
                Some(t.shared_linear(&format!("{p}.time_emb_proj"))?)
            } else {
                None
            },
            n2: GroupNorm::load(t, &format!("{p}.norm2"), 32, eps)?,
            c2: t.shared_conv(&format!("{p}.conv2"))?,
            short: if t.has(&format!("{p}.conv_shortcut.weight")) {
                Some(t.shared_linear(&format!("{p}.conv_shortcut"))?)
            } else if t.has(&format!("{p}.nin_shortcut.weight")) {
                // Taming-transformers naming (the Janus / LlamaGen VQ decoder).
                Some(t.shared_linear(&format!("{p}.nin_shortcut"))?)
            } else {
                None
            },
            cout,
        })
    }

    /// The block's layers against each other and against `cin` input channels and (when it
    /// has a projection for one) a time embedding `temb` wide: their sizes come from the
    /// weights, and the pass slices and adds by them. Its output channels.
    pub(crate) fn check(&self, p: &str, cin: usize, temb: usize) -> Result<usize> {
        let c = self.cout;
        let same = |k: &Conv, i: usize, o: usize| k.cin == i && k.cout == o && !k.k.is_multiple_of(2);
        let short = match &self.short {
            Some(s) => (s.n_in, s.n_out) == (cin, c),
            None => cin == c,
        };
        let temb_ok = self.temb.as_ref().is_none_or(|l| (l.n_in, l.n_out) == (temb, c));
        if c == 0
            || self.n1.channels() != cin
            || !same(&self.c1, cin, c)
            || self.n2.channels() != c
            || !same(&self.c2, c, c)
            || !short
            || !temb_ok
        {
            bail!("{p}: a ResNet block whose layers do not chain from {cin} to {c} channels");
        }
        Ok(c)
    }

    /// `x` is `[h*w, cin]`; `temb` is the (already SiLU-activated) time embedding.
    pub fn forward(&self, x: &[f32], h: usize, w: usize, temb: Option<&[f32]>) -> Vec<f32> {
        let n = h * w;
        // Each norm + SiLU is fused into the convolution that follows it (on the device).
        let (y, _, _) = self.c1.forward_pre(x, h, w, 1, Pre::Group(&self.n1, true));
        let mut y = self.second(y, h, w, temb);
        match &self.short {
            Some(s) => add_inplace(&mut y, &s.forward(x, n)),
            None => add_inplace(&mut y, x),
        }
        y
    }

    /// The up path can give up its input. Project a narrower shortcut first
    /// so that both convolutions can reuse the input to their normalization.
    pub(super) fn forward_owned(&self, x: Vec<f32>, h: usize, w: usize, temb: Option<&[f32]>) -> Vec<f32> {
        if let Some(s) = &self.short
            && s.n_out < s.n_in
            && crate::gpu::active().is_none()
        {
            let short = s.forward(&x, h * w);
            let y = self.c1.forward_group_silu(x, h, w, &self.n1);
            let mut y = self.second(y, h, w, temb);
            add_inplace(&mut y, &short);
            return y;
        }
        self.forward(&x, h, w, temb)
    }

    fn second(&self, mut y: Vec<f32>, h: usize, w: usize, temb: Option<&[f32]>) -> Vec<f32> {
        if let (Some(l), Some(te)) = (&self.temb, temb) {
            let add = l.forward(te, 1);
            for_chunks(&mut y, self.cout, true, |_, r| add_inplace(r, &add));
        }
        self.c2.forward_group_silu(y, h, w, &self.n2)
    }

    /// The layers of a ResNet without a time embedding (a VAE's): norm1, conv1, norm2, conv2 and
    /// the shortcut projection.
    #[cfg_attr(
        not(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32")))),
        allow(dead_code)
    )]
    pub(crate) fn vae_parts(&self) -> (&GroupNorm, &Conv, &GroupNorm, &Conv, Option<&Linear>) {
        (&self.n1, &self.c1, &self.n2, &self.c2, self.short.as_deref())
    }
}

/// A cross-attention's keys and values of one text context.
type TextKv = [Vec<f32>; 2];

/// Each entry owns its cross-attention projections, one per block in pass
/// order. A running pass keeps its entry even when another caller clears or
/// evicts it. Initializing a slot never locks out unrelated prompts.
struct TextEntry {
    x: Vec<f32>,
    m: usize,
    kv: Vec<OnceLock<TextKv>>,
}

impl TextEntry {
    fn context(&self) -> TextCtx<'_> {
        TextCtx {
            x: &self.x,
            m: self.m,
            slots: self.kv.iter(),
        }
    }
}

struct Attn {
    q: Arc<Linear>,
    k: Arc<Linear>,
    v: Arc<Linear>,
    o: Arc<Linear>,
    heads: usize,
}

impl Attn {
    fn load(t: &Tensors, p: &str, heads: usize) -> Result<Self> {
        Ok(Self {
            q: t.shared_linear(&format!("{p}.to_q"))?,
            k: t.shared_linear(&format!("{p}.to_k"))?,
            v: t.shared_linear(&format!("{p}.to_v"))?,
            o: t.shared_linear(&format!("{p}.to_out.0"))?,
            heads,
        })
    }

    /// Queries from `pre(x)` (`[n, dim]`), keys and values from `ctx` (`[m, ctx_dim]`; `pre(x)`
    /// itself for self-attention). On the device the norm is fused into each projection;
    /// otherwise `x` is normalized once.
    fn forward(&self, x: &[f32], n: usize, pre: Pre, ctx: Option<&mut TextCtx>) -> Vec<f32> {
        let q;
        let (mut k, mut v) = (Vec::new(), Vec::new());
        // Cross-attention: the text's keys and values, the same for every step.
        let m = ctx.as_ref().map_or(n, |c| c.m);
        let text = ctx.map(|c| c.next_kv(self));
        if self.q.on_device(n) {
            q = self.q.forward_pre(x, n, pre);
            if text.is_none() {
                (k, v) = (self.k.forward_pre(x, n, pre), self.v.forward_pre(x, n, pre));
            }
        } else {
            let xn = pre.apply(x, n);
            if text.is_some() {
                q = self.q.forward(&xn, n);
            } else {
                [q, k, v] = Linear::projections([&self.q, &self.k, &self.v], &xn, n);
            }
        }
        let (k, v) = match text {
            Some([tk, tv]) => (tk, tv),
            None => (&k, &v),
        };
        let d = self.q.n_out;
        let a = attention(&q, k, v, n, m, self.heads, d / self.heads, false);
        self.o.forward(&a, n)
    }
}

struct Block {
    n1: LayerNorm,
    a1: Attn,
    n2: LayerNorm,
    a2: Attn,
    n3: LayerNorm,
    ff1: Arc<Linear>,
    ff2: Arc<Linear>,
}

/// A pass visits every cross-attention block once, in the same order.
struct TextCtx<'a> {
    x: &'a [f32],
    m: usize,
    slots: std::slice::Iter<'a, OnceLock<TextKv>>,
}

impl<'a> TextCtx<'a> {
    fn next_kv(&mut self, a: &Attn) -> &'a TextKv {
        self.slots
            .next()
            .expect("one text slot per block")
            .get_or_init(|| Linear::projections([&a.k, &a.v], self.x, self.m))
    }
}

/// diffusers `Transformer2DModel` with one or more `BasicTransformerBlock`s.
pub struct SpatialTransformer {
    norm: GroupNorm,
    proj_in: Arc<Linear>,
    blocks: Vec<Block>,
    proj_out: Arc<Linear>,
}

impl SpatialTransformer {
    fn load(t: &Tensors, p: &str, heads: usize) -> Result<Self> {
        let mut blocks = Vec::new();
        while t.has(&format!("{p}.transformer_blocks.{}.attn1.to_q.weight", blocks.len())) {
            let b = format!("{p}.transformer_blocks.{}", blocks.len());
            blocks.push(Block {
                n1: LayerNorm::load(t, &format!("{b}.norm1"), 1e-5)?,
                a1: Attn::load(t, &format!("{b}.attn1"), heads)?,
                n2: LayerNorm::load(t, &format!("{b}.norm2"), 1e-5)?,
                a2: Attn::load(t, &format!("{b}.attn2"), heads)?,
                n3: LayerNorm::load(t, &format!("{b}.norm3"), 1e-5)?,
                ff1: t.shared_linear(&format!("{b}.ff.net.0.proj"))?,
                ff2: t.shared_linear(&format!("{b}.ff.net.2"))?,
            });
        }
        if blocks.is_empty() {
            bail!("{p}: no transformer blocks");
        }
        Ok(Self {
            norm: GroupNorm::load(t, &format!("{p}.norm"), 32, 1e-6)?,
            // A 1x1 conv (SD 1.x) and a linear layer (SD 2.x) are the same thing channels-last.
            proj_in: t.shared_linear(&format!("{p}.proj_in"))?,
            blocks,
            proj_out: t.shared_linear(&format!("{p}.proj_out"))?,
        })
    }

    /// An error unless the layers chain at the width of `proj_in` with `heads` heads and the
    /// cross-attention reads contexts `cross_dim` wide (the config's, which the pipeline gives
    /// it).
    fn check(&self, p: &str, cross_dim: usize) -> Result<()> {
        let c = self.proj_in.n_out;
        let fits = |a: &Attn, kv: usize| {
            let inner = a.q.n_out;
            a.heads > 0
                && inner.is_multiple_of(a.heads)
                && (a.q.n_in, a.k.n_in, a.v.n_in) == (c, kv, kv)
                && (a.k.n_out, a.v.n_out, a.o.n_in, a.o.n_out) == (inner, inner, inner, c)
        };
        for (i, b) in self.blocks.iter().enumerate() {
            let inner = b.ff1.n_out / 2;
            if !fits(&b.a1, c) || !fits(&b.a2, cross_dim) {
                bail!(
                    "{p}.transformer_blocks.{i}: attention weights that do not fit {} heads at width {c} with a text context of {cross_dim}",
                    b.a1.heads
                );
            }
            if b.ff1.n_in != c || b.ff1.n_out % 2 == 1 || (b.ff2.n_in, b.ff2.n_out) != (inner, c) {
                bail!("{p}.transformer_blocks.{i}: a feed-forward that does not fit the width {c}");
            }
        }
        if self.proj_out.n_in != c {
            bail!("{p}.proj_out: {} inputs for the width {c}", self.proj_out.n_in);
        }
        // (The output is added to the block's input.)
        if self.norm.channels() != self.proj_in.n_in || self.proj_out.n_out != self.proj_in.n_in {
            bail!(
                "{p}: a norm of {} and an output of {} for an input of {}",
                self.norm.channels(),
                self.proj_out.n_out,
                self.proj_in.n_in
            );
        }
        Ok(())
    }

    fn forward(&self, x: &[f32], n: usize, ctx: &mut TextCtx) -> Vec<f32> {
        let mut h = self.proj_in.forward_pre(x, n, Pre::Group(&self.norm, false));
        for b in &self.blocks {
            let a = b.a1.forward(&h, n, Pre::Layer(&b.n1), None);
            add_inplace(&mut h, &a);
            let a = b.a2.forward(&h, n, Pre::Layer(&b.n2), Some(ctx));
            add_inplace(&mut h, &a);
            // GEGLU: the projection's first half is the value, the second half its gate.
            let g = b.ff1.forward_pre(&h, n, Pre::Layer(&b.n3));
            let inner = b.ff1.n_out / 2;
            let mut gated = vec![0f32; n * inner];
            for_chunks(&mut gated, inner, true, |i, r| {
                let row = &g[i * 2 * inner..(i + 1) * 2 * inner];
                let (value, gate) = row.split_at(inner);
                r.copy_from_slice(gate);
                gelu_slice(r);
                for (y, &v) in r.iter_mut().zip(value) {
                    *y *= v;
                }
            });
            add_inplace(&mut h, &b.ff2.forward(&gated, n));
        }
        let mut out = self.proj_out.forward(&h, n);
        add_inplace(&mut out, x);
        out
    }
}

struct DownBlock {
    resnets: Vec<Resnet>,
    attns: Vec<SpatialTransformer>,
    down: Option<Arc<Conv>>,
}

struct UpBlock {
    resnets: Vec<Resnet>,
    attns: Vec<SpatialTransformer>,
    up: Option<Arc<Conv>>,
}

pub struct Unet {
    conv_in: Arc<Conv>,
    t1: Arc<Linear>,
    t2: Arc<Linear>,
    downs: Vec<DownBlock>,
    mid1: Resnet,
    mid_attn: SpatialTransformer,
    mid2: Resnet,
    ups: Vec<UpBlock>,
    norm_out: GroupNorm,
    conv_out: Arc<Conv>,
    time_dim: usize,
    flip_sin_to_cos: bool,
    freq_shift: f32,
    pub in_channels: usize,
    pub sample_size: usize,
    pub cross_dim: usize,
    /// SDXL's added conditioning (`addition_embed_type: "text_time"`).
    pub add: Option<super::xl::AddEmbed>,
    /// Whole passes on the accelerator ([`crate::gpu::unet`]): the device session, once made.
    pub(super) gpu: std::sync::Mutex<Option<Box<dyn crate::gpu::unet::Session>>>,
    /// Whether [`Unet::forward_batch`] tries the whole-pass device plan (default on, or
    /// `OXINFER_SD_GPU_PASS=0` for off).
    gpu_pass: std::sync::atomic::AtomicBool,
    /// The most recent text contexts and the projections cached for them.
    texts: std::sync::Mutex<Vec<Arc<TextEntry>>>,
}

/// Guidance normally needs two or three contexts. Retain the latest four.
const TEXTS_KEPT: usize = 4;

/// One image of a [`Unet::forward_batch`]: latents, text context and SDXL's added embedding.
pub struct BatchItem<'a> {
    pub latent: &'a [f32],
    pub ctx: &'a [f32],
    pub added: Option<&'a [f32]>,
}

fn count(t: &Tensors, f: impl Fn(usize) -> String) -> usize {
    let mut n = 0;
    while t.has(&f(n)) {
        n += 1;
    }
    n
}

impl Unet {
    /// `dir` holds `config.json`; `t` is the opened weight file (with any LoRA updates attached).
    pub fn load(dir: &Path, t: Tensors) -> Result<Self> {
        let cfg: serde_json::Value = crate::config::read_config(&dir.join("config.json"))?;
        Self::from_config(&cfg, t)
    }

    pub(super) fn from_config(cfg: &serde_json::Value, t: Tensors) -> Result<Self> {
        let n_blocks = cfg["block_out_channels"].as_array().context("block_out_channels")?.len();
        // diffusers names the head count `attention_head_dim` for these models (int or per block).
        let heads_cfg = if cfg["num_attention_heads"].is_null() {
            &cfg["attention_head_dim"]
        } else {
            &cfg["num_attention_heads"]
        };
        if n_blocks == 0 || n_blocks > 8 {
            bail!("UNet with {n_blocks} blocks");
        }
        let head = |v: &serde_json::Value| v.as_u64().filter(|&h| h > 0).map(|h| h as usize).context("UNet head count");
        let heads: Vec<usize> = match heads_cfg {
            serde_json::Value::Array(a) => a.iter().map(head).collect::<Result<_>>()?,
            serde_json::Value::Null => vec![8; n_blocks],
            n => vec![head(n)?; n_blocks],
        };
        if heads.len() != n_blocks {
            bail!("UNet: {} head counts for {n_blocks} blocks", heads.len());
        }
        // (The blocks the weights hold, as many as the config says: the up path takes the down
        // path's skips in order.)
        if t.has(&format!("down_blocks.{n_blocks}.resnets.0.conv1.weight"))
            || !t.has(&format!("down_blocks.{}.resnets.0.conv1.weight", n_blocks - 1))
        {
            bail!("UNet: the weights do not have the {n_blocks} blocks of block_out_channels");
        }
        let eps = cfg["norm_eps"].as_f64().unwrap_or(1e-5) as f32;
        if !cfg["class_embed_type"].is_null() {
            bail!("UNet class_embed_type = {} is not supported", cfg["class_embed_type"]);
        }
        let add = match cfg["addition_embed_type"].as_str() {
            None => None,
            Some("text_time") => Some(super::xl::AddEmbed::load(&t, cfg)?),
            Some(other) => bail!("UNet addition_embed_type = {other} is not supported"),
        };
        let mut downs = Vec::with_capacity(n_blocks);
        for i in 0..n_blocks {
            let p = format!("down_blocks.{i}");
            let nr = count(&t, |j| format!("{p}.resnets.{j}.conv1.weight"));
            let na = count(&t, |j| format!("{p}.attentions.{j}.proj_in.weight"));
            downs.push(DownBlock {
                resnets: (0..nr)
                    .map(|j| Resnet::load(&t, &format!("{p}.resnets.{j}"), eps))
                    .collect::<Result<_>>()?,
                attns: (0..na)
                    .map(|j| SpatialTransformer::load(&t, &format!("{p}.attentions.{j}"), heads[i]))
                    .collect::<Result<_>>()?,
                down: if t.has(&format!("{p}.downsamplers.0.conv.weight")) {
                    Some(t.shared_conv(&format!("{p}.downsamplers.0.conv"))?)
                } else {
                    None
                },
            });
        }
        let mut ups = Vec::with_capacity(n_blocks);
        for i in 0..n_blocks {
            let p = format!("up_blocks.{i}");
            let nr = count(&t, |j| format!("{p}.resnets.{j}.conv1.weight"));
            let na = count(&t, |j| format!("{p}.attentions.{j}.proj_in.weight"));
            let h = heads[n_blocks - 1 - i];
            ups.push(UpBlock {
                resnets: (0..nr)
                    .map(|j| Resnet::load(&t, &format!("{p}.resnets.{j}"), eps))
                    .collect::<Result<_>>()?,
                attns: (0..na)
                    .map(|j| SpatialTransformer::load(&t, &format!("{p}.attentions.{j}"), h))
                    .collect::<Result<_>>()?,
                up: if t.has(&format!("{p}.upsamplers.0.conv.weight")) {
                    Some(t.shared_conv(&format!("{p}.upsamplers.0.conv"))?)
                } else {
                    None
                },
            });
        }
        let conv_in = t.shared_conv("conv_in")?;
        let t1 = t.shared_linear("time_embedding.linear_1")?;
        let cross_dim = cfg["cross_attention_dim"].as_u64().unwrap_or(768) as usize;
        // The default image is `sample_size * 8` pixels a side.
        let sample_size = cfg["sample_size"].as_u64().unwrap_or(64) as usize;
        if !(1..=1024).contains(&sample_size) {
            bail!("UNet sample_size {sample_size}: 1 to 1024 latent pixels");
        }
        let mid_attn = SpatialTransformer::load(&t, "mid_block.attentions.0", heads[n_blocks - 1])?;
        let attns = downs.iter().flat_map(|b| &b.attns).chain(ups.iter().flat_map(|b| &b.attns));
        for (i, a) in attns.chain(std::iter::once(&mid_attn)).enumerate() {
            a.check(&format!("attention {i}"), cross_dim)?;
        }
        let t2 = t.shared_linear("time_embedding.linear_2")?;
        let mid1 = Resnet::load(&t, "mid_block.resnets.0", eps)?;
        let mid2 = Resnet::load(&t, "mid_block.resnets.1", eps)?;
        let norm_out = GroupNorm::load(&t, "conv_norm_out", 32, eps)?;
        let conv_out = t.shared_conv("conv_out")?;
        // The layers against each other along the pass (their sizes come from the weights):
        // each block's input the channels before it, the up path's the skips it takes.
        {
            let temb = t2.n_out;
            if t2.n_in != t1.n_out || add.as_ref().map(|a| a.width()).transpose()?.is_some_and(|w| w != temb) {
                bail!("UNet: time embedding layers of {} / {} inputs", t1.n_out, t2.n_in);
            }
            let odd = |k: &Conv| !k.k.is_multiple_of(2);
            if !odd(&conv_in) || conv_in.cout == 0 {
                bail!("UNet conv_in: a {0}x{0} kernel", conv_in.k);
            }
            let mut c = conv_in.cout;
            let mut skips = vec![c];
            for (i, b) in downs.iter().enumerate() {
                for (j, r) in b.resnets.iter().enumerate() {
                    c = r.check(&format!("down_blocks.{i}.resnets.{j}"), c, temb)?;
                    if b.attns.get(j).is_some_and(|a| a.proj_in.n_in != c) {
                        bail!("down_blocks.{i}.attentions.{j}: not {c} channels wide");
                    }
                    skips.push(c);
                }
                if let Some(d) = &b.down {
                    if (d.cin, d.cout) != (c, c) || !odd(d) {
                        bail!("down_blocks.{i}.downsamplers.0: not a {c}-channel convolution");
                    }
                    skips.push(c);
                }
            }
            for (n, r) in [("mid_block.resnets.0", &mid1), ("mid_block.resnets.1", &mid2)] {
                if r.check(n, c, temb)? != c {
                    bail!("{n}: not {c} channels out");
                }
            }
            if mid_attn.proj_in.n_in != c {
                bail!("mid_block.attentions.0: not {c} channels wide");
            }
            for (i, b) in ups.iter().enumerate() {
                for (j, r) in b.resnets.iter().enumerate() {
                    let s = skips
                        .pop()
                        .with_context(|| format!("up_blocks.{i}.resnets.{j}: no skip connection left for it"))?;
                    c = r.check(&format!("up_blocks.{i}.resnets.{j}"), c + s, temb)?;
                    if b.attns.get(j).is_some_and(|a| a.proj_in.n_in != c) {
                        bail!("up_blocks.{i}.attentions.{j}: not {c} channels wide");
                    }
                }
                if let Some(u) = &b.up
                    && ((u.cin, u.cout) != (c, c) || !odd(u))
                {
                    bail!("up_blocks.{i}.upsamplers.0: not a {c}-channel convolution");
                }
            }
            if norm_out.channels() != c || conv_out.cin != c || !odd(&conv_out) {
                bail!("UNet conv_norm_out / conv_out: not {c} channels in");
            }
        }
        Ok(Self {
            in_channels: conv_in.cin,
            time_dim: t1.n_in,
            conv_in,
            t1,
            t2,
            downs,
            mid1,
            mid_attn,
            mid2,
            ups,
            norm_out,
            conv_out,
            flip_sin_to_cos: cfg["flip_sin_to_cos"].as_bool().unwrap_or(true),
            freq_shift: cfg["freq_shift"].as_f64().unwrap_or(0.0) as f32,
            sample_size,
            cross_dim,
            add,
            gpu: std::sync::Mutex::new(None),
            gpu_pass: std::sync::atomic::AtomicBool::new(std::env::var("OXINFER_SD_GPU_PASS").map_or(true, |v| v != "0")),
            texts: std::sync::Mutex::new(Vec::new()),
        })
    }

    fn transformers(&self) -> impl Iterator<Item = &SpatialTransformer> {
        let downs = self.downs.iter().flat_map(|b| &b.attns);
        let ups = self.ups.iter().flat_map(|b| &b.attns);
        downs.chain(std::iter::once(&self.mid_attn)).chain(ups)
    }

    /// Drops cached text contexts and cross-attention keys and values (the
    /// pipeline does this at the end of a generation). In-flight passes keep
    /// their projections until they finish.
    pub fn clear_text_cache(&self) {
        self.texts.lock().unwrap_or_else(|e| e.into_inner()).clear();
    }

    fn text_entry(&self, ctx: &[f32], m: usize) -> Arc<TextEntry> {
        let mut texts = self.texts.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(t) = texts.iter().find(|t| t.m == m && t.x == ctx) {
            return t.clone();
        }
        if texts.len() >= TEXTS_KEPT {
            texts.remove(0);
        }
        let blocks = self.transformers().map(|t| t.blocks.len()).sum::<usize>();
        let entry = Arc::new(TextEntry {
            x: ctx.to_vec(),
            m,
            kv: (0..blocks).map(|_| OnceLock::new()).collect(),
        });
        texts.push(entry.clone());
        entry
    }

    /// How much the down path shrinks each side (2 per downsampler): the latent's sides must
    /// be multiples of it.
    pub fn down_factor(&self) -> usize {
        1 << self.downs.iter().filter(|b| b.down.is_some()).count()
    }

    /// Predicted noise (or v) for `latent` (`[h*w, in_channels]`) at timestep `timestep`, given the
    /// text embedding `ctx` (`[m, cross_dim]`).
    pub fn forward(&self, latent: &[f32], h: usize, w: usize, timestep: f32, ctx: &[f32], m: usize) -> Vec<f32> {
        self.forward_added(latent, h, w, timestep, ctx, m, None)
    }

    /// [`Unet::forward`] with SDXL's added embedding ([`super::xl::AddEmbed::forward`]: pooled
    /// text and size conditioning), which joins the time embedding.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_added(
        &self,
        latent: &[f32],
        h: usize,
        w: usize,
        timestep: f32,
        ctx: &[f32],
        m: usize,
        added: Option<&[f32]>,
    ) -> Vec<f32> {
        let te = timestep_embedding(timestep, self.time_dim, self.flip_sin_to_cos, self.freq_shift);
        let mut temb = self.t1.forward(&te, 1);
        silu_inplace(&mut temb);
        let mut temb = self.t2.forward(&temb, 1);
        if let Some(a) = added {
            add_inplace(&mut temb, a);
        }
        // Every ResNet applies SiLU to the embedding before its projection.
        silu_inplace(&mut temb);
        let temb = Some(&temb[..]);
        let text = self.text_entry(ctx, m);
        let mut ctx = text.context();

        let (mut x, mut h, mut w) = self.conv_in.forward(latent, h, w, 1);
        let mut c = self.conv_in.cout;
        // Keep the previous activation by moving it to the skip stack
        // once its last reader on the down path has finished.
        let mut skips = Vec::new();
        for b in &self.downs {
            for (j, r) in b.resnets.iter().enumerate() {
                let y = r.forward(&x, h, w, temb);
                skips.push((x, c));
                x = y;
                c = r.cout;
                if let Some(a) = b.attns.get(j) {
                    x = a.forward(&x, h * w, &mut ctx);
                }
            }
            if let Some(d) = &b.down {
                let (y, oh, ow) = d.forward(&x, h, w, 2);
                skips.push((x, c));
                (x, h, w) = (y, oh, ow);
            }
        }
        let y = self.mid1.forward(&x, h, w, temb);
        skips.push((x, c));
        x = y;
        x = self.mid_attn.forward(&x, h * w, &mut ctx);
        x = self.mid2.forward(&x, h, w, temb);
        for b in &self.ups {
            for (j, r) in b.resnets.iter().enumerate() {
                let (s, cs) = skips.pop().expect("skip connections exhausted");
                let cat = concat_channels(&x, c, &s, cs, h * w);
                drop((x, s));
                x = r.forward_owned(cat, h, w, temb);
                c = r.cout;
                if let Some(a) = b.attns.get(j) {
                    x = a.forward(&x, h * w, &mut ctx);
                }
            }
            if let Some(u) = &b.up {
                x = u.forward_upsampled(&x, h, w);
                (h, w) = (h * 2, w * 2);
            }
        }
        self.conv_out.forward_group_silu(x, h, w, &self.norm_out)
    }

    /// Whether whole passes run on the accelerator when it can ([`Unet::forward_batch`]).
    pub fn set_gpu_pass(&self, on: bool) {
        self.gpu_pass.store(on, std::sync::atomic::Ordering::Relaxed);
    }

    /// See [`Unet::set_gpu_pass`].
    pub fn gpu_pass(&self) -> bool {
        self.gpu_pass.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// [`Unet::forward_added`] for several images at the same timestep (the guidance branches of a
    /// step), all `[h*w, in_channels]` latents with `[m, cross_dim]` contexts: in one batch on the
    /// accelerator when it runs whole passes, else one after the other.
    pub fn forward_batch(&self, items: &[BatchItem], h: usize, w: usize, timestep: f32, m: usize) -> Vec<Vec<f32>> {
        if self.gpu_pass()
            && let Some(v) = self.forward_device(items, h, w, timestep, m)
        {
            return v;
        }
        items
            .iter()
            .map(|it| self.forward_added(it.latent, h, w, timestep, it.ctx, m, it.added))
            .collect()
    }

    /// The time embedding after its SiLU (what every ResNet projects), per image.
    fn time_embeddings(&self, items: &[BatchItem], timestep: f32) -> Vec<f32> {
        let te = timestep_embedding(timestep, self.time_dim, self.flip_sin_to_cos, self.freq_shift);
        let mut temb = self.t1.forward(&te, 1);
        silu_inplace(&mut temb);
        let temb = self.t2.forward(&temb, 1);
        let mut all = Vec::with_capacity(items.len() * temb.len());
        for it in items {
            let mut t = temb.clone();
            if let Some(a) = it.added {
                add_inplace(&mut t, a);
            }
            silu_inplace(&mut t);
            all.extend_from_slice(&t);
        }
        all
    }

    fn forward_device(&self, items: &[BatchItem], h: usize, w: usize, timestep: f32, m: usize) -> Option<Vec<Vec<f32>>> {
        let be = crate::gpu::active()?;
        // Checking device ops against the CPU (OXINFER_GPU_CHECK) and exact mode keep the per-op
        // path.
        if super::ops::gpu_check::on() || crate::gpu::exact() {
            return None;
        }
        if items.is_empty() || items.iter().any(|it| it.ctx.len() != m * self.cross_dim) {
            return None;
        }
        // Planning uploads even weights too small for individual device ops.
        // A backend without whole passes (WebGPU) should never pay that cost.
        let mut sess = self.gpu.lock().unwrap_or_else(|e| e.into_inner());
        if sess.is_none() {
            *sess = Some(be.unet_session()?);
        }
        let s = sess.as_mut()?;
        let _t = super::ops::timing::start(super::ops::timing::PASS);
        let temb = self.time_embeddings(items, timestep);
        let g = self.plan_graph(h, w, &temb, items.len())?;
        // Latents with zero channels up to what the plan's first convolution reads.
        let cp = self.conv_in.plan_cin();
        let padded: Vec<Vec<f32>> = items.iter().map(|it| pad_channels(it.latent, self.in_channels, cp)).collect();
        let gi: Vec<crate::gpu::unet::Item> = items
            .iter()
            .zip(&padded)
            .map(|(it, lat)| crate::gpu::unet::Item {
                latent: lat,
                ctx: it.ctx,
                ctx_len: m,
            })
            .collect();
        let mut out = vec![Vec::new(); items.len()];
        s.forward(&g, &gi, &mut out).then_some(out)
    }

    /// One pass as a device graph (`temb`: the activated time embedding of each of `nb` images).
    fn plan_graph(&self, h: usize, w: usize, temb: &[f32], nb: usize) -> Option<crate::gpu::unet::Graph<'_>> {
        use crate::gpu::unet::{Graph, Op};
        let mut g = Graph {
            tensors: vec![[h, w, self.conv_in.plan_cin()]],
            ops: Vec::new(),
            input: 0,
            output: 0,
            ctx_dim: self.cross_dim,
        };
        let (mut h, mut w) = (h, w);
        let mut c = self.conv_in.cout;
        let mut x = new_tensor(&mut g, [h, w, c]);
        g.ops.push(conv_op(&self.conv_in, 0, x, None, None, false)?);
        let mut skips = vec![x];
        for b in &self.downs {
            for (j, r) in b.resnets.iter().enumerate() {
                x = r.plan(&mut g, x, temb, nb)?;
                c = r.cout;
                if let Some(a) = b.attns.get(j) {
                    x = a.plan(&mut g, x)?;
                }
                skips.push(x);
            }
            if let Some(d) = &b.down {
                (h, w) = (h / 2, w / 2);
                let y = new_tensor(&mut g, [h, w, c]);
                g.ops.push(Op::Conv {
                    x,
                    out: y,
                    w: d.plan_lin()?,
                    k: d.k,
                    stride: 2,
                    pad: d.pad_before(),
                    up: false,
                    pre: None,
                    bias: None,
                    bias_per_image: false,
                    add: None,
                });
                x = y;
                skips.push(x);
            }
        }
        x = self.mid1.plan(&mut g, x, temb, nb)?;
        x = self.mid_attn.plan(&mut g, x)?;
        x = self.mid2.plan(&mut g, x, temb, nb)?;
        for b in &self.ups {
            for (j, r) in b.resnets.iter().enumerate() {
                let s = skips.pop()?;
                let cs = g.tensors[s][2];
                let cat = new_tensor(&mut g, [h, w, c + cs]);
                g.ops.push(Op::Concat { a: x, b: s, out: cat });
                x = r.plan(&mut g, cat, temb, nb)?;
                c = r.cout;
                if let Some(a) = b.attns.get(j) {
                    x = a.plan(&mut g, x)?;
                }
            }
            if let Some(u) = &b.up {
                (h, w) = (h * 2, w * 2);
                let y = new_tensor(&mut g, [h, w, c]);
                g.ops.push(conv_op(u, x, y, None, None, true)?);
                x = y;
            }
        }
        let y = new_tensor(&mut g, [h, w, self.conv_out.cout]);
        g.ops
            .push(conv_op(&self.conv_out, x, y, Some((self.norm_out.plan_norm(), true)), None, false)?);
        g.output = y;
        Some(g)
    }
}

/// `[n, c]` rows as `[n, cp]` with zeros after each row's `c` values (`cp >= c`).
pub(super) fn pad_channels(x: &[f32], c: usize, cp: usize) -> Vec<f32> {
    if cp == c {
        return x.to_vec();
    }
    let mut y = vec![0f32; x.len() / c * cp];
    for (d, s) in y.chunks_mut(cp).zip(x.chunks(c)) {
        d[..c].copy_from_slice(s);
    }
    y
}

pub(super) fn new_tensor(g: &mut crate::gpu::unet::Graph, s: [usize; 3]) -> usize {
    g.tensors.push(s);
    g.tensors.len() - 1
}

/// A same-size convolution op (`up`: of the 2x upsampled input).
pub(super) fn conv_op<'a>(
    c: &'a Conv,
    x: usize,
    out: usize,
    pre: Option<(crate::gpu::unet::Norm<'a>, bool)>,
    add: Option<usize>,
    up: bool,
) -> Option<crate::gpu::unet::Op<'a>> {
    Some(crate::gpu::unet::Op::Conv {
        x,
        out,
        w: c.plan_lin()?,
        k: c.k,
        stride: 1,
        pad: c.pad_before(),
        up,
        pre,
        bias: None,
        bias_per_image: false,
        add,
    })
}

impl Resnet {
    /// This block's ops on tensor `x` of `g` (`temb`: the activated time embedding of each of
    /// `nb` images); returns the output tensor.
    pub(super) fn plan<'a>(&'a self, g: &mut crate::gpu::unet::Graph<'a>, x: usize, temb: &[f32], nb: usize) -> Option<usize> {
        use crate::gpu::unet::Op;
        let [h, w, _] = g.tensors[x];
        let t1 = new_tensor(g, [h, w, self.cout]);
        let out = new_tensor(g, [h, w, self.cout]);
        let short = self.short.as_ref().map(|_| new_tensor(g, [h, w, self.cout]));
        if let (Some(s), Some(ts)) = (&self.short, short) {
            g.ops.push(Op::Conv {
                x,
                out: ts,
                w: s.plan_lin()?,
                k: 1,
                stride: 1,
                pad: 0,
                up: false,
                pre: None,
                bias: None,
                bias_per_image: false,
                add: None,
            });
        }
        let c1 = self.c1.plan_lin()?;
        // The first convolution's bias plus the time-embedding projection, per image.
        let bias = match &self.temb {
            Some(l) => {
                let mut b = l.forward(temb, nb);
                if let Some(cb) = c1.bias {
                    for r in b.chunks_mut(self.cout) {
                        add_inplace(r, &cb[..self.cout]);
                    }
                }
                Some(std::borrow::Cow::Owned(b))
            }
            None => None,
        };
        g.ops.push(Op::Conv {
            x,
            out: t1,
            w: c1,
            k: self.c1.k,
            stride: 1,
            pad: self.c1.pad_before(),
            up: false,
            pre: Some((self.n1.plan_norm(), true)),
            bias_per_image: bias.is_some(),
            bias,
            add: None,
        });
        g.ops.push(Op::Conv {
            x: t1,
            out,
            w: self.c2.plan_lin()?,
            k: self.c2.k,
            stride: 1,
            pad: self.c2.pad_before(),
            up: false,
            pre: Some((self.n2.plan_norm(), true)),
            bias: None,
            bias_per_image: false,
            add: Some(short.unwrap_or(x)),
        });
        Some(out)
    }
}

impl Attn {
    fn plan(&self) -> Option<crate::gpu::unet::Attn<'_>> {
        Some(crate::gpu::unet::Attn {
            q: self.q.plan_lin()?,
            k: self.k.plan_lin()?,
            v: self.v.plan_lin()?,
            o: self.o.plan_lin()?,
            heads: self.heads,
        })
    }
}

impl SpatialTransformer {
    fn plan<'a>(&'a self, g: &mut crate::gpu::unet::Graph<'a>, x: usize) -> Option<usize> {
        let mut blocks = Vec::with_capacity(self.blocks.len());
        for b in &self.blocks {
            blocks.push(crate::gpu::unet::Block {
                n1: b.n1.plan_norm(),
                a1: b.a1.plan()?,
                n2: b.n2.plan_norm(),
                a2: b.a2.plan()?,
                n3: b.n3.plan_norm(),
                ff1: b.ff1.plan_lin()?,
                ff2: b.ff2.plan_lin()?,
            });
        }
        let t = crate::gpu::unet::Transformer {
            norm: self.norm.plan_norm(),
            proj_in: self.proj_in.plan_lin()?,
            blocks,
            proj_out: self.proj_out.plan_lin()?,
        };
        let s = g.tensors[x];
        let out = new_tensor(g, s);
        g.ops.push(crate::gpu::unet::Op::Transformer { x, out, t });
        Some(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn narrower_shortcut_preserves_outputs_with_and_without_time_embedding() -> Result<()> {
        crate::gpu::on_cpu(|| {
            let dir = crate::testdir::TestDir::new("sd-resnet-owned");
            crate::sd::tiny::write_unet(&dir)?;
            let t = Tensors::open(&dir.join("diffusion_pytorch_model.safetensors"))?;
            let r = Resnet::load(&t, "up_blocks.0.resnets.0", 1e-5)?;
            let mut rng = crate::sd::ops::Rng::new(725);
            let (h, w) = (7, 9);
            let x = rng.normals(h * w * r.c1.cin);
            let te = rng.normals(r.temb.as_ref().unwrap().n_in);
            for time in [None, Some(te.as_slice())] {
                assert_eq!(r.forward_owned(x.clone(), h, w, time), r.forward(&x, h, w, time));
            }
            Ok(())
        })
    }

    #[test]
    fn in_flight_text_slots_survive_clear_and_eviction() -> Result<()> {
        crate::gpu::on_cpu(|| {
            let dir = crate::testdir::TestDir::new("sd-unet-text-cache");
            crate::sd::tiny::write_unet(&dir)?;
            let t = Tensors::open(&dir.join("diffusion_pytorch_model.safetensors"))?;
            let u = Unet::load(&dir, t)?;
            let a = &u.downs[0].attns[0].blocks[0].a2;
            let prompt = |value| vec![value; 3 * u.cross_dim];
            let first = u.text_entry(&prompt(1.), 3);
            assert!(Arc::ptr_eq(&first, &u.text_entry(&prompt(1.), 3)));

            // Pause a first pass before its first projection. Another request
            // clears the cache and fills the same slot with a different prompt.
            let mut pass = first.context();
            u.clear_text_cache();
            let second = u.text_entry(&prompt(2.), 3);
            let cached = second.context().next_kv(a);
            let original = pass.next_kv(a);
            assert_ne!(original, cached);
            assert_eq!(original[0], a.k.forward(&prompt(1.), 3));
            assert_eq!(cached[1], a.v.forward(&prompt(2.), 3));
            assert!(std::ptr::eq(second.context().next_kv(a), cached));

            for i in 0..TEXTS_KEPT {
                u.text_entry(&prompt(i as f32 + 3.), 3);
            }
            assert_eq!(u.texts.lock().unwrap().len(), TEXTS_KEPT);
            assert!(!Arc::ptr_eq(&second, &u.text_entry(&prompt(2.), 3)));
            assert!(std::ptr::eq(second.context().next_kv(a), cached));
            Ok(())
        })
    }
}
