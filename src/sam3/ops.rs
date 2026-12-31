//! Shared weight loading and transformer layers. Activations are contiguous
//! [tokens, channels] matrices, including spatial features in row-major order.

use crate::kernels::{add_inplace, for_chunks};
use crate::safetensors::ModelFiles;
use crate::sd::ops::{self, Conv, LayerNorm, Linear};
use anyhow::{Context, Result, bail, ensure};
use serde_json::Value;
use std::path::Path;

pub(super) fn dim(cfg: &Value, key: &str, default: usize, max: usize) -> Result<usize> {
    let Some(value) = cfg.get(key) else { return Ok(default) };
    let n = value
        .as_u64()
        .filter(|&n| n > 0 && n <= max as u64)
        .with_context(|| format!("invalid SAM3 {key}: {value}"))?;
    Ok(n as usize)
}

pub(super) fn square(cfg: &Value, key: &str, default: usize, max: usize) -> Result<usize> {
    if let Some(size) = cfg[key].as_array() {
        ensure!(size.len() == 2 && size[0] == size[1], "SAM3 requires square {key}");
        let side = size[0]
            .as_u64()
            .filter(|&n| n > 0 && n <= max as u64)
            .with_context(|| format!("invalid SAM3 {key}"))?;
        return Ok(side as usize);
    }
    dim(cfg, key, default, max)
}

pub(super) fn positive(cfg: &Value, key: &str, default: f32) -> Result<f32> {
    let Some(value) = cfg.get(key) else { return Ok(default) };
    let v = value.as_f64().context("expected a number in SAM3 config")? as f32;
    ensure!(v > 0.0 && v.is_finite(), "invalid SAM3 {key}");
    Ok(v)
}

#[derive(Clone, Copy)]
pub(super) struct Stack {
    pub width: usize,
    pub heads: usize,
    pub inner: usize,
    pub layers: usize,
    pub act: Activation,
}

impl Stack {
    pub fn load(cfg: &Value, defaults: [usize; 4], detector: bool) -> Result<Self> {
        let [width, heads, inner, layers] = defaults;
        let width = dim(cfg, "hidden_size", width, 4096)?;
        let heads = dim(cfg, "num_attention_heads", heads, 128)?;
        ensure!(width.is_multiple_of(heads), "SAM3 width {width} does not split into {heads} heads");
        let act = match cfg["hidden_act"].as_str().unwrap_or(if detector { "relu" } else { "gelu" }) {
            "gelu" => Activation::Gelu,
            "quick_gelu" => Activation::QuickGelu,
            "relu" => Activation::Relu,
            other => bail!("unsupported SAM3 activation {other}"),
        };
        Ok(Self {
            width,
            heads,
            inner: dim(cfg, "intermediate_size", inner, 32768)?,
            layers: dim(cfg, if detector { "num_layers" } else { "num_hidden_layers" }, layers, 128)?,
            act,
        })
    }
}

pub(super) struct Weights {
    files: ModelFiles,
    prefix: &'static str,
}

impl Weights {
    pub fn open(dir: &Path) -> Result<Self> {
        let files = ModelFiles::open(dir, false)?;
        // Sam3VideoModel includes the still-image detector alongside the tracker.
        let prefix = if files.has("detector_model.text_projection.weight") {
            "detector_model."
        } else {
            ""
        };
        Ok(Self { files, prefix })
    }

    pub fn tensor(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
        let key = format!("{}{name}", self.prefix);
        let info = self.files.info(&key).with_context(|| format!("missing SAM3 tensor {key}"))?;
        ensure!(info.shape == shape, "{key}: shape {:?}, expected {shape:?}", info.shape);
        let values = self.files.f32(&key)?;
        ensure!(values.len() == shape.iter().product::<usize>(), "{key}: wrong number of values");
        Ok(values)
    }

    pub fn bias(&self, name: &str, width: usize) -> Result<Vec<f32>> {
        self.tensor(&format!("{name}.bias"), &[width])
    }

    pub fn linear(&self, name: &str, input: usize, output: usize) -> Result<Linear> {
        let w = self.tensor(&format!("{name}.weight"), &[output, input])?;
        Linear::from_f32(&w, output, input, Some(self.bias(name, output)?))
    }

    pub fn conv(&self, name: &str, input: usize, output: usize, k: usize, bias: bool) -> Result<Conv> {
        let w = self.tensor(&format!("{name}.weight"), &[output, input, k, k])?;
        let b = bias.then(|| self.bias(name, output)).transpose()?;
        Conv::from_f32(&w, output, input, k, b)
    }

    pub fn norm(&self, name: &str, width: usize, eps: f32) -> Result<LayerNorm> {
        let w = self.tensor(&format!("{name}.weight"), &[width])?;
        LayerNorm::from_parts(name, w, self.bias(name, width)?, eps)
    }
}

#[derive(Clone, Copy)]
pub(super) enum Activation {
    Gelu,
    QuickGelu,
    Relu,
}

impl Activation {
    pub fn apply(self, x: &mut [f32]) {
        for_chunks(x, 16384, x.len() > 32768, |_, chunk| match self {
            Self::Gelu => chunk.iter_mut().for_each(|v| *v = ops::gelu_erf_f32(*v)),
            Self::QuickGelu => chunk.iter_mut().for_each(|v| *v = ops::quick_gelu(*v)),
            Self::Relu => chunk.iter_mut().for_each(|v| *v = v.max(0.0)),
        });
    }
}

pub(super) struct Mlp {
    layers: Vec<Linear>,
    act: Activation,
}

impl Mlp {
    pub fn ffn(t: &Weights, name: &str, s: Stack) -> Result<Self> {
        Ok(Self {
            layers: vec![
                t.linear(&format!("{name}.fc1"), s.width, s.inner)?,
                t.linear(&format!("{name}.fc2"), s.inner, s.width)?,
            ],
            act: s.act,
        })
    }

    /// Two- and three-layer prediction heads have ReLUs between their projections.
    pub fn head(t: &Weights, name: &str, widths: &[usize]) -> Result<Self> {
        let mut layers = Vec::new();
        for (i, dims) in widths.windows(2).enumerate() {
            let key = if name.ends_with(".layers") {
                format!("{name}.{i}")
            } else {
                format!("{name}.layer{}", i + 1)
            };
            layers.push(t.linear(&key, dims[0], dims[1])?);
        }
        Ok(Self {
            layers,
            act: Activation::Relu,
        })
    }

    pub fn forward(&self, x: &[f32]) -> Vec<f32> {
        let rows = x.len() / self.layers[0].n_in;
        let mut y = self.layers[0].forward(x, rows);
        for next in &self.layers[1..] {
            self.act.apply(&mut y);
            y = next.forward(&y, rows);
        }
        y
    }
}

pub(super) struct Attention {
    q: Linear,
    k: Linear,
    v: Linear,
    out: Linear,
    pub heads: usize,
    pub width: usize,
}

impl Attention {
    pub fn load(t: &Weights, name: &str, width: usize, heads: usize, clip: bool) -> Result<Self> {
        let projection = |key: &str| t.linear(&format!("{name}.{key}_proj"), width, width);
        Ok(Self {
            q: projection("q")?,
            k: projection("k")?,
            v: projection("v")?,
            out: projection(if clip { "out" } else { "o" })?,
            heads,
            width,
        })
    }

    pub fn project(&self, query: &[f32], key: &[f32], value: &[f32]) -> [Vec<f32>; 3] {
        [
            self.q.forward(query, query.len() / self.width),
            self.k.forward(key, key.len() / self.width),
            self.v.forward(value, value.len() / self.width),
        ]
    }

    pub fn finish(&self, x: &[f32]) -> Vec<f32> {
        self.out.forward(x, x.len() / self.width)
    }

    pub fn forward(&self, query: &[f32], key: &[f32], value: &[f32]) -> Vec<f32> {
        let [q, k, v] = self.project(query, key, value);
        let (n, m, dh) = (q.len() / self.width, k.len() / self.width, self.width / self.heads);
        self.finish(&ops::attention_fast_cpu(&q, &k, &v, n, m, self.heads, dh))
    }
}

/// Shared pre-norm residual block of the CLIP text and image towers.
pub(super) struct Block {
    norm1: LayerNorm,
    norm2: LayerNorm,
    attn: Attention,
    mlp: Mlp,
}

impl Block {
    pub fn load(t: &Weights, p: &str, s: Stack, eps: f32, clip: bool) -> Result<Self> {
        let attn = if clip { "self_attn" } else { "attention" };
        Ok(Self {
            norm1: t.norm(&format!("{p}.layer_norm1"), s.width, eps)?,
            norm2: t.norm(&format!("{p}.layer_norm2"), s.width, eps)?,
            attn: Attention::load(t, &format!("{p}.{attn}"), s.width, s.heads, clip)?,
            mlp: Mlp::ffn(t, &format!("{p}.mlp"), s)?,
        })
    }

    pub fn forward(&self, x: &mut [f32], attend: impl FnOnce(&Attention, &[f32]) -> Vec<f32>) {
        let rows = x.len() / self.attn.width;
        let attn = attend(&self.attn, &self.norm1.forward(x, rows));
        add_inplace(x, &attn);
        let mlp = self.mlp.forward(&self.norm2.forward(x, rows));
        add_inplace(x, &mlp);
    }
}

pub(super) fn add(x: &[f32], y: &[f32]) -> Vec<f32> {
    let mut z = x.to_vec();
    add_inplace(&mut z, y);
    z
}

pub(super) fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}
