//! The tensors of a GigaAM checkpoint and the float32 layers built from them.
//!
//! A checkpoint is one of: the Hugging Face repositories' `pytorch_model.bin` (`model.`-prefixed
//! names, the configuration in `config.json`), the v4 repositories' `model.safetensors`, the
//! VAD's `vad.safetensors`, or a CDN `<name>.ckpt` (`torch.save` of `{"cfg": ..., "state_dict":
//! ...}`). [`Weights`] hides the prefix: names are the reference module's own
//! (`encoder.layers.0.self_attn.linear_q.weight`). Everything is read as float32, as the
//! released weights are, and every layer computes in float32 as the reference does on a CPU.

use crate::ggml::{GgmlType, GgufMatrix};
use crate::kernels::{for_chunks, scratch};
use crate::model::{Lin, linear};
use crate::safetensors::ModelFiles;
use anyhow::{Context, Result, bail};
use std::collections::HashMap;
use std::path::Path;

/// A checkpoint's tensors under the reference module's names.
pub struct Weights {
    files: ModelFiles,
    prefix: String,
    /// Tensors made at load (a conversion's tensors the reference keeps another way: values it
    /// stores as metadata, a matrix it splits), under the reference's names, before the files'.
    extra: HashMap<String, (Vec<usize>, Vec<f32>)>,
}

impl Weights {
    /// The tensors of `files`, whose names start with `prefix` (`model.`, `state_dict.` or
    /// nothing) before the reference's.
    pub fn new(files: ModelFiles, prefix: &str) -> Self {
        Self {
            files,
            prefix: prefix.to_string(),
            extra: HashMap::new(),
        }
    }

    /// Adds (or replaces) tensor `name` (the reference's name, without the prefix) of `shape`.
    pub fn insert(&mut self, name: &str, shape: Vec<usize>, data: Vec<f32>) -> Result<()> {
        if shape.iter().product::<usize>() != data.len() {
            bail!("tensor {name}: {} values for shape {shape:?}", data.len());
        }
        self.extra.insert(name.to_string(), (shape, data));
        Ok(())
    }

    /// The tensors of `files` with the prefix found from where `encoder.` tensors are.
    pub fn detect(files: ModelFiles) -> Result<Self> {
        for p in ["", "model.", "state_dict.", "model.model.", "gigaam."] {
            if files.names().any(|n| n.strip_prefix(p).is_some_and(|r| r.starts_with("encoder."))) {
                return Ok(Self::new(files, p));
            }
        }
        bail!("no encoder.* tensors in the checkpoint: not a GigaAM model")
    }

    /// Opens a checkpoint file (`pytorch_model.bin`, `model.safetensors`, `<name>.ckpt`).
    pub fn open_file(path: &Path) -> Result<Self> {
        Self::detect(ModelFiles::open_file(path, true).with_context(|| path.display().to_string())?)
    }

    /// Opens the checkpoint of a directory (`model.safetensors` or `pytorch_model.bin`).
    pub fn open_dir(dir: &Path) -> Result<Self> {
        Self::detect(ModelFiles::open(dir, true)?)
    }

    /// The checkpoint's files (names with the prefix).
    pub fn files(&self) -> &ModelFiles {
        &self.files
    }

    pub fn prefix(&self) -> &str {
        &self.prefix
    }

    fn full(&self, name: &str) -> String {
        format!("{}{name}", self.prefix)
    }

    pub fn has(&self, name: &str) -> bool {
        self.extra.contains_key(name) || self.files.has(&self.full(name))
    }

    /// The names (without the prefix) of the tensors.
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.extra.keys().map(String::as_str).chain(
            self.files
                .names()
                .filter_map(|n| n.strip_prefix(self.prefix.as_str()))
                .filter(|n| !self.extra.contains_key(*n)),
        )
    }

    pub fn shape(&self, name: &str) -> Result<Vec<usize>> {
        if let Some((s, _)) = self.extra.get(name) {
            return Ok(s.clone());
        }
        Ok(self
            .files
            .info(&self.full(name))
            .with_context(|| format!("missing tensor {name}"))?
            .shape
            .clone())
    }

    /// Tensor `name` as float32, whatever its float type (a GGUF block type dequantized).
    pub fn f32(&self, name: &str) -> Result<Vec<f32>> {
        if let Some((_, d)) = self.extra.get(name) {
            return Ok(d.clone());
        }
        self.files.f32(&self.full(name))
    }

    /// [`Self::f32`] checking the shape.
    pub fn f32_shaped(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
        let s = self.shape(name)?;
        if s != shape {
            bail!("tensor {name} has shape {s:?}, expected {shape:?}");
        }
        self.f32(name)
    }

    /// `name` checked to hold `n` values, whatever its shape (`[n, k, 1]` convolutions).
    pub fn f32_n(&self, name: &str, n: usize) -> Result<Vec<f32>> {
        let s = self.shape(name)?;
        if s.iter().product::<usize>() != n {
            bail!("tensor {name} has shape {s:?}, expected {n} values");
        }
        self.f32(name)
    }

    /// The linear layer `{name}.weight` (`[n_out, n_in]`, or a `[n_out, n_in, 1]` pointwise
    /// convolution) with `{name}.bias` when there is one.
    pub fn dense(&self, name: &str, n_out: usize, n_in: usize) -> Result<Dense> {
        let w = self.f32_n(&format!("{name}.weight"), n_out * n_in)?;
        let bn = format!("{name}.bias");
        let b = if self.has(&bn) { Some(self.f32_n(&bn, n_out)?) } else { None };
        Dense::new(&w, b, n_out, n_in)
    }

    /// A LayerNorm (`{name}.weight`, `{name}.bias`), epsilon 1e-5.
    pub fn layer_norm(&self, name: &str, n: usize) -> Result<LayerNorm> {
        Ok(LayerNorm {
            w: self.f32_n(&format!("{name}.weight"), n)?,
            b: self.f32_n(&format!("{name}.bias"), n)?,
            eps: 1e-5,
        })
    }
}

/// A float32 linear map `[rows, n_in] -> [rows, n_out]` with an optional bias.
pub struct Dense {
    w: Lin<'static>,
    b: Option<Vec<f32>>,
    pub n_out: usize,
    pub n_in: usize,
}

impl Dense {
    pub fn new(w: &[f32], b: Option<Vec<f32>>, n_out: usize, n_in: usize) -> Result<Self> {
        if w.len() != n_out * n_in || b.as_ref().is_some_and(|b| b.len() != n_out) {
            bail!("weight of {} values, expected {n_out} x {n_in}", w.len());
        }
        let bytes: Vec<u8> = w.iter().flat_map(|v| v.to_le_bytes()).collect();
        Ok(Self {
            w: Lin::gguf(GgufMatrix::from_bytes(GgmlType::F32, &bytes, n_out, n_in)?),
            b,
            n_out,
            n_in,
        })
    }

    pub fn bias(&self) -> Option<&[f32]> {
        self.b.as_deref()
    }

    /// `x` `[rows, n_in]` into `y` `[rows, n_out]`.
    pub fn forward_into(&self, x: &[f32], rows: usize, y: &mut [f32]) {
        if rows == 0 {
            return;
        }
        let (ni, no) = (self.n_in, self.n_out);
        linear(&self.w, no, ni, &x[..rows * ni], rows, &mut y[..rows * no]);
        if let Some(b) = &self.b {
            for_chunks(&mut y[..rows * no], no, rows * no > 65536, |_, r| {
                for (v, &bb) in r.iter_mut().zip(b) {
                    *v += bb;
                }
            });
        }
    }

    /// `x` `[rows, n_in]` mapped to `[rows, n_out]`.
    pub fn forward(&self, x: &[f32], rows: usize) -> Vec<f32> {
        let mut y = scratch(rows * self.n_out);
        self.forward_into(x, rows, &mut y);
        y
    }
}

/// A LayerNorm over rows.
#[derive(Clone, Debug)]
pub struct LayerNorm {
    pub w: Vec<f32>,
    pub b: Vec<f32>,
    pub eps: f32,
}

impl LayerNorm {
    /// Normalizes each row of `x` (rows of `w.len()` values) in place.
    pub fn forward_inplace(&self, x: &mut [f32]) {
        let n = self.w.len();
        for_chunks(x, n, x.len() > 64 * n, |_, r| {
            let mean = r.iter().sum::<f32>() / n as f32;
            let var = r.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n as f32;
            let inv = 1.0 / (var + self.eps).sqrt();
            for ((v, &wi), &bi) in r.iter_mut().zip(&self.w).zip(&self.b) {
                *v = (*v - mean) * inv * wi + bi;
            }
        });
    }

    /// The normalized copy of `x`.
    pub fn forward(&self, x: &[f32]) -> Vec<f32> {
        let mut y = x.to_vec();
        self.forward_inplace(&mut y);
        y
    }
}

/// `SiLU`.
#[inline]
pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// The logistic sigmoid.
#[inline]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// `log_softmax` of a row, in place.
pub fn log_softmax_inplace(x: &mut [f32]) {
    let m = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let s = x.iter().map(|v| (v - m).exp()).sum::<f32>().ln();
    for v in x.iter_mut() {
        *v = *v - m - s;
    }
}

/// The index of the first largest value (as `torch.argmax`).
pub fn argmax(x: &[f32]) -> usize {
    let mut best = 0;
    for (i, &v) in x.iter().enumerate() {
        if v > x[best] {
            best = i;
        }
    }
    best
}
