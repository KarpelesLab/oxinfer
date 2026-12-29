//! GigaAM-Multilingual-v2's language conditioning (ported from the reference's
//! `gigaam/language.py`, MIT): a table of language embeddings (slot 0 is `auto`, the model's own
//! language-agnostic slot; slots 1.. the 21 languages in the config's order), mixed by a tag
//! (`ru`, `ru-en` for an even mix, a JSON list or a JSON object of weights), then a FiLM on every
//! fourth layer of the encoder (`hidden * (1 + gamma) + beta`, both projected from the
//! embedding) and a late fusion of the encoder's output (`encoded + MLP([encoded, embedding])`).
//!
//! There is no language detection: `auto` (the default when the config names no `default_tag`)
//! is a trained slot, and the model transcribes whatever language it hears with it.

use super::zapformer::{Linear, tensor};
use crate::kernels::for_chunks;
use crate::safetensors::ModelFiles;
use anyhow::{Context, Result, bail, ensure};
use serde_json::Value;
use std::collections::BTreeMap;

/// The embedding chosen for a request.
#[derive(Clone, Debug, PartialEq)]
pub struct LanguageConditioning {
    /// The normalized slot weights (`[num_slots]`).
    pub weights: Vec<f32>,
    /// `weights @ table` (`[embedding_dim]`).
    pub embedding: Vec<f32>,
}

/// The per-layer FiLM projections (the reference's `LanguageFiLM`).
pub struct Film {
    projections: BTreeMap<usize, Linear>,
}

impl Film {
    /// `hidden * (1 + gamma) + beta` on the rows of `x` when `layer` has a projection.
    pub fn apply(&self, x: &mut [f32], layer: usize, embedding: &[f32]) {
        let Some(p) = self.projections.get(&layer) else {
            return;
        };
        let w = p.n_out / 2;
        let gb = p.forward(embedding, 1);
        let (gamma, beta) = gb.split_at(w);
        for_chunks(x, w * 16, x.len() > w * 64, |_, r| {
            for row in r.chunks_mut(w) {
                for ((v, &g), &b) in row.iter_mut().zip(gamma).zip(beta) {
                    *v = *v * (1.0 + g) + b;
                }
            }
        });
    }

    /// The layers with a projection.
    pub fn layers(&self) -> Vec<usize> {
        self.projections.keys().copied().collect()
    }
}

/// The late fusion of the encoder's output (the reference's `LanguageLateFusion`, a two-layer
/// ReLU MLP of `[frame, embedding]`).
pub struct LateFusion {
    l1: Linear,
    l2: Linear,
}

impl LateFusion {
    /// Adds the fusion to `encoded` (`[t, d]`).
    pub fn apply(&self, encoded: &mut [f32], embedding: &[f32]) {
        let d = self.l2.n_out;
        let t = encoded.len() / d;
        let e = embedding.len();
        let mut joined = vec![0f32; t * (d + e)];
        for_chunks(&mut joined, d + e, t > 64, |i, r| {
            r[..d].copy_from_slice(&encoded[i * d..(i + 1) * d]);
            r[d..].copy_from_slice(embedding);
        });
        let mut h = self.l1.forward(&joined, t);
        for v in h.iter_mut() {
            *v = v.max(0.0);
        }
        let o = self.l2.forward(&h, t);
        for (a, b) in encoded.iter_mut().zip(&o) {
            *a += b;
        }
    }
}

/// The language table and the late fusion (the encoder holds the FiLM).
pub struct Languages {
    /// The language codes of slots 1.., in order.
    pub languages: Vec<String>,
    table: Vec<f32>,
    slots: usize,
    dim: usize,
    default: String,
    fusion: Option<LateFusion>,
}

/// The FiLM's layers: `every_n` (every n-th layer, from layer n - 1), `all` or `custom`.
fn film_layers(film: &Value, n_layers: usize) -> Result<Vec<usize>> {
    let every = film.get("every_n").and_then(Value::as_u64).unwrap_or(4) as usize;
    Ok(match film.get("placement").and_then(Value::as_str).unwrap_or("every_n") {
        "custom" => film
            .get("layers")
            .and_then(Value::as_array)
            .context("language_conditioning.film.layers")?
            .iter()
            .map(|v| v.as_u64().map(|x| x as usize).context("language_conditioning.film.layers"))
            .collect::<Result<_>>()?,
        "all" => (0..n_layers).collect(),
        _ => {
            ensure!(every > 0, "language_conditioning.film.every_n is 0");
            (every - 1..n_layers).step_by(every).collect()
        }
    })
}

fn enabled(v: Option<&Value>) -> bool {
    v.and_then(|f| f.get("enabled")).and_then(Value::as_bool).unwrap_or(false)
}

impl Languages {
    /// The conditioning of a config's `language_conditioning` section, None when neither the
    /// FiLM nor the late fusion is enabled. `p` is the model's prefix (`model.`), `layer_dims`
    /// the encoder's layer widths, `enc_hidden` its output width.
    pub fn load(
        files: &ModelFiles,
        p: &str,
        cfg: Option<&Value>,
        layer_dims: &[usize],
        enc_hidden: usize,
    ) -> Result<Option<(Self, Option<Film>)>> {
        let Some(c) = cfg.filter(|c| !c.is_null()) else {
            return Ok(None);
        };
        let (film_on, fusion_on) = (enabled(c.get("film")), enabled(c.get("late_fusion")));
        if !film_on && !fusion_on {
            return Ok(None);
        }
        let languages: Vec<String> = c
            .get("languages")
            .and_then(Value::as_array)
            .context("language_conditioning.languages")?
            .iter()
            .map(|v| v.as_str().map(str::to_string).context("language_conditioning.languages"))
            .collect::<Result<_>>()?;
        let slots = c
            .get("num_slots")
            .and_then(Value::as_u64)
            .context("language_conditioning.num_slots")? as usize;
        let dim = c
            .get("embedding_dim")
            .and_then(Value::as_u64)
            .context("language_conditioning.embedding_dim")? as usize;
        ensure!(languages.len() < slots, "{} languages for {slots} slots", languages.len());
        let table = tensor(files, &format!("{p}language_embedding.weight"), slots * dim)?;
        let film = if film_on {
            let mut projections = BTreeMap::new();
            for l in film_layers(&c["film"], layer_dims.len())? {
                ensure!(l < layer_dims.len(), "FiLM layer {l} of {} layers", layer_dims.len());
                let w = layer_dims[l];
                projections.insert(
                    l,
                    Linear::load(files, &format!("{p}encoder.language_film.projections.{l}"), 2 * w, dim, true)?,
                );
            }
            Some(Film { projections })
        } else {
            None
        };
        let fusion = if fusion_on {
            let f = &c["late_fusion"];
            if let Some(kind) = f.get("fusion").and_then(Value::as_str) {
                ensure!(kind == "mlp", "language late fusion {kind:?} (only mlp)");
            }
            if let Some(a) = f.get("activation").and_then(Value::as_str) {
                ensure!(a == "relu", "language late fusion activation {a:?} (only relu)");
            }
            let hidden = f.get("hidden").and_then(Value::as_u64).unwrap_or(2048) as usize;
            Some(LateFusion {
                l1: Linear::load(files, &format!("{p}language_fusion.kernel.0"), hidden, enc_hidden + dim, true)?,
                l2: Linear::load(files, &format!("{p}language_fusion.kernel.3"), enc_hidden, hidden, true)?,
            })
        } else {
            None
        };
        let default = c.get("default_tag").and_then(Value::as_str).unwrap_or("auto").to_string();
        Ok(Some((
            Self {
                languages,
                table,
                slots,
                dim,
                default,
                fusion,
            },
            film,
        )))
    }

    fn slot(&self, code: &str) -> Result<usize> {
        let code = code.trim().to_lowercase();
        let code = if code == "kz" { "kk".to_string() } else { code };
        if code == "auto" {
            return Ok(0);
        }
        match self.languages.iter().position(|l| *l == code) {
            Some(i) => Ok(i + 1),
            None => bail!("language {code:?} is not one of the model's: auto, {}", self.languages.join(", ")),
        }
    }

    /// The slot weights of a tag (the reference's `LanguageEmbedding._vector`): a code (`ru`),
    /// codes joined by `-` (an even mix), a JSON list of such, or a JSON object of weights;
    /// None for the default (`auto` unless the config names one).
    pub fn weights(&self, tag: Option<&str>) -> Result<Vec<f32>> {
        let tag = tag.map(str::trim).filter(|t| !t.is_empty()).unwrap_or(&self.default);
        let mut v = vec![0f32; self.slots];
        let mut add_codes = |s: &str| -> Result<()> {
            // Each code once at weight 1 (the reference builds a dict of codes).
            let mut seen: Vec<&str> = Vec::new();
            let lower = s.trim().to_lowercase();
            for code in lower.split('-') {
                if !seen.contains(&code) {
                    seen.push(code);
                    v[self.slot(code)?] += 1.0;
                }
            }
            Ok(())
        };
        if tag.starts_with('{') {
            let m: serde_json::Map<String, Value> = serde_json::from_str(tag).context("language: a JSON object of weights")?;
            for (code, w) in m {
                let w = w.as_f64().with_context(|| format!("language weight of {code:?}"))?;
                v[self.slot(&code)?] += w as f32;
            }
        } else if tag.starts_with('[') {
            let list: Vec<String> = serde_json::from_str(tag).context("language: a JSON list of codes")?;
            // The reference's dict of every code of every entry, at weight 1.
            let joined = list.iter().map(|s| s.trim().to_lowercase()).collect::<Vec<_>>().join("-");
            add_codes(&joined)?;
        } else {
            add_codes(tag)?;
        }
        let sum: f32 = v.iter().sum();
        ensure!(sum != 0.0, "language {tag:?}: the weights sum to 0");
        Ok(v.iter().map(|x| x / sum).collect())
    }

    /// The conditioning of a tag ([`Self::weights`]).
    pub fn condition(&self, tag: Option<&str>) -> Result<LanguageConditioning> {
        let weights = self.weights(tag)?;
        let mut embedding = vec![0f32; self.dim];
        for (s, &w) in weights.iter().enumerate() {
            if w != 0.0 {
                for (e, &t) in embedding.iter_mut().zip(&self.table[s * self.dim..(s + 1) * self.dim]) {
                    *e += w * t;
                }
            }
        }
        Ok(LanguageConditioning { weights, embedding })
    }

    /// The late fusion of the encoder's output `[t, d]`, if the model has one.
    pub fn fuse(&self, encoded: &mut [f32], cond: &LanguageConditioning) {
        if let Some(f) = &self.fusion {
            f.apply(encoded, &cond.embedding);
        }
    }

    pub fn has_fusion(&self) -> bool {
        self.fusion.is_some()
    }
}
