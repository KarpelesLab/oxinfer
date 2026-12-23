//! GLM-5.4's loop (transformers' `GlmLoopTextModel`, `glm_loop`): the decoder layers are a
//! prelude, a region run `cycles` times and a coda. What the loop adds to GLM-5.3's layers
//! ([`super`]):
//!
//! - The execution schedule: layers `0..prelude`, then `prelude..prelude + layers` once per
//!   cycle, then the coda: 106 executed layers ("slots") of the 78 the checkpoint has. Each slot
//!   has a latent cache of its own (the reference's cache has one bank per slot).
//! - Damp gates: entering cycle `c`, with `x` the residual stream, `beta = sigmoid(w_c .
//!   rmsnorm(x) + b_c)` per token (a norm without weight, PyTorch's default epsilon for the
//!   checkpoint's dtype); leaving it, `x <- x + beta (y - x)` with `y` what the cycle's layers
//!   made of `x`.
//! - Later cycles' attention: cycle 0's top-k choice of the same layer, over cycle 0's latent
//!   cache of that layer, and the cycle's own keys within the last `window` positions (the
//!   query's included), in one softmax (a position in both is counted twice, as the reference
//!   concatenates the two banks). Later cycles run no indexer and change no choice: the coda
//!   goes on from the choice cycle 0's last layer left.

use anyhow::{Result, bail};
use serde_json::Value;

/// The loop of a `glm_loop` checkpoint.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct LoopConfig {
    /// Layers before the looped region.
    pub prelude: usize,
    /// Layers of the looped region.
    pub layers: usize,
    /// Runs of the looped region (at least 2).
    pub cycles: usize,
    /// Layers after it.
    pub coda: usize,
    /// How many of their own latest positions later cycles attend to (the query's included).
    pub window: usize,
    /// The damp gates' RMS epsilon: `torch.finfo(dtype).eps` of the checkpoint's dtype.
    pub gate_eps: f64,
}

impl LoopConfig {
    /// From a text config (`t`) whose model type is `glm_loop`; `n` its `num_hidden_layers`.
    pub(crate) fn from_json(t: &Value, root: &Value, n: usize) -> Result<Self> {
        let opt = |k: &str, d: usize| t.get(k).and_then(Value::as_u64).map_or(d, |v| v as usize);
        let c = LoopConfig {
            prelude: opt("loop_prelude_layers", 26),
            layers: opt("loop_layers", 28),
            cycles: opt("loop_cycles", 2),
            coda: opt("loop_coda_layers", 24),
            window: opt("loop_swa_window", 128),
            gate_eps: dtype_eps(
                t.get("dtype")
                    .or_else(|| t.get("torch_dtype"))
                    .or_else(|| root.get("dtype"))
                    .or_else(|| root.get("torch_dtype"))
                    .and_then(Value::as_str)
                    .unwrap_or("bfloat16"),
            )?,
        };
        if c.prelude + c.layers + c.coda != n {
            bail!(
                "GLM-5.4: the loop's regions ({} + {} + {}) are not the {n} layers",
                c.prelude,
                c.layers,
                c.coda
            );
        }
        if c.cycles < 2 || c.layers == 0 || c.window == 0 {
            bail!("GLM-5.4: a loop needs at least 2 cycles of at least one layer and a window");
        }
        Ok(c)
    }

    /// The layers run: `(layer, cycle)` per slot.
    pub fn schedule(&self) -> Vec<(usize, usize)> {
        let mut v: Vec<(usize, usize)> = (0..self.prelude).map(|l| (l, 0)).collect();
        for c in 0..self.cycles {
            v.extend((self.prelude..self.prelude + self.layers).map(|l| (l, c)));
        }
        v.extend((self.prelude + self.layers..self.prelude + self.layers + self.coda).map(|l| (l, 0)));
        v
    }

    /// The looped region's layers.
    pub fn region(&self) -> std::ops::Range<usize> {
        self.prelude..self.prelude + self.layers
    }

    /// The executed layers (slots).
    pub fn slots(&self) -> usize {
        self.prelude + self.cycles * self.layers + self.coda
    }
}

/// `torch.finfo(dtype).eps` (what `F.rms_norm` adds without an epsilon).
fn dtype_eps(dtype: &str) -> Result<f64> {
    Ok(match dtype {
        "bfloat16" | "bf16" => 2f64.powi(-7),
        "float16" | "fp16" | "half" => 2f64.powi(-10),
        "float32" | "fp32" | "float" => 2f64.powi(-23),
        other => bail!("GLM-5.4: unknown dtype {other:?}"),
    })
}

/// One damp gate: `Linear(hidden, 1)`.
pub(crate) struct DampGate {
    pub w: Vec<f32>,
    pub b: f32,
}

impl DampGate {
    /// `sigmoid(w . rmsnorm(x) + b)` for each row of `x` (`[t, h]`).
    pub fn beta(&self, x: &[f32], h: usize, eps: f32) -> Vec<f32> {
        x.chunks(h)
            .map(|r| {
                let ms = r.iter().map(|v| v * v).sum::<f32>() / h as f32;
                let inv = 1.0 / (ms + eps).sqrt();
                let z = r.iter().zip(&self.w).map(|(v, w)| v * inv * w).sum::<f32>() + self.b;
                1.0 / (1.0 + (-z).exp())
            })
            .collect()
    }
}

/// `x <- x0 + beta (x - x0)` per token (rows of `h`).
pub(crate) fn damp(x: &mut [f32], x0: &[f32], beta: &[f32], h: usize) {
    for ((r, r0), &b) in x.chunks_mut(h).zip(x0.chunks(h)).zip(beta) {
        for (v, &v0) in r.iter_mut().zip(r0) {
            *v = v0 + b * (*v - v0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn release_schedule() {
        let t = serde_json::json!({"loop_prelude_layers": 26, "loop_layers": 28, "loop_cycles": 2,
            "loop_coda_layers": 24, "loop_swa_window": 128, "dtype": "bfloat16"});
        let c = LoopConfig::from_json(&t, &Value::Null, 78).unwrap();
        let s = c.schedule();
        assert_eq!((s.len(), c.slots()), (106, 106));
        assert_eq!(
            (s[25], s[26], s[53], s[54], s[81], s[82]),
            ((25, 0), (26, 0), (53, 0), (26, 1), (53, 1), (54, 0))
        );
        assert_eq!(c.gate_eps, 0.0078125);
        assert!(LoopConfig::from_json(&t, &Value::Null, 77).is_err());
    }
}
