//! Layers shared by LTX-2.5's transformer and its text connectors (`ltx_core.model.transformer`):
//! linear layers with biases, the "split" rotary embedding over fractional positions, attention
//! with an RMS norm over all heads' queries / keys and an optional per-head sigmoid gate, the
//! GELU (tanh) feed-forward, and the PixArt-alpha timestep embedder.

use crate::kernels::{for_chunks, gelu_tanh, rmsnorm_f32w_rows_inplace};
use crate::minimax_h3::dit::DLin;
use crate::safetensors::ModelFiles;
use anyhow::{Result, bail};

/// `y = W x + b` for several layers over one input (one fused matmul call).
pub(crate) fn lins(ls: &[&DLin], x: &[f32], t: usize) -> Vec<Vec<f32>> {
    let n_in = ls[0].n_in;
    let mut ys: Vec<Vec<f32>> = ls.iter().map(|l| vec![0f32; t * l.n_out]).collect();
    {
        let mut jobs: Vec<(&crate::model::Lin, usize, &mut [f32])> =
            ls.iter().zip(ys.iter_mut()).map(|(l, y)| (&l.w, l.n_out, &mut y[..])).collect();
        crate::model::linear_multi(&mut jobs, n_in, x, t);
    }
    for (l, y) in ls.iter().zip(ys.iter_mut()) {
        if let Some(b) = &l.b {
            add_bias(y, b);
        }
    }
    ys
}

pub(crate) fn add_bias(y: &mut [f32], b: &[f32]) {
    let n = b.len();
    for_chunks(y, n, y.len() > 8 * n, |_, r| r.iter_mut().zip(b).for_each(|(v, &bv)| *v += bv));
}

/// Root-mean-square normalization of every `n`-wide row without a weight
/// (`torch.nn.functional.rms_norm`).
pub(crate) fn rms_rows(x: &[f32], n: usize, eps: f32) -> Vec<f32> {
    let mut y = x.to_vec();
    rms_rows_inplace(&mut y, n, eps);
    y
}

pub(crate) fn rms_rows_inplace(x: &mut [f32], n: usize, eps: f32) {
    for_chunks(x, n, x.len() > 8 * n, |_, r| {
        let ss = r.iter().map(|v| v * v).sum::<f32>() / n as f32;
        let s = 1.0 / (ss + eps).sqrt();
        r.iter_mut().for_each(|v| *v *= s);
    });
}

/// Rotary tables of a sequence: per token `inner / 2` cosines and sines (head `h` reads
/// `[h * hd / 2, (h + 1) * hd / 2)`).
pub struct Rope {
    pub cos: Vec<f32>,
    pub sin: Vec<f32>,
    pub half: usize,
}

/// `generate_freq_grid_np`: `theta ^ linspace(0, 1, inner / (2 dims)) * pi / 2`, in float64 then
/// float32.
pub(crate) fn freq_grid(theta: f64, dims: usize, inner: usize) -> Vec<f32> {
    let n = inner / (2 * dims);
    (0..n)
        .map(|i| {
            let e = if n == 1 { 0.0 } else { i as f64 / (n - 1) as f64 };
            (theta.powf(e) * std::f64::consts::FRAC_PI_2) as f32
        })
        .collect()
}

impl Rope {
    /// `precompute_freqs_cis` with the split layout: `frac` holds per token one fractional
    /// position per axis (`position / max_pos`), the angles of frequency `j` and axis `d` at
    /// `j * dims + d` after `inner / 2 - n_freq * dims` padding entries (cos 1, sin 0).
    pub fn new(frac: &[f32], dims: usize, inner: usize, theta: f64) -> Self {
        let grid = freq_grid(theta, dims, inner);
        let half = inner / 2;
        let n_tok = frac.len() / dims;
        let pad = half - grid.len() * dims;
        let mut cos = vec![1f32; n_tok * half];
        let mut sin = vec![0f32; n_tok * half];
        for t in 0..n_tok {
            let f = &frac[t * dims..(t + 1) * dims];
            let (c, s) = (&mut cos[t * half..(t + 1) * half], &mut sin[t * half..(t + 1) * half]);
            for (j, &g) in grid.iter().enumerate() {
                for d in 0..dims {
                    let a = g * (f[d] * 2.0 - 1.0);
                    c[pad + j * dims + d] = a.cos();
                    s[pad + j * dims + d] = a.sin();
                }
            }
        }
        Self { cos, sin, half }
    }

    /// Rotates `x` (`[n, inner]`, heads of `hd`) in place: per head the first half against the
    /// second (`apply_split_rotary_emb`).
    pub fn apply(&self, x: &mut [f32], heads: usize, hd: usize) {
        let inner = heads * hd;
        let h2 = hd / 2;
        debug_assert_eq!(self.half, inner / 2);
        for_chunks(x, inner, x.len() > 8 * inner, |r, row| {
            let (c, s) = (
                &self.cos[r * self.half..(r + 1) * self.half],
                &self.sin[r * self.half..(r + 1) * self.half],
            );
            for h in 0..heads {
                let xh = &mut row[h * hd..(h + 1) * hd];
                let (c, s) = (&c[h * h2..(h + 1) * h2], &s[h * h2..(h + 1) * h2]);
                for i in 0..h2 {
                    let (a, b) = (xh[i], xh[i + h2]);
                    xh[i] = a * c[i] - s[i] * b;
                    xh[i + h2] = b * c[i] + s[i] * a;
                }
            }
        });
    }
}

/// Multi-head attention without a mask, queries in chunks that keep a score matrix under
/// ~512 MB (on the accelerator when one is active, see [`crate::sd::ops::attention`]).
pub(crate) fn attention(q: &[f32], k: &[f32], v: &[f32], tq: usize, tk: usize, heads: usize, hd: usize) -> Vec<f32> {
    let d = heads * hd;
    let chunk = ((1usize << 27) / (tk * heads).max(1)).clamp(64, tq.max(64));
    if chunk >= tq {
        return crate::sd::ops::attention(q, k, v, tq, tk, heads, hd, false);
    }
    let mut out = vec![0f32; tq * d];
    let mut s = 0;
    while s < tq {
        let e = (s + chunk).min(tq);
        let o = crate::sd::ops::attention(&q[s * d..e * d], k, v, e - s, tk, heads, hd, false);
        out[s * d..e * d].copy_from_slice(&o);
        s = e;
    }
    out
}

/// A self-attention mask of the video rows in the block form `build_attention_mask` gives the
/// reference's (`ConditioningItemAttentionStrengthWrapper`: IC-LoRA's
/// `--conditioning-attention-mask` and attention strengths below 1): the clip's rows (group 0),
/// the conditioning rows appended before the first masked item (group 1: full attention with the
/// clip and among themselves), then each item appended from the first masked one on (groups 2,
/// 3, ...: full attention within the item, `weight` of each row with the clip's rows, none with
/// any other conditioning rows). The scores get `ln(mask)` (none where it is 0).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SelfMask {
    pub group: Vec<u32>,
    /// Per row: its weight with the clip's rows (rows of groups 0 and 1: 1).
    pub weight: Vec<f32>,
}

/// The finite stand-in for `ln 0` (the reference's `finfo.min`): no weight after the softmax.
const MASKED: f32 = -1e30;

impl SelfMask {
    /// The mask of `clip` rows followed by conditioning items of `(rows, weights)` (none: no mask
    /// of its own; else one weight per row, or one for all of them), as the reference builds it
    /// item by item; none when no item has weights.
    pub fn build(clip: usize, items: &[(usize, Option<Vec<f32>>)]) -> Option<Self> {
        let first = items.iter().position(|(_, w)| w.is_some())?;
        let mut group = vec![0u32; clip];
        let mut weight = vec![1f32; clip];
        for (i, (n, w)) in items.iter().enumerate() {
            let g = if i < first { 1 } else { 2 + (i - first) as u32 };
            group.extend(std::iter::repeat_n(g, *n));
            match w {
                Some(w) if w.len() == *n => weight.extend_from_slice(w),
                Some(w) => weight.extend(std::iter::repeat_n(w.first().copied().unwrap_or(1.0), *n)),
                None => weight.extend(std::iter::repeat_n(1.0, *n)),
            }
        }
        Some(Self { group, weight })
    }

    /// The mask's value between rows `i` and `j` (tests).
    pub fn value(&self, i: usize, j: usize) -> f32 {
        let (gi, gj) = (self.group[i], self.group[j]);
        if gi == gj || (gi <= 1 && gj <= 1) {
            1.0
        } else if gi == 0 && gj >= 2 {
            self.weight[j]
        } else if gj == 0 && gi >= 2 {
            self.weight[i]
        } else {
            0.0
        }
    }

    /// The rows `keep` (in order) of the mask (a tile's).
    pub fn select(&self, keep: &[usize]) -> Self {
        Self {
            group: keep.iter().map(|&r| self.group[r]).collect(),
            weight: keep.iter().map(|&r| self.weight[r]).collect(),
        }
    }
}

fn ln_mask(w: f32) -> f32 {
    if w > 0.0 { w.max(f32::MIN_POSITIVE).ln() } else { MASKED }
}

/// Self-attention of `n` rows under `m` (`softmax(q k^T / sqrt(hd) + ln mask) v`), by groups of
/// queries: the clip's attend every row with a per-key bias (`ln weight` of the masked items'
/// rows), group 1's the rows of groups 0 and 1, an item's rows the clip's (`ln` of the query's
/// weight: a rank-one bias) and their own.
pub(crate) fn attention_masked(q: &[f32], k: &[f32], v: &[f32], n: usize, heads: usize, hd: usize, m: &SelfMask) -> Vec<f32> {
    let d = heads * hd;
    let mut out = vec![0f32; n * d];
    let gather = |x: &[f32], rows: &[usize]| -> Vec<f32> { rows.iter().flat_map(|&r| x[r * d..(r + 1) * d].iter().copied()).collect() };
    let mut groups: Vec<u32> = m.group.clone();
    groups.sort_unstable();
    groups.dedup();
    for &g in &groups {
        let qrows: Vec<usize> = (0..n).filter(|&r| m.group[r] == g).collect();
        let qg = gather(q, &qrows);
        let o = if g == 0 {
            let kb: Vec<f32> = (0..n).map(|j| if m.group[j] >= 2 { ln_mask(m.weight[j]) } else { 0.0 }).collect();
            crate::sd::ops::attention_bias(&qg, k, v, qrows.len(), n, heads, hd, &vec![1.0; qrows.len()], &kb)
        } else if g == 1 {
            let krows: Vec<usize> = (0..n).filter(|&r| m.group[r] <= 1).collect();
            attention(&qg, &gather(k, &krows), &gather(v, &krows), qrows.len(), krows.len(), heads, hd)
        } else {
            let krows: Vec<usize> = (0..n).filter(|&r| m.group[r] == 0 || m.group[r] == g).collect();
            let qb: Vec<f32> = qrows.iter().map(|&r| ln_mask(m.weight[r])).collect();
            let kb: Vec<f32> = krows.iter().map(|&r| if m.group[r] == 0 { 1.0 } else { 0.0 }).collect();
            crate::sd::ops::attention_bias(
                &qg,
                &gather(k, &krows),
                &gather(v, &krows),
                qrows.len(),
                krows.len(),
                heads,
                hd,
                &qb,
                &kb,
            )
        };
        for (i, &r) in qrows.iter().enumerate() {
            out[r * d..(r + 1) * d].copy_from_slice(&o[i * d..(i + 1) * d]);
        }
    }
    out
}

fn vec_f32(f: &ModelFiles, name: &str, n: usize) -> Result<Vec<f32>> {
    let v = f.f32(name)?;
    if v.len() != n {
        bail!("{name}: {} values, expected {n}", v.len());
    }
    Ok(v)
}

pub(crate) fn table(f: &ModelFiles, name: &str, rows: usize, n: usize) -> Result<Vec<f32>> {
    vec_f32(f, name, rows * n)
}

/// `ltx_core.model.transformer.attention.Attention`.
pub(crate) struct Attn<'a> {
    pub q: DLin<'a>,
    pub k: DLin<'a>,
    pub v: DLin<'a>,
    pub o: DLin<'a>,
    /// `to_gate_logits`: one logit per head from the query input, `2 sigmoid` scales the head.
    pub gate: Option<DLin<'a>>,
    pub qn: Vec<f32>,
    pub kn: Vec<f32>,
    pub heads: usize,
    pub hd: usize,
    pub eps: f32,
}

impl<'a> Attn<'a> {
    #[allow(clippy::too_many_arguments)]
    pub fn load(f: &'a ModelFiles, p: &str, q_dim: usize, ctx_dim: usize, heads: usize, hd: usize, eps: f32) -> Result<Self> {
        let inner = heads * hd;
        let gate_name = format!("{p}.to_gate_logits");
        let gate = if f.has(&format!("{gate_name}.weight")) {
            Some(DLin::load(f, &gate_name, heads, q_dim, true)?)
        } else {
            None
        };
        Ok(Self {
            q: DLin::load(f, &format!("{p}.to_q"), inner, q_dim, true)?,
            k: DLin::load(f, &format!("{p}.to_k"), inner, ctx_dim, true)?,
            v: DLin::load(f, &format!("{p}.to_v"), inner, ctx_dim, true)?,
            o: DLin::load(f, &format!("{p}.to_out.0"), q_dim, inner, true)?,
            gate,
            qn: vec_f32(f, &format!("{p}.q_norm.weight"), inner)?,
            kn: vec_f32(f, &format!("{p}.k_norm.weight"), inner)?,
            heads,
            hd,
            eps,
        })
    }

    /// Attention of `x` (`[n, q_dim]`) over `ctx` (`[nk, ctx_dim]`; none: self-attention), the
    /// queries rotated by `pe` and the keys by `k_pe` (else `pe`).
    pub fn forward(&self, x: &[f32], n: usize, ctx: Option<(&[f32], usize)>, pe: Option<&Rope>, k_pe: Option<&Rope>) -> Vec<f32> {
        self.forward_masked(x, n, ctx, pe, k_pe, None)
    }

    /// [`Self::forward`] with a self-attention mask (`ctx` none).
    pub fn forward_masked(
        &self,
        x: &[f32],
        n: usize,
        ctx: Option<(&[f32], usize)>,
        pe: Option<&Rope>,
        k_pe: Option<&Rope>,
        mask: Option<&SelfMask>,
    ) -> Vec<f32> {
        let inner = self.heads * self.hd;
        let (mut q, mut k, v, nk) = match ctx {
            None => {
                let mut ys = lins(&[&self.q, &self.k, &self.v], x, n);
                let v = ys.pop().unwrap();
                let k = ys.pop().unwrap();
                (ys.pop().unwrap(), k, v, n)
            }
            Some((c, nk)) => {
                let q = self.q.forward(x, n);
                let mut ys = lins(&[&self.k, &self.v], c, nk);
                let v = ys.pop().unwrap();
                (q, ys.pop().unwrap(), v, nk)
            }
        };
        rmsnorm_f32w_rows_inplace(&mut q, inner, &self.qn, self.eps);
        rmsnorm_f32w_rows_inplace(&mut k, inner, &self.kn, self.eps);
        if let Some(pe) = pe {
            pe.apply(&mut q, self.heads, self.hd);
            k_pe.unwrap_or(pe).apply(&mut k, self.heads, self.hd);
        }
        let mut out = match mask {
            Some(m) if ctx.is_none() => attention_masked(&q, &k, &v, n, self.heads, self.hd, m),
            _ => attention(&q, &k, &v, n, nk, self.heads, self.hd),
        };
        drop((q, k, v));
        if let Some(g) = &self.gate {
            let logits = g.forward(x, n);
            let (heads, hd) = (self.heads, self.hd);
            for_chunks(&mut out, inner, n > 8, |r, row| {
                for h in 0..heads {
                    let s = 2.0 / (1.0 + (-logits[r * heads + h]).exp());
                    row[h * hd..(h + 1) * hd].iter_mut().for_each(|v| *v *= s);
                }
            });
        }
        self.o.forward(&out, n)
    }

    /// The attention skipped (STG's perturbation, `all_perturbed`): the value projection of `x`
    /// straight through the output projection, no per-head gate.
    pub fn passthrough(&self, x: &[f32], n: usize) -> Vec<f32> {
        let v = self.v.forward(x, n);
        self.o.forward(&v, n)
    }
}

/// `FeedForward`: GELU (tanh) between two linear layers (`ff.net.0.proj`, `ff.net.2`).
pub(crate) struct Ff<'a> {
    pub up: DLin<'a>,
    pub down: DLin<'a>,
}

impl<'a> Ff<'a> {
    pub fn load(f: &'a ModelFiles, p: &str, dim: usize, inner: usize) -> Result<Self> {
        let bias = f.has(&format!("{p}.net.0.proj.bias"));
        Ok(Self {
            up: DLin::load(f, &format!("{p}.net.0.proj"), inner, dim, bias)?,
            down: DLin::load(f, &format!("{p}.net.2"), dim, inner, bias)?,
        })
    }

    pub fn forward(&self, x: &[f32], n: usize) -> Vec<f32> {
        let mut h = self.up.forward(x, n);
        let w = self.up.n_out;
        for_chunks(&mut h, w, n > 1, |_, r| r.iter_mut().for_each(|v| *v = gelu_tanh(*v)));
        self.down.forward(&h, n)
    }
}

/// `get_timestep_embedding(t, 256, flip_sin_to_cos=True, downscale_freq_shift=0)`: `[cos | sin]`.
pub(crate) fn timestep_sinusoid(t: f32) -> Vec<f32> {
    let half = 128usize;
    let l = -(10000f64.ln() as f32);
    let mut out = vec![0f32; 2 * half];
    for i in 0..half {
        let e = (l * i as f32 / half as f32).exp();
        let a = t * e;
        out[i] = a.cos();
        out[half + i] = a.sin();
    }
    out
}

/// [`timestep_sinusoid`] in float64 (`get_timestep_embedding` of a float64 timestep), rounded
/// to float32 at the end.
pub(crate) fn timestep_sinusoid64(t: f64) -> Vec<f32> {
    let half = 128usize;
    let l = -10000f64.ln();
    let mut out = vec![0f32; 2 * half];
    for i in 0..half {
        let a = t * (l * i as f64 / half as f64).exp();
        out[i] = a.cos() as f32;
        out[half + i] = a.sin() as f32;
    }
    out
}

/// `AdaLayerNormSingle`: the timestep embedder (`emb.timestep_embedder.linear_1` / `_2`) and the
/// modulation projection (`linear`) of its SiLU.
pub(crate) struct AdaSingle<'a> {
    pub l1: DLin<'a>,
    pub l2: DLin<'a>,
    pub lin: DLin<'a>,
}

impl<'a> AdaSingle<'a> {
    pub fn load(f: &'a ModelFiles, p: &str, dim: usize, coeff: usize) -> Result<Self> {
        Ok(Self {
            l1: DLin::load(f, &format!("{p}.emb.timestep_embedder.linear_1"), dim, 256, true)?,
            l2: DLin::load(f, &format!("{p}.emb.timestep_embedder.linear_2"), dim, dim, true)?,
            lin: DLin::load(f, &format!("{p}.linear"), coeff * dim, dim, true)?,
        })
    }

    /// `(modulation, embedded timestep)` of timestep `t` (already times the multiplier).
    pub fn forward(&self, t: f32) -> (Vec<f32>, Vec<f32>) {
        self.forward_sinusoid(&timestep_sinusoid(t))
    }

    /// [`Self::forward`] of a float64 timestep (the reference's sinusoid is then float64: the
    /// res2s midpoints' sigmas).
    pub fn forward64(&self, t: f64) -> (Vec<f32>, Vec<f32>) {
        self.forward_sinusoid(&timestep_sinusoid64(t))
    }

    fn forward_sinusoid(&self, s: &[f32]) -> (Vec<f32>, Vec<f32>) {
        let mut h = self.l1.forward(s, 1);
        h.iter_mut().for_each(|v| *v = crate::sd::ops::silu(*v));
        let emb = self.l2.forward(&h, 1);
        let act: Vec<f32> = emb.iter().map(|&v| crate::sd::ops::silu(v)).collect();
        (self.lin.forward(&act, 1), emb)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The masked attention by groups against the dense form: softmax of the scaled scores plus
    /// `ln mask` (`build_attention_mask`'s blocks, the reference's additive bias).
    #[test]
    fn masked_attention_matches_the_dense_mask() {
        let (heads, hd) = (2, 8);
        let d = heads * hd;
        // 6 clip rows, an image guide (2 rows, before any mask: group 1), a masked reference (3
        // rows, per-row weights, one 0), an unmasked one after it (2 rows: weight 1).
        let m = SelfMask::build(6, &[(2, None), (3, Some(vec![0.5, 0.0, 0.9])), (2, None)]).unwrap();
        let n = m.group.len();
        assert_eq!(n, 13);
        assert_eq!(m.value(0, 6), 1.0);
        assert_eq!(m.value(6, 8), 0.0);
        assert_eq!(m.value(0, 8), 0.5);
        assert_eq!(m.value(9, 1), 0.0);
        assert_eq!(m.value(11, 3), 1.0);
        assert_eq!(m.value(11, 8), 0.0);
        let mut rng = crate::sd::ops::Rng::new(3);
        let (q, k, v) = (rng.normals(n * d), rng.normals(n * d), rng.normals(n * d));
        let got = attention_masked(&q, &k, &v, n, heads, hd, &m);
        let scale = 1.0 / (hd as f64).sqrt();
        for i in 0..n {
            for h in 0..heads {
                let s: Vec<f64> = (0..n)
                    .map(|j| {
                        let dot: f64 = (0..hd).map(|c| (q[i * d + h * hd + c] * k[j * d + h * hd + c]) as f64).sum();
                        let w = m.value(i, j) as f64;
                        if w > 0.0 { dot * scale + w.ln() } else { f64::NEG_INFINITY }
                    })
                    .collect();
                let mx = s.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                let e: Vec<f64> = s.iter().map(|x| (x - mx).exp()).collect();
                let z: f64 = e.iter().sum();
                for c in 0..hd {
                    let want: f64 = (0..n).map(|j| e[j] / z * v[j * d + h * hd + c] as f64).sum();
                    let g = got[i * d + h * hd + c] as f64;
                    assert!((g - want).abs() < 1e-5, "row {i} head {h} ch {c}: {g} vs {want}");
                }
            }
        }
        // No masked item: no mask.
        assert!(SelfMask::build(6, &[(2, None)]).is_none());
    }
}
