//! Layers shared by MAGI-2's transformers (`inference/model/magi2_preview.py` and
//! `magi2_refiner.py` of the preview's reference, Apache-2.0): modality-sorted rows and the
//! per-modality norms and projections over them, the clamped SwiGLU ("swiglu7"), the
//! element-wise Fourier rotary embedding, and attention over packed sequences (with the
//! preview's per-head sink logits, or the refiner's block window).

use crate::kernels::for_chunks;
use crate::model::{Lin, Quant};
use crate::safetensors::ModelFiles;
use anyhow::{Context, Result, bail};

/// Whether `MAGI2_TRACE` asks for a line per accelerator call taken or declined.
pub(crate) fn trace() -> bool {
    static T: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *T.get_or_init(|| std::env::var_os("MAGI2_TRACE").is_some())
}

/// The modalities, as the reference numbers them (`Modality`); time tokens route as text.
pub const VIDEO: u8 = 0;
pub const AUDIO: u8 = 1;
pub const TEXT: u8 = 2;
/// A marker for the optional time token (routed as text).
pub const TIME: u8 = 3;

pub(crate) const EPS: f32 = 1e-6;

/// The order rows are kept in between attentions: stably sorted by modality (video, audio,
/// text), as the reference's `ModalityDispatcher` permutes them, so each modality's rows are one
/// contiguous run.
#[derive(Clone, Debug)]
pub struct Order {
    /// `perm[i]`: the token at sorted position `i`.
    pub perm: Vec<usize>,
    /// `inv[t]`: the sorted position of token `t`.
    pub inv: Vec<usize>,
    /// Rows per modality.
    pub counts: [usize; 3],
}

impl Order {
    /// From each token's modality (TIME counts as text).
    pub fn new(modality: &[u8]) -> Self {
        let m = |x: u8| if x == TIME { TEXT } else { x } as usize;
        let mut perm: Vec<usize> = (0..modality.len()).collect();
        perm.sort_by_key(|&i| m(modality[i]));
        let mut inv = vec![0; perm.len()];
        for (i, &p) in perm.iter().enumerate() {
            inv[p] = i;
        }
        let mut counts = [0; 3];
        for &x in modality {
            counts[m(x)] += 1;
        }
        Self { perm, inv, counts }
    }

    pub fn len(&self) -> usize {
        self.perm.len()
    }

    pub fn is_empty(&self) -> bool {
        self.perm.is_empty()
    }

    /// `(start, len)` of each modality's run.
    pub fn segs(&self) -> [(usize, usize); 3] {
        let [v, a, t] = self.counts;
        [(0, v), (v, a), (v + a, t)]
    }

    /// Rows of `x` (`n` wide, token order) in sorted order.
    pub fn sort(&self, x: &[f32], n: usize) -> Vec<f32> {
        gather(x, n, &self.perm)
    }

    /// Rows of `x` (`n` wide, sorted order) back in token order.
    pub fn unsort(&self, x: &[f32], n: usize) -> Vec<f32> {
        gather(x, n, &self.inv)
    }
}

/// Rows `idx` of `x` (`n` wide).
pub(crate) fn gather(x: &[f32], n: usize, idx: &[usize]) -> Vec<f32> {
    let mut y = vec![0f32; idx.len() * n];
    for_chunks(&mut y, n, idx.len() > 64, |i, r| {
        r.copy_from_slice(&x[idx[i] * n..(idx[i] + 1) * n])
    });
    y
}

/// `MultiModalityRMSNorm` over rows `n` wide, sorted by modality (`counts` tokens of each, `sub`
/// rows per token): `x / rms(x) * (1 + w_m)` with modality `m`'s weights (`w` holds `nm` of
/// them; one set: every row).
pub(crate) fn rms_mm(x: &mut [f32], n: usize, w: &[f32], counts: &[usize; 3], sub: usize) {
    let nm = w.len() / n;
    let ends = [counts[0] * sub, (counts[0] + counts[1]) * sub];
    for_chunks(x, n, x.len() > 8 * n, |i, r| {
        let m = if nm == 1 || i < ends[0] {
            0
        } else if i < ends[1] {
            1
        } else {
            2
        };
        let ss = r.iter().map(|v| v * v).sum::<f32>() / n as f32;
        let s = 1.0 / (ss + EPS).sqrt();
        let wm = &w[m * n..(m + 1) * n];
        r.iter_mut().zip(wm).for_each(|(v, &g)| *v = *v * s * (g + 1.0));
    });
}

/// `swiglu7` of interleaved rows (`[gate0, lin0, gate1, lin1, ...]`, `2 f` wide) into `f` wide
/// rows: `clamp(g, max 7) * sigmoid(1.702 g) * (clamp(l, -7, 7) + 1)`.
pub(crate) fn swiglu7_interleaved(x: &[f32], f: usize) -> Vec<f32> {
    let t = x.len() / (2 * f);
    let mut y = vec![0f32; t * f];
    for_chunks(&mut y, f, t > 8, |i, r| {
        let xr = &x[i * 2 * f..(i + 1) * 2 * f];
        for (j, o) in r.iter_mut().enumerate() {
            *o = swiglu7(xr[2 * j], xr[2 * j + 1]);
        }
    });
    y
}

#[inline]
pub(crate) fn swiglu7(g: f32, l: f32) -> f32 {
    let g = g.min(7.0);
    let l = l.clamp(-7.0, 7.0);
    g / (1.0 + (-1.702 * g).exp()) * (l + 1.0)
}

#[inline]
pub(crate) fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// One coordinate row of `get_coords`: `(t, h, w)` then the grid's size `(T, H, W)` then the
/// reference size `(T_ref, H_ref, W_ref)` the positions are rescaled to.
pub type Coord = [f32; 9];

/// `get_coords`: the `T x H x W` grid from `offset` (the time positions `time` instead of
/// `0..T` when given), every row with the grid's size and `reference` size.
pub fn grid_coords(shape: [usize; 3], reference: [usize; 3], offset: [f32; 3]) -> Vec<Coord> {
    let [t, h, w] = shape;
    let meta = [
        t as f32,
        h as f32,
        w as f32,
        reference[0] as f32,
        reference[1] as f32,
        reference[2] as f32,
    ];
    let mut out = Vec::with_capacity(t * h * w);
    for a in 0..t {
        for b in 0..h {
            for c in 0..w {
                let mut r = [0f32; 9];
                r[0] = a as f32 + offset[0];
                r[1] = b as f32 + offset[1];
                r[2] = c as f32 + offset[2];
                r[3..].copy_from_slice(&meta);
                out.push(r);
            }
        }
    }
    out
}

/// `freq_bands(n, 10000, step 1)`: `1 / 10000^(i / n)`.
pub fn freq_bands(n: usize) -> Vec<f32> {
    (0..n).map(|i| 1.0 / 10000f32.powf(i as f32 / n as f32)).collect()
}

/// Rotary tables of every token: `ElementWiseFourierEmbed` (per token `3 * bands` sines then as
/// many cosines: time, height and width axes, positions centered on the grid in height and width
/// and rescaled so the grid's ends land on the reference size's).
pub struct Rope {
    pub sin: Vec<f32>,
    pub cos: Vec<f32>,
    /// Angles per token (`3 * bands`).
    pub half: usize,
}

impl Rope {
    pub fn new(coords: &[Coord], bands: &[f32]) -> Result<Self> {
        let nb = bands.len();
        let half = 3 * nb;
        let mut sin = vec![0f32; coords.len() * half];
        let mut cos = vec![0f32; coords.len() * half];
        for (i, c) in coords.iter().enumerate() {
            for d in 0..3 {
                let (size, rf) = (c[3 + d], c[6 + d]);
                let mut scale = (rf - 1.0) / (size - 1.0);
                if rf == 1.0 && size == 1.0 {
                    scale = 1.0;
                }
                if !scale.is_finite() {
                    bail!("MAGI-2 rotary positions: grid of size {size} with reference {rf}");
                }
                let center = if d == 0 { 0.0 } else { (size - 1.0) / 2.0 };
                let x = c[d] - center;
                for (b, &f) in bands.iter().enumerate() {
                    let p = x * scale * f;
                    sin[i * half + d * nb + b] = p.sin();
                    cos[i * half + d * nb + b] = p.cos();
                }
            }
        }
        Ok(Self { sin, cos, half })
    }

    /// Rotates rows `x` (`[t, heads, hd]`, token order) in place: the first `2 half` channels of
    /// every head in the rotate-half layout (`x1 cos - x2 sin`, `x2 cos + x1 sin` over the two
    /// halves), the rest unchanged.
    pub fn apply(&self, x: &mut [f32], heads: usize, hd: usize) {
        let h = self.half;
        debug_assert!(2 * h <= hd);
        for_chunks(x, heads * hd, x.len() > 64 * heads * hd, |t, row| {
            let (s, c) = (&self.sin[t * h..(t + 1) * h], &self.cos[t * h..(t + 1) * h]);
            for xh in row.chunks_mut(hd) {
                for i in 0..h {
                    let (a, b) = (xh[i], xh[i + h]);
                    xh[i] = a * c[i] - b * s[i];
                    xh[i + h] = b * c[i] + a * s[i];
                }
            }
        });
    }
}

/// A projection with one weight per modality (`CustomGroupedLinear` / `NativeMoELinear`: the
/// stored matrix holds the modalities' `[n_out, n_in]` blocks one after another), over rows
/// sorted by modality.
pub(crate) struct MLin<'a> {
    pub(crate) w: Vec<Lin<'a>>,
    pub(crate) n_out: usize,
    pub(crate) n_in: usize,
}

impl<'a> MLin<'a> {
    pub(crate) fn load(files: &'a ModelFiles, name: &str, nm: usize, n_out: usize, n_in: usize, q: Quant) -> Result<Self> {
        let full = format!("{name}.weight");
        let info = files.info(&full).with_context(|| format!("missing tensor {full}"))?;
        if info.shape.iter().product::<usize>() != nm * n_out * n_in {
            bail!("tensor {full} has shape {:?}, expected {nm} x [{n_out}, {n_in}]", info.shape);
        }
        let w = crate::model::load_lin_experts(files, &full, nm, n_out, n_in, q)?;
        Ok(Self { w, n_out, n_in })
    }

    /// `y = W_m x` for the rows of each modality (`counts`; one weight: every row).
    pub(crate) fn forward(&self, x: &[f32], counts: &[usize; 3]) -> Vec<f32> {
        let t = x.len() / self.n_in;
        let mut y = vec![0f32; t * self.n_out];
        if self.w.len() == 1 {
            crate::model::linear(&self.w[0], self.n_out, self.n_in, x, t, &mut y);
            return y;
        }
        let mut s = 0;
        for (m, &c) in counts.iter().enumerate() {
            if c > 0 {
                crate::model::linear(
                    &self.w[m],
                    self.n_out,
                    self.n_in,
                    &x[s * self.n_in..(s + c) * self.n_in],
                    c,
                    &mut y[s * self.n_out..(s + c) * self.n_out],
                );
            }
            s += c;
        }
        y
    }
}

/// A float32 vector of `n` values (or `n` times a whole number of sets).
pub(crate) fn vecf(files: &ModelFiles, name: &str, n: usize) -> Result<Vec<f32>> {
    let v = files.f32(name).with_context(|| format!("tensor {name}"))?;
    if v.len() != n {
        bail!("tensor {name}: {} values, expected {n}", v.len());
    }
    Ok(v)
}

/// Which keys each query reads.
pub enum Keys<'a> {
    /// Packed sequences (`cu_seqlens`): every token reads its own sequence's.
    Segments(&'a [usize]),
    /// The refiner's block window ([`Window`]).
    Window(&'a Window),
}

/// The refiner's local attention (`BlockGridLocalAttn` with the dense context ranges of
/// `Magi2RefinerDataProxy`): the video grid's tokens fall in blocks of `block`; a video token
/// reads the video tokens of the blocks within `radius` blocks of its own on every axis, and
/// every non-video token (`tail`); a non-video token reads every token.
pub struct Window {
    /// Video tokens (the first `t h w` of the sequence, `(t, h, w)` raster order).
    pub grid: [usize; 3],
    pub block: [usize; 3],
    pub radius: [usize; 3],
    /// Tokens after the video ones.
    pub tail: usize,
}

impl Window {
    fn nblocks(&self) -> [usize; 3] {
        [0, 1, 2].map(|d| self.grid[d].div_ceil(self.block[d]))
    }

    /// The video tokens of each block, block raster order.
    fn blocks(&self) -> Vec<Vec<usize>> {
        let nb = self.nblocks();
        let [_, gh, gw] = self.grid;
        let mut out = vec![Vec::new(); nb[0] * nb[1] * nb[2]];
        for t in 0..self.grid[0] {
            for h in 0..gh {
                for w in 0..gw {
                    let b = (t / self.block[0] * nb[1] + h / self.block[1]) * nb[2] + w / self.block[2];
                    out[b].push((t * gh + h) * gw + w);
                }
            }
        }
        out
    }

    /// The query groups and the keys each reads: per video block (its tokens, its
    /// neighbourhood's video tokens then the tail), then the tail (every token).
    pub fn groups(&self) -> Vec<(Vec<usize>, Vec<usize>)> {
        let nb = self.nblocks();
        let blocks = self.blocks();
        let nv = self.grid.iter().product::<usize>();
        let tail: Vec<usize> = (nv..nv + self.tail).collect();
        let mut out = Vec::new();
        for bt in 0..nb[0] {
            for bh in 0..nb[1] {
                for bw in 0..nb[2] {
                    let q = blocks[(bt * nb[1] + bh) * nb[2] + bw].clone();
                    let mut k = Vec::new();
                    let r = |c: usize, d: usize| c.saturating_sub(self.radius[d])..(c + self.radius[d] + 1).min(nb[d]);
                    for kt in r(bt, 0) {
                        for kh in r(bh, 1) {
                            for kw in r(bw, 2) {
                                k.extend_from_slice(&blocks[(kt * nb[1] + kh) * nb[2] + kw]);
                            }
                        }
                    }
                    k.extend_from_slice(&tail);
                    out.push((q, k));
                }
            }
        }
        if self.tail > 0 {
            out.push((tail, (0..nv + self.tail).collect()));
        }
        out
    }
}

/// Softmax attention (scale `1 / sqrt(hd)`, grouped-query: `hq / hkv` query heads per key head)
/// of `q` (`[t, hq hd]`) over `k`, `v` (`[t, hkv hd]`), token order. With `sinks` (one logit per
/// query head per sink token, `[sinks, hq]`: `FA3VarlenFuncWithSink`'s correction), each
/// softmax's denominator also holds `exp(sink)`: the weights sum to `sigmoid(lse - lse_sinks)`.
#[allow(clippy::too_many_arguments)]
pub fn attention(q: &[f32], k: &[f32], v: &[f32], hq: usize, hkv: usize, hd: usize, keys: &Keys, sinks: Option<&[f32]>) -> Vec<f32> {
    let t = q.len() / (hq * hd);
    let mut out = vec![0f32; t * hq * hd];
    let groups: Vec<(Vec<usize>, Vec<usize>)> = match keys {
        Keys::Segments(cu) => cu.windows(2).map(|w| ((w[0]..w[1]).collect(), (w[0]..w[1]).collect())).collect(),
        Keys::Window(win) => win.groups(),
    };
    for (qs, ks) in &groups {
        if qs.is_empty() {
            continue;
        }
        let kg = gather(k, hkv * hd, ks);
        let vg = gather(v, hkv * hd, ks);
        let qg = gather(q, hq * hd, qs);
        let o = device_attend(&qg, &kg, &vg, hq, hkv, hd, sinks).unwrap_or_else(|| attend(&qg, &kg, &vg, hq, hkv, hd, sinks));
        for (i, &r) in qs.iter().enumerate() {
            out[r * hq * hd..(r + 1) * hq * hd].copy_from_slice(&o[i * hq * hd..(i + 1) * hq * hd]);
        }
    }
    out
}

/// [`attend`] on the accelerator when one is active and the product is big enough: the key
/// heads repeated for the query heads; a sink is one more key (zero key and value) whose score
/// is the sink logit, as a rank-one bias, one head at a time. None: run it on the CPU.
fn device_attend(q: &[f32], k: &[f32], v: &[f32], hq: usize, hkv: usize, hd: usize, sinks: Option<&[f32]>) -> Option<Vec<f32>> {
    let be = crate::gpu::active()?;
    let tq = q.len() / (hq * hd);
    let tk = k.len() / (hkv * hd);
    if 4.0 * (tq * tk * hq * hd) as f64 <= 1e8 {
        return None;
    }
    let rep = hq / hkv;
    let head = |x: &[f32], heads: usize, h: usize, rows: usize, extra: usize| -> Vec<f32> {
        let mut o = vec![0f32; (rows + extra) * hd];
        for r in 0..rows {
            o[r * hd..(r + 1) * hd].copy_from_slice(&x[(r * heads + h) * hd..(r * heads + h + 1) * hd]);
        }
        o
    };
    let mut out = vec![0f32; tq * hq * hd];
    match sinks {
        None => {
            let expand = |x: &[f32]| -> Vec<f32> {
                let mut o = vec![0f32; tk * hq * hd];
                for r in 0..tk {
                    for h in 0..hq {
                        let kh = h / rep;
                        o[(r * hq + h) * hd..(r * hq + h + 1) * hd].copy_from_slice(&x[(r * hkv + kh) * hd..(r * hkv + kh + 1) * hd]);
                    }
                }
                o
            };
            let (ke, ve) = if rep == 1 {
                (k.to_vec(), v.to_vec())
            } else {
                (expand(k), expand(v))
            };
            be.attention(q, &ke, &ve, tq, tk, hq, hd, false, &mut out).then_some(out)
        }
        Some(sk) if sk.len() == hq => {
            let mut kb = vec![0f32; tk + 1];
            kb[tk] = 1.0;
            let mut oh = vec![0f32; tq * hd];
            for h in 0..hq {
                let qh = head(q, hq, h, tq, 0);
                let kh = head(k, hkv, h / rep, tk, 1);
                let vh = head(v, hkv, h / rep, tk, 1);
                let qb = vec![sk[h]; tq];
                if !be.attention_bias(&qh, &kh, &vh, tq, tk + 1, 1, hd, &qb, &kb, &mut oh) {
                    if trace() {
                        eprintln!("[magi2 sink attention {tq}x{tk}: device declined]");
                    }
                    return None;
                }
                for r in 0..tq {
                    out[(r * hq + h) * hd..(r * hq + h + 1) * hd].copy_from_slice(&oh[r * hd..(r + 1) * hd]);
                }
            }
            if trace() {
                eprintln!("[magi2 sink attention {tq}x{tk}x{hq}: device]");
            }
            Some(out)
        }
        Some(_) => None,
    }
}

/// Every query of `q` over every key of `k`, `v` (see [`attention`]).
fn attend(q: &[f32], k: &[f32], v: &[f32], hq: usize, hkv: usize, hd: usize, sinks: Option<&[f32]>) -> Vec<f32> {
    let tq = q.len() / (hq * hd);
    let tk = k.len() / (hkv * hd);
    let rep = hq / hkv;
    let scale = 1.0 / (hd as f32).sqrt();
    let mut out = vec![0f32; tq * hq * hd];
    for_chunks(&mut out, hq * hd, tq > 1, |i, orow| {
        let mut s = vec![0f32; tk];
        for h in 0..hq {
            let kh = h / rep;
            let qh = &q[(i * hq + h) * hd..(i * hq + h + 1) * hd];
            let mut m = f32::NEG_INFINITY;
            for (j, sj) in s.iter_mut().enumerate() {
                let kr = &k[(j * hkv + kh) * hd..(j * hkv + kh + 1) * hd];
                *sj = qh.iter().zip(kr).map(|(a, b)| a * b).sum::<f32>() * scale;
                m = m.max(*sj);
            }
            let mut z = 0f32;
            for sj in s.iter_mut() {
                *sj = (*sj - m).exp();
                z += *sj;
            }
            if let Some(sk) = sinks {
                // `[sink tokens, hq]`.
                z += sk.chunks(hq).map(|r| (r[h] - m).exp()).sum::<f32>();
            }
            let o = &mut orow[h * hd..(h + 1) * hd];
            for (j, &p) in s.iter().enumerate() {
                let w = p / z;
                let vr = &v[(j * hkv + kh) * hd..(j * hkv + kh + 1) * hd];
                o.iter_mut().zip(vr).for_each(|(a, &b)| *a += w * b);
            }
        }
    });
    out
}
