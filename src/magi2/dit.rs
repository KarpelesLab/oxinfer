//! MAGI-2's audio-video transformer (`inference/model/magi2_preview.py`, `Transformer`), on the
//! CPU: the preview's 114B MoE (`preview/` of `sand-ai/MAGI-2-preview`) and, config-driven, the
//! layout MAGI-2 (full) uses.
//!
//! One packed sequence holds every modality's tokens: video latents (48 channels), audio latents
//! (64), text rows (5120, Qwen3.5's hidden states) and, for an image to video run, an image's
//! latents after a pooled text row. The pre-adapter embeds each modality into the residual of
//! `streams * hidden` channels (12288 for the preview: four hyper-connection streams of 3072) and
//! writes the per-token diffusion time's sinusoid over its first 64 channels. Every layer then
//! runs, between hyper-connections (`Mhc`):
//!
//! 1. attention: per-modality RMS norm (in the multi-modality layers, else one), per-modality q /
//!    k / v projections, q / k RMS norms per head, the element-wise Fourier rotary embedding on
//!    the first 96 channels of each head, softmax attention within each packed sequence with one
//!    sink logit per head, then a per-head `sigmoid(linear_g(x))` gate and the output projection;
//! 2. the MLP: a dense clamped SwiGLU in the first and last two layers, otherwise the multi-head
//!    MoE (`Moe`: a split projection, 12 heads of 256 each routed over 256 experts of their own,
//!    6 per token, the merge projection) plus a shared and a per-modality shared expert.
//!
//! The post-adapter normalizes the video and audio rows and projects them to the velocities.

use super::config::{DitConfig, GateUp, MhcLayout, MoeConfig};
use super::nn::{self, Coord, Keys, MLin, Order, Rope, rms_mm, sigmoid, swiglu7, swiglu7_interleaved, vecf};
use crate::kernels::for_chunks;
use crate::minimax_h3::dit::DLin;
use crate::model::{Lin, Quant};
use crate::safetensors::ModelFiles;
use anyhow::{Context, Result, bail};

#[doc(hidden)]
#[path = "dit_dev.rs"]
pub mod dev;

/// One packed forward's inputs (what `Magi2DataProxy.process_input` hands the model).
#[derive(Clone, Debug, Default)]
pub struct Packed {
    /// Each token's features (video / audio latents, text rows): row `i` is
    /// `x[off[i]..off[i + 1]]`, as wide as its modality's (the values past it to `cin` zero);
    /// `off` empty: rows of `cin`.
    pub x: Vec<f32>,
    pub off: Vec<usize>,
    pub cin: usize,
    pub coords: Vec<Coord>,
    pub modality: Vec<u8>,
    /// Sequence boundaries (`cu_seqlens`): attention stays within each.
    pub cu: Vec<usize>,
    /// `[t, time_channels]`: written over the first channels of the embedded rows (empty: none).
    pub time: Vec<f32>,
}

impl Packed {
    pub fn len(&self) -> usize {
        self.modality.len()
    }

    pub fn is_empty(&self) -> bool {
        self.modality.is_empty()
    }

    /// Whether `x` holds every row (`off` of `len + 1` rising offsets, or rows of `cin`).
    pub fn rows_ok(&self) -> bool {
        let t = self.len();
        if self.off.is_empty() {
            return self.x.len() == t * self.cin;
        }
        self.off.len() == t + 1
            && self.off[0] == 0
            && self.off[t] == self.x.len()
            && self.off.windows(2).all(|w| w[0] <= w[1] && w[1] - w[0] <= self.cin)
    }

    /// Row `i`'s stored values (the rest of its `cin` zeros).
    pub fn row(&self, i: usize) -> &[f32] {
        if self.off.is_empty() {
            &self.x[i * self.cin..(i + 1) * self.cin]
        } else {
            &self.x[self.off[i]..self.off[i + 1]]
        }
    }

    /// Row `i`'s first `n` values (zeros past the stored ones) appended to `out`.
    pub fn row_into(&self, i: usize, n: usize, out: &mut Vec<f32>) {
        let r = self.row(i);
        let k = r.len().min(n);
        out.extend_from_slice(&r[..k]);
        out.resize(out.len() + n - k, 0.0);
    }
}

/// A norm's weights, zeros (`x / rms(x)`) when the checkpoint has none.
fn opt_norm(files: &ModelFiles, name: &str, n: usize) -> Result<Vec<f32>> {
    if files.has(name) { vecf(files, name, n) } else { Ok(vec![0.0; n]) }
}

/// Per-modality embedders and the rotary bands (`PreAdapter`), and the output heads
/// (`PostAdapter`): shared by both transformers.
pub(crate) struct Adapters<'a> {
    pub(crate) video: DLin<'a>,
    pub(crate) audio: DLin<'a>,
    pub(crate) text: DLin<'a>,
    pub(crate) bands: Vec<f32>,
    pub(crate) norm_video: Vec<f32>,
    pub(crate) norm_audio: Vec<f32>,
    pub(crate) out_video: DLin<'a>,
    pub(crate) out_audio: DLin<'a>,
}

impl<'a> Adapters<'a> {
    pub(crate) fn load(files: &'a ModelFiles, width: usize, vin: usize, ain: usize, tin: usize, head_dim: usize) -> Result<Self> {
        let bands = if files.has("pre_adapter.rope.bands") {
            vecf(files, "pre_adapter.rope.bands", head_dim / 8)?
        } else {
            nn::freq_bands(head_dim / 8)
        };
        Ok(Self {
            video: DLin::load(files, "pre_adapter.video_embedder", width, vin, true)?,
            audio: DLin::load(files, "pre_adapter.audio_embedder", width, ain, true)?,
            text: DLin::load(files, "pre_adapter.text_embedder", width, tin, true)?,
            bands,
            // (MAGI-2 stores none: a norm without weight, inferred to be folded into the head.)
            norm_video: opt_norm(files, "post_adapter.final_norm_video.weight", width)?,
            norm_audio: opt_norm(files, "post_adapter.final_norm_audio.weight", width)?,
            out_video: DLin::load(files, "post_adapter.final_linear_video", vin, width, false)?,
            out_audio: DLin::load(files, "post_adapter.final_linear_audio", ain, width, false)?,
        })
    }

    /// The embedded rows (`[t, width]`, token order) and the rotary tables.
    pub(crate) fn embed(&self, p: &Packed, width: usize) -> Result<(Vec<f32>, Rope)> {
        let t = p.len();
        if !p.rows_ok() || p.coords.len() != t {
            bail!(
                "MAGI-2: {} feature values and {} coordinates for {t} tokens",
                p.x.len(),
                p.coords.len()
            );
        }
        let rope = Rope::new(&p.coords, &self.bands)?;
        let mut out = vec![0f32; t * width];
        for (m, l) in [(nn::VIDEO, &self.video), (nn::AUDIO, &self.audio), (nn::TEXT, &self.text)] {
            let idx: Vec<usize> = (0..t)
                .filter(|&i| p.modality[i] == m || (m == nn::TEXT && p.modality[i] == nn::TIME))
                .collect();
            if idx.is_empty() {
                continue;
            }
            if l.n_in > p.cin {
                bail!("MAGI-2: {} input channels for an embedder of {}", p.cin, l.n_in);
            }
            let mut xs = Vec::with_capacity(idx.len() * l.n_in);
            for &i in &idx {
                p.row_into(i, l.n_in, &mut xs);
            }
            let y = l.forward(&xs, idx.len());
            for (r, &i) in idx.iter().enumerate() {
                out[i * width..(i + 1) * width].copy_from_slice(&y[r * width..(r + 1) * width]);
            }
        }
        Ok((out, rope))
    }

    /// `PostAdapter`: `[t, max(video_in, audio_in)]` (text rows zero), token order.
    pub(crate) fn head(&self, x: &[f32], modality: &[u8], width: usize) -> Vec<f32> {
        let t = modality.len();
        let cout = self.out_video.n_out.max(self.out_audio.n_out);
        let mut out = vec![0f32; t * cout];
        for (m, norm, l) in [
            (nn::VIDEO, &self.norm_video, &self.out_video),
            (nn::AUDIO, &self.norm_audio, &self.out_audio),
        ] {
            let idx: Vec<usize> = (0..t).filter(|&i| modality[i] == m).collect();
            if idx.is_empty() {
                continue;
            }
            let mut xs = nn::gather(x, width, &idx);
            rms_mm(&mut xs, width, norm, &[idx.len(), 0, 0], 1);
            let y = l.forward(&xs, idx.len());
            for (r, &i) in idx.iter().enumerate() {
                out[i * cout..i * cout + l.n_out].copy_from_slice(&y[r * l.n_out..(r + 1) * l.n_out]);
            }
        }
        out
    }
}

/// One half (attention or MLP) of a layer's hyper-connection: `phi` maps the normalized
/// residual (`[n C]`) to the `n` pre-weights, `n` post-weights and the `n x n` stream mixing.
struct MhcHalf<'a> {
    /// One projection, or one per modality (MAGI-2).
    phi: Vec<DLin<'a>>,
    /// The same as `[sets][n C][2n + n^2]` (`x @ phi`), for a device session.
    phi_t: Vec<f32>,
    alpha: [f32; 3],
    /// `1 / sqrt(n C)` (the preview's `matmul_scale`; 1 where it is folded into `phi`).
    scale: f32,
    bias_pre: Vec<f32>,
    bias_post: Vec<f32>,
    bias_res: Vec<f32>,
}

/// mHC (`MHCHandler`): the residual is `n` streams of `C`. Before each sublayer the streams are
/// normalized together, projected to the mixing coefficients, and summed with
/// `h_pre = sigmoid(.)` into the sublayer's input; after it, the streams are mixed by the
/// Sinkhorn-normalized `h_res` and the output added to each with `h_post = 2 sigmoid(.)`.
struct Mhc<'a> {
    norm: Vec<f32>,
    attn: MhcHalf<'a>,
    mlp: MhcHalf<'a>,
    n: usize,
    c: usize,
}

const SK_ITERS: usize = 20;
const SK_EPS: f32 = 1e-12;

impl<'a> Mhc<'a> {
    fn load(files: &'a ModelFiles, p: &str, cfg: &DitConfig, nm: usize) -> Result<Self> {
        let (n, c) = (cfg.streams, cfg.hidden);
        let k = 2 * n + n * n;
        match cfg.mhc {
            MhcLayout::Preview => {
                let half = |s: &str| -> Result<MhcHalf<'a>> {
                    let phi = vecf(files, &format!("{p}.mhc_phi_fused_{s}"), n * c * k)?;
                    // Stored `[n C, k]` (`x @ phi`): as a `[k, n C]` layer.
                    let mut t = vec![0f32; k * n * c];
                    for i in 0..n * c {
                        for j in 0..k {
                            t[j * n * c + i] = phi[i * k + j];
                        }
                    }
                    let a = |w: &str| vecf(files, &format!("{p}.mhc_alpha_{w}_{s}"), 1).map(|v| v[0]);
                    Ok(MhcHalf {
                        phi: vec![DLin::from_f32(&t, None, k, n * c)?],
                        phi_t: phi,
                        alpha: [a("pre")?, a("post")?, a("res")?],
                        scale: 1.0 / ((n * c) as f32).sqrt(),
                        bias_pre: vecf(files, &format!("{p}.mhc_bias_pre_{s}"), n)?,
                        bias_post: vecf(files, &format!("{p}.mhc_bias_post_{s}"), n)?,
                        bias_res: vecf(files, &format!("{p}.mhc_bias_res_{s}"), n * n)?,
                    })
                };
                Ok(Self {
                    norm: vecf(files, &format!("{p}.mhc_norm.weight"), nm * n * c)?,
                    attn: half("attn")?,
                    mlp: half("mlp")?,
                    n,
                    c,
                })
            }
            MhcLayout::Fused => {
                // MAGI-2 (inferred, docs/magi2.md): `proj` `[nm k, n C]` maps the weightless
                // RMS norm of the streams to the coefficients (the preview's norm weights, alphas
                // and `1 / sqrt(n C)` folded in, one set per modality), `bias` `[k]` holds the
                // pre, post and mixing biases in that order.
                let half = |s: &str| -> Result<MhcHalf<'a>> {
                    let w = vecf(files, &format!("{p}.mhc_{s}.proj.weight"), nm * k * n * c)?;
                    let b = vecf(files, &format!("{p}.mhc_{s}.bias"), k)?;
                    let mut phi_t = vec![0f32; w.len()];
                    for (src, dst) in w.chunks(k * n * c).zip(phi_t.chunks_mut(k * n * c)) {
                        for j in 0..k {
                            for i in 0..n * c {
                                dst[i * k + j] = src[j * n * c + i];
                            }
                        }
                    }
                    Ok(MhcHalf {
                        phi_t,
                        phi: w
                            .chunks(k * n * c)
                            .map(|m| DLin::from_f32(m, None, k, n * c))
                            .collect::<Result<_>>()?,
                        alpha: [1.0; 3],
                        scale: 1.0,
                        bias_pre: b[..n].to_vec(),
                        bias_post: b[n..2 * n].to_vec(),
                        bias_res: b[2 * n..].to_vec(),
                    })
                };
                Ok(Self {
                    norm: vec![0.0; n * c],
                    attn: half("attn")?,
                    mlp: half("mlp")?,
                    n,
                    c,
                })
            }
        }
    }

    /// The coefficients of `s` (`[t, n C]`): per token `n` pre-weights (applied: the sublayer's
    /// input `[t, C]` is returned), `n` post-weights and `n x n` mixing weights.
    fn pre(&self, h: &MhcHalf, s: &[f32], counts: &[usize; 3]) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let (n, c) = (self.n, self.c);
        let w = n * c;
        let t = s.len() / w;
        let k = 2 * n + n * n;
        let mut x = s.to_vec();
        rms_mm(&mut x, w, &self.norm, counts, 1);
        let hf = if h.phi.len() == 1 {
            h.phi[0].forward(&x, t)
        } else {
            let mut hf = vec![0f32; t * k];
            let mut s0 = 0;
            for (m, &cnt) in counts.iter().enumerate() {
                if cnt > 0 {
                    hf[s0 * k..(s0 + cnt) * k].copy_from_slice(&h.phi[m].forward(&x[s0 * w..(s0 + cnt) * w], cnt));
                }
                s0 += cnt;
            }
            hf
        };
        let scale = h.scale;
        let mut post = vec![0f32; t * n];
        let mut res = vec![0f32; t * n * n];
        let mut input = vec![0f32; t * c];
        for_chunks(&mut input, c, t > 8, |i, o| {
            let f = &hf[i * k..(i + 1) * k];
            for (j, sr) in s[i * w..(i + 1) * w].chunks(c).enumerate() {
                let pre = sigmoid(h.alpha[0] * scale * f[j] + h.bias_pre[j]);
                o.iter_mut().zip(sr).for_each(|(a, &b)| *a += pre * b);
            }
        });
        for i in 0..t {
            let f = &hf[i * k..(i + 1) * k];
            for j in 0..n {
                post[i * n + j] = 2.0 * sigmoid(h.alpha[1] * scale * f[n + j] + h.bias_post[j]);
            }
            let r = &mut res[i * n * n..(i + 1) * n * n];
            let mut mx = f32::NEG_INFINITY;
            for (j, rv) in r.iter_mut().enumerate() {
                *rv = h.alpha[2] * scale * f[2 * n + j] + h.bias_res[j];
                mx = mx.max(*rv);
            }
            r.iter_mut().for_each(|v| *v = (*v - mx).exp());
            for _ in 0..SK_ITERS {
                for col in 0..n {
                    let z: f32 = (0..n).map(|row| r[row * n + col]).sum::<f32>() + SK_EPS;
                    (0..n).for_each(|row| r[row * n + col] /= z);
                }
                for row in r.chunks_mut(n) {
                    let z: f32 = row.iter().sum::<f32>() + SK_EPS;
                    row.iter_mut().for_each(|v| *v /= z);
                }
            }
        }
        (input, post, res)
    }

    /// `s'_i = sum_j res_ij s_j + post_i out` for every token.
    fn post(&self, s: &[f32], out: &[f32], post: &[f32], res: &[f32]) -> Vec<f32> {
        let (n, c) = (self.n, self.c);
        let mut y = vec![0f32; s.len()];
        for_chunks(&mut y, n * c, s.len() > 8 * n * c, |i, yr| {
            let sr = &s[i * n * c..(i + 1) * n * c];
            let o = &out[i * c..(i + 1) * c];
            for (a, ya) in yr.chunks_mut(c).enumerate() {
                let p = post[i * n + a];
                ya.iter_mut().zip(o).for_each(|(v, &b)| *v = p * b);
                for b in 0..n {
                    let r = res[(i * n + a) * n + b];
                    ya.iter_mut().zip(&sr[b * c..(b + 1) * c]).for_each(|(v, &x)| *v += r * x);
                }
            }
        });
        y
    }
}

/// The attention sublayer (both transformers: the refiner has no sinks).
pub(crate) struct Attention<'a> {
    pub(crate) pre_norm: Vec<f32>,
    pub(crate) qkv: MLin<'a>,
    pub(crate) gate: Option<MLin<'a>>,
    pub(crate) proj: MLin<'a>,
    pub(crate) q_norm: Vec<f32>,
    pub(crate) k_norm: Vec<f32>,
    pub(crate) sinks: Option<Vec<f32>>,
    pub(crate) heads: usize,
    pub(crate) kv_heads: usize,
    pub(crate) head_dim: usize,
}

impl<'a> Attention<'a> {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn load(
        files: &'a ModelFiles,
        p: &str,
        hidden: usize,
        heads: usize,
        kv_heads: usize,
        head_dim: usize,
        nm: usize,
        sinks: usize,
        gate: bool,
        q: Quant,
    ) -> Result<Self> {
        let qkv_out = (heads + 2 * kv_heads) * head_dim;
        Ok(Self {
            pre_norm: vecf(files, &format!("{p}.pre_norm.weight"), nm * hidden)?,
            qkv: MLin::load(files, &format!("{p}.linear_qkv"), nm, qkv_out, hidden, q)?,
            gate: if gate {
                Some(MLin::load(files, &format!("{p}.linear_g"), nm, heads, hidden, q)?)
            } else {
                None
            },
            proj: MLin::load(files, &format!("{p}.linear_proj"), nm, hidden, heads * head_dim, q)?,
            q_norm: vecf(files, &format!("{p}.q_norm.weight"), nm * head_dim)?,
            k_norm: vecf(files, &format!("{p}.k_norm.weight"), nm * head_dim)?,
            sinks: if sinks > 0 {
                Some(vecf(files, &format!("{p}.sinks"), sinks * heads)?)
            } else {
                None
            },
            heads,
            kv_heads,
            head_dim,
        })
    }

    /// The sublayer over `x` (`[t, hidden]`, sorted by modality).
    pub(crate) fn forward(&self, x: &[f32], ord: &Order, rope: &Rope, keys: &Keys) -> Vec<f32> {
        let hidden = self.qkv.n_in;
        let t = ord.len();
        let (hq, hkv, hd) = (self.heads, self.kv_heads, self.head_dim);
        let mut xn = x.to_vec();
        rms_mm(&mut xn, hidden, &self.pre_norm, &ord.counts, 1);
        let qkv = self.qkv.forward(&xn, &ord.counts);
        let g = self.gate.as_ref().map(|g| g.forward(&xn, &ord.counts));
        let w = (hq + 2 * hkv) * hd;
        let (mut q, mut k, mut v) = (vec![0f32; t * hq * hd], vec![0f32; t * hkv * hd], vec![0f32; t * hkv * hd]);
        for i in 0..t {
            let r = &qkv[i * w..(i + 1) * w];
            q[i * hq * hd..(i + 1) * hq * hd].copy_from_slice(&r[..hq * hd]);
            k[i * hkv * hd..(i + 1) * hkv * hd].copy_from_slice(&r[hq * hd..(hq + hkv) * hd]);
            v[i * hkv * hd..(i + 1) * hkv * hd].copy_from_slice(&r[(hq + hkv) * hd..]);
        }
        rms_mm(&mut q, hd, &self.q_norm, &ord.counts, hq);
        rms_mm(&mut k, hd, &self.k_norm, &ord.counts, hkv);
        let mut q = ord.unsort(&q, hq * hd);
        let mut k = ord.unsort(&k, hkv * hd);
        let v = ord.unsort(&v, hkv * hd);
        rope.apply(&mut q, hq, hd);
        rope.apply(&mut k, hkv, hd);
        let o = nn::attention(&q, &k, &v, hq, hkv, hd, keys, self.sinks.as_deref());
        let mut o = ord.sort(&o, hq * hd);
        if let Some(g) = &g {
            for_chunks(&mut o, hq * hd, t > 8, |i, r| {
                for (h, rh) in r.chunks_mut(hd).enumerate() {
                    let s = sigmoid(g[i * hq + h]);
                    rh.iter_mut().for_each(|v| *v *= s);
                }
            });
        }
        self.proj.forward(&o, &ord.counts)
    }
}

/// The dense MLP (`MLP`): norm, the fused interleaved gate / value projection, swiglu7, down.
pub(crate) struct Dense<'a> {
    pub(crate) pre_norm: Vec<f32>,
    pub(crate) up: MLin<'a>,
    pub(crate) down: MLin<'a>,
    /// Gate rows then value rows (else interleaved).
    pub(crate) halves: bool,
}

/// `swiglu7` of rows `2 f` wide in the layout `halves` says.
fn swiglu7_rows(u: &[f32], f: usize, halves: bool) -> Vec<f32> {
    if !halves {
        return swiglu7_interleaved(u, f);
    }
    u.chunks(2 * f).flat_map(|r| (0..f).map(move |j| swiglu7(r[j], r[f + j]))).collect()
}

impl<'a> Dense<'a> {
    pub(crate) fn load(files: &'a ModelFiles, p: &str, up: &str, hidden: usize, ffn: usize, nm: usize, q: Quant) -> Result<Self> {
        Ok(Self {
            pre_norm: vecf(files, &format!("{p}.pre_norm.weight"), nm * hidden)?,
            up: MLin::load(files, &format!("{p}.{up}"), nm, 2 * ffn, hidden, q)?,
            down: MLin::load(files, &format!("{p}.down_proj"), nm, hidden, ffn, q)?,
            halves: false,
        })
    }

    pub(crate) fn forward(&self, x: &[f32], counts: &[usize; 3]) -> Vec<f32> {
        let hidden = self.up.n_in;
        let mut xn = x.to_vec();
        rms_mm(&mut xn, hidden, &self.pre_norm, counts, 1);
        let u = self.up.forward(&xn, counts);
        let h = swiglu7_rows(&u, self.down.n_in, self.halves);
        self.down.forward(&h, counts)
    }
}

/// The routed experts of one MoE layer (`CoreMultiHeadMoE`): the input (`[t, hidden]`) is cut
/// into `heads` of `hidden / heads`; each head's rows are routed over that head's `experts` by
/// `sigmoid(x . gate_e)` (top `k` of the scores plus `expert_bias`, weighted by the scores
/// without the bias, L1-normalized, times `route_scale`), each expert a clamped SwiGLU
/// (`W_gate`, `W_up`, `W_down`).
pub(crate) struct Moe<'a> {
    /// `[heads * experts, d_head]`.
    gate: Vec<f32>,
    bias: Vec<f32>,
    /// Per global expert (`head * experts + e`): the gate rows then the up rows
    /// (`[2 d_expert, d_head]`), and the down projection (`[d_head, d_expert]`).
    gate_up: Vec<Lin<'a>>,
    w_down: Vec<Lin<'a>>,
    /// The experts' device copies (CUDA's routed-expert kernels), made at the first pass.
    dev: std::sync::OnceLock<Option<crate::gpu::DeviceWeight>>,
    cfg: MoeConfig,
    d_head: usize,
}

/// The experts of `[n_exp, rows, cols]` tensors (`x @ W`) as `[cols, rows]` layers, the rows of
/// each name's expert one after another (`W_gate` then `W_up`: one fused layer).
pub(crate) fn experts_t<'a>(
    files: &'a ModelFiles,
    names: &[String],
    n_exp: usize,
    rows: usize,
    cols: usize,
    q: Quant,
) -> Result<Vec<Lin<'a>>> {
    let mut ws = Vec::new();
    for name in names {
        let info = files.info(name).with_context(|| format!("missing tensor {name}"))?;
        if info.shape != [n_exp, rows, cols] {
            bail!("tensor {name} has shape {:?}, expected [{n_exp}, {rows}, {cols}]", info.shape);
        }
        ws.push(files.bf16(name)?);
    }
    let out_rows = cols * ws.len();
    let out: Vec<std::sync::Mutex<Option<Lin<'a>>>> = (0..n_exp).map(|_| std::sync::Mutex::new(None)).collect();
    crate::pool::run(n_exp, &|e| {
        let mut t = crate::quant::PageVec::<u16>::zeroed(rows * out_rows);
        for (k, w) in ws.iter().enumerate() {
            let src = &w[e * rows * cols..(e + 1) * rows * cols];
            for r in 0..rows {
                for c in 0..cols {
                    t[(k * cols + c) * rows + r] = src[r * cols + c];
                }
            }
        }
        let l = match q {
            Quant::Q8 => Lin::q8(crate::quant::quantize_bf16(&t, out_rows, rows)),
            Quant::Q4 => Lin::q4(crate::quant::quantize_q4(&t, out_rows, rows)),
            _ => Lin::bf16_owned(t),
        };
        *out[e].lock().unwrap() = Some(l);
    });
    Ok(out.into_iter().map(|m| m.into_inner().unwrap().unwrap()).collect())
}

/// The experts of a `[n_exp, rows, cols]` tensor stored as layers (`W x`), each `[rows, cols]`;
/// with `deinterleave` the even rows first, then the odd ones (gate rows, then value rows).
pub(crate) fn experts_rows<'a>(
    files: &'a ModelFiles,
    name: &str,
    n_exp: usize,
    rows: usize,
    cols: usize,
    deinterleave: bool,
    q: Quant,
) -> Result<Vec<Lin<'a>>> {
    if !deinterleave {
        return crate::model::load_lin_experts(files, name, n_exp, rows, cols, q);
    }
    let info = files.info(name).with_context(|| format!("missing tensor {name}"))?;
    if info.shape != [n_exp, rows, cols] {
        bail!("tensor {name} has shape {:?}, expected [{n_exp}, {rows}, {cols}]", info.shape);
    }
    let w = files.bf16(name)?;
    let out: Vec<std::sync::Mutex<Option<Lin<'a>>>> = (0..n_exp).map(|_| std::sync::Mutex::new(None)).collect();
    crate::pool::run(n_exp, &|e| {
        let src = &w[e * rows * cols..(e + 1) * rows * cols];
        let mut t = crate::quant::PageVec::<u16>::zeroed(rows * cols);
        let half = rows / 2;
        for r in 0..rows {
            let d = if r % 2 == 0 { r / 2 } else { half + r / 2 };
            t[d * cols..(d + 1) * cols].copy_from_slice(&src[r * cols..(r + 1) * cols]);
        }
        let l = match q {
            Quant::Q8 => Lin::q8(crate::quant::quantize_bf16(&t, rows, cols)),
            Quant::Q4 => Lin::q4(crate::quant::quantize_q4(&t, rows, cols)),
            _ => Lin::bf16_owned(t),
        };
        *out[e].lock().unwrap() = Some(l);
    });
    Ok(out.into_iter().map(|m| m.into_inner().unwrap().unwrap()).collect())
}

impl<'a> Moe<'a> {
    fn load(files: &'a ModelFiles, p: &str, cfg: &MoeConfig, hidden: usize, q: Quant) -> Result<Self> {
        let d_head = hidden / cfg.heads;
        let ne = cfg.heads * cfg.experts;
        let de = cfg.expert_inter;
        let full = files.has(&format!("{p}.router.weight"));
        let (gate_up, w_down) = if full {
            // MAGI-2: `[E, 2 d_expert, d_head]` and `[E, d_head, d_expert]` (`W x`).
            (
                experts_rows(
                    files,
                    &format!("{p}.W_gate_up"),
                    ne,
                    2 * de,
                    d_head,
                    cfg.gate_up == GateUp::Interleaved,
                    q,
                )?,
                experts_rows(files, &format!("{p}.W_down"), ne, d_head, de, false, q)?,
            )
        } else {
            (
                experts_t(files, &[format!("{p}.W_gate"), format!("{p}.W_up")], ne, d_head, de, q)?,
                experts_t(files, &[format!("{p}.W_down")], ne, de, d_head, q)?,
            )
        };
        Ok(Self {
            gate: vecf(files, &format!("{p}.{}", if full { "router.weight" } else { "gate" }), ne * d_head)?,
            bias: if files.has(&format!("{p}.router.expert_bias")) {
                vecf(files, &format!("{p}.router.expert_bias"), ne)?
            } else {
                vec![0.0; ne]
            },
            gate_up,
            w_down,
            dev: std::sync::OnceLock::new(),
            cfg: cfg.clone(),
            d_head,
        })
    }

    /// The experts' device copies (made at the first ask; None: the device took none).
    fn device(&self, be: &dyn crate::gpu::Backend) -> Option<&crate::gpu::DeviceWeight> {
        let (dh, de) = (self.d_head, self.cfg.expert_inter);
        self.dev
            .get_or_init(|| {
                let gu: Vec<_> = self.gate_up.iter().map(|l| l.as_ref()).collect();
                let dn: Vec<_> = self.w_down.iter().map(|l| l.as_ref()).collect();
                be.upload_moe(&gu, None, &dn, dh, de, crate::gpu::MoeAct::SwigluOai { alpha: 1.702, limit: 7.0 })
            })
            .as_ref()
    }

    /// Each `(token, head)`'s experts and weights (`compute_topk_probs_and_indices`).
    pub(crate) fn route(&self, x: &[f32]) -> Vec<Vec<(usize, f32)>> {
        let (nh, ne, dh) = (self.cfg.heads, self.cfg.experts, self.d_head);
        let t = x.len() / (nh * dh);
        let mut routes = vec![Vec::new(); t * nh];
        let rows: Vec<std::sync::Mutex<&mut Vec<(usize, f32)>>> = routes.iter_mut().map(std::sync::Mutex::new).collect();
        crate::pool::run(t * nh, &|i| {
            let (s, h) = (i / nh, i % nh);
            let xr = &x[(s * nh + h) * dh..(s * nh + h + 1) * dh];
            let mut sc: Vec<(f32, f32, usize)> = (0..ne)
                .map(|e| {
                    let g = &self.gate[(h * ne + e) * dh..(h * ne + e + 1) * dh];
                    let l: f32 = xr.iter().zip(g).map(|(a, b)| a * b).sum();
                    let p = if self.cfg.sigmoid { sigmoid(l) } else { l };
                    (p + self.bias[h * ne + e], p, e)
                })
                .collect();
            if !self.cfg.sigmoid {
                let m = sc.iter().map(|v| v.1).fold(f32::NEG_INFINITY, f32::max);
                let z: f32 = sc.iter().map(|v| (v.1 - m).exp()).sum();
                for v in sc.iter_mut() {
                    v.1 = (v.1 - m).exp() / z;
                    v.0 = v.1 + self.bias[h * ne + v.2];
                }
            }
            sc.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.2.cmp(&b.2)));
            sc.truncate(self.cfg.top_k);
            let z: f32 = sc.iter().map(|v| v.1).sum::<f32>();
            let norm = if self.cfg.route_norm { 1.0 / z.max(1e-12) } else { 1.0 };
            let r: Vec<(usize, f32)> = sc.iter().map(|v| (h * ne + v.2, v.1 * norm * self.cfg.route_scale)).collect();
            **rows[i].lock().unwrap() = r;
        });
        drop(rows);
        routes
    }

    /// `[t, hidden]` in, `[t, hidden]` out (row order kept).
    pub(crate) fn forward(&self, x: &[f32]) -> Vec<f32> {
        let (nh, dh, de) = (self.cfg.heads, self.d_head, self.cfg.expert_inter);
        let rows_n = x.len() / dh;
        let routes = self.route(x);
        keep_routes(&routes);
        let mut y = vec![0f32; rows_n * dh];
        // CUDA: every (token, head) row through its experts in one submission.
        if let Some(be) = crate::gpu::active().filter(|b| b.name().starts_with("cuda")) {
            let dev = self.device(be);
            let ok = dev.is_some_and(|dev| be.moe(x, rows_n, dh, de, &routes, dev, &mut y));
            if super::nn::trace() {
                eprintln!("[magi2 experts {rows_n} rows: uploaded {}, device {ok}]", dev.is_some());
            }
            if ok {
                return y;
            }
            y.iter_mut().for_each(|v| *v = 0.0);
        }
        let ne = nh * self.cfg.experts;
        // (token-head row, weight) per expert.
        let mut per: Vec<Vec<(usize, f32)>> = vec![Vec::new(); ne];
        for (i, r) in routes.iter().enumerate() {
            for &(e, w) in r {
                per[e].push((i, w));
            }
        }
        let outs: Vec<std::sync::Mutex<Vec<f32>>> = (0..ne).map(|_| std::sync::Mutex::new(Vec::new())).collect();
        let active: Vec<usize> = (0..ne).filter(|&e| !per[e].is_empty()).collect();
        crate::pool::run(active.len(), &|a| {
            let e = active[a];
            let rows = &per[e];
            let n = rows.len();
            let mut xg = vec![0f32; n * dh];
            for (r, &(i, _)) in rows.iter().enumerate() {
                xg[r * dh..(r + 1) * dh].copy_from_slice(&x[i * dh..(i + 1) * dh]);
            }
            let mut gu = vec![0f32; n * 2 * de];
            crate::gpu::on_cpu(|| crate::model::linear(&self.gate_up[e], 2 * de, dh, &xg, n, &mut gu));
            let h: Vec<f32> = gu
                .chunks(2 * de)
                .flat_map(|r| (0..de).map(move |j| swiglu7(r[j], r[de + j])))
                .collect();
            let mut o = vec![0f32; n * dh];
            crate::gpu::on_cpu(|| crate::model::linear(&self.w_down[e], dh, de, &h, n, &mut o));
            *outs[e].lock().unwrap() = o;
        });
        for (e, rows) in per.iter().enumerate() {
            if rows.is_empty() {
                continue;
            }
            let o = outs[e].lock().unwrap();
            for (r, &(i, w)) in rows.iter().enumerate() {
                y[i * dh..(i + 1) * dh]
                    .iter_mut()
                    .zip(&o[r * dh..(r + 1) * dh])
                    .for_each(|(a, &b)| *a += w * b);
            }
        }
        y
    }
}

/// `MultiHeadMoELayer`: norm, split, routed experts, merge, plus the shared expert and the
/// per-modality shared expert (both clamped SwiGLUs over the normalized rows).
struct MoeMlp<'a> {
    pre_norm: Vec<f32>,
    split: MLin<'a>,
    merge: MLin<'a>,
    moe: Moe<'a>,
    shared_fc1: MLin<'a>,
    shared_fc2: MLin<'a>,
    ms_fc1: MLin<'a>,
    ms_fc2: MLin<'a>,
    halves: bool,
}

impl<'a> MoeMlp<'a> {
    fn load(files: &'a ModelFiles, p: &str, cfg: &DitConfig, q: Quant, experts: Quant) -> Result<Self> {
        let (h, m) = (cfg.hidden, &cfg.moe);
        // MAGI-2's names: `shared_gate_up_proj` / `shared_down_proj`, `modality_gate_up_proj` /
        // `modality_down_proj` (the preview's `shared_expert_fc1` / `_fc2` and
        // `modality_specific_shared_expert_fc1` / `_fc2`).
        let full = files.has(&format!("{p}.shared_gate_up_proj.weight"));
        let n = |a: &str, b: &str| format!("{p}.{}", if full { a } else { b });
        Ok(Self {
            pre_norm: vecf(files, &format!("{p}.pre_norm.weight"), 3 * h)?,
            split: MLin::load(files, &format!("{p}.split_linear"), 1, m.split, h, q)?,
            merge: MLin::load(files, &format!("{p}.merge_linear"), 1, h, m.split, q)?,
            moe: Moe::load(files, &format!("{p}.moe_mlp"), m, m.split, experts)?,
            shared_fc1: MLin::load(files, &n("shared_gate_up_proj", "shared_expert_fc1"), 1, 2 * m.shared_inter, h, q)?,
            shared_fc2: MLin::load(files, &n("shared_down_proj", "shared_expert_fc2"), 1, h, m.shared_inter, q)?,
            ms_fc1: MLin::load(
                files,
                &n("modality_gate_up_proj", "modality_specific_shared_expert_fc1"),
                3,
                2 * m.modality_inter,
                h,
                q,
            )?,
            ms_fc2: MLin::load(
                files,
                &n("modality_down_proj", "modality_specific_shared_expert_fc2"),
                3,
                h,
                m.modality_inter,
                q,
            )?,
            halves: full && m.gate_up == GateUp::Halves,
        })
    }

    fn forward(&self, x: &[f32], counts: &[usize; 3]) -> Vec<f32> {
        let h = self.split.n_in;
        let mut xn = x.to_vec();
        rms_mm(&mut xn, h, &self.pre_norm, counts, 1);
        let mi = self.split.forward(&xn, counts);
        let mo = self.moe.forward(&mi);
        let mut y = self.merge.forward(&mo, counts);
        let s = swiglu7_rows(&self.shared_fc1.forward(&xn, counts), self.shared_fc2.n_in, self.halves);
        let s = self.shared_fc2.forward(&s, counts);
        let ms = swiglu7_rows(&self.ms_fc1.forward(&xn, counts), self.ms_fc2.n_in, self.halves);
        let ms = self.ms_fc2.forward(&ms, counts);
        y.iter_mut().zip(s.iter().zip(&ms)).for_each(|(a, (b, c))| *a += b + c);
        y
    }
}

enum Mlp<'a> {
    Dense(Dense<'a>),
    Moe(Box<MoeMlp<'a>>),
}

struct Layer<'a> {
    attn: Attention<'a>,
    mlp: Mlp<'a>,
    mhc: Mhc<'a>,
}

/// The transformer (see the module docs).
pub struct Dit<'a> {
    pub cfg: DitConfig,
    adapters: Adapters<'a>,
    layers: Vec<Layer<'a>>,
    /// The device's whole-pass session (asked for at the first pass on an accelerator; None
    /// inside: it has none).
    session: std::sync::Mutex<Option<Option<Box<dyn dev::Session>>>>,
    /// The adapters' weights as float32 for the session (made at its first pass).
    adapters_f32: std::sync::OnceLock<Option<AdaptersF32>>,
}

/// [`Adapters`]' weights as float32: the embedders' weights and biases, the final norms and the
/// heads' weights.
struct AdaptersF32 {
    embed: [(Vec<f32>, Vec<f32>); 3],
    head: [(Vec<f32>, Vec<f32>); 2],
}

impl AdaptersF32 {
    /// None for a weight whose rows cannot be read (Hadamard-folded).
    fn new(a: &Adapters) -> Option<Self> {
        let w = |l: &DLin| {
            let rows: Vec<u32> = (0..l.n_out as u32).collect();
            let mut v = vec![0f32; l.n_out * l.n_in];
            l.w.rows(&rows, l.n_in, &mut v).then_some(v)
        };
        let b = |l: &DLin| l.b.clone().unwrap_or_else(|| vec![0.0; l.n_out]);
        Some(Self {
            embed: [(w(&a.video)?, b(&a.video)), (w(&a.audio)?, b(&a.audio)), (w(&a.text)?, b(&a.text))],
            head: [(a.norm_video.clone(), w(&a.out_video)?), (a.norm_audio.clone(), w(&a.out_audio)?)],
        })
    }
}

impl<'a> Dit<'a> {
    /// Loads `cfg`'s layers from `files` (the checkpoint's names), the projections at `q`
    /// (bf16 as stored, or quantized at load).
    pub fn load(cfg: DitConfig, files: &'a ModelFiles, q: Quant) -> Result<Self> {
        Self::load_with(cfg, files, q, q, None)
    }

    /// [`Self::load`] with the routed experts at `experts` (the dense projections at `q`), and
    /// only the layers `only` (in order; parity checks of a few real layers).
    pub fn load_with(cfg: DitConfig, files: &'a ModelFiles, q: Quant, experts: Quant, only: Option<&[usize]>) -> Result<Self> {
        let adapters = Adapters::load(files, cfg.width(), cfg.video_in, cfg.audio_in, cfg.text_in, cfg.head_dim)?;
        let which: Vec<usize> = only.map_or_else(|| (0..cfg.layers).collect(), <[usize]>::to_vec);
        let mut layers = Vec::with_capacity(which.len());
        for l in which {
            let p = format!("block.layers.{l}");
            let nm = cfg.modalities(l);
            let attn = Attention::load(
                files,
                &format!("{p}.attention"),
                cfg.hidden,
                cfg.heads(),
                cfg.kv_heads,
                cfg.head_dim,
                nm,
                cfg.sink_tokens,
                true,
                q,
            )
            .with_context(|| format!("MAGI-2 layer {l} attention"))?;
            let mlp = if cfg.is_moe(l) {
                Mlp::Moe(Box::new(
                    MoeMlp::load(files, &format!("{p}.mlp"), &cfg, q, experts).with_context(|| format!("MAGI-2 layer {l} MoE"))?,
                ))
            } else {
                let mut d = Dense::load(files, &format!("{p}.mlp"), cfg.dense_up, cfg.hidden, cfg.ffn, nm, q)
                    .with_context(|| format!("MAGI-2 layer {l} MLP"))?;
                d.halves = cfg.mhc == MhcLayout::Fused && cfg.moe.gate_up == GateUp::Halves;
                Mlp::Dense(d)
            };
            let mhc = Mhc::load(files, &p, &cfg, nm).with_context(|| format!("MAGI-2 layer {l} mHC"))?;
            layers.push(Layer { attn, mlp, mhc });
        }
        Ok(Self {
            cfg,
            adapters,
            layers,
            session: std::sync::Mutex::new(None),
            adapters_f32: std::sync::OnceLock::new(),
        })
    }

    /// The velocities of every token (`[t, max(video_in, audio_in)]`, token order; text rows
    /// zero).
    pub fn forward(&self, p: &Packed) -> Result<Vec<f32>> {
        Ok(self.forward_on(p, Some(dev::Opts::from_env()))?.0)
    }

    /// [`Self::forward`], the layers in one pass of the device's session with `opts` when there
    /// is one (None: one operation at a time); whether they were.
    pub fn forward_on(&self, p: &Packed, opts: Option<dev::Opts>) -> Result<(Vec<f32>, bool)> {
        let width = self.cfg.width();
        let tc = self.cfg.time_channels;
        if !p.time.is_empty() && p.time.len() != p.len() * tc {
            bail!("MAGI-2: {} time values for {} tokens of {tc}", p.time.len(), p.len());
        }
        let ord = Order::new(&p.modality);
        if let Some(v) = opts.and_then(|o| self.device_pass(p, &ord, o)) {
            return Ok((v, true));
        }
        let (mut x, rope) = self.adapters.embed(p, width)?;
        if !p.time.is_empty() {
            for (r, tr) in x.chunks_mut(width).zip(p.time.chunks(tc)) {
                r[..tc].copy_from_slice(tr);
            }
        }
        let mut s = ord.sort(&x, width);
        drop(x);
        let keys = Keys::Segments(&p.cu);
        for layer in &self.layers {
            s = self.layer(layer, &s, &ord, &rope, &keys);
        }
        let x = ord.unsort(&s, width);
        Ok((self.adapters.head(&x, &p.modality, width), false))
    }

    /// The whole forward in one pass of the device's session (`dev::Session`: the embedders,
    /// every layer and the heads), the velocities in token order; None when there is none, it
    /// declined or `OXINFER_MAGI2_SESSION=0` (the caller then runs one operation at a time).
    fn device_pass(&self, p: &Packed, ord: &Order, opts: dev::Opts) -> Option<Vec<f32>> {
        if !opts.on {
            return None;
        }
        let be = crate::gpu::active()?;
        let mut sess = self.session.lock().unwrap_or_else(|e| e.into_inner());
        let sess = sess.get_or_insert_with(|| be.magi2_session()).as_mut()?;
        let mut model = self.dev_model(be)?;
        (model.chunk, model.split_attention, model.moe_tile) = (opts.chunk, opts.split_attention, opts.moe_tile);
        let a = &self.adapters;
        let ins = [a.video.n_in, a.audio.n_in, a.text.n_in];
        if !p.rows_ok() || p.coords.len() != p.len() || ins.iter().any(|&n| n > p.cin) {
            return None;
        }
        let rope = Rope::new(&p.coords, &a.bands).ok()?;
        let perm: Vec<u32> = ord.perm.iter().map(|&i| i as u32).collect();
        let (cos, sin) = (
            nn::gather(&rope.cos, rope.half, &ord.perm),
            nn::gather(&rope.sin, rope.half, &ord.perm),
        );
        drop(rope);
        // Each modality's rows (their embedder's n_in values), in sorted order.
        let mut x = Vec::with_capacity(ord.counts.iter().zip(ins).map(|(c, n)| c * n).sum());
        let mut r0 = 0;
        for (m, &c) in ord.counts.iter().enumerate() {
            for &tok in &ord.perm[r0..r0 + c] {
                p.row_into(tok, ins[m], &mut x);
            }
            r0 += c;
        }
        let tc = self.cfg.time_channels;
        let time = if p.time.is_empty() {
            Vec::new()
        } else {
            nn::gather(&p.time, tc, &ord.perm)
        };
        let input = dev::Input {
            x: &x,
            time: &time,
            time_channels: tc,
            counts: ord.counts,
            perm: &perm,
            cu: &p.cu,
            cos: &cos,
            sin: &sin,
        };
        let mut out = Vec::new();
        let ok = sess.forward(&model, &input, &mut out);
        if nn::trace() {
            eprintln!(
                "[magi2 whole-pass session over {} rows: {}]",
                perm.len(),
                if ok { "device" } else { "declined" }
            );
        }
        if !ok {
            return None;
        }
        // Back to token order (rows of the heads' width, or of the residual's for a probe:
        // `Dit::probe_layers`).
        let cout = out.len() / ord.perm.len().max(1);
        let mut v = vec![0f32; out.len()];
        for (i, &tok) in ord.perm.iter().enumerate() {
            v[tok * cout..(tok + 1) * cout].copy_from_slice(&out[i * cout..(i + 1) * cout]);
        }
        Some(v)
    }

    /// The layers as a device session takes them (None: a weight has no device copy).
    fn dev_model<'s>(&'s self, be: &dyn crate::gpu::Backend) -> Option<dev::Model<'s>> {
        fn dl<'s>(l: &'s Lin<'_>, n_out: usize, n_in: usize) -> Option<crate::gpu::dit::Lin<'s>> {
            Some(crate::gpu::dit::Lin {
                w: l.as_ref(),
                dev: l.device_weight_unfolded(n_out, n_in)?,
                n_out,
                n_in,
                bias: None,
                side: None,
                side_gains: Vec::new(),
                rot: None,
            })
        }
        fn ml<'s>(m: &'s MLin<'_>) -> Option<Vec<crate::gpu::dit::Lin<'s>>> {
            m.w.iter().map(|l| dl(l, m.n_out, m.n_in)).collect()
        }
        fn one<'s>(m: &'s MLin<'_>) -> Option<crate::gpu::dit::Lin<'s>> {
            if m.w.len() != 1 {
                return None;
            }
            dl(&m.w[0], m.n_out, m.n_in)
        }
        let half = |h: &'s MhcHalf<'a>| dev::MhcHalf {
            phi: &h.phi_t,
            sets: h.phi.len(),
            alpha: h.alpha.map(|a| a * h.scale),
            bias: [&h.bias_pre[..], &h.bias_post, &h.bias_res].concat(),
        };
        let mut layers = Vec::with_capacity(self.layers.len());
        for l in &self.layers {
            let a = &l.attn;
            let attn = dev::Attn {
                pre_norm: &a.pre_norm,
                qkv: ml(&a.qkv)?,
                gate: ml(a.gate.as_ref()?)?,
                proj: ml(&a.proj)?,
                q_norm: &a.q_norm,
                k_norm: &a.k_norm,
                sinks: a.sinks.as_deref(),
            };
            let mlp = match &l.mlp {
                Mlp::Dense(d) => dev::Mlp::Dense(dev::Dense {
                    pre_norm: &d.pre_norm,
                    up: ml(&d.up)?,
                    down: ml(&d.down)?,
                    halves: d.halves,
                }),
                Mlp::Moe(m) => {
                    let e = &m.moe;
                    dev::Mlp::Moe(Box::new(dev::Moe {
                        pre_norm: &m.pre_norm,
                        split: one(&m.split)?,
                        merge: one(&m.merge)?,
                        shared_up: one(&m.shared_fc1)?,
                        shared_down: one(&m.shared_fc2)?,
                        modal_up: ml(&m.ms_fc1)?,
                        modal_down: ml(&m.ms_fc2)?,
                        halves: m.halves,
                        router: &e.gate,
                        bias: &e.bias,
                        experts: e.device(be)?,
                        gate_up: &e.gate_up,
                        down: &e.w_down,
                        heads: e.cfg.heads,
                        experts_per_head: e.cfg.experts,
                        top_k: e.cfg.top_k,
                        d_expert: e.cfg.expert_inter,
                        route_scale: e.cfg.route_scale,
                        route_norm: e.cfg.route_norm,
                        sigmoid: e.cfg.sigmoid,
                    }))
                }
            };
            layers.push(dev::Layer {
                attn,
                mlp,
                mhc: dev::Mhc {
                    norm: &l.mhc.norm,
                    attn: half(&l.mhc.attn),
                    mlp: half(&l.mhc.mlp),
                },
            });
        }
        let af = self.adapters_f32.get_or_init(|| AdaptersF32::new(&self.adapters)).as_ref()?;
        let a = &self.adapters;
        let adapters = dev::Adapters {
            embed: [0, 1, 2].map(|i| (&af.embed[i].0[..], &af.embed[i].1[..], [a.video.n_in, a.audio.n_in, a.text.n_in][i])),
            head: [0, 1].map(|i| (&af.head[i].0[..], &af.head[i].1[..], [a.out_video.n_out, a.out_audio.n_out][i])),
        };
        Some(dev::Model {
            layers,
            adapters,
            streams: self.cfg.streams,
            hidden: self.cfg.hidden,
            heads: self.cfg.heads(),
            kv_heads: self.cfg.kv_heads,
            head_dim: self.cfg.head_dim,
            rope_half: 3 * self.adapters.bands.len(),
            key: self.layers.as_ptr() as usize,
            chunk: 0,
            split_attention: false,
            moe_tile: 0,
        })
    }

    fn layer(&self, l: &Layer, s: &[f32], ord: &Order, rope: &Rope, keys: &Keys) -> Vec<f32> {
        let (input, post, res) = l.mhc.pre(&l.mhc.attn, s, &ord.counts);
        let a = l.attn.forward(&input, ord, rope, keys);
        let s = l.mhc.post(s, &a, &post, &res);
        let (input, post, res) = l.mhc.pre(&l.mhc.mlp, &s, &ord.counts);
        let m = match &l.mlp {
            Mlp::Dense(d) => d.forward(&input, &ord.counts),
            Mlp::Moe(m) => m.forward(&input, &ord.counts),
        };
        l.mhc.post(&s, &m, &post, &res)
    }
}

/// Parity checks one layer at a time (`examples/magi2_parity.rs`): a pass's tables after the
/// pre-adapter ([`Dit::probe`]); the residual goes between layers in token order.
#[doc(hidden)]
pub struct Probe {
    ord: Order,
    rope: Rope,
    cu: Vec<usize>,
    modality: Vec<u8>,
    p: Packed,
}

/// Each head-row's `(head * experts + expert, weight)`.
type Routes = Vec<Vec<(usize, f32)>>;

thread_local! {
    /// The routed selections of the last MoE layer this thread ran on the host, while kept
    /// ([`capture_routes`]).
    static ROUTES: std::cell::RefCell<Option<Routes>> = const { std::cell::RefCell::new(None) };
    /// A residual (`[t, streams * hidden]`, modality order) the device session takes in place of
    /// its embedders, handing back the residual after its layers in place of the heads
    /// ([`Dit::probe_layers`]).
    static PROBE_RESIDUAL: std::cell::RefCell<Option<Vec<f32>>> = const { std::cell::RefCell::new(None) };
    /// The device session's (`cuda_magi2`), while kept ([`capture_session_routes`]).
    static SESSION_ROUTES: std::cell::RefCell<Option<Vec<u32>>> = const { std::cell::RefCell::new(None) };
}

fn keep_routes(r: &[Vec<(usize, f32)>]) {
    ROUTES.with(|c| {
        if let Some(v) = c.borrow_mut().as_mut() {
            v.clear();
            v.extend_from_slice(r);
        }
    });
}

/// Parity checks: whether the host's MoE layers on this thread keep their selections from now
/// on (each head-row's `(head * experts + expert, weight)`, rows in modality order), for
/// [`take_routes`].
#[doc(hidden)]
pub fn capture_routes(on: bool) {
    ROUTES.with(|c| *c.borrow_mut() = on.then(Vec::new));
}

/// See [`capture_routes`]: the last MoE layer's selections.
#[doc(hidden)]
pub fn take_routes() -> Option<Routes> {
    ROUTES.with(|c| c.borrow_mut().as_mut().map(std::mem::take))
}

/// Parity checks: whether the device session keeps the selections of its last MoE layer's last
/// chunk of rows (`[rows][heads][top_k]` of `head * experts + expert`, modality order), for
/// [`take_session_routes`].
#[doc(hidden)]
pub fn capture_session_routes(on: bool) {
    SESSION_ROUTES.with(|c| *c.borrow_mut() = on.then(Vec::new));
}

/// See [`capture_session_routes`].
#[doc(hidden)]
pub fn take_session_routes() -> Option<Vec<u32>> {
    SESSION_ROUTES.with(|c| c.borrow_mut().as_mut().map(std::mem::take))
}

/// See [`Dit::probe_layers`]: the residual a device session takes in place of its embedders.
#[cfg_attr(
    not(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32")))),
    allow(dead_code)
)]
pub(crate) fn take_probe_residual() -> Option<Vec<f32>> {
    PROBE_RESIDUAL.with(|c| c.borrow_mut().take())
}

#[cfg_attr(
    not(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32")))),
    allow(dead_code)
)]
pub(crate) fn session_routes_wanted() -> bool {
    SESSION_ROUTES.with(|c| c.borrow().is_some())
}

#[cfg_attr(
    not(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32")))),
    allow(dead_code)
)]
pub(crate) fn put_session_routes(v: Vec<u32>) {
    SESSION_ROUTES.with(|c| {
        if let Some(s) = c.borrow_mut().as_mut() {
            *s = v;
        }
    });
}

impl Dit<'_> {
    /// Parity checks: `p` through the pre-adapter; the residual (`[t, streams * hidden]`, token
    /// order) and the tables [`Self::probe_layers`] needs.
    #[doc(hidden)]
    pub fn probe(&self, p: &Packed) -> Result<(Probe, Vec<f32>)> {
        let width = self.cfg.width();
        let (mut x, rope) = self.adapters.embed(p, width)?;
        let tc = self.cfg.time_channels;
        if !p.time.is_empty() {
            if p.time.len() != p.len() * tc {
                bail!("MAGI-2: {} time values for {} tokens of {tc}", p.time.len(), p.len());
            }
            for (r, tr) in x.chunks_mut(width).zip(p.time.chunks(tc)) {
                r[..tc].copy_from_slice(tr);
            }
        }
        let pr = Probe {
            ord: Order::new(&p.modality),
            rope,
            cu: p.cu.clone(),
            modality: p.modality.clone(),
            p: p.clone(),
        };
        Ok((pr, x))
    }

    /// Parity checks: the loaded layers over the residual `s` (token order, in and out), in one
    /// pass of the device's session with `opts` (None: one operation at a time); whether the
    /// session ran (when asked and it declines, `s` comes back unchanged).
    #[doc(hidden)]
    pub fn probe_layers(&self, pr: &Probe, s: &[f32], opts: Option<dev::Opts>) -> (Vec<f32>, bool) {
        let width = self.cfg.width();
        let mut s = pr.ord.sort(s, width);
        if let Some(o) = opts {
            PROBE_RESIDUAL.with(|c| *c.borrow_mut() = Some(s));
            let out = self.device_pass(&pr.p, &pr.ord, o);
            let unused = take_probe_residual();
            return match (out, unused) {
                (Some(v), None) if v.len() == pr.p.len() * width => (v, true),
                (_, Some(s)) => (pr.ord.unsort(&s, width), false),
                _ => (vec![0.0; pr.p.len() * width], false),
            };
        }
        for layer in &self.layers {
            s = self.layer(layer, &s, &pr.ord, &pr.rope, &Keys::Segments(&pr.cu));
        }
        (pr.ord.unsort(&s, width), false)
    }

    /// Parity checks: the post-adapter over the residual `s` (token order).
    #[doc(hidden)]
    pub fn probe_head(&self, pr: &Probe, s: &[f32]) -> Vec<f32> {
        self.adapters.head(s, &pr.modality, self.cfg.width())
    }

    /// Parity checks: `perm[i]`, the token at row `i` of modality order (the order of the
    /// selections [`take_routes`] and [`take_session_routes`] give).
    #[doc(hidden)]
    pub fn probe_perm<'p>(&self, pr: &'p Probe) -> &'p [usize] {
        &pr.ord.perm
    }
}

/// The device session's pass against the host's on a small random transformer of the device's
/// shapes (heads of 128, four streams, MoE heads of 256). It installs the CUDA backend for the
/// test process (active only inside `gpu::with_test_gpu`, so the CPU tests beside it stay on the
/// CPU), and runs with `OXINFER_MAGI2_CUDA_TEST=1` (or `OXINFER_REQUIRE_CUDA=1`,
/// which also fails it without an NVIDIA GPU) only: `cargo test --lib magi2::dit::dev_tests`.
#[cfg(all(test, feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32"))))]
mod dev_tests {
    use super::*;
    use crate::magi2::data::{self, Dims, Item};

    fn cuda_on() -> bool {
        let require = std::env::var_os("OXINFER_REQUIRE_CUDA").is_some_and(|v| v != "0");
        if !require && std::env::var_os("OXINFER_MAGI2_CUDA_TEST").is_none() {
            return false;
        }
        if !crate::gpu::initialized() {
            let plat = crate::platform::detect();
            let Some(g) = plat.gpus.iter().find(|g| g.kind == crate::platform::GpuKind::Cuda) else {
                assert!(!require, "OXINFER_REQUIRE_CUDA: no CUDA device");
                return false;
            };
            match crate::cuda::CudaBackend::new(g.index) {
                Ok(b) => crate::gpu::install_for_tests(Some(Box::new(b))),
                Err(e) => panic!("{e}"),
            }
        }
        let on = crate::gpu::with_test_gpu(|| crate::gpu::active().is_some_and(|b| b.name().starts_with("cuda")));
        assert!(on || !require, "OXINFER_REQUIRE_CUDA: the CUDA backend is not active");
        on
    }

    /// Heads of 128, four streams, MoE heads of 256 over `experts` experts, `top_k` of them.
    fn config(experts: usize, top_k: usize) -> DitConfig {
        let mut c = super::super::tiny::preview_config();
        c.hidden = 512;
        c.head_dim = 128;
        c.q_heads = 4;
        c.kv_heads = 4;
        c.video_in = 16;
        c.audio_in = 16;
        c.text_in = 64;
        c.ffn = 256;
        c.time_channels = 64;
        c.moe.heads = 2;
        c.moe.split = 512;
        c.moe.experts = experts;
        c.moe.top_k = top_k;
        c.moe.expert_inter = 128;
        c.moe.shared_inter = 128;
        c.moe.modality_inter = 128;
        c.moe.route_scale = 2.5;
        c
    }

    fn rel(a: &[f32], b: &[f32]) -> (f64, f64) {
        assert_eq!(a.len(), b.len());
        let (mut d, mut w, mut mx, mut mb) = (0f64, 0f64, 0f64, 0f64);
        for (&x, &y) in a.iter().zip(b) {
            d += ((x - y) as f64).powi(2);
            w += (y as f64).powi(2);
            mx = mx.max((x - y).abs() as f64);
            mb = mb.max(y.abs() as f64);
        }
        ((d / w.max(1e-30)).sqrt(), mx / mb.max(1e-30))
    }

    /// The guided packed batch of the tests (two items, 72 video tokens, 9 audio rows, 13 and
    /// 21 text rows).
    fn batch(c: &DitConfig) -> Packed {
        let mut r = super::super::tiny::Rng(5);
        let mut v = |n: usize| (0..n).map(|_| r.next()).collect::<Vec<f32>>();
        let d = Dims {
            c: c.video_in,
            t: 3,
            h: 4,
            w: 6,
            audio_c: c.audio_in,
            text_dim: c.text_in,
            time_channels: c.time_channels,
        };
        let (video, audio, text, null) = (v(c.video_in * 72), v(c.audio_in * 9), v(c.text_in * 13), v(c.text_in * 21));
        let item = |text| Item {
            video: &video,
            audio: &audio,
            text,
            images: &[],
            t: 0.62,
        };
        data::pack_preview(&[item(&text), item(&null)], &d)
    }

    /// The whole device pass against the host's: every expert active (no selection near a tie
    /// to flip between the two), the experts bf16 and Q4, the rows in one chunk and in chunks
    /// of 40, attention operands as halves and as pairs of halves.
    #[test]
    fn device_pass_matches_host() {
        crate::gpu::with_test_gpu(device_pass)
    }

    fn device_pass() {
        if !cuda_on() {
            return;
        }
        let c = config(8, 8);
        let dir = std::env::temp_dir().join(format!("oxinfer-magi2-dev-{}", std::process::id()));
        let path = dir.join("dit.safetensors");
        super::super::tiny::preview_tensors(&c, 23).write(&path).unwrap();
        let files = ModelFiles::open_file(&path, false).unwrap();
        let p = batch(&c);
        for experts in [Quant::Bf16, Quant::Q4] {
            let dit = Dit::load_with(c.clone(), &files, Quant::Bf16, experts, None).unwrap();
            let (host, on) = crate::gpu::on_cpu(|| dit.forward_on(&p, None)).unwrap();
            assert!(!on);
            for (chunk, split, moe_tile) in [(0, false, 0), (40, false, 0), (0, true, 0), (0, false, 128)] {
                let o = dev::Opts {
                    on: true,
                    chunk,
                    split_attention: split,
                    moe_tile,
                };
                let (out, on) = dit.forward_on(&p, Some(o)).unwrap();
                assert!(on, "the device declined the pass");
                let (l2, mx) = rel(&out, &host);
                eprintln!(
                    "magi2 device pass ({experts:?} experts, chunk {chunk}, split {split}, expert tiles {moe_tile}): rel L2 {l2:.2e}, max {mx:.2e}"
                );
                assert!(l2 < 2e-3 && mx < 5e-3, "rel L2 {l2:.2e}, max {mx:.2e}");
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// MAGI-2 (full)'s layout and proportions (`tiny::full_tensors_sized`): 8 query heads of
    /// 128 over 2 key / value heads (grouped-query attention), MoE heads of 512 (wider than the
    /// hidden size), the fused mHC projections; every expert active. The device pass against
    /// the host's, f16 and split attention operands.
    #[test]
    fn device_pass_full_layout_matches_host() {
        crate::gpu::with_test_gpu(device_pass_full)
    }

    fn device_pass_full() {
        if !cuda_on() {
            return;
        }
        let d = super::super::tiny::FullDims {
            hidden: 512,
            head_dim: 128,
            q_heads: 8,
            kv_heads: 2,
            split: 1024,
            moe_heads: 2,
            experts: 4,
            expert_inter: 128,
            shared_inter: 128,
            ffn: 256,
            inputs: [16, 16, 64],
        };
        let dir = std::env::temp_dir().join(format!("oxinfer-magi2-full-dev-{}", std::process::id()));
        let path = dir.join("model.safetensors");
        super::super::tiny::full_tensors_sized(31, &d).write(&path).unwrap();
        let files = ModelFiles::open(&dir, false).unwrap();
        let mut c = DitConfig::from_files(&files, DitConfig::magi2()).unwrap();
        assert_eq!((c.q_heads, c.kv_heads, c.head_dim, c.moe.split, c.moe.heads), (8, 2, 128, 1024, 2));
        c.moe.top_k = 4;
        c.time_channels = 64;
        let p = batch(&c);
        let dit = Dit::load_with(c.clone(), &files, Quant::Bf16, Quant::Bf16, None).unwrap();
        let (host, on) = crate::gpu::on_cpu(|| dit.forward_on(&p, None)).unwrap();
        assert!(!on);
        for split in [false, true] {
            let o = dev::Opts {
                on: true,
                chunk: 0,
                split_attention: split,
                moe_tile: 0,
            };
            let (out, on) = dit.forward_on(&p, Some(o)).unwrap();
            assert!(on, "the device declined the pass");
            let (l2, mx) = rel(&out, &host);
            eprintln!("magi2 device pass, MAGI-2 layout (split {split}): rel L2 {l2:.2e}, max {mx:.2e}");
            assert!(l2 < 2e-3 && mx < 5e-3, "rel L2 {l2:.2e}, max {mx:.2e}");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The device's top-k selection: 3 of 16 experts a head, the router's logits small (scores
    /// spread out, so few selections sit near a tie that the device's rounding could flip):
    /// one layer at a time and all four.
    #[test]
    fn device_routing_matches_host() {
        crate::gpu::with_test_gpu(device_routing)
    }

    fn device_routing() {
        if !cuda_on() {
            return;
        }
        let c = config(16, 3);
        let dir = std::env::temp_dir().join(format!("oxinfer-magi2-route-{}", std::process::id()));
        let path = dir.join("dit.safetensors");
        let mut t = super::super::tiny::preview_tensors(&c, 29);
        for (name, _, v) in t.list.iter_mut() {
            if name.ends_with("moe_mlp.gate") {
                v.iter_mut().for_each(|x| *x *= 0.25);
            }
        }
        t.write(&path).unwrap();
        let files = ModelFiles::open_file(&path, false).unwrap();
        let p = batch(&c);
        for only in [Some(&[1usize][..]), Some(&[2]), None] {
            let dit = Dit::load_with(c.clone(), &files, Quant::Bf16, Quant::Bf16, only).unwrap();
            let (host, _) = crate::gpu::on_cpu(|| dit.forward_on(&p, None)).unwrap();
            let o = dev::Opts {
                on: true,
                chunk: 0,
                split_attention: false,
                moe_tile: 0,
            };
            let (out, on) = dit.forward_on(&p, Some(o)).unwrap();
            assert!(on, "the device declined the pass");
            let (l2, mx) = rel(&out, &host);
            // Per token (its velocity row): a selection the device's rounding flipped moves a
            // few tokens a lot; a wrong selection would move most of them.
            let w = c.video_in.max(c.audio_in);
            let mut e: Vec<f64> = out
                .chunks(w)
                .zip(host.chunks(w))
                .filter(|(_, h)| h.iter().any(|&v| v != 0.0))
                .map(|(o, h)| rel(o, h).0)
                .collect();
            e.sort_by(f64::total_cmp);
            let (med, off) = (e[e.len() / 2], e.iter().filter(|&&v| v > 1e-2).count());
            eprintln!(
                "magi2 device routing (layers {only:?}): rel L2 {l2:.2e}, max {mx:.2e}; per token median {med:.2e}, {off} of {} past 1e-2",
                e.len()
            );
            assert!(
                med < 2e-3 && off * 20 <= e.len(),
                "median {med:.2e}, {off} of {} tokens past 1e-2",
                e.len()
            );
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
