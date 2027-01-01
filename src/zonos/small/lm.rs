//! ZONOS3-Small's hybrid decoder, using the official `zonos3_small` GGUF
//! layout. The LM consumes the first two codebooks and the text column.
//! Context audio can replace whole embeddings before normalization.

use crate::kernels::{self, add_inplace, axpy, dot, for_chunks};
use crate::zonos::file::{Gg, Mat, mul_multi};
use crate::zonos::lm::softmax;
use anyhow::{Result, ensure};

#[cfg(test)]
pub(crate) mod tiny;

#[cfg(target_arch = "x86_64")]
mod matvec;

fn project(m: &Mat, x: &[f32], exact: bool) -> Vec<f32> {
    let t = x.len() / m.n_in;
    #[cfg(target_arch = "x86_64")]
    if exact && t == 1 {
        let mut y = vec![0.; m.n_out];
        if !matvec::run(&[m.matrix()], x, &mut y) {
            mul_multi(&mut [(m, &mut y)], x, t, exact);
        }
        return y;
    }
    m.mul(x, t, exact)
}

const TEXT: usize = 41088;
const AUDIO: usize = 4098;
const BOOKS: usize = 10;

struct Gdn {
    inner: Mat,
    conv: Vec<f32>,
    decay: Vec<f32>,
    bias: Vec<f32>,
    norm: Vec<f32>,
    keys: usize,
}

struct Attention {
    inner: Mat,
    temperature: Vec<f32>,
    kv_heads: usize,
    eps: f32,
}

enum Mixer {
    Delta(Gdn),
    Global(Attention),
}

struct Experts {
    gate: Vec<Mat>,
    up: Vec<Mat>,
    down: Vec<Mat>,
    latent_down: Mat,
    latent_up: Mat,
    router: Mat,
    bias: Vec<f32>,
    top: usize,
}

enum Ffn {
    Dense { gate: Mat, up: Mat, down: Mat },
    Routed(Experts),
}

struct Layer {
    attn_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    mixer: Mixer,
    output: Mat,
    ffn: Ffn,
}

pub(super) struct Lm {
    audio_embeddings: [Mat; 2],
    text_embeddings: Mat,
    layers: Vec<Layer>,
    queries: Vec<f32>,
    inv_freq: Vec<f32>,
    norm: Vec<f32>,
    audio_head: Mat,
    text_head: Mat,
    eps: f32,
    cap: f32,
    context: usize,
    block: usize,
    exact: bool,
    pub(super) tokenizer_json: String,
    pub(super) weight_bytes: usize,
}

#[derive(Default, Clone)]
pub(super) struct State {
    pub(super) pos: usize,
    // Two arrays per layer: recurrent state and convolution tail, or keys and values.
    layers: Vec<(Vec<f32>, Vec<f32>)>,
}

impl Lm {
    pub(super) fn load(g: &Gg, exact: bool) -> Result<Self> {
        let dim = |key: &str, limit: usize| -> Result<usize> {
            let v = g.usize(key)?;
            ensure!((1..=limit).contains(&v), "zonos3_small: invalid {key} {v}");
            Ok(v)
        };
        let n = dim("block_count", 48)?;
        let d = dim("embedding_length", 2560)?;
        let h = dim("attention.head_count", 32)?;
        let kv = dim("attention.head_count_kv", 4)?;
        let hd = dim("head_dim", 128)?;
        let k = dim("gdn.head_count_k", 12)?;
        let v = dim("gdn.head_count", 24)?;
        let width = dim("gdn.head_dim", 128)?;
        let ff = dim("feed_forward_length", 5120)?;
        let e = dim("expert_count", 256)?;
        let top = dim("expert_used_count", e)?;
        let latent = dim("expert_latent_length", 640)?;
        let hidden = dim("expert_feed_forward_length", 2560)?;
        let block = dim("attnres.block_layers", n)?;
        let context = dim("context_length", 16384)?;
        ensure!(
            h.is_multiple_of(kv)
                && hd.is_multiple_of(2)
                && v.is_multiple_of(k)
                && g.usize("gdn.conv_kernel")? == 4
                && g.usize("moe.start_layer")? == 1
                && g.str("attention.pattern")? == "gdn3_global1"
                && g.str("residual.type")? == "block_attnres",
            "unsupported ZONOS3-Small layer layout"
        );
        for (key, expected) in [
            ("text_vocab", TEXT),
            ("audio_vocab", AUDIO),
            ("codebook_size", AUDIO - 2),
            ("eoa_id", AUDIO - 2),
            ("audio_pad_id", AUDIO - 1),
            ("n_codebooks", BOOKS),
            ("context_codebooks", 2),
            ("tokenizer.offset", 4),
            ("tokenizer.bos", 2),
            ("tokenizer.eos", 3),
            ("chat_format", 1),
        ] {
            ensure!(g.usize(key)? == expected, "zonos3_small: expected {key} = {expected}");
        }
        let positive = |key: &str| -> Result<f32> {
            let v = g.f64(key)? as f32;
            ensure!(v.is_finite() && v > 0., "zonos3_small: invalid {key}");
            Ok(v)
        };
        let theta = positive("rope.freq_base")?;
        let qk_eps = positive("attention.qk_norm_epsilon")?;
        let mut layers = Vec::with_capacity(n);
        for i in 0..n {
            let name = |suffix: &str| format!("blk.{i}.{suffix}");
            let mat = |suffix, rows, cols| g.mat(&name(suffix), rows, cols);
            let vector = |suffix, len| g.f32(&name(suffix), &[len]);
            let (mixer, out_dim) = if i % 4 == 3 {
                let attn = Attention {
                    inner: mat("attn_in.weight", (h + 2 * kv) * hd + h, d)?,
                    temperature: vector("attn_temp", h)?,
                    kv_heads: kv,
                    eps: qk_eps,
                };
                (Mixer::Global(attn), h * hd)
            } else {
                let channels = (2 * k + v) * width;
                let gdn = Gdn {
                    inner: mat("gdn_in.weight", channels + v * width + 2 * v, d)?,
                    conv: g.f32(&name("gdn_conv.weight"), &[channels, 4])?,
                    decay: vector("gdn_A_log", v)?.iter().map(|a| -a.exp()).collect(),
                    bias: vector("gdn_dt_bias", v)?,
                    norm: vector("gdn_norm.weight", width)?,
                    keys: k,
                };
                (Mixer::Delta(gdn), v * width)
            };
            let ffn = if i == 0 {
                Ffn::Dense {
                    gate: mat("ffn_gate.weight", ff, d)?,
                    up: mat("ffn_up.weight", ff, d)?,
                    down: mat("ffn_down.weight", d, ff)?,
                }
            } else {
                Ffn::Routed(Experts {
                    gate: g.mats(&name("ffn_gate_exps.weight"), e, hidden, latent)?,
                    up: g.mats(&name("ffn_up_exps.weight"), e, hidden, latent)?,
                    down: g.mats(&name("ffn_down_exps.weight"), e, latent, hidden)?,
                    latent_down: mat("ffn_latent_down.weight", latent, d)?,
                    latent_up: mat("ffn_latent_up.weight", d, latent)?,
                    router: mat("router.weight", e, d)?,
                    bias: vector("router_bias", e)?,
                    top,
                })
            };
            layers.push(Layer {
                attn_norm: vector("attn_norm.weight", d)?,
                ffn_norm: vector("ffn_norm.weight", d)?,
                mixer,
                output: mat("attn_output.weight", d, out_dim)?,
                ffn,
            });
        }
        Ok(Self {
            audio_embeddings: [g.mat("audio_embd.0.weight", AUDIO, d)?, g.mat("audio_embd.1.weight", AUDIO, d)?],
            text_embeddings: g.mat("text_embd.weight", TEXT + 1, d)?,
            layers,
            inv_freq: (0..hd / 2).map(|j| theta.powf((2 * j) as f32 / hd as f32).recip()).collect(),
            queries: g.f32("attnres_q.weight", &[2 * n + 1, d])?,
            norm: g.f32("output_norm.weight", &[d])?,
            audio_head: g.mat("output.weight", BOOKS * AUDIO, d)?,
            text_head: g.mat("output_text.weight", TEXT, d)?,
            eps: positive("attention.layer_norm_rms_epsilon")?,
            cap: positive("logit_softcap")?,
            context,
            block,
            exact,
            tokenizer_json: g.str("tokenizer.json")?.to_owned(),
            weight_bytes: usize::try_from(g.path.metadata()?.len())?,
        })
    }

    pub(super) fn dim(&self) -> usize {
        self.norm.len()
    }
    pub(super) fn audio_len(&self) -> usize {
        self.audio_head.n_out
    }
    pub(super) fn text_len(&self) -> usize {
        self.text_head.n_out
    }

    fn logits(&self, head: &Mat, x: &[f32]) -> Vec<f32> {
        let mut y = project(head, x, self.exact);
        for_chunks(&mut y, 4096, true, |_, row| {
            for v in row {
                *v = self.cap * (*v / self.cap).tanh();
            }
        });
        y
    }
    pub(super) fn audio(&self, x: &[f32]) -> Vec<f32> {
        self.logits(&self.audio_head, x)
    }
    pub(super) fn text(&self, x: &[f32]) -> Vec<f32> {
        self.logits(&self.text_head, x)
    }

    /// Hidden rows of one chunk. Each override is a chunk-local row number and
    /// a full reference embedding, before the input RMS normalization.
    pub(super) fn forward(&self, st: &mut State, tokens: &[[u32; 11]], overrides: &[(usize, &[f32])]) -> Result<Vec<f32>> {
        let (t, d) = (tokens.len(), self.dim());
        ensure!(
            t > 0 && t <= self.context.saturating_sub(st.pos),
            "ZONOS3-Small: {t} rows at {} exceed the {} row context or are empty",
            st.pos,
            self.context
        );
        let mut x = vec![0f32; t * d];
        let mut buf = vec![0f32; d];
        for (row, ids) in x.chunks_mut(d).zip(tokens) {
            ensure!(
                ids[..BOOKS].iter().all(|&id| (id as usize) < AUDIO) && ids[BOOKS] as usize <= TEXT,
                "invalid ZONOS3-Small token"
            );
            self.audio_embeddings[0].row(ids[0] as usize, row);
            self.audio_embeddings[1].row(ids[1] as usize, &mut buf);
            add_inplace(row, &buf);
            self.text_embeddings.row(ids[BOOKS] as usize, &mut buf);
            add_inplace(row, &buf);
        }
        for &(r, v) in overrides {
            ensure!(
                r < t && v.len() == d,
                "ZONOS3-Small context row needs {d} values at a valid position"
            );
            x[r * d..(r + 1) * d].copy_from_slice(v);
        }
        for row in x.chunks_mut(d) {
            kernels::scale_inplace(row, inv_rms(row, self.eps));
        }
        st.layers.resize_with(self.layers.len(), Default::default);
        // Global attention layers and all their query and key heads share these angles.
        let (cos, sin) = kernels::rope_tables(&(st.pos..st.pos + t).collect::<Vec<_>>(), &self.inv_freq);
        let eval = || {
            let mut bank = Vec::new();
            let mut queries = self.queries.chunks_exact(d);
            for (i, (l, cache)) in self.layers.iter().zip(&mut st.layers).enumerate() {
                let a = mix(&bank, &x, queries.next().unwrap(), &l.attn_norm, self.eps);
                let o = match &l.mixer {
                    Mixer::Global(m) => m.run(&a, t, st.pos, cache, (&cos, &sin), self.exact),
                    Mixer::Delta(m) => m.run(&a, t, cache, self.exact),
                };
                let y = project(&l.output, &o, self.exact);
                if i.is_multiple_of(self.block) {
                    bank.push(std::mem::replace(&mut x, y));
                } else {
                    add_inplace(&mut x, &y);
                }
                let f = mix(&bank, &x, queries.next().unwrap(), &l.ffn_norm, self.eps);
                let y = match &l.ffn {
                    Ffn::Dense { gate, up, down } => {
                        let mut g = vec![0.; t * gate.n_out];
                        let mut u = vec![0.; t * up.n_out];
                        mul_multi(&mut [(gate, &mut g), (up, &mut u)], &f, t, self.exact);
                        kernels::silu_mul(&mut g, &u);
                        project(down, &g, self.exact)
                    }
                    Ffn::Routed(m) => m.run(&f, t, self.eps, self.exact),
                };
                add_inplace(&mut x, &y);
            }
            st.pos += t;
            mix(&bank, &x, queries.next().unwrap(), &self.norm, self.eps)
        };
        Ok(if self.exact {
            kernels::exact_prefill_here(eval)
        } else {
            kernels::lm_prefill(eval)
        })
    }
}

fn inv_rms(x: &[f32], eps: f32) -> f32 {
    (dot(x, x) / x.len() as f32 + eps).sqrt().recip()
}

/// Block AttnRes. The embedding and each finished residual block compete
/// with the current partial sum. The learned query scores normalized rows,
/// while the weighted sum uses the original values.
fn mix(bank: &[Vec<f32>], x: &[f32], q: &[f32], norm: &[f32], eps: f32) -> Vec<f32> {
    let d = q.len();
    let mut y = vec![0.; x.len()];
    for_chunks(&mut y, d, x.len() > 8 * d, |i, o| {
        let src = |j: usize| {
            let v = if j == bank.len() { x } else { &bank[j] };
            &v[i * d..(i + 1) * d]
        };
        let mut scores = [0f32; 49];
        let w = &mut scores[..=bank.len()];
        for (j, v) in w.iter_mut().enumerate() {
            let r = src(j);
            *v = dot(q, r) * inv_rms(r, eps);
        }
        softmax(w);
        for (j, &a) in w.iter().enumerate() {
            axpy(o, a, src(j));
        }
        kernels::rmsnorm_f32w_inplace(o, norm, eps);
    });
    y
}

impl Gdn {
    fn run(&self, x: &[f32], t: usize, cache: &mut (Vec<f32>, Vec<f32>), exact: bool) -> Vec<f32> {
        let (state, tail) = cache;
        let (v, hd) = (self.bias.len(), self.norm.len());
        let (ch, width) = ((2 * self.keys + v) * hd, v * hd);
        let mixed = project(&self.inner, x, exact);
        let mut raw = Vec::with_capacity(t * ch);
        let mut z = Vec::with_capacity(t * width);
        let mut a = Vec::with_capacity(t * v);
        let mut b = Vec::with_capacity(t * v);
        for row in mixed.chunks_exact(self.inner.n_out) {
            raw.extend_from_slice(&row[..ch]);
            z.extend_from_slice(&row[ch..ch + width]);
            a.extend_from_slice(&row[ch + width..ch + width + v]);
            b.extend_from_slice(&row[ch + width + v..]);
        }
        tail.resize(3 * ch, 0.);
        state.resize(v * hd * hd, 0.);
        let mut c = vec![0.; t * ch];
        crate::qwen::gdn_conv(&self.conv, tail, &raw, &mut c, ch, 4);
        crate::qwen::gdn_conv_keep(tail, &raw);
        let mut out = vec![0.; t * width];
        crate::qwen::grouped_delta(state, &c, &a, &b, &self.decay, &self.bias, self.keys, hd, &mut out);
        crate::qwen::gated_norm(&mut out, &z, &self.norm, 1e-5, false, t * v > 64);
        out
    }
}

impl Attention {
    fn run(
        &self,
        x: &[f32],
        t: usize,
        pos: usize,
        cache: &mut (Vec<f32>, Vec<f32>),
        (cos, sin): (&[f32], &[f32]),
        exact: bool,
    ) -> Vec<f32> {
        let (keys, values) = cache;
        let h = self.temperature.len();
        let half = cos.len() / t;
        let hd = half * 2;
        let (nq, nk) = (h * hd, self.kv_heads * hd);
        let mut proj = project(&self.inner, x, exact);
        for (i, row) in proj.chunks_mut(self.inner.n_out).enumerate() {
            let rotate = |r: &mut [f32], temp: f32| {
                kernels::scale_inplace(r, inv_rms(r, self.eps) * temp);
                let range = i * half..(i + 1) * half;
                kernels::apply_rope_interleaved(r, &cos[range.clone()], &sin[range]);
            };
            for (r, temp) in row[..nq].chunks_mut(hd).zip(&self.temperature) {
                rotate(r, *temp);
            }
            for r in row[nq..nq + nk].chunks_mut(hd) {
                rotate(r, 1.);
            }
            keys.extend_from_slice(&row[nq..nq + nk]);
            values.extend_from_slice(&row[nq + nk..nq + 2 * nk]);
        }
        let mut out = vec![0.; t * nq];
        let scale = (hd as f32).sqrt().recip();
        for_chunks(&mut out, hd, t * (pos + t) > 32, |i, o| {
            let (r, j) = (i / h, i % h);
            let col = (j / (h / self.kv_heads)) * hd;
            let input = &proj[r * self.inner.n_out..];
            let q = &input[j * hd..(j + 1) * hd];
            let mut w = kernels::scratch_local(pos + r + 1);
            for (a, k) in w.iter_mut().zip(keys[col..].chunks(nk)) {
                *a = dot(q, &k[..hd]) * scale;
            }
            softmax(&mut w);
            for (&a, v) in w.iter().zip(values[col..].chunks(nk)) {
                axpy(o, a, &v[..hd]);
            }
            kernels::recycle_local(w);
            kernels::scale_inplace(o, 1. / (1. + (-input[nq + 2 * nk + j]).exp()));
        });
        out
    }
}

impl Experts {
    fn run(&self, x: &[f32], t: usize, eps: f32, exact: bool) -> Vec<f32> {
        let (r, h, e) = (self.latent_down.n_out, self.gate[0].n_out, self.bias.len());
        let hidden = project(&self.latent_down, x, exact);
        // Router logits are normalized by the RMS of the input *after*
        // ffn_norm. Subtract the balancing bias for selection only.
        let mut logits = self.router.mul(x, t, true);
        let mut which: Vec<_> = (0..e).collect();
        let mut rows = vec![Vec::new(); e];
        let mut scores = vec![0f32; self.top];
        for (i, (lg, row)) in logits.chunks_mut(e).zip(x.chunks(self.router.n_in)).enumerate() {
            kernels::scale_inplace(lg, inv_rms(row, eps));
            let score = |i: usize| lg[i] - self.bias[i];
            which.select_nth_unstable_by(self.top - 1, |&a, &b| score(b).total_cmp(&score(a)).then(a.cmp(&b)));
            for (s, &id) in scores.iter_mut().zip(&which) {
                *s = lg[id];
            }
            softmax(&mut scores);
            for (&s, &id) in scores.iter().zip(&which) {
                rows[id].push((i, s));
            }
        }
        // Group by expert so a whole prompt shares its weight tiles. Output
        // reductions visit experts in index order regardless of worker count.
        let n = t * self.top;
        let mut input = Vec::with_capacity(n * r);
        let mut segs = Vec::new();
        let mut gate = Vec::new();
        let mut up = Vec::new();
        let mut down = Vec::new();
        for (j, rs) in rows.iter().enumerate() {
            if rs.is_empty() {
                continue;
            }
            segs.push((input.len() / r, rs.len()));
            gate.push(self.gate[j].matrix());
            up.push(self.up[j].matrix());
            down.push(self.down[j].matrix());
            for &(i, _) in rs {
                input.extend_from_slice(&hidden[i * r..(i + 1) * r]);
            }
        }
        let mut result = vec![0.; n * r];
        let decode = kernels::decode_max_tokens();
        if !exact && segs.iter().all(|&(_, n)| n <= decode) && gate.iter().chain(&up).chain(&down).all(|m| !m.kind.is_float()) {
            // All selected gate / up products, activation and requantization
            // in a single parallel region, followed by all down products.
            // At decode all selected experts see the same latent row.
            let src = if t == 1 { &segs[..1] } else { &segs[..] };
            let xs: Vec<_> = src
                .iter()
                .map(|&(s, n)| crate::quant::quantize_act_with(&input[s * r..(s + n) * r], n, r, true, false))
                .collect();
            let jobs: Vec<_> = gate
                .iter()
                .zip(&up)
                .enumerate()
                .map(|(i, (&g, &u))| kernels::GluJob {
                    gate: g,
                    g0: 0,
                    up: u,
                    u0: 0,
                    x: if t == 1 { 0 } else { i },
                    down_q8k: false,
                })
                .collect();
            let acts = kernels::matmul_quant_glu_batch(&xs, &jobs, h, &|g, u| kernels::silu_mul_serial(g, u), &mut [], None);
            let mut dst = &mut result[..];
            let mut jobs = Vec::new();
            for (i, (&m, &(_, n))) in down.iter().zip(&segs).enumerate() {
                let (out, rest) = dst.split_at_mut(n * r);
                jobs.push((m, i, out));
                dst = rest;
            }
            kernels::matmul_quant_batch(&acts, &mut jobs);
        } else {
            let mut g = vec![0.; n * h];
            let mut u = vec![0.; n * h];
            let grouped = |ms: &[&crate::ggml::GgufMatrix], x: &[f32], y: &mut [f32]| {
                #[cfg(target_arch = "x86_64")]
                if exact && ms.len() == n && matvec::run(ms, x, y) {
                    return;
                }
                kernels::matmul_quant_grouped(ms, &segs, x, y)
            };
            grouped(&gate, &input, &mut g);
            grouped(&up, &input, &mut u);
            kernels::silu_mul(&mut g, &u);
            grouped(&down, &g, &mut result);
        }
        let mut combined = vec![0.; t * r];
        for (&(i, s), y) in rows.iter().flatten().zip(result.chunks_exact(r)) {
            axpy(&mut combined[i * r..(i + 1) * r], s, y);
        }
        project(&self.latent_up, &combined, exact)
    }
}
