//! Qwen4-Exp (Qwen3.8-Flash-Next, transformers `qwen4_exp`): the Qwen3.5 MoE hybrid (Gated
//! DeltaNet with a sigmoid output gate, gated full attention, 512 routed + 1 shared expert) with
//! three additions, run by [`QwenModel`] when its config has `hc_count`:
//!
//! - **Hyper-connections** ("gated residual") in place of every layer norm: the residual stream
//!   is `hc_count` (4) parallel streams. Before each block, the streams are RMS-normed per stream
//!   (`hc_norm`), a low-rank bottleneck (`down` -> SiLU of `/ hc` -> `up` -> sigmoid) gives an
//!   element-wise read gate, and the block input is the mean over the streams of the gated normed
//!   streams; a per-stream write weight `2 sigmoid(inject . normed / hc)` scales the block output
//!   added to each stream. The embedding starts as `hc` copies; a final mixer (no write weight)
//!   gives the hidden state the LM head reads (there is no output norm).
//! - **N-gram hash embedding** (`ple`, 51B parameters, read from storage a few rows per token):
//!   before layer `ple_layer_ids - 1`, each token hashes its bigram and trigram (previous tokens,
//!   reset at EOS) into 8 heads each (`(t0 m0 ^ t1 m1 [^ t2 m2]) mod p_h + offset_h`), gathers
//!   16 rows of 160 and concatenates them (2560). A value projection gated per stream by
//!   `sigmoid(signed_sqrt(norm(key_s) . norm(stream_s) / sqrt(h)))` plus a dilated depthwise
//!   causal conv (kernel 4, dilation 3) of its normed copy, SiLU, is added to every stream.
//! - **QSA**: the full-attention layers attend to the top `indexer_budget / ratio` (512) blocks of
//!   4 cached tokens plus the incomplete tail, blocks scored by a small indexer (4 query heads of
//!   128 against the block's mean raw key, normed and rotated to the block's first position;
//!   `sum_h relu(q_h . k) / sqrt(128)`). Up to 2051 visible tokens every block is picked, so short
//!   contexts attend densely. GPU decoding runs the indexer too (`Op::QsaKey`, `Op::QsaSelect`,
//!   `Op::AttendSel` of `crate::gpu::decode`), its keys in a one-head KV cache ([`IdxCache`]).

use crate::config::QwenConfig;
use crate::kernels::*;
use crate::model::{LayerCache, Lin, Quant, Table, linear, linear_multi};
use crate::pool;
use crate::qwen::{Loader, QwenModel, QwenSession};
use crate::safetensors::ModelFiles;
use anyhow::{Context, Result, bail};

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// One hyper-connection module (`Qwen4ExpTextGatedResidual`).
pub(crate) struct Hc<'a> {
    /// `[hc * h]`, as applied (1 + w for zero-centered checkpoints).
    norm: Vec<f32>,
    down: Lin<'a>, // [lowrank, hc * h]
    up: Lin<'a>,   // [hc * h, lowrank]
    /// `[hc, hc * h]` write weights (none for the final mixer).
    inject: Option<Lin<'a>>,
}

impl<'a> Hc<'a> {
    fn load(ld: &Loader<'a, '_>, p: &str, combine: bool) -> Result<Self> {
        let cfg = ld.cfg;
        let (h, hc, lr) = (cfg.hidden_size, cfg.hc_count, cfg.hc_lowrank);
        Ok(Hc {
            norm: ld.norm(&format!("{p}hc_norm.weight"), hc * h)?,
            down: ld.lin(&format!("{p}input_mix_weight_down.weight"), lr, hc * h)?,
            up: ld.lin(&format!("{p}input_mix_weight_up.weight"), hc * h, lr)?,
            inject: if combine {
                Some(ld.lin(&format!("{p}block_inject_weight.weight"), hc, hc * h)?)
            } else {
                None
            },
        })
    }

    pub(crate) fn lins(&self) -> Vec<&Lin<'a>> {
        let mut v = vec![&self.down, &self.up];
        v.extend(&self.inject);
        v
    }

    /// The block input `mixed` (`[t, h]`) of the streams `x` (`[t, hc * h]`), and with a write
    /// weight, the per-stream weights `inj` (`[t, hc]`, already `2 sigmoid(. / hc)`).
    pub(crate) fn mix(&self, cfg: &QwenConfig, x: &[f32], t: usize, mixed: &mut [f32], inj: &mut [f32]) {
        let (h, hc, lr) = (cfg.hidden_size, cfg.hc_count, cfg.hc_lowrank);
        let eps = cfg.rms_norm_eps as f32;
        let w = hc * h;
        // The normalizer and both projections write every element. During
        // prompt processing, reuse these wide buffers across all layers.
        let mut xn = Scratch::new(t * w);
        grouped_norm(x, &self.norm, h, eps, &mut xn);
        let mut lo = Scratch::new(t * lr);
        linear(&self.down, lr, w, &xn, t, &mut lo);
        let inv = 1.0 / hc as f32;
        for_chunks(&mut lo, lr, t > 1, |_, row| {
            for v in row.iter_mut() {
                let a = *v * inv;
                *v = a * sigmoid(a);
            }
        });
        let mut gate = Scratch::new(t * w);
        linear(&self.up, w, lr, &lo, t, &mut gate);
        for_chunks(mixed, h, t > 1, |ti, m| {
            m.fill(0.0);
            for s in 0..hc {
                let o = ti * w + s * h;
                for ((mv, &g), &xv) in m.iter_mut().zip(&gate[o..o + h]).zip(&xn[o..o + h]) {
                    *mv += sigmoid(g) * xv;
                }
            }
            for v in m.iter_mut() {
                *v *= inv;
            }
        });
        if let Some(iw) = &self.inject {
            linear(iw, hc, w, &xn, t, inj);
            for v in inj.iter_mut() {
                *v = 2.0 * sigmoid(*v * inv);
            }
        }
    }
}

/// `x[s] += y * inj[s]` for each stream `s` of each token.
pub(crate) fn combine(x: &mut [f32], y: &[f32], inj: &[f32], t: usize, h: usize, hc: usize) {
    for_chunks(x, hc * h, t > 1, |ti, row| {
        let yr = &y[ti * h..(ti + 1) * h];
        for s in 0..hc {
            axpy(&mut row[s * h..(s + 1) * h], inj[ti * hc + s], yr);
        }
    });
}

/// RMSNorm of every `h`-wide group of `x` with the weights of its stream (`w`: `[hc * h]`).
pub(crate) fn grouped_norm(x: &[f32], w: &[f32], h: usize, eps: f32, out: &mut [f32]) {
    let hc = w.len() / h;
    for_chunks(out, h, x.len() > 4 * h * hc, |i, o| {
        let s = i % hc;
        rmsnorm_f32w(&x[i * h..(i + 1) * h], &w[s * h..(s + 1) * h], eps, o);
    });
}

/// The n-gram embedding table: one GGUF tensor, or the shards of a safetensors checkpoint
/// (`(first row, table)`), read a few rows per token from the mapped files.
struct NgramTable<'a> {
    parts: Vec<(usize, Table<'a>)>,
    dim: usize,
    /// A LookAtMyQuant pack's table (`ple_ngram.bin`), read with positional reads instead.
    lamq: Option<std::sync::Arc<crate::lamq::PleTable>>,
}

impl NgramTable<'_> {
    fn part(&self, r: usize) -> (&Table<'_>, usize) {
        let i = self.parts.partition_point(|p| p.0 <= r) - 1;
        (&self.parts[i].1, r - self.parts[i].0)
    }
    fn row(&self, r: usize, out: &mut [f32]) {
        if let Some(t) = &self.lamq {
            if let Err(e) = t.row(r, out) {
                panic!("n-gram table row {r}: {e:#}");
            }
            return;
        }
        let (t, r) = self.part(r);
        t.row(r, out);
    }
    fn gather(&self, rows: &[usize], out: &mut [f32], parallel: bool) {
        if rows.len() > 64
            && let Some(t) = &self.lamq
        {
            t.gather(rows, out);
        } else {
            for_chunks(out, self.dim, parallel, |i, o| self.row(rows[i], o));
        }
    }
    fn row_ranges(&self, r: usize) -> impl Iterator<Item = (usize, usize)> {
        self.lamq
            .is_none()
            .then(|| self.part(r))
            .into_iter()
            .flat_map(|(t, r)| t.row_spans(r, self.dim))
    }
}

/// The n-gram hash embedding block (`Qwen4ExpTextPLELayer`), before layer `layer`.
pub(crate) struct Ple<'a> {
    pub layer: usize,
    pub(crate) key: Lin<'a>,   // [hc * h, e]
    pub(crate) value: Lin<'a>, // [h, e]
    norm_key: Vec<f32>,
    norm_query: Vec<f32>,
    norm_conv: Vec<f32>,
    /// `[hc * h, kernel]`.
    conv_w: Vec<f32>,
    /// The same as one undilated kernel of `hist + 1` taps (GPU decoding's conv).
    conv_dense: Vec<f32>,
    kernel: usize,
    dilation: usize,
    table: NgramTable<'a>,
    mult: Vec<u64>,
    offsets: Vec<u64>,
    sizes: Vec<u64>,
    eos: u32,
    per_ngram: usize,
    n: usize,
    pub(crate) e: usize,
}

impl<'a> Ple<'a> {
    /// Rows of the conv state (`(kernel - 1) * dilation`).
    pub(crate) fn hist(&self) -> usize {
        (self.kernel - 1) * self.dilation
    }

    pub(crate) fn lins(&self) -> [&Lin<'a>; 2] {
        [&self.key, &self.value]
    }

    /// The table rows of the token at `i` of `toks` (all tokens so far): `(n - 1) * per_ngram`
    /// heads. Earlier tokens past an EOS (or before the start) read as EOS.
    fn rows(&self, toks: &[u32], i: usize, out: &mut Vec<usize>) {
        let eos = self.eos;
        // Each longer n-gram extends the previous hash by one token.
        let mut mixed = (toks[i] as u64).wrapping_mul(self.mult[0]);
        let mut cut = false;
        for g in 2..=self.n {
            let j = g - 1;
            let t = if cut || i < j { eos } else { toks[i - j] };
            cut = t == eos;
            mixed ^= (t as u64).wrapping_mul(self.mult[j]);
            let base = (g - 2) * self.per_ngram;
            for hh in base..base + self.per_ngram {
                out.push((mixed % self.sizes[hh] + self.offsets[hh]) as usize);
            }
        }
    }

    /// Look up the selected n-grams and project their keys and values
    /// together. Each row is independent up to the causal convolution.
    fn project(
        &self,
        cfg: &QwenConfig,
        stream: Option<&crate::stream::StreamHook>,
        rows: &[usize],
        x: &[f32],
        t: usize,
    ) -> (Vec<f32>, Vec<f32>) {
        let (h, hc) = (cfg.hidden_size, cfg.hc_count);
        let eps = cfg.rms_norm_eps as f32;
        let w = hc * h;
        if let Some(s) = stream {
            let r: Vec<(usize, usize)> = rows.iter().flat_map(|&r| self.table.row_ranges(r)).collect();
            s.need_ranges(&r);
        }
        let mut emb = vec![0f32; t * self.e];
        self.table.gather(rows, &mut emb, rows.len() > 64);
        let mut key = vec![0f32; t * w];
        let mut value = vec![0f32; t * h];
        linear_multi(
            &mut [(&self.key, w, &mut key[..]), (&self.value, h, &mut value[..])],
            self.e,
            &emb,
            t,
        );
        let mut kn = vec![0f32; t * w];
        grouped_norm(&key, &self.norm_key, h, eps, &mut kn);
        let mut qn = vec![0f32; t * w];
        grouped_norm(x, &self.norm_query, h, eps, &mut qn);
        // gated[t, s] = sigmoid(signed sqrt(kn_s . qn_s / sqrt(h))) * value
        let mut gated = vec![0f32; t * w];
        let scale = 1.0 / (h as f32).sqrt();
        for_chunks(&mut gated, w, t > 1, |ti, g| {
            for s in 0..hc {
                let o = ti * w + s * h;
                let a = dot(&kn[o..o + h], &qn[o..o + h]) * scale;
                let a = if a == 0.0 { 0.0 } else { a.abs().max(1e-6).sqrt() * a.signum() };
                let sg = sigmoid(a);
                for (gv, &v) in g[s * h..(s + 1) * h].iter_mut().zip(&value[ti * h..(ti + 1) * h]) {
                    *gv = sg * v;
                }
            }
        });
        let mut gn = vec![0f32; t * w];
        grouped_norm(&gated, &self.norm_conv, h, eps, &mut gn);
        (gated, gn)
    }

    /// Apply a single session's causal filter and advance its history.
    fn convolve(&self, x: &mut [f32], t: usize, gated: &[f32], gn: &[f32], conv: &mut [f32]) {
        let w = x.len() / t;
        // out = gated + silu(sum_k w[c][k] * gn[t - (K - 1 - k) * dil][c]), history from `conv`.
        let (kk, dil, hist) = (self.kernel, self.dilation, self.hist());
        {
            let src = |i: isize, c: usize| -> f32 {
                if i >= 0 {
                    gn[i as usize * w + c]
                } else {
                    conv[(hist as isize + i) as usize * w + c]
                }
            };
            let cw = &self.conv_w;
            for_chunks(x, w, t > 1, |ti, row| {
                for c in 0..w {
                    let mut acc = 0f32;
                    for k in 0..kk {
                        acc += cw[c * kk + k] * src(ti as isize - ((kk - 1 - k) * dil) as isize, c);
                    }
                    row[c] += gated[ti * w + c] + acc * sigmoid(acc);
                }
            });
        }
        shift_state(conv, gn, t, w);
    }
}

/// Shifts `t` new rows (`[t, w]`) into a state of the last rows (`[n, w]`, oldest first).
fn shift_state(state: &mut [f32], new: &[f32], t: usize, w: usize) {
    let n = state.len() / w;
    if t >= n {
        state.copy_from_slice(&new[(t - n) * w..t * w]);
    } else {
        state.copy_within(t * w.., 0);
        state[(n - t) * w..].copy_from_slice(&new[..t * w]);
    }
}

/// The QSA block selector of one full-attention layer (`Qwen4ExpTextQSAIndexer`).
pub(crate) struct Indexer<'a> {
    /// `[n_heads * d, h]`, or `[(n_heads + 1) * d, h]` with the key rows after the queries (the
    /// fused projection of the safetensors checkpoint) when `k` is None.
    q: Lin<'a>,
    k: Option<Lin<'a>>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
}

impl<'a> Indexer<'a> {
    pub(crate) fn lins(&self) -> Vec<&Lin<'a>> {
        let mut v = vec![&self.q];
        v.extend(&self.k);
        v
    }
}

/// Per-layer Qwen4-Exp weights.
pub(crate) struct ExpLayer<'a> {
    pub attn_hc: Hc<'a>,
    pub mlp_hc: Hc<'a>,
    pub indexer: Option<Indexer<'a>>,
}

/// The Qwen4-Exp parts of a [`QwenModel`].
pub(crate) struct Exp<'a> {
    pub layers: Vec<ExpLayer<'a>>,
    pub mixer: Hc<'a>,
    pub ple: Option<Ple<'a>>,
    /// The loop adapter (recurrent depth over some layers, see `crate::qwen4_loop`), if attached.
    pub looped: Option<Box<crate::qwen4_loop::LoopAdapter>>,
}

/// Indexer keys of one full-attention layer: the raw key of every cached position and the pooled
/// (normed, rotated) key of every complete block, as a one-head KV cache (which GPU decoding
/// mirrors like the attention's): key row `p` is position `p`'s raw key, value row `p` the
/// pooled key of the block `p` ends (zeros elsewhere, and for blocks not pooled yet).
#[derive(Clone)]
pub struct IdxCache {
    kv: LayerCache,
    /// The complete blocks whose pooled keys are in `kv` (the first ones).
    pooled_n: usize,
}

impl IdxCache {
    fn new(d: usize) -> Self {
        IdxCache {
            kv: LayerCache::new(1, d),
            pooled_n: 0,
        }
    }
    /// Keep raw keys too, including those of an incomplete last block. On the next
    /// pass it may be the first block the host pools for the device.
    pub(crate) fn write_state<W: std::io::Write>(&self, w: &mut crate::snapshot::SnapWriter<W>, name: &str) -> Result<()> {
        w.u64s(&format!("{name}.pooled"), &[self.pooled_n as u64])?;
        crate::snapshot::write_kv(w, name, &self.kv)
    }

    pub(crate) fn read_state(&mut self, r: &mut crate::snapshot::SnapReader, name: &str, pos: usize, ratio: usize) -> Result<()> {
        let pooled = usize::try_from(r.u64s_exact(&format!("{name}.pooled"), 1)?[0])?;
        if pooled > pos.checked_div(ratio).context("snapshot: invalid Qwen4 pooling ratio")? {
            bail!("snapshot: more pooled keys than complete blocks in {name}");
        }
        crate::snapshot::read_kv(r, name, &mut self.kv, pos)?;
        self.pooled_n = pooled;
        Ok(())
    }

    fn truncate(&mut self, pos: usize, ratio: usize) {
        self.kv.truncate(pos);
        self.pooled_n = self.pooled_n.min(pos / ratio);
    }
    /// The pooled key of block `b`.
    fn pooled(&self, b: usize, ratio: usize) -> &[f32] {
        self.kv.v_at(b * ratio + ratio - 1, 0)
    }
}

/// Session state of the Qwen4-Exp parts.
#[derive(Clone)]
pub struct ExpSession {
    /// Every token fed (n-gram contexts).
    toks: Vec<u32>,
    /// The n-gram block's conv state (`[hist, hc * h]`; page-aligned: GPU decoding updates it in
    /// place).
    ple_conv: crate::quant::PageVec<f32>,
    /// The conv state before the last recorded pass and that pass's conv inputs.
    ple_conv0: Vec<f32>,
    ple_rec: Vec<f32>,
    idx: Vec<Option<IdxCache>>,
    ratio: usize,
    w: usize,
    /// The layer the n-gram block precedes (its conv state comes before that layer's states).
    ple_layer: Option<usize>,
    /// The residual streams (`[t, hc * h]`) after the last layer of the last forward (what the MTP
    /// head reads).
    pub(crate) last_wide: Vec<f32>,
    /// Whether GPU prefill passes copy every position's residual streams into `last_wide` (an MTP
    /// head reads them: `crate::qwen_mtp::MtpDecoder` sets it; 64 MB a 2048-token step), else
    /// they leave it empty.
    pub(crate) want_wide: bool,
}

impl ExpSession {
    /// The n-gram history can include image token IDs in place of the tokens fed
    /// to the model. The last pass's residual streams are only needed until MTP
    /// takes its pending rows. A restore starts a new pass at the saved position.
    pub(crate) fn write_state<W: std::io::Write>(&self, w: &mut crate::snapshot::SnapWriter<W>) -> Result<()> {
        w.u32s("qwen.ple.tokens", &self.toks)?;
        w.f32s("qwen.ple.conv", &self.ple_conv)?;
        for (slot, idx) in self.idx.iter().enumerate() {
            if let Some(c) = idx {
                c.write_state(w, &format!("qwen.idx.{slot}"))?;
            }
        }
        Ok(())
    }

    pub(crate) fn read_state(&mut self, r: &mut crate::snapshot::SnapReader, pos: usize) -> Result<()> {
        self.toks = r.u32s("qwen.ple.tokens", pos)?;
        if self.toks.len() != pos {
            bail!("snapshot: Qwen4 n-gram history length differs from the session");
        }
        r.f32s_into("qwen.ple.conv", &mut self.ple_conv)?;
        for (slot, idx) in self.idx.iter_mut().enumerate() {
            if let Some(c) = idx {
                c.read_state(r, &format!("qwen.idx.{slot}"), pos, self.ratio)?;
            }
        }
        self.ple_conv0.clear();
        self.ple_rec.clear();
        self.last_wide.clear();
        Ok(())
    }

    /// Whether this session is one of `exp`'s (its layers' indexers and its n-gram block):
    /// [`Self::start_over`] then gives [`Exp::new_session`]'s state.
    pub(crate) fn renews(&self, exp: &Exp) -> bool {
        let slots = exp.slot_layers();
        self.idx.len() == slots.len()
            && self
                .idx
                .iter()
                .zip(&slots)
                .all(|(c, &l)| c.is_some() == exp.layers[l].indexer.is_some())
            && self.ple_layer == exp.ple.as_ref().map(|p| p.layer)
            && self.ple_conv.len() == exp.ple.as_ref().map_or(0, |p| p.hist() * self.w)
            && self.idx.iter().flatten().all(|c| c.kv.room() <= crate::qwen::QwenModel::RENEW_ROOM)
    }

    /// Back to a new session's state in this one's buffers, but for the n-gram conv state,
    /// which the caller zeroes with the other recurrent states
    /// ([`crate::qwen::QwenModel::renew_session`]).
    pub(crate) fn start_over(&mut self) {
        self.toks.clear();
        self.ple_conv0.clear();
        self.ple_rec.clear();
        for c in self.idx.iter_mut().flatten() {
            c.truncate(0, self.ratio);
        }
        self.last_wide.clear();
        self.want_wide = false;
    }

    /// Drops the n-gram contexts and indexer keys of positions from `pos` on.
    pub(crate) fn rewind_keys(&mut self, pos: usize) {
        self.toks.truncate(pos);
        for c in self.idx.iter_mut().flatten() {
            c.truncate(pos, self.ratio);
        }
    }

    pub(crate) fn rewind(&mut self, pos: usize, rec: Option<(usize, usize)>) -> Result<()> {
        if pos >= self.toks.len() {
            return Ok(());
        }
        let w = self.w;
        if !self.ple_conv.is_empty() {
            let Some((start, len)) = rec else {
                bail!("cannot rewind the n-gram conv state to {pos}: the last forward did not record");
            };
            if pos < start || pos > start + len || self.ple_rec.len() != len * w {
                bail!(
                    "cannot rewind the n-gram conv state to {pos}: recorded span is {start}..{}",
                    start + len
                );
            }
            self.ple_conv.copy_from_slice(&self.ple_conv0);
            shift_state(&mut self.ple_conv, &self.ple_rec[..(pos - start) * w], pos - start, w);
            // A later rewind inside the shorter span stays possible.
            self.ple_rec.truncate((pos - start) * w);
        }
        self.toks.truncate(pos);
        for c in self.idx.iter_mut().flatten() {
            c.truncate(pos, self.ratio);
        }
        Ok(())
    }
}

impl<'a> Exp<'a> {
    pub(crate) fn load(ld: &Loader<'a, '_>, prefix: &str) -> Result<Self> {
        let cfg = ld.cfg;
        let files = ld.files;
        let h = cfg.hidden_size;
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            let lp = format!("{prefix}layers.{l}.");
            // llama.cpp's merged weights are split again when the file is read (`crate::gguf`,
            // a later part of a split model by its first file's metadata); left whole only
            // when that metadata lacks the sizes to split by.
            if ld.has(&format!("{lp}attn_hyper_connection.down_inject.weight")) || ld.has(&format!("{lp}linear_attn.in_proj_qkvz.weight")) {
                bail!(
                    "merged Qwen4-Exp weights (hc_*_down_inject, attn_qkv_gate) in a GGUF file whose metadata does not give the sizes to split them by"
                );
            }
            let indexer = if cfg.is_full(l) {
                Some(load_indexer(ld, &format!("{lp}self_attn.indexer."))?)
            } else {
                None
            };
            layers.push(ExpLayer {
                attn_hc: Hc::load(ld, &format!("{lp}attn_hyper_connection."), true)?,
                mlp_hc: Hc::load(ld, &format!("{lp}mlp_hyper_connection."), true)?,
                indexer,
            });
        }
        let mixer = Hc::load(ld, &format!("{prefix}hyper_connection_mixer."), false)?;
        let ple = match cfg.ple_layer_ids.as_slice() {
            [] => None,
            [one] if *one >= 1 && *one <= cfg.num_hidden_layers => Some(load_ple(ld, files, prefix, one - 1, h)?),
            other => bail!("n-gram embedding on layers {other:?}: one layer is supported"),
        };
        Ok(Exp {
            layers,
            mixer,
            ple,
            looped: None,
        })
    }

    /// The extra weights of layer `l` (streaming units).
    pub(crate) fn layer_lins(&self, l: usize) -> Vec<&Lin<'a>> {
        let el = &self.layers[l];
        let mut v: Vec<&Lin> = el.attn_hc.lins().into_iter().chain(el.mlp_hc.lins()).collect();
        if let Some(ix) = &el.indexer {
            v.extend(ix.lins());
        }
        if let Some(p) = &self.ple
            && p.layer == l
        {
            v.extend(p.lins());
        }
        v
    }

    /// The layer each cache slot of a session runs: the layers, then with a loop adapter the
    /// core's layers again for each extra pass (`crate::qwen4_loop::LoopAdapter::slot`).
    pub(crate) fn slot_layers(&self) -> Vec<usize> {
        match &self.looped {
            Some(lp) => lp.slot_layers(self.layers.len()),
            None => (0..self.layers.len()).collect(),
        }
    }

    pub(crate) fn new_session(&self, cfg: &QwenConfig) -> ExpSession {
        let w = cfg.hc_count * cfg.hidden_size;
        ExpSession {
            toks: Vec::new(),
            // (Page-locked as the Gated DeltaNet states: a discrete card copies them straight in.)
            ple_conv: crate::quant::PageVec::zeroed_pinned(self.ple.as_ref().map_or(0, |p| p.hist() * w)),
            ple_conv0: Vec::new(),
            ple_rec: Vec::new(),
            idx: self
                .slot_layers()
                .into_iter()
                .map(|l| self.layers[l].indexer.as_ref().map(|_| IdxCache::new(cfg.indexer_head_dim)))
                .collect(),
            ratio: cfg.indexer_compress_ratio.max(1),
            w,
            ple_layer: self.ple.as_ref().map(|p| p.layer),
            last_wide: Vec::new(),
            want_wide: false,
        }
    }
}

fn load_indexer<'a>(ld: &Loader<'a, '_>, p: &str) -> Result<Indexer<'a>> {
    let cfg = ld.cfg;
    let (h, nh, d) = (cfg.hidden_size, cfg.indexer_n_heads, cfg.indexer_head_dim);
    let (q, k) = if ld.has(&format!("{p}index_qk_proj.weight")) {
        (ld.lin(&format!("{p}index_qk_proj.weight"), (nh + 1) * d, h)?, None)
    } else {
        (
            ld.lin(&format!("{p}q_proj.weight"), nh * d, h)?,
            Some(ld.lin(&format!("{p}k_proj.weight"), d, h)?),
        )
    };
    Ok(Indexer {
        q,
        k,
        q_norm: ld.norm(&format!("{p}q_layernorm.weight"), d)?,
        k_norm: ld.norm(&format!("{p}k_layernorm.weight"), d)?,
    })
}

/// Little-endian int64 buffer of a safetensors checkpoint.
fn i64s(files: &ModelFiles, name: &str) -> Result<Vec<u64>> {
    let b = files.bytes(name)?;
    Ok(b.as_chunks::<8>().0.iter().map(|c| i64::from_le_bytes(*c) as u64).collect())
}

/// Qwen4 MLX uses mlx-lm's stacked switch projections for both the
/// language model and the separate MTP shard. Apply aliases after
/// resolving the per-module quantization overrides under the source names.
pub(crate) fn mlx_name(n: &str) -> Option<String> {
    if let Some((p, k)) = n.split_once(".mlp.switch_mlp.") {
        return Some(format!("{p}.mlp.experts.{}", k.strip_suffix(".weight").unwrap_or(k)));
    }
    if let Some((p, k)) = n.split_once(".ngram_embedding.shards.") {
        return Some(format!("{p}.ngram_embedding.shard_{k}"));
    }
    n.strip_prefix("model.vision_tower.").map(|k| format!("model.visual.{k}"))
}

fn load_ple<'a>(ld: &Loader<'a, '_>, files: &'a ModelFiles, prefix: &str, layer: usize, h: usize) -> Result<Ple<'a>> {
    let cfg = ld.cfg;
    let hc = cfg.hc_count;
    let w = hc * h;
    let e = cfg.ple_embed_dim;
    let n = cfg.ngram_size;
    let per = cfg.heads_per_ngram;
    let heads = (n - 1) * per;
    let p = format!("{prefix}layers.{layer}.ple.");
    let ep = format!("{p}ple_embedding.");
    let (mult, offsets, sizes) = match (&cfg.ple_layer_multipliers, &cfg.ple_head_offsets, &cfg.ple_head_vocab_sizes) {
        (Some(m), Some(o), Some(s)) => (m.clone(), o.clone(), s.clone()),
        _ => (
            i64s(files, &format!("{ep}layer_multipliers"))?,
            i64s(files, &format!("{ep}ngram_heads_offsets"))?,
            i64s(files, &format!("{ep}ngram_heads_vocab_sizes"))?,
        ),
    };
    if mult.len() < n || offsets.len() < heads || sizes.len() < heads || sizes.contains(&0) {
        bail!(
            "n-gram hash constants: {} multipliers, {} offsets, {} sizes for {heads} heads",
            mult.len(),
            offsets.len(),
            sizes.len()
        );
    }
    let dim = e / heads;
    // The table: one GGUF tensor, or the checkpoint's row shards (or a LookAtMyQuant pack's).
    let mut parts = Vec::new();
    let mut total = 0;
    let lamq = files.lamq().and_then(|p| p.ple_arc());
    if let Some(t) = &lamq {
        total = t.rows();
        if t.dim() != dim {
            bail!("the pack's n-gram table has rows of {}, the config needs {dim}", t.dim());
        }
    } else if let Some(info) = files.info("model.ngram_embedding.weight") {
        let rows = info.shape[0];
        total = rows;
        parts.push((0, Table::load(files, "model.ngram_embedding.weight", rows, dim, Quant::Bf16)?));
    } else {
        for i in 0.. {
            let name = format!("{ep}ngram_embedding.shard_{i}.weight");
            let Some(info) = files.info(&name) else { break };
            let rows = info.shape[0];
            let part = if info.dtype == "F8_E4M3" {
                fp8_table(files, &name, &format!("{ep}ngram_embedding.weight_scale"), rows, dim)?
            } else {
                Table::load(files, &name, rows, dim, Quant::Bf16)?
            };
            parts.push((total, part));
            total = total.checked_add(rows).context("n-gram row count overflow")?;
        }
    }
    if parts.is_empty() && lamq.is_none() {
        bail!("missing the n-gram embedding table");
    }
    let need = (0..heads).map(|i| offsets[i] + sizes[i]).max().unwrap_or(0) as usize;
    if total < need {
        bail!("the n-gram table has {total} rows, the hash needs {need}");
    }
    let kernel = cfg.ple_conv_kernel_size;
    let conv_w = ld.getf(&format!("{p}conv1d.weight"), &[w, 1, kernel])?;
    Ok(Ple {
        layer,
        key: ld.lin(&format!("{p}key_proj.weight"), w, e)?,
        value: ld.lin(&format!("{p}value_proj.weight"), h, e)?,
        norm_key: ld.norm(&format!("{p}norm_key.weight"), w)?,
        norm_query: ld.norm(&format!("{p}norm_query.weight"), w)?,
        norm_conv: ld.norm(&format!("{p}norm_conv.weight"), w)?,
        conv_dense: dense_conv(&conv_w, w, kernel, n),
        conv_w,
        kernel,
        dilation: n,
        table: NgramTable { parts, dim, lamq },
        mult,
        offsets,
        sizes,
        eos: cfg.eos_id().context("the n-gram embedding needs eos_token_id")?,
        per_ngram: per,
        n,
        e,
    })
}

/// A dilated depthwise kernel (`[c, k]`, dilation `dil`) as an undilated one of
/// `(k - 1) * dil + 1` taps, zero between the dilated ones.
fn dense_conv(w: &[f32], c: usize, k: usize, dil: usize) -> Vec<f32> {
    let kd = (k - 1) * dil + 1;
    let mut d = vec![0f32; c * kd];
    for ch in 0..c {
        for j in 0..k {
            d[ch * kd + j * dil] = w[ch * k + j];
        }
    }
    d
}

/// A shard of an FP8 n-gram table (Qwen/Qwen4-35B-A3B-FP8: E4M3 rows, one scale `scale` for
/// every shard, which its `quantization_config` names among `modules_to_convert`): the FP8
/// block-scaled matrix the FP8 checkpoints' weights load as, with one block for the whole shard,
/// read in place.
fn fp8_table<'a>(files: &'a ModelFiles, name: &str, scale: &str, rows: usize, dim: usize) -> Result<Table<'a>> {
    let s = files
        .f32(scale)
        .with_context(|| format!("FP8 n-gram table {name} without its scale {scale}"))?;
    let [s] = s[..] else {
        bail!("{scale}: {} values, one expected", s.len());
    };
    let mut scales = crate::quant::PageVec::<f32>::zeroed(1);
    scales[0] = s;
    files.note_use(scale, false, true);
    files.note_use(name, false, true);
    let data = files.bytes(name)?;
    if data.len() != rows * dim {
        bail!("{name}: {} bytes for [{rows}, {dim}] FP8", data.len());
    }
    // SAFETY: the table borrows `files`, which outlives every model holding it.
    let m = crate::ggml::GgufMatrix::fp8(unsafe { crate::quant::QBuf::borrowed(data) }, scales.into(), rows, dim, (rows, dim))?;
    Ok(Table::Gguf(m))
}

/// The normed, rotated indexer queries (`[nh, d]`) of one token from its raw ones `q`, with the
/// rotary angles of its position.
fn qsa_query(norm: &[f32], q: &[f32], eps: f32, cos: &[f32], sin: &[f32]) -> Vec<f32> {
    let d = norm.len();
    let half = cos.len();
    let mut qn = vec![0f32; q.len()];
    for (o, qh) in qn.chunks_exact_mut(d).zip(q.chunks_exact(d)) {
        rmsnorm_f32w(qh, norm, eps, o);
        apply_rope(&mut o[..2 * half], cos, sin);
    }
    qn
}

/// The QSA score of a block with pooled key `kb`: `scale * sum_h relu(qn_h . kb)`.
fn qsa_score(qn: &[f32], kb: &[f32], d: usize, scale: f32) -> f32 {
    qn.chunks_exact(d).map(|qh| dot(qh, kb).max(0.0)).sum::<f32>() * scale
}

/// Score consecutive blocks. The pooled key is at the last position
/// of each block, so adjacent keys are `ratio * d` floats apart.
fn qsa_scores(qn: &[f32], ic: &IdxCache, ratio: usize, first: usize, scores: &mut [f32], scale: f32) {
    let d = ic.kv.hd;
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    let done = if d == 128 && qn.len() == 4 * 128 && !scores.is_empty() {
        let keys = ic.kv.v_from((first + 1) * ratio - 1, 0);
        let done = crate::attn::index::add(scores, keys, ratio * d, qn, &[1.0; 4]);
        for s in &mut scores[..done] {
            *s *= scale;
        }
        done
    } else {
        0
    };
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let done = 0;
    for (i, s) in scores.iter_mut().enumerate().skip(done) {
        *s = qsa_score(qn, ic.pooled(first + i, ratio), d, scale);
    }
}

/// Positions the GPU decode plan's QSA scores cover (`Op::QsaSelect::cap` blocks); longer
/// contexts decode on the CPU.
pub(crate) const QSA_GPU_MAX_POS: usize = 1 << 18;

/// `OXINFER_QSA_CHECK`: GPU decoding checks every sparse step's selections (and the pooled keys
/// it made) against the CPU path's from the same queries and keys, printing mismatches.
fn qsa_check() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("OXINFER_QSA_CHECK").is_some())
}

/// The blocks a query at `qpos` (absolute) attends to under QSA, as token positions, or None
/// when every visible token is selected.
fn qsa_select(cfg: &QwenConfig, scores: &[f32], qpos: usize) -> Option<Vec<u32>> {
    let r = cfg.indexer_compress_ratio;
    qsa_pick(r, cfg.indexer_budget / r, scores, qpos)
}

/// [`qsa_select`] with blocks of `r` and `top` kept.
fn qsa_pick(r: usize, top: usize, scores: &[f32], qpos: usize) -> Option<Vec<u32>> {
    let nb = (qpos + 1) / r;
    if nb <= top {
        return None;
    }
    // ReLU scores are nonnegative. Keep the highest scores,
    // breaking ties by the smaller block and emitting in block order.
    let blocks = crate::attn::top::top_positions(&scores[..nb], top);
    let mut sel = Vec::with_capacity(top * r + (qpos + 1) % r);
    for b in blocks {
        sel.extend((b * r as u32)..(b + 1) * r as u32);
    }
    sel.extend((nb * r) as u32..=qpos as u32);
    Some(sel)
}

/// Attention of the queries `q` (`[t, nh, hd]`, scaled) over the cached positions `sel[ti]` of
/// each token (or all up to its own when None).
pub(crate) fn attention_sel(q: &[f32], cache: &LayerCache, nh: usize, t: usize, start: usize, sel: &[Option<Vec<u32>>], out: &mut [f32]) {
    // Once every token selects blocks, the unfiltered prefix can be
    // much longer than the selected lists and nobody reads it.
    let prefix = sel[..t].iter().rposition(Option::is_none).map_or(0, |ti| start + ti + 1);
    let all: Vec<u32> = (0..prefix as u32).collect();
    let lists: Vec<&[u32]> = (0..t)
        .flat_map(|ti| std::iter::repeat_n(sel[ti].as_deref().unwrap_or_else(|| &all[..=start + ti]), cache.n_kv))
        .collect();
    attention_lists(q, cache, nh, t, &lists, out)
}

/// Attention of the queries `q` (`[t, nh, hd]`, scaled) where the heads of KV head `kvh` at
/// token `ti` see the cached positions `lists[ti * n_kv + kvh]` (MiniMax M3 selects key blocks
/// per KV head, Qwen4-Exp per token).
pub(crate) fn attention_lists(q: &[f32], cache: &LayerCache, nh: usize, t: usize, lists: &[&[u32]], out: &mut [f32]) {
    let hd = cache.hd;
    let n_kv = cache.n_kv;
    let rep = nh / n_kv;
    debug_assert_eq!(lists.len(), t * n_kv);
    let _timer = crate::prof::start(crate::prof::Cat::Attention);
    if t * n_kv < pool::threads() {
        // Fewer (token, KV head) units than threads: the shared-row kernel (same bits, see
        // `crate::attn`) parallelizes over keys and value columns.
        crate::attn::attend_shared(
            t * n_kv,
            rep,
            hd,
            &|u| lists[u].len(),
            &|u, keys, sc| {
                let (ti, kvh) = (u / n_kv, u % n_kv);
                let pos = lists[u];
                let qb = (ti * nh + kvh * rep) * hd;
                let qs: Vec<&[f32]> = (0..rep).map(|r| &q[qb + r * hd..qb + (r + 1) * hd]).collect();
                crate::attn::score_rows(&qs, keys, &|j| cache.k_at(pos[j] as usize, kvh), None, sc);
            },
            &|_, _, row| softmax_inplace(row),
            &|u, j| cache.v_at(lists[u][j] as usize, u % n_kv),
            &|u, r| ((u / n_kv) * nh + (u % n_kv) * rep + r) * hd,
            out,
        );
        return;
    }
    for_chunks(&mut out[..t * nh * hd], rep * hd, true, |task, dst| {
        let kvh = task % n_kv;
        let pos = lists[task];
        let n = pos.len();
        let qb = task * rep * hd;
        let q = &q[qb..qb + rep * hd];
        // Keep at most 256 KiB of scores per worker. A small group or a
        // short list does not repay traversing the heads together.
        if rep >= 4 && n >= 64 && n <= (64 << 10) / rep {
            attention_group(q, cache, kvh, pos, dst);
            return;
        }
        let mut scores = vec![0f32; n];
        for (qr, o) in q.chunks_exact(hd).zip(dst.chunks_exact_mut(hd)) {
            for (s, &p) in scores.iter_mut().zip(pos) {
                *s = dot(qr, cache.k_at(p as usize, kvh));
            }
            softmax_inplace(&mut scores);
            o.fill(0.0);
            for (&s, &p) in scores.iter().zip(pos) {
                axpy(o, s, cache.v_at(p as usize, kvh));
            }
        }
    });
}

/// Sparse prompt attention for one token and all query heads sharing a KV head.
/// On Nano the 2048 selected rows can be scattered across tens of MiB. Score
/// each key against the group while it is hot, then reuse four values across
/// all heads before fetching more. Each sum still visits the list in order.
fn attention_group(q: &[f32], cache: &LayerCache, kvh: usize, pos: &[u32], out: &mut [f32]) {
    let (hd, n) = (cache.hd, pos.len());
    let queries: Vec<_> = q.chunks_exact(hd).collect();
    let mut scores = scratch_local(queries.len() * n);
    crate::attn::score_rows(&queries, 0..n, &|j| cache.k_at(pos[j] as usize, kvh), None, &mut scores);
    let rows: Vec<_> = scores.chunks_exact_mut(n).map(|s| (s.as_mut_ptr(), n)).collect();
    // SAFETY: the rows are disjoint mutable chunks of scores, each n floats.
    unsafe { softmax_rows(&rows) };

    out.fill(0.0);
    let (blocks, tail) = pos.as_chunks::<4>();
    for (i, block) in blocks.iter().enumerate() {
        let v = block.map(|p| cache.v_at(p as usize, kvh));
        for (s, o) in scores.chunks_exact(n).zip(out.chunks_exact_mut(hd)) {
            let w: &[f32; 4] = s[i * 4..][..4].try_into().unwrap();
            for c in 0..hd {
                let mut y = o[c];
                for j in 0..4 {
                    y += w[j] * v[j][c];
                }
                o[c] = y;
            }
        }
    }
    for (s, o) in scores.chunks_exact(n).zip(out.chunks_exact_mut(hd)) {
        for (&w, &p) in s[blocks.len() * 4..].iter().zip(tail) {
            axpy(o, w, cache.v_at(p as usize, kvh));
        }
    }
    recycle_local(scores);
}

#[derive(Clone, Copy)]
struct SendSel(*mut Option<Vec<u32>>);
unsafe impl Send for SendSel {}
unsafe impl Sync for SendSel {}
impl SendSel {
    fn get(self) -> *mut Option<Vec<u32>> {
        self.0
    }
}

impl<'a> QwenModel<'a> {
    /// The Qwen4-Exp forward (see the module docs): the mixed hidden states `[t, h]` the LM head
    /// reads.
    pub(crate) fn exp_forward(
        &self,
        ex: &Exp<'a>,
        sess: &mut QwenSession,
        tokens: &[u32],
        mm: &[(usize, &[f32])],
        record: bool,
    ) -> (Vec<f32>, crate::stream::UnitGuard<'_>) {
        let t = tokens.len();
        let w = self.cfg.hc_count * self.cfg.hidden_size;
        // The shared Qwen forward opens its scope after dispatching
        // Qwen4 here. Leave streamed models their full working budget.
        let _scratch = (t > 1 && self.stream.is_none()).then(ScratchScope::open);
        let (mut x, rope) = self.exp_begin(sess, tokens, mm);
        let n_layers = self.layers.len();
        let lp = ex.looped.as_deref();
        // With a loop adapter: the anchors (the streams entering the core), the previous pass's
        // exits and the first pass's (LoopCD-Hidden).
        let (mut anchor, mut s_prev, mut s_first) = (Vec::new(), Vec::new(), Vec::new());
        let sched = match lp {
            Some(lp) => lp.schedule(n_layers),
            None => (0..n_layers).map(|l| (0, l)).collect(),
        };
        for (p, l) in sched {
            let mut slot = l;
            if let Some(lp) = lp {
                slot = lp.slot(n_layers, p, l);
                if l == lp.core_start {
                    if p == 0 {
                        anchor.clone_from(&x);
                    } else {
                        // The previous pass's exit, then this pass's entry from it.
                        s_prev = std::mem::take(&mut x);
                        if p == 1 && lp.cd_first() {
                            s_first.clone_from(&s_prev);
                        }
                        x = vec![0f32; t * w];
                        lp.entry(p, &anchor, &s_prev, t, &mut x);
                    }
                }
                if p > 0
                    && let Some(mi) = lp.mixer_at(l)
                {
                    lp.mix(p, mi, &mut x, &s_prev, t);
                }
                if p == 0 && l == lp.core_end && lp.depth > 1 {
                    lp.loop_cd(&mut x, if lp.cd_first() { &s_first } else { &s_prev }, t);
                }
            }
            self.exp_layer(ex, sess, l, slot, &mut x, &rope, record, p == 0);
            // (A core layer's output is its last pass's.)
            let last = lp.is_none_or(|lp| p + 1 == lp.depth || !(lp.core_start..lp.core_end).contains(&l));
            if last && sess.capture.contains(&l) {
                sess.captured.push((l, x.clone()));
            }
        }
        self.exp_end(ex, sess, x, t, record)
    }

    /// One decode step of several sessions on the CPU: `tokens[i]` appended to `sess[i]` at its
    /// own position, the mixed hidden states `[sess.len(), h]` the LM head reads, each row
    /// that of [`Self::exp_forward`] of its session's token alone, bit for bit. The rows are
    /// the columns of the layers' matmuls (the hyper-connections' mixes, the Gated DeltaNet and
    /// attention projections, the routers, the shared expert), so the dense weights are read
    /// once for all of them; everything on a session's state runs for its row as its
    /// one-token pass runs it: the n-gram block on its own tokens and convolution state, the
    /// Gated DeltaNet convolution and delta rule, the indexer's keys and block selection, the
    /// attention over its own cache at its own position. Sessions without interventions,
    /// captures or looped streaming. Keep the head unit live for the caller's projection.
    pub(crate) fn exp_forward_rows<'m>(
        &'m self,
        ex: &Exp<'a>,
        sess: &mut [&mut QwenSession],
        tokens: &[u32],
    ) -> (Vec<f32>, crate::stream::UnitGuard<'m>) {
        let b = tokens.len();
        debug_assert!(b > 0 && sess.len() == b && b <= self.batch_width().max(1));
        let h = self.cfg.hidden_size;
        let _planes = self.act_planes.map(|p| crate::quant::act_planes_scope(p.0));
        let _gemm = crate::kernels::prompt_gemm_scope(self.prompt_gemm);
        let w = self.cfg.hc_count * h;
        // Read all the token rows together, with one position and
        // n-gram history per session.
        let mut x = self.exp_embeddings(tokens, &[]);
        let (mut cos, mut sin) = (Vec::new(), Vec::new());
        for (s, &tk) in sess.iter_mut().zip(tokens) {
            let (c, sn) = self.exp_rope_at(&s.spans, &s.positions, s.pos, 1);
            let es = s.exp.as_mut().unwrap();
            es.toks.truncate(s.pos);
            es.toks.push(tk);
            cos.extend(c);
            sin.extend(sn);
        }
        let rope = (cos, sin);
        let n_layers = self.layers.len();
        let lp = ex.looped.as_deref();
        let (mut anchor, mut s_prev, mut s_first) = (Vec::new(), Vec::new(), Vec::new());
        let sched = match lp {
            Some(lp) => lp.schedule(n_layers),
            None => (0..n_layers).map(|l| (0, l)).collect(),
        };
        // (The passes of a looped model as `exp_forward` runs them, over the rows.)
        for (p, l) in sched {
            let mut slot = l;
            if let Some(lp) = lp {
                slot = lp.slot(n_layers, p, l);
                if l == lp.core_start {
                    if p == 0 {
                        anchor.clone_from(&x);
                    } else {
                        s_prev = std::mem::take(&mut x);
                        if p == 1 && lp.cd_first() {
                            s_first.clone_from(&s_prev);
                        }
                        x = vec![0f32; b * w];
                        lp.entry(p, &anchor, &s_prev, b, &mut x);
                    }
                }
                if p > 0
                    && let Some(mi) = lp.mixer_at(l)
                {
                    lp.mix(p, mi, &mut x, &s_prev, b);
                }
                if p == 0 && l == lp.core_end && lp.depth > 1 {
                    lp.loop_cd(&mut x, if lp.cd_first() { &s_first } else { &s_prev }, b);
                }
            }
            self.exp_layer_rows(ex, sess, l, slot, &mut x, &rope, p == 0);
        }
        let mut out = vec![0f32; b * h];
        let head = crate::stream::enter(&self.stream, self.layers.len());
        ex.mixer.mix(&self.cfg, &x, b, &mut out, &mut []);
        for (i, s) in sess.iter_mut().enumerate() {
            let es = s.exp.as_mut().expect("Qwen4-Exp session");
            es.last_wide.clear();
            es.last_wide.extend_from_slice(&x[i * w..(i + 1) * w]);
            s.rec_span = None;
            s.pos += 1;
        }
        (out, head)
    }

    /// [`Self::exp_layer`] for the rows of [`Self::exp_forward_rows`] (`x`: `[rows, hc * h]`,
    /// `rope`: a row of each table per session).
    #[allow(clippy::too_many_arguments)]
    fn exp_layer_rows(
        &self,
        ex: &Exp<'a>,
        sess: &mut [&mut QwenSession],
        l: usize,
        slot: usize,
        x: &mut [f32],
        rope: &(Vec<f32>, Vec<f32>),
        ple: bool,
    ) {
        let cfg = &self.cfg;
        let (h, hc) = (cfg.hidden_size, cfg.hc_count);
        let (w, b) = (hc * h, sess.len());
        let (cos, sin) = rope;
        let mut hn = vec![0f32; b * h];
        let mut y = vec![0f32; b * h];
        let mut inj = vec![0f32; b * hc];
        let layer = &self.layers[l];
        let _unit = crate::stream::enter(&self.stream, l);
        let el = &ex.layers[l];
        if let Some(pl) = &ex.ple
            && pl.layer == l
            && ple
        {
            let mut rows = Vec::with_capacity(b * pl.sizes.len());
            for s in sess.iter() {
                let toks = &s.exp.as_ref().unwrap().toks;
                pl.rows(toks, toks.len() - 1, &mut rows);
            }
            let (gated, gn) = pl.project(cfg, self.stream.as_ref(), &rows, x, b);
            for (i, s) in sess.iter_mut().enumerate() {
                let r = i * w..(i + 1) * w;
                let es = s.exp.as_mut().unwrap();
                pl.convolve(&mut x[r.clone()], 1, &gated[r.clone()], &gn[r], &mut es.ple_conv);
            }
        }
        el.attn_hc.mix(cfg, x, b, &mut hn, &mut inj);
        match &layer.mixer {
            crate::qwen::Mixer::Lightning(_) | crate::qwen::Mixer::Conv(_) => unreachable!("Qwen4-Exp has no such layers"),
            crate::qwen::Mixer::Gdn(gd) => {
                let mut sts: Vec<&mut crate::qwen::GdnState> = sess
                    .iter_mut()
                    .map(|s| {
                        s.gpu_states_kept = false;
                        s.gdn[slot].as_mut().unwrap()
                    })
                    .collect();
                self.gdn_forward_rows(gd, &mut sts, &hn, &mut y);
            }
            crate::qwen::Mixer::Attn(at) => {
                let ix = el.indexer.as_ref().expect("QSA indexer");
                // Each row's indexer on its own cache: its key, and the positions it attends to.
                let sel: Vec<Option<Vec<u32>>> = sess
                    .iter_mut()
                    .enumerate()
                    .map(|(i, s)| {
                        let start = s.pos;
                        self.qsa_select_all(ix, s, slot, &hn[i * h..(i + 1) * h], 1, start)
                            .and_then(|mut v| v.pop().flatten())
                    })
                    .collect();
                let mut caches: Vec<&mut LayerCache> = sess.iter_mut().map(|s| s.kv[slot].as_mut().unwrap()).collect();
                if b == 1 {
                    let start = caches[0].len;
                    self.attn_forward_sel(at, caches[0], &hn, 1, start, cos, sin, Some(&sel), &mut y);
                } else {
                    self.attn_forward_caches(at, &mut caches, &hn, b, 0, cos, sin, Some(&sel), &mut y);
                }
            }
        }
        combine(x, &y, &inj, b, h, hc);
        el.mlp_hc.mix(cfg, x, b, &mut hn, &mut inj);
        self.exp_ffn(l, &hn, b, &mut y);
        combine(x, &y, &inj, b, h, hc);
    }

    /// The start of a Qwen4-Exp forward of `tokens` (and the embeddings `mm` at some of them):
    /// the residual streams (`hc` copies of each token's embedding) and the RoPE tables; the
    /// n-gram contexts take the tokens.
    pub(crate) fn exp_begin(&self, sess: &mut QwenSession, tokens: &[u32], mm: &[(usize, &[f32])]) -> (Vec<f32>, (Vec<f32>, Vec<f32>)) {
        let cfg = &self.cfg;
        let t = tokens.len();
        let start = sess.pos;
        let x = self.exp_embeddings(tokens, mm);
        let rope = self.exp_rope_at(&sess.spans, &sess.positions, start, t);
        // The n-gram ids of image positions are the image token (as the reference hashes them).
        {
            let es = sess.exp.as_mut().expect("Qwen4-Exp session");
            es.toks.truncate(start);
            for (i, &tk) in tokens.iter().enumerate() {
                let img = mm.iter().any(|m| m.0 == i);
                es.toks.push(if img { cfg.image_token_id.unwrap_or(tk) } else { tk });
            }
        }
        (x, rope)
    }

    /// The initial residual streams for a prompt or a batch of steps.
    fn exp_embeddings(&self, tokens: &[u32], mm: &[(usize, &[f32])]) -> Vec<f32> {
        let cfg = &self.cfg;
        let t = tokens.len();
        let (h, hc) = (cfg.hidden_size, cfg.hc_count);
        let w = hc * h;
        let mut x0 = vec![0f32; t * h];
        if let Some(s) = &self.stream {
            let rows: Vec<(usize, usize)> = tokens.iter().flat_map(|&tk| self.embed.row_spans(tk as usize, h)).collect();
            s.need_ranges(&rows);
        }
        for_chunks(&mut x0, h, t > 1, |ti, row| self.embed.row(tokens[ti] as usize, row));
        for &(i, emb) in mm {
            x0[i * h..(i + 1) * h].copy_from_slice(emb);
        }
        let mut x = vec![0f32; t * w];
        for ti in 0..t {
            for s in 0..hc {
                x[ti * w + s * h..ti * w + (s + 1) * h].copy_from_slice(&x0[ti * h..(ti + 1) * h]);
            }
        }
        x
    }

    /// Layer `l` of a Qwen4-Exp forward on the streams `x` (`[t, hc * h]`, the tokens from
    /// `sess.pos`), with the caches of slot `slot` (the layer's, or a loop pass's: see
    /// `crate::qwen4_loop`); `ple`: the n-gram block before it runs (when it is its layer).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn exp_layer(
        &self,
        ex: &Exp<'a>,
        sess: &mut QwenSession,
        l: usize,
        slot: usize,
        x: &mut [f32],
        rope: &(Vec<f32>, Vec<f32>),
        record: bool,
        ple: bool,
    ) {
        let cfg = &self.cfg;
        let (h, hc) = (cfg.hidden_size, cfg.hc_count);
        let t = x.len() / (hc * h);
        let start = sess.pos;
        let (cos, sin) = rope;
        let mut hn = Scratch::new(t * h);
        let mut y = Scratch::zeroed(t * h);
        let mut inj = vec![0f32; t * hc];
        let layer = &self.layers[l];
        let _unit = crate::stream::enter(&self.stream, l);
        let el = &ex.layers[l];
        if let Some(pl) = &ex.ple
            && pl.layer == l
            && ple
        {
            let es = sess.exp.as_mut().unwrap();
            let mut rows = Vec::with_capacity(t * pl.sizes.len());
            for i in es.toks.len() - t..es.toks.len() {
                pl.rows(&es.toks, i, &mut rows);
            }
            let (gated, gn) = pl.project(cfg, self.stream.as_ref(), &rows, x, t);
            if record {
                es.ple_conv0 = es.ple_conv.to_vec();
            }
            pl.convolve(x, t, &gated, &gn, &mut es.ple_conv);
            if record {
                es.ple_rec = gn;
            }
        }
        // Guess the current layer's experts before the attention pass.
        // The FFN reads its own learned combination of all residual streams.
        // The actual post-attention route always decides the output.
        if t == 1
            && let Some(stream) = &self.stream
            && stream.options().predict_experts
            && let crate::qwen::Ffn::Moe(m) = &layer.ffn
            && m.lamq.is_none()
        {
            el.mlp_hc.mix(cfg, x, 1, &mut hn, &mut inj);
            let mut scores = vec![0.; m.experts.n_experts()];
            crate::moe::router_logits(&m.router, &hn, h, 1, &mut scores);
            // The bottom half often changes after attention. Limit the
            // extra I/O for wrong guesses to the most likely experts.
            let routes = m.route(&scores);
            let best = &routes[..routes.len().div_ceil(2)];
            stream.prefetch_parts(l, &best.iter().map(|r| r.0).collect::<Vec<_>>());
        }
        el.attn_hc.mix(cfg, x, t, &mut hn, &mut inj);
        match &layer.mixer {
            crate::qwen::Mixer::Lightning(_) | crate::qwen::Mixer::Conv(_) => unreachable!("Qwen4-Exp has no such layers"),
            crate::qwen::Mixer::Gdn(gd) => {
                let rec = if record { Some(&mut sess.rec[slot]) } else { None };
                sess.gpu_states_kept = false;
                self.gdn_forward(gd, sess.gdn[slot].as_mut().unwrap(), rec, &hn, t, &mut y);
            }
            crate::qwen::Mixer::Attn(at) => {
                let ix = el.indexer.as_ref().expect("QSA indexer");
                let sel = self.qsa_select_all(ix, sess, slot, &hn, t, start);
                let cache = sess.kv[slot].as_mut().unwrap();
                self.attn_forward_sel(at, cache, &hn, t, start, cos, sin, sel.as_deref(), &mut y);
            }
        }
        combine(x, &y, &inj, t, h, hc);
        el.mlp_hc.mix(cfg, x, t, &mut hn, &mut inj);
        self.exp_ffn(l, &hn, t, &mut y);
        combine(x, &y, &inj, t, h, hc);
    }

    /// Ask for the union of the routed experts while the layer is held,
    /// whether the rows belong to one prompt or several sessions.
    fn exp_ffn(&self, l: usize, hn: &[f32], t: usize, y: &mut [f32]) {
        let need = |ids: &[usize]| {
            if let Some(s) = &self.stream {
                s.need_parts(l, ids);
            }
        };
        self.layers[l].ffn.forward(
            hn,
            t,
            self.cfg.hidden_size,
            y,
            self.stream.as_ref().map(|_| &need as &dyn Fn(&[usize])),
            None,
        );
    }

    /// The end of a Qwen4-Exp forward of `t` tokens: the final mixer of the streams `x` (the
    /// hidden states the LM head reads), the session advanced. The caller
    /// can use the same streamed weights for the head before releasing them.
    pub(crate) fn exp_end(
        &self,
        ex: &Exp<'a>,
        sess: &mut QwenSession,
        x: Vec<f32>,
        t: usize,
        record: bool,
    ) -> (Vec<f32>, crate::stream::UnitGuard<'_>) {
        let cfg = &self.cfg;
        let start = sess.pos;
        let mut out = vec![0f32; t * cfg.hidden_size];
        let head = crate::stream::enter(&self.stream, self.layers.len());
        ex.mixer.mix(cfg, &x, t, &mut out, &mut []);
        sess.exp.as_mut().unwrap().last_wide = x;
        sess.rec_span = if record { Some((start, t)) } else { None };
        sess.pos += t;
        (out, head)
    }

    /// The QSA indexer of full-attention layer `l` for `t` tokens at `start` (block input `hn`):
    /// caches their raw keys and the pooled keys of the blocks they complete, then picks the
    /// positions each token attends to (None for all: every visible block is in the budget).
    /// RoPE tables of sequence positions `p..p + n`: the explicit positions when set, else the
    /// M-RoPE positions of the vision spans (plain positions for text).
    fn exp_rope_at(
        &self,
        spans: &[crate::qwen::VisionSpan],
        positions: &Option<Vec<[usize; 3]>>,
        p: usize,
        n: usize,
    ) -> (Vec<f32>, Vec<f32>) {
        match positions {
            Some(ps) if ps.len() >= p + n => self.rope_cs_at(&ps[p..p + n]),
            _ => self.rope_cs(spans, p, n),
        }
    }

    /// `l`: the cache slot (the layer's, or a loop pass's, see `crate::qwen4_loop`).
    fn qsa_select_all(
        &self,
        ix: &Indexer,
        sess: &mut QwenSession,
        l: usize,
        hn: &[f32],
        t: usize,
        start: usize,
    ) -> Option<Vec<Option<Vec<u32>>>> {
        let QwenSession { exp, spans, positions, .. } = sess;
        let ic = exp.as_mut().unwrap().idx[l].as_mut().expect("indexer cache");
        let (spans, positions) = (&*spans, &*positions);
        let rope_at = |p: usize, n: usize| self.exp_rope_at(spans, positions, p, n);
        self.qsa_select(ix, ic, &rope_at, hn, t, start, l)
    }

    /// Pools the blocks of `ic` up to `upto` (exclusive) that have no pooled key yet: the mean of
    /// their raw keys, RMS-normed, rotated to the block's first position.
    pub(crate) fn qsa_pool(&self, ix: &Indexer, ic: &mut IdxCache, rope_at: &dyn Fn(usize, usize) -> (Vec<f32>, Vec<f32>), upto: usize) {
        let cfg = &self.cfg;
        let r = cfg.indexer_compress_ratio;
        let d = ic.kv.hd;
        let eps = cfg.rms_norm_eps as f32;
        let half = self.inv_freq.len();
        let mut m = vec![0f32; d];
        let mut kn = vec![0f32; d];
        for b in ic.pooled_n..upto {
            let (cos, sin) = rope_at(b * r, 1);
            m.fill(0.0);
            for p in b * r..(b + 1) * r {
                add_inplace(&mut m, ic.kv.k_at(p, 0));
            }
            scale_inplace(&mut m, 1.0 / r as f32);
            rmsnorm_f32w(&m, &ix.k_norm, eps, &mut kn);
            apply_rope(&mut kn[..2 * half], &cos, &sin);
            ic.kv.set_v(b * r + r - 1, 0, &kn);
        }
        ic.pooled_n = ic.pooled_n.max(upto);
    }

    /// [`Self::qsa_select_all`] over an indexer cache, with `rope_at(p, n)` the rotary tables of
    /// positions `p..p + n`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn qsa_select(
        &self,
        ix: &Indexer,
        ic: &mut IdxCache,
        rope_at: &dyn Fn(usize, usize) -> (Vec<f32>, Vec<f32>),
        hn: &[f32],
        t: usize,
        start: usize,
        l: usize,
    ) -> Option<Vec<Option<Vec<u32>>>> {
        let cfg = &self.cfg;
        let (nh, d, h) = (cfg.indexer_n_heads, cfg.indexer_head_dim, cfg.hidden_size);
        let r = cfg.indexer_compress_ratio;
        let eps = cfg.rms_norm_eps as f32;
        let half = self.inv_freq.len();
        let mut q = vec![0f32; t * nh * d];
        let mut k = vec![0f32; t * d];
        match &ix.k {
            Some(kl) => linear_multi(&mut [(&ix.q, nh * d, &mut q[..]), (kl, d, &mut k[..])], h, hn, t),
            None => {
                let mut qk = vec![0f32; t * (nh + 1) * d];
                linear(&ix.q, (nh + 1) * d, h, hn, t, &mut qk);
                for ti in 0..t {
                    let row = &qk[ti * (nh + 1) * d..(ti + 1) * (nh + 1) * d];
                    q[ti * nh * d..(ti + 1) * nh * d].copy_from_slice(&row[..nh * d]);
                    k[ti * d..(ti + 1) * d].copy_from_slice(&row[nh * d..]);
                }
            }
        }
        let top = cfg.indexer_budget / r;
        let last_nb = (start + t) / r;
        ic.truncate(start, r);
        ic.kv.push(&k, &vec![0f32; t * d], t);
        if last_nb <= top {
            // Every block is selected: the pooled keys wait until some token needs them.
            return None;
        }
        self.qsa_pool(ix, ic, rope_at, last_nb);
        let (cos, sin) = rope_at(start, t);
        let ic = &*ic;
        let scale = 1.0 / (d as f32).sqrt();
        let mut sel: Vec<Option<Vec<u32>>> = vec![None; t];
        let sp = SendSel(sel.as_mut_ptr());
        // Few tokens (decode, verification): each token's block scores in parallel over blocks.
        let split = t < pool::threads();
        let token = |ti: usize| {
            let qpos = start + ti;
            let nb = (qpos + 1) / r;
            if nb <= top {
                return;
            }
            let qn = qsa_query(
                &ix.q_norm,
                &q[ti * nh * d..(ti + 1) * nh * d],
                eps,
                &cos[ti * half..(ti + 1) * half],
                &sin[ti * half..(ti + 1) * half],
            );
            let mut scores = vec![0f32; nb];
            let kb = if split {
                nb.div_ceil(4 * pool::threads()).max(64).next_multiple_of(4)
            } else {
                nb
            };
            for_chunks(&mut scores, kb, split, |c, part| qsa_scores(&qn, ic, r, c * kb, part, scale));
            // SAFETY: each token's entry is written by one call.
            unsafe { *sp.get().add(ti) = qsa_select(cfg, &scores, qpos) };
        };
        if split {
            (0..t).for_each(token);
        } else {
            pool::run(t, &token);
        }
        if std::env::var_os("OXINFER_QSA_DEBUG").is_some() {
            for (i, s) in sel.iter().enumerate() {
                eprintln!(
                    "L {l} {} {:?}",
                    start + i,
                    s.clone().unwrap_or_else(|| (0..=(start + i) as u32).collect())
                );
            }
        }
        Some(sel)
    }
}

/// What the Qwen4-Exp device graphs share (the decode plans' and the MTP layer's): the shapes, and
/// how a matrix gets its device copy.
struct ExpGb<'s, 'f> {
    h: usize,
    hc: usize,
    lr: usize,
    eps: f32,
    dev: &'f dyn Fn(&'s Lin, usize, usize) -> Option<&'s crate::gpu::DeviceWeight>,
    /// A matrix the plans cannot take (LoRA, or streamed without a streamer).
    off: &'f dyn Fn(&Lin) -> bool,
    /// A LookAtMyQuant pack's graph (`crate::lamq`'s own plans run it): folded weights take their
    /// input through an `Op::Fold`, the routed experts are a placeholder `Op::Experts`.
    lamq: bool,
}

type GView = crate::gpu::decode::View;

/// After the linear op of `l` (input `x`, output `y`): its runtime LoRA updates, if any (None
/// when the device cannot take them).
/// The input of `l`'s matvec: `x`, or for a folded weight of a LookAtMyQuant graph (`lamq`) its
/// transform (`Op::Fold` into a buffer of its own; the LoRA updates still read `x`).
fn fold_in<'s>(g: &mut crate::gpu::decode::Graph<'s>, l: &'s Lin, x: GView, n_in: usize, lamq: bool) -> GView {
    match l.fold.as_deref() {
        Some(fold) if lamq => {
            let out = g.buf(n_in);
            g.ops.push(crate::gpu::decode::Op::Fold { x, out, n: n_in, fold });
            out
        }
        _ => x,
    }
}

fn lora_after<'s>(g: &mut crate::gpu::decode::Graph<'s>, l: &'s Lin, x: GView, y: GView, mode: crate::gpu::decode::LinMode) -> Option<()> {
    let gate = match mode {
        crate::gpu::decode::LinMode::AddGated(v) => Some(v),
        _ => None,
    };
    if let Some((down, up)) = g.lora_ops(l, x, y, gate)? {
        g.ops.push(down);
        g.ops.push(up);
    }
    Some(())
}

/// The buffers a hyper-connection read uses (see [`ExpGb::mix`]).
#[derive(Clone, Copy)]
struct MixBufs {
    xw: GView,
    xn: GView,
    lo: GView,
    gate: GView,
    inj: GView,
}

/// The buffers of a QSA attention block (see [`ExpGb::qsa_attn`]).
#[derive(Clone, Copy)]
struct QsaBufs {
    hn: GView,
    y: GView,
    qkv: GView,
    qo: GView,
    att: GView,
    scores: GView,
    /// The indexer's raw queries then key, and the positions selected.
    iq: GView,
    sel: GView,
}

/// The buffers of a MoE block (see [`ExpGb::moe`]).
#[derive(Clone, Copy)]
struct MoeBufs {
    hn: GView,
    y: GView,
    rlogits: GView,
    sel: GView,
    eact: GView,
    act: GView,
    act2: GView,
}

impl<'s> ExpGb<'s, '_> {
    fn lin(
        &self,
        l: &'s Lin,
        n_out: usize,
        n_in: usize,
        x: GView,
        y: GView,
        mode: crate::gpu::decode::LinMode,
    ) -> Option<crate::gpu::decode::Op<'s>> {
        Some(crate::gpu::decode::Op::Linear {
            w: l.as_ref(),
            dev: (self.dev)(l, n_out, n_in)?,
            w2: None,
            n_out,
            n_in,
            x,
            y,
            mode,
        })
    }

    /// The linear op of `l` into the graph, then its runtime LoRA updates if it has any (see
    /// [`crate::gpu::decode::Graph::lora_ops`]).
    #[allow(clippy::too_many_arguments)]
    fn put(
        &self,
        g: &mut crate::gpu::decode::Graph<'s>,
        l: &'s Lin,
        n_out: usize,
        n_in: usize,
        x: GView,
        y: GView,
        mode: crate::gpu::decode::LinMode,
    ) -> Option<()> {
        let xin = fold_in(g, l, x, n_in, self.lamq);
        g.ops.push(self.lin(l, n_out, n_in, xin, y, mode)?);
        lora_after(g, l, x, y, mode)
    }

    /// Per-stream RMSNorms of `src` into `dst` with the stream's weights (`wt`, `[hc * h]`).
    fn gnorm(&self, g: &mut crate::gpu::decode::Graph<'s>, src: GView, dst: GView, wt: &'s [f32], eps: f32) {
        let h = self.h;
        for s in 0..self.hc {
            g.ops.push(crate::gpu::decode::Op::norm(
                src.at(s * h),
                dst.at(s * h),
                &wt[s * h..(s + 1) * h],
                h,
                eps,
            ));
        }
    }

    /// A hyper-connection read of the streams `b.xw` into `out` (and the write weights into
    /// `b.inj`).
    fn mix(&self, g: &mut crate::gpu::decode::Graph<'s>, c: &'s Hc, b: MixBufs, out: GView) -> Option<()> {
        use crate::gpu::decode::{Ew, LinMode, Op};
        let (h, hc, lr) = (self.h, self.hc, self.lr);
        let w = hc * h;
        self.gnorm(g, b.xw, b.xn, &c.norm, self.eps);
        self.put(g, &c.down, lr, w, b.xn, b.lo, LinMode::Store)?;
        // The write weights next to the down projection, from the same normed streams (the
        // checkpoints' merged `down_inject` matrix in two): CUDA runs both as one launch
        // (`Gmv3`) where neither has a LoRA update between them.
        if let Some(iw) = &c.inject {
            self.put(g, iw, hc, w, b.xn, b.inj, LinMode::Store)?;
        }
        g.ops.push(Op::Ew {
            kind: Ew::SiluScale(1.0 / hc as f32),
            a: b.lo,
            b: None,
            out: b.lo,
            n: lr,
        });
        self.put(g, &c.up, w, lr, b.lo, b.gate, LinMode::Store)?;
        g.ops.push(Op::HcPre {
            gate: b.gate,
            xn: b.xn,
            out,
            n: h,
            hc,
        });
        Some(())
    }

    /// A QSA attention block over `b.hn` into `b.y`: the indexer's keys into cache `slot + 1`, its
    /// selection, the attention over cache `slot` at the positions selected.
    #[allow(clippy::too_many_arguments)]
    fn qsa_attn(
        &self,
        g: &mut crate::gpu::decode::Graph<'s>,
        cfg: &QwenConfig,
        half: usize,
        at: &'s crate::qwen::Attn,
        ix: &'s Indexer,
        b: QsaBufs,
        slot: usize,
    ) -> Option<()> {
        use crate::gpu::decode::{LinMode, Op};
        let h = self.h;
        let (nh, nkv, hd) = (cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim);
        let qw = 2 * nh * hd;
        let d = cfg.indexer_head_dim;
        let nq = cfg.indexer_n_heads * d;
        let ratio = cfg.indexer_compress_ratio.max(1);
        let top = cfg.indexer_budget / ratio;
        let eps = self.eps;
        if at.bias.is_some() {
            return None;
        }
        match &ix.k {
            Some(k) => {
                self.put(g, &ix.q, nq, h, b.hn, b.iq, LinMode::Store)?;
                self.put(g, k, d, h, b.hn, b.iq.at(nq), LinMode::Store)?;
            }
            None => self.put(g, &ix.q, nq + d, h, b.hn, b.iq, LinMode::Store)?,
        }
        g.ops.push(Op::QsaKey {
            k: b.iq.at(nq),
            kv: slot + 1,
            d,
            ratio,
            norm: &ix.k_norm,
            eps,
            half_rot: half,
            rope: 1,
        });
        g.ops.push(Op::QsaSelect {
            q: b.iq,
            kv: slot + 1,
            nh: cfg.indexer_n_heads,
            d,
            ratio,
            top,
            norm: &ix.q_norm,
            eps,
            scale: 1.0 / (d as f32).sqrt(),
            half_rot: half,
            rope: 0,
            scores: b.scores,
            cap: QSA_GPU_MAX_POS / ratio,
            sel: b.sel,
        });
        self.put(g, &at.q, qw, h, b.hn, b.qkv, LinMode::Store)?;
        self.put(g, &at.k, nkv * hd, h, b.hn, b.qkv.at(qw), LinMode::Store)?;
        self.put(g, &at.v, nkv * hd, h, b.hn, b.qkv.at(qw + nkv * hd), LinMode::Store)?;
        g.ops.push(Op::QkRope {
            qkv: b.qkv,
            q_out: b.qo,
            kv: slot,
            nh,
            nkv,
            hd,
            half_rot: half,
            q_stride: 2 * hd,
            k_off: qw,
            v_off: qw + nkv * hd,
            interleaved: false,
            q_norm: at.q_norm.as_deref(),
            k_norm: at.k_norm.as_deref(),
            eps,
            rope: 0,
            v_norm: false,
            v_from_k: false,
        });
        g.ops.push(Op::AttendSel {
            q: b.qo,
            out: b.att,
            kv: slot,
            nh,
            nkv,
            hd,
            scale: (hd as f32).powf(-0.5),
            gate: Some((b.qkv.at(hd), 2 * hd)),
            sel: b.sel,
            ratio,
            top,
        });
        self.put(g, &at.o, h, nh * hd, b.att, b.y, LinMode::Store)?;
        Some(())
    }

    /// A MoE block (the routed experts and the gated shared expert) over `b.hn` into `b.y`.
    fn moe(&self, g: &mut crate::gpu::decode::Graph<'s>, ffn: &'s crate::qwen::Ffn, b: MoeBufs) -> Option<()> {
        use crate::gpu::decode::{Experts, LinMode, Op};
        let h = self.h;
        let crate::qwen::Ffn::Moe(m) = ffn else { return None };
        if let Some(lq) = &m.lamq {
            return self.lamq_moe(g, m, lq, b);
        }
        if m.experts.act != crate::moe::Act::Silu {
            return None;
        }
        let (Some(sh), Some(shared_gate)) = (&m.shared, &m.shared_gate) else {
            return None;
        };
        let ne = m.experts.down.len();
        g.ops.push(Op::Route {
            x: b.hn,
            router: &m.router,
            gate: Some(shared_gate),
            n_exp: ne,
            h,
            k: m.experts.top_k,
            logits: b.rlogits,
            sel: b.sel,
            expert_scale: None,
            sigmoid: None,
            renorm: true,
        });
        let mut gw = Vec::with_capacity(ne);
        let mut uw = Vec::with_capacity(ne);
        for gu in &m.experts.gate_up {
            match gu {
                crate::moe::GateUp::Fused(l) if !(self.off)(l) => gw.push(l.as_ref()),
                crate::moe::GateUp::Split(a, c) if !(self.off)(a) && !(self.off)(c) => {
                    gw.push(a.as_ref());
                    uw.push(c.as_ref());
                }
                _ => return None,
            }
        }
        if m.experts.down.iter().any(|l| (self.off)(l)) {
            return None;
        }
        let lora = g.expert_lora(&m.experts, m.experts.top_k)?;
        g.ops.push(Op::Experts(Experts {
            gate: gw,
            up: (!uw.is_empty()).then_some(uw),
            down: m.experts.down.iter().map(|l| l.as_ref()).collect(),
            h,
            inter: m.experts.inter,
            k: m.experts.top_k,
            x: b.hn,
            sel: b.sel,
            act: b.eact,
            y: b.y,
            gelu: false,
            relu2: false,
            add: false,
            edits: None,
            lora,
        }));
        // The shared expert, sigmoid-gated, added to the routed experts' sum.
        let (sg, su) = (sh.gate.as_ref(), sh.up.as_ref());
        if crate::gpu::decode::pairable(&sg, &su) && !sh.gate.has_lora() && !sh.up.has_lora() {
            g.ops.push(Op::Linear {
                w: sg,
                dev: (self.dev)(&sh.gate, sh.inter, h)?,
                w2: Some((su, (self.dev)(&sh.up, sh.inter, h)?)),
                n_out: sh.inter,
                n_in: h,
                x: b.hn,
                y: b.act,
                mode: LinMode::SiluPair,
            });
        } else {
            self.put(g, &sh.gate, sh.inter, h, b.hn, b.act2, LinMode::Store)?;
            self.put(g, &sh.up, sh.inter, h, b.hn, b.act, LinMode::Store)?;
            g.ops.push(Op::Glu {
                g: b.act2,
                u: b.act,
                out: b.act,
                n: sh.inter,
                gelu: false,
            });
        }
        self.put(g, &sh.down, h, sh.inter, b.act, b.y, LinMode::AddGated(b.rlogits.at(ne)))?;
        Some(())
    }

    /// [`Self::moe`] of a LookAtMyQuant pack's layer (`crate::lamq`'s plans): the routing, the
    /// shared expert's gate and up projections (which the device runs while the host reads the
    /// chosen cold experts), a placeholder `Op::Experts` (no weights: the plan takes the layer's
    /// experts from the pack) storing the routed experts' sum, then the gated shared expert's down
    /// projection added.
    fn lamq_moe(
        &self,
        g: &mut crate::gpu::decode::Graph<'s>,
        m: &'s crate::qwen::Moe<'s>,
        lq: &'s crate::lamq::Experts<'s>,
        b: MoeBufs,
    ) -> Option<()> {
        use crate::gpu::decode::{Experts, LinMode, Op};
        let h = self.h;
        let (Some(sh), Some(shared_gate)) = (&m.shared, &m.shared_gate) else {
            return None;
        };
        if !self.lamq || sh.act != crate::moe::Act::Silu {
            return None;
        }
        let ne = lq.n;
        g.ops.push(Op::Route {
            x: b.hn,
            router: &m.router,
            gate: Some(shared_gate),
            n_exp: ne,
            h,
            k: lq.top_k,
            logits: b.rlogits,
            sel: b.sel,
            expert_scale: None,
            sigmoid: None,
            renorm: true,
        });
        self.put(g, &sh.gate, sh.inter, h, b.hn, b.act2, LinMode::Store)?;
        self.put(g, &sh.up, sh.inter, h, b.hn, b.act, LinMode::Store)?;
        g.ops.push(Op::Glu {
            g: b.act2,
            u: b.act,
            out: b.act,
            n: sh.inter,
            gelu: false,
        });
        g.ops.push(Op::Experts(Experts {
            gate: Vec::new(),
            up: None,
            down: Vec::new(),
            h,
            inter: lq.inter,
            k: lq.top_k,
            x: b.hn,
            sel: b.sel,
            act: b.eact,
            y: b.y,
            gelu: false,
            relu2: false,
            add: false,
            edits: None,
            lora: None,
        }));
        self.put(g, &sh.down, h, sh.inter, b.act, b.y, LinMode::AddGated(b.rlogits.at(ne)))
    }
}

impl<'a> QwenModel<'a> {
    /// One token's Qwen4-Exp forward as a device graph (`crate::gpu::decode`): the hyper-connection
    /// mixes and writes, the n-gram block (its embedding rows gathered on the host: the second
    /// input), Gated DeltaNet, the attention layers with their QSA indexer (its keys in a one-head
    /// KV cache after each layer's attention cache, see [`IdxCache`]; RoPE table 1 holds the
    /// angles of the first position of the block a token ends), the MoE blocks.
    /// `prefill`: for a prefill plan (`Backend::decode_plan_prefill`): no LM head, and the Gated
    /// DeltaNet layers share their buffers (no replays).
    pub(crate) fn exp_gpu_graph<'s>(&'s self, ex: &'s Exp<'s>, multi: bool, prefill: bool) -> Option<crate::gpu::decode::Graph<'s>> {
        use crate::gpu::decode::{Ew, Graph, LinMode, Op};
        use crate::qwen::{Ffn, Mixer};
        // A LookAtMyQuant pack (bucketed head, cold experts): one-token graphs for `crate::lamq`'s
        // own plans (no LM head: the plan computes the buckets' logits from the hidden state).
        let lq = self.lamq_head.is_some();
        if lq && (multi || prefill || ex.looped.is_some()) {
            return None;
        }
        let cfg = &self.cfg;
        let (h, hc, lr) = (cfg.hidden_size, cfg.hc_count, cfg.hc_lowrank);
        let w = hc * h;
        let eps = cfg.rms_norm_eps as f32;
        let (nh, nkv, hd) = (cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim);
        let qw = 2 * nh * hd;
        let d = cfg.indexer_head_dim;
        // Streamed weights (layers outside the resident set, routed experts) are wrapped by the
        // plan per step (see `crate::gpu::decode::Graph::units`).
        let streams = self.stream.is_some();
        // Runtime LoRA updates run as side paths of their matvecs (`Op::LoraDown` / `Op::LoraUp`,
        // the routed experts' `Experts::lora`).
        let dev = |l: &'s Lin, n_out: usize, n_in: usize| -> Option<&'s crate::gpu::DeviceWeight> {
            // (A pack's plan reads the weights in place: no device copies.)
            if l.is_transient() || lq {
                return (streams || lq).then(crate::gpu::decode::streamed_weight);
            }
            l.device_weight(n_out, n_in)
        };
        let off = |l: &Lin| l.is_transient() && !streams;
        let put = |g: &mut Graph<'s>, l: &'s Lin, n_out: usize, n_in: usize, x, y, mode| -> Option<()> {
            let xin = fold_in(g, l, x, n_in, lq);
            g.ops.push(Op::Linear {
                w: l.as_ref(),
                dev: dev(l, n_out, n_in)?,
                w2: None,
                n_out,
                n_in,
                x: xin,
                y,
                mode,
            });
            lora_after(g, l, x, y, mode)
        };
        let mut g = Graph::new();
        // (A routed model's planes: its routers turn one plane's rounding into other experts.)
        g.act_planes = self
            .act_planes
            .map_or(0, |(p, _)| p.dense.max(p.expert_in).max(p.expert_down).max(p.mlp_down));
        if let Some(s) = &self.stream {
            g.gate = Some(std::sync::Arc::new(s.clone()));
        }
        // Prompt plans never replay a recurrent layer. Reuse whole
        // temporary rows between disjoint parts of a layer. Each backend
        // uses the final buffer sizes as its strides. Keep the original
        // views for decode, verification and their captured inputs.
        let reuse = |g: &mut Graph<'s>, v: GView, n: usize| {
            if prefill {
                g.bufs[v.buf] = g.bufs[v.buf].max(n);
                v
            } else {
                g.buf(n)
            }
        };
        let x0 = g.buf(h);
        let xw = g.buf(w);
        let xn = g.buf(w);
        let lo = g.buf(lr);
        let gate = g.buf(w);
        let hn = g.buf(h);
        let inj = g.buf(hc);
        let y = g.buf(h);
        let qkv = g.buf(qw + 2 * nkv * hd);
        // The mixer finishes reading xn and gate before attention.
        let qo = reuse(&mut g, xn, nh * hd);
        let att = reuse(&mut g, gate, nh * hd);
        let n_attn = self.layers.iter().filter(|l| matches!(l.mixer, Mixer::Attn(_))).count();
        let nq = cfg.indexer_n_heads * d;
        let ratio = cfg.indexer_compress_ratio.max(1);
        let top = cfg.indexer_budget / ratio;
        let sel_n = (top + 1) * ratio;
        // Captured: the residual streams after the last layer (what the MTP head reads), then with
        // OXINFER_QSA_CHECK each attention layer's raw indexer queries and key and the positions
        // it selected.
        let lp = ex.looped.as_deref();
        let check = qsa_check() && !multi && !prefill && lp.is_none();
        if lp.is_some() && streams {
            return None;
        }
        let per = nq + d + sel_n;
        let n_cap = w + if check { n_attn * per } else { 0 };
        let cap = g.buf(n_cap);
        let itmp = g.buf(nq + d);
        let cap_blocks = QSA_GPU_MAX_POS / ratio;
        let scores = g.buf(cap_blocks);
        let selb = g.buf(sel_n);
        let (mut n_exp, mut top_k, mut e_inter, mut s_inter) = (0, 0, 0, 0);
        for l in &self.layers {
            match &l.ffn {
                Ffn::Moe(m) => {
                    n_exp = n_exp.max(m.experts.down.len());
                    top_k = top_k.max(m.experts.top_k);
                    e_inter = e_inter.max(m.experts.inter);
                    s_inter = s_inter.max(m.shared.as_ref()?.inter);
                    if let Some(lx) = &m.lamq {
                        n_exp = n_exp.max(lx.n);
                        top_k = top_k.max(lx.top_k);
                        e_inter = e_inter.max(lx.inter);
                    }
                }
                Ffn::Dense(_) => return None,
            }
        }
        // Feed-forward starts after the attention or recurrent block.
        let act = reuse(&mut g, qo, s_inter.max(1));
        let act2 = reuse(&mut g, att, s_inter.max(1));
        let rlogits = g.buf(n_exp + 1);
        let sel = g.buf((2 * top_k).max(1));
        // Keep the expert activations tightly packed. CUDA's grouped
        // integer GEMMs need exactly k * inter floats between rows.
        let eact = g.buf((top_k * e_inter).max(1));
        let (nk, nv, hdk, hdv) = (
            cfg.linear_num_key_heads,
            cfg.linear_num_value_heads,
            cfg.linear_key_head_dim,
            cfg.linear_value_head_dim,
        );
        let (key_dim, value_dim) = (nk * hdk, nv * hdv);
        let conv_dim = 2 * key_dim + value_dim;
        // A layer has either QSA or Gated DeltaNet.
        let gproj = reuse(&mut g, qkv, conv_dim + value_dim + 2 * nv);
        let gconv = reuse(&mut g, qo, conv_dim);
        let gout = reuse(&mut g, att, value_dim);
        let hidden = g.buf(h);
        let logits = g.buf(if prefill || lq { 1 } else { cfg.vocab_size });
        g.input = x0;
        g.hidden = hidden;
        g.n_hidden = h;
        g.rope_halves = vec![self.inv_freq.len(); 2];
        g.capture = Some((cap, n_cap));
        // The n-gram block's buffers.
        let ple = ex.ple.as_ref();
        let e = ple.map_or(1, |p| p.e);
        let emb = g.buf(e);
        let (kb, kn, qn, vb, gated, gn, cv) = if prefill && ple.is_some() {
            // The n-gram block precedes the mixer. The key has been
            // normalized when the query overwrites it. After PleGate
            // only its output and the residual streams are still live.
            let gated = reuse(&mut g, qkv, w);
            (xn, gate, xn, hn, gated, gate, xn)
        } else if ple.is_some() {
            (g.buf(w), g.buf(w), g.buf(w), g.buf(h), g.buf(w), g.buf(w), g.buf(w))
        } else {
            (emb, emb, emb, emb, emb, emb, emb)
        };
        if let Some(p) = ple {
            g.input2 = Some((emb, p.e));
        }
        let gb = ExpGb {
            h,
            hc,
            lr,
            eps,
            dev: &dev,
            off: &off,
            lamq: lq,
        };
        let gnorm = |g: &mut Graph<'s>, src, dst, wt: &'s [f32]| gb.gnorm(g, src, dst, wt, eps);
        let mb = MixBufs { xw, xn, lo, gate, inj };
        // A hyper-connection read of xw into `out` (and the write weights into `inj`).
        let mix = |g: &mut Graph<'s>, c: &'s Hc, out| gb.mix(g, c, mb, out);
        // The recurrent states and caches in the session's order (`exp_step_refs`: by cache
        // slot, see `crate::qwen4_loop::LoopAdapter::slot`), which with a loop adapter is not the
        // order the layers run in.
        let slots = ex.slot_layers();
        let (mut st_of, mut kv_of, mut ple_st) = (vec![usize::MAX; slots.len()], vec![usize::MAX; slots.len()], usize::MAX);
        for (sl, &l) in slots.iter().enumerate() {
            if let Some(p) = ple
                && p.layer == sl
            {
                ple_st = g.states.len();
                g.states.push(p.hist() * w);
            }
            match &self.layers[l].mixer {
                Mixer::Gdn(_) => {
                    st_of[sl] = g.states.len();
                    g.states.push(nv * hdk * hdv);
                    g.states.push((cfg.linear_conv_kernel_dim - 1) * conv_dim);
                }
                Mixer::Attn(_) => {
                    kv_of[sl] = g.kv.len();
                    g.kv.push((nkv, hd));
                    g.kv.push((1, d));
                }
                Mixer::Lightning(_) | Mixer::Conv(_) => return None,
            }
        }
        // The loop's buffers: the anchors, the previous pass's exits (and the first pass's for
        // LoopCD-Hidden), the entry's normed input `[ns ; na]`, the low-rank projections.
        let rank = lp.map_or(1, |lp| lp.rank);
        let (anc, sp, s0, cat, lrk, dlt) = if lp.is_some() {
            (g.buf(w), g.buf(w), g.buf(w), g.buf(2 * w), g.buf(rank), g.buf(w))
        } else {
            (x0, x0, x0, x0, x0, x0)
        };
        let blend = |g: &mut Graph<'s>, a, u, v, coef: &'s [f32]| {
            g.ops.push(Op::LoopBlend {
                a,
                u,
                v,
                out: xw,
                coef,
                n: h,
                hc,
                eps: crate::qwen4_loop::EPS,
            })
        };
        let copy = |g: &mut Graph<'s>, a, out| {
            g.ops.push(Op::Ew {
                kind: Ew::Scale(1.0),
                a,
                b: None,
                out,
                n: w,
            })
        };
        let lnorm = |g: &mut Graph<'s>, src: crate::gpu::decode::View, dst: crate::gpu::decode::View, wt: &'s [f32]| {
            for s in 0..hc {
                g.ops.push(Op::norm(
                    src.at(s * h),
                    dst.at(s * h),
                    &wt[s * h..(s + 1) * h],
                    h,
                    crate::qwen4_loop::EPS,
                ));
            }
        };
        for s in 0..hc {
            g.ops.push(Op::Ew {
                kind: Ew::Scale(1.0),
                a: x0,
                b: None,
                out: xw.at(s * h),
                n: h,
            });
        }
        let mut ai = 0;
        let n_layers = self.layers.len();
        let sched = match lp {
            Some(lp) => lp.schedule(n_layers),
            None => (0..n_layers).map(|l| (0, l)).collect(),
        };
        for (pass, li) in sched {
            let layer = &self.layers[li];
            let cslot = lp.map_or(li, |lp| lp.slot(n_layers, pass, li));
            if let Some(lp) = lp {
                if li == lp.core_start {
                    if pass == 0 {
                        copy(&mut g, xw, anc);
                    } else {
                        // The workspace entry from the previous pass's exit.
                        copy(&mut g, xw, sp);
                        if pass == 1 && lp.cd_first() {
                            copy(&mut g, xw, s0);
                        }
                        lnorm(&mut g, sp, cat, &lp.entry.norm_s);
                        lnorm(&mut g, anc, cat.at(w), &lp.entry.norm_a);
                        put(&mut g, &lp.entry.a_lin, rank, 2 * w, cat, lrk, LinMode::Store)?;
                        put(&mut g, &lp.entry.b_lin, w, rank, lrk, dlt, LinMode::Store)?;
                        blend(&mut g, anc, Some(cat), dlt, &lp.passes[pass - 1].entry);
                    }
                }
                if pass > 0
                    && let Some(mi) = lp.mixer_at(li)
                {
                    let m = &lp.mixers[mi];
                    lnorm(&mut g, sp, cat, &m.norm);
                    put(&mut g, &m.a_lin, rank, w, cat, lrk, LinMode::Store)?;
                    put(&mut g, &m.b_lin, w, rank, lrk, dlt, LinMode::Store)?;
                    blend(&mut g, xw, None, dlt, &lp.passes[pass - 1].mixers[mi]);
                }
                if pass == 0
                    && li == lp.core_end
                    && let Some((omega, first, coef)) = &lp.cd
                {
                    // LoopCD-Hidden: rms_match(x + omega (x - ref), x) per stream.
                    g.ops.push(Op::Ew {
                        kind: Ew::Combine {
                            sa: 1.0 + omega,
                            sb: -omega,
                            s: 1.0,
                        },
                        a: xw,
                        b: Some(if *first { s0 } else { sp }),
                        out: dlt,
                        n: w,
                    });
                    blend(&mut g, xw, None, dlt, coef);
                }
            }
            if pass == 0 {
                g.units.push((g.ops.len(), li));
            }
            let el = &ex.layers[li];
            if let Some(p) = ple
                && p.layer == li
                && pass == 0
            {
                let st = ple_st;
                let hist = p.hist();
                put(&mut g, &p.key, w, p.e, emb, kb, LinMode::Store)?;
                put(&mut g, &p.value, h, p.e, emb, vb, LinMode::Store)?;
                gnorm(&mut g, kb, kn, &p.norm_key);
                gnorm(&mut g, xw, qn, &p.norm_query);
                g.ops.push(Op::PleGate {
                    k: kn,
                    q: qn,
                    v: vb,
                    out: gated,
                    n: h,
                    hc,
                });
                gnorm(&mut g, gated, gn, &p.norm_conv);
                g.ops.push(Op::GdnConv {
                    x: gn,
                    out: cv,
                    state: st,
                    w: &p.conv_dense,
                    dim: w,
                    kc: hist + 1,
                    bias: None,
                });
                for src in [gated, cv] {
                    g.ops.push(Op::Ew {
                        kind: Ew::Combine { sa: 1.0, sb: 1.0, s: 1.0 },
                        a: xw,
                        b: Some(src),
                        out: xw,
                        n: w,
                    });
                }
            }
            mix(&mut g, &el.attn_hc, hn)?;
            match &layer.mixer {
                Mixer::Lightning(_) | Mixer::Conv(_) => return None,
                Mixer::Gdn(gd) => {
                    // Multi-token plans keep each recurrent layer's inputs in its own buffers (replays).
                    let (gproj, gconv) = if multi && !prefill {
                        (g.buf(conv_dim + value_dim + 2 * nv), g.buf(conv_dim))
                    } else {
                        (gproj, gconv)
                    };
                    let st = st_of[cslot];
                    put(&mut g, &gd.qkv, conv_dim, h, hn, gproj, LinMode::Store)?;
                    put(&mut g, &gd.z, value_dim, h, hn, gproj.at(conv_dim), LinMode::Store)?;
                    put(&mut g, &gd.b, nv, h, hn, gproj.at(conv_dim + value_dim), LinMode::Store)?;
                    put(&mut g, &gd.a, nv, h, hn, gproj.at(conv_dim + value_dim + nv), LinMode::Store)?;
                    g.ops.push(Op::GdnConv {
                        x: gproj,
                        out: gconv,
                        state: st + 1,
                        w: &gd.conv_w,
                        dim: conv_dim,
                        kc: cfg.linear_conv_kernel_dim,
                        bias: None,
                    });
                    g.ops.push(Op::GdnRule(crate::gpu::decode::GdnRule {
                        c: gconv,
                        z: gproj.at(conv_dim),
                        b: gproj.at(conv_dim + value_dim),
                        a: gproj.at(conv_dim + value_dim + nv),
                        out: gout,
                        state: st,
                        nk,
                        nv,
                        hdk,
                        hdv,
                        tiled: cfg.v_heads_tiled,
                        decay_coef: &gd.decay_coef,
                        dt_bias: &gd.dt_bias,
                        norm_w: &gd.norm_w,
                        eps,
                        sigmoid_gate: true,
                    }));
                    put(&mut g, &gd.out, h, value_dim, gout, y, LinMode::Store)?;
                }
                Mixer::Attn(at) => {
                    let ix = el.indexer.as_ref()?;
                    let (iq, sl) = if check {
                        (cap.at(w + ai * per), cap.at(w + ai * per + nq + d))
                    } else {
                        (itmp, selb)
                    };
                    ai += 1;
                    let qb = QsaBufs {
                        hn,
                        y,
                        qkv,
                        qo,
                        att,
                        scores,
                        iq,
                        sel: sl,
                    };
                    gb.qsa_attn(&mut g, cfg, self.inv_freq.len(), at, ix, qb, kv_of[cslot])?;
                }
            }
            g.ops.push(Op::HcPost { x: xw, y, inj, n: h, hc });
            mix(&mut g, &el.mlp_hc, hn)?;
            let mo = MoeBufs {
                hn,
                y,
                rlogits,
                sel,
                eact,
                act,
                act2,
            };
            gb.moe(&mut g, &layer.ffn, mo)?;
            g.ops.push(Op::HcPost { x: xw, y, inj, n: h, hc });
        }
        g.ops.push(Op::Ew {
            kind: Ew::Scale(1.0),
            a: xw,
            b: None,
            out: cap,
            n: w,
        });
        g.units.push((g.ops.len(), self.layers.len()));
        mix(&mut g, &ex.mixer, hidden)?;
        g.head_from = g.ops.len();
        if prefill || lq {
            return Some(g);
        }
        put(&mut g, &self.lm_head, cfg.vocab_size, h, hidden, logits, LinMode::Store)?;
        g.logits = Some((logits, cfg.vocab_size));
        Some(g)
    }

    /// The MTP layer (see [`MtpExp`]; `fc`, the norms, attention and MoE block the layer's) as
    /// one token's device graph, as `crate::qwen_mtp::QwenMtp::forward` runs it: the input row is
    /// the token's embedding then the residual streams the layer reads (`H + hc * H`), the hidden
    /// state read back the layer's output streams (the next draft step's input), the logits those
    /// of its own mixer's output through the shared LM head. Its caches: the attention's, then the
    /// indexer's keys (see [`IdxCache`]); RoPE tables as [`Self::exp_gpu_graph`]'s. None with
    /// streamed weights (runtime LoRA updates run as side paths).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn exp_mtp_gpu_graph<'s>(
        &'s self,
        e: &'s MtpExp,
        fc: &'s Lin,
        norm_emb: &'s [f32],
        norm_hidden: &'s [f32],
        attn: &'s crate::qwen::Attn,
        ffn: &'s crate::qwen::Ffn,
    ) -> Option<crate::gpu::decode::Graph<'s>> {
        use crate::gpu::decode::{Ew, Graph, LinMode, Op};
        if self.stream.is_some() {
            return None;
        }
        let cfg = &self.cfg;
        let (h, hc, lr) = (cfg.hidden_size, cfg.hc_count, cfg.hc_lowrank);
        let w = hc * h;
        let eps = cfg.rms_norm_eps as f32;
        let (nh, nkv, hd) = (cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim);
        let d = cfg.indexer_head_dim;
        let nq = cfg.indexer_n_heads * d;
        let ratio = cfg.indexer_compress_ratio.max(1);
        let sel_n = (cfg.indexer_budget / ratio + 1) * ratio;
        // (Runtime LoRA updates, of the shared head or the main model's modules the layer reads,
        // run as side paths: `ExpGb::put`, `Graph::expert_lora`.)
        let dev = |l: &'s Lin, n_out: usize, n_in: usize| -> Option<&'s crate::gpu::DeviceWeight> {
            if l.is_transient() {
                return None;
            }
            l.device_weight(n_out, n_in)
        };
        let off = |l: &Lin| l.is_transient();
        let gb = ExpGb {
            h,
            hc,
            lr,
            eps,
            dev: &dev,
            off: &off,
            lamq: false,
        };
        let crate::qwen::Ffn::Moe(m) = ffn else { return None };
        let s_inter = m.shared.as_ref()?.inter;
        let mut g = Graph::new();
        let inp = g.buf(h + w);
        let xw = g.buf(w);
        let xn = g.buf(w);
        let lo = g.buf(lr);
        let gate = g.buf(w);
        let hn = g.buf(h);
        let inj = g.buf(hc);
        let y = g.buf(h);
        let qkv = g.buf(2 * nh * hd + 2 * nkv * hd);
        let qo = g.buf(nh * hd);
        let att = g.buf(nh * hd);
        let iq = g.buf(nq + d);
        let scores = g.buf(QSA_GPU_MAX_POS / ratio);
        let selb = g.buf(sel_n);
        let act = g.buf(s_inter);
        let act2 = g.buf(s_inter);
        let rlogits = g.buf(m.experts.down.len() + 1);
        let sel = g.buf(2 * m.experts.top_k);
        let eact = g.buf(m.experts.top_k * m.experts.inter);
        let hidden = g.buf(h);
        let logits = g.buf(cfg.vocab_size);
        g.input = inp;
        g.n_input = h + w;
        g.hidden = xw;
        g.n_hidden = w;
        g.rope_halves = vec![self.inv_freq.len(); 2];
        g.kv.push((nkv, hd));
        g.kv.push((1, d));
        // Per stream: fc([enorm(e) ; hnorm_s(h_s)]).
        match &e.fc_hidden {
            None => {
                let cat = g.buf(hc * 2 * h);
                for s in 0..hc {
                    g.ops.push(Op::norm(inp, cat.at(s * 2 * h), norm_emb, h, eps));
                    g.ops.push(Op::norm(
                        inp.at(h + s * h),
                        cat.at(s * 2 * h + h),
                        &norm_hidden[s * h..(s + 1) * h],
                        h,
                        eps,
                    ));
                }
                for s in 0..hc {
                    gb.put(&mut g, fc, h, 2 * h, cat.at(s * 2 * h), xw.at(s * h), LinMode::Store)?;
                }
            }
            Some(fh) => {
                let en = g.buf(h);
                g.ops.push(Op::norm(inp, en, norm_emb, h, eps));
                gb.put(&mut g, fc, h, h, en, y, LinMode::Store)?;
                gb.gnorm(&mut g, inp.at(h), xn, norm_hidden, eps);
                for s in 0..hc {
                    gb.put(&mut g, fh, h, h, xn.at(s * h), xw.at(s * h), LinMode::Store)?;
                    g.ops.push(Op::Ew {
                        kind: Ew::Combine { sa: 1.0, sb: 1.0, s: 1.0 },
                        a: xw.at(s * h),
                        b: Some(y),
                        out: xw.at(s * h),
                        n: h,
                    });
                }
            }
        }
        let mb = MixBufs { xw, xn, lo, gate, inj };
        gb.mix(&mut g, &e.attn_hc, mb, hn)?;
        let qb = QsaBufs {
            hn,
            y,
            qkv,
            qo,
            att,
            scores,
            iq,
            sel: selb,
        };
        gb.qsa_attn(&mut g, cfg, self.inv_freq.len(), attn, &e.indexer, qb, 0)?;
        g.ops.push(Op::HcPost { x: xw, y, inj, n: h, hc });
        gb.mix(&mut g, &e.mlp_hc, mb, hn)?;
        let mo = MoeBufs {
            hn,
            y,
            rlogits,
            sel,
            eact,
            act,
            act2,
        };
        gb.moe(&mut g, ffn, mo)?;
        g.ops.push(Op::HcPost { x: xw, y, inj, n: h, hc });
        g.head_from = g.ops.len();
        gb.mix(&mut g, &e.mixer, mb, hidden)?;
        gb.put(&mut g, &self.lm_head, cfg.vocab_size, h, hidden, logits, LinMode::Store)?;
        g.logits = Some((logits, cfg.vocab_size));
        Some(g)
    }

    /// The RoPE rows of an MTP device step at `pos` (see [`Self::exp_mtp_gpu_graph`]): cos then
    /// sin of the position, then of the first position of the block it ends.
    pub(crate) fn exp_mtp_rope(&self, spans: &[crate::qwen::VisionSpan], pos: usize) -> Vec<f32> {
        let r = self.cfg.indexer_compress_ratio.max(1);
        let mut cs = Vec::with_capacity(4 * self.inv_freq.len());
        for p in [pos, (pos + 1).saturating_sub(r)] {
            let (c, s) = self.rope_cs(spans, p, 1);
            cs.extend_from_slice(&c);
            cs.extend_from_slice(&s);
        }
        cs
    }

    /// The MTP layer's indexer keys around a device step at `pos`: before it (`after` false), the
    /// pooled keys of the blocks before `pos` the host has not pooled; after it, the block the
    /// step ended pooled again on the host (as [`Self::exp_gpu_repool`]).
    pub(crate) fn exp_mtp_pool(&self, e: &MtpExp, ic: &mut IdxCache, spans: &[crate::qwen::VisionSpan], pos: usize, after: bool) {
        let r = self.cfg.indexer_compress_ratio.max(1);
        let rope_at = |p: usize, n: usize| self.rope_cs(spans, p, n);
        if after {
            ic.pooled_n = ic.pooled_n.min(pos / r);
            self.qsa_pool(&e.indexer, ic, &rope_at, (pos + 1) / r);
        } else if ic.pooled_n < pos / r {
            self.qsa_pool(&e.indexer, ic, &rope_at, pos / r);
        }
    }

    /// [`Self::exp_mtp_pool`] after a device step of `t` rows at `pos`: the blocks the rows ended
    /// pooled again on the host.
    pub(crate) fn exp_mtp_repool(&self, e: &MtpExp, ic: &mut IdxCache, spans: &[crate::qwen::VisionSpan], pos: usize, t: usize) {
        let r = self.cfg.indexer_compress_ratio.max(1);
        let rope_at = |p: usize, n: usize| self.rope_cs(spans, p, n);
        ic.pooled_n = ic.pooled_n.min(pos / r);
        self.qsa_pool(&e.indexer, ic, &rope_at, (pos + t) / r);
    }

    /// The RoPE rows of a device step of the MTP layer over `t` rows at `pos`: each table's rows
    /// in turn (the layout of [`Self::exp_rope_rows`]), from [`Self::exp_mtp_rope`]'s.
    pub(crate) fn exp_mtp_rope_rows(&self, spans: &[crate::qwen::VisionSpan], pos: usize, t: usize) -> Vec<f32> {
        let rows: Vec<Vec<f32>> = (0..t).map(|j| self.exp_mtp_rope(spans, pos + j)).collect();
        let half = rows.first().map_or(0, |r| r.len() / 2);
        let mut cs = Vec::with_capacity(t * 2 * half);
        for k in 0..2 {
            for r in &rows {
                cs.extend_from_slice(&r[k * half..(k + 1) * half]);
            }
        }
        cs
    }

    /// Runs token `tok` through the Qwen4-Exp GPU decode plan (see [`Self::exp_gpu_graph`]): the
    /// mixed hidden state and, if wanted, the logits. None (nothing changed) when unavailable.
    pub(crate) fn exp_gpu_step(
        &self,
        ex: &Exp<'a>,
        sess: &mut QwenSession,
        tok: u32,
        want_logits: bool,
    ) -> Option<(Vec<f32>, Option<Vec<f32>>)> {
        let cfg = &self.cfg;
        if sess.iv.active() || sess.pos + 1 > QSA_GPU_MAX_POS {
            return None;
        }
        let Some(plan) = self.gpu_plan() else {
            if std::env::var_os("OXINFER_GPU_PLAN_DEBUG").is_some() {
                eprintln!("[no gpu decode plan]");
            }
            if let Some(lp) = &ex.looped
                && crate::gpu::active().is_some()
            {
                static ONCE: std::sync::Once = std::sync::Once::new();
                ONCE.call_once(|| {
                    eprintln!(
                        "[looped Qwen4 (depth {}): no {} decode plan, decoding on the CPU (OXINFER_GPU_PLAN_DEBUG=1 says why)]",
                        lp.depth,
                        crate::gpu::active().map_or("GPU", |b| b.name())
                    )
                });
            }
            return None;
        };
        let h = cfg.hidden_size;
        let mut x = vec![0f32; h];
        self.embed.row(tok as usize, &mut x);
        let pos = sess.pos;
        let cs = self.exp_rope_rows(sess, pos, 1);
        let es = sess.exp.as_mut()?;
        es.toks.truncate(pos);
        es.toks.push(tok);
        let x2 = self.ngram_rows(ex, &es.toks, 1);
        self.exp_gpu_pool(ex, sess, pos);
        let w = cfg.hc_count * h;
        let mut cap = vec![0f32; w + if qsa_check() { self.exp_check_floats() } else { 0 }];
        let mut hidden = vec![0f32; h];
        let mut logits = want_logits.then(|| vec![0f32; cfg.vocab_size]);
        let kept = sess.gpu_states_kept;
        let ok = {
            let _timer = crate::prof::start(crate::prof::Cat::Matmul);
            let QwenSession { kv, gpu, gdn, exp, .. } = sess;
            let (mut kv, mut states) = exp_step_refs(gdn, kv, exp.as_deref_mut());
            plan.step(
                gpu,
                crate::gpu::decode::Step {
                    pos,
                    t: 1,
                    rope_cs: &cs,
                    x: &x,
                    x2: &x2,
                    kv: &mut kv,
                    states: &mut states,
                    hidden: &mut hidden,
                    logits: logits.as_deref_mut(),
                    params: None,
                    capture: Some(&mut cap),
                    scratch: false,
                    // (Nothing on the host wrote them since the last step on the device.)
                    states_kept: kept,
                },
            )
        };
        sess.gpu_states_kept = ok;
        if !ok {
            if std::env::var_os("OXINFER_GPU_PLAN_DEBUG").is_some() {
                eprintln!("[gpu decode step failed at {pos}]");
            }
            self.exp_failed(ex, sess, pos);
            return None;
        }
        let es = sess.exp.as_mut().unwrap();
        es.last_wide = cap[..w].to_vec();
        let ratio = es.ratio;
        // The device's pooled key of a block the token ended (for the check).
        let gpu_keys: Vec<Vec<f32>> = if cap.len() > w && (pos + 1).is_multiple_of(ratio) {
            es.idx.iter().flatten().map(|c| c.pooled(pos / ratio, ratio).to_vec()).collect()
        } else {
            Vec::new()
        };
        self.exp_gpu_repool(ex, sess, pos, 1);
        if cap.len() > w {
            self.exp_check(ex, sess, pos, &cap[w..], &gpu_keys);
        }
        sess.rec_span = None;
        sess.pos += 1;
        Some((hidden, logits))
    }

    /// One decode step of several sessions, `tokens[i]` appended to `sess[i]`, as rows of one
    /// step of the multi-token GPU plan ([`crate::gpu::decode::DecodePlan::step_rows_capture`]):
    /// the logits of each. Every session is advanced as [`Self::exp_gpu_step`] advances it (its
    /// n-gram context, its indexer's pooled keys, the residual streams its MTP head reads). None
    /// (nothing changed) when unavailable.
    pub(crate) fn exp_gpu_step_rows(
        &self,
        ex: &Exp<'a>,
        sess: &mut [&mut QwenSession],
        tokens: &[u32],
        fast: bool,
    ) -> Option<Vec<Vec<f32>>> {
        let cfg = &self.cfg;
        let b = tokens.len();
        if qsa_check() || sess.iter().any(|s| s.exp.is_none() || s.pos + 1 > QSA_GPU_MAX_POS) {
            return None;
        }
        let plan = self.gpu_rows_plan(b, fast)?;
        let (h, v, w) = (cfg.hidden_size, cfg.vocab_size, cfg.hc_count * cfg.hidden_size);
        let mut x = vec![0f32; b * h];
        for (j, &tok) in tokens.iter().enumerate() {
            self.embed.row(tok as usize, &mut x[j * h..(j + 1) * h]);
        }
        // Each session's inputs as its one-token step's: the RoPE rows of its position, its
        // n-gram rows, its indexer's keys pooled up to its position.
        let (mut cs, mut x2) = (Vec::with_capacity(b), Vec::with_capacity(b));
        for (s, &tok) in sess.iter_mut().zip(tokens) {
            let pos = s.pos;
            cs.push(self.exp_rope_rows(s, pos, 1));
            let es = s.exp.as_mut()?;
            es.toks.truncate(pos);
            es.toks.push(tok);
            x2.push(self.ngram_rows(ex, &es.toks, 1));
            self.exp_gpu_pool(ex, s, pos);
        }
        let mut hidden = vec![0f32; b * h];
        // On M3 Ultra, reusing the buffer and splitting logits across
        // the pool pays from five sessions. Four Qwen4 rows still fit
        // below 4 MiB and copy faster on the caller. GB10 starts at four.
        let parallel = b >= 4 && crate::gpu::active().is_some_and(|be| be.wide_qwen4_rows() && (b > 4 || be.name() != "metal"));
        let mut logits = if parallel {
            crate::qwen::batch::row_logits(b * v)
        } else {
            vec![0f32; b * v]
        };
        let mut cap = vec![0f32; b * w];
        let ok = {
            let _timer = crate::prof::start(crate::prof::Cat::Matmul);
            type Part<'s> = (&'s mut crate::gpu::decode::Slot, StepRefs<'s>, usize, bool);
            let mut parts: Vec<Part> = sess
                .iter_mut()
                .map(|s| {
                    let QwenSession {
                        kv,
                        gpu,
                        gdn,
                        exp,
                        pos,
                        gpu_states_kept,
                        ..
                    } = &mut **s;
                    (gpu, exp_step_refs_of(gdn, kv, exp.as_deref_mut(), true), *pos, *gpu_states_kept)
                })
                .collect();
            let mut rows: Vec<crate::gpu::decode::Row> = parts
                .iter_mut()
                .zip(cs.iter().zip(&x2))
                .zip(x.chunks(h))
                .map(|(((slot, (kv, states), pos, kept), (cs, x2)), x)| crate::gpu::decode::Row {
                    slot,
                    pos: *pos,
                    rope_cs: cs,
                    x,
                    x2,
                    kv: &mut kv[..],
                    states: &mut states[..],
                    states_kept: *kept,
                    states_lazy: true,
                })
                .collect();
            plan.step_rows_capture(&mut rows, &mut hidden, Some(&mut logits[..b * v]), &mut cap)
        };
        if !ok {
            if std::env::var_os("OXINFER_GPU_PLAN_DEBUG").is_some() {
                eprintln!("[gpu decode step of {b} rows failed]");
            }
            for s in sess.iter_mut() {
                let pos = s.pos;
                self.exp_failed(ex, s, pos);
            }
            return None;
        }
        for (j, s) in sess.iter_mut().enumerate() {
            let pos = s.pos;
            s.gpu_states_kept = true;
            if let Some(es) = s.exp.as_mut() {
                es.last_wide.clear();
                es.last_wide.extend_from_slice(&cap[j * w..(j + 1) * w]);
            }
            self.exp_gpu_repool(ex, s, pos, 1);
            s.gpu_rec = None;
            s.rec_span = None;
            s.pos += 1;
        }
        let rows = if parallel {
            crate::qwen::batch::split_logits(logits, b, v)
        } else {
            logits.chunks(v).map(<[f32]>::to_vec).collect()
        };
        Some(self.prompt_heads(sess, &hidden, rows))
    }

    /// After a pass on the device at `pos` returned false: the n-gram contexts are cut back to
    /// `pos`, and when the device had started on the pass
    /// ([`crate::gpu::decode::Slot::take_failed`]: a command buffer in error) the session is
    /// made what it was before it. The recurrent states, which the device updates in place, may
    /// hold a part of the pass: the session goes back to its latest checkpoint at or before
    /// `pos` (the start without one: [`crate::qwen::QwenSession::recover`]) and the tokens since,
    /// which it keeps for its n-gram contexts, run again on the CPU. A session with image
    /// positions since that checkpoint, or explicit positions, cannot be replayed (their
    /// embeddings are not kept): the request ends there ([`crate::gpu::pass_lost`]).
    pub(crate) fn exp_failed(&self, ex: &Exp<'a>, sess: &mut QwenSession, pos: usize) {
        let Some(es) = sess.exp.as_mut() else { return };
        es.toks.truncate(pos);
        if !sess.gpu.take_failed() || sess.pos != pos {
            return;
        }
        let from = sess.recoverable();
        if sess.positions.is_some() || sess.spans.iter().any(|s| s.start + s.gh * s.gw > from) {
            sess.gpu_states_kept = false;
            crate::gpu::pass_lost(
                "left a conversation with images since its last checkpoint between two positions (their embeddings are not \
                 kept to run again)",
            );
        }
        let toks: Vec<u32> = sess.exp.as_ref().map_or(Vec::new(), |e| e.toks[from.min(e.toks.len())..].to_vec());
        let from = sess.recover();
        if std::env::var_os("OXINFER_GPU_PLAN_DEBUG").is_some() {
            eprintln!(
                "[a pass failed on the GPU at position {pos}: the session is back at {from}, {} tokens run again on the CPU]",
                toks.len()
            );
        }
        crate::gpu::on_cpu(|| {
            for chunk in toks.chunks(512) {
                self.exp_forward(ex, sess, chunk, &[], false);
            }
        });
        debug_assert_eq!(sess.pos, pos);
    }

    /// The RoPE rows of a GPU step of `t` tokens at `pos` (see [`Self::exp_gpu_graph`]): per token
    /// cos then sin of its position, then of the first position of the block it ends.
    fn exp_rope_rows(&self, sess: &QwenSession, pos: usize, t: usize) -> Vec<f32> {
        let half = self.inv_freq.len();
        let r = self.cfg.indexer_compress_ratio.max(1);
        let mut cs = Vec::with_capacity(4 * t * half);
        for j in 0..t {
            let (c, s) = self.exp_rope_at(&sess.spans, &sess.positions, pos + j, 1);
            cs.extend_from_slice(&c);
            cs.extend_from_slice(&s);
        }
        for j in 0..t {
            let (c, s) = self.exp_rope_at(&sess.spans, &sess.positions, (pos + j + 1).saturating_sub(r), 1);
            cs.extend_from_slice(&c);
            cs.extend_from_slice(&s);
        }
        cs
    }

    /// After a GPU step of `t` tokens at `pos`: the blocks they ended pooled again on the host,
    /// so that the cache holds the CPU path's pooled keys. The device's own (which that step's
    /// scores used) can differ in the last bit: its RMSNorm takes `rsqrt` where the CPU path
    /// takes `powf(-0.5)`, which is not correctly rounded on every platform.
    fn exp_gpu_repool(&self, ex: &Exp<'a>, sess: &mut QwenSession, pos: usize, t: usize) {
        let r = self.cfg.indexer_compress_ratio.max(1);
        if let Some(es) = sess.exp.as_mut() {
            for c in es.idx.iter_mut().flatten() {
                c.pooled_n = pos / r;
            }
        }
        self.exp_gpu_pool(ex, sess, pos + t);
    }

    /// Before a GPU step at `pos`: the pooled keys of the blocks before it that the CPU path has
    /// not pooled yet (it pools only once QSA drops blocks).
    fn exp_gpu_pool(&self, ex: &Exp<'a>, sess: &mut QwenSession, pos: usize) {
        let r = self.cfg.indexer_compress_ratio.max(1);
        let QwenSession { exp, spans, positions, .. } = sess;
        let Some(es) = exp.as_mut() else { return };
        let (spans, positions) = (&*spans, &*positions);
        let rope_at = |p: usize, n: usize| self.exp_rope_at(spans, positions, p, n);
        for (el, ic) in ex.layers.iter().zip(es.idx.iter_mut()) {
            if let (Some(ix), Some(ic)) = (&el.indexer, ic)
                && ic.pooled_n < pos / r
            {
                self.qsa_pool(ix, ic, &rope_at, pos / r);
            }
        }
    }

    /// Floats per step of the OXINFER_QSA_CHECK capture (after the residual streams).
    fn exp_check_floats(&self) -> usize {
        let cfg = &self.cfg;
        let r = cfg.indexer_compress_ratio.max(1);
        let n_attn = self
            .layers
            .iter()
            .filter(|l| matches!(l.mixer, crate::qwen::Mixer::Attn(_)))
            .count();
        n_attn * ((cfg.indexer_n_heads + 1) * cfg.indexer_head_dim + (cfg.indexer_budget / r + 1) * r)
    }

    /// OXINFER_QSA_CHECK after a GPU step at `pos`: each attention layer's selection from the CPU
    /// path's scoring of the same raw queries over the same cache, against the GPU's (`got`: per
    /// layer the raw queries and key, then the positions); the pooled key of a block the token
    /// ended (`gpu_keys`, per layer) against the CPU pooling of the same raw keys.
    fn exp_check(&self, ex: &Exp<'a>, sess: &mut QwenSession, pos: usize, got: &[f32], gpu_keys: &[Vec<f32>]) {
        let cfg = &self.cfg;
        let (nh, d) = (cfg.indexer_n_heads, cfg.indexer_head_dim);
        let r = cfg.indexer_compress_ratio.max(1);
        let top = cfg.indexer_budget / r;
        let eps = cfg.rms_norm_eps as f32;
        let per = (nh + 1) * d + (top + 1) * r;
        let (cos, sin) = self.exp_rope_at(&sess.spans, &sess.positions, pos, 1);
        let es = sess.exp.as_mut().unwrap();
        let mut ai = 0;
        for (l, (el, ic)) in ex.layers.iter().zip(es.idx.iter_mut()).enumerate() {
            let (Some(ix), Some(ic)) = (&el.indexer, ic) else { continue };
            let row = &got[ai * per..(ai + 1) * per];
            if let Some(gpu_key) = gpu_keys.get(ai) {
                let b = pos / r;
                let cpu_key = ic.pooled(b, r);
                let ulps = gpu_key
                    .iter()
                    .zip(cpu_key)
                    .map(|(a, c)| (a.to_bits() as i64 - c.to_bits() as i64).abs())
                    .max()
                    .unwrap_or(0);
                if ulps > 0 {
                    eprintln!("[qsa check] layer {l} pos {pos}: device pooled key of block {b} off by up to {ulps} ulp");
                }
            }
            ai += 1;
            let nb = (pos + 1) / r;
            if nb <= top {
                continue;
            }
            let qn = qsa_query(&ix.q_norm, &row[..nh * d], eps, &cos, &sin);
            let scale = 1.0 / (d as f32).sqrt();
            let scores: Vec<f32> = (0..nb).map(|b| qsa_score(&qn, ic.pooled(b, r), d, scale)).collect();
            let cpu = qsa_select(cfg, &scores, pos).unwrap_or_default();
            let gpu: Vec<u32> = row[(nh + 1) * d..(nh + 1) * d + cpu.len()].iter().map(|v| v.to_bits()).collect();
            if gpu != cpu {
                let cb: std::collections::BTreeSet<u32> = cpu.iter().map(|p| p / r as u32).collect();
                let gb: std::collections::BTreeSet<u32> = gpu.iter().map(|p| p / r as u32).collect();
                let only: Vec<(u32, f32)> = cb
                    .symmetric_difference(&gb)
                    .map(|&b| (b, scores.get(b as usize).copied().unwrap_or(f32::NAN)))
                    .collect();
                eprintln!("[qsa check] layer {l} pos {pos}: selection differs, blocks (score) in one only: {only:?}");
            }
        }
    }
}

/// The Qwen4-Exp parts of the MTP layer: per stream `s`, `x_s = fc([enorm(e) ; hnorm_s(h_s)])` from
/// the trunk's residual streams `h` (pre-mixer) and the next token's embedding `e`, then one
/// QSA-attention + MoE layer with hyper-connections; the next draft step reads its streams, its
/// own final mixer gives the hidden state of the (shared) LM head.
pub struct MtpExp<'a> {
    /// `fc_hidden` (`[H, H]`) when the checkpoint splits the projection (then the layer's `fc` is
    /// `fc_embedding`), None for GGUF's `[H, 2H]` `eh_proj`.
    pub(crate) fc_hidden: Option<Lin<'a>>,
    pub(crate) attn_hc: Hc<'a>,
    pub(crate) mlp_hc: Hc<'a>,
    pub(crate) mixer: Hc<'a>,
    pub(crate) indexer: Indexer<'a>,
}

impl<'a> MtpExp<'a> {
    /// Loads the parts under `p` (`mtp.`); `split`: the checkpoint has `fc_embedding` and
    /// `fc_hidden` rather than one `fc`.
    pub(crate) fn load(ld: &Loader<'a, '_>, p: &str, split: bool) -> Result<Self> {
        let h = ld.cfg.hidden_size;
        let lp = format!("{p}layers.0.");
        Ok(MtpExp {
            fc_hidden: if split {
                Some(ld.lin(&format!("{p}fc_hidden.weight"), h, h)?)
            } else {
                None
            },
            attn_hc: Hc::load(ld, &format!("{lp}attn_hyper_connection."), true)?,
            mlp_hc: Hc::load(ld, &format!("{lp}mlp_hyper_connection."), true)?,
            mixer: Hc::load(ld, &format!("{p}hyper_connection_mixer."), false)?,
            indexer: load_indexer(ld, &format!("{lp}self_attn.indexer."))?,
        })
    }

    pub(crate) fn lins(&self) -> Vec<&Lin<'a>> {
        let mut v: Vec<&Lin> = self.fc_hidden.iter().collect();
        v.extend(self.attn_hc.lins());
        v.extend(self.mlp_hc.lins());
        v.extend(self.mixer.lins());
        v.extend(self.indexer.lins());
        v
    }

    /// The LM head's input (`[t, H]`) for MTP output streams `x` (`[t, hc * H]`).
    pub(crate) fn mix_out(&self, cfg: &QwenConfig, x: &[f32], t: usize) -> Vec<f32> {
        let mut out = vec![0f32; t * cfg.hidden_size];
        self.mixer.mix(cfg, x, t, &mut out, &mut []);
        out
    }
}

/// The MTP layer's indexer cache (Qwen4-Exp).
pub fn new_idx_cache(cfg: &QwenConfig) -> IdxCache {
    IdxCache::new(cfg.indexer_head_dim)
}

impl IdxCache {
    /// Drops the keys of positions from `len` on.
    pub fn truncate_to(&mut self, len: usize, ratio: usize) {
        self.truncate(len, ratio.max(1));
    }

    /// The keys as a one-head KV cache (raw keys, pooled keys at the ends of blocks).
    pub(crate) fn kv_mut(&mut self) -> &mut LayerCache {
        &mut self.kv
    }
}

impl QwenModel<'_> {
    /// Floats per position of the hidden state the MTP head reads: the residual streams for
    /// Qwen4-Exp (`hc * H`), else the final-normed hidden state (`H`).
    pub fn mtp_width(&self) -> usize {
        if self.cfg.is_exp() {
            self.cfg.hc_count * self.cfg.hidden_size
        } else {
            self.cfg.hidden_size
        }
    }

    /// The MTP head's inputs for the positions of the last forward: `hs` (its hidden states), or
    /// for Qwen4-Exp the residual streams it kept.
    pub fn mtp_hidden<'s>(&self, sess: &'s QwenSession, hs: &'s [f32]) -> &'s [f32] {
        match &sess.exp {
            Some(e) if self.cfg.is_exp() => &e.last_wide,
            _ => hs,
        }
    }
}

/// Bytes of the n-gram embedding table in the checkpoint at `path` (a GGUF file or the first part
/// of a split one; 0 when there is none or it cannot be told): read a few rows per token, it never
/// needs to fit in memory.
pub fn ngram_table_bytes(path: &std::path::Path) -> u64 {
    if !crate::gguf::is_gguf(path) {
        return 0;
    }
    let Ok(parts) = crate::gguf::split_files(path) else { return 0 };
    parts
        .iter()
        .filter_map(|p| crate::gguf::read_header(p).ok())
        .flat_map(|h| h.tensors.into_iter())
        .filter(|t| t.name == "per_layer_token_embd.weight")
        .map(|t| (t.end - t.start) as u64)
        .sum()
}

/// Whether `model_type` (of `config.json`, or its `text_config`) is this architecture: Qwen4-Exp
/// (`qwen4_exp`) or its release, Qwen4 (`qwen4_moe`: transformers' `Qwen4Moe*` classes subclass
/// the `Qwen4Exp*` ones unchanged; llama.cpp writes both as GGUF architecture `qwen4exp`).
pub fn is_model_type(mt: &str) -> bool {
    matches!(mt, "qwen4_exp" | "qwen4_exp_text" | "qwen4_moe" | "qwen4_moe_text")
}

/// Whether a Qwen4-Exp checkpoint is too big to hold in memory: its weights other than the n-gram
/// table over 75% of RAM (the table is read from storage as used).
pub fn too_big(path: &std::path::Path) -> bool {
    // A LookAtMyQuant pack keeps its hot weights and reads the rest itself: never streamed.
    if crate::lamq::is_pack(path) {
        return false;
    }
    let bytes = crate::safetensors::checkpoint_bytes(path).saturating_sub(ngram_table_bytes(path));
    crate::platform::total_memory().is_some_and(|m| bytes as f64 > 0.75 * m as f64) || !crate::platform::fits_in_memory(bytes)
}

impl QwenSession {
    /// The recurrent states in GPU plan order: per layer, the n-gram block's conv state (Qwen4-Exp,
    /// before its layer) then the Gated DeltaNet rule and conv states.
    pub(crate) fn recurrent_states(&mut self) -> Vec<&mut [f32]> {
        let QwenSession { gdn, exp, .. } = self;
        recurrent_states_of(gdn, exp.as_deref_mut())
    }
}

pub(crate) fn recurrent_states_of<'s>(gdn: &'s mut [Option<crate::qwen::GdnState>], exp: Option<&'s mut ExpSession>) -> Vec<&'s mut [f32]> {
    exp_step_refs(gdn, &mut [], exp).1
}

/// The KV caches of a GPU step in plan order (per attention layer, its cache of `kv` then its
/// indexer's) and the recurrent states (see [`QwenSession::recurrent_states`]).
type StepRefs<'s> = (Vec<&'s mut LayerCache>, Vec<&'s mut [f32]>);
fn exp_step_refs<'s>(
    gdn: &'s mut [Option<crate::qwen::GdnState>],
    kv: &'s mut [Option<LayerCache>],
    exp: Option<&'s mut ExpSession>,
) -> StepRefs<'s> {
    exp_step_refs_of(gdn, kv, exp, false)
}

/// [`exp_step_refs`]; `dev`: the states as a batched device step takes them
/// (`PageVec::device_mut`: not brought down from the device first, for a row with
/// [`crate::gpu::decode::Row::states_lazy`]).
fn exp_step_refs_of<'s>(
    gdn: &'s mut [Option<crate::qwen::GdnState>],
    kv: &'s mut [Option<LayerCache>],
    exp: Option<&'s mut ExpSession>,
    dev: bool,
) -> StepRefs<'s> {
    fn of(v: &mut crate::quant::PageVec<f32>, dev: bool) -> &mut [f32] {
        if dev { v.device_mut() } else { &mut v[..] }
    }
    let (ple, mut ple_conv, idx) = match exp {
        Some(e) => {
            let ExpSession {
                ple_layer, ple_conv, idx, ..
            } = e;
            (*ple_layer, ple_layer.is_some().then(|| of(ple_conv, dev)), Some(idx))
        }
        None => (None, None, None),
    };
    let mut v: Vec<&mut [f32]> = Vec::new();
    for (l, g) in gdn.iter_mut().enumerate() {
        if ple == Some(l)
            && let Some(p) = ple_conv.take()
        {
            v.push(p);
        }
        if let Some(g) = g {
            v.push(of(&mut g.s, dev));
            v.push(of(&mut g.conv, dev));
        }
    }
    let mut ix = idx.into_iter().flat_map(|i| i.iter_mut().flatten().map(|c| &mut c.kv));
    let mut caches = Vec::new();
    for c in kv.iter_mut().flatten() {
        caches.push(c);
        if let Some(i) = ix.next() {
            caches.push(i);
        }
    }
    (caches, v)
}

/// Whether one token's n-gram rows can be read inline:
/// when every page they touch is in the page cache (`mincore`; elsewhere always).
/// `OXINFER_NGRAM_POOL1=1`: always on the pool; `=0`: always here.
fn ngram_inline(table: &NgramTable, rows: &[usize]) -> bool {
    static MODE: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    match *MODE.get_or_init(|| std::env::var("OXINFER_NGRAM_POOL1").ok().map(|v| v == "0")) {
        Some(inline) => inline,
        None => rows.iter().all(|&r| table.row_ranges(r).all(|(a, n)| resident(a, n))),
    }
}

/// Whether the pages of `[addr, addr + len)` are all in memory.
#[cfg(any(target_os = "linux", target_os = "android", target_os = "macos", target_os = "ios"))]
fn resident(addr: usize, len: usize) -> bool {
    unsafe extern "C" {
        fn mincore(addr: *mut std::ffi::c_void, len: usize, vec: *mut u8) -> i32;
        fn getpagesize() -> i32;
    }
    static PAGE: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    // SAFETY: no arguments.
    let page = *PAGE.get_or_init(|| (unsafe { getpagesize() }).max(4096) as usize);
    let a0 = addr & !(page - 1);
    let n = (addr + len.max(1) - a0).div_ceil(page);
    let mut v = [0u8; 8];
    if n > v.len() {
        return false;
    }
    // SAFETY: a range of a live mapping (the table's rows), page-aligned; `v` has `n` entries.
    (unsafe { mincore(a0 as *mut std::ffi::c_void, n * page, v.as_mut_ptr()) }) == 0 && v[..n].iter().all(|&b| b & 1 != 0)
}

#[cfg(not(any(target_os = "linux", target_os = "android", target_os = "macos", target_os = "ios")))]
fn resident(_addr: usize, _len: usize) -> bool {
    true
}

impl<'a> QwenModel<'a> {
    /// The n-gram embedding rows (`[t, e]`) of the last `t` tokens of `toks`.
    fn ngram_rows(&self, ex: &Exp<'a>, toks: &[u32], t: usize) -> Vec<f32> {
        let Some(p) = &ex.ple else { return Vec::new() };
        let mut out = vec![0f32; t * p.e];
        let mut rows = Vec::with_capacity(t * p.e / p.table.dim);
        for j in 0..t {
            p.rows(toks, toks.len() - t + j, &mut rows);
        }
        // On the thread pool: a row is a page fault where the mapped table's page is not mapped
        // yet, a read from storage where it is not in the page cache (Qwen4-35B-A3B on an RTX PRO
        // 6000's host, a verification of 3 tokens: 0.2 ms, at times 2.4 to 16 ms, one row after
        // the other).
        // For a single token whose rows are all resident, waking the pool
        // costs more than the reads (58-59 us inline vs 83-91 us on a 6000
        // host). For cold pages the pool wins (1.6-1.9 vs 5.8-6.9 ms).
        let parallel = t != 1 || !ngram_inline(&p.table, &rows);
        p.table.gather(&rows, &mut out, parallel);
        out
    }

    /// A prefill pass of `tokens` on the GPU prefill plan (`QwenModel::gpu_prefill_plan`; chunks of
    /// the plan's size): the mixed hidden states, as [`Self::exp_forward`] gives them (without
    /// recording for rewinds). None (nothing changed) when unavailable; a failure past the first
    /// chunk finishes the pass on the host path.
    pub(crate) fn exp_gpu_prefill(&self, ex: &Exp<'a>, sess: &mut QwenSession, tokens: &[u32], mm: &[(usize, &[f32])]) -> Option<Vec<f32>> {
        let cfg = &self.cfg;
        let t = tokens.len();
        if sess.iv.active() || !sess.capture.is_empty() || self.stream.is_some() || sess.pos + t > QSA_GPU_MAX_POS {
            return None;
        }
        let plan = self.gpu_prefill_plan()?;
        let n = plan.tokens();
        let (h, w) = (cfg.hidden_size, cfg.hc_count * cfg.hidden_size);
        let pos = sess.pos;
        let mut x = vec![0f32; t * h];
        for_chunks(&mut x, h, t > 1, |ti, row| self.embed.row(tokens[ti] as usize, row));
        for &(i, emb) in mm {
            x[i * h..(i + 1) * h].copy_from_slice(emb);
        }
        // The n-gram ids of image positions are the image token (as the reference hashes them).
        let es = sess.exp.as_mut()?;
        es.toks.truncate(pos);
        for (i, &tk) in tokens.iter().enumerate() {
            let img = mm.iter().any(|m| m.0 == i);
            es.toks.push(if img { cfg.image_token_id.unwrap_or(tk) } else { tk });
        }
        // The prompt's keys and values come down step by step: room for all of them at once (and
        // for the chunks `generate::prefill` feeds after this one), the attention's caches and
        // the indexer's. (Growing them in a step's launches held the device idle: 15 ms of a
        // 2048-token step at 2048 positions.)
        let ahead = crate::generate::prompt_ahead();
        for c in sess.kv.iter_mut().flatten() {
            c.reserve(t + ahead);
        }
        if let Some(es) = sess.exp.as_mut() {
            for c in es.idx.iter_mut().flatten() {
                c.kv.reserve(t + ahead);
            }
        }
        let mut hidden = vec![0f32; t * h];
        // (The residual streams of every position only for an MTP head reading them.)
        let want_wide = sess.exp.as_ref().is_some_and(|e| e.want_wide);
        let mut wide = vec![0f32; if want_wide { t * w } else { 0 }];
        let mut c = 0;
        while c < t {
            let m = n.min(t - c);
            let p = pos + c;
            let cs = self.exp_rope_rows(sess, p, m);
            let x2 = {
                let es = sess.exp.as_ref()?;
                self.ngram_rows(ex, &es.toks[..p + m], m)
            };
            self.exp_gpu_pool(ex, sess, p);
            // (The device's recurrent states are the host's when the last step on the device left
            // them and nothing on the host wrote them since: not sent up again, 63 MB for
            // Qwen4-35B-A3B, which a step's first kernels waited for.)
            let kept = sess.gpu_states_kept;
            let ok = {
                let _timer = crate::prof::start(crate::prof::Cat::Matmul);
                let QwenSession { kv, gpu, gdn, exp, .. } = sess;
                let (mut kv, mut states) = exp_step_refs(gdn, kv, exp.as_deref_mut());
                plan.step(
                    gpu,
                    crate::gpu::decode::Step {
                        pos: p,
                        t: m,
                        rope_cs: &cs,
                        x: &x[c * h..(c + m) * h],
                        x2: &x2,
                        kv: &mut kv,
                        states: &mut states,
                        hidden: &mut hidden[c * h..(c + m) * h],
                        logits: None,
                        params: None,
                        capture: want_wide.then(|| &mut wide[c * w..(c + m) * w]),
                        scratch: false,
                        states_kept: kept,
                    },
                )
            };
            sess.gpu_states_kept = ok;
            if !ok {
                if std::env::var_os("OXINFER_GPU_PLAN_DEBUG").is_some() {
                    eprintln!("[gpu prefill step failed at {p}]");
                }
                // (The pass's later tokens, pushed above, come again with the host path.)
                self.exp_failed(ex, sess, p);
                break;
            }
            self.exp_gpu_repool(ex, sess, p, m);
            sess.pos += m;
            c += m;
        }
        sess.rec_span = None;
        if c == 0 {
            sess.exp.as_mut()?.toks.truncate(pos);
            return None;
        }
        if c < t {
            // The rest on the host path.
            let rest: Vec<(usize, &[f32])> = mm.iter().filter(|m| m.0 >= c).map(|&(i, e)| (i - c, e)).collect();
            let (hs, _) = self.exp_forward(ex, sess, &tokens[c..], &rest, false);
            hidden.truncate(c * h);
            hidden.extend_from_slice(&hs);
            let es = sess.exp.as_mut().unwrap();
            let tail = std::mem::take(&mut es.last_wide);
            if want_wide {
                wide.truncate(c * w);
                wide.extend_from_slice(&tail);
            }
        }
        sess.exp.as_mut().unwrap().last_wide = wide;
        Some(hidden)
    }

    /// A speculative verification of `tokens` on the multi-token GPU plan (see
    /// `QwenModel::gpu_verify_hidden`): the mixed hidden states and the logits, the session
    /// advanced (indexer keys, n-gram contexts and the MTP head's residual streams included) and
    /// what a rewind inside the pass needs recorded.
    pub(crate) fn exp_gpu_pass(&self, ex: &Exp<'a>, sess: &mut QwenSession, tokens: &[u32], fast: bool) -> Option<(Vec<f32>, Vec<f32>)> {
        let cfg = &self.cfg;
        let t = tokens.len();
        if sess.pos + t > QSA_GPU_MAX_POS {
            return None;
        }
        // One token (a speculative round without drafts): the decode plan plain steps run on,
        // not a plan of its own.
        let plan = if t == 1 && !qsa_check() {
            self.gpu_plan()?
        } else {
            self.gpu_multi_plan_pub(t, fast)?
        };
        let h = cfg.hidden_size;
        let w = cfg.hc_count * h;
        let pos = sess.pos;
        let mut x = vec![0f32; t * h];
        for (j, &tok) in tokens.iter().enumerate() {
            self.embed.row(tok as usize, &mut x[j * h..(j + 1) * h]);
        }
        let cs = self.exp_rope_rows(sess, pos, t);
        let x2 = {
            let es = sess.exp.as_mut()?;
            es.toks.truncate(pos);
            es.toks.extend_from_slice(tokens);
            self.ngram_rows(ex, &es.toks, t)
        };
        self.exp_gpu_pool(ex, sess, pos);
        let nc = w;
        let mut captured = vec![0f32; t * nc];
        let mut hidden = vec![0f32; t * h];
        let mut logits = vec![0f32; t * cfg.vocab_size];
        let mut snap = sess.gpu_rec.take().map(|r| r.states).unwrap_or_default();
        // (A plan that keeps them on the device needs no host copy: an empty snapshot.)
        if plan.snapshots_states() {
            snap.clear();
        } else if t > 1 {
            let src = sess.recurrent_states();
            snap.resize_with(src.len(), Vec::new);
            for (dst, s) in snap.iter_mut().zip(&src) {
                dst.clear();
                dst.extend_from_slice(s);
            }
        }
        let kept = sess.gpu_states_kept;
        let ok = {
            let _timer = crate::prof::start(crate::prof::Cat::Matmul);
            let QwenSession { kv, gpu, gdn, exp, .. } = sess;
            let (mut kv, mut states) = exp_step_refs(gdn, kv, exp.as_deref_mut());
            plan.step(
                gpu,
                crate::gpu::decode::Step {
                    pos,
                    t,
                    rope_cs: &cs,
                    x: &x,
                    x2: &x2,
                    kv: &mut kv,
                    states: &mut states,
                    hidden: &mut hidden,
                    logits: Some(&mut logits),
                    params: None,
                    capture: Some(&mut captured),
                    scratch: false,
                    states_kept: kept,
                },
            )
        };
        sess.gpu_states_kept = ok;
        if !ok {
            self.exp_failed(ex, sess, pos);
            return None;
        }
        let es = sess.exp.as_mut()?;
        es.last_wide.clear();
        for j in 0..t {
            es.last_wide.extend_from_slice(&captured[j * nc..(j + 1) * nc]);
        }
        self.exp_gpu_repool(ex, sess, pos, t);
        sess.rec_span = None;
        sess.gpu_rec = (t > 1).then(|| {
            Box::new(crate::qwen::GpuRec {
                plan,
                start: pos,
                len: t,
                states: snap,
            })
        });
        sess.pos += t;
        Some((hidden, logits))
    }
}

#[cfg(all(test, feature = "gpu", any(target_os = "macos", target_os = "ios"), target_arch = "aarch64"))]
mod qsa_gpu_tests {
    use super::*;
    use crate::gpu::Backend;
    use crate::gpu::decode::{Graph, Op, Slot, Step};

    fn lcg(s: &mut u64) -> f32 {
        *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((*s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }

    /// The Metal QSA ops against the CPU path: the pooled key of a block the token ends, and
    /// the positions selected (blocks drawn from few distinct pooled keys, so that many scores
    /// tie exactly and the budget's boundary falls inside a tie: the lower blocks must win).
    #[test]
    fn qsa_select_matches_cpu() {
        let Ok(be) = crate::metal::MetalBackend::new() else { return };
        check_selection(&be, 4, 128); // Four lanes per block, the released Qwen models.
        check_selection(&be, 3, 64); // Generic kernel, one lane per block.
    }

    fn check_selection(be: &crate::metal::MetalBackend, nh: usize, d: usize) {
        let (r, top, half) = (4, 512, 32);
        let eps = 1e-6f32;
        let mut seed = 7u64;
        let qw: Vec<f32> = (0..d).map(|_| 1.0 + 0.5 * lcg(&mut seed)).collect();
        let kw: Vec<f32> = (0..d).map(|_| 1.0 + 0.5 * lcg(&mut seed)).collect();
        let cap = 4096;
        let sel_n = (top + 1) * r;
        let mut g = Graph::new();
        let inp = g.buf(nh * d + d);
        let scores = g.buf(cap);
        let sel = g.buf(sel_n);
        g.input = inp;
        g.n_input = nh * d + d;
        g.hidden = inp;
        g.n_hidden = 1;
        g.kv.push((1, d));
        g.rope_halves = vec![half, half];
        g.capture = Some((sel, sel_n));
        g.ops.push(Op::QsaKey {
            k: inp.at(nh * d),
            kv: 0,
            d,
            ratio: r,
            norm: &kw,
            eps,
            half_rot: half,
            rope: 1,
        });
        g.ops.push(Op::QsaSelect {
            q: inp,
            kv: 0,
            nh,
            d,
            ratio: r,
            top,
            norm: &qw,
            eps,
            scale: 1.0 / (d as f32).sqrt(),
            half_rot: half,
            rope: 0,
            scores,
            cap,
            sel,
        });
        g.head_from = g.ops.len();
        let plan = be.decode_plan(&g).expect("QSA plan");
        // Cached positions: random raw keys; the pooled key of block b is one of 40 vectors.
        // Cross a score-row padding boundary at 2,048 complete blocks.
        let start = 8189;
        let t = 9;
        let distinct: Vec<Vec<f32>> = (0..40).map(|_| (0..d).map(|_| lcg(&mut seed)).collect()).collect();
        let mut cache = LayerCache::new(1, d);
        for p in 0..start {
            let k: Vec<f32> = (0..d).map(|_| lcg(&mut seed)).collect();
            let v = if (p + 1) % r == 0 {
                distinct[(p / r * 7919) % distinct.len()].clone()
            } else {
                vec![0f32; d]
            };
            cache.push(&k, &v, 1);
        }
        let angles = |p: usize| -> (Vec<f32>, Vec<f32>) {
            let a: Vec<f32> = (0..half).map(|i| p as f32 * 0.37f32.powi(i as i32)).collect();
            (a.iter().map(|x| x.cos()).collect(), a.iter().map(|x| x.sin()).collect())
        };
        let mut slot = Slot::default();
        let mut ties = 0;
        let mut batched_cache = cache.clone();
        let mut inputs = Vec::new();
        let mut ropes = vec![0f32; t * 4 * half];
        let mut expected = Vec::new();
        for pos in start..start + t {
            let x: Vec<f32> = (0..nh * d + d).map(|_| lcg(&mut seed)).collect();
            let (c0, s0) = angles(pos);
            let (c1, s1) = angles((pos + 1).saturating_sub(r));
            let cs: Vec<f32> = [c0.clone(), s0.clone(), c1.clone(), s1.clone()].concat();
            inputs.extend_from_slice(&x);
            let i = (pos - start) * 2 * half;
            for (table, pair) in cs.chunks_exact(2 * half).enumerate() {
                let off = table * t * 2 * half + i;
                ropes[off..off + 2 * half].copy_from_slice(pair);
            }
            let mut hidden = [0f32; 1];
            let mut got = vec![0f32; sel_n];
            let ok = plan.step(
                &mut slot,
                Step {
                    pos,
                    t: 1,
                    rope_cs: &cs,
                    x: &x,
                    x2: &[],
                    kv: &mut [&mut cache],
                    states: &mut [],
                    hidden: &mut hidden,
                    logits: None,
                    params: None,
                    capture: Some(&mut got),
                    scratch: false,
                    states_kept: false,
                },
            );
            assert!(ok);
            assert_eq!(cache.len, pos + 1);
            assert_eq!(cache.k_at(pos, 0), &x[nh * d..]);
            if (pos + 1) % r == 0 {
                let mut m = vec![0f32; d];
                for p in pos + 1 - r..=pos {
                    add_inplace(&mut m, cache.k_at(p, 0));
                }
                scale_inplace(&mut m, 1.0 / r as f32);
                let mut kn = vec![0f32; d];
                rmsnorm_f32w(&m, &kw, eps, &mut kn);
                apply_rope(&mut kn[..2 * half], &c1, &s1);
                for (a, b) in cache.v_at(pos, 0).iter().zip(&kn) {
                    assert!((a - b).abs() <= 1e-6 * b.abs().max(1.0), "pooled key {a} vs {b}");
                }
            } else {
                assert!(cache.v_at(pos, 0).iter().all(|&v| v == 0.0));
            }
            let qn = qsa_query(&qw, &x[..nh * d], eps, &c0, &s0);
            let nb = (pos + 1) / r;
            let sc: Vec<f32> = (0..nb)
                .map(|b| qsa_score(&qn, cache.v_at(b * r + r - 1, 0), d, 1.0 / (d as f32).sqrt()))
                .collect();
            let want = qsa_pick(r, top, &sc, pos).unwrap();
            let have: Vec<u32> = got[..want.len()].iter().map(|v| v.to_bits()).collect();
            assert_eq!(have, want, "selection at {pos}");
            // The boundary inside a tie: a block left out scores as the last one kept.
            let kept: std::collections::HashSet<u32> = want.iter().map(|p| p / r as u32).filter(|&b| (b as usize) < nb).collect();
            let low = kept.iter().map(|&b| sc[b as usize]).fold(f32::INFINITY, f32::min);
            expected.push(want);
            ties += (0..nb).filter(|b| !kept.contains(&(*b as u32)) && sc[*b] == low).count();
        }
        assert!(ties > 0, "no tie at the budget boundary");
        // In one pass the queries share a grid, with different numbers
        // of visible blocks and different tails. The query stride also
        // includes the key, and the selection stride includes padding.
        let batch = be.decode_plan_multi(&g, t).expect("multi-row QSA plan");
        let mut got = vec![0f32; t * sel_n];
        assert!(batch.step(
            &mut Slot::default(),
            Step {
                pos: start,
                t,
                rope_cs: &ropes,
                x: &inputs,
                x2: &[],
                kv: &mut [&mut batched_cache],
                states: &mut [],
                hidden: &mut vec![0.; t],
                logits: None,
                params: None,
                capture: Some(&mut got),
                scratch: false,
                states_kept: false,
            },
        ));
        for (i, want) in expected.iter().enumerate() {
            let row = &got[i * sel_n..i * sel_n + want.len()];
            assert!(row.iter().map(|v| v.to_bits()).eq(want.iter().copied()), "batch row {i}");
        }
    }
}

#[cfg(test)]
mod qsa_tests {
    use super::*;

    #[test]
    fn strided_scores_and_partial_blocks() {
        let mut seed = 927u64;
        let mut values = |n: usize| -> Vec<_> {
            (0..n)
                .map(|_| {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    (seed >> 40) as f32 / 8_388_608.0 - 1.0
                })
                .collect()
        };
        for (d, heads, ratio) in [(128, 4, 4), (128, 4, 1), (32, 3, 2)] {
            let mut cache = IdxCache::new(d);
            let n = 67 * ratio;
            cache.kv.push(&values(n * d), &values(n * d), n);
            let qn = values(heads * d);
            let scale = 1.0 / (d as f32).sqrt();
            for start in [0, 1, 2, 3, 4, 64, 66] {
                let mut got = vec![0.0; 67 - start];
                qsa_scores(&qn, &cache, ratio, start, &mut got, scale);
                for (b, s) in got.iter().enumerate() {
                    let key = cache.pooled(start + b, ratio);
                    let want = qsa_score(&qn, key, d, scale);
                    assert_eq!(s.to_bits(), want.to_bits());
                }
            }
        }
        // Blocks 1 and 3 win a tie against block 4. The unfinished
        // block at positions 20 and 21 is always included.
        let scores = [0.0, 1.0, 0.0, 1.0, 1.0];
        assert_eq!(qsa_pick(4, 2, &scores, 21).unwrap(), [4, 5, 6, 7, 12, 13, 14, 15, 20, 21]);
        assert_eq!(qsa_pick(4, 5, &scores, 21), None);
    }

    #[test]
    fn sparse_attention_group_matches_individual_heads() {
        let mut seed = 23u64;
        let mut values = |n: usize| -> Vec<_> {
            (0..n)
                .map(|_| {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                    (seed >> 40) as f32 / 8_388_608.0 - 1.0
                })
                .collect()
        };
        for (heads, hd, n) in [(16, 256, 2048), (8, 128, 257), (5, 33, 66), (4, 64, 67)] {
            let len = 2 * n + 1;
            let mut cache = LayerCache::new(2, hd);
            cache.push(&values(len * 2 * hd), &values(len * 2 * hd), len);
            let pos: Vec<_> = (0..n).map(|j| ((j * 37 + 3) % len) as u32).collect();
            let q = values(heads * hd);
            let mut got = vec![f32::NAN; q.len()];
            for kvh in [1, 0] {
                attention_group(&q, &cache, kvh, &pos, &mut got);
                for (qr, actual) in q.chunks_exact(hd).zip(got.chunks_exact(hd)) {
                    let mut scores: Vec<_> = pos.iter().map(|&p| dot(qr, cache.k_at(p as usize, kvh))).collect();
                    softmax_inplace(&mut scores);
                    let mut want = vec![0.0; hd];
                    for (&s, &p) in scores.iter().zip(&pos) {
                        axpy(&mut want, s, cache.v_at(p as usize, kvh));
                    }
                    assert!(actual.iter().zip(&want).all(|(x, y)| x.to_bits() == y.to_bits()));
                }
            }
        }
    }

    #[test]
    fn sparse_prompt_uses_each_kv_heads_own_list() {
        let (nh, hd, nkv) = (8, 16, 2);
        let t = pool::threads().max(4);
        let mut cache = LayerCache::new(nkv, hd);
        let data: Vec<_> = (0..96 * nkv * hd).map(|j| (j % 101) as f32 / 101.0).collect();
        cache.push(&data, &data, 96);
        let q: Vec<_> = (0..t * nh * hd).map(|j| (j % 113) as f32 / 113.0).collect();
        let pos: Vec<_> = (0..96).collect();
        // Lists of different lengths on either side of the grouping threshold.
        let lists: Vec<_> = (0..t * nkv).map(|i| &pos[i % 11..(63 + 2 * (i % 13))]).collect();
        let mut got = vec![f32::NAN; q.len()];
        attention_lists(&q, &cache, nh, t, &lists, &mut got);
        for (i, (qr, actual)) in q.chunks_exact(hd).zip(got.chunks_exact(hd)).enumerate() {
            let u = i / (nh / nkv);
            let mut scores: Vec<_> = lists[u].iter().map(|&p| dot(qr, cache.k_at(p as usize, u % nkv))).collect();
            softmax_inplace(&mut scores);
            let mut want = vec![0.0; hd];
            for (&s, &p) in scores.iter().zip(lists[u]) {
                axpy(&mut want, s, cache.v_at(p as usize, u % nkv));
            }
            assert_eq!(actual, want);
        }
    }

    #[test]
    fn attention_with_a_dense_prefix_or_only_selected_keys() {
        let mut cache = LayerCache::new(1, 8);
        let data: Vec<_> = (0..80).map(|i| (i % 7) as f32 * 0.2).collect();
        cache.push(&data, &data, 10);
        let q = &data[..24];
        for prefix in 0..=3 {
            let mut sel = vec![Some(vec![1, 3]), Some(vec![0, 6]), Some(vec![4, 9])];
            sel[..prefix].fill(None);
            let mut got = [0.0; 24];
            attention_sel(q, &cache, 1, 3, 7, &sel, &mut got);
            let all: Vec<_> = (0..10u32).collect();
            let lists: Vec<_> = sel.iter().enumerate().map(|(i, s)| s.as_deref().unwrap_or(&all[..8 + i])).collect();
            let mut want = [0.0; 24];
            attention_lists(q, &cache, 1, 3, &lists, &mut want);
            assert_eq!(got, want);
        }
    }
}
