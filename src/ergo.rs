//! Amazon Ergo (`ergo`, `ErgoForCausalLM`: Amazon-FMR/Ergo, 64 layers of 8192, 1.1T parameters of
//! which about 55B run per token), as transformers' `modeling_ergo.py` (merged 2026-12-01) and
//! the vLLM and SGLang model code of their Ergo pull requests, which agree:
//!
//! ```text
//! layer:  x = g(s_a) * post_attention_norm(attn(attention_norm(x))) + r(s_a) * x
//!         x = g(s_f) * post_ffn_norm(ffn(ffn_norm(x)))              + r(s_f) * x
//!         g(s) = sigmoid(s),  r(s) = sqrt(1 - sigmoid(s)^2)        // per hidden dimension
//! attn:   [q | k | v] = wqkv(n);  q, k RMS-normed per head;  softmax(q.k / sqrt(d));  wo
//! ffn:    layer 0: down(relu(up(n))^2)
//!         others:  sum_k w_k * norm_e(down_e(relu(up_e(n))^2)) + norm_s(down_s(relu(up_s(n))^2))
//! ```
//!
//! - Every `global_attention_every_n_layers`-th layer (the 4th, 8th, ...) attends to the whole
//!   context and has no position information at all; the others attend to the last
//!   `local_attention_window` tokens (the query's own included) with rotary positions on adjacent
//!   pairs, angles in float64. A `global_attention_scale` multiplies the logits of the global
//!   layers (null in the release).
//! - Every norm is `x * rsqrt(mean(x^2) + eps) * weight`, eps 1e-12. The residual stream is
//!   float32, and each branch is normed on its way in and on its way out.
//! - The router is a matrix without bias: the `num_experts_per_tok` experts with the largest
//!   `sigmoid(logit) + router_bias` are taken, weighted by their sigmoid scores renormalized over
//!   the chosen ones times `moe_routed_scaling_factor`. Each routed expert's output goes through
//!   an RMS norm with that expert's own scale *before* the weighted sum, which is why the routed
//!   experts do not run on `crate::moe::Experts` (it sums raw outputs). Experts have no gate:
//!   one up projection, a squared ReLU, one down projection.
//!
//! Checkpoints are in the layout Amazon's training framework exports (`tok_embeddings`, `output`,
//! `layers.N.attention.wqkv`, `layers.N.feed_forward.up_proj`, ...): float32 embeddings and norms,
//! bf16 matrices, and the routed experts as MXFP4: `up_proj` / `down_proj` are `[experts, out,
//! in / 2]` bytes of two E2M1 codes (element `2j` in the low nibble of byte `j`), `*_scale` are
//! `[experts, out, in / 32]` E8M0 exponent bytes, one per 32 elements along the input. The shared
//! expert and the router are stored `[in, out]`. The routed experts are 575 of the release's 626
//! GB, so nothing of them is copied or repacked: `mxfp4_linear` decodes the rows of the experts
//! a token is routed to straight from the mapped file, and the `[in, out]` matrices run as they
//! are stored (`in_out_linear`). A checkpoint whose experts are bf16 (`[experts, in, out]`, the
//! layout of Amazon-FMR/Ergo-bf16) loads too; the MXFP8 one does not.
//!
//! The reference rounds what enters a matrix to bf16 and its experts' activations to MXFP8;
//! here everything between the weights is float32.

#[cfg(target_arch = "x86_64")]
#[path = "mxfp4_x86.rs"]
pub(crate) mod mxfp4_x86;

use crate::ggml::e8m0_half;
use crate::ggml::tables::KVALUES_MXFP4;
use crate::kernels::*;
use crate::model::{LayerCache, Lin, Quant, attention, linear, load_lin};
use crate::moe::{route_sigmoid, router_logits};
use crate::pool;
use crate::safetensors::ModelFiles;
use anyhow::{Context, Result, bail};
use serde::Deserialize;
use std::path::Path;

fn d_eps() -> f64 {
    1e-12
}
fn d_theta() -> f64 {
    1e6
}
fn d_window() -> usize {
    512
}
fn d_every() -> usize {
    4
}
fn d_one() -> usize {
    1
}
fn d_scaling() -> f64 {
    8f64.sqrt()
}
fn d_true() -> bool {
    true
}
fn d_routing() -> String {
    "sigmoid_topk".into()
}

/// `config.json` of an Ergo checkpoint (the keys of the release).
#[derive(Debug, Clone, Deserialize)]
#[non_exhaustive]
pub struct ErgoConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    /// (transformers derives it from the hidden size; the release states 128, the same.)
    #[serde(default)]
    pub head_dim: Option<usize>,
    #[serde(default = "d_window", alias = "sliding_window")]
    pub local_attention_window: usize,
    #[serde(default = "d_every")]
    pub global_attention_every_n_layers: usize,
    #[serde(default)]
    pub global_attention_scale: Option<f64>,
    #[serde(default = "d_one")]
    pub num_dense_blocks: usize,
    pub first_dense_intermediate_size: usize,
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub moe_intermediate_size: usize,
    pub shared_intermediate_size: usize,
    #[serde(default = "d_scaling")]
    pub moe_routed_scaling_factor: f64,
    #[serde(default = "d_routing")]
    pub moe_routing_method: String,
    #[serde(default = "d_true")]
    pub moe_expert_output_rms_norm: bool,
    #[serde(default)]
    pub moe_latent_size: usize,
    #[serde(default = "d_eps")]
    pub rms_norm_eps: f64,
    #[serde(default = "d_theta")]
    pub rope_theta: f64,
    #[serde(default)]
    pub max_position_embeddings: usize,
    #[serde(default)]
    pub tie_word_embeddings: bool,
}

impl ErgoConfig {
    pub fn load(dir: &Path) -> Result<Self> {
        Self::from_json(serde_json::from_slice(&crate::fsx::read(&dir.join("config.json"))?).context("config.json")?)
    }

    pub fn from_json(raw: serde_json::Value) -> Result<Self> {
        let c: Self = serde_json::from_value(raw).context("an Ergo config.json")?;
        if c.moe_routing_method != "sigmoid_topk" {
            bail!(
                "Ergo: moe_routing_method {:?} is not implemented (sigmoid_topk is)",
                c.moe_routing_method
            );
        }
        if !c.moe_expert_output_rms_norm || c.moe_latent_size != 0 {
            bail!("Ergo: only experts with an output RMS norm and no latent space are implemented");
        }
        if c.tie_word_embeddings {
            bail!("Ergo: tied embeddings are not implemented");
        }
        if c.num_experts_per_tok == 0 || c.num_experts_per_tok > c.num_experts || c.global_attention_every_n_layers == 0 {
            bail!("Ergo: {} of {} experts per token", c.num_experts_per_tok, c.num_experts);
        }
        if !c.hd().is_multiple_of(2) || !c.num_attention_heads.is_multiple_of(c.num_key_value_heads.max(1)) {
            bail!(
                "Ergo: {} heads of {} over {} key-value heads",
                c.num_attention_heads,
                c.hd(),
                c.num_key_value_heads
            );
        }
        Ok(c)
    }

    /// The width of a head.
    pub fn hd(&self) -> usize {
        self.head_dim.unwrap_or(self.hidden_size / self.num_attention_heads.max(1))
    }
    /// Whether layer `l` attends to a window (with rotary positions) rather than to everything.
    pub fn is_local(&self, l: usize) -> bool {
        !(l + 1).is_multiple_of(self.global_attention_every_n_layers)
    }
    /// Whether layer `l` has experts rather than a dense MLP.
    pub fn is_moe(&self, l: usize) -> bool {
        l >= self.num_dense_blocks
    }
}

/// E2M1 code pairs: the two values of a packed byte (low nibble first), doubled as ggml's table
/// has them ([`e8m0_half`] halves the scale).
fn pair_table() -> &'static [[f32; 2]; 256] {
    static T: std::sync::OnceLock<[[f32; 2]; 256]> = std::sync::OnceLock::new();
    T.get_or_init(|| std::array::from_fn(|b| [KVALUES_MXFP4[b & 15] as f32, KVALUES_MXFP4[b >> 4] as f32]))
}

/// One MXFP4 row (`packed`: two codes a byte; `scales`: an E8M0 byte per 32 values) as float32:
/// exactly the values the format stores.
#[inline]
pub(crate) fn mxfp4_row(packed: &[u8], scales: &[u8], out: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if simd::avx2() {
        // SAFETY: AVX2 checked above, the kernel visits complete blocks only.
        return unsafe { mxfp4_x86::row(packed, scales, out) };
    }
    #[cfg(target_arch = "aarch64")]
    if packed.len() == scales.len() * 16 && out.len() == scales.len() * 32 {
        use std::arch::aarch64::*;
        // The same values (a small integer times a power of two is exact), 32 at a time.
        // SAFETY: NEON is part of aarch64; the lengths were checked above.
        unsafe {
            let tab = vld1q_s8(KVALUES_MXFP4.as_ptr());
            let mask = vdupq_n_u8(15);
            for (b, &s) in scales.iter().enumerate() {
                let d = vdupq_n_f32(e8m0_half(s));
                let c = vld1q_u8(packed.as_ptr().add(16 * b));
                let (lo, hi) = (vqtbl1q_s8(tab, vandq_u8(c, mask)), vqtbl1q_s8(tab, vshrq_n_u8::<4>(c)));
                let o = out.as_mut_ptr().add(32 * b);
                for (h, v) in [vzip1q_s8(lo, hi), vzip2q_s8(lo, hi)].into_iter().enumerate() {
                    let (w0, w1) = (vmovl_s8(vget_low_s8(v)), vmovl_high_s8(v));
                    let o = o.add(16 * h);
                    vst1q_f32(o, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(w0))), d));
                    vst1q_f32(o.add(4), vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(w0)), d));
                    vst1q_f32(o.add(8), vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(w1))), d));
                    vst1q_f32(o.add(12), vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(w1)), d));
                }
            }
        }
        return;
    }
    let t = pair_table();
    let (ob, pb) = (out.as_chunks_mut::<32>().0, packed.as_chunks::<16>().0);
    for ((o, p), &s) in ob.iter_mut().zip(pb).zip(scales) {
        let d = e8m0_half(s);
        for (o2, &b) in o.as_chunks_mut::<2>().0.iter_mut().zip(p) {
            let v = t[b as usize];
            o2[0] = v[0] * d;
            o2[1] = v[1] * d;
        }
    }
}

#[derive(Clone, Copy)]
struct OutPtr(*mut f32);
// SAFETY: tasks write disjoint elements.
unsafe impl Send for OutPtr {}
unsafe impl Sync for OutPtr {}
impl OutPtr {
    #[inline(always)]
    fn get(self) -> *mut f32 {
        self.0
    }
}

/// `y[t, n_out] = x[t, n_in] W^T` for an MXFP4 matrix read in place (`packed`: `[n_out, n_in /
/// 2]`, `scales`: `[n_out, n_in / 32]`): each row is decoded once and multiplied with every
/// token's input, so a token's result does not depend on the other tokens
/// of the pass. Only the pages of this matrix are touched (a routed expert of a mapped file).
pub(crate) fn mxfp4_linear(packed: &[u8], scales: &[u8], n_out: usize, n_in: usize, x: &[f32], t: usize, y: &mut [f32]) {
    assert!(n_in.is_multiple_of(32) && packed.len() == n_out * n_in / 2 && scales.len() == n_out * n_in / 32);
    assert!(x.len() == t * n_in && y.len() == t * n_out);
    let tasks = (pool::threads() * 4).min(n_out).max(1);
    let per = n_out.div_ceil(tasks);
    let yp = OutPtr(y.as_mut_ptr());
    pool::run(tasks, &|i| {
        let (r0, r1) = ((i * per).min(n_out), ((i + 1) * per).min(n_out));
        #[cfg(target_arch = "x86_64")]
        if mxfp4_x86::rows(
            &packed[r0 * n_in / 2..r1 * n_in / 2],
            &scales[r0 * n_in / 32..r1 * n_in / 32],
            n_in,
            x,
            |r, ti, v| {
                // SAFETY: element (ti, r0 + r) belongs to this task alone.
                unsafe { *yp.get().add(ti * n_out + r0 + r) = v };
            },
        ) {
            return;
        }
        let mut row = vec![0f32; n_in];
        for r in r0..r1 {
            mxfp4_row(
                &packed[r * n_in / 2..(r + 1) * n_in / 2],
                &scales[r * n_in / 32..(r + 1) * n_in / 32],
                &mut row,
            );
            for ti in 0..t {
                // SAFETY: element (ti, r) belongs to this task alone.
                unsafe { *yp.get().add(ti * n_out + r) = dot(&row, &x[ti * n_in..(ti + 1) * n_in]) };
            }
        }
    });
}

/// `y[t, n_out] = x[t, n_in] W` for a bf16 matrix stored `[n_in, n_out]` (the shared expert and
/// the bf16 expert stacks), read in place: a task per slice of output columns adds the input
/// rows in order (`y += x_j W[j]`, rows whose input is zero for every token skipped: about half
/// after a squared ReLU), so each sum has one order whatever the threads or the tokens.
pub(crate) fn in_out_linear(w: &[u16], n_in: usize, n_out: usize, x: &[f32], t: usize, y: &mut [f32]) {
    assert!(w.len() == n_in * n_out && x.len() == t * n_in && y.len() == t * n_out);
    y.fill(0.0);
    let live: Vec<usize> = (0..n_in).filter(|&j| (0..t).any(|ti| x[ti * n_in + j] != 0.0)).collect();
    let tasks = pool::threads().min(n_out / 64).max(1);
    let per = n_out.div_ceil(tasks);
    let yp = OutPtr(y.as_mut_ptr());
    pool::run(tasks, &|i| {
        let (c0, c1) = ((i * per).min(n_out), ((i + 1) * per).min(n_out));
        let mut col = vec![0f32; c1 - c0];
        for &j in &live {
            bf16_to_f32_slice(&w[j * n_out + c0..j * n_out + c1], &mut col);
            for ti in 0..t {
                let a = x[ti * n_in + j];
                if a == 0.0 {
                    continue;
                }
                // SAFETY: columns c0..c1 of every row belong to this task alone.
                let o = unsafe { std::slice::from_raw_parts_mut(yp.get().add(ti * n_out + c0), c1 - c0) };
                for (o, &c) in o.iter_mut().zip(&col) {
                    *o += a * c;
                }
            }
        }
    });
}

fn relu2(a: &mut [f32]) {
    for v in a.iter_mut() {
        let r = v.max(0.0);
        *v = r * r;
    }
}

/// The routed experts of a layer as stored.
enum Stacks<'a> {
    /// `up`: `[E, mi, h / 2]`, `up_s`: `[E, mi, h / 32]`, `down`: `[E, h, mi / 2]`, `down_s`:
    /// `[E, h, mi / 32]`.
    Mxfp4 {
        up: &'a [u8],
        up_s: &'a [u8],
        down: &'a [u8],
        down_s: &'a [u8],
    },
    /// `up`: `[E, h, mi]`, `down`: `[E, mi, h]` (inputs first).
    Bf16 { up: &'a [u16], down: &'a [u16] },
}

struct Moe<'a> {
    /// `[E, h]`.
    router: Vec<f32>,
    bias: Vec<f32>,
    stacks: Stacks<'a>,
    /// `expert_output_norm.scale`: `[E, h]` float32 bytes, read a row at a time.
    expert_scale: &'a [u8],
    /// `[h, si]` and `[si, h]` (inputs first).
    shared_up: &'a [u16],
    shared_down: &'a [u16],
    shared_scale: Vec<f32>,
}

// (One per layer, built once.)
#[allow(clippy::large_enum_variant)]
enum Ffn<'a> {
    Dense { up: Lin<'a>, down: Lin<'a> },
    Moe(Moe<'a>),
}

/// The learned mix of a branch into the stream: `branch * y + resid * x`.
struct Gate {
    branch: Vec<f32>,
    resid: Vec<f32>,
}

impl Gate {
    fn new(scale: &[f32]) -> Self {
        let branch: Vec<f32> = scale.iter().map(|&s| (1.0 / (1.0 + (-s as f64).exp())) as f32).collect();
        // sqrt(1 + sigmoid(s)) exp(-softplus(s) / 2), which is sqrt(1 - sigmoid(s)^2) without its
        // cancellation.
        let resid = scale
            .iter()
            .map(|&s| {
                let s = s as f64;
                let g = 1.0 / (1.0 + (-s).exp());
                let softplus = if s > 30.0 { s } else { s.exp().ln_1p() };
                ((1.0 + g).sqrt() * (-0.5 * softplus).exp()) as f32
            })
            .collect();
        Self { branch, resid }
    }
    fn mix(&self, y: &[f32], x: &mut [f32]) {
        let h = self.branch.len();
        for (xr, yr) in x.chunks_mut(h).zip(y.chunks(h)) {
            for (((x, &y), &b), &r) in xr.iter_mut().zip(yr).zip(&self.branch).zip(&self.resid) {
                *x = b * y + r * *x;
            }
        }
    }
}

struct Layer<'a> {
    attn_norm: Vec<f32>,
    wqkv: Lin<'a>,
    wo: Lin<'a>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    post_attn_norm: Vec<f32>,
    attn_gate: Gate,
    ffn_norm: Vec<f32>,
    ffn: Ffn<'a>,
    post_ffn_norm: Vec<f32>,
    ffn_gate: Gate,
}

/// The embedding table, read a row at a time.
enum Embed<'a> {
    F32(&'a [u8]),
    Bf16(&'a [u16]),
}

pub struct ErgoSession {
    caches: Vec<LayerCache>,
    pub pos: usize,
}

impl crate::snapshot::SessionState for ErgoSession {
    fn write_state<W: std::io::Write>(&self, w: &mut crate::snapshot::SnapWriter<W>) -> Result<()> {
        crate::snapshot::write_kv_layers(w, "ergo", self.pos, &self.caches)
    }

    fn read_state(&mut self, r: &mut crate::snapshot::SnapReader) -> Result<()> {
        self.pos = crate::snapshot::read_kv_layers(r, "ergo", &mut self.caches)?;
        Ok(())
    }
}

pub struct ErgoModel<'a> {
    pub cfg: ErgoConfig,
    embed: Embed<'a>,
    layers: Vec<Layer<'a>>,
    norm: Vec<f32>,
    head: Lin<'a>,
    /// The precision of the matrices outside the experts.
    pub quant: Quant,
    /// Whether the routed experts are MXFP4 (bf16 otherwise).
    pub mxfp4: bool,
    inv_freq: Vec<f64>,
}

/// Shape-checked reads of the tensors of a checkpoint.
struct Loader<'a> {
    files: &'a ModelFiles,
    quant: Quant,
}

impl<'a> Loader<'a> {
    fn check(&self, name: &str, dtype: &str, shape: &[usize]) -> Result<()> {
        let info = self.files.info(name).with_context(|| format!("missing tensor {name}"))?;
        if info.dtype != dtype || info.shape != shape {
            bail!("tensor {name} is {} {:?}, expected {dtype} {shape:?}", info.dtype, info.shape);
        }
        Ok(())
    }
    /// A float32 vector (norm weights, gates, biases).
    fn vec(&self, name: &str, n: usize) -> Result<Vec<f32>> {
        let v = self.files.f32(name)?;
        if v.len() != n {
            bail!("tensor {name} has {} values, expected {n}", v.len());
        }
        self.files.note_use(name, false, false);
        Ok(v)
    }
    fn lin(&self, name: &str, n_out: usize, n_in: usize) -> Result<Lin<'a>> {
        load_lin(self.files, name, n_out, n_in, self.quant)
    }
    fn raw(&self, name: &str, dtype: &str, shape: &[usize]) -> Result<&'a [u8]> {
        self.check(name, dtype, shape)?;
        self.files.note_use(name, true, false);
        self.files.bytes(name)
    }
    fn bf16(&self, name: &str, shape: &[usize]) -> Result<&'a [u16]> {
        self.check(name, "BF16", shape)?;
        self.files.note_use(name, true, false);
        self.files.bf16(name)
    }
}

impl<'a> ErgoModel<'a> {
    pub fn load(cfg: ErgoConfig, files: &'a ModelFiles, quant: Quant) -> Result<Self> {
        let c = &cfg;
        let (h, v, hd) = (c.hidden_size, c.vocab_size, c.hd());
        let (nh, nkv) = (c.num_attention_heads, c.num_key_value_heads);
        let (ne, mi, si) = (c.num_experts, c.moe_intermediate_size, c.shared_intermediate_size);
        let ld = Loader { files, quant };
        let en = "tok_embeddings.weight";
        let embed = match files
            .info(en)
            .with_context(|| format!("missing tensor {en} (not an Ergo checkpoint in Amazon's layout)"))?
        {
            i if i.dtype == "F32" => Embed::F32(ld.raw(en, "F32", &[v, h])?),
            _ => Embed::Bf16(ld.bf16(en, &[v, h])?),
        };
        files.note_use(en, false, true);
        let mut mxfp4 = false;
        let mut layers = Vec::with_capacity(c.num_hidden_layers);
        for l in 0..c.num_hidden_layers {
            let p = format!("layers.{l}.");
            let f = format!("{p}feed_forward.");
            let ffn = if c.is_moe(l) {
                let (un, dn) = (format!("{f}up_proj"), format!("{f}down_proj"));
                let stacks = if files.has(&format!("{un}_scale")) {
                    if !h.is_multiple_of(32) || !mi.is_multiple_of(32) {
                        bail!("Ergo: MXFP4 experts of {h} x {mi} are not whole blocks of 32");
                    }
                    mxfp4 = true;
                    Stacks::Mxfp4 {
                        up: ld
                            .raw(&un, "U8", &[ne, mi, h / 2])
                            .context("the routed experts are not MXFP4 (the MXFP8 release, Amazon-FMR/Ergo-mxfp8, is not implemented)")?,
                        up_s: ld.raw(&format!("{un}_scale"), "U8", &[ne, mi, h / 32])?,
                        down: ld.raw(&dn, "U8", &[ne, h, mi / 2])?,
                        down_s: ld.raw(&format!("{dn}_scale"), "U8", &[ne, h, mi / 32])?,
                    }
                } else {
                    Stacks::Bf16 {
                        up: ld.bf16(&un, &[ne, h, mi])?,
                        down: ld.bf16(&dn, &[ne, mi, h])?,
                    }
                };
                // `[h, E]` in the checkpoint.
                let gn = format!("{f}gate_kernel");
                let gk = files.f32(&gn)?;
                if files.info(&gn).is_none_or(|i| i.shape != [h, ne]) {
                    bail!("tensor {gn} is not [{h}, {ne}]");
                }
                files.note_use(&gn, true, false);
                let mut router = vec![0f32; ne * h];
                for (j, row) in gk.chunks(ne).enumerate() {
                    for (e, &g) in row.iter().enumerate() {
                        router[e * h + j] = g;
                    }
                }
                Ffn::Moe(Moe {
                    router,
                    bias: ld.vec(&format!("{f}router_bias"), ne)?,
                    stacks,
                    expert_scale: ld.raw(&format!("{f}expert_output_norm.scale"), "F32", &[ne, h])?,
                    shared_up: ld.bf16(&format!("{f}shared_up_proj"), &[h, si])?,
                    shared_down: ld.bf16(&format!("{f}shared_down_proj"), &[si, h])?,
                    shared_scale: ld.vec(&format!("{f}shared_expert_output_norm.scale"), h)?,
                })
            } else {
                let fd = c.first_dense_intermediate_size;
                Ffn::Dense {
                    up: ld.lin(&format!("{f}up.weight"), fd, h)?,
                    down: ld.lin(&format!("{f}down.weight"), h, fd)?,
                }
            };
            layers.push(Layer {
                attn_norm: ld.vec(&format!("{p}attention_norm.weight"), h)?,
                wqkv: ld.lin(&format!("{p}attention.wqkv.weight"), (nh + 2 * nkv) * hd, h)?,
                wo: ld.lin(&format!("{p}attention.wo.weight"), h, nh * hd)?,
                q_norm: ld.vec(&format!("{p}attention.q_norm.weight"), hd)?,
                k_norm: ld.vec(&format!("{p}attention.k_norm.weight"), hd)?,
                post_attn_norm: ld.vec(&format!("{p}post_attention_norm.weight"), h)?,
                attn_gate: Gate::new(&ld.vec(&format!("{p}post_attention_residual.scale"), h)?),
                ffn_norm: ld.vec(&format!("{p}ffn_norm.weight"), h)?,
                ffn,
                post_ffn_norm: ld.vec(&format!("{p}post_ffn_norm.weight"), h)?,
                ffn_gate: Gate::new(&ld.vec(&format!("{p}post_ffn_residual.scale"), h)?),
            });
        }
        // As the reference: the frequencies in float32, the angles in float64.
        let inv_freq = (0..hd / 2)
            .map(|i| (1.0f32 / (c.rope_theta as f32).powf((2 * i) as f32 / hd as f32)) as f64)
            .collect();
        Ok(Self {
            norm: ld.vec("norm.weight", h)?,
            head: ld.lin("output.weight", v, h)?,
            embed,
            layers,
            quant,
            mxfp4,
            inv_freq,
            cfg,
        })
    }

    pub fn new_session(&self) -> ErgoSession {
        let c = &self.cfg;
        ErgoSession {
            caches: (0..c.num_hidden_layers)
                .map(|_| LayerCache::new(c.num_key_value_heads, c.hd()))
                .collect(),
            pos: 0,
        }
    }

    /// Drops the positions at or beyond `len`.
    pub fn truncate(&self, sess: &mut ErgoSession, len: usize) {
        if len < sess.pos {
            sess.caches.iter_mut().for_each(|c| c.truncate(len));
            sess.pos = len;
        }
    }

    /// Weight bytes a token reads, as stored: (outside the routed experts, the routed experts it
    /// is sent to). The first is what has to stay in memory for decoding not to wait on storage
    /// at every token; the second is read from wherever the experts are.
    pub fn bytes_per_token(&self) -> (u64, u64) {
        let c = &self.cfg;
        let (h, mi) = (c.hidden_size as u64, c.moe_intermediate_size as u64);
        let (mut dense, mut routed) = (self.head.bytes() as u64, 0u64);
        for l in &self.layers {
            dense += (l.wqkv.bytes() + l.wo.bytes()) as u64;
            match &l.ffn {
                Ffn::Dense { up, down } => dense += (up.bytes() + down.bytes()) as u64,
                Ffn::Moe(m) => {
                    dense += 2 * (m.shared_up.len() + m.shared_down.len()) as u64;
                    let per = match m.stacks {
                        Stacks::Mxfp4 { .. } => 2 * h * mi * 17 / 32,
                        Stacks::Bf16 { .. } => 2 * h * mi * 2,
                    };
                    routed += c.num_experts_per_tok as u64 * per;
                }
            }
        }
        (dense, routed)
    }

    fn embed_row(&self, token: usize, out: &mut [f32]) {
        let h = self.cfg.hidden_size;
        match self.embed {
            Embed::F32(b) => {
                for (o, c) in out.iter_mut().zip(b[token * h * 4..(token + 1) * h * 4].as_chunks::<4>().0) {
                    *o = f32::from_le_bytes(*c);
                }
            }
            Embed::Bf16(w) => bf16_to_f32_slice(&w[token * h..(token + 1) * h], out),
        }
    }

    pub fn logits(&self, hidden: &[f32], t: usize) -> Vec<f32> {
        let (h, v) = (self.cfg.hidden_size, self.cfg.vocab_size);
        let mut out = vec![0f32; t * v];
        crate::gpu::on_cpu(|| linear(&self.head, v, h, &hidden[hidden.len() - t * h..], t, &mut out));
        out
    }

    /// Runs `tokens` and returns the logits after the last one.
    pub fn forward(&self, sess: &mut ErgoSession, tokens: &[u32]) -> Vec<f32> {
        let h = self.cfg.hidden_size;
        let hs = self.forward_capture(sess, tokens, &[], &[], &mut Vec::new());
        self.logits(&hs[hs.len() - h..], 1)
    }

    /// The final-normed hidden states `[tokens, hidden]` of `tokens` (the embeddings of the
    /// positions in `mm` replaced). Also writes to `feats` (`[t, layers.len() * hidden]`) the
    /// stream entering each of `layers`, `num_hidden_layers` standing for the last layer's output.
    ///
    /// On the CPU whatever device is active: a device would be handed the 42 GB of matrices
    /// outside the experts, in memory the mapped experts need as page cache.
    pub fn forward_capture(
        &self,
        sess: &mut ErgoSession,
        tokens: &[u32],
        mm: &[(usize, &[f32])],
        layers: &[usize],
        feats: &mut Vec<f32>,
    ) -> Vec<f32> {
        crate::gpu::on_cpu(|| self.pass(sess, tokens, mm, layers, feats))
    }

    fn pass(&self, sess: &mut ErgoSession, tokens: &[u32], mm: &[(usize, &[f32])], layers: &[usize], feats: &mut Vec<f32>) -> Vec<f32> {
        let t = tokens.len();
        assert!(t > 0);
        let c = &self.cfg;
        let (h, hd) = (c.hidden_size, c.hd());
        let (nh, nkv) = (c.num_attention_heads, c.num_key_value_heads);
        let (qw, kw) = (nh * hd, nkv * hd);
        let eps = c.rms_norm_eps as f32;
        let start = sess.pos;
        let mut x = vec![0f32; t * h];
        for_chunks(&mut x, h, t > 1, |ti, row| self.embed_row(tokens[ti] as usize, row));
        for &(i, emb) in mm {
            x[i * h..(i + 1) * h].copy_from_slice(emb);
        }
        feats.clear();
        feats.resize(t * layers.len() * h, 0.0);
        let capture = |l: usize, x: &[f32], feats: &mut [f32]| {
            for (i, _) in layers.iter().enumerate().filter(|&(_, &want)| want == l) {
                for ti in 0..t {
                    feats[(ti * layers.len() + i) * h..][..h].copy_from_slice(&x[ti * h..(ti + 1) * h]);
                }
            }
        };
        // Rotary tables of the pass's positions: `[t, hd / 2]`.
        let half = hd / 2;
        let (mut cos, mut sin) = (vec![0f32; t * half], vec![0f32; t * half]);
        for ti in 0..t {
            for (i, &f) in self.inv_freq.iter().enumerate() {
                let a = (start + ti) as f64 * f;
                cos[ti * half + i] = a.cos() as f32;
                sin[ti * half + i] = a.sin() as f32;
            }
        }
        let mut hn = vec![0f32; t * h];
        let mut qkv = vec![0f32; t * (qw + 2 * kw)];
        let (mut q, mut k, mut v) = (vec![0f32; t * qw], vec![0f32; t * kw], vec![0f32; t * kw]);
        let mut att = vec![0f32; t * qw];
        let mut y = vec![0f32; t * h];
        for (l, (ly, cache)) in self.layers.iter().zip(&mut sess.caches).enumerate() {
            capture(l, &x, feats);
            let local = c.is_local(l);
            rmsnorm_f32w_rows(&x, h, &ly.attn_norm, eps, &mut hn);
            linear(&ly.wqkv, qw + 2 * kw, h, &hn, t, &mut qkv);
            let mut scale = (hd as f32).powf(-0.5);
            if let (false, Some(g)) = (local, c.global_attention_scale) {
                scale *= g as f32;
            }
            for ti in 0..t {
                let row = &qkv[ti * (qw + 2 * kw)..(ti + 1) * (qw + 2 * kw)];
                let (qr, kr) = (&mut q[ti * qw..(ti + 1) * qw], &mut k[ti * kw..(ti + 1) * kw]);
                qr.copy_from_slice(&row[..qw]);
                kr.copy_from_slice(&row[qw..qw + kw]);
                v[ti * kw..(ti + 1) * kw].copy_from_slice(&row[qw + kw..]);
                let (cs, sn) = (&cos[ti * half..(ti + 1) * half], &sin[ti * half..(ti + 1) * half]);
                for head in qr.chunks_mut(hd) {
                    rmsnorm_f32w_inplace(head, &ly.q_norm, eps);
                    if local {
                        apply_rope_interleaved(head, cs, sn);
                    }
                    scale_inplace(head, scale);
                }
                for head in kr.chunks_mut(hd) {
                    rmsnorm_f32w_inplace(head, &ly.k_norm, eps);
                    if local {
                        apply_rope_interleaved(head, cs, sn);
                    }
                }
            }
            cache.push(&k, &v, t);
            attention(&q, cache, nh, t, start, local.then_some(c.local_attention_window), &mut att);
            linear(&ly.wo, h, qw, &att, t, &mut y);
            rmsnorm_f32w_rows_inplace(&mut y, h, &ly.post_attn_norm, eps);
            ly.attn_gate.mix(&y, &mut x);

            rmsnorm_f32w_rows(&x, h, &ly.ffn_norm, eps, &mut hn);
            match &ly.ffn {
                Ffn::Dense { up, down } => {
                    let fd = c.first_dense_intermediate_size;
                    let mut a = vec![0f32; t * fd];
                    linear(up, fd, h, &hn, t, &mut a);
                    relu2(&mut a);
                    linear(down, h, fd, &a, t, &mut y);
                }
                Ffn::Moe(m) => self.moe(m, &hn, t, &mut y),
            }
            rmsnorm_f32w_rows_inplace(&mut y, h, &ly.post_ffn_norm, eps);
            ly.ffn_gate.mix(&y, &mut x);
        }
        capture(c.num_hidden_layers, &x, feats);
        sess.pos += t;
        rmsnorm_f32w_rows_inplace(&mut x, h, &self.norm, eps);
        x
    }

    /// A MoE layer's output for `t` rows of `x` into `y`: the shared expert, then each expert a
    /// token of the pass is routed to, over the tokens routed to it.
    fn moe(&self, m: &Moe, x: &[f32], t: usize, y: &mut [f32]) {
        let c = &self.cfg;
        let (h, ne, mi, si) = (c.hidden_size, c.num_experts, c.moe_intermediate_size, c.shared_intermediate_size);
        let eps = c.rms_norm_eps as f32;
        let mut logits = vec![0f32; t * ne];
        router_logits(&m.router, x, h, t, &mut logits);
        let scale = c.moe_routed_scaling_factor as f32;
        // Per expert: the (token, weight) pairs routed to it.
        let mut users: Vec<Vec<(usize, f32)>> = vec![Vec::new(); ne];
        for (ti, row) in logits.chunks(ne).enumerate() {
            for (e, w) in route_sigmoid(row, &m.bias, c.num_experts_per_tok, scale) {
                users[e].push((ti, w));
            }
        }
        let mut a = vec![0f32; t * si];
        in_out_linear(m.shared_up, h, si, x, t, &mut a);
        relu2(&mut a);
        in_out_linear(m.shared_down, si, h, &a, t, y);
        rmsnorm_f32w_rows_inplace(y, h, &m.shared_scale, eps);
        let mut es = vec![0f32; h];
        for (e, toks) in users.iter().enumerate().filter(|(_, u)| !u.is_empty()) {
            let n = toks.len();
            let gathered: Vec<f32>;
            let xs = if n == t {
                x
            } else {
                gathered = toks.iter().flat_map(|&(ti, _)| &x[ti * h..(ti + 1) * h]).copied().collect();
                &gathered[..]
            };
            let (mut a, mut o) = (vec![0f32; n * mi], vec![0f32; n * h]);
            match m.stacks {
                Stacks::Mxfp4 { up, up_s, down, down_s } => {
                    let (ub, usb, db, dsb) = (mi * h / 2, mi * h / 32, h * mi / 2, h * mi / 32);
                    mxfp4_linear(&up[e * ub..(e + 1) * ub], &up_s[e * usb..(e + 1) * usb], mi, h, xs, n, &mut a);
                    relu2(&mut a);
                    mxfp4_linear(&down[e * db..(e + 1) * db], &down_s[e * dsb..(e + 1) * dsb], h, mi, &a, n, &mut o);
                }
                Stacks::Bf16 { up, down } => {
                    in_out_linear(&up[e * h * mi..(e + 1) * h * mi], h, mi, xs, n, &mut a);
                    relu2(&mut a);
                    in_out_linear(&down[e * mi * h..(e + 1) * mi * h], mi, h, &a, n, &mut o);
                }
            }
            for (s, b) in es.iter_mut().zip(m.expert_scale[e * h * 4..(e + 1) * h * 4].as_chunks::<4>().0) {
                *s = f32::from_le_bytes(*b);
            }
            for (&(ti, w), orow) in toks.iter().zip(o.chunks_mut(h)) {
                rmsnorm_f32w_inplace(orow, &es, eps);
                for (y, &o) in y[ti * h..(ti + 1) * h].iter_mut().zip(orow.iter()) {
                    *y += w * o;
                }
            }
        }
    }
}

impl crate::generate::TextLm for ErgoModel<'_> {
    type Sess = ErgoSession;
    /// The session goes back to any position: the engine and the command line's own loop
    /// read its prompts in the parts between their cuts.
    fn reads_in_parts(&self, _sess: &ErgoSession) -> bool {
        true
    }
    fn new_session(&self) -> ErgoSession {
        ErgoModel::new_session(self)
    }
    fn hidden_size(&self) -> usize {
        self.cfg.hidden_size
    }
    fn n_layers(&self) -> usize {
        self.cfg.num_hidden_layers
    }
    fn session_len(&self, sess: &ErgoSession) -> usize {
        sess.pos
    }
    fn forward_hidden_mm(&self, sess: &mut ErgoSession, tokens: &[u32], mm: &[(usize, &[f32])]) -> Vec<f32> {
        self.forward_capture(sess, tokens, mm, &[], &mut Vec::new())
    }
    fn logits(&self, hidden: &[f32], t: usize) -> Vec<f32> {
        ErgoModel::logits(self, hidden, t)
    }
    fn forward(&self, sess: &mut ErgoSession, tokens: &[u32]) -> Vec<f32> {
        ErgoModel::forward(self, sess, tokens)
    }
}

/// The interface speculative decoding rounds use ([`crate::dspark::Target`]: prompt lookup; the
/// release's own draft, Amazon-FMR/Ergo-dspark, is not read).
impl crate::dspark::Target for ErgoModel<'_> {
    fn forward_feats(
        &self,
        sess: &mut ErgoSession,
        tokens: &[u32],
        mm: &[(usize, &[f32])],
        layers: &[usize],
        feats: &mut Vec<f32>,
    ) -> Vec<f32> {
        self.forward_capture(sess, tokens, mm, layers, feats)
    }
    fn embed_row(&self, token: u32, out: &mut [f32]) {
        ErgoModel::embed_row(self, token as usize, out);
    }
    fn head_raw(&self, hidden: &[f32], t: usize) -> Vec<f32> {
        ErgoModel::logits(self, hidden, t)
    }
    fn vocab_size(&self) -> usize {
        self.cfg.vocab_size
    }
    fn truncate(&self, sess: &mut ErgoSession, len: usize) {
        ErgoModel::truncate(self, sess, len);
    }
}

/// Runtime interventions (`crate::intervene`) are not wired into Ergo's passes: no MLP is offered.
impl crate::intervene::Host for ErgoModel<'_> {
    fn n_layers(&self) -> usize {
        self.cfg.num_hidden_layers
    }
    fn hidden(&self) -> usize {
        self.cfg.hidden_size
    }
    fn mlp_inter(&self, _layer: usize, _target: crate::intervene::Target) -> Option<usize> {
        None
    }
    fn down_column(&self, _layer: usize, _target: crate::intervene::Target, _n: usize) -> Vec<f32> {
        vec![0.0; self.cfg.hidden_size]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The release's `config.json` (Amazon-FMR/Ergo, 2026-12-02).
    const RELEASED: &str = r#"{"architectures":["ErgoForCausalLM"],"bos_token_id":2,"eos_token_id":1,
        "first_dense_intermediate_size":32768,"global_attention_every_n_layers":4,"global_attention_scale":null,
        "head_dim":128,"hidden_size":8192,"intermediate_size":4096,"local_attention_window":512,
        "max_position_embeddings":1048576,"model_flavor":"55b","model_type":"ergo","moe_expert_output_rms_norm":true,
        "moe_intermediate_size":4096,"moe_latent_size":0,"moe_load_balance_strategy":"deepseek",
        "moe_routed_scaling_factor":2.8284271247461903,"moe_routing_method":"sigmoid_topk","num_attention_heads":64,
        "num_dense_blocks":1,"num_experts":256,"num_experts_per_tok":8,"num_hidden_layers":64,"num_key_value_heads":8,
        "pad_token_id":0,"quantization_config":{"quant_method":"mxfp4"},"rms_norm_eps":1e-12,"rope_theta":1000000.0,
        "shared_intermediate_size":8192,"source_tp_size":1,"tie_word_embeddings":false,"torch_dtype":"bfloat16",
        "vocab_size":262144}"#;

    #[test]
    fn released_config() {
        let c = ErgoConfig::from_json(serde_json::from_str(RELEASED).unwrap()).unwrap();
        assert_eq!((c.hd(), c.local_attention_window, c.num_experts_per_tok), (128, 512, 8));
        // 16 layers attend to everything (the 4th, 8th, ... 64th), one layer is dense.
        let global: Vec<usize> = (0..c.num_hidden_layers).filter(|&l| !c.is_local(l)).collect();
        assert_eq!(global.len(), 16);
        assert_eq!((global[0], global[15]), (3, 63));
        assert_eq!((0..c.num_hidden_layers).filter(|&l| !c.is_moe(l)).collect::<Vec<_>>(), [0]);
        // The routed experts: 63 layers of 256 experts of 2 x 8192 x 4096 weights at 4.25 bits.
        let routed = 63u64 * 256 * 2 * 8192 * 4096 / 32 * 17;
        assert_eq!(routed, 574_988_746_752);
        for (key, bad) in [
            ("moe_routing_method", serde_json::json!("softmax_topk")),
            ("moe_latent_size", serde_json::json!(512)),
            ("moe_expert_output_rms_norm", serde_json::json!(false)),
            ("tie_word_embeddings", serde_json::json!(true)),
        ] {
            let mut raw: serde_json::Value = serde_json::from_str(RELEASED).unwrap();
            raw[key] = bad;
            assert!(ErgoConfig::from_json(raw).is_err(), "{key} accepted");
        }
    }

    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> u32 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (self.0 >> 40) as u32
        }
        fn unit(&mut self) -> f32 {
            self.next() as f32 / (1u32 << 23) as f32 - 1.0
        }
    }

    /// MXFP4 rows decode to the format's values (E2M1 codes 0, 0.5, 1, 1.5, 2, 3, 4, 6 and their
    /// negatives, element `2j` in the low nibble of byte `j`, times `2^(scale - 127)` per 32),
    /// and [`mxfp4_linear`] is the product with them, whatever the tokens of the pass.
    #[test]
    fn mxfp4_kernel() {
        const E2M1: [f32; 16] = [
            0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
        ];
        let mut g = Lcg(7);
        let (n_out, n_in, t) = (37, 96, 5);
        let packed: Vec<u8> = (0..n_out * n_in / 2).map(|_| g.next() as u8).collect();
        let scales: Vec<u8> = (0..n_out * n_in / 32).map(|_| 100 + (g.next() % 40) as u8).collect();
        let w: Vec<f32> = (0..n_out * n_in)
            .map(|i| {
                let code = (packed[i / 2] >> (4 * (i % 2))) & 15;
                E2M1[code as usize] * 2f32.powi(scales[i / 32] as i32 - 127)
            })
            .collect();
        let mut row = vec![0f32; n_in];
        for r in 0..n_out {
            mxfp4_row(
                &packed[r * n_in / 2..(r + 1) * n_in / 2],
                &scales[r * n_in / 32..(r + 1) * n_in / 32],
                &mut row,
            );
            assert_eq!(row, w[r * n_in..(r + 1) * n_in], "row {r}");
        }
        let x: Vec<f32> = (0..t * n_in).map(|_| g.unit()).collect();
        let mut y = vec![0f32; t * n_out];
        mxfp4_linear(&packed, &scales, n_out, n_in, &x, t, &mut y);
        for ti in 0..t {
            let mut one = vec![0f32; n_out];
            mxfp4_linear(&packed, &scales, n_out, n_in, &x[ti * n_in..(ti + 1) * n_in], 1, &mut one);
            assert_eq!(one, y[ti * n_out..(ti + 1) * n_out], "token {ti} alone");
            for r in 0..n_out {
                let want: f64 = (0..n_in).map(|j| w[r * n_in + j] as f64 * x[ti * n_in + j] as f64).sum();
                let got = y[ti * n_out + r] as f64;
                assert!((got - want).abs() <= 1e-5 * (1.0 + want.abs()), "({ti}, {r}): {got} for {want}");
            }
        }
    }

    /// A matrix stored inputs first: the product with its transpose, zero inputs skipped.
    #[test]
    fn in_out_kernel() {
        let mut g = Lcg(11);
        let (n_in, n_out, t) = (70, 200, 3);
        let w: Vec<u16> = (0..n_in * n_out).map(|_| (g.unit().to_bits() >> 16) as u16).collect();
        let x: Vec<f32> = (0..t * n_in).map(|i| if i % 3 == 0 { 0.0 } else { g.unit() }).collect();
        let mut y = vec![0f32; t * n_out];
        in_out_linear(&w, n_in, n_out, &x, t, &mut y);
        for ti in 0..t {
            let mut one = vec![0f32; n_out];
            in_out_linear(&w, n_in, n_out, &x[ti * n_in..(ti + 1) * n_in], 1, &mut one);
            assert_eq!(one, y[ti * n_out..(ti + 1) * n_out], "token {ti} alone");
            for c in 0..n_out {
                let want: f64 = (0..n_in)
                    .map(|j| bf16_to_f32(w[j * n_out + c]) as f64 * x[ti * n_in + j] as f64)
                    .sum();
                let got = y[ti * n_out + c] as f64;
                assert!((got - want).abs() <= 1e-5 * (1.0 + want.abs()), "({ti}, {c}): {got} for {want}");
            }
        }
    }

    fn tiny_json(mxfp4: bool, global_scale: Option<f64>) -> serde_json::Value {
        let mut c = serde_json::json!({
            "model_type": "ergo", "vocab_size": 64, "hidden_size": 64, "num_hidden_layers": 5, "num_attention_heads": 4,
            "num_key_value_heads": 2, "head_dim": 16, "local_attention_window": 4, "global_attention_every_n_layers": 4,
            "global_attention_scale": global_scale, "num_dense_blocks": 1, "first_dense_intermediate_size": 96,
            "num_experts": 6, "num_experts_per_tok": 2, "moe_intermediate_size": 32, "shared_intermediate_size": 48,
            "moe_routing_method": "sigmoid_topk", "moe_routed_scaling_factor": std::f64::consts::SQRT_2,
            "moe_expert_output_rms_norm": true, "moe_latent_size": 0, "rms_norm_eps": 1e-12, "rope_theta": 1000000.0,
            "max_position_embeddings": 1048576, "tie_word_embeddings": false,
        });
        if mxfp4 {
            c["quantization_config"] = serde_json::json!({"quant_method": "mxfp4"});
        }
        c
    }

    /// The checkpoint `tools/ergo_tiny.py` writes for this configuration (the same generator,
    /// the same tensors in the same order), in the release's layout.
    fn tiny_checkpoint(dir: &Path, c: &ErgoConfig, mxfp4: bool) {
        let mut g = Lcg(0x6572676f);
        let mut tensors: Vec<(String, &str, Vec<usize>, Vec<u8>)> = Vec::new();
        let count = |shape: &[usize]| shape.iter().product::<usize>();
        macro_rules! f32t {
            ($name:expr, $shape:expr, $scale:expr, $bias:expr) => {{
                let shape: &[usize] = $shape;
                let bytes = (0..count(shape))
                    .flat_map(|_| ($bias + $scale * g.unit()).to_le_bytes())
                    .collect();
                tensors.push(($name, "F32", shape.to_vec(), bytes));
            }};
        }
        macro_rules! bf16t {
            ($name:expr, $shape:expr, $scale:expr) => {{
                let shape: &[usize] = $shape;
                let bytes = (0..count(shape))
                    .flat_map(|_| ((($scale * g.unit()).to_bits() >> 16) as u16).to_le_bytes())
                    .collect();
                tensors.push(($name, "BF16", shape.to_vec(), bytes));
            }};
        }
        macro_rules! u8t {
            ($name:expr, $shape:expr, $f:expr) => {{
                let shape: &[usize] = $shape;
                let bytes = (0..count(shape)).map(|_| $f(g.next())).collect();
                tensors.push(($name, "U8", shape.to_vec(), bytes));
            }};
        }
        let code = |v: u32| v as u8;
        let scale = |v: u32| 120 + (v % 6) as u8;
        let (v, h, hd) = (c.vocab_size, c.hidden_size, c.hd());
        let (nh, nkv) = (c.num_attention_heads, c.num_key_value_heads);
        let (fd, ne, mi, si) = (
            c.first_dense_intermediate_size,
            c.num_experts,
            c.moe_intermediate_size,
            c.shared_intermediate_size,
        );
        f32t!("tok_embeddings.weight".into(), &[v, h], 1.0f32, 0.0f32);
        bf16t!("output.weight".into(), &[v, h], 0.25f32);
        f32t!("norm.weight".into(), &[h], 0.25f32, 1.0f32);
        for l in 0..c.num_hidden_layers {
            let p = format!("layers.{l}.");
            f32t!(format!("{p}attention.k_norm.weight"), &[hd], 0.25f32, 1.0f32);
            f32t!(format!("{p}attention.q_norm.weight"), &[hd], 0.25f32, 1.0f32);
            bf16t!(format!("{p}attention.wo.weight"), &[h, nh * hd], 0.25f32);
            bf16t!(format!("{p}attention.wqkv.weight"), &[(nh + 2 * nkv) * hd, h], 0.25f32);
            f32t!(format!("{p}attention_norm.weight"), &[h], 0.25f32, 1.0f32);
            let f = format!("{p}feed_forward.");
            if !c.is_moe(l) {
                bf16t!(format!("{f}down.weight"), &[h, fd], 0.25f32);
                bf16t!(format!("{f}up.weight"), &[fd, h], 0.25f32);
            } else {
                if mxfp4 {
                    u8t!(format!("{f}down_proj"), &[ne, h, mi / 2], code);
                    u8t!(format!("{f}down_proj_scale"), &[ne, h, mi / 32], scale);
                } else {
                    bf16t!(format!("{f}down_proj"), &[ne, mi, h], 0.25f32);
                }
                f32t!(format!("{f}expert_output_norm.scale"), &[ne, h], 0.25f32, 1.0f32);
                bf16t!(format!("{f}gate_kernel"), &[h, ne], 0.5f32);
                f32t!(format!("{f}router_bias"), &[ne], 0.125f32, 0.0f32);
                bf16t!(format!("{f}shared_down_proj"), &[si, h], 0.25f32);
                f32t!(format!("{f}shared_expert_output_norm.scale"), &[h], 0.25f32, 1.0f32);
                bf16t!(format!("{f}shared_up_proj"), &[h, si], 0.25f32);
                if mxfp4 {
                    u8t!(format!("{f}up_proj"), &[ne, mi, h / 2], code);
                    u8t!(format!("{f}up_proj_scale"), &[ne, mi, h / 32], scale);
                } else {
                    bf16t!(format!("{f}up_proj"), &[ne, h, mi], 0.25f32);
                }
            }
            f32t!(format!("{p}ffn_norm.weight"), &[h], 0.25f32, 1.0f32);
            f32t!(format!("{p}post_attention_norm.weight"), &[h], 0.25f32, 1.0f32);
            f32t!(format!("{p}post_attention_residual.scale"), &[h], 1.0f32, 0.25f32);
            f32t!(format!("{p}post_ffn_norm.weight"), &[h], 0.25f32, 1.0f32);
            f32t!(format!("{p}post_ffn_residual.scale"), &[h], 1.0f32, 0.25f32);
        }
        let mut head = serde_json::Map::new();
        let mut data = Vec::new();
        for (name, dtype, shape, bytes) in tensors {
            let entry = serde_json::json!({"dtype": dtype, "shape": shape, "data_offsets": [data.len(), data.len() + bytes.len()]});
            head.insert(name, entry);
            data.extend(bytes);
        }
        let mut head = serde_json::Value::Object(head).to_string();
        while !head.len().is_multiple_of(8) {
            head.push(' ');
        }
        let mut file = (head.len() as u64).to_le_bytes().to_vec();
        file.extend_from_slice(head.as_bytes());
        file.extend(data);
        std::fs::create_dir_all(dir).unwrap();
        std::fs::write(dir.join("model.safetensors"), file).unwrap();
    }

    fn tiny_files(tag: &str, c: &ErgoConfig, mxfp4: bool) -> ModelFiles {
        let dir = crate::testdir::path(&format!("ergo-{tag}"));
        tiny_checkpoint(&dir, c, mxfp4);
        let files = ModelFiles::open(&dir, true).unwrap();
        std::fs::remove_dir_all(&dir).ok();
        files
    }

    fn argmax(v: &[f32]) -> u32 {
        v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32
    }

    fn prompt(v: usize, n: usize) -> Vec<u32> {
        (0..n).map(|i| ((i * 7 + 3) % v) as u32).collect()
    }

    /// The logits after `ids` and the tokens of a greedy continuation.
    fn run(m: &ErgoModel, ids: &[u32], greedy: usize) -> (Vec<f32>, Vec<u32>) {
        let mut sess = m.new_session();
        let logits = m.forward(&mut sess, ids);
        let (mut next, mut out) = (argmax(&logits), Vec::new());
        for _ in 0..greedy {
            out.push(next);
            next = argmax(&m.forward(&mut sess, &[next]));
        }
        (logits, out)
    }

    /// The reference's numbers (transformers' `ErgoForCausalLM` in float32, `tools/ergo_tiny.py`)
    /// on the tiny checkpoint with MXFP4 experts: 5 layers (a dense one, local ones with a window
    /// of 4 and a global one), 12 tokens. The logits after the prompt and 8 greedy tokens.
    #[test]
    fn tiny_matches_transformers() {
        #[rustfmt::skip]
        const WANT: [f32; 64] = [
            -1.29072, 0.31919, 2.55055, -0.30628, 0.07173, -0.42906, -1.51783, 2.01259,
            -1.24517, -0.94661, 0.39438, -0.29713, -0.30902, -0.15540, 0.01050, 1.42380,
            -0.69902, -0.76296, -0.42547, 1.34669, -1.81519, -0.53697, 0.66548, 0.83393,
            0.35823, 0.21093, -0.27138, 1.15357, -0.80409, 1.36801, -1.08376, 1.19219,
            0.47048, 3.24528, 0.57577, 3.03996, 1.24220, 1.14654, 0.10006, 2.05225,
            -1.10531, -0.04743, 0.76758, 0.20822, -0.88141, 1.25424, -2.35580, -1.66265,
            0.65081, -1.09098, -0.00999, 0.85234, 0.89260, -0.95893, -1.67185, -1.76345,
            -0.00065, 0.15179, 1.19489, -1.60696, 2.18739, -0.65156, 1.96582, -1.00448,
        ];
        const GREEDY: [u32; 8] = [33, 7, 33, 15, 62, 62, 36, 62];
        let c = ErgoConfig::from_json(tiny_json(true, None)).unwrap();
        let files = tiny_files("ref", &c, true);
        let m = ErgoModel::load(c, &files, Quant::Bf16).unwrap();
        assert!(m.mxfp4);
        let (logits, greedy) = run(&m, &prompt(64, 12), 8);
        let d = logits.iter().zip(&WANT).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        assert!(d < 2e-4, "logits differ from the reference by {d}");
        assert_eq!(greedy, GREEDY);
    }

    #[test]
    fn snapshot_preserves_global_and_windowed_keys() {
        use crate::snapshot::{SessionState, SnapReader, SnapWriter};
        let c = ErgoConfig::from_json(tiny_json(true, None)).unwrap();
        let files = tiny_files("snapshot", &c, true);
        let m = ErgoModel::load(c, &files, Quant::Bf16).unwrap();
        let mut a = m.new_session();
        m.forward(&mut a, &prompt(64, 23));
        let mut w = SnapWriter::new(Vec::new()).unwrap();
        a.write_state(&mut w).unwrap();
        let (bytes, _) = w.finish(serde_json::json!({})).unwrap();
        let mut r = SnapReader::from_bytes(bytes.into()).unwrap();
        let mut b = m.new_session();
        b.read_state(&mut r).unwrap();
        r.finish().unwrap();
        for pos in [23, 11, 1] {
            m.truncate(&mut a, pos);
            m.truncate(&mut b, pos);
            assert_eq!(m.forward(&mut a, &[7, 22]), m.forward(&mut b, &[7, 22]));
        }
    }

    /// Passes of any size give the logits of one pass (the window, the positions and the
    /// caches), a rollback leaves no trace, and each mechanism the tiny model has matters.
    #[test]
    fn tiny_model() {
        let c = ErgoConfig::from_json(tiny_json(true, None)).unwrap();
        let files = tiny_files("tiny", &c, true);
        let fb = tiny_files("tiny-bf16", &c, false);
        let load = |over: serde_json::Value, mxfp4: bool| {
            let mut raw = tiny_json(mxfp4, None);
            for (k, v) in over.as_object().unwrap() {
                raw[k] = v.clone();
            }
            let files = if mxfp4 { &files } else { &fb };
            ErgoModel::load(ErgoConfig::from_json(raw).unwrap(), files, Quant::Bf16).unwrap()
        };
        let m = load(serde_json::json!({}), true);
        let (h, v) = (m.cfg.hidden_size, m.cfg.vocab_size);
        let ids = prompt(v, 23);
        let more = [5u32, 17, 2, 9];
        let run = |m: &ErgoModel, chunk: usize| -> Vec<f32> {
            let mut sess = m.new_session();
            let hs = crate::generate::prefill(m, &mut sess, &ids, chunk, &[]);
            let mut out = m.logits(&hs[hs.len() - h..], 1);
            for &t in &more {
                out.extend(m.forward(&mut sess, &[t]));
            }
            out
        };
        let diff = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
        let base = run(&m, 23);
        assert!(base.iter().all(|x| x.is_finite()));
        let tol = 1e-3;
        for chunk in [9, 4, 1] {
            let d = diff(&run(&m, chunk), &base);
            assert!(d <= tol, "passes of {chunk} differ from one pass by {d}");
        }
        let mut sess = m.new_session();
        m.forward(&mut sess, &ids);
        m.forward(&mut sess, &[30, 31, 29]);
        m.truncate(&mut sess, ids.len());
        assert_eq!(sess.pos, ids.len());
        let again: Vec<f32> = more.iter().flat_map(|&t| m.forward(&mut sess, &[t])).collect();
        let d = diff(&again, &base[v..]);
        assert!(d <= tol, "after a rollback the logits differ by {d}");
        // (And bit for bit the logits of a session that never ran them: what the engine's
        // prompt reuse rests on, `prompt_reuse=exact`.)
        let mut fresh = m.new_session();
        m.forward(&mut fresh, &ids);
        let alone: Vec<f32> = more.iter().flat_map(|&t| m.forward(&mut fresh, &[t])).collect();
        assert!(again == alone, "a session cut back is not a session that never held the rest");
        // The stream entering a layer, as speculative decoding's drafts would read it.
        use crate::dspark::Target as _;
        let (mut sess, mut feats) = (m.new_session(), Vec::new());
        let hs = m.forward_feats(&mut sess, &ids[..3], &[], &[0, 5], &mut feats);
        assert_eq!(feats.len(), 3 * 2 * h);
        let mut e0 = vec![0f32; h];
        m.embed_row(ids[1] as usize, &mut e0);
        assert_eq!(feats[2 * h..3 * h], e0, "layer 0 reads the embeddings");
        let mut last = feats[5 * h..6 * h].to_vec();
        rmsnorm_f32w_inplace(&mut last, &m.norm, m.cfg.rms_norm_eps as f32);
        assert_eq!(last, hs[2 * h..], "the last layer's output, normed, is the hidden state");
        for (what, over) in [
            ("the local window", serde_json::json!({"local_attention_window": 6})),
            ("which layers are global", serde_json::json!({"global_attention_every_n_layers": 2})),
            ("the global layers' scale", serde_json::json!({"global_attention_scale": 1.5})),
            ("the rotary base", serde_json::json!({"rope_theta": 100.0})),
            ("the experts per token", serde_json::json!({"num_experts_per_tok": 3})),
            ("the routed experts' scale", serde_json::json!({"moe_routed_scaling_factor": 3.0})),
        ] {
            let d = diff(&run(&load(over, true), 23), &base);
            assert!(d > 20.0 * tol, "{what}: the logits moved by {d} only");
        }
        // bf16 experts, inputs first (the layout of the bf16 release).
        let b = load(serde_json::json!({}), false);
        assert!(!b.mxfp4);
        let bb = run(&b, 23);
        assert!(bb.iter().all(|x| x.is_finite()));
        assert!(diff(&run(&b, 4), &bb) <= tol);
        // A token reads the top-k experts of the four MoE layers, at 4.25 bits a weight.
        assert_eq!(m.bytes_per_token().1, 4 * 2 * (2 * 64 * 32 * 17 / 32));
    }

    /// A checkpoint and its reference run from `tools/ergo_tiny.py` (`OXINFER_ERGO_REF`: its
    /// output directory): the differences from transformers over every position.
    #[test]
    #[ignore = "needs the output of tools/ergo_tiny.py (OXINFER_ERGO_REF)"]
    fn reference_dir() {
        let dir = std::path::PathBuf::from(std::env::var("OXINFER_ERGO_REF").expect("OXINFER_ERGO_REF"));
        let files = ModelFiles::open(&dir, true).unwrap();
        let m = ErgoModel::load(ErgoConfig::load(&dir).unwrap(), &files, Quant::Bf16).unwrap();
        let r: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dir.join("ref.json")).unwrap()).unwrap();
        let ids: Vec<u32> = r["ids"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect();
        let (h, v) = (m.cfg.hidden_size, m.cfg.vocab_size);
        let mut sess = m.new_session();
        let hs = m.forward_capture(&mut sess, &ids, &[], &[], &mut Vec::new());
        let ours = m.logits(&hs, ids.len());
        assert_eq!(hs.len(), ids.len() * h);
        let (_, greedy) = run(&m, &ids, r["f32"]["greedy"].as_array().unwrap().len());
        for mode in ["f32", "bf16"] {
            let want: Vec<f32> = r[mode]["logits"]
                .as_array()
                .unwrap()
                .iter()
                .flat_map(|row| row.as_array().unwrap().iter().map(|x| x.as_f64().unwrap() as f32))
                .collect();
            assert_eq!(want.len(), ours.len());
            let max = ours.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            let (mut dot, mut na, mut nb) = (0f64, 0f64, 0f64);
            for (&a, &b) in ours.iter().zip(&want) {
                dot += a as f64 * b as f64;
                na += a as f64 * a as f64;
                nb += b as f64 * b as f64;
            }
            let same = (0..ids.len())
                .filter(|&i| argmax(&ours[i * v..(i + 1) * v]) == argmax(&want[i * v..(i + 1) * v]))
                .count();
            let wg: Vec<u32> = r[mode]["greedy"]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_u64().unwrap() as u32)
                .collect();
            let agree = greedy.iter().zip(&wg).take_while(|(a, b)| a == b).count();
            println!(
                "{mode}: {} positions x {v}: max |diff| {max:.3e} (logits up to {:.2}), cosine {:.9}, argmax {same}/{}, greedy {agree}/{} tokens before a difference",
                ids.len(),
                want.iter().fold(0f32, |a, b| a.max(b.abs())),
                dot / (na * nb).sqrt(),
                ids.len(),
                wg.len(),
            );
            if mode == "f32" {
                assert!(max < 1e-3, "float32 reference: {max}");
                assert_eq!(agree, wg.len());
            }
        }
    }
}

/// Checks on the released weights (`OXINFER_ERGO_DIR`: a folder with the release's files, whole
/// or in part), ignored by default. See docs/ergo.md for what each was run on.
#[cfg(test)]
mod released {
    use super::*;

    fn dir() -> std::path::PathBuf {
        std::path::PathBuf::from(std::env::var("OXINFER_ERGO_DIR").expect("OXINFER_ERGO_DIR"))
    }

    /// The release's configuration, cut to its first `OXINFER_ERGO_LAYERS` layers when set (a
    /// download in progress has the first shards only: the embeddings and head, then a layer a
    /// shard).
    fn config() -> ErgoConfig {
        let mut c = ErgoConfig::load(&dir()).unwrap();
        if let Ok(n) = std::env::var("OXINFER_ERGO_LAYERS") {
            c.num_hidden_layers = n.parse().unwrap();
        }
        c
    }

    fn proc_kb(file: &str, key: &str) -> u64 {
        std::fs::read_to_string(file)
            .ok()
            .and_then(|s| {
                s.lines()
                    .find(|l| l.starts_with(key))
                    .and_then(|l| l.split_whitespace().nth(1).and_then(|v| v.parse().ok()))
            })
            .unwrap_or(0)
    }

    /// The loader against the release's tensors: every name, dtype and shape it reads (the
    /// tensors' bytes need not be there: a folder of files that hold their headers only will do).
    #[test]
    #[ignore = "needs the release's files or their headers (OXINFER_ERGO_DIR)"]
    fn layout() {
        let files = ModelFiles::open(&dir(), false).unwrap();
        let m = ErgoModel::load(config(), &files, Quant::Bf16).unwrap();
        let (dense, routed) = m.bytes_per_token();
        let names = files.names().count();
        println!(
            "{} layers loaded from {names} tensors in {:.1} GB of files; MXFP4 experts: {}; a token reads {:.2} GB outside the experts and {:.2} GB of experts",
            m.cfg.num_hidden_layers,
            files.total_bytes() as f64 / 1e9,
            m.mxfp4,
            dense as f64 / 1e9,
            routed as f64 / 1e9,
        );
        // (Cut to the dense first layer, there is no expert to tell the precision from.)
        assert!(m.mxfp4 || m.cfg.num_hidden_layers <= m.cfg.num_dense_blocks);
    }

    /// Statistics of the decoded MXFP4 weights of the experts `OXINFER_ERGO_EXPERTS` names
    /// (`layer:expert,...`), whose bytes must be there, and two checks of the order of the
    /// elements that need no reference:
    ///
    /// - neuron `j` of an expert is row `j` of `up_proj` and column `j` of `down_proj`, and a
    ///   neuron whose input weights are small tends to have small output weights: the two norms
    ///   correlate over the neurons when the columns of `down_proj` are read in the right order,
    ///   and less when the two codes of each byte are swapped;
    /// - hidden dimension `d` is column `d` of `up_proj` and index `d` of the float32 `ffn_norm`
    ///   weight that scales the experts' input (fetch the small tensors too): likewise.
    ///
    /// Not a proof of the format: a statistic that comes out as a trained weight's would.
    #[test]
    #[ignore = "needs some of the release's expert tensors (OXINFER_ERGO_DIR, OXINFER_ERGO_EXPERTS)"]
    fn expert_statistics() {
        let files = ModelFiles::open(&dir(), false).unwrap();
        let c = config();
        let (h, mi, ne) = (c.hidden_size, c.moe_intermediate_size, c.num_experts);
        let list = std::env::var("OXINFER_ERGO_EXPERTS").expect("OXINFER_ERGO_EXPERTS");
        // Pearson's correlation of the logarithms (the norms span orders of magnitude).
        let corr = |a: &[f64], b: &[f64]| {
            let (a, b): (Vec<f64>, Vec<f64>) = a
                .iter()
                .zip(b)
                .filter(|(x, y)| **x > 0.0 && **y > 0.0)
                .map(|(x, y)| (x.ln(), y.ln()))
                .unzip();
            let n = a.len() as f64;
            let (ma, mb) = (a.iter().sum::<f64>() / n, b.iter().sum::<f64>() / n);
            let cov: f64 = a.iter().zip(&b).map(|(x, y)| (x - ma) * (y - mb)).sum();
            let (va, vb): (f64, f64) = (a.iter().map(|x| (x - ma).powi(2)).sum(), b.iter().map(|y| (y - mb).powi(2)).sum());
            cov / (va * vb).sqrt()
        };
        // The same values with the two elements of each byte swapped.
        let swapped = |v: &[f64]| -> Vec<f64> { (0..v.len()).map(|i| v[i ^ 1]).collect() };
        for item in list.split(',') {
            let (l, e) = item.split_once(':').unwrap();
            let (l, e): (usize, usize) = (l.parse().unwrap(), e.parse().unwrap());
            assert!(e < ne);
            // Per tensor: the sums of squares of its rows and of its columns.
            let mut sums: Vec<(Vec<f64>, Vec<f64>)> = Vec::new();
            for (name, n_out, n_in) in [("up_proj", mi, h), ("down_proj", h, mi)] {
                let full = format!("layers.{l}.feed_forward.{name}");
                let (packed, scales) = (files.bytes(&full).unwrap(), files.bytes(&format!("{full}_scale")).unwrap());
                let (pb, sb) = (n_out * n_in / 2, n_out * n_in / 32);
                let (packed, scales) = (&packed[e * pb..(e + 1) * pb], &scales[e * sb..(e + 1) * sb]);
                let mut codes = [0u64; 16];
                for &b in packed {
                    codes[(b & 15) as usize] += 1;
                    codes[(b >> 4) as usize] += 1;
                }
                let (smin, smax) = (scales.iter().min().unwrap(), scales.iter().max().unwrap());
                let mut hist = [0u64; 256];
                scales.iter().for_each(|&s| hist[s as usize] += 1);
                let mode = (0..256).max_by_key(|&s| hist[s]).unwrap();
                let (mut amax, mut row) = (0f32, vec![0f32; n_in]);
                let (mut rows, mut cols) = (vec![0f64; n_out], vec![0f64; n_in]);
                for (r, rs) in rows.iter_mut().enumerate() {
                    mxfp4_row(
                        &packed[r * n_in / 2..(r + 1) * n_in / 2],
                        &scales[r * n_in / 32..(r + 1) * n_in / 32],
                        &mut row,
                    );
                    for (c, &v) in cols.iter_mut().zip(&row) {
                        *c += v as f64 * v as f64;
                    }
                    *rs = row.iter().map(|&v| v as f64 * v as f64).sum();
                    amax = row.iter().fold(amax, |a, v| a.max(v.abs()));
                }
                let total = (n_out * n_in) as f64;
                let rms = (rows.iter().sum::<f64>() / total).sqrt();
                let row_rms = |f: fn(f64, f64) -> f64, z: f64| (rows.iter().copied().fold(z, f) / n_in as f64).sqrt();
                let zero = (codes[0] + codes[8]) as f64 / total;
                let neg = codes[9..].iter().sum::<u64>() as f64 / (total - (codes[0] + codes[8]) as f64);
                let top = (codes[7] + codes[15]) as f64 / total;
                // A quantizer that gives each block of 32 the smallest power-of-two scale that
                // holds its largest value (SGLang's) leaves a code of magnitude 3 or more in it.
                let full_range = packed
                    .as_chunks::<16>()
                    .0
                    .iter()
                    .filter(|b| b.iter().any(|&v| v & 7 >= 5 || (v >> 4) & 7 >= 5))
                    .count();
                let blocks = packed.len() / 16;
                println!(
                    "layer {l} expert {e} {name} [{n_out}, {n_in}]: scale bytes {smin}..{smax} (most often {mode}: 2^{}), rms {rms:.3e}, max |w| {amax:.3e}, row rms {:.2e}..{:.2e}, codes: {:.1}% zero, {:.1}% of the rest negative, {:.2}% at the largest magnitude, {} negative zeros; {full_range} of {blocks} blocks of 32 hold a code of magnitude 3 or more",
                    mode as i32 - 127,
                    row_rms(f64::min, f64::MAX),
                    row_rms(f64::max, 0.0),
                    100.0 * zero,
                    100.0 * neg,
                    100.0 * top,
                    codes[8],
                );
                assert!(*smax < 255, "a NaN scale");
                assert!(rms.is_finite() && rms > 1e-4 && rms < 1.0, "rms {rms}");
                assert!((neg - 0.5).abs() < 0.02 && top > 0.0 && top < 0.1, "code histogram {codes:?}");
                assert!(full_range * 100 >= blocks * 99);
                sums.push((rows, cols));
            }
            let (up, down) = (&sums[0], &sums[1]);
            let (as_read, pairs_swapped) = (corr(&up.0, &down.1), corr(&up.0, &swapped(&down.1)));
            println!(
                "    neurons: up rows against down columns, correlation {as_read:.3} ({pairs_swapped:.3} with the codes of each byte swapped)"
            );
            if let Ok(w) = files.f32(&format!("layers.{l}.ffn_norm.weight"))
                && w.iter().any(|&v| v != 0.0)
            {
                let w: Vec<f64> = w.iter().map(|&v| (v as f64).abs()).collect();
                let (as_read, pairs_swapped) = (corr(&up.1, &w), corr(&swapped(&up.1), &w));
                println!(
                    "    hidden dimensions: up columns against |ffn_norm|, correlation {as_read:.3} ({pairs_swapped:.3} swapped); up columns against down rows {:.3} ({:.3} swapped)",
                    corr(&up.1, &down.0),
                    corr(&swapped(&up.1), &down.0)
                );
            }
        }
    }

    /// The release's tokenizer through oxinfer's: the ids transformers gives for the same text
    /// (its `PreTrainedTokenizerFast` on the release's `tokenizer.json`).
    #[test]
    #[ignore = "needs the release's tokenizer.json (OXINFER_ERGO_DIR)"]
    fn tokenizer() {
        let tok = crate::engine::load_tokenizer(&dir()).unwrap();
        for (text, want) in [
            (
                "System<ctrl0>You are Ergo.<ctrl100>\nUser<ctrl0>Hello  there, wörld! 日本語 <ctrl1>\n\tfn main() {}<ctrl100>\nAssistant<ctrl0><ctrl1><ctrl2>",
                &[
                    4536u32, 7, 3630, 711, 246214, 251334, 248, 108, 2196, 7, 20131, 139, 20303, 251336, 527, 1722, 699, 251456, 68251,
                    253144, 251316, 8, 108, 258, 6574, 1843, 810, 6433, 248, 108, 70701, 7, 8, 9,
                ][..],
            ),
            (
                "The quick brown fox, 3.14159 and  two spaces.\n\n  indented",
                &[
                    1120, 4271, 13057, 53869, 251336, 251316, 251380, 251334, 251346, 251386, 251346, 251385, 251393, 549, 139, 15910,
                    12541, 251334, 109, 139, 241893,
                ][..],
            ),
        ] {
            let ids = tok.encode(text, false).unwrap();
            assert_eq!(ids.get_ids(), want, "{text:?}");
        }
    }

    /// Decode steps on the layers that are there (`OXINFER_ERGO_LAYERS`), `OXINFER_ERGO_STEPS`
    /// of them after a short prompt: the time of each, what the process read from storage and
    /// what it holds. The tokens mean nothing when layers are missing.
    #[test]
    #[ignore = "needs the release's first shards (OXINFER_ERGO_DIR, OXINFER_ERGO_LAYERS, OXINFER_ERGO_STEPS)"]
    fn speed() {
        let t0 = crate::clock::Instant::now();
        let files = ModelFiles::open(&dir(), false).unwrap();
        let m = ErgoModel::load(config(), &files, Quant::Bf16).unwrap();
        let (dense, routed) = m.bytes_per_token();
        println!(
            "loaded {} layers in {:.2}s: a token reads {:.2} GB outside the experts and {:.2} GB of experts; {} threads",
            m.cfg.num_hidden_layers,
            t0.elapsed().as_secs_f64(),
            dense as f64 / 1e9,
            routed as f64 / 1e9,
            pool::threads()
        );
        let steps: usize = std::env::var("OXINFER_ERGO_STEPS").map_or(4, |s| s.parse().unwrap());
        let io = || proc_kb("/proc/self/io", "read_bytes:") as f64 / 1e9;
        let report = |what: &str, secs: f64, read: f64| {
            println!(
                "{what}: {secs:.2}s, {read:.2} GB read from storage ({:.2} GB/s); resident {:.1} GB (anonymous {:.2} GB, file {:.1} GB)",
                read / secs.max(1e-9),
                proc_kb("/proc/self/status", "VmRSS:") as f64 / 1e6,
                proc_kb("/proc/self/status", "RssAnon:") as f64 / 1e6,
                proc_kb("/proc/self/status", "RssFile:") as f64 / 1e6,
            );
        };
        // "System<ctrl0>You are Ergo.<ctrl100>\nUser<ctrl0>Hello" and on, as the tokenizer test has it.
        let prompt = [4536u32, 7, 3630, 711, 246214, 251334, 248, 108, 2196, 7, 20131];
        let mut sess = m.new_session();
        let (t, r) = (crate::clock::Instant::now(), io());
        let mut logits = m.forward(&mut sess, &prompt);
        report(&format!("prompt of {} tokens", prompt.len()), t.elapsed().as_secs_f64(), io() - r);
        let (mut total, mut last) = (0.0, 0);
        for i in 0..steps {
            last = logits.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32;
            let (t, r) = (crate::clock::Instant::now(), io());
            logits = m.forward(&mut sess, &[last]);
            let secs = t.elapsed().as_secs_f64();
            total += secs;
            report(&format!("step {i} (token {last})"), secs, io() - r);
        }
        assert!(logits.iter().all(|v| v.is_finite()));
        let n = m.cfg.num_hidden_layers as f64;
        println!(
            "{steps} steps on {n} layers: {:.2}s a step, {:.3}s a layer",
            total / steps as f64,
            total / steps as f64 / n
        );
        // The last step again, three times: the same experts, now in the page cache.
        let mut best = f64::MAX;
        for _ in 0..3 {
            m.truncate(&mut sess, prompt.len() + steps - 1);
            let (t, r) = (crate::clock::Instant::now(), io());
            let again = m.forward(&mut sess, &[last]);
            let secs = t.elapsed().as_secs_f64();
            report("the last step again", secs, io() - r);
            assert_eq!(again, logits);
            best = best.min(secs);
        }
        println!("with its experts cached: {best:.2}s a step, {:.3}s a layer", best / n);
    }
}
