//! The Whisper network: a convolutional stem and pre-LayerNorm transformer encoder over 30 s of
//! log-mel frames, and a transformer decoder with learned positions, causal self-attention over a
//! KV cache, cross-attention over the encoder output and the output projection tied to the token
//! embedding. Layer names follow transformers' `WhisperForConditionalGeneration` checkpoints.
//!
//! All weights are converted at load time into owned matrices of the requested [`Precision`], so
//! the model does not borrow the checkpoint files. Matmuls go through the shared driver
//! (`model::linear_multi`): SIMD CPU kernels, int8 / int4 kernels for quantized weights, and the
//! GPU backend for the big encoder matmuls (it declines small ones such as single-token decoding).

use crate::bert::{LayerNorm, gelu_erf};
use crate::ggml::{GgmlType, GgufMatrix};
use crate::kernels::{bf16_to_f32_slice, for_chunks};
use crate::model::{LayerCache, Lin, Weight, attention_masked, linear_multi};
use crate::quant::{PageVec, quantize_bf16, quantize_q4};
use crate::safetensors::ModelFiles;
use anyhow::{Context, Result, bail};
use serde::Deserialize;
use std::path::Path;

const LN_EPS: f32 = 1e-5;

/// Sequences whose next token goes through the decoder's matmuls together. The CPU kernels
/// compute up to 7 rows one row at a time (8 and more take the tiled prefill kernel, whose sums
/// round differently) and the GPU backends leave so few rows to the CPU, so a sequence gets the
/// same bits whatever it is batched with, or alone.
pub const STEP_ROWS: usize = 7;

/// Windows stacked in one encoder pass at most (bounds the activations held at once).
const ENC_STACK: usize = 8;

fn d_1500() -> usize {
    1500
}
fn d_448() -> usize {
    448
}
fn d_gelu() -> String {
    "gelu".into()
}

/// The fields of a Whisper `config.json` the model needs.
#[derive(Debug, Clone, Deserialize)]
#[non_exhaustive]
pub struct WhisperConfig {
    pub d_model: usize,
    pub encoder_layers: usize,
    pub decoder_layers: usize,
    pub encoder_attention_heads: usize,
    pub decoder_attention_heads: usize,
    pub encoder_ffn_dim: usize,
    pub decoder_ffn_dim: usize,
    pub num_mel_bins: usize,
    pub vocab_size: usize,
    #[serde(default = "d_1500")]
    pub max_source_positions: usize,
    #[serde(default = "d_448")]
    pub max_target_positions: usize,
    #[serde(default = "d_gelu")]
    pub activation_function: String,
    #[serde(default)]
    pub scale_embedding: bool,
}

impl WhisperConfig {
    pub fn load(dir: &Path) -> Result<Self> {
        let cfg: WhisperConfig = serde_json::from_slice(&crate::fsx::read(&dir.join("config.json"))?).context("parse Whisper config")?;
        if cfg.activation_function != "gelu" {
            bail!("activation_function {} is not supported (only gelu)", cfg.activation_function);
        }
        if !cfg.d_model.is_multiple_of(cfg.encoder_attention_heads) || !cfg.d_model.is_multiple_of(cfg.decoder_attention_heads) {
            bail!("d_model {} does not split into the attention heads", cfg.d_model);
        }
        Ok(cfg)
    }
}

/// Storage of the weight matrices. Norms, biases and positions always stay f32.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
#[non_exhaustive]
pub enum Precision {
    /// Exact checkpoint values (Whisper checkpoints are f32 or f16). CPU only.
    F32,
    /// Half precision (exact for f16 checkpoints such as large-v3). CPU only.
    F16,
    /// bfloat16: the CPU's bf16 kernels and the GPU backend.
    Bf16,
    /// int8 blocks of 32 (GPU-capable).
    Q8,
    /// int4 blocks of 32 (GPU-capable).
    Q4,
}

impl Precision {
    pub fn parse(s: &str) -> Option<Self> {
        Some(match s {
            "f32" | "fp32" => Precision::F32,
            "f16" | "fp16" => Precision::F16,
            "bf16" => Precision::Bf16,
            "q8" | "int8" => Precision::Q8,
            "q4" | "q4_0" => Precision::Q4,
            _ => return None,
        })
    }
    pub fn as_str(self) -> &'static str {
        match self {
            Precision::F32 => "f32",
            Precision::F16 => "f16",
            Precision::Bf16 => "bf16",
            Precision::Q8 => "q8",
            Precision::Q4 => "q4",
        }
    }
}

static ENC_ATTENTION: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// For benchmarks (`examples/whisper_enc_bench.rs`): the CPU kernel of the encoder's
/// self-attention. 0: the default (SME where present, else the NEON prompt-attention kernel on
/// aarch64, else the blocked attention with vectorized exponentials,
/// `sd::ops::attention_fast`); 1: the blocked attention of `sd::ops` with libm's exponentials
/// (the kernel before November 2026, and on x86-64 before December); 2: the NEON
/// prompt-attention kernel (aarch64).
#[doc(hidden)]
pub fn set_encoder_attention(v: u32) {
    ENC_ATTENTION.store(v, std::sync::atomic::Ordering::Relaxed);
}

/// An owned `[n_out, n_in]` matrix of f32 values stored in `p`.
fn make_lin(w: &[f32], n_out: usize, n_in: usize, p: Precision) -> Result<Lin<'static>> {
    debug_assert_eq!(w.len(), n_out * n_in);
    // Block formats need whole blocks of 32 per row; fall back to bf16 otherwise.
    let p = match p {
        Precision::Q8 | Precision::Q4 if !n_in.is_multiple_of(crate::quant::QBLOCK) => Precision::Bf16,
        p => p,
    };
    let bf16 = || {
        let mut v = PageVec::<u16>::zeroed(w.len());
        for (o, &x) in v.iter_mut().zip(w) {
            *o = half::bf16::from_f32(x).to_bits();
        }
        v
    };
    Ok(match p {
        Precision::F32 => {
            let bytes: Vec<u8> = w.iter().flat_map(|v| v.to_le_bytes()).collect();
            Lin::gguf(GgufMatrix::from_bytes(GgmlType::F32, &bytes, n_out, n_in)?)
        }
        Precision::F16 => {
            let bytes: Vec<u8> = w.iter().flat_map(|&v| half::f16::from_f32(v).to_le_bytes()).collect();
            Lin::gguf(GgufMatrix::from_bytes(GgmlType::F16, &bytes, n_out, n_in)?)
        }
        Precision::Bf16 => Lin::bf16_owned(bf16()),
        Precision::Q8 => Lin::q8(quantize_bf16(&bf16(), n_out, n_in)),
        Precision::Q4 => Lin::q4(quantize_q4(&bf16(), n_out, n_in)),
    })
}

/// Row `r` of a matrix as f32 (token embeddings come from the tied output projection).
fn lin_row(l: &Lin, n_in: usize, r: usize, out: &mut [f32]) {
    match &l.w {
        Weight::Bf16(w, _) => bf16_to_f32_slice(&w[r * n_in..(r + 1) * n_in], out),
        Weight::Q8(m) => crate::quant::dequantize_rows(m, r, r + 1, out),
        Weight::Q4(m) => crate::quant::dequantize_rows_q4(m, r, r + 1, out),
        Weight::Gguf(m) => m.dequantize_rows(r, r + 1, out),
    }
}

fn tensor(files: &ModelFiles, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
    let info = files.info(name).with_context(|| format!("missing tensor {name}"))?;
    if info.shape != shape {
        bail!("tensor {name} has shape {:?}, expected {shape:?}", info.shape);
    }
    files.f32(name)
}

/// A linear layer with an optional bias.
pub(crate) struct Proj {
    w: Lin<'static>,
    b: Option<Vec<f32>>,
    n_out: usize,
}

impl Proj {
    fn load(files: &ModelFiles, p: &str, n_out: usize, n_in: usize, prec: Precision) -> Result<Self> {
        let w = tensor(files, &format!("{p}.weight"), &[n_out, n_in])?;
        let bn = format!("{p}.bias");
        let b = if files.has(&bn) {
            Some(tensor(files, &bn, &[n_out])?)
        } else {
            None
        };
        Ok(Self {
            w: make_lin(&w, n_out, n_in, prec)?,
            b,
            n_out,
        })
    }

    fn add_bias(&self, y: &mut [f32]) {
        if let Some(b) = &self.b {
            for_chunks(y, self.n_out, y.len() > 4 * self.n_out, |_, r| crate::kernels::add_inplace(r, b));
        }
    }
}

/// Several projections of one input `x` (`[t, n_in]`) in one batch (one GPU submission).
fn project(ps: &[&Proj], n_in: usize, x: &[f32], t: usize) -> Vec<Vec<f32>> {
    let mut ys: Vec<Vec<f32>> = ps.iter().map(|p| vec![0f32; t * p.n_out]).collect();
    {
        let mut jobs: Vec<(&Lin, usize, &mut [f32])> = ps.iter().zip(ys.iter_mut()).map(|(p, y)| (&p.w, p.n_out, &mut y[..])).collect();
        linear_multi(&mut jobs, n_in, x, t);
    }
    for (p, y) in ps.iter().zip(ys.iter_mut()) {
        p.add_bias(y);
    }
    ys
}

/// What [`project_post`] does with each projection's outputs after its bias.
enum Epi<'a> {
    /// Nothing more.
    Plain,
    /// The exact GELU.
    Gelu,
    /// Added to `res` (`[t, n_out]`, a single projection), which takes the result.
    Residual(&'a mut [f32]),
}

/// [`project`] with the bias and `epi` applied by the matmul's own pool jobs to each block of
/// outputs as it is done (where the kernels allow; else after it): the same operations in the
/// same order as `project` and then `gelu_inplace` or `add_inplace`, so the same bits.
fn project_post(ps: &[&Proj], n_in: usize, x: &[f32], t: usize, epi: Epi) -> Vec<Vec<f32>> {
    #[derive(Clone, Copy)]
    struct P(*mut f32);
    unsafe impl Send for P {}
    unsafe impl Sync for P {}
    impl P {
        fn get(self) -> *mut f32 {
            self.0
        }
    }
    let (gelu, res) = match epi {
        Epi::Plain => (false, None),
        Epi::Gelu => (true, None),
        Epi::Residual(r) => {
            assert!(ps.len() == 1 && r.len() == t * ps[0].n_out);
            (false, Some(P(r.as_mut_ptr())))
        }
    };
    let mut ys: Vec<Vec<f32>> = ps.iter().map(|p| vec![0f32; t * p.n_out]).collect();
    let post = |j: usize, c: usize, r0: usize, y: &mut [f32]| {
        let p = ps[j];
        if let Some(b) = &p.b {
            for (v, &bv) in y.iter_mut().zip(&b[r0..]) {
                *v += bv;
            }
        }
        if gelu {
            y.iter_mut().for_each(|v| *v = gelu_erf(*v));
        }
        if let Some(rp) = res {
            // SAFETY: each output of the residual is updated once, by the job owning it.
            let r = unsafe { std::slice::from_raw_parts_mut(rp.get().add(c * p.n_out + r0), y.len()) };
            for (a, &v) in r.iter_mut().zip(y.iter()) {
                *a += v;
            }
        }
    };
    {
        let mut jobs: Vec<(&Lin, usize, &mut [f32])> = ps.iter().zip(ys.iter_mut()).map(|(p, y)| (&p.w, p.n_out, &mut y[..])).collect();
        crate::model::linear_multi_post(&mut jobs, n_in, x, t, &post);
    }
    ys
}

/// The encoder's bidirectional self-attention of one window (`[n, nh * dh]` each), on the CPU:
/// with SME (Apple M4 and later), the scores and the weighted values as products on its tiles
/// and the softmax on the NEON units ([`crate::kernels::sme::attention`]); else on aarch64 the
/// NEON prompt-attention kernel with every key visible to every query; else (and with a GPU
/// backend, which takes it when large enough) [`crate::sd::ops::attention_fast`].
fn enc_attention(mut q: Vec<f32>, k: Vec<f32>, v: Vec<f32>, n: usize, nh: usize, dh: usize) -> Vec<f32> {
    let choice = ENC_ATTENTION.load(std::sync::atomic::Ordering::Relaxed);
    #[cfg(target_arch = "aarch64")]
    if crate::gpu::active().is_none() && choice != 1 {
        let scale = 1.0 / (dh as f32).sqrt();
        let mut out = vec![0f32; n * nh * dh];
        if choice == 0 && crate::kernels::sme_available() && crate::kernels::sme::attention_fits(dh) {
            crate::kernels::sme::attention(&q, &k, &v, n, nh, dh, scale, &mut out);
            return out;
        }
        if crate::attn_prefill::supported(dh) {
            q.iter_mut().for_each(|x| *x *= scale);
            let cache = crate::model::LayerCache::from_kv(k, v, nh, dh);
            crate::attn_prefill::attention(&q, &cache, nh, n, &|_| 0, &|_| n, &mut out);
            return out;
        }
    }
    let _ = &mut q;
    // (1: the blocked attention with libm's exponentials, as before.)
    if choice == 1 {
        return crate::sd::ops::attention(&q, &k, &v, n, n, nh, dh, false);
    }
    crate::sd::ops::attention_fast(&q, &k, &v, n, n, nh, dh)
}

fn gelu_inplace(x: &mut [f32]) {
    for_chunks(x, 4096, x.len() > 65536, |_, c| c.iter_mut().for_each(|v| *v = gelu_erf(*v)));
}

struct Attn {
    q: Proj,
    k: Proj,
    v: Proj,
    o: Proj,
}

impl Attn {
    fn load(files: &ModelFiles, p: &str, d: usize, prec: Precision) -> Result<Self> {
        Ok(Self {
            q: Proj::load(files, &format!("{p}.q_proj"), d, d, prec)?,
            k: Proj::load(files, &format!("{p}.k_proj"), d, d, prec)?,
            v: Proj::load(files, &format!("{p}.v_proj"), d, d, prec)?,
            o: Proj::load(files, &format!("{p}.out_proj"), d, d, prec)?,
        })
    }
}

struct EncLayer {
    ln1: LayerNorm,
    attn: Attn,
    ln2: LayerNorm,
    fc1: Proj,
    fc2: Proj,
}

struct DecLayer {
    ln1: LayerNorm,
    self_attn: Attn,
    ln_cross: LayerNorm,
    cross: Attn,
    ln2: LayerNorm,
    fc1: Proj,
    fc2: Proj,
}

pub struct WhisperModel {
    pub cfg: WhisperConfig,
    conv1: Proj, // [d, 3 * n_mels (padded to 32)], taps in [k][cin] order
    conv1_in: usize,
    conv2: Proj, // [d, 3 * d]
    enc_pos: Vec<f32>,
    enc_layers: Vec<EncLayer>,
    enc_ln: LayerNorm,
    dec_pos: Vec<f32>,
    dec_layers: Vec<DecLayer>,
    dec_ln: LayerNorm,
    /// The output projection, tied to the token embedding (`[vocab, d]`).
    lm_head: Lin<'static>,
    /// Cross-attention keys and values held as bf16 (decoders below f16 precision).
    cross_bf16: bool,
    /// Whole encoder passes on the device ([`crate::gpu::whisper`]), made on first use.
    gpu: std::sync::Mutex<Option<Box<dyn crate::gpu::whisper::Session>>>,
    /// Whether the whole decoder runs on the device (checked on first use).
    dev_decodes: std::sync::OnceLock<bool>,
    /// Whether greedy steps chain on the device (checked on first use).
    dev_chains: std::sync::OnceLock<bool>,
    dec_prec: Precision,
}

/// Cross-attention keys or values, head-major (`[heads][n][dh]`, each head's rows contiguous):
/// f32, or bf16 to halve what each decoded token reads (1500 positions per layer).
enum Kv {
    F32(Vec<f32>),
    Bf16(Vec<u16>),
}

impl Kv {
    /// From position-major `[n][heads * dh]` projections.
    fn new(x: &[f32], n: usize, nh: usize, dh: usize, bf16: bool) -> Self {
        let d = nh * dh;
        if bf16 {
            let mut t = vec![0u16; n * d];
            for_chunks_u16(&mut t, n * dh, |h, r| {
                for p in 0..n {
                    for (o, &v) in r[p * dh..(p + 1) * dh].iter_mut().zip(&x[p * d + h * dh..p * d + (h + 1) * dh]) {
                        *o = half::bf16::from_f32(v).to_bits();
                    }
                }
            });
            Kv::Bf16(t)
        } else {
            let mut t = vec![0f32; n * d];
            for_chunks(&mut t, n * dh, true, |h, r| {
                for p in 0..n {
                    r[p * dh..(p + 1) * dh].copy_from_slice(&x[p * d + h * dh..p * d + (h + 1) * dh]);
                }
            });
            Kv::F32(t)
        }
    }

    /// `q . row` for row `r` (`dh` wide).
    #[inline]
    fn dot(&self, r: usize, dh: usize, q: &[f32]) -> f32 {
        match self {
            Kv::F32(v) => crate::kernels::dot(q, &v[r * dh..(r + 1) * dh]),
            Kv::Bf16(v) => crate::kernels::dot_bf16(&v[r * dh..(r + 1) * dh], q),
        }
    }

    /// `o += w * row` for row `r`.
    #[inline]
    fn axpy(&self, r: usize, dh: usize, w: f32, o: &mut [f32]) {
        match self {
            Kv::F32(v) => crate::kernels::axpy(o, w, &v[r * dh..(r + 1) * dh]),
            Kv::Bf16(v) => {
                for (y, &x) in o.iter_mut().zip(&v[r * dh..(r + 1) * dh]) {
                    *y += w * crate::kernels::bf16_to_f32(x);
                }
            }
        }
    }
}

/// `for_chunks` over u16 rows (parallel).
fn for_chunks_u16(x: &mut [u16], size: usize, f: impl Fn(usize, &mut [u16]) + Sync) {
    #[derive(Clone, Copy)]
    struct P(*mut u16);
    unsafe impl Send for P {}
    unsafe impl Sync for P {}
    impl P {
        fn get(self) -> *mut u16 {
            self.0
        }
    }
    let n = x.len();
    let p = P(x.as_mut_ptr());
    crate::pool::run(n.div_ceil(size), &|i| {
        let len = size.min(n - i * size);
        // SAFETY: chunks are disjoint and `x` outlives the call.
        f(i, unsafe { std::slice::from_raw_parts_mut(p.get().add(i * size), len) });
    });
}

/// Cross-attention keys and values of one decoder layer.
pub struct CrossLayer {
    k: Kv,
    v: Kv,
    pub n: usize,
    nh: usize,
    dh: usize,
}

/// Positions in one chunk of [`CrossLayer::attend`]: 30 s of audio (1500 positions) are 6
/// chunks, so one step's 20 heads are 120 tasks of 250 dot products.
const CROSS_CHUNK: usize = 256;

/// The chunks [`CrossLayer::attend`] reads `n` positions in: a function of `n` alone.
fn cross_chunks(n: usize) -> usize {
    n.div_ceil(CROSS_CHUNK).max(1)
}

impl CrossLayer {
    fn new(k: &[f32], v: &[f32], n: usize, nh: usize, dh: usize, bf16: bool) -> Self {
        Self {
            k: Kv::new(k, n, nh, dh, bf16),
            v: Kv::new(v, n, nh, dh, bf16),
            n,
            nh,
            dh,
        }
    }

    /// `q . key` of head `h` at position `p`.
    #[inline]
    fn score(&self, h: usize, p: usize, q: &[f32]) -> f32 {
        self.k.dot(h * self.n + p, self.dh, q)
    }

    /// Attention of `t` (pre-scaled) queries `[t][heads * dh]` over all positions into `out`.
    /// Positions are split into chunks so a single query keeps every thread busy; the chunks'
    /// partial softmax sums are merged at the end.
    ///
    /// The chunks are [`CROSS_CHUNK`] positions each, whatever the pool and however many
    /// queries come: the sum's order, and with it the result's last bits, is the audio
    /// length's alone. (Until December 2026 there were as many chunks as kept twice the
    /// pool's threads busy over the queries' rows, so that a transcript's log-probabilities,
    /// and a token within rounding of another, went by `--threads` and by how many
    /// hypotheses decoded together.)
    fn attend(&self, q: &[f32], t: usize, out: &mut [f32]) {
        let (nh, dh, n) = (self.nh, self.dh, self.n);
        let d = nh * dh;
        let rows = t * nh;
        let chunks = cross_chunks(n);
        let per = n.div_ceil(chunks);
        // Per task: max, sum, then dh weighted values.
        let stride = dh + 2;
        let mut part = vec![0f32; rows * chunks * stride];
        for_chunks(&mut part, stride, rows * chunks > 1, |task, slot| {
            let (row, c) = (task / chunks, task % chunks);
            let (ti, h) = (row / nh, row % nh);
            let (p0, p1) = (c * per, ((c + 1) * per).min(n));
            if p0 >= p1 {
                slot[0] = f32::NEG_INFINITY;
                return;
            }
            let qv = &q[ti * d + h * dh..ti * d + (h + 1) * dh];
            if let (Kv::Bf16(k), Kv::Bf16(v)) = (&self.k, &self.v) {
                // bf16 keys and values (the default): the same operations as below, with the
                // rows read in place.
                let span = (h * n + p0) * dh..(h * n + p1) * dh;
                let mut sc: Vec<f32> = k[span.clone()]
                    .chunks_exact(dh)
                    .map(|kr| crate::kernels::dot_bf16(kr, qv))
                    .collect();
                let m = sc.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut l = 0f32;
                for s in sc.iter_mut() {
                    *s = crate::kernels::fast_exp(*s - m);
                    l += *s;
                }
                let (head, o) = slot.split_at_mut(2);
                head[0] = m;
                head[1] = l;
                o.fill(0.0);
                for (vr, &w) in v[span].chunks_exact(dh).zip(&sc) {
                    for (y, &x) in o.iter_mut().zip(vr) {
                        *y += w * crate::kernels::bf16_to_f32(x);
                    }
                }
                return;
            }
            let mut sc: Vec<f32> = (p0..p1).map(|p| self.score(h, p, qv)).collect();
            let m = sc.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut l = 0f32;
            for s in sc.iter_mut() {
                *s = crate::kernels::fast_exp(*s - m);
                l += *s;
            }
            let (head, o) = slot.split_at_mut(2);
            head[0] = m;
            head[1] = l;
            o.fill(0.0);
            for (p, &w) in (p0..p1).zip(&sc) {
                self.v.axpy(h * n + p, dh, w, o);
            }
        });
        for row in 0..rows {
            let (ti, h) = (row / nh, row % nh);
            let slots = &part[row * chunks * stride..(row + 1) * chunks * stride];
            let m = slots.chunks(stride).map(|s| s[0]).fold(f32::NEG_INFINITY, f32::max);
            let o = &mut out[ti * d + h * dh..ti * d + (h + 1) * dh];
            o.fill(0.0);
            let mut l = 0f32;
            for s in slots.chunks(stride) {
                if s[0] == f32::NEG_INFINITY {
                    continue;
                }
                let w = (s[0] - m).exp();
                l += w * s[1];
                crate::kernels::axpy(o, w, &s[2..]);
            }
            crate::kernels::scale_inplace(o, 1.0 / l);
        }
    }
}

/// Cross-attention keys and values of one encoded window, per decoder layer: on the host, and
/// on the device when the window was encoded there for a device decoder (the host copy is then
/// made from the encoder output on first use, for word timestamps).
pub struct CrossKv {
    host: std::sync::OnceLock<Vec<CrossLayer>>,
    /// The encoder output while `host` is not made.
    enc: Vec<f32>,
    dev: Option<Box<dyn crate::gpu::whisper::DevMem>>,
    /// Encoder positions.
    pub n: usize,
}

impl CrossKv {
    /// The host keys and values of every decoder layer.
    pub fn layers(&self, m: &WhisperModel) -> &[CrossLayer] {
        self.host.get_or_init(|| m.cross_layers(&self.enc))
    }
}

/// The token rules of greedy steps chained on the device ([`WhisperModel::greedy_chain`]).
pub(crate) struct ChainRules {
    /// Per token: bit 0 suppressed, bit 1 suppressed as the first generated token.
    pub mask: Vec<u8>,
    pub timestamp_begin: u32,
    pub eot: u32,
    pub no_timestamps: u32,
    pub max_initial: Option<u32>,
}

/// The decoder's self-attention cache: on the host, or on the device for a sequence decoded
/// there (see [`WhisperModel::decode_step`]).
pub struct DecState {
    pub layers: Vec<LayerCache>,
    pub pos: usize,
    dev: Option<Box<dyn crate::gpu::whisper::DevMem>>,
}

impl Clone for DecState {
    fn clone(&self) -> Self {
        DecState {
            layers: self.layers.clone(),
            pos: self.pos,
            dev: self
                .dev
                .as_ref()
                .map(|d| d.duplicate(self.pos).expect("device memory for a copy of a decoder cache")),
        }
    }
}

impl DecState {
    pub fn truncate(&mut self, pos: usize) {
        for c in &mut self.layers {
            c.truncate(pos);
        }
        self.pos = self.pos.min(pos);
    }
}

/// The active backend's state of a matrix.
fn active_device_weight<'a>(l: &'a Lin<'static>, n_out: usize, n_in: usize) -> Option<&'a crate::gpu::DeviceWeight> {
    l.device_weight(n_out, n_in)
}

/// A projection as a device session takes it, its device state from `dev`.
fn device_lin<'a>(
    p: &'a Proj,
    n_in: usize,
    dev: &dyn Fn(&'a Lin<'static>, usize, usize) -> Option<&'a crate::gpu::DeviceWeight>,
) -> Option<crate::gpu::whisper::Lin<'a>> {
    Some(crate::gpu::whisper::Lin {
        w: p.w.as_ref(),
        dev: dev(&p.w, p.n_out, n_in)?,
        n_out: p.n_out,
        n_in,
        bias: p.b.as_deref(),
    })
}

/// A torch conv1d weight `[cout, cin, k]` rearranged into unfolded-row order `[cout][k][cin]`,
/// rows zero-padded to `n_in` columns.
fn conv_weight(w: &[f32], cout: usize, cin: usize, k: usize, n_in: usize) -> Vec<f32> {
    let mut r = vec![0f32; cout * n_in];
    for o in 0..cout {
        for i in 0..cin {
            for j in 0..k {
                r[o * n_in + j * cin + i] = w[(o * cin + i) * k + j];
            }
        }
    }
    r
}

impl WhisperModel {
    /// Loads the model; `enc` is the precision of the encoder's matrices, `dec` of the decoder's
    /// (including the tied embedding / output projection).
    pub fn load(cfg: WhisperConfig, files: &ModelFiles, enc: Precision, dec: Precision) -> Result<Self> {
        let d = cfg.d_model;
        let nm = cfg.num_mel_bins;
        // The conv stem stays at bf16 or better: it is not where the time goes.
        let conv_prec = match enc {
            Precision::Q8 | Precision::Q4 => Precision::Bf16,
            p => p,
        };
        let conv1_in = (3 * nm).next_multiple_of(32);
        let w1 = tensor(files, "model.encoder.conv1.weight", &[d, nm, 3])?;
        let conv1 = Proj {
            w: make_lin(&conv_weight(&w1, d, nm, 3, conv1_in), d, conv1_in, conv_prec)?,
            b: Some(tensor(files, "model.encoder.conv1.bias", &[d])?),
            n_out: d,
        };
        let w2 = tensor(files, "model.encoder.conv2.weight", &[d, d, 3])?;
        let conv2 = Proj {
            w: make_lin(&conv_weight(&w2, d, d, 3, 3 * d), d, 3 * d, conv_prec)?,
            b: Some(tensor(files, "model.encoder.conv2.bias", &[d])?),
            n_out: d,
        };
        let mut enc_layers = Vec::with_capacity(cfg.encoder_layers);
        for l in 0..cfg.encoder_layers {
            let p = format!("model.encoder.layers.{l}");
            enc_layers.push(EncLayer {
                ln1: LayerNorm::load(files, &format!("{p}.self_attn_layer_norm"), d)?,
                attn: Attn::load(files, &format!("{p}.self_attn"), d, enc)?,
                ln2: LayerNorm::load(files, &format!("{p}.final_layer_norm"), d)?,
                fc1: Proj::load(files, &format!("{p}.fc1"), cfg.encoder_ffn_dim, d, enc)?,
                fc2: Proj::load(files, &format!("{p}.fc2"), d, cfg.encoder_ffn_dim, enc)?,
            });
        }
        let mut dec_layers = Vec::with_capacity(cfg.decoder_layers);
        for l in 0..cfg.decoder_layers {
            let p = format!("model.decoder.layers.{l}");
            dec_layers.push(DecLayer {
                ln1: LayerNorm::load(files, &format!("{p}.self_attn_layer_norm"), d)?,
                self_attn: Attn::load(files, &format!("{p}.self_attn"), d, dec)?,
                ln_cross: LayerNorm::load(files, &format!("{p}.encoder_attn_layer_norm"), d)?,
                // The cross-attention keys and values run over 1500 encoder positions once per
                // window: the encoder's precision (and the GPU) suit them better.
                cross: Attn {
                    q: Proj::load(files, &format!("{p}.encoder_attn.q_proj"), d, d, dec)?,
                    k: Proj::load(files, &format!("{p}.encoder_attn.k_proj"), d, d, enc)?,
                    v: Proj::load(files, &format!("{p}.encoder_attn.v_proj"), d, d, enc)?,
                    o: Proj::load(files, &format!("{p}.encoder_attn.out_proj"), d, d, dec)?,
                },
                ln2: LayerNorm::load(files, &format!("{p}.final_layer_norm"), d)?,
                fc1: Proj::load(files, &format!("{p}.fc1"), cfg.decoder_ffn_dim, d, dec)?,
                fc2: Proj::load(files, &format!("{p}.fc2"), d, cfg.decoder_ffn_dim, dec)?,
            });
        }
        let head_name = if files.has("proj_out.weight") {
            "proj_out.weight"
        } else {
            "model.decoder.embed_tokens.weight"
        };
        let emb = tensor(files, head_name, &[cfg.vocab_size, d])?;
        let lm_head = make_lin(&emb, cfg.vocab_size, d, dec)?;
        drop(emb);
        Ok(Self {
            conv1,
            conv1_in,
            conv2,
            enc_pos: tensor(files, "model.encoder.embed_positions.weight", &[cfg.max_source_positions, d])?,
            enc_layers,
            enc_ln: LayerNorm::load(files, "model.encoder.layer_norm", d)?,
            dec_pos: tensor(files, "model.decoder.embed_positions.weight", &[cfg.max_target_positions, d])?,
            dec_layers,
            dec_ln: LayerNorm::load(files, "model.decoder.layer_norm", d)?,
            lm_head,
            cross_bf16: !matches!(dec, Precision::F32 | Precision::F16),
            gpu: std::sync::Mutex::new(None),
            dev_decodes: std::sync::OnceLock::new(),
            dev_chains: std::sync::OnceLock::new(),
            dec_prec: dec,
            cfg,
        })
    }

    /// Mel frames per window the encoder takes (two per output position).
    pub fn window_frames(&self) -> usize {
        2 * self.cfg.max_source_positions
    }

    /// Encodes one window of log-mel frames (`[window_frames, n_mels]`, time-major) into
    /// `[max_source_positions, d_model]`.
    pub fn encode(&self, mel: &[f32]) -> Vec<f32> {
        self.encode_stack(&[mel]).pop().unwrap()
    }

    /// Encodes several windows, each as [`WhisperModel::encode`] does and with the same result
    /// as encoding it alone. The windows go through the matmuls together (one GPU submission
    /// per product for all of them) when that changes no value: always on the CPU, whose kernels
    /// compute each row independently of the others, and on a GPU backend when it takes the same
    /// products for one window as for the stack. Attention stays per window.
    pub fn encode_batch(&self, mels: &[&[f32]]) -> Vec<Vec<f32>> {
        let mut out = Vec::with_capacity(mels.len());
        for group in mels.chunks(ENC_STACK) {
            if let Some(ys) = self.encode_device(group) {
                out.extend(ys);
                continue;
            }
            if group.len() > 1 && self.stackable(group.len()) {
                out.extend(self.encode_stack(group));
            } else {
                out.extend(group.iter().map(|m| self.encode(m)));
            }
        }
        out
    }

    /// The encoder over `mels` in one device session pass ([`crate::gpu::whisper`]), when the
    /// active backend has one and takes every layer.
    fn encode_device(&self, mels: &[&[f32]]) -> Option<Vec<Vec<f32>>> {
        let be = crate::gpu::active()?;
        if crate::gpu::exact() {
            return None;
        }
        let enc = self.device_encoder(&active_device_weight)?;
        let mut sess = self.gpu.lock().unwrap_or_else(|e| e.into_inner());
        if sess.is_none() {
            *sess = Some(be.whisper_session()?);
        }
        let mut out = vec![Vec::new(); mels.len()];
        sess.as_mut()?.encode(&enc, mels, &mut out, &[])?;
        Some(out)
    }

    /// The encoder as a device session takes it, each matrix's device state from `dev`.
    pub(crate) fn device_encoder<'a>(
        &'a self,
        dev: &dyn Fn(&'a Lin<'static>, usize, usize) -> Option<&'a crate::gpu::DeviceWeight>,
    ) -> Option<crate::gpu::whisper::Encoder<'a>> {
        use crate::gpu::whisper::{Encoder, Layer, Lin as DLin, Norm};
        let cfg = &self.cfg;
        let (d, f) = (cfg.d_model, cfg.encoder_ffn_dim);
        let lin = |p: &'a Proj, n_in: usize| -> Option<DLin<'a>> {
            Some(DLin {
                w: p.w.as_ref(),
                dev: dev(&p.w, p.n_out, n_in)?,
                n_out: p.n_out,
                n_in,
                bias: p.b.as_deref(),
            })
        };
        let norm = |l: &'a LayerNorm| Norm {
            w: l.weight(),
            b: l.bias(),
        };
        let layers = self
            .enc_layers
            .iter()
            .map(|l| {
                Some(Layer {
                    ln1: norm(&l.ln1),
                    q: lin(&l.attn.q, d)?,
                    k: lin(&l.attn.k, d)?,
                    v: lin(&l.attn.v, d)?,
                    o: lin(&l.attn.o, d)?,
                    ln2: norm(&l.ln2),
                    fc1: lin(&l.fc1, d)?,
                    fc2: lin(&l.fc2, f)?,
                })
            })
            .collect::<Option<Vec<_>>>()?;
        Some(Encoder {
            d,
            heads: cfg.encoder_attention_heads,
            ffn: f,
            n_mels: cfg.num_mel_bins,
            n: cfg.max_source_positions,
            conv1: lin(&self.conv1, self.conv1_in)?,
            conv2: lin(&self.conv2, 3 * d)?,
            pos: &self.enc_pos,
            layers,
            ln_post: norm(&self.enc_ln),
            eps: LN_EPS,
            half_attention: !crate::gpu::exact_attention(),
        })
    }

    /// Whether `b` windows stacked go through the same matmul paths as one window.
    fn stackable(&self, b: usize) -> bool {
        let Some(be) = crate::gpu::active() else {
            return true;
        };
        let cfg = &self.cfg;
        let (d, f, n) = (cfg.d_model, cfg.encoder_ffn_dim, cfg.max_source_positions);
        [(d, self.conv1_in, 2 * n), (d, 3 * d, n), (d, d, n), (f, d, n), (d, f, n)]
            .iter()
            .all(|&(n_out, n_in, t)| be.wants(n_out, n_in, t) == be.wants(n_out, n_in, b * t))
    }

    /// Every hidden state of the encoder for one window, as transformers' `output_hidden_states`:
    /// the embeddings (convolution stem plus positions), the residual stream after each layer but
    /// the last, and the last layer's output after the final layer norm (`encoder_layers + 1`
    /// states of `[max_source_positions, d_model]`). On the CPU kernels (or the backend's
    /// per-product offload), not the whole-pass device session.
    pub fn encode_hidden_states(&self, mel: &[f32]) -> Vec<Vec<f32>> {
        let mut states = Vec::with_capacity(self.enc_layers.len() + 1);
        let last = self.encode_stack_states(&[mel], Some(&mut states)).pop().unwrap();
        states.push(last);
        states
    }

    /// The encoder over `mels.len()` windows with their rows stacked in every matmul.
    fn encode_stack(&self, mels: &[&[f32]]) -> Vec<Vec<f32>> {
        self.encode_stack_states(mels, None)
    }

    /// [`Self::encode_stack`], also keeping the residual stream in front of every layer.
    fn encode_stack_states(&self, mels: &[&[f32]], mut states: Option<&mut Vec<Vec<f32>>>) -> Vec<Vec<f32>> {
        let cfg = &self.cfg;
        let (d, nm) = (cfg.d_model, cfg.num_mel_bins);
        let t = self.window_frames();
        let nb = mels.len();
        for mel in mels {
            assert_eq!(mel.len(), t * nm, "encoder input must be {t} frames of {nm} mels");
        }
        // conv1: kernel 3, padding 1, then GELU.
        let ph = crate::prof::phase(0, "enc conv");
        let k1 = self.conv1_in;
        let mut cols = vec![0f32; nb * t * k1];
        for_chunks(&mut cols, k1, true, |row, r| {
            let (mel, i) = (mels[row / t], row % t);
            for j in 0..3 {
                let src = i as isize + j as isize - 1;
                if src >= 0 && (src as usize) < t {
                    let s = src as usize;
                    r[j * nm..(j + 1) * nm].copy_from_slice(&mel[s * nm..(s + 1) * nm]);
                }
            }
        });
        let h = project_post(&[&self.conv1], k1, &cols, nb * t, Epi::Gelu).pop().unwrap();
        // conv2: kernel 3, stride 2, padding 1, then GELU and the positions.
        let n = cfg.max_source_positions;
        let mut cols = vec![0f32; nb * n * 3 * d];
        for_chunks(&mut cols, 3 * d, true, |row, r| {
            let (h, i) = (&h[row / n * t * d..], row % n);
            for j in 0..3 {
                let src = (2 * i) as isize + j as isize - 1;
                if src >= 0 && (src as usize) < t {
                    let s = src as usize;
                    r[j * d..(j + 1) * d].copy_from_slice(&h[s * d..(s + 1) * d]);
                }
            }
        });
        drop(h);
        let mut x = project(&[&self.conv2], 3 * d, &cols, nb * n).pop().unwrap();
        drop(cols);
        let pos = &self.enc_pos;
        for_chunks(&mut x, d, true, |row, r| {
            let i = row % n;
            for (v, p) in r.iter_mut().zip(&pos[i * d..(i + 1) * d]) {
                *v = gelu_erf(*v) + p;
            }
        });
        drop(ph);

        let nh = cfg.encoder_attention_heads;
        let dh = d / nh;
        let w = n * d;
        let mut hn = vec![0f32; nb * w];
        for layer in &self.enc_layers {
            if let Some(st) = states.as_deref_mut() {
                st.push(x.clone());
            }
            let ph = crate::prof::phase(1, "enc ln");
            hn.copy_from_slice(&x);
            layer.ln1.apply_rows(&mut hn, LN_EPS);
            drop(ph);
            let a = &layer.attn;
            let ph = crate::prof::phase(2, "enc qkv");
            let mut qkv = project_post(&[&a.q, &a.k, &a.v], d, &hn, nb * n, Epi::Plain);
            drop(ph);
            let (v, k, q) = (qkv.pop().unwrap(), qkv.pop().unwrap(), qkv.pop().unwrap());
            let ph = crate::prof::phase(3, "enc attn");
            let att = if nb == 1 {
                enc_attention(q, k, v, n, nh, dh)
            } else {
                let mut att = Vec::with_capacity(nb * w);
                for b in 0..nb {
                    let r = b * w..(b + 1) * w;
                    att.extend(enc_attention(
                        q[r.clone()].to_vec(),
                        k[r.clone()].to_vec(),
                        v[r].to_vec(),
                        n,
                        nh,
                        dh,
                    ));
                }
                att
            };
            drop(ph);
            let ph = crate::prof::phase(4, "enc o");
            project_post(&[&a.o], d, &att, nb * n, Epi::Residual(&mut x));
            drop(ph);

            let ph = crate::prof::phase(1, "enc ln");
            hn.copy_from_slice(&x);
            layer.ln2.apply_rows(&mut hn, LN_EPS);
            drop(ph);
            let ph = crate::prof::phase(6, "enc fc1");
            let f = project_post(&[&layer.fc1], d, &hn, nb * n, Epi::Gelu).pop().unwrap();
            drop(ph);
            let ph = crate::prof::phase(8, "enc fc2");
            project_post(&[&layer.fc2], cfg.encoder_ffn_dim, &f, nb * n, Epi::Residual(&mut x));
            drop(ph);
        }
        self.enc_ln.apply_rows(&mut x, LN_EPS);
        x.chunks(w).map(<[f32]>::to_vec).collect()
    }

    /// The cross-attention keys and values of every decoder layer for an encoded window.
    pub fn cross_kv(&self, enc: &[f32]) -> CrossKv {
        let host = std::sync::OnceLock::new();
        let _ = host.set(self.cross_layers(enc));
        CrossKv {
            host,
            enc: Vec::new(),
            dev: None,
            n: enc.len() / self.cfg.d_model,
        }
    }

    fn cross_layers(&self, enc: &[f32]) -> Vec<CrossLayer> {
        let d = self.cfg.d_model;
        let n = enc.len() / d;
        let nh = self.cfg.decoder_attention_heads;
        let ps: Vec<&Proj> = self.dec_layers.iter().flat_map(|l| [&l.cross.k, &l.cross.v]).collect();
        let ph = crate::prof::phase(9, "enc cross kv");
        let ys = project_post(&ps, d, enc, n, Epi::Plain);
        drop(ph);
        let _ph = crate::prof::phase(10, "enc cross pack");
        ys.chunks(2)
            .map(|kv| CrossLayer::new(&kv[0], &kv[1], n, nh, d / nh, self.cross_bf16))
            .collect()
    }

    /// Encodes windows (as [`WhisperModel::encode_batch`]) into their cross-attention keys and
    /// values: on the device when it runs the whole decoder there, else on the host.
    pub fn encode_cross(&self, mels: &[&[f32]]) -> Vec<CrossKv> {
        let mut out = Vec::with_capacity(mels.len());
        for group in mels.chunks(ENC_STACK) {
            if let Some(cs) = self.encode_device_cross(group) {
                out.extend(cs);
            } else {
                out.extend(self.encode_batch(group).iter().map(|e| self.cross_kv(e)));
            }
        }
        out
    }

    /// The encoder and every decoder layer's cross-attention keys and values on the device.
    fn encode_device_cross(&self, mels: &[&[f32]]) -> Option<Vec<CrossKv>> {
        let be = crate::gpu::active()?;
        if crate::gpu::exact() || !self.device_decodes() {
            return None;
        }
        let enc = self.device_encoder(&active_device_weight)?;
        let cross = self.device_cross_with(&active_device_weight)?;
        let d = self.cfg.d_model;
        let mut sess = self.gpu.lock().unwrap_or_else(|e| e.into_inner());
        if sess.is_none() {
            *sess = Some(be.whisper_session()?);
        }
        let mut outs = vec![Vec::new(); mels.len()];
        let mems = sess.as_mut()?.encode(&enc, mels, &mut outs, &cross)?;
        Some(
            outs.into_iter()
                .zip(mems)
                .map(|(e, m)| CrossKv {
                    host: std::sync::OnceLock::new(),
                    n: e.len() / d,
                    enc: e,
                    dev: Some(m),
                })
                .collect(),
        )
    }

    /// Every decoder layer's cross-attention key and value projections as a device session takes
    /// them, each matrix's device state from `dev`.
    pub(crate) fn device_cross_with<'a>(
        &'a self,
        dev: &dyn Fn(&'a Lin<'static>, usize, usize) -> Option<&'a crate::gpu::DeviceWeight>,
    ) -> Option<Vec<crate::gpu::whisper::CrossLin<'a>>> {
        let d = self.cfg.d_model;
        self.dec_layers
            .iter()
            .map(|l| {
                Some(crate::gpu::whisper::CrossLin {
                    k: device_lin(&l.cross.k, d, dev)?,
                    v: device_lin(&l.cross.v, d, dev)?,
                })
            })
            .collect()
    }

    /// The decoder as a device session takes it.
    fn device_decoder(&self) -> Option<crate::gpu::whisper::Decoder<'_>> {
        self.device_decoder_with(&active_device_weight)
    }

    /// [`WhisperModel::device_decoder`] with each matrix's device state from `dev`.
    pub(crate) fn device_decoder_with<'a>(
        &'a self,
        dev: &dyn Fn(&'a Lin<'static>, usize, usize) -> Option<&'a crate::gpu::DeviceWeight>,
    ) -> Option<crate::gpu::whisper::Decoder<'a>> {
        use crate::gpu::whisper::{DecLayer, Decoder, Norm};
        let cfg = &self.cfg;
        let (d, f) = (cfg.d_model, cfg.decoder_ffn_dim);
        let lin = |p: &'a Proj, n_in: usize| device_lin(p, n_in, dev);
        let norm = |l: &'a LayerNorm| Norm {
            w: l.weight(),
            b: l.bias(),
        };
        let layers = self
            .dec_layers
            .iter()
            .map(|l| {
                Some(DecLayer {
                    ln1: norm(&l.ln1),
                    q: lin(&l.self_attn.q, d)?,
                    k: lin(&l.self_attn.k, d)?,
                    v: lin(&l.self_attn.v, d)?,
                    o: lin(&l.self_attn.o, d)?,
                    ln_cross: norm(&l.ln_cross),
                    cq: lin(&l.cross.q, d)?,
                    co: lin(&l.cross.o, d)?,
                    ln2: norm(&l.ln2),
                    fc1: lin(&l.fc1, d)?,
                    fc2: lin(&l.fc2, f)?,
                })
            })
            .collect::<Option<Vec<_>>>()?;
        Some(Decoder {
            d,
            heads: cfg.decoder_attention_heads,
            ffn: f,
            vocab: cfg.vocab_size,
            max_pos: cfg.max_target_positions,
            layers,
            ln: norm(&self.dec_ln),
            head: crate::gpu::whisper::Lin {
                w: self.lm_head.as_ref(),
                dev: dev(&self.lm_head, cfg.vocab_size, d)?,
                n_out: cfg.vocab_size,
                n_in: d,
                bias: None,
            },
            eps: LN_EPS,
        })
    }

    /// Whether the decoder runs on the device (checked once).
    fn device_decodes(&self) -> bool {
        *self.dev_decodes.get_or_init(|| {
            let Some(be) = crate::gpu::active() else {
                return false;
            };
            if matches!(self.dec_prec, Precision::F32 | Precision::F16) {
                return false;
            }
            let Some(dec) = self.device_decoder() else {
                return false;
            };
            let mut sess = self.gpu.lock().unwrap_or_else(|e| e.into_inner());
            if sess.is_none() {
                match be.whisper_session() {
                    Some(s) => *sess = Some(s),
                    None => return false,
                }
            }
            sess.as_ref().is_some_and(|s| s.decodes(&dec))
        })
    }

    /// Whether greedy steps of a sequence in state `st` chain on the device
    /// (`WhisperModel::greedy_chain`).
    pub fn chains(&self, st: &DecState) -> bool {
        st.dev.is_some()
            && *self.dev_chains.get_or_init(|| {
                let Some(dec) = self.device_decoder() else {
                    return false;
                };
                let sess = self.gpu.lock().unwrap_or_else(|e| e.into_inner());
                sess.as_ref().is_some_and(|s| s.chains(&dec))
            })
    }

    /// `steps` greedy steps of each sequence chained on the device: sequence `i` (its state, its
    /// window, the tokens generated so far, the last of which it decodes next, whether timestamps
    /// apply) gets `steps` (token, log-probability) pairs at `[i * steps..]`, each chosen from the
    /// logits after the one before as [`super::decode`] chooses greedily (the rules of `rules`).
    /// The states' positions are left as they were: the caller moves them by the tokens it keeps.
    pub(crate) fn greedy_chain(
        &self,
        seqs: &[(&DecState, &CrossKv, &[u32], bool)],
        rules: &ChainRules,
        steps: usize,
    ) -> Option<Vec<(u32, f32)>> {
        let dec = self.device_decoder()?;
        let g = crate::gpu::whisper::Greedy {
            embed_scale: if self.cfg.scale_embedding {
                (self.cfg.d_model as f32).sqrt()
            } else {
                1.0
            },
            pos: &self.dec_pos,
            mask: &rules.mask,
            timestamp_begin: rules.timestamp_begin,
            eot: rules.eot,
            no_timestamps: rules.no_timestamps,
            max_initial: rules.max_initial,
        };
        let rows = seqs
            .iter()
            .map(|(st, cross, tokens, ts)| {
                Some(crate::gpu::whisper::ChainRow {
                    kv: st.dev.as_deref()?,
                    cross: cross.dev.as_deref()?,
                    tokens,
                    pos: st.pos,
                    timestamps: *ts,
                })
            })
            .collect::<Option<Vec<_>>>()?;
        let mut out = vec![(0u32, 0f32); seqs.len() * steps];
        let mut sess = self.gpu.lock().unwrap_or_else(|e| e.into_inner());
        sess.as_mut()?.greedy(&dec, &g, &rows, steps, &mut out).then_some(out)
    }

    /// The decoder's learned positions (`[max_target_positions, d_model]`).
    #[cfg(all(test, feature = "gpu", target_os = "macos", target_arch = "aarch64"))]
    pub(crate) fn dec_positions(&self) -> &[f32] {
        &self.dec_pos
    }

    /// The input row of token `tok` at position `pos`: its embedding and the position's.
    pub(crate) fn embed_row(&self, tok: u32, pos: usize, r: &mut [f32]) {
        let d = self.cfg.d_model;
        lin_row(&self.lm_head, d, tok as usize, r);
        if self.cfg.scale_embedding {
            crate::kernels::scale_inplace(r, (d as f32).sqrt());
        }
        crate::kernels::add_inplace(r, &self.dec_pos[pos * d..(pos + 1) * d]);
    }

    /// A device decoder pass: sequence `i` takes `tokens[i]` (consecutive rows) after the
    /// positions of `sts[i]`, over `cross[i]`; returns the logits of rows `want`. None when the
    /// device failed (the states are as they were).
    fn decode_device(&self, tokens: &[&[u32]], sts: &mut [&mut DecState], cross: &[&CrossKv], want: &[usize]) -> Option<Vec<f32>> {
        let d = self.cfg.d_model;
        let dec = self.device_decoder()?;
        let mut sess = self.gpu.lock().unwrap_or_else(|e| e.into_inner());
        let s = sess.as_mut()?;
        for st in sts.iter_mut() {
            if st.dev.is_none() {
                st.dev = Some(s.new_kv(&dec)?);
            }
        }
        let t: usize = tokens.iter().map(|x| x.len()).sum();
        let mut x = vec![0f32; t * d];
        let mut meta = Vec::with_capacity(t);
        for (i, toks) in tokens.iter().enumerate() {
            for (j, &tok) in toks.iter().enumerate() {
                let p = sts[i].pos + j;
                if p >= self.cfg.max_target_positions {
                    return None;
                }
                let r = meta.len();
                self.embed_row(tok, p, &mut x[r * d..(r + 1) * d]);
                meta.push((i, p));
            }
        }
        let rows: Vec<crate::gpu::whisper::Row> = meta
            .iter()
            .enumerate()
            .map(|(r, &(i, pos))| {
                Some(crate::gpu::whisper::Row {
                    x: &x[r * d..(r + 1) * d],
                    pos,
                    kv: sts[i].dev.as_deref()?,
                    cross: cross[i].dev.as_deref()?,
                })
            })
            .collect::<Option<Vec<_>>>()?;
        let mut logits = vec![0f32; want.len() * self.cfg.vocab_size];
        if !s.decode(&dec, &rows, want, &mut logits) {
            return None;
        }
        drop(rows);
        for (st, toks) in sts.iter_mut().zip(tokens) {
            st.pos += toks.len();
        }
        Some(logits)
    }

    /// Runs `tokens` through the decoder after the cached positions of `st` and returns the
    /// logits of rows `want` (`[want.len(), vocab]`): on the device for a state decoded there
    /// or a new state over device keys and values, else as [`WhisperModel::decode`] then
    /// [`WhisperModel::logits`].
    pub fn prompt_logits(&self, tokens: &[u32], st: &mut DecState, cross: &CrossKv, want: &[usize]) -> Vec<f32> {
        if (st.dev.is_some() || (st.pos == 0 && cross.dev.is_some())) && self.device_decodes() {
            if let Some(l) = self.decode_device(&[tokens], &mut [&mut *st], &[cross], want) {
                return l;
            }
            assert!(st.pos == 0 || st.dev.is_none(), "the device decoder failed mid-sequence");
            st.dev = None;
        }
        let d = self.cfg.d_model;
        let h = self.decode(tokens, st, cross);
        let rows: Vec<f32> = want.iter().flat_map(|&w| h[w * d..(w + 1) * d].iter().copied()).collect();
        self.logits(&rows)
    }

    pub fn new_state(&self) -> DecState {
        let nh = self.cfg.decoder_attention_heads;
        let hd = self.cfg.d_model / nh;
        DecState {
            layers: (0..self.cfg.decoder_layers).map(|_| LayerCache::new(nh, hd)).collect(),
            pos: 0,
            dev: None,
        }
    }

    /// Runs `tokens` through the decoder after the cached positions; returns the final
    /// (normalized) hidden states `[tokens.len(), d_model]`.
    pub fn decode(&self, tokens: &[u32], st: &mut DecState, cross: &CrossKv) -> Vec<f32> {
        let cfg = &self.cfg;
        let d = cfg.d_model;
        let t = tokens.len();
        assert!(
            st.pos + t <= cfg.max_target_positions,
            "decoder context of {} exceeded",
            cfg.max_target_positions
        );
        let nh = cfg.decoder_attention_heads;
        let dh = d / nh;
        let scale = (dh as f32).powf(-0.5);
        let mut x = vec![0f32; t * d];
        for (i, &tok) in tokens.iter().enumerate() {
            let r = &mut x[i * d..(i + 1) * d];
            lin_row(&self.lm_head, d, tok as usize, r);
            if cfg.scale_embedding {
                crate::kernels::scale_inplace(r, (d as f32).sqrt());
            }
            crate::kernels::add_inplace(r, &self.dec_pos[(st.pos + i) * d..(st.pos + i + 1) * d]);
        }
        let mut hn = vec![0f32; t * d];
        let mut att = vec![0f32; t * d];
        for (l, layer) in self.dec_layers.iter().enumerate() {
            // Causal self-attention.
            hn.copy_from_slice(&x);
            layer.ln1.apply_rows(&mut hn, LN_EPS);
            let a = &layer.self_attn;
            let mut qkv = project(&[&a.q, &a.k, &a.v], d, &hn, t);
            let (v, k, mut q) = (qkv.pop().unwrap(), qkv.pop().unwrap(), qkv.pop().unwrap());
            crate::kernels::scale_inplace(&mut q, scale);
            st.layers[l].push(&k, &v, t);
            attention_masked(&q, &st.layers[l], nh, t, st.pos, None, true, &mut att);
            let o = project(&[&a.o], d, &att, t).pop().unwrap();
            crate::kernels::add_inplace(&mut x, &o);

            // Cross-attention over the encoder output.
            hn.copy_from_slice(&x);
            layer.ln_cross.apply_rows(&mut hn, LN_EPS);
            let c = &layer.cross;
            let mut q = project(&[&c.q], d, &hn, t).pop().unwrap();
            crate::kernels::scale_inplace(&mut q, scale);
            cross.layers(self)[l].attend(&q, t, &mut att);
            let o = project(&[&c.o], d, &att, t).pop().unwrap();
            crate::kernels::add_inplace(&mut x, &o);

            // Feed-forward.
            hn.copy_from_slice(&x);
            layer.ln2.apply_rows(&mut hn, LN_EPS);
            let mut f = project(&[&layer.fc1], d, &hn, t).pop().unwrap();
            gelu_inplace(&mut f);
            let o = project(&[&layer.fc2], cfg.decoder_ffn_dim, &f, t).pop().unwrap();
            crate::kernels::add_inplace(&mut x, &o);
        }
        st.pos += t;
        self.dec_ln.apply_rows(&mut x, LN_EPS);
        x
    }

    /// Logits `[rows, vocab]` of hidden-state rows (from [`WhisperModel::decode`]).
    pub fn logits(&self, h: &[f32]) -> Vec<f32> {
        let d = self.cfg.d_model;
        let rows = h.len() / d;
        let v = self.cfg.vocab_size;
        let mut y = vec![0f32; rows * v];
        linear_multi(&mut [(&self.lm_head, v, &mut y[..])], d, h, rows);
        y
    }

    /// One decoding step of several sequences at once: sequence `i` takes `tokens[i]` after its
    /// cached positions, over its own encoder window. Returns the logits `[tokens.len(), vocab]`.
    /// The sequences share the decoder's matmuls [`STEP_ROWS`] at a time, and each gets the bits
    /// that `decode` and `logits` give it alone.
    pub fn decode_step(&self, tokens: &[u32], sts: &mut [&mut DecState], cross: &[&CrossKv]) -> Vec<f32> {
        assert!(tokens.len() == sts.len() && tokens.len() == cross.len());
        let d = self.cfg.d_model;
        let v = self.cfg.vocab_size;
        if sts.iter().any(|s| s.dev.is_some()) {
            // Sequences decoded on the device stay there; the others run on the host.
            let (on, off): (Vec<usize>, Vec<usize>) = (0..sts.len()).partition(|&i| sts[i].dev.is_some());
            let mut out = vec![0f32; tokens.len() * v];
            let toks: Vec<&[u32]> = on.iter().map(|&i| std::slice::from_ref(&tokens[i])).collect();
            let cr: Vec<&CrossKv> = on.iter().map(|&i| cross[i]).collect();
            let want: Vec<usize> = (0..on.len()).collect();
            let logits = {
                let mut refs: Vec<&mut DecState> = Vec::with_capacity(on.len());
                let mut rest: Vec<&mut DecState> = Vec::with_capacity(off.len());
                for (i, s) in sts.iter_mut().enumerate() {
                    if on.binary_search(&i).is_ok() {
                        refs.push(s);
                    } else {
                        rest.push(s);
                    }
                }
                let l = self
                    .decode_device(&toks, &mut refs, &cr, &want)
                    .expect("the device decoder failed mid-sequence");
                if !off.is_empty() {
                    let t2: Vec<u32> = off.iter().map(|&i| tokens[i]).collect();
                    let c2: Vec<&CrossKv> = off.iter().map(|&i| cross[i]).collect();
                    let l2 = self.decode_step(&t2, &mut rest, &c2);
                    for (k, &i) in off.iter().enumerate() {
                        out[i * v..(i + 1) * v].copy_from_slice(&l2[k * v..(k + 1) * v]);
                    }
                }
                l
            };
            for (k, &i) in on.iter().enumerate() {
                out[i * v..(i + 1) * v].copy_from_slice(&logits[k * v..(k + 1) * v]);
            }
            return out;
        }
        let mut out = vec![0f32; tokens.len() * v];
        let mut r0 = 0;
        // A step on the decode threads (`pool::decode_threads`: all but two from 12 on), as an
        // LLM's: large-v3 on an 18-core M5 Max decoded ~3% faster on 16 than on 18.
        let _decode = crate::pool::decode_scope();
        for st in sts.chunks_mut(STEP_ROWS) {
            let r1 = r0 + st.len();
            let h = self.decode_rows(&tokens[r0..r1], st, &cross[r0..r1]);
            let _ph = crate::prof::phase(22, "whisper head");
            linear_multi(&mut [(&self.lm_head, v, &mut out[r0 * v..r1 * v])], d, &h, r1 - r0);
            r0 = r1;
        }
        out
    }

    /// The decoder over one new token of each of up to [`STEP_ROWS`] sequences: the rows share
    /// the matmuls, attention runs per sequence over its own caches. Returns the final hidden
    /// states `[rows, d_model]`.
    fn decode_rows(&self, tokens: &[u32], sts: &mut [&mut DecState], cross: &[&CrossKv]) -> Vec<f32> {
        let cfg = &self.cfg;
        let d = cfg.d_model;
        let t = tokens.len();
        debug_assert!(t <= STEP_ROWS);
        let nh = cfg.decoder_attention_heads;
        let dh = d / nh;
        let scale = (dh as f32).powf(-0.5);
        let mut x = vec![0f32; t * d];
        for (i, &tok) in tokens.iter().enumerate() {
            let pos = sts[i].pos;
            assert!(
                pos < cfg.max_target_positions,
                "decoder context of {} exceeded",
                cfg.max_target_positions
            );
            let r = &mut x[i * d..(i + 1) * d];
            lin_row(&self.lm_head, d, tok as usize, r);
            if cfg.scale_embedding {
                crate::kernels::scale_inplace(r, (d as f32).sqrt());
            }
            crate::kernels::add_inplace(r, &self.dec_pos[pos * d..(pos + 1) * d]);
        }
        let mut hn = vec![0f32; t * d];
        let mut att = vec![0f32; t * d];
        for (l, layer) in self.dec_layers.iter().enumerate() {
            hn.copy_from_slice(&x);
            layer.ln1.apply_rows(&mut hn, LN_EPS);
            let a = &layer.self_attn;
            let ph = crate::prof::phase(14, "whisper qkv");
            let mut qkv = project_post(&[&a.q, &a.k, &a.v], d, &hn, t, Epi::Plain);
            drop(ph);
            let ph = crate::prof::phase(15, "whisper self-att");
            let (v, k, mut q) = (qkv.pop().unwrap(), qkv.pop().unwrap(), qkv.pop().unwrap());
            crate::kernels::scale_inplace(&mut q, scale);
            for (i, st) in sts.iter_mut().enumerate() {
                let r = i * d..(i + 1) * d;
                st.layers[l].push(&k[r.clone()], &v[r.clone()], 1);
                attention_masked(&q[r.clone()], &st.layers[l], nh, 1, st.pos, None, true, &mut att[r]);
            }
            drop(ph);
            let ph = crate::prof::phase(16, "whisper o");
            project_post(&[&a.o], d, &att, t, Epi::Residual(&mut x));
            drop(ph);

            hn.copy_from_slice(&x);
            layer.ln_cross.apply_rows(&mut hn, LN_EPS);
            let c = &layer.cross;
            let ph = crate::prof::phase(17, "whisper cross q");
            let mut q = project_post(&[&c.q], d, &hn, t, Epi::Plain).pop().unwrap();
            drop(ph);
            let ph = crate::prof::phase(18, "whisper cross-att");
            crate::kernels::scale_inplace(&mut q, scale);
            for (i, cr) in cross.iter().enumerate() {
                let r = i * d..(i + 1) * d;
                cr.layers(self)[l].attend(&q[r.clone()], 1, &mut att[r]);
            }
            drop(ph);
            let ph = crate::prof::phase(19, "whisper cross o");
            project_post(&[&c.o], d, &att, t, Epi::Residual(&mut x));
            drop(ph);

            hn.copy_from_slice(&x);
            layer.ln2.apply_rows(&mut hn, LN_EPS);
            let ph = crate::prof::phase(20, "whisper fc1");
            let f = project_post(&[&layer.fc1], d, &hn, t, Epi::Gelu).pop().unwrap();
            drop(ph);
            let ph = crate::prof::phase(21, "whisper fc2");
            project_post(&[&layer.fc2], cfg.decoder_ffn_dim, &f, t, Epi::Residual(&mut x));
            drop(ph);
        }
        for st in sts.iter_mut() {
            st.pos += 1;
        }
        self.dec_ln.apply_rows(&mut x, LN_EPS);
        x
    }

    /// Scaled cross-attention scores (`q . k / sqrt(dh)`, before the softmax) of the given
    /// `(layer, head)` pairs for every token of `tokens`, run from an empty cache:
    /// `[heads.len()][tokens.len()][source positions]`. For word-level timestamps.
    pub fn cross_attention_weights(&self, tokens: &[u32], cross: &CrossKv, heads: &[(usize, usize)]) -> Vec<Vec<f32>> {
        let cfg = &self.cfg;
        let d = cfg.d_model;
        let t = tokens.len();
        let nh = cfg.decoder_attention_heads;
        let dh = d / nh;
        let scale = (dh as f32).powf(-0.5);
        let n_src = cross.n;
        let last = heads.iter().map(|h| h.0).max().unwrap_or(0);
        let mut out = vec![Vec::new(); heads.len()];
        let mut st = self.new_state();
        let mut x = vec![0f32; t * d];
        for (i, &tok) in tokens.iter().enumerate() {
            let r = &mut x[i * d..(i + 1) * d];
            lin_row(&self.lm_head, d, tok as usize, r);
            crate::kernels::add_inplace(r, &self.dec_pos[i * d..(i + 1) * d]);
        }
        let mut hn = vec![0f32; t * d];
        let mut att = vec![0f32; t * d];
        for (l, layer) in self.dec_layers.iter().enumerate().take(last + 1) {
            hn.copy_from_slice(&x);
            layer.ln1.apply_rows(&mut hn, LN_EPS);
            let a = &layer.self_attn;
            let mut qkv = project(&[&a.q, &a.k, &a.v], d, &hn, t);
            let (v, k, mut q) = (qkv.pop().unwrap(), qkv.pop().unwrap(), qkv.pop().unwrap());
            crate::kernels::scale_inplace(&mut q, scale);
            st.layers[l].push(&k, &v, t);
            attention_masked(&q, &st.layers[l], nh, t, 0, None, true, &mut att);
            let o = project(&[&a.o], d, &att, t).pop().unwrap();
            crate::kernels::add_inplace(&mut x, &o);

            hn.copy_from_slice(&x);
            layer.ln_cross.apply_rows(&mut hn, LN_EPS);
            let c = &layer.cross;
            let mut q = project(&[&c.q], d, &hn, t).pop().unwrap();
            crate::kernels::scale_inplace(&mut q, scale);
            let kv = &cross.layers(self)[l];
            for (hi, &(hl, hh)) in heads.iter().enumerate() {
                if hl != l {
                    continue;
                }
                let mut w = vec![0f32; t * n_src];
                for_chunks(&mut w, n_src, t > 1, |i, row| {
                    let qv = &q[i * d + hh * dh..i * d + (hh + 1) * dh];
                    for (s, r) in row.iter_mut().enumerate() {
                        *r = kv.score(hh, s, qv);
                    }
                });
                out[hi] = w;
            }
            if l == last {
                break;
            }
            kv.attend(&q, t, &mut att);
            let o = project(&[&c.o], d, &att, t).pop().unwrap();
            crate::kernels::add_inplace(&mut x, &o);

            hn.copy_from_slice(&x);
            layer.ln2.apply_rows(&mut hn, LN_EPS);
            let mut f = project(&[&layer.fc1], d, &hn, t).pop().unwrap();
            gelu_inplace(&mut f);
            let o = project(&[&layer.fc2], cfg.decoder_ffn_dim, &f, t).pop().unwrap();
            crate::kernels::add_inplace(&mut x, &o);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rand(n: usize, seed: u64) -> Vec<f32> {
        let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                ((s >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 0.4
            })
            .collect()
    }

    /// The cross attention of a query: the same bits whatever the pool's threads and however
    /// many queries come with it (one hypothesis or five, a prompt's tokens at once), over
    /// 30 s of audio, a short clip and one under a chunk, with bf16 and f32 keys.
    #[test]
    fn cross_attention_does_not_depend_on_the_threads_or_the_batch() {
        let (nh, dh) = (6usize, 64usize);
        let d = nh * dh;
        for (n, bf16) in [(1500usize, true), (1500, false), (700, true), (130, true)] {
            let k: Vec<f32> = rand(n * d, 3).iter().map(|v| v * 4.0).collect();
            let v = rand(n * d, 4);
            let layer = CrossLayer::new(&k, &v, n, nh, dh, bf16);
            let q: Vec<f32> = rand(5 * d, 5).iter().map(|v| v * 3.0).collect();
            let bits = |t: usize| {
                let mut out = vec![0f32; t * d];
                layer.attend(&q[..t * d], t, &mut out);
                out.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            };
            crate::pool::init(1);
            let want = bits(5);
            assert!(want.iter().any(|&b| f32::from_bits(b) != 0.0));
            for threads in [1usize, 2, 3, 7, 16, 40] {
                crate::pool::init(threads);
                assert_eq!(bits(5), want, "{n} positions, {threads} threads");
                assert_eq!(bits(1), want[..d], "{n} positions, {threads} threads, one query");
                assert_eq!(bits(2), want[..2 * d], "{n} positions, {threads} threads, two queries");
            }
        }
        assert_eq!(
            (
                cross_chunks(0),
                cross_chunks(1),
                cross_chunks(256),
                cross_chunks(257),
                cross_chunks(1500)
            ),
            (1, 1, 1, 2, 6)
        );
    }

    /// Batching relies on a row of a matmul not depending on the rows computed with it: up to
    /// `STEP_ROWS` rows for decoding steps, any number of whole windows for the encoder.
    #[test]
    fn matmul_rows_do_not_depend_on_the_batch() {
        let (n_out, n_in) = (200, 96);
        let w = rand(n_out * n_in, 1);
        for p in [Precision::F32, Precision::F16, Precision::Bf16, Precision::Q8, Precision::Q4] {
            let l = make_lin(&w, n_out, n_in, p).unwrap();
            let run = |x: &[f32], t: usize| {
                let mut y = vec![0f32; t * n_out];
                linear_multi(&mut [(&l, n_out, &mut y[..])], n_in, x, t);
                y
            };
            // Decoding steps: each row alone against 2..=STEP_ROWS rows together.
            let x = rand(STEP_ROWS * n_in, 2);
            let alone: Vec<f32> = (0..STEP_ROWS).flat_map(|r| run(&x[r * n_in..(r + 1) * n_in], 1)).collect();
            for t in 2..=STEP_ROWS {
                assert!(
                    run(&x[..t * n_in], t) == alone[..t * n_out],
                    "{p:?}: {t} rows differ from single rows"
                );
            }
            // Encoder: windows of 150 rows (not a multiple of the 8-row tiles), alone and stacked.
            let win = 150;
            let x = rand(3 * win * n_in, 3);
            let alone: Vec<f32> = (0..3).flat_map(|b| run(&x[b * win * n_in..(b + 1) * win * n_in], win)).collect();
            assert!(run(&x, 3 * win) == alone, "{p:?}: stacked windows differ from single windows");
        }
    }
}
