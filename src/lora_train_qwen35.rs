//! The LoRA trainer's passes for the hybrid models of the Qwen path: Qwen3.5 / 3.6 / 3.8 (Gated
//! DeltaNet layers interleaved with gated full attention, zero-centred RMSNorm), with dense SiLU
//! MLPs or mixtures of experts (`qwen3_5_moe`), from safetensors or GGUF files: the class
//! [`super::Trainer`] does not cover.
//!
//! As there, the backward is written out by hand and only the adapter's matrices get gradients
//! (targets: [`super::QWEN35_TARGETS`], [`super::QWEN35_MOE_TARGETS`]). Per layer it goes through
//! - the MLP and the norms, as the dense trainer, or the mixture of experts (`moe`);
//! - gated attention: the output gate (a sigmoid of the query projection's second half per
//!   head), causal attention with grouped key / value heads, partial RoPE, per-head query / key
//!   norms;
//! - the Gated DeltaNet mixer: the gated RMSNorm (`norm(o) * w * silu(z)`), the delta rule
//!   (`S <- g S; delta = beta (v - S^T k); S <- S + k delta^T; o = S^T q`, per value head), the
//!   L2 normalization of the queries and keys, `beta = sigmoid(b)`, the decay
//!   `g = exp(-exp(A_log) softplus(a + dt_bias))`, the SiLU and the causal depthwise convolution.
//!
//! Memory: the forward keeps only the residual entering each layer from the lowest adapted one
//! (gradient checkpointing per layer); the backward runs each layer again from it to rebuild
//! what its gradient reads, one layer at a time. The delta rule's backward keeps the state every
//! [`CHUNK`] tokens and rebuilds the states between from there, a chunk at a time, so a layer's
//! states are never all held (they are `hdk x hdv` floats per value head and token: 2 MB a token
//! for Qwen3.5-4B).
//!
//! Precision: f32 on the CPU, the frozen matmuls through the inference kernels, the backward
//! through transposed copies of the frozen weights ([`super::transpose`]), as the dense trainer.

use super::*;
use crate::qwen::{Attn, Gdn};

#[path = "lora_train_moe.rs"]
mod moe;

/// Tokens between the delta rule states the backward keeps (fewer in tests, for sequences over
/// several chunks).
const CHUNK: usize = if cfg!(test) { 8 } else { 64 };

/// The most bytes of layer records an episode's forward keeps for the backward: an eighth of the
/// machine's memory, within 1-16 GB (4 GB when it is unknown), or `OXINFER_TRAIN_RECORD_GB`;
/// longer episodes run each layer again in the backward instead.
fn record_budget() -> usize {
    static B: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *B.get_or_init(|| {
        let auto = crate::platform::total_memory().map_or(4e9, |m| (m as f64 / 8.0).clamp(1e9, 16e9));
        let gb = std::env::var("OXINFER_TRAIN_RECORD_GB").ok().and_then(|v| v.parse::<f64>().ok());
        gb.map_or(auto, |g| g.max(0.0) * 1e9) as usize
    })
}

/// The backward of a layer's adapted target: `(slot, input, output gradient, input gradient)`.
type Back<'b> = dyn Fn(usize, &[f32], &[f32], Option<&mut [f32]>) + 'b;

/// A layer's adapter as its forward reads it: the rank, the scale and the module of each target.
type Lora<'f, 'x> = (usize, f32, &'f dyn Fn(usize) -> Option<&'x Module>);

/// Wall time per part of the passes, printed when a trainer is dropped with
/// `OXINFER_TRAIN_PROF` set.
mod timing {
    use std::sync::atomic::{AtomicU64, Ordering};
    pub(super) const NAMES: [&str; 8] = [
        "forward",
        "head",
        "forward again",
        "MLP backward",
        "mixer backward, all",
        " of which attention",
        " of which DeltaNet rule",
        " of which norms, conv",
    ];
    static NANOS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
    pub(super) struct Span(usize, crate::clock::Instant);
    pub(super) fn span(i: usize) -> Span {
        Span(i, crate::clock::Instant::now())
    }
    impl Drop for Span {
        fn drop(&mut self) {
            NANOS[self.0].fetch_add(self.1.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
    }
    pub(super) fn report() {
        // (The last three are parts of the fifth.)
        let total: u64 = NANOS[..5].iter().map(|n| n.load(Ordering::Relaxed)).sum();
        for (n, a) in NAMES.iter().zip(&NANOS) {
            let v = a.load(Ordering::Relaxed);
            eprintln!(
                "[train prof] {n:<24} {:>8.2} s {:>5.1}%",
                v as f64 * 1e-9,
                v as f64 * 100.0 / total.max(1) as f64
            );
        }
    }
}

impl Drop for Hybrid<'_, '_> {
    fn drop(&mut self) {
        if std::env::var_os("OXINFER_TRAIN_PROF").is_some() {
            timing::report();
        }
    }
}

/// The transposed frozen weights of a layer's mixer.
// Built once per layer, and one record at a time: the size difference is irrelevant.
#[allow(clippy::large_enum_variant)]
enum MixT {
    Attn {
        /// Query (with its gate rows), key, value: None in the lowest adapted layer.
        qkv: Option<[Lin<'static>; 3]>,
        o: Lin<'static>,
    },
    Gdn {
        /// `in_proj_qkv`, `in_proj_z`, `in_proj_b`, `in_proj_a`: None in the lowest adapted layer.
        ins: Option<[Lin<'static>; 4]>,
        out: Lin<'static>,
    },
}

struct LayerT {
    mix: MixT,
    ffn: FfnT,
}

/// The transposed frozen weights of a layer's MLP: a dense one's, or a MoE's shared expert's
/// (`gate`, `up`, `down`; the routed experts are read as stored, [`moe::backward`]).
enum FfnT {
    Dense {
        gate: Lin<'static>,
        up: Lin<'static>,
        down: Lin<'static>,
    },
    Moe {
        shared: Option<[Lin<'static>; 3]>,
    },
}

impl FfnT {
    fn bytes(&self) -> usize {
        match self {
            FfnT::Dense { gate, up, down } => gate.bytes() + up.bytes() + down.bytes(),
            FfnT::Moe { shared } => shared.iter().flatten().map(|l| l.bytes()).sum(),
        }
    }
}

/// What the backward of a layer's MLP reads: a dense one's gate and up outputs and activation, or
/// a MoE's record.
enum FfnRec {
    Dense { g: Vec<f32>, u: Vec<f32>, act: Vec<f32> },
    Moe(Box<moe::MoeRec>),
}

/// What the backward of a full-attention mixer reads.
struct AttnRec {
    /// The query projection (queries and gates interleaved per head) and the keys before norms.
    qg: Vec<f32>,
    kraw: Vec<f32>,
    /// The queries as attended with (normed, rotated, scaled).
    q: Vec<f32>,
    /// The keys (normed, rotated) and values.
    cache: LayerCache,
    /// Attention's output before the gate, and after it (the output projection's input).
    att_pre: Vec<f32>,
    att: Vec<f32>,
}

/// What the backward of a Gated DeltaNet mixer reads.
struct GdnRec {
    /// The `in_proj_qkv` output (the convolution's input), the convolution's output before and
    /// after the SiLU.
    qkv: Vec<f32>,
    pre: Vec<f32>,
    c: Vec<f32>,
    z: Vec<f32>,
    b: Vec<f32>,
    a: Vec<f32>,
    /// The delta rule's output, and after the gated norm (the output projection's input).
    o: Vec<f32>,
    o_n: Vec<f32>,
    /// The states before tokens `0, CHUNK, 2 CHUNK, ...`: `[chunk][head][hdk * hdv]`.
    states: Vec<f32>,
}

#[allow(clippy::large_enum_variant)]
enum MixRec {
    Attn(AttnRec),
    Gdn(GdnRec),
}

/// What the backward of one layer reads (the layer's input is kept apart).
struct Rec {
    hn: Vec<f32>,
    mix: MixRec,
    x_mid: Vec<f32>,
    hn2: Vec<f32>,
    ffn: FfnRec,
    /// `A x` of each adapted target.
    lora_u: [Option<Vec<f32>>; MAX_SLOTS],
}

/// RoPE tables of positions `0..t`.
struct Rope {
    cos: Vec<f32>,
    sin: Vec<f32>,
    /// `-sin`: rotating with it undoes the rotation.
    neg_sin: Vec<f32>,
}

/// The shapes of a Gated DeltaNet layer's rule.
#[derive(Clone, Copy)]
struct Shape {
    nk: usize,
    nv: usize,
    hdk: usize,
    hdv: usize,
    /// The value heads in GGUF's tiled order (`QwenConfig::v_heads_tiled`).
    tiled: bool,
}

impl Shape {
    fn key_dim(&self) -> usize {
        self.nk * self.hdk
    }
    fn value_dim(&self) -> usize {
        self.nv * self.hdv
    }
    fn conv_dim(&self) -> usize {
        2 * self.key_dim() + self.value_dim()
    }
    /// The key head of value head `hv` (as stored: GGUF's tiled order reads key head
    /// `hv % nk`, the safetensors order `hv / (nv / nk)`).
    fn key_head(&self, hv: usize) -> usize {
        if self.tiled { hv % self.nk } else { hv / (self.nv / self.nk) }
    }
}

/// One token's inputs to the delta rule of value head `hv`: the normalized query (times
/// `1 / sqrt(hdk)`) and key, `beta` and the decay, computed as [`crate::qwen`]'s rule does.
struct Prep<'r> {
    sh: Shape,
    c: &'r [f32],
    b: &'r [f32],
    a: &'r [f32],
    decay_coef: &'r [f32],
    dt_bias: &'r [f32],
}

impl Prep<'_> {
    fn token(&self, i: usize, hv: usize, qn: &mut [f32], kn: &mut [f32]) -> (f32, f32) {
        let Shape { nv, hdk, .. } = self.sh;
        let (conv_dim, key_dim) = (self.sh.conv_dim(), self.sh.key_dim());
        let hk = self.sh.key_head(hv);
        let qscale = (hdk as f32).powf(-0.5);
        let row = &self.c[i * conv_dim..(i + 1) * conv_dim];
        let qv = &row[hk * hdk..(hk + 1) * hdk];
        let kv = &row[key_dim + hk * hdk..key_dim + (hk + 1) * hdk];
        let qn_inv = (qv.iter().map(|x| x * x).sum::<f32>() + 1e-6).sqrt().recip();
        let kn_inv = (kv.iter().map(|x| x * x).sum::<f32>() + 1e-6).sqrt().recip();
        for d in 0..hdk {
            qn[d] = qv[d] * qn_inv * qscale;
            kn[d] = kv[d] * kn_inv;
        }
        let beta = 1.0 / (1.0 + fast_exp(-self.b[i * nv + hv]));
        let ga = self.a[i * nv + hv] + self.dt_bias[hv];
        let softplus = if ga > 20.0 { ga } else { (1.0 + ga.exp()).ln() };
        (beta, (self.decay_coef[hv] * softplus).exp())
    }

    /// The value of token `i` for head `hv`.
    fn value(&self, i: usize, hv: usize) -> &[f32] {
        let o = i * self.sh.conv_dim() + 2 * self.sh.key_dim() + hv * self.sh.hdv;
        &self.c[o..o + self.sh.hdv]
    }

    /// One token of the rule on head `hv`'s state `s` (`[hdk, hdv]`): `s *= decay`, `kv = s^T k`,
    /// `delta = beta (v - kv)`, `s += k delta^T`, and with `out`, `out = s^T q`.
    #[allow(clippy::too_many_arguments)]
    fn step(
        &self,
        s: &mut [f32],
        i: usize,
        hv: usize,
        qn: &[f32],
        kn: &[f32],
        beta: f32,
        decay: f32,
        kv: &mut [f32],
        delta: &mut [f32],
        out: Option<&mut [f32]>,
    ) {
        let hdv = self.sh.hdv;
        kv.fill(0.0);
        for (d, srow) in s.chunks_exact_mut(hdv).enumerate() {
            let kd = kn[d];
            for j in 0..hdv {
                srow[j] *= decay;
                kv[j] += srow[j] * kd;
            }
        }
        let v = self.value(i, hv);
        for j in 0..hdv {
            delta[j] = (v[j] - kv[j]) * beta;
        }
        match out {
            Some(o) => {
                o.fill(0.0);
                for (d, srow) in s.chunks_exact_mut(hdv).enumerate() {
                    let (kd, qd) = (kn[d], qn[d]);
                    for j in 0..hdv {
                        srow[j] += kd * delta[j];
                        o[j] += srow[j] * qd;
                    }
                }
            }
            None => {
                for (d, srow) in s.chunks_exact_mut(hdv).enumerate() {
                    let kd = kn[d];
                    for j in 0..hdv {
                        srow[j] += kd * delta[j];
                    }
                }
            }
        }
    }
}

/// How a MoE model's passes choose their experts ([`Hybrid::routing`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Routing {
    /// Keep the choices of the passes that follow.
    Record,
    /// Choose again what was kept, from the first kept pass on.
    Replay,
    /// Choose from the router's logits (the default).
    Free,
    /// Choose from the router's logits, and count the choices (a token's expert in one of a MoE
    /// layer's k slots) that differ from what was kept, from the first kept pass on
    /// ([`Hybrid::routes_changed`]).
    Compare,
}

/// The forward and backward passes of a Qwen3.5 / 3.6 / 3.8 model for LoRA training.
pub struct Hybrid<'m, 'a> {
    model: &'m QwenModel<'a>,
    /// The lowest layer the backward reaches.
    first: usize,
    /// Transposed weights of the layers from `first`.
    wt: Vec<LayerT>,
    head_t: Lin<'static>,
    /// Bytes held by the transposed weights.
    pub transposed_bytes: usize,
    /// The most bytes of layer records an episode keeps ([`record_budget`]).
    record_limit: usize,
}

impl Passes for Hybrid<'_, '_> {
    fn episode(&self, ad: Option<&Adapter>, ep: &Episode, obj: Objective, grads: Option<(&mut Grads, f32)>) -> Result<f64> {
        Hybrid::episode(self, ad, ep, obj, grads)
    }
    fn describe(&self) -> String {
        format!(
            "transposed weights from layer {}: {:.2} GB",
            self.first,
            self.transposed_bytes as f64 / 1e9
        )
    }
    fn transposed_bytes(&self) -> usize {
        self.transposed_bytes
    }
}

impl<'m, 'a> Hybrid<'m, 'a> {
    /// A trainer for adapters whose lowest layer is `first` or above. Errors for models the
    /// backward does not cover: layers other than Gated DeltaNet and (gated or plain) causal full
    /// attention, MoE MLPs, attached adapters. GGUF files train in their own (tiled) order of the
    /// Gated DeltaNet value heads: the adapter's rows and columns are in the order the model
    /// stores them, and [`Adapter::save`] / [`Adapter::load`] reorder them to Hugging Face's.
    pub fn new(model: &'m QwenModel<'a>, first: usize) -> Result<Self> {
        let c = &model.cfg;
        let unsupported = [
            (c.is_exp(), "Qwen4-Exp hyper-connections"),
            (c.lfm3.is_some(), "LFM3 layers"),
            (c.gdn_sigmoid_gate(), "a sigmoid Gated DeltaNet gate"),
            (c.attention_bias, "attention biases"),
            (c.bidirectional, "bidirectional attention"),
            (c.granite_scales().is_some(), "Granite's multipliers"),
            (c.attention_multiplier.is_some(), "an attention multiplier"),
            (c.qk_norm_full(), "per-layer query / key norms"),
            (c.lightning, "lightning attention"),
            (!matches!(c.mlp_act(), crate::moe::Act::Silu), "an MLP activation other than SiLU"),
            (!c.suppress_tokens.is_empty(), "suppressed tokens"),
        ];
        if let Some((_, what)) = unsupported.iter().find(|(on, _)| *on) {
            bail!("LoRA training does not cover this model: {what}");
        }
        if c.linear_num_key_heads > 0 && !c.linear_num_value_heads.is_multiple_of(c.linear_num_key_heads) {
            bail!("LoRA training does not cover this model: value heads not a multiple of key heads");
        }
        if first >= model.layers.len() {
            bail!("layer {first}: the model has {} layers", model.layers.len());
        }
        let attached = |ls: &[&Lin]| ls.iter().any(|w| w.has_lora());
        for (l, layer) in model.layers.iter().enumerate() {
            if let Ffn::Moe(m) = &layer.ffn
                && let Some(why) = moe::unsupported(m)
            {
                bail!("LoRA training does not cover this model: layer {l}'s mixture of experts has {why}");
            }
            if layer.post.is_some() || c.postnorm_scales(l).is_some() {
                bail!("LoRA training does not cover this model: layer {l} has post norms");
            }
            let lins: Vec<&Lin> = match &layer.mixer {
                Mixer::Attn(at) => {
                    if at.indexer.is_some() || at.head_gate.is_some() || at.window.is_some() || at.bias.is_some() {
                        bail!("LoRA training does not cover this model: layer {l} has sparse, windowed or biased attention");
                    }
                    at.lins()
                }
                Mixer::Gdn(g) => vec![&g.qkv, &g.z, &g.b, &g.a, &g.out],
                _ => bail!("LoRA training does not cover this model: layer {l} is lightning attention or a convolution"),
            };
            if attached(&lins) || attached(&layer.ffn.lins()) {
                bail!("the model has LoRA adapters attached: train on the base model");
            }
        }
        if model.lm_head.has_lora() {
            bail!("the model has LoRA adapters attached: train on the base model");
        }
        let h = c.hidden_size;
        let (qw, kvw) = (c.num_attention_heads * c.head_dim, c.num_key_value_heads * c.head_dim);
        let qwg = if c.attn_output_gate { 2 * qw } else { qw };
        let sh = shape(model);
        let mut wt = Vec::new();
        for (l, layer) in model.layers.iter().enumerate().skip(first) {
            let below = l > first;
            let mix = match &layer.mixer {
                Mixer::Attn(at) => MixT::Attn {
                    qkv: if below {
                        Some([transpose(&at.q, qwg, h)?, transpose(&at.k, kvw, h)?, transpose(&at.v, kvw, h)?])
                    } else {
                        None
                    },
                    o: transpose(&at.o, h, qw)?,
                },
                Mixer::Gdn(g) => MixT::Gdn {
                    ins: if below {
                        Some([
                            transpose(&g.qkv, sh.conv_dim(), h)?,
                            transpose(&g.z, sh.value_dim(), h)?,
                            transpose(&g.b, sh.nv, h)?,
                            transpose(&g.a, sh.nv, h)?,
                        ])
                    } else {
                        None
                    },
                    out: transpose(&g.out, h, sh.value_dim())?,
                },
                _ => unreachable!("checked above"),
            };
            let ffn = match &layer.ffn {
                Ffn::Dense(mlp) => FfnT::Dense {
                    gate: transpose(&mlp.gate, mlp.inter, h)?,
                    up: transpose(&mlp.up, mlp.inter, h)?,
                    down: transpose(&mlp.down, h, mlp.inter)?,
                },
                Ffn::Moe(m) => FfnT::Moe {
                    shared: match &m.shared {
                        Some(s) => Some([
                            transpose(&s.gate, s.inter, h)?,
                            transpose(&s.up, s.inter, h)?,
                            transpose(&s.down, h, s.inter)?,
                        ]),
                        None => None,
                    },
                },
            };
            wt.push(LayerT { mix, ffn });
        }
        let head_t = transpose(&model.lm_head, c.vocab_size, h)?;
        let transposed_bytes = wt
            .iter()
            .map(|w| {
                let mix: usize = match &w.mix {
                    MixT::Attn { qkv, o } => qkv.iter().flatten().map(|l| l.bytes()).sum::<usize>() + o.bytes(),
                    MixT::Gdn { ins, out } => ins.iter().flatten().map(|l| l.bytes()).sum::<usize>() + out.bytes(),
                };
                mix + w.ffn.bytes()
            })
            .sum::<usize>()
            + head_t.bytes();
        Ok(Self {
            model,
            first,
            wt,
            head_t,
            transposed_bytes,
            record_limit: record_budget(),
        })
    }

    /// For checks of the gradient against finite differences on MoE models: on this thread,
    /// `Record` keeps the experts each MoE layer chooses in the passes that follow, `Replay`
    /// makes the passes that follow choose those again, in the same order (the routing weights
    /// from their own logits), `Free` stops both. The gradient is that of fixed routing: a
    /// finite difference whose step changes the chosen experts does not follow it.
    pub fn routing(&self, mode: Routing) {
        match mode {
            Routing::Record => moe::fixed::record(),
            Routing::Replay => moe::fixed::replay(),
            Routing::Free => moe::fixed::off(),
            Routing::Compare => moe::fixed::compare(),
        }
    }

    /// The choices that differed from the kept ones in the passes since `Routing::Compare` was
    /// last asked for (on this thread).
    pub fn routes_changed(&self) -> usize {
        moe::fixed::changed()
    }

    fn rope(&self, t: usize) -> Rope {
        // Text only: M-RoPE's three positions are the same, which is plain RoPE.
        let positions: Vec<usize> = (0..t).collect();
        let (cos, sin) = rope_tables(&positions, &self.model.inv_freq);
        let neg_sin = sin.iter().map(|v| -v).collect();
        Rope { cos, sin, neg_sin }
    }

    /// Layer `l` over the residual `x` (`[t, hidden]`, updated in place) with adapter `ad`; with
    /// `record`, what its backward reads.
    fn layer(&self, l: usize, ad: Option<&Adapter>, x: &mut [f32], t: usize, rope: &Rope, record: bool) -> Option<Rec> {
        let model = self.model;
        let c = &model.cfg;
        let layer = &model.layers[l];
        let h = c.hidden_size;
        let eps = c.rms_norm_eps as f32;
        let (r, s) = ad.map_or((0, 0.0), |a| (a.rank, a.scale()));
        let module = |slot: usize| ad.and_then(|a| a.index[l][slot].map(|i| &a.mods[i]));
        let mut lora_u: [Option<Vec<f32>>; MAX_SLOTS] = Default::default();
        let mut hn = vec![0f32; t * h];
        rmsnorm_f32w_rows(x, h, &layer.ln_in, eps, &mut hn);
        let mut y = vec![0f32; t * h];
        let mix = match &layer.mixer {
            Mixer::Attn(at) => MixRec::Attn(self.attn_fwd(at, &hn, t, rope, (r, s, &module), &mut lora_u, &mut y)),
            Mixer::Gdn(g) => MixRec::Gdn(self.gdn_fwd(g, &hn, t, (r, s, &module), &mut lora_u, &mut y, record)),
            _ => unreachable!("checked by Hybrid::new"),
        };
        add_inplace(x, &y);
        let x_mid = if record { x.to_vec() } else { Vec::new() };

        let mut hn2 = vec![0f32; t * h];
        rmsnorm_f32w_rows(x, h, &layer.ln_post, eps, &mut hn2);
        let ffn = match &layer.ffn {
            Ffn::Dense(mlp) => {
                let inter = mlp.inter;
                let mut g = vec![0f32; t * inter];
                let mut u = vec![0f32; t * inter];
                linear_multi(&mut [(&mlp.gate, inter, &mut g[..]), (&mlp.up, inter, &mut u[..])], h, &hn2, t);
                for (slot, y) in [(GATE, &mut g), (UP, &mut u)] {
                    if let Some(m) = module(slot) {
                        lora_u[slot] = Some(lora_fwd(m, r, s, &hn2, t, y));
                    }
                }
                let mut act = g.clone();
                silu_mul(&mut act, &u);
                linear(&mlp.down, h, inter, &act, t, &mut y);
                if let Some(m) = module(DOWN) {
                    lora_u[DOWN] = Some(lora_fwd(m, r, s, &act, t, &mut y));
                }
                FfnRec::Dense { g, u, act }
            }
            Ffn::Moe(m) => FfnRec::Moe(Box::new(moe::forward(m, &hn2, t, h, (r, s, &module), &mut lora_u, &mut y))),
        };
        add_inplace(x, &y);
        record.then_some(Rec {
            hn,
            mix,
            x_mid,
            hn2,
            ffn,
            lora_u,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn attn_fwd<'x>(
        &self,
        at: &Attn,
        hn: &[f32],
        t: usize,
        rope: &Rope,
        (r, s, module): Lora<'_, 'x>,
        lora_u: &mut [Option<Vec<f32>>; MAX_SLOTS],
        y: &mut [f32],
    ) -> AttnRec {
        let model = self.model;
        let c = &model.cfg;
        let h = c.hidden_size;
        let (nh, nkv, hd) = (c.num_attention_heads, c.num_key_value_heads, c.head_dim);
        let gated = c.attn_output_gate;
        let (qw, kvw) = (nh * hd, nkv * hd);
        let qwg = if gated { 2 * qw } else { qw };
        let eps = c.rms_norm_eps as f32;
        let half = model.inv_freq.len();
        let rot = if c.rope_interleaved { apply_rope_interleaved } else { apply_rope };
        let scale = c.attn_scale();
        let par = t > 1;
        let mut qg = vec![0f32; t * qwg];
        let mut kraw = vec![0f32; t * kvw];
        let mut v = vec![0f32; t * kvw];
        linear_multi(
            &mut [(&at.q, qwg, &mut qg[..]), (&at.k, kvw, &mut kraw[..]), (&at.v, kvw, &mut v[..])],
            h,
            hn,
            t,
        );
        for (slot, out) in [(Q, &mut qg), (K, &mut kraw), (V, &mut v)] {
            if let Some(m) = module(slot) {
                lora_u[slot] = Some(lora_fwd(m, r, s, hn, t, out));
            }
        }
        let mut q = vec![0f32; t * qw];
        let mut gate = vec![0f32; if gated { t * qw } else { 0 }];
        let gp = SendPtr(gate.as_mut_ptr());
        for_chunks(&mut q, hd, par, |i, qo| {
            let (ti, hh) = (i / nh, i % nh);
            let o = if gated { ti * qwg + hh * 2 * hd } else { ti * qwg + hh * hd };
            match &at.q_norm {
                Some(w) => rmsnorm_f32w(&qg[o..o + hd], w, eps, qo),
                None => qo.copy_from_slice(&qg[o..o + hd]),
            }
            rot(
                &mut qo[..2 * half],
                &rope.cos[ti * half..(ti + 1) * half],
                &rope.sin[ti * half..(ti + 1) * half],
            );
            qo.iter_mut().for_each(|v| *v *= scale);
            if gated {
                // SAFETY: each task writes the gate of its own (token, head).
                let go = unsafe { std::slice::from_raw_parts_mut(gp.get().add(i * hd), hd) };
                go.copy_from_slice(&qg[o + hd..o + 2 * hd]);
            }
        });
        let mut kn = vec![0f32; t * kvw];
        for_chunks(&mut kn, hd, par, |i, ko| {
            let ti = i / nkv;
            match &at.k_norm {
                Some(w) => rmsnorm_f32w(&kraw[i * hd..(i + 1) * hd], w, eps, ko),
                None => ko.copy_from_slice(&kraw[i * hd..(i + 1) * hd]),
            }
            rot(
                &mut ko[..2 * half],
                &rope.cos[ti * half..(ti + 1) * half],
                &rope.sin[ti * half..(ti + 1) * half],
            );
        });
        let mut cache = LayerCache::new(nkv, hd);
        cache.push(&kn, &v, t);
        let mut att_pre = vec![0f32; t * qw];
        attention(&q, &cache, nh, t, 0, None, &mut att_pre);
        let mut att = att_pre.clone();
        if gated {
            for_chunks(&mut att, qw, par, |i, row| {
                for (a, &g) in row.iter_mut().zip(&gate[i * qw..(i + 1) * qw]) {
                    *a *= 1.0 / (1.0 + fast_exp(-g));
                }
            });
        }
        linear(&at.o, h, qw, &att, t, y);
        if let Some(m) = module(O) {
            lora_u[O] = Some(lora_fwd(m, r, s, &att, t, y));
        }
        AttnRec {
            qg,
            kraw,
            q,
            cache,
            att_pre,
            att,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn gdn_fwd<'x>(
        &self,
        gd: &Gdn,
        hn: &[f32],
        t: usize,
        (r, s, module): Lora<'_, 'x>,
        lora_u: &mut [Option<Vec<f32>>; MAX_SLOTS],
        y: &mut [f32],
        record: bool,
    ) -> GdnRec {
        let c = &self.model.cfg;
        let h = c.hidden_size;
        let eps = c.rms_norm_eps as f32;
        let sh = shape(self.model);
        let (conv_dim, value_dim, nv) = (sh.conv_dim(), sh.value_dim(), sh.nv);
        let kc = c.linear_conv_kernel_dim;
        let mut qkv = vec![0f32; t * conv_dim];
        let mut z = vec![0f32; t * value_dim];
        let mut b = vec![0f32; t * nv];
        let mut a = vec![0f32; t * nv];
        linear_multi(
            &mut [
                (&gd.qkv, conv_dim, &mut qkv[..]),
                (&gd.z, value_dim, &mut z[..]),
                (&gd.b, nv, &mut b[..]),
                (&gd.a, nv, &mut a[..]),
            ],
            h,
            hn,
            t,
        );
        for (slot, out) in [(GDN_QKV, &mut qkv), (GDN_Z, &mut z), (GDN_B, &mut b), (GDN_A, &mut a)] {
            if let Some(m) = module(slot) {
                lora_u[slot] = Some(lora_fwd(m, r, s, hn, t, out));
            }
        }
        // Causal depthwise convolution from a zero state, then SiLU.
        let mut pre = vec![0f32; t * conv_dim];
        for_chunks(&mut pre, conv_dim, t > 1, |i, row| {
            for j in 0..kc {
                let Some(src) = (i + j).checked_sub(kc - 1) else { continue };
                let x = &qkv[src * conv_dim..(src + 1) * conv_dim];
                for (ch, (o, &x)) in row.iter_mut().zip(x).enumerate() {
                    *o += gd.conv_w[ch * kc + j] * x;
                }
            }
        });
        let mut cv = pre.clone();
        cv.iter_mut().for_each(|s| *s = *s / (1.0 + fast_exp(-*s)));
        let prep = Prep {
            sh,
            c: &cv,
            b: &b,
            a: &a,
            decay_coef: &gd.decay_coef,
            dt_bias: &gd.dt_bias,
        };
        let n_chunks = t.div_ceil(CHUNK);
        let hs = sh.hdk * sh.hdv;
        let mut states = vec![0f32; if record { n_chunks * nv * hs } else { 0 }];
        let mut o = vec![0f32; t * value_dim];
        {
            let op = SendPtr(o.as_mut_ptr());
            let stp = SendPtr(states.as_mut_ptr());
            pool::run(nv, &|hv| {
                let mut st = vec![0f32; hs];
                let (mut qn, mut kn) = (vec![0f32; sh.hdk], vec![0f32; sh.hdk]);
                let (mut kv, mut delta) = (vec![0f32; sh.hdv], vec![0f32; sh.hdv]);
                for i in 0..t {
                    if record && i % CHUNK == 0 {
                        // SAFETY: each head writes its own state slots.
                        let dst = unsafe { std::slice::from_raw_parts_mut(stp.get().add(((i / CHUNK) * nv + hv) * hs), hs) };
                        dst.copy_from_slice(&st);
                    }
                    let (beta, decay) = prep.token(i, hv, &mut qn, &mut kn);
                    // SAFETY: each (token, head) output slice is written by this head only.
                    let out = unsafe { std::slice::from_raw_parts_mut(op.get().add(i * value_dim + hv * sh.hdv), sh.hdv) };
                    prep.step(&mut st, i, hv, &qn, &kn, beta, decay, &mut kv, &mut delta, Some(out));
                }
            });
        }
        let mut o_n = o.clone();
        crate::qwen::gated_norm(&mut o_n, &z, &gd.norm_w, eps, false, t * nv > 64);
        linear(&gd.out, h, value_dim, &o_n, t, y);
        if let Some(m) = module(GDN_OUT) {
            lora_u[GDN_OUT] = Some(lora_fwd(m, r, s, &o_n, t, y));
        }
        GdnRec {
            qkv,
            pre,
            c: cv,
            z,
            b,
            a,
            o,
            o_n,
            states,
        }
    }

    /// The final-normed hidden states `[t, hidden]` of `tokens` with adapter `ad`, and with
    /// `keep_from`, the residual entering each layer from that one, the residual before the
    /// final norm and (with `record`) those layers' records.
    #[allow(clippy::type_complexity)]
    fn forward(
        &self,
        ad: Option<&Adapter>,
        tokens: &[u32],
        keep_from: Option<usize>,
        record: bool,
    ) -> (Vec<f32>, Vec<Vec<f32>>, Vec<f32>, Vec<Rec>) {
        let model = self.model;
        let c = &model.cfg;
        let (t, h) = (tokens.len(), c.hidden_size);
        let rope = self.rope(t);
        let mut x = vec![0f32; t * h];
        for_chunks(&mut x, h, t > 1, |ti, row| model.embed.row(tokens[ti] as usize, row));
        let mut kept = Vec::new();
        let mut recs = Vec::new();
        for l in 0..model.layers.len() {
            let keep = keep_from.is_some_and(|f| l >= f);
            if keep {
                kept.push(x.clone());
            }
            if let Some(r) = self.layer(l, ad, &mut x, t, &rope, keep && record) {
                recs.push(r);
            }
        }
        let mut xf = vec![0f32; t * h];
        rmsnorm_f32w_rows(&x, h, &model.final_norm, c.rms_norm_eps as f32, &mut xf);
        (xf, kept, if keep_from.is_some() { x } else { Vec::new() }, recs)
    }

    /// About the bytes of the records of layers `from..` for `t` tokens (what [`Self::layer`]
    /// keeps when recording).
    fn record_bytes(&self, from: usize, t: usize) -> usize {
        let c = &self.model.cfg;
        let sh = shape(self.model);
        let h = c.hidden_size;
        let (qw, kvw) = (c.num_attention_heads * c.head_dim, c.num_key_value_heads * c.head_dim);
        let attn = 2 * qw + 2 * kvw + 4 * qw;
        let gdn = 3 * sh.conv_dim() + 3 * sh.value_dim() + 2 * sh.nv + (sh.nv * sh.hdk * sh.hdv).div_ceil(CHUNK);
        let per_layer = 4 * (3 * h + attn.max(gdn));
        self.model.layers[from..]
            .iter()
            .map(|l| {
                let ffn = match &l.ffn {
                    Ffn::Dense(mlp) => 4 * 3 * mlp.inter,
                    Ffn::Moe(m) => moe::record_bytes_per_token(m, h),
                };
                t * (per_layer + ffn)
            })
            .sum()
    }

    /// The logits `[t, vocab]` of `tokens` with adapter `ad` (None: the base model).
    pub fn logits(&self, ad: Option<&Adapter>, tokens: &[u32]) -> Vec<f32> {
        let c = &self.model.cfg;
        let (xf, _, _, _) = self.forward(ad, tokens, None, false);
        let mut out = vec![0f32; tokens.len() * c.vocab_size];
        linear(&self.model.lm_head, c.vocab_size, c.hidden_size, &xf, tokens.len(), &mut out);
        out
    }

    /// The mean loss of `ep`'s completion tokens ([`token_loss`], not yet weighted) under adapter
    /// `ad`; with `grads`, also adds `factor` times its gradient to them.
    pub fn episode(&self, ad: Option<&Adapter>, ep: &Episode, obj: Objective, grads: Option<(&mut Grads, f32)>) -> Result<f64> {
        let model = self.model;
        let c = &model.cfg;
        let (tokens, first) = episode_tokens(ep, c.vocab_size)?;
        let t = tokens.len() - 1;
        let backward = match (&grads, ad) {
            (Some(_), Some(a)) => {
                if a.first_layer() < self.first {
                    bail!("the adapter reaches below the trainer's lowest layer");
                }
                Some(a.first_layer())
            }
            _ => None,
        };
        // The layers' records are kept from this pass when they fit in `record_limit`, else
        // the backward runs each layer again.
        let record = backward.is_some_and(|low| self.record_bytes(low, t) <= self.record_limit);
        let span = timing::span(0);
        let (xf, kept, x_last, mut recs) = self.forward(ad, &tokens[..t], backward, record);
        drop(span);
        let _span = timing::span(1);
        let (loss, g_xf) = head_loss(
            model,
            &self.head_t,
            &xf,
            &tokens,
            first,
            ep.weight > 0.0,
            obj,
            grads.as_ref().map(|g| g.1),
        );
        drop(_span);
        if let (Some((grads, _)), Some(ad), Some(low)) = (grads, ad, backward) {
            let h = c.hidden_size;
            let rope = self.rope(t);
            let mut gx = vec![0f32; t * h];
            rms_back_rows(&x_last, h, &model.final_norm, c.rms_norm_eps as f32, &g_xf, &mut gx);
            for l in (low..model.layers.len()).rev() {
                let x_in = &kept[l - low];
                let rec = match recs.pop() {
                    Some(r) => r,
                    None => {
                        let _span = timing::span(2);
                        let mut x = x_in.clone();
                        self.layer(l, Some(ad), &mut x, t, &rope, true).expect("recorded")
                    }
                };
                self.layer_back(l, ad, &rec, x_in, &rope, t, l == low, &mut gx, grads);
            }
        }
        Ok(loss)
    }

    /// The backward of layer `l`: `gx` holds the gradient of the loss with respect to the
    /// layer's output, and is replaced by that with respect to its input `x_in` (unless
    /// `lowest`: then only the adapter's gradients are added, nothing below being adapted).
    #[allow(clippy::too_many_arguments)]
    fn layer_back(
        &self,
        l: usize,
        ad: &Adapter,
        rec: &Rec,
        x_in: &[f32],
        rope: &Rope,
        t: usize,
        lowest: bool,
        gx: &mut [f32],
        grads: &mut Grads,
    ) {
        let model = self.model;
        let c = &model.cfg;
        let layer = &model.layers[l];
        let h = c.hidden_size;
        let eps = c.rms_norm_eps as f32;
        let wt = &self.wt[l - self.first];
        let (r, s) = (ad.rank, ad.scale());
        let grads = std::cell::RefCell::new(grads);
        let back = |slot: usize, x: &[f32], gy: &[f32], gx: Option<&mut [f32]>| {
            if let (Some(i), Some(u)) = (ad.index[l][slot], &rec.lora_u[slot]) {
                lora_back(&ad.mods[i], r, s, x, u, gy, t, gx, &mut grads.borrow_mut()[i]);
            }
        };

        // ---- the MLP: x = x_mid + mlp(hn2) ----
        let span = timing::span(3);
        let mut tmp = vec![0f32; t * h];
        let g_hn = match (&layer.ffn, &rec.ffn, &wt.ffn) {
            (Ffn::Dense(mlp), FfnRec::Dense { g, u, act }, FfnT::Dense { gate, up, down }) => {
                let inter = mlp.inter;
                let mut g_act = vec![0f32; t * inter];
                linear(down, inter, h, gx, t, &mut g_act);
                back(DOWN, act, gx, Some(&mut g_act));
                let mut g_g = vec![0f32; t * inter];
                let mut g_u = g_act;
                {
                    let chunk = 4096;
                    let up = SendPtr(g_u.as_mut_ptr());
                    for_chunks(&mut g_g, chunk, true, |ci, gg| {
                        let o = ci * chunk;
                        // SAFETY: each task owns the same range of `g_u` as its chunk of `g_g`.
                        let gu = unsafe { std::slice::from_raw_parts_mut(up.get().add(o), gg.len()) };
                        for i in 0..gg.len() {
                            let (x, u, ga) = (g[o + i], u[o + i], gu[i]);
                            let sg = 1.0 / (1.0 + fast_exp(-x));
                            gg[i] = ga * u * sg * (1.0 + x * (1.0 - sg));
                            gu[i] = ga * x * sg;
                        }
                    });
                }
                let mut g_hn = vec![0f32; t * h];
                linear(gate, h, inter, &g_g, t, &mut g_hn);
                linear(up, h, inter, &g_u, t, &mut tmp);
                add_inplace(&mut g_hn, &tmp);
                back(GATE, &rec.hn2, &g_g, Some(&mut g_hn));
                back(UP, &rec.hn2, &g_u, Some(&mut g_hn));
                g_hn
            }
            (Ffn::Moe(m), FfnRec::Moe(mr), FfnT::Moe { shared }) => {
                // The routed experts' updates: their gradients written by expert, in place.
                let exp = [EXP_GU, EXP_DOWN].map(|slot| {
                    ad.index[l][slot].map(|i| {
                        let mut g = grads.borrow_mut();
                        (&ad.mods[i], SendPtr(g[i].0.as_mut_ptr()), SendPtr(g[i].1.as_mut_ptr()))
                    })
                });
                moe::backward(m, mr, shared.as_ref(), &rec.hn2, gx, t, h, &back, (r, s, exp))
            }
            _ => unreachable!("the record is of the layer's MLP"),
        };
        rms_back_rows(&rec.x_mid, h, &layer.ln_post, eps, &g_hn, &mut tmp);
        add_inplace(gx, &tmp);

        // ---- the mixer: x_mid = x_in + mixer(hn) ----
        drop(span);
        let _span = timing::span(4);
        let g_hn = match (&layer.mixer, &rec.mix, &wt.mix) {
            (Mixer::Attn(at), MixRec::Attn(ar), MixT::Attn { qkv, o }) => {
                let (g_qg, g_k, g_v) = self.attn_back(at, ar, o, rope, t, gx, &back);
                match qkv {
                    None => {
                        back(Q, &rec.hn, &g_qg, None);
                        back(K, &rec.hn, &g_k, None);
                        back(V, &rec.hn, &g_v, None);
                        None
                    }
                    Some([tq, tk, tv]) => {
                        let (qwg, kvw) = (g_qg.len() / t, g_k.len() / t);
                        let mut g_hn = vec![0f32; t * h];
                        linear(tq, h, qwg, &g_qg, t, &mut g_hn);
                        linear(tk, h, kvw, &g_k, t, &mut tmp);
                        add_inplace(&mut g_hn, &tmp);
                        linear(tv, h, kvw, &g_v, t, &mut tmp);
                        add_inplace(&mut g_hn, &tmp);
                        back(Q, &rec.hn, &g_qg, Some(&mut g_hn));
                        back(K, &rec.hn, &g_k, Some(&mut g_hn));
                        back(V, &rec.hn, &g_v, Some(&mut g_hn));
                        Some(g_hn)
                    }
                }
            }
            (Mixer::Gdn(gd), MixRec::Gdn(gr), MixT::Gdn { ins, out }) => {
                let sh = shape(model);
                let (g_qkv, g_z, g_b, g_a) = self.gdn_back(gd, gr, out, t, gx, &back);
                match ins {
                    None => {
                        back(GDN_QKV, &rec.hn, &g_qkv, None);
                        back(GDN_Z, &rec.hn, &g_z, None);
                        back(GDN_B, &rec.hn, &g_b, None);
                        back(GDN_A, &rec.hn, &g_a, None);
                        None
                    }
                    Some([tqkv, tz, tb, ta]) => {
                        let mut g_hn = vec![0f32; t * h];
                        linear(tqkv, h, sh.conv_dim(), &g_qkv, t, &mut g_hn);
                        for (w, n, g) in [(tz, sh.value_dim(), &g_z), (tb, sh.nv, &g_b), (ta, sh.nv, &g_a)] {
                            linear(w, h, n, g, t, &mut tmp);
                            add_inplace(&mut g_hn, &tmp);
                        }
                        back(GDN_QKV, &rec.hn, &g_qkv, Some(&mut g_hn));
                        back(GDN_Z, &rec.hn, &g_z, Some(&mut g_hn));
                        back(GDN_B, &rec.hn, &g_b, Some(&mut g_hn));
                        back(GDN_A, &rec.hn, &g_a, Some(&mut g_hn));
                        Some(g_hn)
                    }
                }
            }
            _ => unreachable!("the record is of the layer's mixer"),
        };
        debug_assert_eq!(g_hn.is_none(), lowest);
        if let Some(g_hn) = g_hn {
            rms_back_rows(x_in, h, &layer.ln_in, eps, &g_hn, &mut tmp);
            add_inplace(gx, &tmp);
        }
    }

    /// The backward of a full-attention mixer given `gy`, the gradient of its output: the
    /// gradients of the query projection (queries and gates), the keys and the values.
    #[allow(clippy::too_many_arguments)]
    fn attn_back(
        &self,
        at: &Attn,
        ar: &AttnRec,
        o_t: &Lin,
        rope: &Rope,
        t: usize,
        gy: &[f32],
        back: &Back,
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let model = self.model;
        let c = &model.cfg;
        let h = c.hidden_size;
        let (nh, nkv, hd) = (c.num_attention_heads, c.num_key_value_heads, c.head_dim);
        let gated = c.attn_output_gate;
        let (qw, kvw) = (nh * hd, nkv * hd);
        let qwg = if gated { 2 * qw } else { qw };
        let eps = c.rms_norm_eps as f32;
        let half = model.inv_freq.len();
        let rot = if c.rope_interleaved { apply_rope_interleaved } else { apply_rope };
        let scale = c.attn_scale();
        let par = t > 1;
        let mut g_att = vec![0f32; t * qw];
        linear(o_t, qw, h, gy, t, &mut g_att);
        back(O, &ar.att, gy, Some(&mut g_att));
        // The gate: att = att_pre * sigmoid(gate).
        let mut g_qg = vec![0f32; t * qwg];
        if gated {
            let gp = SendPtr(g_qg.as_mut_ptr());
            for_chunks(&mut g_att, hd, par, |i, ga| {
                let (ti, hh) = (i / nh, i % nh);
                let o = ti * qwg + hh * 2 * hd;
                // SAFETY: each task writes the gate gradient of its own (token, head).
                let gg = unsafe { std::slice::from_raw_parts_mut(gp.get().add(o + hd), hd) };
                for d in 0..hd {
                    let g = ar.qg[o + hd + d];
                    let sg = 1.0 / (1.0 + fast_exp(-g));
                    gg[d] = ga[d] * ar.att_pre[i * hd + d] * sg * (1.0 - sg);
                    ga[d] *= sg;
                }
            });
        }
        let span = timing::span(5);
        let (mut g_q, mut g_k, g_v) = attention_back(&ar.q, &ar.cache, &g_att, nh, t);
        drop(span);
        // Queries: scaled, rotated, normed.
        {
            let gp = SendPtr(g_qg.as_mut_ptr());
            for_chunks(&mut g_q, hd, par, |i, gq| {
                let (ti, hh) = (i / nh, i % nh);
                let o = if gated { ti * qwg + hh * 2 * hd } else { ti * qwg + hh * hd };
                gq.iter_mut().for_each(|v| *v *= scale);
                rot(
                    &mut gq[..2 * half],
                    &rope.cos[ti * half..(ti + 1) * half],
                    &rope.neg_sin[ti * half..(ti + 1) * half],
                );
                // SAFETY: each task writes the query gradient of its own (token, head).
                let out = unsafe { std::slice::from_raw_parts_mut(gp.get().add(o), hd) };
                match &at.q_norm {
                    Some(w) => rms_back(&ar.qg[o..o + hd], w, eps, gq, out),
                    None => out.copy_from_slice(gq),
                }
            });
        }
        let mut g_kraw = vec![0f32; t * kvw];
        for_chunks(&mut g_kraw, hd, par, |i, out| {
            let ti = i / nkv;
            let mut gk = g_k[i * hd..(i + 1) * hd].to_vec();
            rot(
                &mut gk[..2 * half],
                &rope.cos[ti * half..(ti + 1) * half],
                &rope.neg_sin[ti * half..(ti + 1) * half],
            );
            match &at.k_norm {
                Some(w) => rms_back(&ar.kraw[i * hd..(i + 1) * hd], w, eps, &gk, out),
                None => out.copy_from_slice(&gk),
            }
        });
        g_k.clear();
        (g_qg, g_kraw, g_v)
    }

    /// The backward of a Gated DeltaNet mixer given `gy`, the gradient of its output: the
    /// gradients of the `in_proj_qkv`, `in_proj_z`, `in_proj_b` and `in_proj_a` outputs.
    #[allow(clippy::too_many_arguments)]
    fn gdn_back(&self, gd: &Gdn, gr: &GdnRec, out_t: &Lin, t: usize, gy: &[f32], back: &Back) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
        let c = &self.model.cfg;
        let h = c.hidden_size;
        let eps = c.rms_norm_eps as f32;
        let sh = shape(self.model);
        let Shape { nk, nv, hdk, hdv, .. } = sh;
        let (conv_dim, key_dim, value_dim) = (sh.conv_dim(), sh.key_dim(), sh.value_dim());
        let kc = c.linear_conv_kernel_dim;
        let par = t > 1;
        let mut g_on = vec![0f32; t * value_dim];
        linear(out_t, value_dim, h, gy, t, &mut g_on);
        back(GDN_OUT, &gr.o_n, gy, Some(&mut g_on));

        // The gated norm: o_n = norm(o) * w * silu(z), per (token, value head).
        let span = timing::span(7);
        let mut g_o = vec![0f32; t * value_dim];
        let mut g_z = vec![0f32; t * value_dim];
        {
            let zp = SendPtr(g_z.as_mut_ptr());
            for_chunks(&mut g_o, hdv, par, |i, go| {
                let o = &gr.o[i * hdv..(i + 1) * hdv];
                let z = &gr.z[i * hdv..(i + 1) * hdv];
                let gn = &g_on[i * hdv..(i + 1) * hdv];
                let rr = (o.iter().map(|v| v * v).sum::<f32>() / hdv as f32 + eps).powf(-0.5);
                let mut wz = vec![0f32; hdv];
                // SAFETY: each task writes the gradient of its own (token, head).
                let gz = unsafe { std::slice::from_raw_parts_mut(zp.get().add(i * hdv), hdv) };
                for j in 0..hdv {
                    let sg = 1.0 / (1.0 + fast_exp(-z[j]));
                    wz[j] = gd.norm_w[j] * z[j] * sg;
                    gz[j] = gn[j] * o[j] * rr * gd.norm_w[j] * sg * (1.0 + z[j] * (1.0 - sg));
                }
                rms_back(o, &wz, eps, gn, go);
            });
        }

        // The delta rule, backwards over each value head from its kept states.
        drop(span);
        let span = timing::span(6);
        let prep = Prep {
            sh,
            c: &gr.c,
            b: &gr.b,
            a: &gr.a,
            decay_coef: &gd.decay_coef,
            dt_bias: &gd.dt_bias,
        };
        let hs = hdk * hdv;
        let mut g_c = vec![0f32; t * conv_dim];
        let mut g_b = vec![0f32; t * nv];
        let mut g_a = vec![0f32; t * nv];
        // Per value head, the gradients of its (shared) normalized query and key.
        let mut g_qn = vec![0f32; nv * t * hdk];
        let mut g_kn = vec![0f32; nv * t * hdk];
        {
            let (cp, bp, ap) = (SendPtr(g_c.as_mut_ptr()), SendPtr(g_b.as_mut_ptr()), SendPtr(g_a.as_mut_ptr()));
            let (qp, kp) = (SendPtr(g_qn.as_mut_ptr()), SendPtr(g_kn.as_mut_ptr()));
            pool::run(nv, &|hv| {
                // SAFETY: each head writes its own slabs of `g_qn` / `g_kn`, its value columns of
                // `g_c` and its column of `g_b` / `g_a`.
                let gqn = unsafe { std::slice::from_raw_parts_mut(qp.get().add(hv * t * hdk), t * hdk) };
                let gkn = unsafe { std::slice::from_raw_parts_mut(kp.get().add(hv * t * hdk), t * hdk) };
                let ga = ap.get();
                let gb = bp.get();
                let gc = cp.get();
                let mut ds = vec![0f32; hs];
                let mut sp = vec![0f32; CHUNK * hs];
                let mut qn = vec![0f32; CHUNK * hdk];
                let mut kn = vec![0f32; CHUNK * hdk];
                let mut kv = vec![0f32; CHUNK * hdv];
                let mut delta = vec![0f32; CHUNK * hdv];
                let mut bd = [(0f32, 0f32); CHUNK];
                let (mut dd, mut dkv) = (vec![0f32; hdv], vec![0f32; hdv]);
                for ch in (0..t.div_ceil(CHUNK)).rev() {
                    let (c0, c1) = (ch * CHUNK, ((ch + 1) * CHUNK).min(t));
                    // The chunk's states again, from the one kept before it.
                    let mut st = gr.states[(ch * nv + hv) * hs..(ch * nv + hv + 1) * hs].to_vec();
                    for i in c0..c1 {
                        let k = i - c0;
                        sp[k * hs..(k + 1) * hs].copy_from_slice(&st);
                        let (q_k, k_k) = (&mut qn[k * hdk..(k + 1) * hdk], &mut kn[k * hdk..(k + 1) * hdk]);
                        bd[k] = prep.token(i, hv, q_k, k_k);
                        let (beta, decay) = bd[k];
                        prep.step(
                            &mut st,
                            i,
                            hv,
                            &qn[k * hdk..(k + 1) * hdk],
                            &kn[k * hdk..(k + 1) * hdk],
                            beta,
                            decay,
                            &mut kv[k * hdv..(k + 1) * hdv],
                            &mut delta[k * hdv..(k + 1) * hdv],
                            None,
                        );
                    }
                    for i in (c0..c1).rev() {
                        let k = i - c0;
                        let (beta, decay) = bd[k];
                        let (q, kk) = (&qn[k * hdk..(k + 1) * hdk], &kn[k * hdk..(k + 1) * hdk]);
                        let (kvi, de) = (&kv[k * hdv..(k + 1) * hdv], &delta[k * hdv..(k + 1) * hdv]);
                        let s0 = &sp[k * hs..(k + 1) * hs];
                        let go = &g_o[i * value_dim + hv * hdv..i * value_dim + (hv + 1) * hdv];
                        let gq = &mut gqn[i * hdk..(i + 1) * hdk];
                        let gk = &mut gkn[i * hdk..(i + 1) * hdk];
                        // o = S^T q with S = decay S0 + k delta^T: dq = S do, dS += q do^T; then
                        // d delta = dS^T k, dk = dS delta.
                        // (Row by row on the vector kernels: `S do = decay S0 do + k (delta . do)`.)
                        dd.fill(0.0);
                        let de_go = dot(de, go);
                        for d in 0..hdk {
                            let (s0r, dsr) = (&s0[d * hdv..(d + 1) * hdv], &mut ds[d * hdv..(d + 1) * hdv]);
                            let (kd, qd) = (kk[d], q[d]);
                            gq[d] = decay * dot(s0r, go) + kd * de_go;
                            axpy(dsr, qd, go);
                            axpy(&mut dd, kd, dsr);
                            gk[d] = dot(dsr, de);
                        }
                        // delta = beta (v - kv).
                        let v = prep.value(i, hv);
                        let mut gbeta = 0f32;
                        // SAFETY: see above.
                        let gv = unsafe { std::slice::from_raw_parts_mut(gc.add(i * conv_dim + 2 * key_dim + hv * hdv), hdv) };
                        for j in 0..hdv {
                            gv[j] = beta * dd[j];
                            gbeta += dd[j] * (v[j] - kvi[j]);
                            dkv[j] = -beta * dd[j];
                        }
                        // kv = (decay S0)^T k: dS' = dS + k dkv^T, dk += decay S0 dkv; then
                        // S' = decay S0: d decay = <dS', S0>, dS0 = decay dS'.
                        let mut gdecay = 0f32;
                        for d in 0..hdk {
                            let (s0r, dsr) = (&s0[d * hdv..(d + 1) * hdv], &mut ds[d * hdv..(d + 1) * hdv]);
                            let kd = kk[d];
                            let ak = dot(s0r, &dkv);
                            axpy(dsr, kd, &dkv);
                            gdecay += dot(dsr, s0r);
                            dsr.iter_mut().for_each(|v| *v *= decay);
                            gk[d] += decay * ak;
                        }
                        // beta = sigmoid(b); decay = exp(coef * softplus(a + dt_bias)).
                        let ga_in = gr.a[i * nv + hv] + gd.dt_bias[hv];
                        let dsoft = if ga_in > 20.0 { 1.0 } else { 1.0 / (1.0 + (-ga_in).exp()) };
                        // SAFETY: see above.
                        unsafe {
                            *gb.add(i * nv + hv) = gbeta * beta * (1.0 - beta);
                            *ga.add(i * nv + hv) = gdecay * decay * gd.decay_coef[hv] * dsoft;
                        }
                    }
                }
            });
        }
        // The L2 normalization of the queries (times 1 / sqrt(hdk)) and keys, per key head: the
        // value heads that read a key head add their gradients.
        drop(span);
        let _span = timing::span(7);
        {
            let qscale = (hdk as f32).powf(-0.5);
            let cv = &gr.c;
            for_chunks(&mut g_c, conv_dim, par, |i, row| {
                let src = &cv[i * conv_dim..(i + 1) * conv_dim];
                for hk in 0..nk {
                    for (off, gsrc, sc) in [(hk * hdk, &g_qn, qscale), (key_dim + hk * hdk, &g_kn, 1.0)] {
                        let x = &src[off..off + hdk];
                        let mut g = vec![0f32; hdk];
                        for hv in (0..nv).filter(|&hv| sh.key_head(hv) == hk) {
                            add_inplace(&mut g, &gsrc[(hv * t + i) * hdk..(hv * t + i + 1) * hdk]);
                        }
                        let inv = (x.iter().map(|v| v * v).sum::<f32>() + 1e-6).sqrt().recip();
                        let xg: f32 = x.iter().zip(&g).map(|(a, b)| a * b).sum();
                        let k3 = inv * inv * inv * xg;
                        for d in 0..hdk {
                            row[off + d] = sc * (inv * g[d] - x[d] * k3);
                        }
                    }
                }
            });
        }
        // SiLU, then the causal depthwise convolution.
        for_chunks(&mut g_c, conv_dim, par, |i, row| {
            for (gc, &p) in row.iter_mut().zip(&gr.pre[i * conv_dim..(i + 1) * conv_dim]) {
                let sg = 1.0 / (1.0 + fast_exp(-p));
                *gc *= sg * (1.0 + p * (1.0 - sg));
            }
        });
        let mut g_qkv = vec![0f32; t * conv_dim];
        for_chunks(&mut g_qkv, conv_dim, par, |src, row| {
            for j in 0..kc {
                // Input row `src` is tap `j` of output row `src + kc - 1 - j`.
                let i = src + kc - 1 - j;
                if i >= t {
                    continue;
                }
                for (ch, (o, &g)) in row.iter_mut().zip(&g_c[i * conv_dim..(i + 1) * conv_dim]).enumerate() {
                    *o += gd.conv_w[ch * kc + j] * g;
                }
            }
        });
        debug_assert_eq!(gr.qkv.len(), t * conv_dim);
        (g_qkv, g_z, g_b, g_a)
    }
}

fn shape(model: &QwenModel) -> Shape {
    let c = &model.cfg;
    Shape {
        nk: c.linear_num_key_heads,
        nv: c.linear_num_value_heads,
        hdk: c.linear_key_head_dim,
        hdv: c.linear_value_head_dim,
        tiled: c.v_heads_tiled,
    }
}

#[cfg(test)]
#[path = "lora_train_qwen35_tests.rs"]
mod tests;
