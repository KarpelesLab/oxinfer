//! Qwen3.5 / Qwen3.8 dense hybrid text model: Gated DeltaNet (linear attention with a causal
//! short conv and a delta-rule recurrent state) interleaved with gated full attention, SiLU MLPs
//! and zero-centered RMSNorm; plain Qwen3 (full attention only) runs on the same code, as do
//! Llama 3 (full attention without query / key norms, llama3 RoPE scaling) and Qwen3.5 MoE (top-k
//! routed SiLU experts plus a sigmoid-gated shared expert in place of the MLP).
//! The vision encoder is in `qwen_vision.rs`; its tokens are placed with M-RoPE (interleaved
//! time / height / width rotary positions, see `QwenSession::add_vision_span`). The MTP head for
//! speculative decoding is in `qwen_mtp.rs`.

use crate::config::QwenConfig;
use crate::gpu::decode::{CardPlan, HybridPlans};
use crate::intervene::{NeuronHook, Target};
use crate::kernels::*;
use crate::model::{LayerCache, Lin, Quant, Table, attention, linear, linear_multi, load_lin, table_quant};
use crate::moe::{Act, Experts};
use crate::pool;
use crate::prof::{self, Cat};
use crate::safetensors::ModelFiles;
use anyhow::{Context, Result, bail};

#[path = "qwen35_tiny.rs"]
pub mod tiny;

pub(crate) struct Gdn<'a> {
    pub(crate) qkv: Lin<'a>,         // [2*key_dim + value_dim, H]
    pub(crate) z: Lin<'a>,           // [value_dim, H]
    pub(crate) b: Lin<'a>,           // [n_v, H]
    pub(crate) a: Lin<'a>,           // [n_v, H]
    pub(crate) conv_w: Vec<f32>,     // [conv_dim, K]
    pub(crate) decay_coef: Vec<f32>, // -exp(A_log) per v head
    pub(crate) dt_bias: Vec<f32>,
    pub(crate) norm_w: Vec<f32>, // [hd_v], plain weight (gated norm)
    pub(crate) out: Lin<'a>,     // [H, value_dim]
}

pub(crate) struct Attn<'a> {
    pub(crate) q: Lin<'a>, // [nh*hd*2, H] (query and gate interleaved per head)
    pub(crate) k: Lin<'a>,
    pub(crate) v: Lin<'a>,
    pub(crate) o: Lin<'a>,
    /// 1 + w (or w, see `zero_centered_norm`); None without query / key norms (Llama).
    pub(crate) q_norm: Option<Vec<f32>>,
    pub(crate) k_norm: Option<Vec<f32>>,
    /// Query, key and value biases (Qwen2 / Qwen2.5-VL), added after the projections.
    pub(crate) bias: Option<[Vec<f32>; 3]>,
    /// MiniMax M3's lightning indexer (block-sparse attention, see `crate::minimax`).
    pub(crate) indexer: Option<crate::minimax::Indexer<'a>>,
    /// LFM3: `[nh, H]`, each head's output is scaled by the sigmoid of its row.
    pub(crate) head_gate: Option<Lin<'a>>,
    /// LFM3's sliding attention: the keys seen, the query's own included.
    pub(crate) window: Option<usize>,
}

// One per layer, built once: the size difference is irrelevant.
#[allow(clippy::large_enum_variant)]
pub(crate) enum Mixer<'a> {
    Gdn(Gdn<'a>),
    Attn(Attn<'a>),
    /// MiniMax-01's lightning attention (see `crate::minimax`).
    Lightning(crate::minimax::Lightning<'a>),
    /// LFM3's gated short convolution (see `crate::lfm3`).
    Conv(crate::lfm3::ShortConv<'a>),
}

pub(crate) struct Mlp<'a> {
    pub(crate) gate: Lin<'a>,
    pub(crate) up: Lin<'a>,
    pub(crate) down: Lin<'a>,
    pub(crate) inter: usize,
    /// SiLU, or MiniMax M3's clamped "swigluoai".
    pub(crate) act: Act,
}

impl Mlp<'_> {
    fn bytes(&self) -> usize {
        self.gate.bytes() + self.up.bytes() + self.down.bytes()
    }
    /// `down(act(gate(x)) * up(x))` for `t` rows of `x` (`hook`: neuron edits of `target`).
    fn forward(&self, x: &[f32], t: usize, h: usize, y: &mut [f32], hook: Option<(&NeuronHook, Target)>) {
        // Decoding on the CPU: projections, activation and quantization in one region.
        if hook.is_none()
            && self.down.active_lora().is_none()
            && crate::model::cpu_decode_kernels(&self.down, h, self.inter, t)
            && let Some(xa) = crate::model::linear_glu_q(&self.gate, &self.up, self.inter, h, x, t, self.act)
        {
            crate::model::linear_batch_q(std::slice::from_ref(&xa), &mut [(&self.down, 0, y)]);
            return;
        }
        // Both are fully written by the matmuls.
        let mut g = crate::kernels::scratch(t * self.inter);
        let mut u = crate::kernels::scratch(t * self.inter);
        linear_multi(
            &mut [(&self.gate, self.inter, &mut g[..]), (&self.up, self.inter, &mut u[..])],
            h,
            x,
            t,
        );
        self.act.apply(&mut g, &mut u);
        if let Some((hk, tg)) = hook {
            hk.apply(tg, &mut g, self.inter);
        }
        linear(&self.down, h, self.inter, &g, t, y);
        crate::kernels::recycle(g);
        crate::kernels::recycle(u);
    }
}

/// Sparse MoE block: softmax router, top-k experts with renormalized weights, plus a shared
/// expert scaled by `sigmoid(shared_gate . x)`. MiniMax: a sigmoid router with a selection
/// bias (`route_bias`), and no shared expert (M2).
pub(crate) struct Moe<'a> {
    pub(crate) router: Vec<f32>, // [n_exp, H]
    pub(crate) experts: Experts<'a>,
    pub(crate) shared: Option<Mlp<'a>>,
    /// The shared expert's sigmoid gate (`[H]`); without one the shared expert is added as is.
    pub(crate) shared_gate: Option<Vec<f32>>,
    /// Sigmoid routing (MiniMax): the per-expert selection bias (`e_score_correction_bias`) and
    /// the factor on the weights. None: softmax routing.
    pub(crate) route_bias: Option<(Vec<f32>, f32)>,
    /// Softmax routing: the chosen experts' weights renormalized over them (false: the softmax
    /// over every expert as is, Qwen3 MoE's `norm_topk_prob` false).
    pub(crate) renorm: bool,
    /// Qwen4-Exp: prefill passes take the router logits from the matmul path (on the GPU when
    /// there is one), through this f32 copy of `router` made on first use.
    pub(crate) router_mm: Option<std::sync::OnceLock<Lin<'static>>>,
    /// A LookAtMyQuant pack's routed experts (hot in memory, cold read from storage), which run
    /// in place of `experts` (then empty; see [`crate::lamq`]).
    pub(crate) lamq: Option<Box<crate::lamq::Experts<'a>>>,
}

// One per layer, built once.
#[allow(clippy::large_enum_variant)]
pub(crate) enum Ffn<'a> {
    Dense(Mlp<'a>),
    Moe(Moe<'a>),
}

pub(crate) use crate::moe::NeedExperts;

#[path = "qwen_split.rs"]
mod split_part;
pub(crate) use split_part::Part;
#[path = "qwen_batch.rs"]
pub(crate) mod batch;

impl<'a> Ffn<'a> {
    /// Every weight of the block (all experts of a MoE).
    pub(crate) fn lins(&self) -> Vec<&Lin<'a>> {
        let mut v = self.dense_lins();
        v.extend(self.expert_lins().into_iter().flatten());
        v
    }

    /// The weights every pass reads: all of a dense MLP, the shared expert of a MoE.
    pub(crate) fn dense_lins(&self) -> Vec<&Lin<'a>> {
        match self {
            Ffn::Dense(m) => vec![&m.gate, &m.up, &m.down],
            Ffn::Moe(m) => m.shared.iter().flat_map(|s| [&s.gate, &s.up, &s.down]).collect(),
        }
    }

    /// The routed experts' weights, per expert (none for a dense MLP).
    pub(crate) fn expert_lins(&self) -> Vec<Vec<&Lin<'a>>> {
        match self {
            Ffn::Dense(_) => Vec::new(),
            Ffn::Moe(m) => m.experts.lins(),
        }
    }

    /// The memory of each routed expert (`Lin::mem_ranges`), for streaming them on demand.
    pub(crate) fn expert_ranges(&self) -> Vec<Vec<(usize, usize)>> {
        self.expert_lins()
            .iter()
            .map(|e| e.iter().flat_map(|l| l.mem_ranges()).collect())
            .collect()
    }

    pub(crate) fn forward(&self, x: &[f32], t: usize, h: usize, y: &mut [f32], need: NeedExperts, hook: Option<&NeuronHook>) {
        match self {
            Ffn::Dense(m) => m.forward(x, t, h, y, hook.map(|k| (k, Target::Mlp))),
            Ffn::Moe(m) => m.forward(x, t, h, y, need, hook),
        }
    }

    /// The intermediate size of `target`, if the block has it.
    pub(crate) fn inter(&self, target: Target) -> Option<usize> {
        match (self, target) {
            (Ffn::Dense(m), Target::Mlp) => Some(m.inter),
            (Ffn::Moe(m), Target::Shared) => m.shared.as_ref().map(|s| s.inter),
            (Ffn::Moe(m), Target::Expert(e)) if e < m.experts.n_experts() => Some(m.experts.inter),
            _ => None,
        }
    }

    /// Column `n` of `target`'s down projection (a target `inter` gave a size for).
    pub(crate) fn down_column(&self, target: Target, n: usize, h: usize) -> Vec<f32> {
        let (down, inter) = match (self, target) {
            (Ffn::Dense(m), _) => (&m.down, m.inter),
            (Ffn::Moe(m), Target::Shared | Target::Mlp) => {
                let s = m.shared.as_ref().expect("a MoE without a shared expert");
                (&s.down, s.inter)
            }
            (Ffn::Moe(m), Target::Expert(e)) => (&m.experts.down[e], m.experts.inter),
        };
        let mut one = vec![0f32; inter];
        one[n] = 1.0;
        let mut y = vec![0f32; h];
        linear(down, h, inter, &one, 1, &mut y);
        y
    }

    /// Weight bytes read per token.
    pub(crate) fn streamed_bytes(&self) -> usize {
        match self {
            Ffn::Dense(m) => m.bytes(),
            // The shared expert and top_k of the routed ones.
            Ffn::Moe(m) => m.shared.as_ref().map_or(0, |s| s.bytes()) + m.experts.bytes_per_token(),
        }
    }
}

impl<'a> Attn<'a> {
    pub(crate) fn bytes(&self) -> usize {
        self.lins().iter().map(|l| l.bytes()).sum()
    }
    pub(crate) fn lins(&self) -> Vec<&Lin<'a>> {
        let mut v = vec![&self.q, &self.k, &self.v, &self.o];
        if let Some(ix) = &self.indexer {
            v.extend(ix.lins());
        }
        v.extend(&self.head_gate);
        v
    }
}

pub(crate) struct QLayer<'a> {
    pub(crate) mixer: Mixer<'a>,
    pub(crate) ln_in: Vec<f32>,   // 1 + w
    pub(crate) ln_post: Vec<f32>, // 1 + w
    /// LFM3's sandwich norms: on the mixer's output and on the MLP's, before the residual.
    pub(crate) post: Option<[Vec<f32>; 2]>,
    pub(crate) ffn: Ffn<'a>,
}

pub struct QwenModel<'a> {
    pub cfg: QwenConfig,
    pub quant: Quant,
    pub(crate) embed: Table<'a>,
    pub(crate) layers: Vec<QLayer<'a>>,
    pub(crate) final_norm: Vec<f32>,
    pub(crate) lm_head: Lin<'a>,
    pub(crate) inv_freq: Vec<f32>,
    /// M-RoPE: the position axis (0 time, 1 height, 2 width) of each rotary frequency.
    mrope_axis: Option<Vec<u8>>,
    /// Weight streaming: unit `l` is layer `l`, unit `num_hidden_layers` the LM head.
    pub(crate) stream: Option<crate::stream::StreamHook>,
    /// Single-token decoding on the GPU (`crate::gpu::decode`), compiled on first use; None when
    /// the backend or the model cannot.
    /// Plans by intervention layout (`GpuLayout::signature`, 0 without interventions).
    gpu_plans: crate::gpu::decode::PlanCache,
    /// Streamed with on-demand experts: GPU or CPU decoding, measured (see `DeviceChoice`).
    stream_choice: crate::gpu::decode::DeviceChoice,
    /// A model too large for the card: its first layers on the host, the rest on the device
    /// ([`Hybrid`]), decided at the first plan asked for and looked at again while it runs.
    hybrid: crate::gpu::decode::HybridCell<Hybrid>,
    /// Qwen4-Exp (hyper-connections, n-gram embedding, QSA; see `crate::qwen4exp`).
    pub(crate) exp: Option<Box<crate::qwen4exp::Exp<'a>>>,
    /// LoRA modules of the MTP layer, kept until it loads (see [`QwenModel::mtp_loras`]).
    mtp_loras: std::sync::Mutex<Vec<crate::lora::LoraAdapter>>,
    /// The whole model, or one side of a model split across two machines ([`crate::split`]).
    pub(crate) part: Part,
    /// How new sessions' attention caches store keys and values ([`Self::set_kv_cache`]; None:
    /// [`crate::gpu::session_kv_fmt`] decides, as each session is made).
    kv_half: Option<crate::model::KvFmt>,
    /// A LookAtMyQuant pack's output head (row buckets of different formats), which computes the
    /// logits in place of `lm_head` (then empty; see [`crate::lamq`]).
    pub(crate) lamq_head: Option<crate::lamq::Head<'a>>,
    /// The int8 planes the CPU's decode kernels round this model's activations to
    /// ([`crate::quant::ActPlanes`]) and those of the output head's input; `None` leaves the
    /// process's (`OXINFER_ACT_PLANES`, one plane by default). [`default_act_planes`] at load:
    /// three for Qwen4's routed models.
    pub act_planes: Option<(crate::quant::ActPlanes, usize)>,
    /// The CPU's prompt GEMM where none is selected (`OXINFER_PREFILL_GEMM`,
    /// [`crate::kernels::set_prefill_gemm`]); `None`: the engine's default
    /// ([`crate::kernels::PrefillGemm::Fast`]). [`default_prompt_gemm`] at load: the exact
    /// kernels for Qwen4's routed models.
    pub prompt_gemm: Option<crate::kernels::PrefillGemm>,
}

/// The int8 planes of a model's CPU decode activations at load ([`QwenModel::act_planes`]):
/// `OXINFER_QWEN_ACT_PLANES` for every model of the family (one digit for all products, or
/// five: attention and dense projections, the experts' gate / up, their down, a dense MLP's
/// down, the output head), else [`ROUTED_DECODE_PLANES`] (the head [`HEAD_PLANES`] at most)
/// for Qwen4's routed models (`exp`: the Qwen4 architecture), else none (the process's,
/// `OXINFER_ACT_PLANES`).
pub fn default_act_planes(cfg: &QwenConfig, exp: bool) -> Option<(crate::quant::ActPlanes, usize)> {
    static E: std::sync::OnceLock<Option<(crate::quant::ActPlanes, usize)>> = std::sync::OnceLock::new();
    let env = *E.get_or_init(|| {
        let v = std::env::var("OXINFER_QWEN_ACT_PLANES").ok();
        let (p, more) = v.as_deref().and_then(crate::quant::ActPlanes::parse)?;
        Some((p, more.first().copied().unwrap_or(p.dense)))
    });
    env.or(routed_qwen4(cfg, exp).then(|| {
        (
            crate::quant::ActPlanes::all(ROUTED_DECODE_PLANES),
            ROUTED_DECODE_PLANES.min(HEAD_PLANES),
        )
    }))
}

/// The CPU prompt GEMM of a model where none is selected ([`QwenModel::prompt_gemm`]):
/// for Qwen4's routed models [`crate::kernels::routed_prompt_gemm`], which is
/// [`ROUTED_PROMPT_GEMM`] or, on an aarch64 CPU without SME, the three-plane int8 GEMM (as
/// near the float pass as makes no text part, and somewhat faster); else none (the engine's
/// default). `OXINFER_PREFILL_GEMM=fast` (or `f32`, `int8x2`) selects another.
pub fn default_prompt_gemm(cfg: &QwenConfig, exp: bool) -> Option<crate::kernels::PrefillGemm> {
    routed_qwen4(cfg, exp).then(crate::kernels::routed_prompt_gemm)
}

/// A Qwen4 model with routed experts (Qwen4-35B-A3B).
fn routed_qwen4(cfg: &QwenConfig, exp: bool) -> bool {
    exp && cfg.num_experts.is_some()
}

/// The planes of [`default_act_planes`] for a routed Qwen4 model without the environment's.
/// Its routers turn the int8 rounding of one plane into other experts at near ties, as
/// Inkling-2's do: on a DGX Spark (Qwen4-35B-A3B UD-Q4_K_M, seven prompts, 200 greedy tokens
/// each after a float prompt pass) a step is 1.8e-3 to 2.9e-2 in mean KL from the float pass
/// with one plane and six of the seven texts part from the float pass's; with two, 7.5e-6 to
/// 3.7e-3 and four part; with three, 1.6e-10 to 5.8e-5 and none does, at 26.4 to 27.4, 24.5 to
/// 25.6 and 23.1 to 24.2 tok/s (docs/qwen4.md).
pub const ROUTED_DECODE_PLANES: usize = 3;

/// Most planes of the output head's input by default (it feeds nothing back).
pub const HEAD_PLANES: usize = 2;

/// The exact prompt kernels for a routed Qwen4 model: the engine's default
/// ([`crate::kernels::PrefillGemm::Fast`]) leaves a prompt's positions 5e-3 to 4e-2 in mean KL
/// from the float pass (29 of 430 top tokens moved on a long prompt) and five of seven greedy
/// texts decoded after it part from the float pass's, whatever the steps' planes; the exact
/// kernels cost the CPU's prompt 39% of its speed on a DGX Spark at 430 tokens (171 -> 104
/// tok/s; `int8x2` 110, and 1.2e-3 away) (docs/qwen4.md).
pub const ROUTED_PROMPT_GEMM: crate::kernels::PrefillGemm = crate::kernels::PrefillGemm::Exact;

/// The gated query projection from its two halves stored apart (llama.cpp's MiniCPM5 GGUF: `q`
/// the `[nh * hd, h]` queries, `g` their gates, both in one ggml format): each head's query rows
/// then its gate rows, the layout of a checkpoint's `q_proj` (`[2 * nh * hd, h]`).
fn interleave_heads<'a>(files: &'a ModelFiles, q: &str, g: &str, nh: usize, hd: usize, h: usize) -> Result<Lin<'a>> {
    let (Some(qm), Some(gm)) = (files.ggml(q), files.ggml(g)) else {
        bail!("{q} / {g}: separate query and gate projections are read from GGUF files only");
    };
    let ((kq, bq), (kg, bg)) = (qm?, gm?);
    if kq != kg {
        bail!("{q} ({kq:?}) and {g} ({kg:?}): the query and gate projections must share a format");
    }
    let row = kq.row_bytes(h);
    if bq.len() != nh * hd * row || bg.len() != nh * hd * row {
        bail!("{q} / {g}: expected [{}, {h}] each", nh * hd);
    }
    let mut pv = crate::quant::PageVec::<u8>::zeroed(2 * nh * hd * row);
    let head = hd * row;
    for (i, d) in pv.chunks_mut(2 * head).enumerate() {
        d[..head].copy_from_slice(&bq[i * head..(i + 1) * head]);
        d[head..].copy_from_slice(&bg[i * head..(i + 1) * head]);
    }
    Ok(Lin::gguf(crate::ggml::GgufMatrix {
        kind: kq,
        data: crate::quant::QBuf::from(pv),
        n_out: 2 * nh * hd,
        n_in: h,
        block_scales: None,
        x4: false,
    }))
}

/// Attaches `ad`'s modules of a full-attention block at `p` (`layers.N.self_attn.`): `dims` are
/// the query (with its gate), attention output, key / value and hidden widths, `rows` the stored
/// query and key row orders (Llama GGUF).
pub(crate) fn lora_attn(
    ad: &mut crate::lora::LoraAdapter,
    a: &mut Attn,
    p: &str,
    dims: [usize; 4],
    rows: [&Option<Vec<usize>>; 2],
) -> Result<()> {
    let [qw, ow, kvw, h] = dims;
    ad.attach(&mut a.q, &format!("{p}q_proj"), qw, h, rows[0].as_deref(), None)?;
    ad.attach(&mut a.k, &format!("{p}k_proj"), kvw, h, rows[1].as_deref(), None)?;
    ad.attach(&mut a.v, &format!("{p}v_proj"), kvw, h, None, None)?;
    ad.attach(&mut a.o, &format!("{p}o_proj"), h, ow, None, None)
}

/// Attaches `ad`'s modules of a feed-forward block at `p` (`layers.N.mlp.`): a dense MLP, or a
/// MoE's routed experts (one update per expert, in either PEFT layout) and shared expert.
pub(crate) fn lora_ffn(ad: &mut crate::lora::LoraAdapter, f: &mut Ffn, p: &str, h: usize) -> Result<()> {
    let (m, p) = match f {
        Ffn::Dense(m) => (m, p.to_string()),
        Ffn::Moe(moe) => {
            ad.attach_experts(&mut moe.experts, &format!("{p}experts"), h)?;
            match &mut moe.shared {
                Some(s) => (s, format!("{p}shared_expert.")),
                None => return Ok(()),
            }
        }
    };
    let inter = m.inter;
    ad.attach(&mut m.gate, &format!("{p}gate_proj"), inter, h, None, None)?;
    ad.attach(&mut m.up, &format!("{p}up_proj"), inter, h, None, None)?;
    ad.attach(&mut m.down, &format!("{p}down_proj"), h, inter, None, None)
}

/// Most tokens of a multi-token GPU pass (speculative verification).
pub const MULTI_TOKENS: usize = 16;
/// Independent Qwen4 and dense GGUF sessions can share a wider exact plan on GB10.
/// Each session still advances by one token.
pub(crate) const QWEN4_ROWS: usize = 32;

/// Recurrent state of one Gated DeltaNet layer.
#[derive(Clone)]
pub struct GdnState {
    // Page-aligned and never reallocated: GPU decoding updates them in place (`gpu::decode`).
    pub(crate) s: crate::quant::PageVec<f32>,    // [n_v, hd_k, hd_v]
    pub(crate) conv: crate::quant::PageVec<f32>, // [K-1, conv_dim]: the last K-1 raw conv inputs (oldest first)
}

/// What a recording forward (`QwenModel::forward_hidden_rec`) keeps of one Gated DeltaNet layer
/// so the session can rewind to any position inside the span: unlike a KV cache, the recurrent
/// state cannot be truncated, so the state before the span and the delta rule's per-token inputs
/// are kept, and a rewind replays the rule over the kept tokens (the same arithmetic as the
/// forward, so bit-identical). Keeping every intermediate state instead would cost 151 MB per
/// token on Qwen3.8-27B; this is one state plus ~45 KB per token. Buffers are reused.
#[derive(Clone, Default)]
pub(crate) struct GdnRecord {
    s0: Vec<f32>,    // state before the span
    c: Vec<f32>,     // [t, conv_dim]: conv outputs (after SiLU)
    b: Vec<f32>,     // [t, n_v]
    a: Vec<f32>,     // [t, n_v]
    qkv: Vec<f32>,   // [t, conv_dim]: raw conv inputs
    conv0: Vec<f32>, // conv state before the span
    conv_dim: usize,
    rule: DeltaRule,
    /// A lightning layer's record (MiniMax-01) in place of the above.
    lightning: Option<crate::minimax::LightningRec>,
}

/// The shapes and per-head constants of one layer's gated delta rule.
#[derive(Clone, Default)]
struct DeltaRule {
    nk: usize,
    nv: usize,
    hdk: usize,
    hdv: usize,
    tiled: bool,
    decay_coef: Vec<f32>,
    dt_bias: Vec<f32>,
}

/// CPU gated delta rule for ZONOS3-Small, with equally wide keys and
/// values and adjacent value heads sharing each query/key pair.
#[allow(clippy::too_many_arguments)]
pub(crate) fn grouped_delta(
    state: &mut [f32],
    c: &[f32],
    a: &[f32],
    b: &[f32],
    decay: &[f32],
    bias: &[f32],
    nk: usize,
    hd: usize,
    out: &mut [f32],
) {
    let nv = decay.len();
    let t = a.len() / nv;
    assert!(nk > 0 && hd > 0 && nv.is_multiple_of(nk));
    assert_eq!(nv, bias.len());
    assert_eq!(t * nv, a.len());
    assert_eq!(a.len(), b.len());
    assert_eq!(t.strict_mul(2 * nk + nv).strict_mul(hd), c.len());
    assert_eq!(nv.strict_mul(hd).strict_mul(hd), state.len());
    assert_eq!(a.len().strict_mul(hd), out.len());
    DeltaRule {
        nk,
        nv,
        hdk: hd,
        hdv: hd,
        tiled: false,
        decay_coef: decay.to_vec(),
        dt_bias: bias.to_vec(),
    }
    .run(state, c, b, a, t, Some(out));
}

impl DeltaRule {
    /// Runs the gated delta rule over `t` tokens of conv outputs `c` (`[t, 2 * key_dim +
    /// value_dim]`) and gate inputs `b`, `a` (`[t, n_v]`), updating the state `s` in place and,
    /// if given, writing each token's output to `out` (`[t, value_dim]`). Parallel over value
    /// heads.
    fn run(&self, s: &mut [f32], c: &[f32], b: &[f32], a: &[f32], t: usize, out: Option<&mut [f32]>) {
        let (hdk, hdv) = (self.hdk, self.hdv);
        let op = out.map(|o| SendPtrF(o.as_mut_ptr()));
        let sp = SendPtrF(s.as_mut_ptr());
        pool::run(self.nv, &|hv| {
            // SAFETY: each head owns its own state slab and output columns.
            let s = unsafe { std::slice::from_raw_parts_mut(sp.get().add(hv * hdk * hdv), hdk * hdv) };
            // The same element-wise arithmetic at any vector width (no fused multiply-adds).
            #[cfg(target_arch = "x86_64")]
            {
                if crate::kernels::simd::avx512() {
                    // SAFETY: AVX-512F was detected.
                    return unsafe { self.head_avx512(s, c, b, a, t, hv, op) };
                }
                if crate::kernels::simd::avx2() {
                    // SAFETY: AVX2 was detected.
                    return unsafe { self.head_avx2(s, c, b, a, t, hv, op) };
                }
            }
            self.head(s, c, b, a, t, hv, op)
        });
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn head_avx512(&self, s: &mut [f32], c: &[f32], b: &[f32], a: &[f32], t: usize, hv: usize, op: Option<SendPtrF>) {
        self.head(s, c, b, a, t, hv, op)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn head_avx2(&self, s: &mut [f32], c: &[f32], b: &[f32], a: &[f32], t: usize, hv: usize, op: Option<SendPtrF>) {
        self.head(s, c, b, a, t, hv, op)
    }

    /// Value head `hv` of [`Self::run`] over its state `s` (`[hdk, hdv]`). Per token the rule is
    /// two passes over the state: decay it and read `k^T S`, then add `k (x) delta` and read
    /// `q^T S`. A token's second pass and the next token's first are done as one here (each
    /// element takes the same operations in the same order), so the state is read and written
    /// once per token instead of twice, except for the first and the last pass of the span.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn head(&self, s: &mut [f32], c: &[f32], b: &[f32], a: &[f32], t: usize, hv: usize, op: Option<SendPtrF>) {
        if t == 0 {
            return;
        }
        if self.hdk == 128 && self.hdv == 128 {
            self.head_inner(s, c, b, a, t, hv, op, [[0.0; 128]; 4], [0.0; 128], [0.0; 128]);
        } else {
            let rows = std::array::from_fn(|_| vec![0.0; self.hdk]);
            self.head_inner(s, c, b, a, t, hv, op, rows, vec![0.0; self.hdv], vec![0.0; self.hdv]);
        }
    }

    /// Qwen's 128-wide key and value heads keep six short working
    /// vectors on the stack. Fixed bounds let the compiler keep the
    /// running dot products in vector registers across state rows.
    /// Other shapes take the same recurrence with dynamic dimensions.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn head_inner<B: AsMut<[f32]>>(
        &self,
        s: &mut [f32],
        c: &[f32],
        b: &[f32],
        a: &[f32],
        t: usize,
        hv: usize,
        op: Option<SendPtrF>,
        mut rows: [B; 4],
        mut kvmem: B,
        mut delta: B,
    ) {
        let [mut qn, mut kn, mut qn2, mut kn2] = rows.each_mut().map(|r| r.as_mut());
        let (kvmem, delta) = (kvmem.as_mut(), delta.as_mut());
        let (nk, nv, hdk, hdv) = (self.nk, self.nv, qn.len(), kvmem.len());
        let (key_dim, value_dim) = (nk * hdk, nv * hdv);
        let conv_dim = 2 * key_dim + value_dim;
        let rep = nv / nk;
        let qscale = (hdk as f32).powf(-0.5);
        let hk = if self.tiled { hv % nk } else { hv / rep };
        // Token `i`'s normalized query and key, and its (beta, decay).
        let prep = |i: usize, qn: &mut [f32], kn: &mut [f32]| -> (f32, f32) {
            let row = &c[i * conv_dim..(i + 1) * conv_dim];
            let qv = &row[hk * hdk..(hk + 1) * hdk];
            let kv = &row[key_dim + hk * hdk..key_dim + (hk + 1) * hdk];
            let qn_inv = (qv.iter().map(|x| x * x).sum::<f32>() + 1e-6).sqrt().recip();
            let kn_inv = (kv.iter().map(|x| x * x).sum::<f32>() + 1e-6).sqrt().recip();
            for d in 0..hdk {
                qn[d] = qv[d] * qn_inv * qscale;
                kn[d] = kv[d] * kn_inv;
            }
            let beta = 1.0 / (1.0 + fast_exp(-b[i * nv + hv]));
            let ga = a[i * nv + hv] + self.dt_bias[hv];
            let softplus = if ga > 20.0 { ga } else { (1.0 + ga.exp()).ln() };
            (beta, (self.decay_coef[hv] * softplus).exp())
        };
        let (mut beta, decay) = prep(0, qn, kn);
        // S *= decay; kvmem = k^T S
        for dk in 0..hdk {
            let srow = &mut s[dk * hdv..(dk + 1) * hdv];
            let kd = kn[dk];
            for j in 0..hdv {
                srow[j] *= decay;
                kvmem[j] += srow[j] * kd;
            }
        }
        for i in 0..t {
            let vv = &c[i * conv_dim + 2 * key_dim + hv * hdv..i * conv_dim + 2 * key_dim + (hv + 1) * hdv];
            for j in 0..hdv {
                delta[j] = (vv[j] - kvmem[j]) * beta;
            }
            let next = (i + 1 < t).then(|| prep(i + 1, qn2, kn2));
            // SAFETY: each (token, head) output slice is written by this head only.
            let mut o = op.map(|op| unsafe { std::slice::from_raw_parts_mut(op.get().add(i * value_dim + hv * hdv), hdv) });
            if let Some(o) = o.as_deref_mut() {
                o.fill(0.0);
            }
            // S += k (x) delta; out = q^T S; then the next token's S *= decay; kvmem = k^T S.
            match (o, next) {
                // With 128 value columns, streaming the full output, key sum and
                // delta on every row overwhelms the vector registers on NEON.
                // Accumulate one cache line at a time, preserving row order.
                #[cfg(target_arch = "aarch64")]
                (Some(o), Some((_, decay2))) if hdv == 128 => {
                    const N: usize = 16;
                    for start in (0..128).step_by(N) {
                        let mut dot = [0f32; N];
                        let mut mem = [0f32; N];
                        for dk in 0..hdk {
                            let srow = &mut s[dk * 128 + start..dk * 128 + start + N];
                            let (kd, qd, kd2) = (kn[dk], qn[dk], kn2[dk]);
                            for j in 0..N {
                                let v = srow[j] + kd * delta[start + j];
                                dot[j] += v * qd;
                                let w = v * decay2;
                                srow[j] = w;
                                mem[j] += w * kd2;
                            }
                        }
                        kvmem[start..start + N].copy_from_slice(&mem);
                        o[start..start + N].copy_from_slice(&dot);
                    }
                }
                (Some(o), Some((_, decay2))) => {
                    kvmem.fill(0.0);
                    for dk in 0..hdk {
                        let srow = &mut s[dk * hdv..(dk + 1) * hdv];
                        let (kd, qd, kd2) = (kn[dk], qn[dk], kn2[dk]);
                        for j in 0..hdv {
                            let v = srow[j] + kd * delta[j];
                            o[j] += v * qd;
                            let w = v * decay2;
                            srow[j] = w;
                            kvmem[j] += w * kd2;
                        }
                    }
                }
                (None, Some((_, decay2))) => {
                    kvmem.fill(0.0);
                    for dk in 0..hdk {
                        let srow = &mut s[dk * hdv..(dk + 1) * hdv];
                        let (kd, kd2) = (kn[dk], kn2[dk]);
                        for j in 0..hdv {
                            let w = (srow[j] + kd * delta[j]) * decay2;
                            srow[j] = w;
                            kvmem[j] += w * kd2;
                        }
                    }
                }
                (Some(o), None) => {
                    for dk in 0..hdk {
                        let srow = &mut s[dk * hdv..(dk + 1) * hdv];
                        let (kd, qd) = (kn[dk], qn[dk]);
                        for j in 0..hdv {
                            srow[j] += kd * delta[j];
                            o[j] += srow[j] * qd;
                        }
                    }
                }
                (None, None) => {
                    for dk in 0..hdk {
                        let srow = &mut s[dk * hdv..(dk + 1) * hdv];
                        let kd = kn[dk];
                        for j in 0..hdv {
                            srow[j] += kd * delta[j];
                        }
                    }
                }
            }
            if let Some((beta2, _)) = next {
                beta = beta2;
                std::mem::swap(&mut qn, &mut qn2);
                std::mem::swap(&mut kn, &mut kn2);
            }
        }
    }
}

#[test]
fn delta_head_scratch_matches_dynamic_rows() {
    let mut seed = 735u32;
    let mut values = |n: usize| {
        (0..n)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (seed >> 8) as f32 / 8_388_608.0 - 1.0
            })
            .collect::<Vec<_>>()
    };
    let (nk, nv) = (2, 4);
    for (hdk, hdv) in [(128, 128), (48, 32)] {
        let dim = 2 * nk * hdk + nv * hdv;
        for (t, tiled) in [(1, false), (3, true), (6, false)] {
            let rule = DeltaRule {
                nk,
                nv,
                hdk,
                hdv,
                tiled,
                decay_coef: vec![-0.75; nv],
                dt_bias: values(nv),
            };
            let c = values(dim * t);
            let (a, b) = (values(nv * t), values(nv * t));
            let initial = values(nv * hdk * hdv);
            let mut expected = initial.clone();
            let mut rows = vec![0.0; t * nv * hdv];
            // Exercise the dynamic buffers even at the specialized width.
            for (hv, s) in expected.chunks_exact_mut(hdk * hdv).enumerate() {
                let keys = std::array::from_fn(|_| vec![0.0; hdk]);
                rule.head_inner(
                    s,
                    &c,
                    &b,
                    &a,
                    t,
                    hv,
                    Some(SendPtrF(rows.as_mut_ptr())),
                    keys,
                    vec![0.0; hdv],
                    vec![0.0; hdv],
                );
            }
            let mut state = initial.clone();
            let mut output = vec![0.0; rows.len()];
            rule.run(&mut state, &c, &b, &a, t, Some(&mut output));
            let exact = |a: &[f32], b: &[f32]| a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits());
            assert!(exact(&state, &expected), "state at {hdk}x{hdv}, t={t}");
            assert!(exact(&output, &rows), "output at {hdk}x{hdv}, t={t}");
            // One token at a time never fuses adjacent updates. Check both
            // outputs and carried state against this independent path.
            let mut separate = initial.clone();
            for i in 0..t {
                let out = &mut output[i * nv * hdv..(i + 1) * nv * hdv];
                rule.run(
                    &mut separate,
                    &c[i * dim..][..dim],
                    &b[i * nv..][..nv],
                    &a[i * nv..][..nv],
                    1,
                    Some(out),
                );
            }
            assert!(exact(&separate, &expected), "separate state at {hdk}x{hdv}, t={t}");
            assert!(exact(&output, &rows), "separate output at {hdk}x{hdv}, t={t}");
            let mut state = initial;
            rule.run(&mut state, &c, &b, &a, t, None);
            assert!(exact(&state, &expected), "state only at {hdk}x{hdv}, t={t}");
        }
    }
}

/// A run of vision tokens (one image, or one temporal patch of a video) in the sequence: `gh` x
/// `gw` tokens in row-major order from position `start`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VisionSpan {
    pub start: usize,
    pub gh: usize,
    pub gw: usize,
}

/// M-RoPE positions `[time, height, width]` of positions `start..start + t` given the vision
/// spans of the sequence (sorted by start), as `get_rope_index` assigns them: a span's tokens sit
/// at `(s, s + row, s + col)` from the position `s` its first token would have had, and the text
/// after it continues from `s + max(gh, gw)`. Text before any span gets its plain index.
pub fn mrope_positions(spans: &[VisionSpan], start: usize, t: usize) -> Vec<[usize; 3]> {
    let mut out = Vec::with_capacity(t);
    let mut si = 0;
    // Rope position minus sequence index for text after the spans passed so far.
    let mut delta: isize = 0;
    for p in start..start + t {
        while si < spans.len() && p >= spans[si].start + spans[si].gh * spans[si].gw {
            let sp = spans[si];
            delta += sp.gh.max(sp.gw) as isize - (sp.gh * sp.gw) as isize;
            si += 1;
        }
        match spans.get(si) {
            Some(sp) if p >= sp.start => {
                let base = (sp.start as isize + delta) as usize;
                let k = p - sp.start;
                out.push([base, base + k / sp.gw, base + k % sp.gw]);
            }
            _ => {
                let q = (p as isize + delta) as usize;
                out.push([q, q, q]);
            }
        }
    }
    out
}

/// A multi-token GPU pass of a session (see [`QwenModel::gpu_verify`]): its plan, its span, and
/// the recurrent states from before it.
#[derive(Clone)]
pub(crate) struct GpuRec {
    pub(crate) plan: std::sync::Arc<dyn crate::gpu::decode::DecodePlan>,
    pub(crate) start: usize,
    pub(crate) len: usize,
    /// Gated DeltaNet delta-rule and conv states before the pass, in the plan's state order.
    pub(crate) states: Vec<Vec<f32>>,
}

/// The buffers of a [`GpuRec`]'s states between two multi-token GPU passes with one-token steps
/// in between (a speculative round after plain ones): the next pass copies the states into them
/// instead of allocating them again (Qwen3.8-27B's are 149 MB: on a DGX Spark a verification of
/// two or three drafts after plain steps took 131 to 134 ms with the allocation and 95 to 101
/// without, and the step after it 92 ms against 88). Not part of a session's state: a clone
/// has none.
#[derive(Default)]
pub(crate) struct SnapSpare(pub(crate) Vec<Vec<f32>>);

impl Clone for SnapSpare {
    fn clone(&self) -> Self {
        Self::default()
    }
}

#[derive(Clone)]
pub struct QwenSession {
    pub(crate) kv: Vec<Option<LayerCache>>,
    pub(crate) gdn: Vec<Option<GdnState>>,
    pub(crate) rec: Vec<GdnRecord>,
    /// `(start, len)` of the positions recorded by the last forward, if it recorded.
    pub(crate) rec_span: Option<(usize, usize)>,
    /// The last forward when it was a multi-token GPU pass (speculative verification): what a
    /// rewind inside it needs.
    pub(crate) gpu_rec: Option<Box<GpuRec>>,
    /// The last [`GpuRec`]'s buffers once a one-token step has ended it ([`SnapSpare`]).
    pub(crate) gpu_snap: SnapSpare,
    /// Vision token runs of the conversation (M-RoPE), sorted by start.
    pub(crate) spans: Vec<VisionSpan>,
    pub pos: usize,
    /// Device state of GPU decoding (KV cache copies).
    pub(crate) gpu: crate::gpu::decode::Slot,
    /// The recurrent states are as the last GPU step left them (see
    /// [`crate::gpu::decode::Step::states_kept`]); every CPU write clears it.
    pub(crate) gpu_states_kept: bool,
    /// The second set of buffers for the recurrent states, where a device step writes the new
    /// ones beside the old ([`crate::gpu::decode::DecodePlan::step_aside`]).
    pub(crate) states_spare: crate::gpu::decode::SpareStates,
    /// Runtime interventions ([`crate::intervene`]).
    pub iv: crate::intervene::State,
    /// Layers whose output (the residual stream after the layer, before the final norm, as
    /// transformers' `hidden_states[l + 1]`) the next forward passes record into `captured`.
    pub capture: Vec<usize>,
    /// `(layer, [t, hidden])` recorded by the forward passes for `capture`, in pass order.
    pub captured: Vec<(usize, Vec<f32>)>,
    /// Explicit `[time, height, width]` RoPE positions by sequence index, overriding the ones
    /// derived from the vision spans (for pipelines that pass their own `position_ids`; prompt
    /// passes of several tokens).
    pub positions: Option<Vec<[usize; 3]>>,
    /// The cached positions each token of the next pass attends, by its index in the pass (None:
    /// all up to its own). A padded prompt as transformers runs it with an attention mask: a
    /// padding token sees the prompt's tokens and no padding (FLUX.2's text conditioning, see
    /// `crate::flux2`). Multi-token CPU passes only: set `capture` with it, which keeps a pass
    /// off the device plans.
    pub attend: Option<Box<Attend>>,
    /// DeepStack vision features (Qwen3-VL): `(layer, position, [n, hidden])` rows added to the
    /// residual stream of the `n` tokens from sequence index `position` after `layer` (the
    /// outputs recorded for `capture` are the layer's own, before the addition). Multi-token
    /// CPU passes only (prompt encoding).
    pub deepstack: Option<Box<DeepStack>>,
    /// Qwen4-Exp state (n-gram contexts and conv, indexer keys; see `crate::qwen4exp`).
    pub(crate) exp: Option<Box<crate::qwen4exp::ExpSession>>,
    /// Checkpoints of earlier positions, lowest first ([`QwenSession::checkpoint`]; shared by
    /// the session's copies).
    pub(crate) checkpoints: Vec<std::sync::Arc<Checkpoint>>,
    /// The allocations of the checkpoints a session that started over had
    /// ([`QwenModel::renew_session`]), empty, for its next ones: at most [`Self::SPARE`].
    spare: Vec<Vec<f32>>,
    /// The session's other half on a worker, when the model is the front of a split one
    /// ([`crate::split`]).
    pub(crate) split: Option<Box<crate::split::Sess>>,
}

/// What a session with recurrent layers cannot rebuild of an earlier position once it has gone
/// further: every Gated DeltaNet (or conv, lightning) layer's recurrent and convolution states
/// as they were there, and Qwen4-Exp's n-gram conv state. The attention layers' KV caches (and
/// Qwen4-Exp's indexer keys and n-gram contexts) keep every position, so they are cut back.
/// See [`QwenSession::checkpoint`].
pub(crate) struct Checkpoint {
    pos: usize,
    /// The recurrent states, in the order of [`QwenSession::recurrent_states`], one after the
    /// other in one allocation (which goes back to the system when the checkpoint is dropped:
    /// as a vector per state, about 2 MB each for Qwen4-35B-A3B, the allocator kept the freed
    /// ones, 1.8 GB of them after 21 requests on 8 sessions).
    states: Vec<f32>,
    /// The length of each state.
    lens: Vec<usize>,
}

/// The attention lists of a session's next pass (see [`QwenSession::attend`]).
#[derive(Clone, Debug, Default)]
pub struct Attend(pub Vec<Option<Vec<u32>>>);

/// The DeepStack rows of a session (see [`QwenSession::deepstack`]).
#[derive(Clone, Debug, Default)]
pub struct DeepStack(pub Vec<(usize, usize, Vec<f32>)>);

impl QwenSession {
    /// The checkpoints' allocations a session that starts over keeps for its next ones: as
    /// many as a conversation's prompt takes ([`crate::engine::EngineOptions::prompt_checkpoints`]'
    /// default and one).
    const SPARE: usize = 3;

    /// Bytes of memory its caches hold: the KV caches (host and device copies), the recurrent
    /// states and what the last recording forward or multi-token GPU pass kept to rewind them.
    pub fn cache_bytes(&self) -> usize {
        let kv: usize = self.kv.iter().flatten().map(LayerCache::heap_bytes).sum();
        let gdn: usize = self.gdn.iter().flatten().map(|g| (g.s.len() + g.conv.len()) * 4).sum();
        let rec: usize = self
            .rec
            .iter()
            .map(|r| (r.s0.capacity() + r.c.capacity() + r.b.capacity() + r.a.capacity() + r.qkv.capacity() + r.conv0.capacity()) * 4)
            .sum();
        let snap: usize = self
            .gpu_rec
            .iter()
            .flat_map(|r| &r.states)
            .chain(&self.gpu_snap.0)
            .map(|s| s.capacity() * 4)
            .sum();
        let spare: usize = self.spare.iter().map(|s| s.capacity() * 4).sum();
        kv + gdn + rec + snap + spare + self.states_spare.bytes() + self.gpu.bytes()
    }
}

impl QwenSession {
    /// Declares `gh` x `gw` vision tokens (row-major, one image or one temporal patch of a video)
    /// at sequence position `start` (at or after `pos`), before they are fed: they take M-RoPE
    /// positions, and the text after them continues from `max(gh, gw)` positions later.
    pub fn add_vision_span(&mut self, start: usize, gh: usize, gw: usize) {
        debug_assert!(start >= self.pos && gh > 0 && gw > 0);
        let sp = VisionSpan { start, gh, gw };
        let i = self.spans.partition_point(|s| s.start < start);
        self.spans.insert(i, sp);
    }

    /// The declared vision spans.
    pub fn vision_spans(&self) -> &[VisionSpan] {
        &self.spans
    }

    /// Rewinds to `pos` tokens (dropping later KV entries and restoring the recurrent states).
    /// Positions up to the end of the last forward are always fine; earlier ones need that
    /// forward to have been a recording one (`forward_hidden_rec`) that started before `pos`.
    pub fn rewind(&mut self, pos: usize) -> Result<()> {
        if pos >= self.pos {
            return Ok(());
        }
        self.gpu_states_kept = false;
        self.checkpoints.retain(|c| c.pos <= pos);
        if let Some(e) = &mut self.exp {
            // After a GPU pass the n-gram conv state is replayed with the recurrent states below.
            if self.gpu_rec.is_some() {
                e.rewind_keys(pos);
            } else {
                e.rewind(pos, self.rec_span)?;
            }
        }
        let has_gdn = self.gdn.iter().any(|g| g.is_some());
        if has_gdn && let Some(r) = self.gpu_rec.take() {
            // A GPU verification pass: the states from before it, then its first tokens again on
            // the GPU (the same kernels as one-token steps).
            if pos <= r.start || pos > r.start + r.len {
                bail!("cannot rewind to {pos}: the GPU pass covered {}..{}", r.start, r.start + r.len);
            }
            let QwenSession { gdn, exp, gpu, .. } = self;
            let mut states = crate::qwen4exp::recurrent_states_of(gdn, exp.as_deref_mut());
            // (In parallel, as the pass copied them: with Qwen3.8-27B's 149 MB one after the
            // other a rejected draft's rewind took 17 to 18 ms on a DGX Spark, 12 to 17 so.)
            // A plan that kept them on the device restores them there (no host snapshot).
            let on_device = r.states.is_empty() && r.plan.snapshots_states();
            if !on_device && (states.len() != r.states.len() || states.iter().zip(&r.states).any(|(a, b)| a.len() != b.len())) {
                bail!("cannot rewind to {pos}: the GPU pass kept other states");
            }
            let jobs: Vec<(usize, usize, usize)> = r
                .states
                .iter()
                .zip(states.iter_mut())
                .map(|(s, d)| (s.as_ptr() as usize, d.as_mut_ptr() as usize, s.len()))
                .collect();
            let put = || {
                crate::pool::run(jobs.len(), &|i| {
                    let (s, d, n) = jobs[i];
                    // SAFETY: each job copies one snapshot into its own state, of the same length.
                    unsafe { std::ptr::copy_nonoverlapping(s as *const f32, d as *mut f32, n) };
                });
            };
            put();
            let mut ok = r.plan.replay_recurrent(gpu, &mut states, pos - r.start);
            if !ok && !on_device {
                // With the host's copy of the states from before the pass: put back, and the
                // replay again, once, which is then the replay that did not fail.
                put();
                ok = r.plan.replay_recurrent(gpu, &mut states, pos - r.start);
            }
            if !ok {
                // (The states are the pass's first, with a part of the kept tokens' rule
                // applied or none: no position's. Not an error a caller may go on from.)
                crate::gpu::pass_lost(
                    "left the recurrent states of a conversation between two positions (the replay of a verification pass's kept tokens)",
                );
            }
            drop(states);
            // (The buffers stay for the next pass.)
            self.gpu_snap = SnapSpare(r.states);
            // The replay wrote the device's states back: they are the host's, nothing to upload
            // before the next step (50 MB, 5 to 7 ms on an RTX 5080 for Qwen3.5-4B).
            self.gpu_states_kept = true;
        } else if has_gdn {
            let Some((start, len)) = self.rec_span else {
                bail!("cannot rewind the recurrent state to {pos}: the last forward did not record");
            };
            if pos <= start || pos > start + len {
                bail!("cannot rewind to {pos}: recorded span is {start}..{}", start + len);
            }
            let i = pos - start - 1; // the last kept token, within the span
            for (st, rec) in self.gdn.iter_mut().zip(&self.rec) {
                let Some(st) = st else { continue };
                if let Some(lr) = &rec.lightning {
                    lr.replay(&mut st.s, i + 1);
                    continue;
                }
                let nv = rec.rule.nv;
                // (An LFM3 conv layer has no delta rule: its record is the conv inputs alone.)
                if nv > 0 {
                    st.s.copy_from_slice(&rec.s0);
                    rec.rule
                        .run(&mut st.s, &rec.c, &rec.b[..(i + 1) * nv], &rec.a[..(i + 1) * nv], i + 1, None);
                }
                // The conv state is the last K-1 raw inputs up to and including token i.
                let cd = rec.conv_dim;
                let keep = st.conv.len() / cd;
                for slot in 0..keep {
                    let ti = (i + 1) as isize - keep as isize + slot as isize;
                    let src = if ti >= 0 {
                        &rec.qkv[ti as usize * cd..(ti as usize + 1) * cd]
                    } else {
                        let o = (keep as isize + ti) as usize;
                        &rec.conv0[o * cd..(o + 1) * cd]
                    };
                    st.conv[slot * cd..(slot + 1) * cd].copy_from_slice(src);
                }
            }
            self.rec_span = Some((start, i + 1));
        }
        for c in self.kv.iter_mut().flatten() {
            c.truncate(pos);
        }
        self.spans.retain(|s| s.start < pos);
        self.pos = pos;
        Ok(())
    }
}

impl QwenSession {
    /// Whether the session takes [checkpoints](QwenSession::checkpoint): it has recurrent layers
    /// or Qwen4-Exp's n-gram and indexer state (which cannot be cut back otherwise), and is not
    /// fed explicit positions.
    pub fn checkpointable(&self) -> bool {
        self.positions.is_none() && (self.exp.is_some() || self.gdn.iter().any(Option::is_some) || self.split_recurrent())
    }

    /// The model is split and some layer of its other half keeps a recurrent state.
    fn split_recurrent(&self) -> bool {
        self.split.as_ref().is_some_and(|s| s.recurrent)
    }

    /// Takes a `Checkpoint` of the current position (none when there is one already, `max` is
    /// 0 or the session is not [checkpointable](QwenSession::checkpointable)), keeping at most
    /// `max`: past that the lowest one (a shared prefix, say) and the newest stay, the second
    /// lowest goes. Each holds the recurrent layers' states and Qwen4-Exp's n-gram conv state,
    /// read from the host's buffers, which GPU decoding (one step or a chain of them) leaves up
    /// to date after every call (a batched step's, kept on the device, are brought down):
    /// Qwen3.5-4B about 50 MB, Qwen3.8-27B about 150 MB, Qwen4-35B-A3B 66 MB. Qwen4-Exp's
    /// n-gram contexts and indexer keys keep every position and are cut back, as the KV caches.
    pub fn checkpoint(&mut self, max: usize) {
        let pos = self.pos;
        if max == 0 || pos == 0 || !self.checkpointable() || self.has_checkpoint(pos) {
            return;
        }
        // (Copied in parallel, a state a job: the copy is new memory, whose pages the threads
        // then fault in together. One after the other, two checkpoints of 66 MB took 17 to
        // 46 ms of a Qwen4-35B-A3B prompt on a DGX Spark; so, under 10.)
        let mut spare = std::mem::take(&mut self.spare);
        let srcs = self.recurrent_states();
        let lens: Vec<usize> = srcs.iter().map(|s| s.len()).collect();
        let total: usize = lens.iter().sum();
        // (A session that started over kept its checkpoints' allocations: 66 MB each for
        // Qwen4-35B-A3B, which the system otherwise takes back and hands out again, zeroed.)
        let mut states: Vec<f32> = match spare.iter().position(|s| s.capacity() >= total) {
            Some(i) => spare.swap_remove(i),
            None => Vec::with_capacity(total),
        };
        let base = states.as_mut_ptr() as usize;
        let jobs: Vec<(usize, usize, usize)> = srcs
            .iter()
            .scan(0, |at, s| {
                let job = (s.as_ptr() as usize, base + *at * std::mem::size_of::<f32>(), s.len());
                *at += s.len();
                Some(job)
            })
            .collect();
        crate::pool::run(jobs.len(), &|i| {
            let (s, d, n) = jobs[i];
            // SAFETY: each job fills its own part of the allocation, of its state's length.
            unsafe { std::ptr::copy_nonoverlapping(s as *const f32, d as *mut f32, n) };
        });
        drop(srcs);
        self.spare = spare;
        // SAFETY: the jobs wrote the `total` floats of the allocation.
        unsafe { states.set_len(total) };
        if std::env::var_os("OXINFER_DEBUG").is_some() {
            eprintln!("[Qwen: checkpoint of position {pos}, {:.1} MB]", total as f64 * 4e-6);
        }
        // The other half of a split model takes its own, of the same position.
        if let Some(sp) = &self.split
            && let Err(e) = sp.checkpoint(pos, max)
        {
            panic!("split: the worker failed to take a checkpoint: {e:#}");
        }
        let at = self.checkpoints.partition_point(|c| c.pos < pos);
        self.checkpoints.insert(at, std::sync::Arc::new(Checkpoint { pos, states, lens }));
        while self.checkpoints.len() > max {
            self.checkpoints.remove(if max > 1 { 1 } else { 0 });
        }
    }

    /// Whether there is a checkpoint of position `pos`.
    pub fn has_checkpoint(&self, pos: usize) -> bool {
        self.checkpoints.iter().any(|c| c.pos == pos)
    }

    /// The positions of the checkpoints, lowest first.
    pub fn checkpoint_positions(&self) -> Vec<usize> {
        self.checkpoints.iter().map(|c| c.pos).collect()
    }

    /// The latest position up to `len` that the session can go back to ([`Self::cut_to`]):
    /// the current one when `len` is not below it, any one without recurrent layers, else the
    /// latest checkpoint up to `len` (0 when none).
    pub fn reachable(&self, len: usize) -> usize {
        if len >= self.pos {
            return self.pos;
        }
        if self.gdn.iter().all(Option::is_none) && self.exp.is_none() {
            return len;
        }
        self.checkpoints.iter().map(|c| c.pos).filter(|&p| p <= len).max().unwrap_or(0)
    }

    /// Copies a checkpoint's recurrent states into the session's own buffers; false (nothing
    /// written) when it holds other states.
    fn put_states(&mut self, cp: &Checkpoint) -> bool {
        let mut states = self.recurrent_states();
        if states.len() != cp.lens.len() || states.iter().zip(&cp.lens).any(|(a, &n)| a.len() != n) {
            return false;
        }
        let mut from = &cp.states[..];
        for d in states.iter_mut() {
            let (s, rest) = from.split_at(d.len());
            d.copy_from_slice(s);
            from = rest;
        }
        true
    }

    /// The latest position at or before the current one whose recurrent states the session
    /// still has: a checkpoint's, else the start (states of zeros).
    pub(crate) fn recoverable(&self) -> usize {
        let pos = self.pos;
        self.checkpoints.iter().map(|c| c.pos).filter(|&p| p <= pos).max().unwrap_or(0)
    }

    /// After a pass on the device that failed once the device had started on it
    /// ([`crate::gpu::decode::Slot::take_failed`]): the recurrent states, which the device
    /// updates in place, may hold a part of that pass. Goes back to [`Self::recoverable`], the
    /// states a checkpoint's or zeros, everything else cut back as [`Self::cut_to`] cuts it, and
    /// returns that position: the caller runs the tokens since again.
    pub(crate) fn recover(&mut self) -> usize {
        let pos = self.pos;
        let cp = self.checkpoints.iter().filter(|c| c.pos <= pos).max_by_key(|c| c.pos).cloned();
        let len = match cp {
            Some(cp) if self.put_states(&cp) => cp.pos,
            _ => {
                for s in self.recurrent_states() {
                    s.fill(0.0);
                }
                0
            }
        };
        for c in self.kv.iter_mut().flatten() {
            c.truncate(len);
        }
        if let Some(e) = &mut self.exp {
            e.rewind_keys(len);
        }
        self.spans.retain(|s| s.start < len);
        self.pos = len;
        self.rec_span = None;
        self.gpu_rec = None;
        self.gpu_states_kept = false;
        self.checkpoints.retain(|c| c.pos <= len);
        len
    }

    /// After a pass on the device that returned false, for a session whose tokens the model
    /// does not keep (no Qwen4-Exp state: see `QwenModel::exp_recover` for those): when the
    /// device had started on the pass ([`crate::gpu::decode::Slot::take_failed`]) and the
    /// session has recurrent layers, their states go back to a checkpoint of this very
    /// position if there is one; without one they may hold a part of the failed pass, and the
    /// request ends there rather than go on from them ([`crate::gpu::pass_lost`]: the client
    /// gets an error it can send again, and the conversation starts over). Attention-only
    /// sessions need nothing: their caches were cut back.
    ///
    /// True when the device had started on the pass and the session is as before it: the
    /// caller may run the pass again on the device, which is then the pass that did not fail.
    pub(crate) fn gpu_pass_failed(&mut self) -> bool {
        if !self.gpu.take_failed() {
            return false;
        }
        if self.gdn.iter().all(Option::is_none) && self.exp.is_none() {
            return true;
        }
        self.gpu_states_kept = false;
        self.gpu_rec = None;
        let pos = self.pos;
        if let Some(cp) = self.checkpoints.iter().find(|c| c.pos == pos).cloned()
            && self.put_states(&cp)
        {
            return true;
        }
        if pos == 0 && self.exp.is_none() {
            // (The start of a conversation: states of zeros, as a new session's.)
            for s in self.recurrent_states() {
                s.fill(0.0);
            }
            return true;
        }
        crate::gpu::pass_lost("left the recurrent states of a conversation (Gated DeltaNet) between two positions");
    }

    /// Goes back to position `len`, a checkpoint's (any position without recurrent layers): the
    /// recurrent states are copied back into the session's own buffers (those GPU decoding reads
    /// in place; the device is told they changed) and the KV caches cut back (their device
    /// copies sync from there at the next pass). The logits from there are those of a session
    /// that ran the same tokens up to `len` in the same passes and nothing after, bit for bit.
    pub fn cut_to(&mut self, len: usize) -> Result<()> {
        if len >= self.pos {
            return Ok(());
        }
        if self.gdn.iter().all(Option::is_none) && self.exp.is_none() && !self.split_recurrent() {
            return self.rewind(len);
        }
        let Some(cp) = self.checkpoints.iter().find(|c| c.pos == len).cloned() else {
            bail!("Qwen: no checkpoint of position {len} to go back to (at {})", self.pos);
        };
        let mut states = self.recurrent_states();
        if states.len() != cp.lens.len() || states.iter().zip(&cp.lens).any(|(a, &n)| a.len() != n) {
            bail!("Qwen: the checkpoint of position {len} holds other states");
        }
        let mut from = &cp.states[..];
        for d in states.iter_mut() {
            let (s, rest) = from.split_at(d.len());
            d.copy_from_slice(s);
            from = rest;
        }
        drop(states);
        for c in self.kv.iter_mut().flatten() {
            c.truncate(len);
        }
        if let Some(e) = &mut self.exp {
            e.rewind_keys(len);
        }
        self.spans.retain(|s| s.start < len);
        self.pos = len;
        self.rec_span = None;
        self.gpu_rec = None;
        self.gpu_states_kept = false;
        self.checkpoints.retain(|c| c.pos <= len);
        Ok(())
    }
}

fn norm_weight(w: Vec<f32>, zero_centered: bool) -> Vec<f32> {
    let o = if zero_centered { 1.0 } else { 0.0 };
    w.into_iter().map(|v| o + v).collect()
}

/// Use packed affine 8-bit projections for dense Qwen3.5 on Metal.
/// The advisor has a device name before a backend is installed. With
/// no name, use the actual Metal device active for this load.
pub(crate) fn metal_mlx8_enabled(name: Option<&str>) -> bool {
    if !crate::gpu::decode_enabled() {
        return false;
    }
    let early = match name {
        Some(name) => crate::gpu::metal_early_gpu(name),
        None => {
            if !crate::gpu::active().is_some_and(|b| b.name() == "metal" && b.decodes()) {
                return false;
            }
            #[cfg(all(feature = "gpu", any(target_os = "macos", target_os = "ios"), target_arch = "aarch64"))]
            {
                crate::metal::gpu_class() == crate::metal::GpuClass::M3
            }
            #[cfg(not(all(feature = "gpu", any(target_os = "macos", target_os = "ios"), target_arch = "aarch64")))]
            {
                false
            }
        }
    };
    match std::env::var("OXINFER_METAL_MLX8").as_deref() {
        Ok("0") => false,
        Ok("1") => true,
        _ => early,
    }
}

/// Tensor loading shared by the main model and the MTP head (whose weights may come from a
/// separate sidecar `ModelFiles`): shape checks, precision, zero-centered norms.
pub(crate) struct Loader<'a, 'c> {
    pub files: &'a ModelFiles,
    pub cfg: &'c QwenConfig,
    pub quant: Quant,
}

impl<'a> Loader<'a, '_> {
    /// The precision used for plain matrices and reported by the model.
    /// All-eight-bit MLX projections expand to BF16. Keep the Q4 default
    /// for mixed checkpoints and honor explicit oxinfer metadata.
    fn precision(files: &ModelFiles, requested: Quant) -> Quant {
        if files.is_mlx()
            && files.metadata("oxinfer_quant").is_none()
            && files.names().filter_map(|name| files.mlx(name)).map(|q| q.bits).min() == Some(8)
        {
            Quant::Bf16
        } else {
            Quant::stored(files).unwrap_or(requested)
        }
    }

    pub fn has(&self, n: &str) -> bool {
        let f = self.files;
        f.has(n)
            || f.has(&format!("{n}.q8"))
            || f.has(&format!("{n}.q4"))
            || f.has(&format!("{n}_packed"))
            || f.lamq().is_some_and(|p| p.has(n))
    }

    /// Small parameter vectors are stored as BF16 in some checkpoints and F32 in others.
    pub fn getf(&self, full: &str, shape: &[usize]) -> Result<Vec<f32>> {
        let info = self.files.info(full).with_context(|| format!("missing tensor {full}"))?;
        // A depthwise MLX convolution is [channels, taps, 1]. Moving
        // the singleton channel axis leaves the flat order unchanged.
        if let [c, 1, k] = shape
            && full.ends_with(".conv1d.weight")
            && self.files.is_mlx()
            && info.shape == [*c, *k, 1]
        {
            return self.files.f32(full);
        }
        if info.shape != shape {
            bail!("tensor {full} has shape {:?}, expected {:?}", info.shape, shape);
        }
        self.files.f32(full)
    }

    pub fn lin(&self, full: &str, n_out: usize, n_in: usize) -> Result<Lin<'a>> {
        // Mixed-width MLX checkpoints (Qwen4, Ajax) keep some projections
        // in eight bits, including the head. Preserve those values even
        // when the whole checkpoint defaults to Q4.
        let q = if self.files.mlx(full).is_some_and(|m| m.bits == 8) {
            if self.cfg.attn_output_gate
                && !self.cfg.is_exp()
                && self.cfg.num_experts.is_none()
                && metal_mlx8_enabled(None)
                && let Some(m) = self.files.mlx8(full, n_out, n_in)?
            {
                return Ok(Lin::gguf(m));
            }
            Quant::Bf16
        } else {
            self.quant
        };
        load_lin(self.files, full, n_out, n_in, q)
    }

    /// An RMSNorm weight of `n` as applied (`1 + w` when zero-centered), read in f32 (GGUF stores
    /// norms as f32 with the 1 folded in).
    pub fn norm(&self, full: &str, n: usize) -> Result<Vec<f32>> {
        // MLX-LM / MLX-VLM fold the 1 into Qwen3.5's RMSNorm weights.
        // Use the source of this layer: an HF MTP sidecar on an MLX
        // backbone still carries zero-centered weights.
        let folded = self.files.is_mlx() && self.cfg.attn_output_gate && !self.cfg.is_exp();
        Ok(norm_weight(self.getf(full, &[n])?, self.cfg.zero_centered_norm && !folded))
    }

    /// The gated MLP under `p`: `gate_proj` / `up_proj` / `down_proj`, or a fused `gate_up_proj`
    /// (gate rows then up rows, as transformers keeps MiniMax M3's).
    pub(crate) fn mlp(&self, p: &str, inter: usize) -> Result<Mlp<'a>> {
        let h = self.cfg.hidden_size;
        let fused = format!("{p}gate_up_proj.weight");
        let (gate, up) = if self.has(&fused) {
            let mut v = crate::model::load_lin_experts(self.files, &fused, 2, inter, h, self.quant)?.into_iter();
            (v.next().unwrap(), v.next().unwrap())
        } else {
            (
                self.lin(&format!("{p}gate_proj.weight"), inter, h)?,
                self.lin(&format!("{p}up_proj.weight"), inter, h)?,
            )
        };
        Ok(Mlp {
            gate,
            up,
            down: self.lin(&format!("{p}down_proj.weight"), h, inter)?,
            inter,
            act: self.cfg.mlp_act(),
        })
    }

    /// Gated full attention under `ap` (`...self_attn.`).
    pub fn attn(&self, ap: &str) -> Result<Attn<'a>> {
        let cfg = self.cfg;
        let h = cfg.hidden_size;
        let (nh, nkv, hd) = (cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim);
        let qw = 2 * nh * hd; // q and gate
        // MiniMax M2: one norm over all heads.
        let (qn, kn) = if cfg.qk_norm_full() { (nh * hd, nkv * hd) } else { (hd, hd) };
        let gate_part = format!("{ap}q_gate.weight");
        let q = if cfg.attn_output_gate && self.has(&gate_part) {
            // MiniCPM5 GGUF: the queries and their gates as two matrices (`attn_q`, `attn_gate`),
            // interleaved back per head.
            interleave_heads(self.files, &format!("{ap}q_proj.weight"), &gate_part, nh, hd, h)?
        } else {
            self.lin(&format!("{ap}q_proj.weight"), if cfg.attn_output_gate { qw } else { nh * hd }, h)?
        };
        Ok(Attn {
            q,
            k: self.lin(&format!("{ap}k_proj.weight"), nkv * hd, h)?,
            v: self.lin(&format!("{ap}v_proj.weight"), nkv * hd, h)?,
            o: self.lin(&format!("{ap}o_proj.weight"), h, nh * hd)?,
            q_norm: cfg.qk_norm.then(|| self.norm(&format!("{ap}q_norm.weight"), qn)).transpose()?,
            k_norm: cfg.qk_norm.then(|| self.norm(&format!("{ap}k_norm.weight"), kn)).transpose()?,
            bias: if cfg.attention_bias {
                Some([
                    self.getf(&format!("{ap}q_proj.bias"), &[nh * hd])?,
                    self.getf(&format!("{ap}k_proj.bias"), &[nkv * hd])?,
                    self.getf(&format!("{ap}v_proj.bias"), &[nkv * hd])?,
                ])
            } else {
                None
            },
            indexer: crate::minimax::Indexer::load(self, ap)?,
            head_gate: None,
            window: None,
        })
    }

    /// The MLP (dense or MoE, per the config) under `mp` (`...mlp.`).
    pub fn ffn(&self, mp: &str) -> Result<Ffn<'a>> {
        let cfg = self.cfg;
        let (h, quant, files) = (cfg.hidden_size, self.quant, self.files);
        let Some(n_exp) = cfg.num_experts else {
            return Ok(Ffn::Dense(self.mlp(mp, cfg.intermediate_size)?));
        };
        let mi = cfg.moe_intermediate_size;
        if cfg.num_experts_per_tok == 0 || cfg.num_experts_per_tok > n_exp {
            bail!("num_experts_per_tok {} with {n_exp} experts", cfg.num_experts_per_tok);
        }
        // A LookAtMyQuant pack: its own experts (and router set), the shared expert as usual.
        if let Some(p) = files.lamq() {
            let l: usize = mp
                .split("layers.")
                .nth(1)
                .and_then(|r| r.split('.').next())
                .and_then(|n| n.parse().ok())
                .with_context(|| format!("{mp}: no layer number"))?;
            let ex = p.experts(l, cfg.num_experts_per_tok)?;
            if ex.n != n_exp || ex.inter != mi {
                bail!(
                    "layer {l}: {} experts of {} in the pack, the config says {n_exp} of {mi}",
                    ex.n,
                    ex.inter
                );
            }
            let router = match p.router(files, l)? {
                Some(r) => r,
                None => self.getf(&format!("{mp}gate.weight"), &[n_exp, h])?,
            };
            if router.len() != n_exp * h {
                bail!("layer {l}: router of {} values", router.len());
            }
            let gate_name = format!("{mp}shared_expert_gate.weight");
            return Ok(Ffn::Moe(Moe {
                router,
                experts: Experts::fused(Vec::new(), Vec::new(), cfg.num_experts_per_tok, mi, cfg.mlp_act()),
                shared: Some(self.mlp(&format!("{mp}shared_expert."), cfg.shared_expert_intermediate_size)?),
                shared_gate: Some(self.getf(&gate_name, &[1, h])?),
                route_bias: None,
                renorm: cfg.routes_renormalized(),
                router_mm: None,
                lamq: Some(Box::new(ex)),
            }));
        }
        let experts = Experts::load(
            files,
            &format!("{mp}experts."),
            n_exp,
            cfg.num_experts_per_tok,
            mi,
            h,
            quant,
            cfg.mlp_act(),
        )?;
        let si = cfg.shared_expert_intermediate_size;
        let route_bias = if cfg.router_sigmoid() {
            let scale = cfg.routed_scaling_factor.unwrap_or(1.0) as f32;
            // The release keeps it beside the router, transformers inside it.
            let name = format!("{mp}e_score_correction_bias");
            let name = if self.files.has(&name) {
                name
            } else {
                format!("{mp}gate.e_score_correction_bias")
            };
            Some((self.getf(&name, &[n_exp])?, scale))
        } else {
            None
        };
        // MiniMax names its shared expert `shared_experts` and does not gate it.
        let shared = if si == 0 {
            None
        } else if self.has(&format!("{mp}shared_experts.gate_proj.weight")) || self.has(&format!("{mp}shared_experts.gate_up_proj.weight"))
        {
            Some(self.mlp(&format!("{mp}shared_experts."), si)?)
        } else {
            Some(self.mlp(&format!("{mp}shared_expert."), si)?)
        };
        let gate_name = format!("{mp}shared_expert_gate.weight");
        Ok(Ffn::Moe(Moe {
            router: self.getf(&format!("{mp}gate.weight"), &[n_exp, h])?,
            experts,
            shared,
            shared_gate: if self.files.has(&gate_name) {
                Some(self.getf(&gate_name, &[1, h])?)
            } else {
                None
            },
            route_bias,
            renorm: cfg.routes_renormalized(),
            router_mm: cfg.is_exp().then(std::sync::OnceLock::new),
            lamq: None,
        }))
    }
}

impl<'a> QwenModel<'a> {
    pub fn load(cfg: QwenConfig, files: &'a ModelFiles, quant: Quant) -> Result<Self> {
        let all = 0..cfg.num_hidden_layers;
        Self::load_part(cfg, files, quant, all, None)
    }

    /// [`Self::load`] of layers `range` only, for one side of a model split across two machines
    /// ([`crate::split`]): with `front` (the worker that runs the rest) the first layers, which
    /// end with the residual stream instead of the final norm; without, the last ones (or all
    /// of them). The model then counts its own layers only (`cfg.num_hidden_layers`).
    pub(crate) fn load_part(
        mut cfg: QwenConfig,
        files: &'a ModelFiles,
        quant: Quant,
        range: std::ops::Range<usize>,
        front: Option<std::sync::Arc<crate::split::Client>>,
    ) -> Result<Self> {
        let total = cfg.num_hidden_layers;
        let whole = range == (0..total);
        if !whole {
            split_part::check(&cfg, &range, front.is_some())?;
        }
        // Some layer of the whole model keeps a recurrent state.
        let recurrent = (0..total).any(|l| !cfg.is_full(l));
        let quant = Loader::precision(files, quant);
        let ld = Loader { files, cfg: &cfg, quant };
        let prefix = if ld.has("model.language_model.embed_tokens.weight") {
            "model.language_model."
        } else if ld.has("language_model.model.embed_tokens.weight") {
            // MiniMax M3's release (a LLaVA-style layout).
            "language_model.model."
        } else if ld.has("model.embed_tokens.weight") {
            "model."
        } else if ld.has("language_model.embed_tokens.weight") {
            // transformers' bare `Qwen3_5Model` (MOSS-Image's text encoder): no `model.` level.
            "language_model."
        } else if ld.has("embed_tokens.weight") {
            "" // a bare text model (embedding checkpoints)
        } else {
            bail!("cannot find embed_tokens in checkpoint");
        };
        let h = cfg.hidden_size;

        let head = if ld.has("language_model.lm_head.weight") {
            "language_model.lm_head.weight"
        } else {
            "lm_head.weight"
        };
        let tied = cfg.tie_word_embeddings || !ld.has(head);
        // Lookups use the head's precision when tied (one copy in a pre-quantized file), else bf16.
        let embed = Table::load(
            files,
            &format!("{prefix}embed_tokens.weight"),
            cfg.vocab_size,
            h,
            if tied { quant } else { table_quant(quant) },
        )?;
        // A LookAtMyQuant pack's head is row buckets of different formats (`lamq_head`).
        let lamq_head = match files.lamq() {
            Some(p) => Some(p.head()?),
            None => None,
        };
        let lm_head = if lamq_head.is_some() {
            Lin::bf16_owned(crate::quant::PageVec::zeroed(0))
        } else if tied {
            ld.lin(&format!("{prefix}embed_tokens.weight"), cfg.vocab_size, h)?
        } else {
            ld.lin(head, cfg.vocab_size, h)?
        };
        let exp = cfg.is_exp();
        let final_norm = if exp {
            Vec::new()
        } else if cfg.lfm3.is_some() {
            ld.norm(&format!("{prefix}embedding_norm.weight"), h)?
        } else if cfg.no_final_norm {
            vec![1.0; h]
        } else {
            ld.norm(&format!("{prefix}norm.weight"), h)?
        };

        let (nk, nv, hdk, hdv) = (
            cfg.linear_num_key_heads,
            cfg.linear_num_value_heads,
            cfg.linear_key_head_dim,
            cfg.linear_value_head_dim,
        );
        let (key_dim, value_dim) = (nk * hdk, nv * hdv);
        let conv_dim = 2 * key_dim + value_dim;
        let kc = cfg.linear_conv_kernel_dim;
        let mut layers = Vec::with_capacity(range.len());
        for l in range.clone() {
            let lp = format!("{prefix}layers.{l}.");
            if let Some(lf) = &cfg.lfm3 {
                let mixer = if cfg.is_conv(l) {
                    Mixer::Conv(crate::lfm3::ShortConv::load(&ld, &format!("{lp}conv."), lf)?)
                } else {
                    let ap = format!("{lp}self_attn.");
                    let mut at = ld.attn(&ap)?;
                    at.head_gate = Some(ld.lin(&format!("{ap}gate_proj.weight"), cfg.num_attention_heads, h)?);
                    at.window = cfg.attn_window(l);
                    Mixer::Attn(at)
                };
                let norm = |n: &str| ld.norm(&format!("{lp}{n}.weight"), h);
                layers.push(QLayer {
                    mixer,
                    ln_in: norm("operator_norm")?,
                    ln_post: norm("ffn_norm")?,
                    post: if lf.sandwich {
                        Some([norm("post_operator_norm")?, norm("post_ffn_norm")?])
                    } else {
                        None
                    },
                    ffn: Ffn::Dense(crate::lfm3::mlp(&ld, &format!("{lp}feed_forward."))?),
                });
                continue;
            }
            let mixer = if cfg.is_full(l) {
                Mixer::Attn(ld.attn(&format!("{lp}self_attn."))?)
            } else if cfg.lightning {
                Mixer::Lightning(crate::minimax::Lightning::load(
                    &ld,
                    &format!("{lp}self_attn."),
                    l,
                    cfg.num_hidden_layers,
                )?)
            } else {
                let gp = format!("{lp}linear_attn.");
                let conv_w = ld.getf(&format!("{gp}conv1d.weight"), &[conv_dim, 1, kc])?;
                // GGUF stores -exp(A_log) directly.
                let decay_coef = match ld.getf(&format!("{gp}A_log"), &[nv]) {
                    Ok(a_log) => a_log.iter().map(|&v| -v.exp()).collect(),
                    Err(_) => ld.getf(&format!("{gp}ssm_a"), &[nv])?,
                };
                Mixer::Gdn(Gdn {
                    qkv: ld.lin(&format!("{gp}in_proj_qkv.weight"), conv_dim, h)?,
                    z: ld.lin(&format!("{gp}in_proj_z.weight"), value_dim, h)?,
                    b: ld.lin(&format!("{gp}in_proj_b.weight"), nv, h)?,
                    a: ld.lin(&format!("{gp}in_proj_a.weight"), nv, h)?,
                    conv_w,
                    decay_coef,
                    dt_bias: ld.getf(&format!("{gp}dt_bias"), &[nv])?,
                    norm_w: ld.getf(&format!("{gp}norm.weight"), &[hdv])?,
                    out: ld.lin(&format!("{gp}out_proj.weight"), h, value_dim)?,
                })
            };
            layers.push(QLayer {
                mixer,
                ln_in: if exp {
                    Vec::new()
                } else {
                    ld.norm(&format!("{lp}input_layernorm.weight"), h)?
                },
                ln_post: if exp {
                    Vec::new()
                } else {
                    ld.norm(&format!("{lp}post_attention_layernorm.weight"), h)?
                },
                post: None,
                // MiniMax keeps its MoE under `block_sparse_moe.`; M3's leading layers are dense.
                ffn: if cfg.num_experts.is_some() && cfg.is_dense_mlp(l) {
                    Ffn::Dense(ld.mlp(&format!("{lp}mlp."), cfg.dense_intermediate_size)?)
                } else if ld.has(&format!("{lp}block_sparse_moe.gate.weight")) {
                    ld.ffn(&format!("{lp}block_sparse_moe."))?
                } else {
                    ld.ffn(&format!("{lp}mlp."))?
                },
            });
        }
        let rot = cfg.rotary_dim();
        let theta = cfg.rope_theta();
        let mut inv_freq: Vec<f32> = (0..rot / 2)
            .map(|i| (1.0 / theta.powf((2 * i) as f64 / rot as f64)) as f32)
            .collect();
        if let Some(l3) = cfg.llama3_rope() {
            l3.scale(&mut inv_freq);
        }
        // LFM3: the full-attention layers' frequencies (the sliding ones' are built per pass).
        if let Some(lf) = &cfg.lfm3 {
            inv_freq = lf.full.inv_freq(cfg.head_dim);
        }
        // Llama GGUF: the llama3 scaling as one divisor per frequency.
        if files.has("rope_freqs") {
            for (f, d) in inv_freq.iter_mut().zip(ld.getf("rope_freqs", &[rot / 2])?) {
                *f /= d;
            }
        }
        if cfg.rope_interleaved && rot != cfg.head_dim {
            bail!("interleaved RoPE needs full rotary dimensions");
        }
        // Interleaved M-RoPE (transformers' Qwen3.5 rotary): frequency i rotates with the height
        // for i % 3 == 1 and i < 3 * sections[1], with the width for i % 3 == 2 and
        // i < 3 * sections[2], with the time otherwise.
        // Contiguous sections (Qwen2-VL / 2.5-VL): the first `sections[0]` frequencies rotate with
        // the time, the next `sections[1]` with the height, the rest with the width.
        let mrope_axis = cfg.mrope_section().map(|sec| {
            (0..inv_freq.len())
                .map(|i| match i % 3 {
                    _ if !cfg.mrope_interleaved => (i >= sec[0]) as u8 + (i >= sec[0] + sec[1]) as u8,
                    1 if i < 3 * sec[1] => 1,
                    2 if i < 3 * sec[2] => 2,
                    _ => 0,
                })
                .collect()
        });
        let exp = if exp {
            Some(Box::new(crate::qwen4exp::Exp::load(&ld, prefix)?))
        } else {
            None
        };
        // Routed experts beyond a third of memory: prefill wraps the experts of each pass rather
        // than all of them, which the GPU decode plan wraps again (wired twice, the device runs
        // out of memory: Qwen3.8-Flash-Next's 78 GB at Q4).
        let expert_bytes: usize = layers
            .iter()
            .map(|l| l.ffn.expert_lins().iter().flatten().map(|w| w.bytes()).sum::<usize>())
            .sum();
        if crate::platform::total_memory().is_some_and(|m| expert_bytes as f64 > m as f64 / 3.0) {
            for l in &layers {
                if let Ffn::Moe(m) = &l.ffn {
                    m.experts.wrap_per_pass.store(true, std::sync::atomic::Ordering::Relaxed);
                }
            }
        }
        if let Some(p) = files.lamq() {
            let (mut hot, mut hb, mut all) = (0, 0, 0);
            for l in &layers {
                if let Ffn::Moe(Moe { lamq: Some(e), .. }) = &l.ffn {
                    hot += e.hot_count();
                    hb += e.hot_bytes();
                    all += e.n;
                }
            }
            eprintln!(
                "[LookAtMyQuant {}: {hot} of {all} routed experts in memory ({:.2} GB){}{}]",
                p.format(),
                hb as f64 / 1e9,
                p.cold().map_or(String::new(), |c| format!(
                    ", the others read from storage (cache {} MB)",
                    c.stats().budget >> 20
                )),
                p.router_mode().map_or(String::new(), |m| format!(", router mode {m}"))
            );
        }
        // Hadamard-folded checkpoints: every folded tensor must have been loaded through a path
        // that applies its transform (otherwise the model computes noise).
        let unclaimed = files.unclaimed_folds();
        if !unclaimed.is_empty() {
            bail!(
                "Hadamard-folded tensors this loader would read without their transform: {}",
                unclaimed.join(", ")
            );
        }
        let part = match front {
            _ if whole => Part::Whole,
            Some(client) => Part::Front { client, recurrent },
            None => Part::Tail,
        };
        if !whole {
            // From here on the model is its own layers.
            if let Some(t) = &mut cfg.layer_types {
                *t = t[range.clone()].to_vec();
            }
            cfg.num_hidden_layers = range.len();
        }
        let act_planes = default_act_planes(&cfg, exp.is_some());
        let prompt_gemm = default_prompt_gemm(&cfg, exp.is_some());
        Ok(Self {
            cfg,
            quant,
            embed,
            layers,
            final_norm,
            lm_head,
            inv_freq,
            mrope_axis,
            stream: None,
            gpu_plans: Default::default(),
            stream_choice: Default::default(),
            hybrid: Default::default(),
            exp,
            mtp_loras: Default::default(),
            part,
            kv_half: None,
            lamq_head,
            act_planes,
            prompt_gemm,
        })
    }

    /// Attaches a loop adapter (recurrent depth over some layers of a Qwen4 model, see
    /// [`crate::qwen4_loop`]): the canonical checkpoint at `path`, folded for `opts`'s depth.
    /// Sessions made before do not fit the model any more (their caches lack the passes').
    pub fn attach_loop(&mut self, path: &std::path::Path, opts: &crate::qwen4_loop::LoopOptions) -> Result<()> {
        if !matches!(self.part, Part::Whole) {
            bail!("a loop adapter is not supported for a model split across two machines");
        }
        let lp = crate::qwen4_loop::LoopAdapter::load(path, &self.cfg, opts)?;
        let Some(ex) = self.exp.as_mut() else {
            bail!("a loop adapter is for Qwen4 models");
        };
        if self.stream.is_some() {
            bail!("a loop adapter is not supported with weight streaming");
        }
        ex.looped = Some(Box::new(lp));
        // (Plans built so far ran the base model's graph.)
        self.gpu_plans = Default::default();
        Ok(())
    }

    /// The attached loop adapter ([`Self::attach_loop`]).
    pub fn loop_adapter(&self) -> Option<&crate::qwen4_loop::LoopAdapter> {
        self.exp.as_ref()?.looped.as_deref()
    }

    /// Whether the attention caches of new sessions store keys and values as IEEE half
    /// (`kv_cache=f16`) rather than f32: half the memory and half the bytes a decode step reads
    /// per cached position, the scores and outputs computed in f32 from the rounded values. On
    /// the CPU, and with a GPU backend, whose device copies of half caches take the rows as
    /// they are (the default there when the device's copies are half and the model decodes on
    /// the device, [`crate::gpu::session_kv_half`]). Not for the models whose attention reads the cache other
    /// ways (Qwen4-Exp, MiniMax M3's indexer, bidirectional encoders).
    pub fn set_kv_half(&mut self, on: bool) -> Result<()> {
        self.set_kv_cache(if on { crate::model::KvFmt::F16 } else { crate::model::KvFmt::F32 })
    }

    /// [`Self::set_kv_half`] with a format: f32, f16, or q8 (`kv_cache=q8`: int8 head rows with
    /// a half scale per 32 values, `crate::kv_q8`; head rows that are not whole blocks of 32
    /// stay half).
    pub fn set_kv_cache(&mut self, fmt: crate::model::KvFmt) -> Result<()> {
        if fmt != crate::model::KvFmt::F32 && !self.kv_half_fits() {
            bail!("kv_cache={} is not supported for this model", fmt.name());
        }
        self.kv_half = Some(fmt);
        Ok(())
    }

    /// Whether its attention caches may be half ([`Self::set_kv_half`]).
    fn kv_half_fits(&self) -> bool {
        let indexed = self
            .layers
            .iter()
            .any(|l| matches!(&l.mixer, Mixer::Attn(a) if a.indexer.is_some()));
        self.exp.is_none() && !indexed && !self.cfg.bidirectional
    }

    /// Whether a session made now has half attention caches ([`Self::set_kv_half`]).
    pub fn kv_half(&self) -> bool {
        self.kv_fmt() == crate::model::KvFmt::F16
    }

    /// How a session made now stores its attention caches ([`Self::set_kv_cache`]).
    pub fn kv_fmt(&self) -> crate::model::KvFmt {
        self.kv_half.unwrap_or_else(|| {
            if self.kv_half_fits() {
                crate::gpu::session_kv_fmt(|| self.device_kv())
            } else {
                crate::model::KvFmt::F32
            }
        })
    }

    /// The `mtp.*` modules of the attached LoRA adapters, for the MTP layer
    /// ([`crate::qwen_mtp::QwenMtp::attach_lora`]): each a copy sharing its adapter's strength.
    pub(crate) fn mtp_loras(&self) -> Vec<crate::lora::LoraAdapter> {
        self.mtp_loras.lock().unwrap_or_else(|p| p.into_inner()).clone()
    }

    /// Forgets the compiled GPU plans (built again on their next use): after the set of
    /// attached adapters changed, since the plans hold their side paths.
    pub(crate) fn reset_gpu_plans(&mut self) {
        self.gpu_plans = Default::default();
    }

    /// Attaches the modules of a runtime LoRA adapter (see `crate::lora`) to the layers they
    /// target, by Hugging Face module name (whatever the checkpoint format; GGUF's tiled Gated
    /// DeltaNet value heads are reordered to match), and to the token embedding. Errors when a
    /// module matches no layer or has another shape. Returns the number of layers patched.
    pub fn attach_lora(&mut self, ad: &mut crate::lora::LoraAdapter) -> Result<usize> {
        use crate::lora::tiled_v_rows;
        let cfg = &self.cfg;
        let h = cfg.hidden_size;
        let (nk, nv, hdk, hdv) = (
            cfg.linear_num_key_heads,
            cfg.linear_num_value_heads,
            cfg.linear_key_head_dim,
            cfg.linear_value_head_dim,
        );
        let (key_dim, value_dim) = (nk * hdk, nv * hdv);
        let (nh, nkv, hd) = (cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim);
        let qw = if cfg.attn_output_gate { 2 * nh * hd } else { nh * hd };
        let tiled = cfg.v_heads_tiled;
        let qkv_rows = tiled.then(|| tiled_v_rows(2 * key_dim, nk, nv, hdv));
        let v_rows = tiled.then(|| tiled_v_rows(0, nk, nv, hdv));
        let head_rows = tiled.then(|| tiled_v_rows(0, nk, nv, 1));
        // Llama GGUF: query / key rows in llama.cpp's RoPE order.
        let paired = cfg.rope_interleaved;
        let q_rows = paired.then(|| crate::lora::rope_pair_rows(nh, hd));
        let k_rows = paired.then(|| crate::lora::rope_pair_rows(nkv, hd));
        if let Some(d) = ad.take_embed(cfg.vocab_size, h)? {
            self.embed.add_lora(d);
        }
        for (l, layer) in self.layers.iter_mut().enumerate() {
            let lp = format!("layers.{l}.");
            match &mut layer.mixer {
                Mixer::Lightning(_) | Mixer::Conv(_) => {}
                Mixer::Gdn(g) => {
                    let p = format!("{lp}linear_attn.");
                    ad.attach(
                        &mut g.qkv,
                        &format!("{p}in_proj_qkv"),
                        2 * key_dim + value_dim,
                        h,
                        qkv_rows.as_deref(),
                        None,
                    )?;
                    ad.attach(&mut g.z, &format!("{p}in_proj_z"), value_dim, h, v_rows.as_deref(), None)?;
                    ad.attach(&mut g.b, &format!("{p}in_proj_b"), nv, h, head_rows.as_deref(), None)?;
                    ad.attach(&mut g.a, &format!("{p}in_proj_a"), nv, h, head_rows.as_deref(), None)?;
                    ad.attach(&mut g.out, &format!("{p}out_proj"), h, value_dim, None, v_rows.as_deref())?;
                }
                Mixer::Attn(a) => lora_attn(ad, a, &format!("{lp}self_attn."), [qw, nh * hd, nkv * hd, h], [&q_rows, &k_rows])?,
            }
            lora_ffn(ad, &mut layer.ffn, &format!("{lp}mlp."), h)?;
        }
        // Qwen4's n-gram embedding projections (AtomicChat's abliteration adapters edit
        // `ple.value_proj`, what the n-gram embedding writes to the stream).
        if let Some(p) = self.exp.as_mut().and_then(|ex| ex.ple.as_mut()) {
            let lp = format!("layers.{}.ple.", p.layer);
            let (w, e) = (cfg.hc_count * h, p.e);
            ad.attach(&mut p.key, &format!("{lp}key_proj"), w, e, None, None)?;
            ad.attach(&mut p.value, &format!("{lp}value_proj"), h, e, None, None)?;
        }
        ad.attach(&mut self.lm_head, "lm_head", cfg.vocab_size, h, None, None)?;
        // The MTP layer's modules (`mtp.*`) wait for it (`QwenModel::load_mtp`).
        if let Some(m) = ad.split_mtp() {
            self.mtp_loras.lock().unwrap_or_else(|p| p.into_inner()).push(m);
        }
        ad.finish()
    }

    /// The weights of each streaming unit, in execution order: the layers, then the LM head.
    fn unit_lins(&self) -> Vec<(String, Vec<&Lin<'a>>)> {
        let mut v: Vec<(String, Vec<&Lin>)> = self
            .layers
            .iter()
            .enumerate()
            .map(|(l, layer)| {
                let mut lins: Vec<&Lin> = match &layer.mixer {
                    Mixer::Gdn(g) => vec![&g.qkv, &g.z, &g.b, &g.a, &g.out],
                    Mixer::Attn(a) => a.lins().to_vec(),
                    Mixer::Lightning(lt) => lt.lins(),
                    Mixer::Conv(c) => c.lins(),
                };
                lins.extend(layer.ffn.lins());
                if let Some(e) = &self.exp {
                    lins.extend(e.layer_lins(l));
                }
                (format!("layer.{l}"), lins)
            })
            .collect();
        let mut head = vec![&self.lm_head];
        if let Some(e) = &self.exp {
            head.extend(e.mixer.lins());
        }
        v.push(("lm_head".into(), head));
        v
    }

    /// The streaming units of this model in execution order (see `crate::stream`): the layers,
    /// then the LM head. The routed experts of MoE layers are on-demand parts of their layer.
    pub fn stream_units(&self) -> Vec<crate::stream::UnitSpec> {
        let mut v: Vec<crate::stream::UnitSpec> = self
            .layers
            .iter()
            .enumerate()
            .map(|(l, layer)| {
                let mut lins: Vec<&Lin> = match &layer.mixer {
                    Mixer::Gdn(g) => vec![&g.qkv, &g.z, &g.b, &g.a, &g.out],
                    Mixer::Attn(a) => a.lins().to_vec(),
                    Mixer::Lightning(lt) => lt.lins(),
                    Mixer::Conv(c) => c.lins(),
                };
                lins.extend(layer.ffn.dense_lins());
                if let Some(e) = &self.exp {
                    lins.extend(e.layer_lins(l));
                }
                crate::stream::UnitSpec {
                    name: format!("layer.{l}"),
                    ranges: lins.iter().flat_map(|l| l.mem_ranges()).collect(),
                    uses: 1.0,
                    parts: layer.ffn.expert_ranges(),
                }
            })
            .collect();
        let mut head = self.lm_head.mem_ranges();
        if let Some(e) = &self.exp {
            head.extend(e.mixer.lins().iter().flat_map(|l| l.mem_ranges()));
        }
        v.push(crate::stream::UnitSpec {
            name: "lm_head".into(),
            ranges: head,
            uses: 1.0,
            parts: Vec::new(),
        });
        v
    }

    /// Marks the weights of the units with `streamed[i]` set as streamed: no accelerator state
    /// is kept for them between calls (see `Lin::set_transient_device`).
    pub fn mark_streamed(&self, streamed: &[bool]) {
        for ((_, lins), &s) in self.unit_lins().iter().zip(streamed) {
            for l in lins {
                l.set_transient_device(s);
            }
        }
        // Routed experts are read on demand and evicted whatever their layer: no device state
        // (which would pin their pages) outlives a call.
        for layer in &self.layers {
            for l in layer.ffn.expert_lins().into_iter().flatten() {
                l.set_transient_device(true);
            }
        }
    }

    /// Brackets every layer and the LM head with `hook`'s units (None stops streaming).
    pub fn set_stream(&mut self, hook: Option<crate::stream::StreamHook>) {
        self.stream = hook;
    }

    /// Whether any projection, including the output head, keeps MLX
    /// affine 8-bit groups at runtime. `quant` still describes the
    /// precision for plain weights such as a separate draft layer.
    pub fn has_packed_mlx8(&self) -> bool {
        let packed = |lin: &Lin| matches!(&lin.w, crate::model::Weight::Gguf(m) if m.kind == crate::ggml::GgmlType::MLX8);
        packed(&self.lm_head) || (self.cfg.num_experts.is_none() && (0..self.layers.len()).flat_map(|l| self.hybrid_lins(l)).any(packed))
    }

    pub fn streamed_bytes(&self) -> usize {
        let mut n = self.lm_head.bytes();
        for l in &self.layers {
            n += l.ffn.streamed_bytes();
            n += match &l.mixer {
                Mixer::Gdn(g) => g.qkv.bytes() + g.z.bytes() + g.b.bytes() + g.a.bytes() + g.out.bytes(),
                Mixer::Attn(a) => a.bytes(),
                Mixer::Lightning(lt) => lt.lins().iter().map(|w| w.bytes()).sum(),
                Mixer::Conv(c) => c.lins().iter().map(|w| w.bytes()).sum(),
            };
        }
        if let Some(e) = &self.exp {
            n += (0..self.layers.len())
                .flat_map(|l| e.layer_lins(l))
                .chain(e.mixer.lins())
                .map(|l| l.bytes())
                .sum::<usize>();
        }
        n
    }

    pub fn new_session(&self) -> QwenSession {
        let cfg = &self.cfg;
        let conv_dim = 2 * cfg.linear_num_key_heads * cfg.linear_key_head_dim + cfg.linear_num_value_heads * cfg.linear_value_head_dim;
        let mut kv = Vec::new();
        let mut gdn = Vec::new();
        // (A loop adapter's extra passes have caches of their own, after the layers': slots.)
        let slots = match &self.exp {
            Some(e) => e.slot_layers(),
            None => (0..cfg.num_hidden_layers).collect(),
        };
        let fmt = self.kv_fmt();
        for &l in &slots {
            if cfg.is_full(l) {
                let mut c = LayerCache::new_fmt(cfg.num_key_value_heads, cfg.head_dim, fmt);
                if let Some(n) = cfg.context_length {
                    c.set_limit(n);
                }
                kv.push(Some(c));
                gdn.push(None);
            } else if let Some(lf) = &cfg.lfm3 {
                // The last `kernel - 1` conv inputs, no delta-rule state.
                kv.push(None);
                gdn.push(Some(GdnState {
                    s: crate::quant::PageVec::zeroed(0),
                    conv: crate::quant::PageVec::zeroed((lf.kernel - 1) * cfg.hidden_size),
                }));
            } else if cfg.lightning {
                // A `[hd, hd]` state per head, no conv.
                kv.push(None);
                gdn.push(Some(GdnState {
                    s: crate::quant::PageVec::zeroed_state(cfg.num_attention_heads * cfg.head_dim * cfg.head_dim),
                    conv: crate::quant::PageVec::zeroed(0),
                }));
            } else {
                kv.push(None);
                gdn.push(Some(GdnState {
                    // Page-locked where a discrete card copies them every step (see
                    // `PageVec::zeroed_pinned`).
                    s: crate::quant::PageVec::zeroed_pinned(
                        cfg.linear_num_value_heads * cfg.linear_key_head_dim * cfg.linear_value_head_dim,
                    ),
                    conv: crate::quant::PageVec::zeroed_pinned((cfg.linear_conv_kernel_dim - 1) * conv_dim),
                }));
            }
        }
        let rec = slots.iter().map(|_| GdnRecord::default()).collect();
        QwenSession {
            kv,
            gdn,
            rec,
            rec_span: None,
            gpu_rec: None,
            gpu_snap: SnapSpare::default(),
            spans: Vec::new(),
            pos: 0,
            gpu: Default::default(),
            gpu_states_kept: false,
            states_spare: Default::default(),
            iv: Default::default(),
            capture: Vec::new(),
            captured: Vec::new(),
            positions: None,
            attend: None,
            deepstack: None,
            exp: self.exp.as_ref().map(|e| Box::new(e.new_session(cfg))),
            checkpoints: Vec::new(),
            spare: Vec::new(),
            split: match &self.part {
                Part::Front { client, recurrent } => Some(Box::new(crate::split::Sess::new(client, *recurrent))),
                _ => None,
            },
        }
    }

    /// The positions a session's caches may hold room for and still be kept by
    /// [`Self::renew_session`]: beyond, the session is made anew and its memory goes back.
    pub(crate) const RENEW_ROOM: usize = 4096;

    /// Starts `sess` over: the state [`Self::new_session`] gives, in the session's own
    /// buffers where it can be. A new session's recurrent states are page-aligned buffers
    /// filled with zeros (66 MB for Qwen4-35B-A3B's 30 layers, 13 to 24 ms to make and to
    /// free on a DGX Spark, and their device buffers and KV copies again at the first pass);
    /// here the states are zeroed in place, the caches cut to nothing and the device state
    /// kept, as [`QwenSession::cut_to`] goes back to a checkpoint: the device is told the
    /// states changed, and its copies of the caches sync from the start at the next pass.
    /// The logits after it are a new session's, bit for bit.
    ///
    /// A session whose caches hold room for more than `RENEW_ROOM` (4096) positions or are of
    /// the other precision ([`Self::kv_half`]), the front of a split model's and one of another
    /// model are made anew.
    pub fn renew_session(&self, sess: &mut QwenSession) {
        let fmt = crate::model::kv_fmt_for(self.kv_fmt(), self.cfg.head_dim);
        let big = |c: &LayerCache| c.room() > Self::RENEW_ROOM || c.fmt() != fmt;
        let shapes = sess.kv.len() == sess.gdn.len()
            && sess.kv.len() == sess.rec.len()
            && sess.exp.is_some() == self.exp.is_some()
            && sess.exp.as_ref().is_none_or(|e| self.exp.as_ref().is_some_and(|x| e.renews(x)));
        if !shapes || sess.split.is_some() || !matches!(self.part, Part::Whole) || sess.kv.iter().flatten().any(big) {
            *sess = self.new_session();
            return;
        }
        // (Every field named: one added later has to be given its new session's value here.)
        let QwenSession {
            kv,
            gdn,
            rec,
            rec_span,
            gpu_rec,
            gpu_snap: _,
            spans,
            pos,
            gpu: _,
            gpu_states_kept,
            // (The second set of state buffers stays: a step writes all of it.)
            states_spare: _,
            iv,
            capture,
            captured,
            positions,
            attend,
            deepstack,
            exp,
            checkpoints,
            spare,
            split: _,
        } = sess;
        let trace = std::env::var_os("OXINFER_DEBUG").map(|_| std::time::Instant::now());
        {
            let mut states = crate::qwen4exp::recurrent_states_of(gdn, exp.as_deref_mut());
            let jobs: Vec<(usize, usize)> = states.iter_mut().map(|d| (d.as_mut_ptr() as usize, d.len())).collect();
            crate::pool::run(jobs.len(), &|i| {
                let (d, n) = jobs[i];
                // SAFETY: each job zeroes one state, borrowed mutably above.
                unsafe { std::ptr::write_bytes(d as *mut f32, 0, n) };
            });
        }
        for c in kv.iter_mut().flatten() {
            c.truncate(0);
        }
        if let Some(e) = exp {
            e.start_over();
        }
        for r in rec.iter_mut() {
            *r = GdnRecord::default();
        }
        *rec_span = None;
        *gpu_rec = None;
        spans.clear();
        *pos = 0;
        *gpu_states_kept = false;
        *iv = Default::default();
        capture.clear();
        captured.clear();
        *positions = None;
        *attend = None;
        *deepstack = None;
        let zeroed = trace.map(|t| t.elapsed());
        // The checkpoints' allocations stay for the next conversation's (those no copy of the
        // session shares): given back, each is 66 MB of Qwen4-35B-A3B's that the system unmaps
        // here and maps again, page by page, when the next prompt takes its checkpoints.
        for c in checkpoints.drain(..) {
            if spare.len() < QwenSession::SPARE
                && let Ok(mut c) = std::sync::Arc::try_unwrap(c)
            {
                c.states.clear();
                spare.push(std::mem::take(&mut c.states));
            }
        }
        if let (Some(t), Some(z)) = (trace, zeroed) {
            eprintln!(
                "[Qwen: a session started over in {:.2} ms, {:.2} of them zeroing its states]",
                t.elapsed().as_secs_f64() * 1e3,
                z.as_secs_f64() * 1e3
            );
        }
    }

    /// One token's forward pass as a device graph (`crate::gpu::decode`): dense layers with full
    /// attention (Llama 3, Qwen3, and Qwen3.5's attention layers); None when some layer or
    /// weight is not supported (Gated DeltaNet, MoE, LoRA, streamed weights).
    fn gpu_graph<'s>(&'s self, lay: Option<&crate::intervene::GpuLayout>) -> Option<crate::gpu::decode::Graph<'s>> {
        self.gpu_graph_with(lay, None)
    }

    /// [`Self::gpu_graph`], and for multi-token plans (`multi`: layers whose outputs to capture)
    /// per-layer Gated DeltaNet buffers (kept for replays) and the capture copies.
    fn gpu_graph_with<'s>(
        &'s self,
        lay: Option<&crate::intervene::GpuLayout>,
        multi: Option<&[usize]>,
    ) -> Option<crate::gpu::decode::Graph<'s>> {
        self.gpu_graph_mode(lay, multi, false, 0)
    }

    /// [`Self::gpu_graph_with`]; `prefill`: for a prefill plan (`Backend::decode_plan_prefill`):
    /// no LM head, and the Gated DeltaNet layers share their buffers (no replays). `from`: the
    /// first layer the graph runs (0: all of them); past 0 the input is the residual stream
    /// entering that layer, and the caches and states the graph reads are those of the layers
    /// from there ([`Hybrid`]).
    fn gpu_graph_mode<'s>(
        &'s self,
        lay: Option<&crate::intervene::GpuLayout>,
        multi: Option<&[usize]>,
        prefill: bool,
        from: usize,
    ) -> Option<crate::gpu::decode::Graph<'s>> {
        self.gpu_graph_layers(lay, multi, prefill, from..self.layers.len())
    }

    /// [`Self::gpu_graph_mode`] of `layers`: past 0 the last ones as there; the first ones up to
    /// `layers.end` end with the residual stream entering that layer (a prefill plan of a
    /// split's host layers, [`crate::gpu::decode::card_front`]: built under
    /// [`crate::gpu::decode::card_scope`], the weights the card's at each step).
    fn gpu_graph_layers<'s>(
        &'s self,
        lay: Option<&crate::intervene::GpuLayout>,
        multi: Option<&[usize]>,
        prefill: bool,
        layers: std::ops::Range<usize>,
    ) -> Option<crate::gpu::decode::Graph<'s>> {
        use crate::gpu::decode::{Graph, LinMode, Op};
        let (from, upto) = (layers.start, layers.end.min(self.layers.len()));
        use crate::intervene::GpuNeurons;
        if let Some(ex) = &self.exp {
            // Multi-token plans of Qwen4-Exp: speculative verification only (no capture layers).
            return if lay.is_none() && multi.is_none_or(|m| m.is_empty()) {
                self.exp_gpu_graph(ex, multi.is_some(), prefill)
            } else {
                None
            };
        }
        let cfg = &self.cfg;
        // Granite 3's embedding / residual / logit scales are applied on the CPU path only.
        cfg.granite_scales().is_none().then_some(())?;
        // (Part of the layers: no interventions, captures or split sides.)
        if from > 0 && (from >= self.layers.len() || lay.is_some() || multi.is_some_and(|m| !m.is_empty()) || self.is_front()) {
            return None;
        }
        // (The first layers: a split's host layers, no interventions or captures.)
        let first = upto < self.layers.len();
        if first && (from > 0 || upto == 0 || lay.is_some() || multi.is_some_and(|m| !m.is_empty()) || self.is_front()) {
            return None;
        }
        // Weights the card is sent at each step (no device copies: a split's host layers).
        let card = crate::gpu::decode::card_graph();
        let h = cfg.hidden_size;
        let eps = cfg.rms_norm_eps as f32;
        let (nh, nkv, hd) = (cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim);
        let gated = cfg.attn_output_gate;
        let qw = if gated { 2 * nh * hd } else { nh * hd };
        // Streamed weights (layers outside the resident set) are wrapped by the plan per step.
        // Hadamard-folded weights take their input through an `Op::Fold` first (`fold_in`).
        let dev = |l: &'s Lin, n_out: usize, n_in: usize| -> Option<&crate::gpu::DeviceWeight> {
            if card {
                return (!l.is_transient() && l.fold.is_none()).then(crate::gpu::decode::card_weight);
            }
            if l.is_transient() {
                return (self.stream.is_some() && l.fold.is_none()).then(crate::gpu::decode::streamed_weight);
            }
            if l.fold.is_some() {
                return l.device_weight_unfolded(n_out, n_in);
            }
            l.device_weight(n_out, n_in)
        };
        let mut g = Graph::new();
        if let Some(s) = &self.stream {
            g.gate = Some(std::sync::Arc::new(s.clone()));
        }
        let x = g.buf(h);
        let hn = g.buf(h);
        let qkv = g.buf(qw + 2 * nkv * hd);
        let qo = g.buf(nh * hd);
        let att = g.buf(nh * hd);
        let inter = self
            .layers
            .iter()
            .map(|l| match &l.ffn {
                Ffn::Dense(m) => m.inter,
                Ffn::Moe(m) => m.shared.as_ref().map_or(0, |s| s.inter),
            })
            .max()
            .unwrap_or(0);
        let act = g.buf(inter.max(1));
        let act2 = g.buf(inter.max(1));
        // MoE: router logits (and the shared expert's gate), the chosen experts, their activations.
        let (mut n_exp, mut top_k, mut e_inter) = (0, 0, 0);
        for l in &self.layers {
            if let Ffn::Moe(m) = &l.ffn {
                n_exp = n_exp.max(m.experts.down.len());
                top_k = top_k.max(m.experts.top_k);
                e_inter = e_inter.max(m.experts.inter);
            }
        }
        let rlogits = g.buf(n_exp + 1);
        let sel = g.buf((2 * top_k).max(1));
        let eact = g.buf((top_k * e_inter).max(1));
        let hidden = g.buf(h);
        let logits = g.buf(if prefill { 1 } else { cfg.vocab_size });
        g.input = x;
        g.hidden = hidden;
        g.n_hidden = h;
        // (A graph of the last layers starts from the residual stream: no greedy chains.)
        g.embed = (from == 0).then_some((&self.embed, 1.0));
        g.rope_halves = vec![self.inv_freq.len()];
        // Interventions: parameter buffers, then a hook op per residual point that has one.
        let (hot, cold) = (
            g.buf(lay.map_or(1, |l| l.hot_len.max(1))),
            g.buf(lay.map_or(1, |l| l.cold_len.max(1))),
        );
        if let Some(l) = lay {
            g.params = Some(((hot, l.hot_len), (cold, l.cold_len)));
        }
        let steer = |g: &mut Graph<'s>, p: usize| {
            if let Some(gp) = lay.and_then(|l| l.points.get(p).copied().flatten()) {
                g.ops.push(Op::Steer {
                    x,
                    n: h,
                    hot: hot.at(gp.hot),
                    cold: cold.at(gp.cold),
                    n_add: gp.n_add,
                    n_items: gp.n_items,
                });
            }
        };
        let edits = |l: usize| lay.map_or((None, None), |y| y.neurons[l]);
        steer(&mut g, 0);
        let lin = |l: &'s Lin, n_out: usize, n_in: usize, x, y, mode| -> Option<Op<'s>> {
            Some(Op::Linear {
                w: l.as_ref(),
                dev: dev(l, n_out, n_in)?,
                w2: None,
                n_out,
                n_in,
                x,
                y,
                mode,
            })
        };
        // Linear ops and their runtime LoRA updates (after all of them: the updates of a group
        // then wait for the matvecs together).
        type Job<'s> = (
            &'s Lin<'s>,
            usize,
            usize,
            crate::gpu::decode::View,
            crate::gpu::decode::View,
            LinMode,
        );
        // The jobs with each folded weight's input replaced by its transform (`Op::Fold`, one per
        // input and transform; the k-th transform of a width in a call goes to scratch buffer k of
        // that width). Folded weights take no LoRA updates on the device.
        let fold_bufs: std::cell::RefCell<Vec<(usize, usize, crate::gpu::decode::View)>> = Default::default();
        let fold_in = |g: &mut Graph<'s>, jobs: &[Job<'s>]| -> Option<Vec<Job<'s>>> {
            let mut done: Vec<(crate::gpu::decode::View, *const crate::hadamard::Fold, crate::gpu::decode::View)> = Vec::new();
            let mut out = Vec::with_capacity(jobs.len());
            for &(l, n_out, n_in, x, y, mode) in jobs {
                let Some(f) = l.fold.as_deref() else {
                    out.push((l, n_out, n_in, x, y, mode));
                    continue;
                };
                if l.has_lora() {
                    return None;
                }
                let fp = f as *const crate::hadamard::Fold;
                let v = match done.iter().find(|d| d.0 == x && d.1 == fp) {
                    Some(d) => d.2,
                    None => {
                        let k = done.iter().filter(|d| d.2.off == 0 && g.bufs[d.2.buf] == n_in).count();
                        let v = {
                            let mut fb = fold_bufs.borrow_mut();
                            match fb.iter().find(|e| e.0 == n_in && e.1 == k) {
                                Some(e) => e.2,
                                None => {
                                    let v = g.buf(n_in);
                                    fb.push((n_in, k, v));
                                    v
                                }
                            }
                        };
                        g.ops.push(Op::Fold {
                            x,
                            out: v,
                            n: n_in,
                            fold: f,
                        });
                        done.push((x, fp, v));
                        v
                    }
                };
                out.push((l, n_out, n_in, v, y, mode));
            }
            Some(out)
        };
        let put_all = |g: &mut Graph<'s>, jobs: &[Job<'s>]| -> Option<()> {
            let jobs = &fold_in(g, jobs)?[..];
            for &(l, n_out, n_in, x, y, mode) in jobs {
                g.ops.push(lin(l, n_out, n_in, x, y, mode)?);
            }
            let mut ups = Vec::new();
            for &(l, _, _, x, y, mode) in jobs {
                let gate = match mode {
                    LinMode::AddGated(v) => Some(v),
                    _ => None,
                };
                if let Some((down, up)) = g.lora_ops(l, x, y, gate)? {
                    g.ops.push(down);
                    ups.push(up);
                }
            }
            g.ops.extend(ups);
            Some(())
        };
        let put = |g: &mut Graph<'s>, l: &'s Lin, n_out: usize, n_in: usize, x, y, mode| put_all(g, &[(l, n_out, n_in, x, y, mode)]);
        // down(silu(gate(hn)) * up(hn)) added to x: one paired matvec when gate and up share a
        // format, else two and an elementwise op.
        let mlp = |g: &mut Graph<'s>, m: &'s Mlp<'s>, down_mode: LinMode, edit: Option<GpuNeurons>| -> Option<()> {
            if m.act != Act::Silu {
                return None;
            }
            let (gw, uw) = (m.gate.as_ref(), m.up.as_ref());
            let same_fold = match (&m.gate.fold, &m.up.fold) {
                (None, None) => true,
                (Some(a), Some(b)) => std::sync::Arc::ptr_eq(a, b),
                _ => false,
            };
            if crate::gpu::decode::pairable(&gw, &uw) && !m.gate.has_lora() && !m.up.has_lora() && same_fold {
                let xin = fold_in(g, &[(&m.gate, m.inter, h, hn, act, LinMode::Store)])?[0].3;
                g.ops.push(Op::Linear {
                    w: gw,
                    dev: dev(&m.gate, m.inter, h)?,
                    w2: Some((uw, dev(&m.up, m.inter, h)?)),
                    n_out: m.inter,
                    n_in: h,
                    x: xin,
                    y: act,
                    mode: LinMode::SiluPair,
                });
            } else {
                put_all(
                    g,
                    &[
                        (&m.gate, m.inter, h, hn, act2, LinMode::Store),
                        (&m.up, m.inter, h, hn, act, LinMode::Store),
                    ],
                )?;
                g.ops.push(Op::Glu {
                    g: act2,
                    u: act,
                    out: act,
                    n: m.inter,
                    gelu: false,
                });
            }
            if let Some(e) = edit {
                g.ops.push(Op::NeuronEdit {
                    act,
                    hot: hot.at(e.hot),
                    n: e.n,
                });
            }
            put(g, &m.down, h, m.inter, act, x, down_mode)?;
            Some(())
        };
        // The feed-forward block of a layer on hn, added to x: a dense MLP, or the MoE's routed
        // experts plus its sigmoid-gated shared expert.
        let ffn = |g: &mut Graph<'s>, f: &'s Ffn<'s>, l: usize| -> Option<()> {
            let (de, ee) = edits(l);
            let m = match f {
                Ffn::Dense(m) => return mlp(g, m, LinMode::Add, de),
                Ffn::Moe(m) => m,
            };
            // Streamed experts (always on-demand parts of their layer) are wrapped per step by
            // the plan once routing chose them.
            let streams = self.stream.is_some();
            let off = |l: &Lin| l.is_transient() && !streams;
            if m.experts.act != crate::moe::Act::Silu || m.experts.down.iter().any(off) {
                return None;
            }
            // The plan routes by softmax and adds a gated shared expert (Qwen3.5), or none
            // (Qwen3 MoE), or by sigmoid scores with a selection bias and adds an ungated one
            // (MiniCPM5). MiniMax (sigmoid routing without a shared expert): CPU for now.
            let ne = m.experts.down.len();
            match (&m.shared, &m.shared_gate, &m.route_bias) {
                (None, None, None) if de.is_none() => {}
                (Some(_), Some(_), None) | (Some(_), None, Some(_)) => {}
                _ => return None,
            }
            match (&m.shared_gate, &m.route_bias) {
                (Some(_), Some(_)) => return None,
                (gate, bias) => g.ops.push(Op::Route {
                    x: hn,
                    router: &m.router,
                    gate: gate.as_deref(),
                    n_exp: ne,
                    h,
                    k: m.experts.top_k,
                    logits: rlogits,
                    sel,
                    expert_scale: None,
                    sigmoid: bias.as_ref().map(|(b, s)| (&b[..], *s)),
                    renorm: m.renorm,
                }),
            }
            if let Some(shared) = &m.shared {
                let shared_mode = if m.shared_gate.is_some() {
                    LinMode::AddGated(rlogits.at(ne))
                } else {
                    LinMode::Add
                };
                mlp(g, shared, shared_mode, de)?;
            }
            let mut gate = Vec::with_capacity(ne);
            let mut up = Vec::with_capacity(ne);
            for gu in &m.experts.gate_up {
                match gu {
                    crate::moe::GateUp::Fused(l) if !off(l) => gate.push(l.as_ref()),
                    crate::moe::GateUp::Split(a, b) if !off(a) && !off(b) => {
                        gate.push(a.as_ref());
                        up.push(b.as_ref());
                    }
                    _ => return None,
                }
            }
            let lora = g.expert_lora(&m.experts, m.experts.top_k)?;
            g.ops.push(Op::Experts(crate::gpu::decode::Experts {
                gate,
                up: (!up.is_empty()).then_some(up),
                down: m.experts.down.iter().map(|l| l.as_ref()).collect(),
                h,
                inter: m.experts.inter,
                k: m.experts.top_k,
                x: hn,
                sel,
                act: eact,
                y: x,
                gelu: false,
                relu2: false,
                add: true,
                edits: ee.map(|e| (hot.at(e.hot), e.n)),
                lora,
            }));
            Some(())
        };
        let (nk, nv, hdk, hdv) = (
            cfg.linear_num_key_heads,
            cfg.linear_num_value_heads,
            cfg.linear_key_head_dim,
            cfg.linear_value_head_dim,
        );
        let (key_dim, value_dim) = (nk * hdk, nv * hdv);
        let conv_dim = 2 * key_dim + value_dim;
        let has_gdn = self.layers.iter().any(|l| matches!(l.mixer, Mixer::Gdn(_)));
        // Gated DeltaNet: raw projections [qkv | z | b | a], then the conv outputs.
        let gproj = g.buf(if has_gdn { conv_dim + value_dim + 2 * nv } else { 1 });
        let gconv = g.buf(if has_gdn { conv_dim } else { 1 });
        let gout = g.buf(if has_gdn { value_dim } else { 1 });
        // Multi-token plans: the residual after the captured layers, copied out.
        let cap = multi.map(|m| g.buf((m.len() * h).max(1)));
        if let (Some(c), Some(m)) = (cap, multi) {
            g.capture = Some((c, m.len() * h));
        }
        let capture = |g: &mut Graph<'s>, li: usize| {
            if let (Some(c), Some(m)) = (cap, multi) {
                for (i, _) in m.iter().enumerate().filter(|e| *e.1 == li) {
                    g.ops.push(Op::Ew {
                        kind: crate::gpu::decode::Ew::Scale(1.0),
                        a: x,
                        b: None,
                        out: c.at(i * h),
                        n: h,
                    });
                }
            }
        };
        for (li, layer) in self.layers.iter().enumerate().take(upto).skip(from) {
            g.units.push((g.ops.len(), li));
            // Multi-token plans keep each recurrent layer's inputs in its own buffers.
            let (gproj, gconv) = if multi.is_some() && !prefill && matches!(layer.mixer, Mixer::Gdn(_)) {
                (g.buf(conv_dim + value_dim + 2 * nv), g.buf(conv_dim))
            } else {
                (gproj, gconv)
            };
            g.ops.push(Op::norm(x, hn, &layer.ln_in, h, eps));
            let at = match &layer.mixer {
                // MiniMax: norms over all heads, block-sparse attention (CPU for now).
                // LFM3 (convs, sandwich norms, gated heads, two RoPEs) runs on the CPU path.
                Mixer::Attn(at) if at.indexer.is_some() || cfg.qk_norm_full() || at.head_gate.is_some() => return None,
                Mixer::Lightning(_) | Mixer::Conv(_) => return None,
                Mixer::Attn(at) => at,
                Mixer::Gdn(gd) => {
                    let st = g.states.len();
                    g.states.push(nv * hdk * hdv);
                    g.states.push((cfg.linear_conv_kernel_dim - 1) * conv_dim);
                    put_all(
                        &mut g,
                        &[
                            (&gd.qkv, conv_dim, h, hn, gproj, LinMode::Store),
                            (&gd.z, value_dim, h, hn, gproj.at(conv_dim), LinMode::Store),
                            (&gd.b, nv, h, hn, gproj.at(conv_dim + value_dim), LinMode::Store),
                            (&gd.a, nv, h, hn, gproj.at(conv_dim + value_dim + nv), LinMode::Store),
                        ],
                    )?;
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
                        sigmoid_gate: cfg.gdn_sigmoid_gate(),
                        decay_coef: &gd.decay_coef,
                        dt_bias: &gd.dt_bias,
                        norm_w: &gd.norm_w,
                        eps,
                    }));
                    put(&mut g, &gd.out, h, value_dim, gout, x, LinMode::Add)?;
                    steer(&mut g, 2 * li + 1);
                    g.ops.push(Op::norm(x, hn, &layer.ln_post, h, eps));
                    ffn(&mut g, &layer.ffn, li)?;
                    steer(&mut g, 2 * li + 2);
                    capture(&mut g, li);
                    continue;
                }
            };
            if at.bias.is_some() {
                return None;
            }
            let slot = g.kv.len();
            g.kv.push((nkv, hd));
            put_all(
                &mut g,
                &[
                    (&at.q, qw, h, hn, qkv, LinMode::Store),
                    (&at.k, nkv * hd, h, hn, qkv.at(qw), LinMode::Store),
                    (&at.v, nkv * hd, h, hn, qkv.at(qw + nkv * hd), LinMode::Store),
                ],
            )?;
            g.ops.push(Op::QkRope {
                qkv,
                q_out: qo,
                kv: slot,
                nh,
                nkv,
                hd,
                half_rot: self.inv_freq.len(),
                q_stride: if gated { 2 * hd } else { hd },
                k_off: qw,
                v_off: qw + nkv * hd,
                interleaved: cfg.rope_interleaved,
                q_norm: at.q_norm.as_deref(),
                k_norm: at.k_norm.as_deref(),
                eps,
                rope: 0,
                v_norm: false,
                v_from_k: false,
            });
            g.ops.push(Op::Attend {
                q: qo,
                out: att,
                kv: slot,
                nh,
                nkv,
                hd,
                scale: cfg.attn_scale(),
                window: None,
                gate: gated.then_some((qkv.at(hd), 2 * hd)),
                block: None,
            });
            put(&mut g, &at.o, h, nh * hd, att, x, LinMode::Add)?;
            steer(&mut g, 2 * li + 1);
            g.ops.push(Op::norm(x, hn, &layer.ln_post, h, eps));
            ffn(&mut g, &layer.ffn, li)?;
            steer(&mut g, 2 * li + 2);
            capture(&mut g, li);
        }
        if self.is_front() || first {
            // The first layers of a split model: the pass ends with the residual stream, which
            // the worker takes from there (or the device's layers of a split between host and
            // device).
            g.hidden = x;
            g.head_from = g.ops.len();
            g.units.push((g.ops.len(), self.layers.len()));
            return Some(g);
        }
        g.ops.push(Op::norm(x, hidden, &self.final_norm, h, eps));
        g.head_from = g.ops.len();
        g.units.push((g.ops.len(), self.layers.len()));
        if prefill {
            return Some(g);
        }
        put(&mut g, &self.lm_head, cfg.vocab_size, h, hidden, logits, LinMode::Store)?;
        g.logits = Some((logits, cfg.vocab_size));
        Some(g)
    }

    /// Whether decode steps may run on the device: GPU decoding is on, and streamed weights (if
    /// any) may be decoded there ([`crate::gpu::stream_decode_enabled`]).
    fn gpu_decode_on(&self) -> bool {
        crate::gpu::decode_enabled() && !self.cfg.bidirectional && (self.stream.is_none() || crate::gpu::stream_decode_enabled())
    }

    /// Whether new sessions' attention will have device copies ([`crate::gpu::session_kv_half`]):
    /// the model decodes on the device (not streamed with device decoding off, nor streamed
    /// with on-demand experts measured faster on the CPU), and its plan was not found
    /// impossible (a plan not asked for yet is taken to be possible; one without room is asked
    /// for again; a model split between host and device asks for none of all of its layers).
    fn device_kv(&self) -> bool {
        let settled_cpu = self.choosing_device() && !self.stream_choice.measuring() && !self.stream_choice.want_gpu();
        self.gpu_decode_on() && !settled_cpu && !self.gpu_plans.never(0)
    }

    /// Whether the model's decode plans have room on the device ([`crate::gpu::decode::PlanRoom`]).
    pub(crate) fn plan_room(&self) -> std::sync::Arc<crate::gpu::decode::PlanRoom> {
        self.gpu_plans.room()
    }

    /// The GPU decode plan, compiled on first use (pipelines, buffers: ~0.1-0.2 s, so multi-token
    /// passes build it ahead of the first decode step); None when unavailable.
    pub(crate) fn gpu_plan(&self) -> Option<std::sync::Arc<dyn crate::gpu::decode::DecodePlan>> {
        self.gpu_plan_for(None)
    }

    /// Whether single-token decode steps run as whole passes on the GPU (a decode plan exists for
    /// this model on the installed backend); false without one, or when GPU decoding is off.
    pub fn gpu_decode_available(&self) -> bool {
        self.gpu_plan().is_some()
    }

    /// The plan for an intervention layout (None: without interventions).
    fn gpu_plan_for(&self, lay: Option<&crate::intervene::GpuLayout>) -> Option<std::sync::Arc<dyn crate::gpu::decode::DecodePlan>> {
        // (Not under `gpu::on_cpu`: the cache would keep its None.)
        let be = crate::gpu::active()?;
        if !self.gpu_decode_on() || self.hybrid_whole_off() {
            return None;
        }
        self.gpu_plans.get(lay.map_or(0, |l| l.signature()), || {
            let g = self.gpu_graph(lay);
            if std::env::var_os("OXINFER_GPU_PLAN_DEBUG").is_some() {
                eprintln!(
                    "[gpu decode graph: {}]",
                    g.as_ref().map_or("none".into(), |g| format!("{} ops", g.ops.len()))
                );
            }
            let g = g?;
            // A LookAtMyQuant pack's graph runs on the pack's own plans (`crate::lamq`).
            let p = match &self.lamq_head {
                Some(_) => crate::lamq::gpu_plan(be, self, &g),
                None => be.decode_plan(&g),
            };
            if std::env::var_os("OXINFER_GPU_PLAN_DEBUG").is_some() {
                eprintln!("[gpu decode plan: {}]", if p.is_some() { "built" } else { "none" });
            }
            p
        })
    }

    /// Greedy decoding chained on the device ([`crate::generate::TextLm::decode_greedy`]): the
    /// GPU decode plan's passes, each starting from the argmax of the one before
    /// ([`crate::gpu::decode::DecodePlan::greedy`]), exactly the tokens and caches of one-token
    /// steps with the host's argmax. None (the session untouched) where plain steps would not
    /// run on the plan's one-token path (interventions, captures, explicit positions, streamed
    /// weights, Qwen4-Exp, `OXINFER_GPU_DECODE_CHECK`) or with the chain off
    /// ([`crate::gpu::set_decode_chain`]).
    pub fn decode_greedy(
        &self,
        sess: &mut QwenSession,
        first: u32,
        max: usize,
        on: &mut dyn FnMut(u32) -> crate::generate::Chain,
    ) -> Option<usize> {
        self.decode_chained(sess, first, max, None, on)
    }

    /// [`Self::decode_greedy`] for the sampling `samp` ([`crate::generate::TextLm::decode_sampled`]):
    /// exactly the tokens and caches of one-token GPU steps with the host's sampler.
    pub fn decode_sampled(
        &self,
        sess: &mut QwenSession,
        first: u32,
        max: usize,
        samp: &crate::sampler::DeviceSampling,
        draw: &mut dyn FnMut(usize) -> f32,
        on: &mut dyn FnMut(u32) -> crate::generate::Chain,
    ) -> Option<usize> {
        self.decode_chained(sess, first, max, Some((samp, draw)), on)
    }

    fn decode_chained(
        &self,
        sess: &mut QwenSession,
        first: u32,
        max: usize,
        samp: Option<(&crate::sampler::DeviceSampling, &mut dyn FnMut(usize) -> f32)>,
        on: &mut dyn FnMut(u32) -> crate::generate::Chain,
    ) -> Option<usize> {
        if !crate::gpu::decode_chain_enabled()
            || !self.gpu_decode_on()
            || crate::gpu::decode::check()
            || self.is_front()
            || self.exp.is_some()
            || self.stream.is_some()
            || sess.iv.active()
            || !sess.capture.is_empty()
            || sess.positions.is_some()
            || sess.deepstack.is_some()
        {
            return None;
        }
        let plan = self.gpu_plan()?;
        let spans = sess.spans.clone();
        let rope = |pos: usize| {
            let (mut cs, sin) = self.rope_cs(&spans, pos, 1);
            cs.extend_from_slice(&sin);
            cs
        };
        let kept = sess.gpu_states_kept;
        let mut kv: Vec<&mut LayerCache> = sess.kv.iter_mut().flatten().collect();
        let mut states: Vec<&mut [f32]> = sess
            .gdn
            .iter_mut()
            .flatten()
            .flat_map(|g| [&mut g.s[..], &mut g.conv[..]])
            .collect();
        let _timer = prof::start(Cat::Matmul);
        let g = crate::gpu::decode::Greedy {
            pos: sess.pos,
            first,
            max,
            rope_cs: &rope,
            kv: &mut kv,
            states: &mut states,
            states_kept: kept,
            on,
        };
        let n = match samp {
            Some((ds, draw)) => plan.sampled(&mut sess.gpu, g, ds, draw),
            None => plan.greedy(&mut sess.gpu, g),
        }?;
        sess.gpu_states_kept = true;
        sess.gpu_rec = None;
        sess.rec_span = None;
        sess.pos += n;
        Some(n)
    }

    /// Runs token `tok` through the GPU decode plan: the final-normed hidden state and, if
    /// wanted, the logits. None (nothing changed) when GPU decoding is off or unavailable.
    fn gpu_step(&self, sess: &mut QwenSession, tok: u32, want_logits: bool) -> Option<(Vec<f32>, Option<Vec<f32>>)> {
        self.gpu_step_x(sess, tok, None, want_logits)
    }

    /// [`Self::gpu_step`] with the input row given (`row`: the residual stream the first layer
    /// takes, instead of `tok`'s embedding; the last layers of a split model).
    pub(crate) fn gpu_step_x(
        &self,
        sess: &mut QwenSession,
        tok: u32,
        row: Option<&[f32]>,
        want_logits: bool,
    ) -> Option<(Vec<f32>, Option<Vec<f32>>)> {
        if !self.gpu_decode_on() {
            return None;
        }
        if !sess.iv.gpu_ok() {
            return None;
        }
        if self.choosing_device() && !self.stream_choice.want_gpu() {
            return None;
        }
        if let Some(ex) = &self.exp {
            return self.exp_gpu_step(ex, sess, tok, want_logits);
        }
        let ivc = sess.iv.iv.clone();
        let data = ivc.as_ref().and_then(|c| c.gpu_data());
        // A model too large for the card: its host layers, then the device's from their
        // residual stream ([`Hybrid`]).
        let hy = (row.is_none() && data.is_none() && Self::hybrid_session(sess))
            .then(|| self.hybrid())
            .flatten();
        let (plan, from) = match hy {
            Some(hy) => (hy.step.clone(), hy.from),
            None => (self.gpu_plan_for(data.map(|d| &d.layout))?, 0),
        };
        let start = sess.pos;
        let hot = sess.iv.gpu_hot(sess.pos);
        let cfg = &self.cfg;
        let h = cfg.hidden_size;
        let mut x = vec![0f32; h];
        match row {
            Some(r) => x.copy_from_slice(r),
            None if from > 0 => x = self.host_front(sess, &[tok], &[], from),
            None => self.embed.row(tok as usize, &mut x),
        }
        let _timer = prof::start(Cat::Matmul);
        let (mut cs, sin) = self.rope_cs(&sess.spans, sess.pos, 1);
        cs.extend_from_slice(&sin);
        let mut hidden = vec![0f32; h];
        let mut logits = (want_logits && !self.is_front()).then(|| vec![0f32; cfg.vocab_size]);
        let kept = sess.gpu_states_kept;
        let mut kv: Vec<&mut LayerCache> = sess.kv[from..].iter_mut().flatten().collect();
        let mut states: Vec<&mut [f32]> = sess.gdn[from..]
            .iter_mut()
            .flatten()
            .flat_map(|g| [&mut g.s[..], &mut g.conv[..]])
            .collect();
        let step = crate::gpu::decode::Step {
            pos: sess.pos,
            t: 1,
            rope_cs: &cs,
            x: &x,
            x2: &[],
            kv: &mut kv,
            states: &mut states,
            hidden: &mut hidden,
            logits: logits.as_deref_mut(),
            params: data.zip(ivc.as_ref()).map(|(d, c)| (&hot[..], &d.cold[..], c.id())),
            capture: None,
            scratch: false,
            states_kept: kept,
        };
        // Where the plan can, the new recurrent states are written beside the old ones, so
        // that a step the device fails runs again from states that are whole; the two sets
        // then change places (no copy).
        let aside = plan.steps_aside();
        let ok = if aside {
            plan.step_with_spare(&mut sess.gpu, step, &mut sess.states_spare)
        } else {
            plan.step(&mut sess.gpu, step)
        };
        drop(states);
        if ok && aside {
            for (i, g) in sess.gdn[from..].iter_mut().flatten().enumerate() {
                sess.states_spare.swap(2 * i, &mut g.s);
                sess.states_spare.swap(2 * i + 1, &mut g.conv);
            }
        }
        sess.gpu_states_kept = ok;
        if !ok {
            sess.gpu_pass_failed();
            // (A hybrid step: the device's layers on the host, from the host layers' output.)
            if from > 0 {
                debug_assert_eq!(sess.pos, start);
                let hs = self.host_back(sess, &[tok], x, from);
                let l = logits.is_some().then(|| self.logits(&hs, 1));
                return Some((hs, l));
            }
            return None;
        }
        sess.rec_span = None;
        sess.pos += 1;
        Some((hidden, logits))
    }

    /// The multi-token GPU plan capturing the outputs of `layers` (sorted), compiled on first use
    /// (`fast`: on the batched fast-verification kernels, see
    /// [`crate::gpu::Backend::decode_plan_multi_fast`]).
    /// The multi-token plan without captured layers for a pass of `t` tokens (the smallest of 1,
    /// 8 and [`MULTI_TOKENS`] that holds them).
    pub(crate) fn gpu_multi_plan_pub(&self, t: usize, fast: bool) -> Option<std::sync::Arc<dyn crate::gpu::decode::DecodePlan>> {
        let n = if t == 1 {
            1
        } else if t <= 8 {
            8
        } else {
            MULTI_TOKENS
        };
        (t <= MULTI_TOKENS).then(|| self.gpu_multi_plan(&[], n, fast))?
    }

    /// Reuse a verification plan up to its token limit. The larger
    /// plan has one cache and one set of recurrent states per row.
    pub(crate) fn gpu_rows_plan(&self, rows: usize, fast: bool) -> Option<std::sync::Arc<dyn crate::gpu::decode::DecodePlan>> {
        if rows <= MULTI_TOKENS {
            self.gpu_multi_plan_pub(rows, fast)
        } else if !fast && rows <= QWEN4_ROWS {
            self.gpu_multi_plan(&[], QWEN4_ROWS, false)
        } else {
            None
        }
    }

    /// The host's layers `0..upto` of a pass over `tokens` on the CPU alone ([`Hybrid`]): the
    /// residual stream entering layer `upto`, `[t, hidden]`. Their keys and values are in the
    /// session's caches; the session's position is left where it was, for the device's layers.
    fn host_front(&self, sess: &mut QwenSession, tokens: &[u32], mm: &[(usize, &[f32])], upto: usize) -> Vec<f32> {
        let start = sess.pos;
        // (The host layers' recurrent states are not the device's: those it keeps stay whole.)
        let kept = sess.gpu_states_kept;
        HOST_UPTO.with(|u| u.set(Some(upto)));
        // (Taken by the pass at once; reset should it not start.)
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                HOST_UPTO.with(|u| u.set(None));
            }
        }
        let _reset = Reset;
        let x = self.forward_impl(sess, tokens, mm, false, false);
        sess.pos = start;
        sess.rec_span = None;
        sess.gpu_states_kept = kept;
        x
    }

    /// [`Self::host_front`] on the device: the host layers' card plan `front`
    /// ([`crate::gpu::decode::card_front`], their weights sent to the card at each step), the
    /// rest of the tokens on the host should a chunk fail there.
    fn card_front(
        &self,
        front: &dyn crate::gpu::decode::DecodePlan,
        sess: &mut QwenSession,
        tokens: &[u32],
        mm: &[(usize, &[f32])],
        upto: usize,
    ) -> Vec<f32> {
        let (t, h) = (tokens.len(), self.cfg.hidden_size);
        let start = sess.pos;
        let mut x0 = crate::kernels::zeros(t * h);
        for_chunks(&mut x0, h, t > 1, |ti, row| self.embed.row(tokens[ti] as usize, row));
        for &(i, emb) in mm {
            x0[i * h..(i + 1) * h].copy_from_slice(emb);
        }
        let half = self.inv_freq.len();
        let spans = sess.spans.clone();
        let rope = |pos: usize, m: usize| {
            let (cos, sin) = self.rope_cs(&spans, pos, m);
            let mut cs = Vec::with_capacity(2 * m * half);
            for j in 0..m {
                cs.extend_from_slice(&cos[j * half..(j + 1) * half]);
                cs.extend_from_slice(&sin[j * half..(j + 1) * half]);
            }
            cs
        };
        // (The device layers' KV copies the split counted: a session keeps the card plan's
        // copies in what its own leave of them.)
        let planned: Vec<(u64, usize)> = self.hybrid_kv_bytes()[upto..]
            .iter()
            .filter(|&&b| b > 0)
            .map(|&b| (b, crate::gpu::decode::HYBRID_KV_TOKENS))
            .collect();
        let (mut x, c) = {
            let _timer = prof::start(Cat::Matmul);
            let QwenSession { kv, gdn, gpu, .. } = sess;
            let mut kv: Vec<&mut LayerCache> = kv[..upto].iter_mut().flatten().collect();
            let mut states: Vec<&mut [f32]> = gdn[..upto]
                .iter_mut()
                .flatten()
                .flat_map(|g| [&mut g.s[..], &mut g.conv[..]])
                .collect();
            crate::gpu::decode::card_front(front, start, &x0, h, h, &rope, &mut kv, &mut states, gpu, &planned)
        };
        if c < t {
            // (The rest on the host, from where the device stopped.)
            sess.pos = start + c;
            let rest: Vec<(usize, &[f32])> = mm.iter().filter(|m| m.0 >= c).map(|&(i, e)| (i - c, e)).collect();
            x.extend_from_slice(&self.host_front(sess, &tokens[c..], &rest, upto));
        }
        sess.pos = start;
        sess.rec_span = None;
        x
    }

    /// The device's layers `from..` of a hybrid pass the device failed, on the CPU alone from
    /// the residual stream `x` the host's layers gave (`[t, hidden]`): the final-normed hidden
    /// states, the session past the tokens. (A failed pass leaves the device layers' caches and
    /// states as before it; the host's have the tokens already, which a pass of every layer
    /// again would add twice to their recurrent states.)
    fn host_back(&self, sess: &mut QwenSession, tokens: &[u32], x: Vec<f32>, from: usize) -> Vec<f32> {
        HOST_BACK.with(|b| *b.borrow_mut() = Some((from, x)));
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                HOST_BACK.with(|b| b.borrow_mut().take());
            }
        }
        let _reset = Reset;
        self.forward_impl(sess, tokens, &[], false, false)
    }

    /// The layers a model too large for its CUDA card runs there (the others on the host's
    /// CPU, each pass crossing once), once a plan was asked for; None while the whole model's
    /// passes are the device's or the host's.
    pub fn device_layers(&self) -> Option<std::ops::Range<usize>> {
        self.hybrid.current().map(|h| h.from..self.layers.len())
    }

    /// Whether a session's passes may take a hybrid model's plans: no interventions, captures,
    /// explicit positions or DeepStack features.
    fn hybrid_session(sess: &QwenSession) -> bool {
        !sess.iv.active() && sess.capture.is_empty() && sess.positions.is_none() && sess.deepstack.is_none()
    }

    /// Whether the model was found too large for the card and runs [`Hybrid`], or the host's
    /// passes while it waits for room for one (false until that was decided).
    fn hybrid_set(&self) -> bool {
        self.hybrid.is_split()
    }

    /// Whether the plans of all of the model's layers are not for the device: it is split, or
    /// too large for the card and waiting for room for a split.
    fn hybrid_whole_off(&self) -> bool {
        self.hybrid().is_some() || self.hybrid_set()
    }

    /// The model's hybrid plans when its device weights do not fit the card ([`Hybrid`]),
    /// decided the first time a plan is asked for; None when the whole model's plans are for
    /// the device (or for none).
    fn hybrid(&self) -> Option<std::sync::Arc<Hybrid>> {
        if !self.gpu_decode_on() {
            return None;
        }
        let be = crate::gpu::active()?;
        self.hybrid.get(|| self.build_hybrid(be), |cur, free| self.rehybrid(be, cur, free))
    }

    /// The device bytes of each layer of a hybrid split: its weights (every expert), the keys
    /// and values of [`crate::gpu::decode::HYBRID_KV_TOKENS`] positions, a recurrent layer's
    /// states (two sets: a step writes the new ones beside the old).
    fn hybrid_layer_bytes(&self) -> Vec<u64> {
        let cfg = &self.cfg;
        let w = self.hybrid_weights(&|w: &Lin| w.bytes());
        self.layers
            .iter()
            .zip(w)
            .zip(self.hybrid_kv_bytes())
            .map(|((l, w), kv)| {
                let more = match &l.mixer {
                    Mixer::Attn(_) => kv as usize,
                    Mixer::Gdn(g) => {
                        let conv = g.conv_w.len() / cfg.linear_conv_kernel_dim.max(1) * cfg.linear_conv_kernel_dim.saturating_sub(1);
                        let st = cfg.linear_num_value_heads * cfg.linear_key_head_dim * cfg.linear_value_head_dim;
                        2 * 4 * (st + conv)
                    }
                    _ => 0,
                };
                w + more as u64
            })
            .collect()
    }

    /// The bytes of each layer's device copy of its keys and values over
    /// [`crate::gpu::decode::HYBRID_KV_TOKENS`] positions (0 for a recurrent layer).
    fn hybrid_kv_bytes(&self) -> Vec<u64> {
        let cfg = &self.cfg;
        let kv_row = 2 * crate::gpu::kv_copy_row_bytes(cfg.num_key_value_heads, cfg.head_dim);
        self.layers
            .iter()
            .map(|l| match l.mixer {
                Mixer::Attn(_) => (crate::gpu::decode::HYBRID_KV_TOKENS * kv_row) as u64,
                _ => 0,
            })
            .collect()
    }

    /// The bytes `w` gives each layer's weights (attention or Gated DeltaNet, every expert).
    fn hybrid_weights(&self, w: &dyn Fn(&Lin) -> usize) -> Vec<u64> {
        (0..self.layers.len())
            .map(|l| self.hybrid_lins(l).iter().map(|x| w(x) as u64).sum())
            .collect()
    }

    /// Layer `l`'s weights a split's plans read (attention or Gated DeltaNet, every expert).
    fn hybrid_lins(&self, l: usize) -> Vec<&Lin<'a>> {
        let l = &self.layers[l];
        let mut v = match &l.mixer {
            Mixer::Attn(a) => a.lins(),
            Mixer::Gdn(g) => vec![&g.qkv, &g.z, &g.b, &g.a, &g.out],
            _ => Vec::new(),
        };
        v.extend(l.ffn.lins());
        v
    }

    /// Frees the device copies of the weights of layers `0..upto`, the host's side of the
    /// split in use (`crate::gpu::decode::hybrid_release`).
    fn hybrid_release(&self, upto: usize) {
        crate::gpu::decode::hybrid_release((0..upto.min(self.layers.len())).flat_map(|l| self.hybrid_lins(l)));
    }

    /// The bytes of each layer's weights and of the head that the device holds already
    /// ([`Lin::resident_bytes`]), which a split needs no room for.
    fn hybrid_resident(&self) -> (Vec<u64>, u64) {
        (
            self.hybrid_weights(&|w: &Lin| w.resident_bytes()),
            self.lm_head.resident_bytes() as u64,
        )
    }

    /// Per layer, the floats of its key row (0 for a recurrent layer).
    fn hybrid_kv_rows(&self) -> Vec<usize> {
        let row = self.cfg.num_key_value_heads * self.cfg.head_dim;
        self.layers
            .iter()
            .map(|l| if matches!(l.mixer, Mixer::Attn(_)) { row } else { 0 })
            .collect()
    }

    /// What a split's plans take besides its layers, measured on the plans of the last layers
    /// (from the last one of each kind on: its mixer, dense MLP or routed experts) and the head
    /// ([`crate::gpu::decode::HybridRoom::measure`]).
    fn hybrid_room(&self, be: &'static dyn crate::gpu::Backend) -> crate::gpu::decode::HybridRoom {
        // (Qwen3.5's last layer is an attention one: alone, it left out the Gated DeltaNet
        // layers' buffers, which its device layers' prompt plan takes.)
        let kind: Vec<_> = self
            .layers
            .iter()
            .map(|l| (std::mem::discriminant(&l.mixer), std::mem::discriminant(&l.ffn)))
            .collect();
        let last = crate::gpu::decode::hybrid_probe_from(&kind);
        if std::env::var_os("OXINFER_GPU_PLAN_DEBUG").is_some() {
            eprintln!(
                "[qwen hybrid room: measured on the plans of layers {last}..{} and the head]",
                kind.len()
            );
        }
        let step = self.gpu_graph_mode(None, None, false, last).and_then(|g| be.decode_plan(&g));
        let prompt = self
            .gpu_graph_mode(None, None, true, last)
            .and_then(|g| be.decode_plan_prefill(&g, prefill_plan_tokens()));
        crate::gpu::decode::HybridRoom::measure(step.as_deref(), prompt.as_deref(), &self.hybrid_kv_rows())
            .with_copies(self.hybrid_kv_bytes())
    }

    /// The prompt plan of the host layers `0..upto` of a split whose weights go to the card at
    /// each step ([`crate::gpu::decode::card_front`]); None with `OXINFER_GPU_CARD=0`, or
    /// where it cannot be built (a format without device kernels, no room).
    fn hybrid_card_plan(&self, be: &'static dyn crate::gpu::Backend, upto: usize) -> Option<CardPlan> {
        if !crate::gpu::decode::card_on() || upto == 0 {
            return None;
        }
        let p = crate::gpu::decode::card_scope(|| {
            let g = self.gpu_graph_layers(None, None, true, 0..upto)?;
            let min = crate::gpu::decode::card_min_tokens(&g);
            be.decode_plan_prefill(&g, prefill_plan_tokens()).map(|p| (p, min))
        });
        if p.is_none() && !crate::gpu::decode::card_measuring() && std::env::var_os("OXINFER_GPU_PLAN_DEBUG").is_some() {
            eprintln!("[hybrid: no card plan of layers 0..{upto}]");
        }
        p
    }

    /// The bytes of a card plan's two slots ([`Self::hybrid_card_plan`]) of every layer but
    /// the last (a split's host layers are fewer: the most it takes).
    fn hybrid_slot(&self) -> crate::gpu::decode::CardSlots {
        if !crate::gpu::decode::card_on() {
            return Default::default();
        }
        let g = crate::gpu::decode::card_scope(|| self.gpu_graph_layers(None, None, true, 0..self.layers.len() - 1));
        crate::gpu::decode::card_slot_bytes(g.as_ref())
    }

    /// The whole model's one-token and prompt plans, as [`Self::gpu_plan`] and
    /// [`Self::gpu_prefill_plan`] build them, for [`crate::gpu::decode::hybrid_split`] to
    /// measure.
    fn hybrid_whole_plans(&self, be: &'static dyn crate::gpu::Backend) -> crate::gpu::decode::WholePlans {
        let step = self.gpu_graph(None).and_then(|g| be.decode_plan(&g));
        let prompt = step.as_ref().and_then(|_| {
            self.gpu_graph_mode(None, Some(&[]), true, 0)
                .and_then(|g| be.decode_plan_prefill(&g, prefill_plan_tokens()))
        });
        (step, prompt)
    }

    /// The step and prompt plans of a hybrid split whose device layers start at `from`, and,
    /// when a build found no room on the device, the most bytes an allocation lacked
    /// ([`crate::gpu::decode::take_alloc_short`]).
    fn hybrid_plans(&self, be: &'static dyn crate::gpu::Backend, from: usize, card: bool) -> (Option<HybridPlans>, Option<u64>) {
        let t0 = crate::clock::Instant::now();
        let _ = crate::gpu::decode::take_alloc_short();
        let built = self
            .gpu_graph_mode(None, None, false, from)
            .and_then(|g| be.decode_plan(&g))
            .map(|s| {
                // The two prompt plans share an arena.
                let (p, f, short) = crate::gpu::decode::card_pair(
                    card,
                    || {
                        self.gpu_graph_mode(None, None, true, from)
                            .and_then(|g| be.decode_plan_prefill(&g, prefill_plan_tokens()))
                    },
                    || self.hybrid_card_plan(be, from),
                );
                ((s, p, f), short)
            });
        let (built, short) = match built {
            Some((b, short)) => (Some(b), short),
            None => (None, crate::gpu::decode::take_alloc_short()),
        };
        if std::env::var_os("OXINFER_GPU_PLAN_DEBUG").is_some() {
            eprintln!(
                "[hybrid plans from layer {from}: {} in {:.2}s]",
                match &built {
                    Some((_, Some(_), Some(_))) => "built, and the host layers' card plan",
                    Some((_, Some(_), None)) => "built",
                    Some((_, None, _)) => "a step plan only",
                    None => "none",
                },
                t0.elapsed().as_secs_f64()
            );
        }
        (built, short)
    }

    /// [`Self::hybrid`]'s look at a split while the model runs: with `free` MB free on the
    /// card, room for clearly more of the layers there ([`crate::gpu::decode::hybrid_better`])
    /// builds the plans of the new split beside the old ones.
    fn rehybrid(&self, be: &'static dyn crate::gpu::Backend, cur: &Hybrid, free: usize) -> crate::gpu::decode::Relook<Hybrid> {
        use crate::gpu::decode::{
            Build, HybridFit, Relook, Split, hybrid_better, hybrid_build, hybrid_from, hybrid_kv_need, hybrid_last, hybrid_less,
            kv_copies_held_by,
        };
        if crate::gpu::decode::HybridPolicy::read().forced().is_some() {
            return Relook::Keep;
        }
        let nl = self.layers.len();
        let layer = cur.room.with_layers(&self.hybrid_layer_bytes());
        // (Besides the new plans' buffers, the room the device layers' KV copies still take.)
        let kv = hybrid_kv_need(self.hybrid_kv_bytes()[cur.from..].iter().sum(), kv_copies_held_by(&*cur.step));
        let beside = cur.room.margin_beside(cur.from) + kv;
        let from = hybrid_from(
            &hybrid_less(&layer, &self.hybrid_resident().0),
            cur.from,
            ((free as u64) << 20).saturating_sub(beside),
        )
        .max(1);
        if std::env::var_os("OXINFER_GPU_PLAN_DEBUG").is_some() {
            eprintln!(
                "[hybrid look: {free} MB free, {} MB of it for the device layers' KV copies to come: layers from {from}]",
                kv >> 20
            );
        }
        if !hybrid_better(cur.from, from, nl) {
            return Relook::Keep;
        }
        // (Plans that find no room: fewer of the layers, as long as clearly more than now.)
        let resident = || self.hybrid_resident();
        let fit = HybridFit {
            be,
            upto: cur.from,
            beside,
            resident: &resident,
            release: &|upto| self.hybrid_release(upto),
            head: false,
        };
        let built = hybrid_build(&layer, from, hybrid_last(nl, Some(cur.from)), Some(fit), |from| {
            match self.hybrid_plans(be, from, cur.room.card) {
                (Some((s, Some(p), f)), _) => Build::Plans((s, p, f)),
                (_, Some(short)) => Build::Short(short),
                _ => Build::Never,
            }
        });
        match built {
            Split::Built((from, (s, p, f))) => {
                self.hybrid_release(from);
                eprintln!(
                    "[device: room for more of the model: layers {from}..{nl} on the device, 0..{from} on the host (were {}..{nl})]",
                    cur.from
                );
                let old = cur.from as u64;
                self.gpu_plans.forget(|k| k >> 58 == 1 && (k >> 16) & 0xffff == old);
                Relook::Built(Hybrid {
                    from,
                    step: std::sync::Arc::from(s),
                    prefill: Some(std::sync::Arc::from(p)),
                    front: f.map(|(p, n)| (std::sync::Arc::from(p), n)),
                    room: cur.room.clone(),
                })
            }
            _ => {
                self.hybrid_release(cur.from);
                crate::gpu::decode::release_uploads();
                Relook::NoRoom
            }
        }
    }

    /// [`Self::hybrid`]'s decision. The device's bytes of each layer (attention, every expert)
    /// and of the head are counted against the card: a model that fits an empty card keeps its
    /// whole plans (a card that other sessions or processes hold for now has them wait or
    /// decode on the host, as before). One that does not gets the last layers that fit the
    /// card's free memory less what the plans take ([`crate::gpu::decode::hybrid_split`]) and the
    /// keys and values of [`crate::gpu::decode::HYBRID_KV_TOKENS`] positions; fewer when a plan
    /// still finds no room, by what its allocation lacked ([`crate::gpu::decode::hybrid_build`]),
    /// or it waits on the host for room for a useful split. `OXINFER_GPU_SPLIT=N`: N layers on
    /// the device (0: no hybrid plans, the host's passes as before them).
    fn build_hybrid(&self, be: &'static dyn crate::gpu::Backend) -> crate::gpu::decode::Split<Hybrid> {
        use crate::gpu::decode::{HybridFit, HybridRoom, Split, hybrid_initial, hybrid_split};
        let nl = self.layers.len();
        let policy = crate::gpu::decode::HybridPolicy::read();
        let forced = policy.forced();
        if forced == Some(0)
            || nl < 2
            || self.exp.is_some()
            || self.stream.is_some()
            || self.lamq_head.is_some()
            || !matches!(self.part, Part::Whole)
            || be.prefers_mapped_weights()
            // (Recurrent layers other than Gated DeltaNet's: no hybrid plans.)
            || self.layers.iter().any(|l| !matches!(l.mixer, Mixer::Attn(_) | Mixer::Gdn(_)))
        {
            return Split::Whole;
        }
        let Some((free, total)) = be.device_memory() else {
            return Split::Whole;
        };
        let layer = self.hybrid_layer_bytes();
        let head = self.lm_head.bytes() as u64;
        let whole = layer.iter().sum::<u64>() + head;
        let rows = self.hybrid_kv_rows();
        // (What the device holds before the room's probes, as `free` was read.)
        let resident0 = self.hybrid_resident();
        let total = policy.capacity(free, total, &resident0, false);
        let (from, room) = match forced {
            Some(n) => (nl.saturating_sub(n), HybridRoom::measure(None, None, &rows)),
            None => match hybrid_split(
                free,
                total,
                &layer,
                head,
                &rows,
                &resident0,
                || self.hybrid_room(be),
                || self.hybrid_whole_plans(be),
            ) {
                Some(s) => s,
                None => return Split::Whole,
            },
        };
        // A measured native split can sometimes be replaced by a whole
        // model with just a subset of its BF16 matrices compressed.
        #[cfg(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32"))))]
        if forced.is_none()
            && from > 0
            && room.prompt_own != 0
            && self.layers.iter().all(|l| matches!(l.ffn, Ffn::Dense(_)))
            && crate::cuda::dfloat11::fits_whole(be, &room, &layer, &self.lm_head, (0..nl).flat_map(|i| self.hybrid_lins(i)), || {
                self.gpu_graph(None)
            })
        {
            return Split::Whole;
        }
        // (The host layers' card plan and its slots, counted beside the plans; a split forced
        // by `OXINFER_GPU_SPLIT` counts nothing, and builds one.)
        let (from, room) = match forced {
            Some(_) => (
                from,
                HybridRoom {
                    card: crate::gpu::decode::card_on(),
                    ..room
                },
            ),
            None => crate::gpu::decode::hybrid_with_card((from, room), free, &layer, head, &resident0, self.hybrid_slot()),
        };
        let counted = room.with_layers(&layer);
        let resident = || self.hybrid_resident();
        let fit = HybridFit {
            be,
            upto: nl,
            beside: room.margin + head,
            resident: &resident,
            release: &|upto| self.hybrid_release(upto),
            head: true,
        };
        // (The host layers' weights the room's probes sent up, freed before the build looks at
        // the free memory again: a split counting the card plan has host layers where the
        // whole model's plans, measured, had sent up every layer's.)
        self.hybrid_release(from);
        let built = hybrid_initial(&counted, from, Some(fit), policy, |from| self.hybrid_plans(be, from, room.card));
        let gb = |b: u64| b as f64 / (1u64 << 30) as f64;
        let why = match forced {
            Some(_) => "OXINFER_GPU_SPLIT".to_string(),
            None => format!("the model's {:.1} GiB do not fit the card ({:.1} GiB)", gb(whole), gb(total)),
        };
        match built {
            Split::Built((from, (s, p, f))) => {
                self.hybrid_release(from);
                eprintln!("[device: {why}: layers {from}..{nl} on the device, 0..{from} on the host]");
                Split::Built(Hybrid {
                    from,
                    step: std::sync::Arc::from(s),
                    prefill: p.map(std::sync::Arc::from),
                    front: f.map(|(p, n)| (std::sync::Arc::from(p), n)),
                    room,
                })
            }
            Split::NoRoom => {
                self.hybrid_release(nl);
                eprintln!("[device: {why}, and has no room for a split now: the host runs it until there is]");
                Split::NoRoom
            }
            Split::Whole => Split::Whole,
        }
    }

    /// The GPU prefill plan (see `Backend::decode_plan_prefill`), compiled on first use; None
    /// when unavailable.
    pub(crate) fn gpu_prefill_plan(&self) -> Option<std::sync::Arc<dyn crate::gpu::decode::DecodePlan>> {
        self.gpu_prefill_plan_cap(&[])
    }

    /// [`Self::gpu_prefill_plan`] copying out the residual after each of `cap` (layer indices,
    /// sorted): the features a speculative draft reads ([`crate::dspark::Target::forward_feats`]).
    fn gpu_prefill_plan_cap(&self, cap: &[usize]) -> Option<std::sync::Arc<dyn crate::gpu::decode::DecodePlan>> {
        crate::gpu::active()?;
        if !self.gpu_decode_on() || self.hybrid_whole_off() {
            return None;
        }
        let tokens = prefill_plan_tokens();
        self.gpu_plans.get(prefill_plan_key(cap), || {
            let be = crate::gpu::active()?;
            let t0 = crate::clock::Instant::now();
            let plan = self
                .gpu_graph_mode(None, Some(cap), true, 0)
                .and_then(|g| be.decode_plan_prefill(&g, tokens));
            if std::env::var_os("OXINFER_GPU_PLAN_DEBUG").is_some() {
                eprintln!(
                    "[gpu prefill plan: {} in {:.2}s]",
                    if plan.is_some() { "built" } else { "none" },
                    t0.elapsed().as_secs_f64()
                );
            }
            plan
        })
    }

    /// A prefill pass of `tokens` on the GPU prefill plan ([`Self::gpu_prefill_plan`]; chunks of
    /// the plan's size, the activations on the device for the whole pass): the final-normed
    /// hidden states, as the host path gives them (up to rounding: half-precision GEMM inputs as
    /// the host path's GPU GEMMs, attention and norms on the device). None (nothing changed) when
    /// unavailable; a failure past the first chunk finishes the pass on the host path.
    ///
    /// With `cap` (layer indices, sorted), `captured` receives the residual after each of them,
    /// `[t, cap.len(), hidden]`.
    fn gpu_prefill(
        &self,
        sess: &mut QwenSession,
        tokens: &[u32],
        mm: &[(usize, &[f32])],
        cap: &[usize],
        captured: &mut Vec<f32>,
    ) -> Option<Vec<f32>> {
        let t = tokens.len();
        // (A streamed model: where the device reads the host's pages in place, the plan enters
        // its streamed units, `crate::stream::device_prompts`.)
        if sess.iv.active()
            || !sess.capture.is_empty()
            || (self.stream.is_some() && !crate::stream::device_prompts())
            || sess.positions.is_some()
        {
            return None;
        }
        // A model too large for the card: the host's layers over the whole prompt, then the
        // device's from their residual stream ([`Hybrid`]).
        let hy = (cap.is_empty() && Self::hybrid_session(sess)).then(|| self.hybrid()).flatten();
        let front = hy.as_ref().and_then(|h| h.front.clone());
        let (plan, from) = match hy {
            Some(hy) => (hy.prefill.clone()?, hy.from),
            None => (self.gpu_prefill_plan_cap(cap)?, 0),
        };
        let start = sess.pos;
        let nc = cap.len();
        let n = plan.tokens();
        let h = self.cfg.hidden_size;
        let t0 = crate::clock::Instant::now();
        let x = if from > 0 {
            // (A long prompt: the host layers on the device too, their weights sent to it.)
            match front.filter(|f| t >= crate::gpu::decode::card_min(f.1)) {
                Some((f, _)) => self.card_front(&*f, sess, tokens, mm, from),
                None => self.host_front(sess, tokens, mm, from),
            }
        } else {
            if let Some(s) = &self.stream {
                // All rows at once, rather than a page fault per lookup (as the host's pass).
                let rows: Vec<(usize, usize)> = tokens.iter().flat_map(|&tk| self.embed.row_spans(tk as usize, h)).collect();
                s.need_ranges(&rows);
            }
            let mut x = crate::kernels::zeros(t * h);
            for_chunks(&mut x, h, t > 1, |ti, row| self.embed.row(tokens[ti] as usize, row));
            for &(i, emb) in mm {
                x[i * h..(i + 1) * h].copy_from_slice(emb);
            }
            x
        };
        let half = self.inv_freq.len();
        let mut hidden = crate::kernels::zeros(t * h);
        // The prompt's keys and values come down chunk by chunk: room for all of them at once.
        // (and for the chunks `generate::prefill` feeds after this one).
        let ahead = crate::generate::prompt_ahead();
        for c in sess.kv.iter_mut().flatten() {
            c.reserve(t + ahead);
        }
        captured.clear();
        captured.resize(t * nc * h, 0.0);
        let mut c = 0;
        // (Whether the chunk is being run a second time.)
        let mut again = false;
        // Where a pass can fail part of the way (Metal: a command buffer in error), the
        // recurrent states from before each chunk, which the device updates in place: a
        // copy a chunk (19 MB for Qwen3.5-0.8B, 149 MB for Qwen3.8-27B, in parallel: under
        // 1% of the chunk's own time), so that a prompt pass in a conversation the session
        // holds, which has no checkpoint of its first position, runs again too.
        let fallible = cfg!(all(
            feature = "gpu",
            any(target_os = "macos", target_os = "ios"),
            target_arch = "aarch64"
        )) && crate::gpu::decode::states_aside();
        let mut before: Vec<Vec<f32>> = Vec::new();
        while c < t {
            let m = n.min(t - c);
            if fallible && !again && sess.exp.is_none() {
                let src: Vec<&[f32]> = sess.gdn.iter().flatten().flat_map(|g| [&g.s[..], &g.conv[..]]).collect();
                before.resize_with(src.len(), Vec::new);
                for (d, s) in before.iter_mut().zip(&src) {
                    d.resize(s.len(), 0.0);
                }
                let jobs: Vec<(usize, usize, usize)> = src
                    .iter()
                    .zip(before.iter_mut())
                    .map(|(s, d)| (s.as_ptr() as usize, d.as_mut_ptr() as usize, s.len()))
                    .collect();
                crate::pool::run(jobs.len(), &|i| {
                    let (s, d, n) = jobs[i];
                    // SAFETY: each job copies one state into its own buffer of that length.
                    unsafe { std::ptr::copy_nonoverlapping(s as *const f32, d as *mut f32, n) };
                });
            }
            let (cos, sin) = self.rope_cs(&sess.spans, sess.pos, m);
            let mut cs = Vec::with_capacity(2 * m * half);
            for j in 0..m {
                cs.extend_from_slice(&cos[j * half..(j + 1) * half]);
                cs.extend_from_slice(&sin[j * half..(j + 1) * half]);
            }
            let ok = {
                let _timer = prof::start(Cat::Matmul);
                let mut kv: Vec<&mut LayerCache> = sess.kv[from..].iter_mut().flatten().collect();
                let mut states: Vec<&mut [f32]> = sess.gdn[from..]
                    .iter_mut()
                    .flatten()
                    .flat_map(|g| [&mut g.s[..], &mut g.conv[..]])
                    .collect();
                plan.step(
                    &mut sess.gpu,
                    crate::gpu::decode::Step {
                        pos: sess.pos,
                        t: m,
                        rope_cs: &cs,
                        x: &x[c * h..(c + m) * h],
                        x2: &[],
                        kv: &mut kv,
                        states: &mut states,
                        hidden: &mut hidden[c * h..(c + m) * h],
                        logits: None,
                        params: None,
                        capture: (nc > 0).then(|| &mut captured[c * nc * h..(c + m) * nc * h]),
                        scratch: false,
                        // Past the first chunk the states are the chunk before's, untouched
                        // (CUDA then skips their upload, 2.5 ms for Qwen3.5-0.8B's 19 MB).
                        states_kept: c > 0,
                    },
                )
            };
            if !ok {
                if std::env::var_os("OXINFER_GPU_PLAN_DEBUG").is_some() {
                    eprintln!("[gpu prefill step failed at {}]", sess.pos);
                }
                // A chunk the device failed part of the way, with the states put back (a
                // checkpoint of the position, or the start of the conversation; else the
                // request ends): again on the device, once, which is the chunk that did not
                // fail, bit for bit. The host's pass of it rounds otherwise, and a reply
                // read from the two would show that the device had failed
                // (`tests/metal_families.rs`); failing a second time, the request ends.
                let back = if before.is_empty() {
                    sess.gpu_pass_failed()
                } else {
                    let failed = sess.gpu.take_failed();
                    if failed {
                        for (d, s) in sess
                            .gdn
                            .iter_mut()
                            .flatten()
                            .flat_map(|g| [&mut g.s[..], &mut g.conv[..]])
                            .zip(&before)
                        {
                            d.copy_from_slice(s);
                        }
                        sess.gpu_rec = None;
                    }
                    failed
                };
                if back {
                    if !again {
                        again = true;
                        continue;
                    }
                    crate::gpu::pass_lost("a prompt pass failed a second time when run again (the session is as before it)");
                }
                break;
            }
            again = false;
            sess.pos += m;
            c += m;
        }
        sess.rec_span = None;
        // Every chunk on the device: its states are the session's (CUDA keeps them there for
        // the next step instead of copying them up again).
        sess.gpu_states_kept = c == t;
        if from > 0 && std::env::var_os("OXINFER_GPU_PLAN_DEBUG").is_some() {
            eprintln!(
                "[hybrid prompt of {t} tokens: host layers 0..{from} and device {:.0} ms]",
                t0.elapsed().as_secs_f64() * 1e3
            );
        }
        // (A hybrid pass the device did not finish: its layers on the host for the rest, from
        // the host layers' output.)
        if from > 0 && c < t {
            debug_assert_eq!(sess.pos, start + c);
            let hs = self.host_back(sess, &tokens[c..], x[c * h..].to_vec(), from);
            hidden.truncate(c * h);
            hidden.extend_from_slice(&hs);
            return Some(hidden);
        }
        if c == 0 {
            return None;
        }
        if c < t {
            // The rest on the host path.
            let rest: Vec<(usize, &[f32])> = mm.iter().filter(|m| m.0 >= c).map(|&(i, e)| (i - c, e)).collect();
            sess.capture = cap.to_vec();
            sess.captured.clear();
            let hs = self.forward_impl(sess, &tokens[c..], &rest, false, false);
            sess.capture.clear();
            for (ci, &l) in cap.iter().enumerate() {
                let rows = &sess.captured.iter().find(|r| r.0 == l).expect("captured layer").1;
                for (j, row) in rows.chunks(h).enumerate() {
                    captured[((c + j) * nc + ci) * h..((c + j) * nc + ci + 1) * h].copy_from_slice(row);
                }
            }
            sess.captured.clear();
            hidden.truncate(c * h);
            hidden.extend_from_slice(&hs);
        }
        Some(hidden)
    }

    /// The prefill chunk to use instead of `chunk`: passes on the GPU prefill plan take chunks of
    /// the plan's size when given GPU-sized ones (1024 and up; each MoE layer's grouped GEMMs get
    /// more tokens per expert).
    pub fn prefill_chunk(&self, chunk: usize) -> usize {
        let plan = self.stream.is_none()
            && chunk >= 1024
            && self.gpu_decode_on()
            && crate::gpu::active().is_some()
            && prefill_gpu(PREFILL_GPU_MIN, "plan");
        if plan { chunk.max(prefill_plan_tokens()) } else { chunk }
    }

    /// The multi-token plan of a hybrid model's device layers (from `from`), `tokens` rows
    /// ([`Hybrid`]; `fast` as for [`Self::gpu_multi_plan`]), compiled on first use.
    fn hybrid_multi_plan(&self, from: usize, tokens: usize, fast: bool) -> Option<std::sync::Arc<dyn crate::gpu::decode::DecodePlan>> {
        let fast = fast && tokens > 1;
        let key = (1u64 << 58) | ((fast as u64) << 57) | ((from as u64) << 16) | tokens as u64;
        self.gpu_plans.get(key, || {
            let be = crate::gpu::active()?;
            let g = self.gpu_graph_mode(None, Some(&[]), false, from)?;
            if fast {
                be.decode_plan_multi_fast(&g, tokens)
            } else {
                be.decode_plan_multi(&g, tokens)
            }
        })
    }

    fn gpu_multi_plan(&self, layers: &[usize], tokens: usize, fast: bool) -> Option<std::sync::Arc<dyn crate::gpu::decode::DecodePlan>> {
        crate::gpu::active()?;
        if !self.gpu_decode_on() || self.hybrid_whole_off() {
            return None;
        }
        let fast = fast && tokens > 1;
        let key = layers.iter().fold((1u64 << 63) | ((fast as u64) << 62) | tokens as u64, |k, &l| {
            k.wrapping_mul(0x100000001b3).wrapping_add(l as u64 + 1)
        });
        self.gpu_plans.get(key, || {
            let be = crate::gpu::active()?;
            let t0 = crate::clock::Instant::now();
            let plan = self.gpu_graph_with(None, Some(layers)).and_then(|g| {
                if tokens > MULTI_TOKENS {
                    be.decode_plan_rows(&g, tokens)
                } else if fast {
                    be.decode_plan_multi_fast(&g, tokens)
                } else {
                    be.decode_plan_multi(&g, tokens)
                }
            });
            if std::env::var_os("OXINFER_GPU_PLAN_DEBUG").is_some() {
                eprintln!(
                    "[gpu multi-token plan ({tokens} tokens{}, {} captures): {:.1} ms]",
                    if fast { ", fast" } else { "" },
                    layers.len(),
                    t0.elapsed().as_secs_f64() * 1e3
                );
            }
            if plan.is_none() {
                eprintln!("[no multi-token GPU plan for this model: speculative verification runs on the CPU]");
            }
            plan
        })
    }

    /// Runs `tokens` (at most [`MULTI_TOKENS`]) through a multi-token GPU plan, as one-token GPU
    /// steps would one after the other: the logits of every token and, in `feats`, the residual
    /// stream entering each of `layers` (as [`crate::dspark::Target::forward_feats`]). None
    /// (nothing changed) when GPU decoding is off or the model cannot.
    fn gpu_verify(&self, sess: &mut QwenSession, tokens: &[u32], layers: &[usize], feats: &mut Vec<f32>, fast: bool) -> Option<Vec<f32>> {
        self.gpu_pass(sess, tokens, layers, feats, fast).map(|r| r.1)
    }

    /// The final-normed hidden states (`[t, hidden]`) and the logits of `tokens` from a GPU pass
    /// (at most [`MULTI_TOKENS`] tokens; a speculative verification, as plain GPU decoding would
    /// compute them one token after the other), recording what a rewind inside the pass needs
    /// ([`QwenSession::rewind`]). None (nothing changed) when GPU decoding is off or the model
    /// cannot.
    /// With `fast`, the pass may use batched kernels whose rounding differs from one-token steps
    /// ([`crate::qwen_mtp::MtpOptions::fast_verify`]).
    pub fn gpu_verify_hidden(&self, sess: &mut QwenSession, tokens: &[u32], fast: bool) -> Option<(Vec<f32>, Vec<f32>)> {
        self.gpu_pass(sess, tokens, &[], &mut Vec::new(), fast)
    }

    fn gpu_pass(
        &self,
        sess: &mut QwenSession,
        tokens: &[u32],
        layers: &[usize],
        feats: &mut Vec<f32>,
        fast: bool,
    ) -> Option<(Vec<f32>, Vec<f32>)> {
        let t = tokens.len();
        if t == 0 || t > MULTI_TOKENS || sess.iv.active() || sess.positions.is_some() || layers.contains(&0) {
            return None;
        }
        if let Some(ex) = &self.exp {
            return if layers.is_empty() {
                self.exp_gpu_pass(ex, sess, tokens, fast)
            } else {
                None
            };
        }
        let mut cap: Vec<usize> = layers.iter().map(|&l| l - 1).collect();
        cap.sort_unstable();
        cap.dedup();
        // The smallest plan holding `t` (a DSpark block of 7 drafts verifies 8 tokens; one token,
        // a round without drafts, runs the single-token kernels as plain decoding does).
        // One token without captures (a speculative round without drafts): the decode plan plain
        // steps run on (a plan of its own took 6% longer a step on an RTX 5080, Qwen3.5-9B q4).
        // A model too large for the card ([`Hybrid`]): the host's layers as a short pass on the
        // CPU's decode kernels (their columns the bits of one-token steps, up to
        // `batch_width`), then the device's rows. Longer passes and captures: the host's.
        // (Recurrent host layers: one token, a round without drafts, alone. Drafts would need
        // the host layers' states taken back to the kept ones, which a pass of its CPU
        // kernels records and the device's replay does not.)
        let hy = self.hybrid();
        let recurrent = || sess.gdn.iter().any(Option::is_some);
        if hy.is_some() && (!cap.is_empty() || !Self::hybrid_session(sess) || t > self.batch_width() || (t > 1 && recurrent())) {
            return None;
        }
        let from = hy.as_ref().map_or(0, |hy| hy.from);
        let plan = match hy {
            Some(hy) if t == 1 => hy.step.clone(),
            Some(hy) => self.hybrid_multi_plan(hy.from, if t <= 8 { 8 } else { MULTI_TOKENS }, fast)?,
            None if t == 1 && cap.is_empty() => self.gpu_plan()?,
            None => self.gpu_multi_plan(
                &cap,
                if t == 1 {
                    1
                } else if t <= 8 {
                    8
                } else {
                    MULTI_TOKENS
                },
                fast,
            )?,
        };
        let start = sess.pos;
        let cfg = &self.cfg;
        let h = cfg.hidden_size;
        let x = if from > 0 {
            self.host_front(sess, tokens, &[], from)
        } else {
            let mut x = crate::kernels::zeros(t * h);
            for (j, &tok) in tokens.iter().enumerate() {
                self.embed.row(tok as usize, &mut x[j * h..(j + 1) * h]);
            }
            x
        };
        let _timer = prof::start(Cat::Matmul);
        let half = self.inv_freq.len();
        let (cos, sin) = self.rope_cs(&sess.spans, sess.pos, t);
        let mut cs = Vec::with_capacity(2 * t * half);
        for j in 0..t {
            cs.extend_from_slice(&cos[j * half..(j + 1) * half]);
            cs.extend_from_slice(&sin[j * half..(j + 1) * half]);
        }
        let mut hidden = crate::kernels::zeros(t * h);
        let mut logits = crate::kernels::zeros(t * cfg.vocab_size);
        let mut captured = crate::kernels::zeros(t * cap.len() * h);
        // The recurrent states before the pass, for a rewind inside it (none for one token),
        // copied in parallel into the last pass's buffers.
        let mut snap = sess
            .gpu_rec
            .take()
            .map(|r| r.states)
            .unwrap_or_else(|| std::mem::take(&mut sess.gpu_snap.0));
        // (A plan that keeps them on the device needs no host copy: an empty snapshot.)
        if plan.snapshots_states() {
            snap.clear();
        } else if t > 1 {
            let src: Vec<&[f32]> = sess.gdn.iter().flatten().flat_map(|g| [&g.s[..], &g.conv[..]]).collect();
            snap.resize_with(src.len(), Vec::new);
            for (d, s) in snap.iter_mut().zip(&src) {
                d.resize(s.len(), 0.0);
            }
            let jobs: Vec<(usize, usize, usize)> = src
                .iter()
                .zip(snap.iter_mut())
                .map(|(s, d)| (s.as_ptr() as usize, d.as_mut_ptr() as usize, s.len()))
                .collect();
            crate::pool::run(jobs.len(), &|i| {
                let (s, d, n) = jobs[i];
                // SAFETY: each job copies one state into its own snapshot buffer.
                unsafe { std::ptr::copy_nonoverlapping(s as *const f32, d as *mut f32, n) };
            });
        }
        let kept = sess.gpu_states_kept;
        // (One token, a round without drafts: the new states beside the old ones where the
        // plan can, as a plain step, `Self::gpu_step_with`.)
        let aside = t == 1 && plan.steps_aside();
        // (Whether the pass is being run a second time.)
        let mut again = false;
        loop {
            let mut kv: Vec<&mut LayerCache> = sess.kv[from..].iter_mut().flatten().collect();
            let mut states: Vec<&mut [f32]> = sess.gdn[from..]
                .iter_mut()
                .flatten()
                .flat_map(|g| [&mut g.s[..], &mut g.conv[..]])
                .collect();
            let step = crate::gpu::decode::Step {
                pos: sess.pos,
                t,
                rope_cs: &cs,
                x: &x,
                x2: &[],
                kv: &mut kv,
                states: &mut states,
                hidden: &mut hidden,
                logits: Some(&mut logits),
                params: None,
                capture: (!cap.is_empty()).then_some(&mut captured[..]),
                scratch: false,
                states_kept: kept && !again,
            };
            let ok = if aside {
                plan.step_with_spare(&mut sess.gpu, step, &mut sess.states_spare)
            } else {
                plan.step(&mut sess.gpu, step)
            };
            drop(states);
            drop(kv);
            sess.gpu_states_kept = ok;
            if ok {
                if aside {
                    for (i, g) in sess.gdn[from..].iter_mut().flatten().enumerate() {
                        sess.states_spare.swap(2 * i, &mut g.s);
                        sess.states_spare.swap(2 * i + 1, &mut g.conv);
                    }
                }
                break;
            }
            if std::env::var_os("OXINFER_METAL_TRACE").is_some() {
                eprintln!("[multi-token GPU step failed: {t} tokens at {}]", sess.pos);
            }
            // The device had started: the states from before the pass, when it copied them.
            let dst: Vec<&mut [f32]> = sess
                .gdn
                .iter_mut()
                .flatten()
                .flat_map(|g| [&mut g.s[..], &mut g.conv[..]])
                .collect();
            let back = if t > 1 && !snap.is_empty() && snap.len() == dst.len() && snap.iter().zip(&dst).all(|(a, b)| a.len() == b.len()) {
                let failed = sess.gpu.take_failed();
                if failed {
                    for (d, s) in dst.into_iter().zip(&snap) {
                        d.copy_from_slice(s);
                    }
                }
                failed
            } else {
                drop(dst);
                sess.gpu_pass_failed()
            };
            // With the session as before the pass: again on the device, once, which is the
            // pass that did not fail, bit for bit; failing a second time the request ends
            // (what the caller would run in its place rounds otherwise).
            if back && !again {
                again = true;
                continue;
            }
            if back {
                crate::gpu::pass_lost("a verification pass failed a second time when run again (the session is as before it)");
            }
            // (A hybrid pass: the device's layers on the host, from the host layers' output.)
            if from > 0 {
                debug_assert_eq!(sess.pos, start);
                let hs = self.host_back(sess, tokens, x, from);
                let l = self.logits(&hs, t);
                feats.clear();
                return Some((hs, l));
            }
            return None;
        }
        sess.rec_span = None;
        if t > 1 {
            sess.gpu_rec = Some(Box::new(GpuRec {
                plan,
                start: sess.pos,
                len: t,
                states: snap,
            }));
        } else {
            // (A round of one token between two passes: the buffers stay for the next.)
            sess.gpu_rec = None;
            sess.gpu_snap = SnapSpare(snap);
        }
        sess.pos += t;
        let (nf, nc) = (layers.len(), cap.len());
        feats.clear();
        feats.resize(t * nf * h, 0.0);
        for j in 0..t {
            for (fi, &l) in layers.iter().enumerate() {
                let ci = cap.binary_search(&(l - 1)).unwrap();
                feats[(j * nf + fi) * h..(j * nf + fi + 1) * h].copy_from_slice(&captured[(j * nc + ci) * h..(j * nc + ci + 1) * h]);
            }
        }
        Some((hidden, logits))
    }

    /// RoPE tables for positions `start..start + t`: plain positions, or M-RoPE positions when
    /// the sequence has vision spans (identical to plain positions for text-only sequences).
    pub(crate) fn rope_cs(&self, spans: &[VisionSpan], start: usize, t: usize) -> (Vec<f32>, Vec<f32>) {
        let axis = match &self.mrope_axis {
            Some(a) if !spans.is_empty() => a,
            _ => {
                let positions: Vec<usize> = (start..start + t).collect();
                return rope_tables(&positions, &self.inv_freq);
            }
        };
        let half = self.inv_freq.len();
        let mut cos = crate::kernels::zeros(t * half);
        let mut sin = crate::kernels::zeros(t * half);
        let positions = if self.cfg.mrope_canvas {
            crate::minicpmo::positions(spans, start, t)
        } else {
            mrope_positions(spans, start, t)
        };
        for (i, p) in positions.iter().enumerate() {
            for (j, (&f, &ax)) in self.inv_freq.iter().zip(axis).enumerate() {
                let a = p[ax as usize] as f32 * f;
                cos[i * half + j] = a.cos();
                sin[i * half + j] = a.sin();
            }
        }
        (cos, sin)
    }

    /// RoPE tables for explicit `[time, height, width]` positions (the time axis alone without
    /// M-RoPE).
    pub(crate) fn rope_cs_at(&self, pos: &[[usize; 3]]) -> (Vec<f32>, Vec<f32>) {
        let Some(axis) = &self.mrope_axis else {
            let positions: Vec<usize> = pos.iter().map(|p| p[0]).collect();
            return rope_tables(&positions, &self.inv_freq);
        };
        let half = self.inv_freq.len();
        let mut cos = vec![0f32; pos.len() * half];
        let mut sin = vec![0f32; pos.len() * half];
        for (i, p) in pos.iter().enumerate() {
            for (j, (&f, &ax)) in self.inv_freq.iter().zip(axis).enumerate() {
                let a = p[ax as usize] as f32 * f;
                cos[i * half + j] = a.cos();
                sin[i * half + j] = a.sin();
            }
        }
        (cos, sin)
    }

    pub fn logits(&self, hidden: &[f32], t: usize) -> Vec<f32> {
        if self.is_front() {
            return self.split_logits(hidden, t);
        }
        let _unit = crate::stream::enter(&self.stream, self.layers.len());
        self.logits_from_unit(hidden, t)
    }

    /// The caller holds the head unit, which also contains Qwen4's final mixer.
    fn logits_from_unit(&self, hidden: &[f32], t: usize) -> Vec<f32> {
        let _timer = prof::start(Cat::Head);
        let _planes = self
            .act_planes
            .map(|p| crate::quant::act_planes_scope(crate::quant::ActPlanes::all(p.1)));
        let mut logits = crate::kernels::zeros_from(t * self.cfg.vocab_size, 1 << 16);
        match &self.lamq_head {
            Some(hd) => hd.logits(hidden, t, &mut logits),
            None => linear(&self.lm_head, self.cfg.vocab_size, self.cfg.hidden_size, hidden, t, &mut logits),
        }
        if let Some((_, _, inv)) = self.cfg.granite_scales() {
            logits.iter_mut().for_each(|v| *v *= inv);
        }
        self.suppress(&mut logits);
        logits
    }

    /// Takes the config's suppressed tokens out of rows of logits.
    pub(crate) fn suppress(&self, logits: &mut [f32]) {
        for row in logits.chunks_mut(self.cfg.vocab_size) {
            for &t in &self.cfg.suppress_tokens {
                row[t as usize] = f32::NEG_INFINITY;
            }
        }
    }

    /// [`Self::logits`] of a few rows (1 to 4) on the accelerator's matrix-vector kernels when
    /// one is active and the weights do not stream (a draft's head: the drafts may differ from
    /// the CPU's in the last bits, the verification keeps the output exact).
    pub fn logits_device(&self, hidden: &[f32], t: usize) -> Vec<f32> {
        if self.is_front() {
            return self.split_logits(hidden, t);
        }
        if self.stream.is_none() && t <= 4 && self.cfg.granite_scales().is_none() && self.lamq_head.is_none() {
            let _timer = prof::start(Cat::Head);
            let (v, h) = (self.cfg.vocab_size, self.cfg.hidden_size);
            let mut logits = crate::kernels::zeros(t * v);
            if crate::model::linear_rows_device(&mut [(&self.lm_head, None, v, &mut logits[..])], h, hidden, t) {
                self.suppress(&mut logits);
                return logits;
            }
        }
        self.logits(hidden, t)
    }

    /// The logits of a decode step of `sess` whose final hidden state is `hidden`: `logits`,
    /// the step's own, or for a prompt's last token ([`crate::batch::prompt_head`]) those of
    /// the head a prompt's pass ends with ([`Self::logits_device`]).
    pub(crate) fn prompt_head(&self, sess: &QwenSession, hidden: &[f32], logits: Vec<f32>) -> Vec<f32> {
        if crate::batch::prompt_head(sess) {
            self.logits_device(hidden, 1)
        } else {
            logits
        }
    }

    pub fn forward(&self, sess: &mut QwenSession, tokens: &[u32]) -> Vec<f32> {
        if self.is_front() {
            return self
                .split_pass(sess, tokens, &[], crate::split::Entry::Forward, true, crate::split::Rows::None)
                .logits;
        }
        let t = tokens.len();
        let t0 = crate::clock::Instant::now();
        let measure = t == 1 && self.choosing_device() && self.stream_choice.measuring();
        if t == 1 {
            // OXINFER_GPU_DECODE_CHECK=1: compare every GPU step with the CPU path.
            let before = crate::gpu::decode::check().then(|| sess.clone());
            if let Some((hidden, Some(l))) = self.gpu_step(sess, tokens[0], true) {
                if let Some(mut s2) = before {
                    let hs = self.forward_impl(&mut s2, tokens, &[], false, false);
                    crate::gpu::decode::report(s2.pos - 1, &self.logits(&hs, 1), &l);
                }
                if measure {
                    self.stream_choice.record(true, t0.elapsed().as_secs_f64());
                }
                return self.prompt_head(sess, &hidden, l);
            }
        }
        let (hs, head) = self.forward_pass(sess, tokens, &[], false, true);
        let last = &hs[(t - 1) * self.cfg.hidden_size..];
        let l = if head.is_some() {
            self.logits_from_unit(last, 1)
        } else if t == 1 && crate::batch::prompt_head(sess) {
            self.logits_device(last, 1)
        } else {
            self.logits(last, 1)
        };
        if measure {
            self.stream_choice.record(false, t0.elapsed().as_secs_f64());
        }
        l
    }

    /// Streamed with on-demand experts and GPU decoding left to decide: plain decode steps are
    /// measured on both and the faster kept ([`crate::gpu::decode::DeviceChoice`]).
    fn choosing_device(&self) -> bool {
        self.stream.is_some() && crate::gpu::stream_decode_forced().is_none() && self.layers.iter().any(|l| matches!(l.ffn, Ffn::Moe(_)))
    }

    /// Final-normed hidden states `[t, hidden]` for `tokens` appended at `sess.pos`.
    pub fn forward_hidden_mm(&self, sess: &mut QwenSession, tokens: &[u32], mm: &[(usize, &[f32])]) -> Vec<f32> {
        if self.is_front() {
            return self
                .split_pass(sess, tokens, mm, crate::split::Entry::Hidden, false, crate::split::Rows::All)
                .rows;
        }
        self.forward_impl(sess, tokens, mm, false, true)
    }

    /// `forward_hidden_mm` without overrides that also records what `sess.rewind` needs to go
    /// back to any position inside `tokens` (speculative verification): one copy of the Gated
    /// DeltaNet states, and a replay of the kept tokens' delta rule on rewind.
    pub fn forward_hidden_rec(&self, sess: &mut QwenSession, tokens: &[u32]) -> Vec<f32> {
        // (Nothing rewinds inside a pass of a split model: speculative decoding is off there.)
        if self.is_front() {
            return self.forward_hidden_mm(sess, tokens, &[]);
        }
        self.forward_impl(sess, tokens, &[], true, true)
    }

    pub(crate) fn forward_impl(&self, sess: &mut QwenSession, tokens: &[u32], mm: &[(usize, &[f32])], record: bool, gpu: bool) -> Vec<f32> {
        self.forward_pass(sess, tokens, mm, record, gpu).0
    }

    /// The CPU Qwen4 pass ends with its final mixer in the streamed
    /// head unit. Hold that unit through an immediately following projection.
    fn forward_pass(
        &self,
        sess: &mut QwenSession,
        tokens: &[u32],
        mm: &[(usize, &[f32])],
        record: bool,
        gpu: bool,
    ) -> (Vec<f32>, Option<crate::stream::UnitGuard<'_>>) {
        let t = tokens.len();
        assert!(t > 0);
        // The host layers of a hybrid pass ([`Self::host_front`]): those before `upto` alone.
        let upto = HOST_UPTO.with(|u| u.take()).unwrap_or(self.layers.len());
        // The device layers of a hybrid pass the device failed ([`Self::host_back`]).
        let back = HOST_BACK.with(|b| b.borrow_mut().take());
        let gpu = gpu && upto == self.layers.len() && back.is_none();
        let from = back.as_ref().map_or(0, |b| b.0);
        let _planes = self.act_planes.map(|p| crate::quant::act_planes_scope(p.0));
        let _gemm = crate::kernels::prompt_gemm_scope(self.prompt_gemm);
        // (The pass's snapshot buffers stay for the next one.)
        if let Some(r) = sess.gpu_rec.take() {
            sess.gpu_snap = SnapSpare(r.states);
        }
        // Qwen4-Exp: a pass of a few tokens (a short message after a short reply, the end of a
        // prompt after a cut) runs on the prefill plan as a longer one does, not on the host
        // (13 ms a token for Qwen4-35B-A3B).
        let exp_plan = prefill_gpu(t, "plan") || (t > 1 && crate::model::small_prompt_gpu() && prefill_gpu(PREFILL_GPU_MIN, "plan"));
        if t > 1 && gpu {
            let t0 = crate::clock::Instant::now();
            // (Once: each pass took 20-50 ms on Qwen4-35B-A3B for the experts' cache keys.)
            let built = self.gpu_plans.has(0) && self.gpu_plans.has(prefill_plan_key(&[]));
            if self.exp.is_some() && !record && !built && exp_plan {
                // Qwen4-Exp: the prefill plan builds while the decode plan makes the expert
                // weights resident (most of a first pass's setup).
                // The routed experts go up while both build their graphs (Qwen4-35B-A3B on an
                // RTX PRO 6000: 0.2-0.26 s of graphs, then 19.2 GB of experts in 0.72-0.86 s).
                std::thread::scope(|s| {
                    if self.stream.is_none()
                        && let Some(be) = crate::gpu::active()
                    {
                        s.spawn(move || {
                            let refs: Vec<Vec<crate::gpu::WeightRef>> = self
                                .layers
                                .iter()
                                .map(|l| l.ffn.expert_lins().into_iter().flatten().map(|w| w.as_ref()).collect())
                                .collect();
                            let groups: Vec<&[crate::gpu::WeightRef]> = refs.iter().map(|v| &v[..]).collect();
                            be.preload(&groups);
                        });
                    }
                    let pf = s.spawn(|| self.gpu_prefill_plan().is_some());
                    let _ = self.gpu_plan();
                    let _ = pf.join();
                });
            }
            let _ = self.gpu_plan();
            if std::env::var_os("OXINFER_GPU_PLAN_DEBUG").is_some() {
                eprintln!("[gpu plan ready in {:.2}s]", t0.elapsed().as_secs_f64());
            }
        }
        if t == 1
            && gpu
            && mm.is_empty()
            && !record
            && sess.capture.is_empty()
            && let Some((hs, _)) = self.gpu_step(sess, tokens[0], false)
        {
            return (hs, None);
        }
        if let Some(ex) = &self.exp {
            if gpu
                && !record
                && exp_plan
                && let Some(hs) = self.exp_gpu_prefill(ex, sess, tokens, mm)
            {
                return (hs, None);
            }
            let (hs, head) = self.exp_forward(ex, sess, tokens, mm, record);
            return (hs, self.stream.as_ref().map(|_| head));
        }
        if gpu
            && !record
            && prefill_gpu(t, "plan")
            && let Some(hs) = self.gpu_prefill(sess, tokens, mm, &[], &mut Vec::new())
        {
            return (hs, None);
        }
        // A hybrid model's passes that its plans did not take are the host's alone: a product
        // sent to the device would copy a host layer's weights into the room its layers need.
        let _host = crate::gpu::cpu_scope(upto < self.layers.len() || back.is_some() || self.hybrid_set());
        let cfg = &self.cfg;
        let h = cfg.hidden_size;
        let eps = cfg.rms_norm_eps as f32;
        let start = sess.pos;
        let par = t > 1;

        let timer = prof::start(Cat::Embed);
        if let Some(s) = &self.stream {
            // All rows at once, ahead of the read-ahead, rather than a page fault per lookup.
            let rows: Vec<(usize, usize)> = tokens.iter().flat_map(|&tk| self.embed.row_spans(tk as usize, h)).collect();
            s.need_ranges(&rows);
        }
        // Granite: scaled embeddings, and sublayer outputs scaled as they join the residual.
        let granite = cfg.granite_scales();
        let mut x = match back {
            Some((_, x)) => x,
            None => {
                let mut x = crate::kernels::zeros(t * h);
                for_chunks(&mut x, h, par, |ti, row| {
                    let tok = tokens[ti] as usize;
                    self.embed.row(tok, row);
                });
                if let Some((e, _, _)) = granite {
                    x.iter_mut().for_each(|v| *v *= e);
                }
                for &(i, emb) in mm {
                    x[i * h..(i + 1) * h].copy_from_slice(emb);
                }
                x
            }
        };
        let (cos, sin) = match &sess.positions {
            Some(p) if p.len() >= start + t => self.rope_cs_at(&p[start..start + t]),
            _ => self.rope_cs(&sess.spans, start, t),
        };
        drop(timer);
        let iv = sess.iv.active().then(|| sess.iv.clone());
        if let Some(iv) = &iv {
            iv.point(0, &mut x, h, start);
        }
        // LFM3: the sliding-attention layers rotate with their own frequencies.
        let sliding_cs = cfg
            .lfm3
            .as_ref()
            .map(|lf| crate::lfm3::rope_cs(&lf.sliding.inv_freq(cfg.head_dim), start, t));

        let mut hn = crate::kernels::zeros(t * h);
        let mut y = crate::kernels::zeros(t * h);
        // Each layer's large temporaries are handed to the next one.
        let _scratch = crate::kernels::ScratchScope::open();
        for (l, layer) in self.layers.iter().enumerate().take(upto).skip(from) {
            let _unit = crate::stream::enter(&self.stream, l);
            rmsnorm_f32w_rows(&x, h, &layer.ln_in, eps, &mut hn);
            match &layer.mixer {
                Mixer::Conv(cv) => {
                    sess.gpu_states_kept = false;
                    let st = sess.gdn[l].as_mut().unwrap();
                    // Recording: the state before the pass and its conv inputs, for a rewind.
                    let rec = record.then(|| {
                        let r = &mut sess.rec[l];
                        r.conv0.clear();
                        r.conv0.extend_from_slice(&st.conv);
                        r.conv_dim = h;
                        &mut r.qkv
                    });
                    cv.forward(&mut st.conv, &hn, t, h, &mut y, rec)
                }
                Mixer::Attn(at) if at.window.is_some() && sliding_cs.is_some() => {
                    let (c, s) = sliding_cs.as_ref().unwrap();
                    self.attn_forward(at, sess.kv[l].as_mut().unwrap(), &hn, t, start, c, s, &mut y)
                }
                Mixer::Gdn(gd) => {
                    let rec = if record { Some(&mut sess.rec[l]) } else { None };
                    sess.gpu_states_kept = false;
                    self.gdn_forward(gd, sess.gdn[l].as_mut().unwrap(), rec, &hn, t, &mut y)
                }
                Mixer::Attn(at) => {
                    let sel = sess.attend.as_deref().map(|a| &a.0[..]).filter(|s| s.len() == t);
                    self.attn_forward_sel(at, sess.kv[l].as_mut().unwrap(), &hn, t, start, &cos, &sin, sel, &mut y)
                }
                Mixer::Lightning(lt) => {
                    let rec = if record {
                        Some(sess.rec[l].lightning.get_or_insert_with(Default::default))
                    } else {
                        None
                    };
                    sess.gpu_states_kept = false;
                    lt.forward(&mut sess.gdn[l].as_mut().unwrap().s, rec, &hn, t, h, &mut y)
                }
            }
            if let Some([p, _]) = &layer.post {
                rmsnorm_f32w_rows_inplace(&mut y, h, p, eps);
            }
            // MiniMax-01: the normed input is the residual, both scaled.
            let post = cfg.postnorm_scales(l);
            match post {
                Some([(a, b), _]) => residual_scaled(&mut x, &hn, a, &y, b),
                None if let Some((_, r, _)) = granite => x.iter_mut().zip(&y).for_each(|(x, y)| *x += r * y),
                None => add_inplace(&mut x, &y),
            }
            if let Some(iv) = &iv {
                iv.point(2 * l + 1, &mut x, h, start);
            }
            rmsnorm_f32w_rows(&x, h, &layer.ln_post, eps, &mut hn);
            let need = |ids: &[usize]| {
                if let Some(s) = &self.stream {
                    s.need_parts(l, ids)
                }
            };
            let hook = iv.as_ref().and_then(|s| s.hook(l, start));
            layer.ffn.forward(
                &hn,
                t,
                h,
                &mut y,
                self.stream.as_ref().map(|_| &need as &dyn Fn(&[usize])),
                hook.as_ref(),
            );
            if let Some([_, p]) = &layer.post {
                rmsnorm_f32w_rows_inplace(&mut y, h, p, eps);
            }
            match post {
                Some([_, (a, b)]) => residual_scaled(&mut x, &hn, a, &y, b),
                None if let Some((_, r, _)) = granite => x.iter_mut().zip(&y).for_each(|(x, y)| *x += r * y),
                None => add_inplace(&mut x, &y),
            }
            if let Some(iv) = &iv {
                iv.point(2 * l + 2, &mut x, h, start);
            }
            if sess.capture.contains(&l) {
                sess.captured.push((l, x.clone()));
            }
            for (dl, pos, rows) in sess.deepstack.iter().flat_map(|d| &d.0) {
                let n = rows.len() / h;
                if *dl == l && *pos >= start && pos + n <= start + t {
                    add_inplace(&mut x[(pos - start) * h..(pos - start + n) * h], rows);
                }
            }
            // Streaming a MoE: guess the next layer's experts now, so they are read while its
            // attention runs.
            if let (Some(s), Some(next)) = (&self.stream, self.layers.get(l + 1))
                && let Ffn::Moe(m) = &next.ffn
                && s.options().predict_experts
            {
                s.prefetch_parts(l + 1, &m.predict(&x, t, h, &next.ln_post, eps));
            }
        }
        // (The first layers of a split model end with the residual stream, as do a hybrid
        // model's host layers.)
        if !self.is_front() && upto == self.layers.len() {
            rmsnorm_f32w_rows(&x.clone(), h, &self.final_norm, eps, &mut x);
        }
        sess.rec_span = if record { Some((start, t)) } else { None };
        sess.pos += t;
        (x, None)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn attn_forward(
        &self,
        at: &Attn,
        cache: &mut LayerCache,
        hn: &[f32],
        t: usize,
        start: usize,
        cos: &[f32],
        sin: &[f32],
        y: &mut [f32],
    ) {
        self.attn_forward_sel(at, cache, hn, t, start, cos, sin, None, y)
    }

    /// [`Self::attn_forward`] where token `i` attends only to the cached positions `sel[i]` when
    /// set (Qwen4-Exp sparse attention, see `crate::qwen4exp`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn attn_forward_sel(
        &self,
        at: &Attn,
        cache: &mut LayerCache,
        hn: &[f32],
        t: usize,
        start: usize,
        cos: &[f32],
        sin: &[f32],
        sel: Option<&[Option<Vec<u32>>]>,
        y: &mut [f32],
    ) {
        self.attn_forward_caches(at, &mut [cache], hn, t, start, cos, sin, sel, y)
    }

    /// [`Self::attn_forward_sel`] over `caches`: one cache takes the `t` tokens as one sequence
    /// from `start`; `t` caches (2 or more) take token `i` as the next token of the independent
    /// sequence `caches[i]` (`cos` / `sin` row `i` at that sequence's position; `start` and `sel`
    /// are unused), each attending to its own cache as a one-token pass does.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn attn_forward_caches(
        &self,
        at: &Attn,
        caches: &mut [&mut LayerCache],
        hn: &[f32],
        t: usize,
        start: usize,
        cos: &[f32],
        sin: &[f32],
        sel: Option<&[Option<Vec<u32>>]>,
        y: &mut [f32],
    ) {
        self.attn_forward_impl(at, caches, hn, t, start, cos, sin, sel, false, y)
    }

    /// [`Self::attn_forward`] for a draft's layer (the MTP head's): a long pass (a prompt's)
    /// attends on the GPU when it can, whatever the model (drafts only steer speculation, so
    /// rounding that differs from the CPU's changes no output).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn attn_forward_draft(
        &self,
        at: &Attn,
        cache: &mut LayerCache,
        hn: &[f32],
        t: usize,
        start: usize,
        cos: &[f32],
        sin: &[f32],
        y: &mut [f32],
    ) {
        self.attn_forward_impl(at, &mut [cache], hn, t, start, cos, sin, None, true, y)
    }

    #[allow(clippy::too_many_arguments)]
    fn attn_forward_impl(
        &self,
        at: &Attn,
        caches: &mut [&mut LayerCache],
        hn: &[f32],
        t: usize,
        start: usize,
        cos: &[f32],
        sin: &[f32],
        sel: Option<&[Option<Vec<u32>>]>,
        draft: bool,
        y: &mut [f32],
    ) {
        let each = caches.len() > 1;
        debug_assert!(if each { caches.len() == t } else { caches.len() == 1 });
        let cfg = &self.cfg;
        let h = cfg.hidden_size;
        let (nh, nkv, hd) = (cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim);
        let eps = cfg.rms_norm_eps as f32;
        let half = self.inv_freq.len();
        let gated = cfg.attn_output_gate;
        let rope = if cfg.rope_interleaved { apply_rope_interleaved } else { apply_rope };
        let qw = if gated { 2 * nh * hd } else { nh * hd };
        // Fully written by the matmuls, as `q` and `kn` are by the loops below.
        let mut qg = crate::kernels::scratch_local(t * qw);
        let mut k = crate::kernels::scratch_local(t * nkv * hd);
        let mut v = crate::kernels::scratch_local(t * nkv * hd);
        linear_multi(
            &mut [
                (&at.q, qw, &mut qg[..]),
                (&at.k, nkv * hd, &mut k[..]),
                (&at.v, nkv * hd, &mut v[..]),
            ],
            h,
            hn,
            t,
        );
        if let Some([bq, bk, bv]) = &at.bias {
            for (buf, b) in [(&mut qg, bq), (&mut k, bk), (&mut v, bv)] {
                for_chunks(buf, b.len(), t > 1, |_, r| add_inplace(r, b));
            }
        }

        // Split query / gate, norm, partial RoPE, fold in the 1/sqrt(hd) scaling.
        let scale = cfg.attn_scale();
        let mut q = crate::kernels::scratch_local(t * nh * hd);
        // The output gate's values (Qwen3.5 / 3.6), when the model has one.
        let mut gate = if gated { crate::kernels::zeros(t * nh * hd) } else { Vec::new() };
        let par = t > 1;
        // MiniMax M2: one norm over all heads (ungated queries), here; none per head below.
        let (q_norm, k_norm) = if cfg.qk_norm_full() {
            if let Some(w) = &at.q_norm {
                for_chunks(&mut qg, nh * hd, par, |_, r| rmsnorm_f32w_inplace(r, w, eps));
            }
            if let Some(w) = &at.k_norm {
                for_chunks(&mut k, nkv * hd, par, |_, r| rmsnorm_f32w_inplace(r, w, eps));
            }
            (None, None)
        } else {
            (at.q_norm.as_deref(), at.k_norm.as_deref())
        };
        {
            let qp = SendPtrF(q.as_mut_ptr());
            let gp = SendPtrF(gate.as_mut_ptr());
            let run = |i: usize| {
                let (ti, hh) = (i / nh, i % nh);
                // SAFETY: disjoint (token, head) slices.
                let qo = unsafe { std::slice::from_raw_parts_mut(qp.get().add(i * hd), hd) };
                let src = if gated {
                    &qg[ti * qw + hh * 2 * hd..ti * qw + hh * 2 * hd + hd]
                } else {
                    &qg[ti * qw + hh * hd..ti * qw + (hh + 1) * hd]
                };
                match q_norm {
                    Some(w) => rmsnorm_f32w(src, w, eps, qo),
                    None => qo.copy_from_slice(src),
                }
                rope(
                    &mut qo[..2 * half],
                    &cos[ti * half..(ti + 1) * half],
                    &sin[ti * half..(ti + 1) * half],
                );
                for v in qo.iter_mut() {
                    *v *= scale;
                }
                if gated {
                    let go = unsafe { std::slice::from_raw_parts_mut(gp.get().add(i * hd), hd) };
                    go.copy_from_slice(&qg[ti * qw + hh * 2 * hd + hd..ti * qw + (hh + 1) * 2 * hd]);
                }
            };
            if par {
                pool::run(t * nh, &run);
            } else {
                for i in 0..t * nh {
                    run(i);
                }
            }
        }
        let mut kn = crate::kernels::scratch_local(t * nkv * hd);
        for_chunks(&mut kn, hd, par, |i, ko| {
            let ti = i / nkv;
            match k_norm {
                Some(w) => rmsnorm_f32w(&k[i * hd..(i + 1) * hd], w, eps, ko),
                None => ko.copy_from_slice(&k[i * hd..(i + 1) * hd]),
            }
            rope(
                &mut ko[..2 * half],
                &cos[ti * half..(ti + 1) * half],
                &sin[ti * half..(ti + 1) * half],
            );
        });
        if each {
            let w = nkv * hd;
            for (i, c) in caches.iter_mut().enumerate() {
                c.push(&kn[i * w..(i + 1) * w], &v[i * w..(i + 1) * w], 1);
            }
        } else {
            caches[0].push(&kn, &v, t);
        }
        // MiniMax M3: the keys each (token, KV head) attends, past the dense range (one sequence
        // only: batched decode steps of independent sequences are declined for such models).
        let ix_sel = if each {
            None
        } else {
            at.indexer
                .as_ref()
                .and_then(|ix| ix.select(caches[0], hn, t, h, start, cos, sin, half, eps))
        };
        let cache: &LayerCache = &*caches[0];
        // (A batched step's rows write theirs whole: `attention_rows`.)
        let mut att = if each {
            crate::kernels::scratch_local(t * nh * hd)
        } else {
            crate::kernels::zeros(t * nh * hd)
        };
        // Qwen4-Exp prefill: on the GPU (dense, or over each token's QSA selection); a draft's
        // long pass when the attention is plain causal.
        let dense = at.window.is_none() && ix_sel.is_none() && !cfg.bidirectional;
        let on_gpu = !each
            && cache.is_f32()
            && (prefill_gpu_exp(cfg, t, "attn") || (draft && dense && prefill_gpu(t, "attn")))
            && crate::gpu::active().is_some_and(|be| {
                let (kc, vc) = cache.data();
                be.attention_cached(&mut crate::gpu::AttnJob {
                    q: &q,
                    k: kc,
                    v: vc,
                    start,
                    t,
                    nh,
                    nkv,
                    hd,
                    sel,
                    out: &mut att,
                })
            });
        match sel {
            _ if on_gpu => {}
            // Rows of independent sequences under QSA (Qwen4's batched steps on the CPU): each
            // row over its own cache, the positions its selection lists or all of them, as its
            // one-token pass attends.
            Some(sel) if each && sel.iter().any(|s| s.is_some()) => {
                let w = nh * hd;
                for (i, c) in caches.iter().enumerate() {
                    let (qi, ai) = (&q[i * w..(i + 1) * w], &mut att[i * w..(i + 1) * w]);
                    let at_pos = c.len - 1;
                    ai.fill(0.0);
                    match &sel[i] {
                        Some(_) => crate::qwen4exp::attention_sel(qi, c, nh, 1, at_pos, &sel[i..i + 1], ai),
                        None => attention(qi, c, nh, 1, at_pos, at.window, ai),
                    }
                }
            }
            _ if each => {
                let cs: Vec<&LayerCache> = caches.iter().map(|c| &**c).collect();
                crate::model::attention_rows(&q, &cs, nh, at.window, &mut att);
            }
            _ if let Some(lists) = &ix_sel => {
                let lists: Vec<&[u32]> = lists.iter().map(|l| &l[..]).collect();
                crate::qwen4exp::attention_lists(&q, cache, nh, t, &lists, &mut att)
            }
            Some(sel) if sel.iter().any(|s| s.is_some()) => crate::qwen4exp::attention_sel(&q, cache, nh, t, start, sel, &mut att),
            _ if cfg.bidirectional => crate::model::attention_masked(&q, cache, nh, t, start, None, false, &mut att),
            _ if cache.is_f32() && crate::model::prefill_attention_gemm(t) => {
                crate::model::attention_prefill(&q, cache, nh, t, start, at.window, None, &mut att)
            }
            _ => attention(&q, cache, nh, t, start, at.window, &mut att),
        }
        if gated {
            for_chunks(&mut att, nh * hd, par, |i, row| {
                let g = &gate[i * nh * hd..];
                crate::kernels::wide(
                    #[inline(always)]
                    || {
                        for (a, &g) in row.iter_mut().zip(g) {
                            *a *= 1.0 / (1.0 + fast_exp(-g));
                        }
                    },
                )
            });
        }
        if let Some(hg) = &at.head_gate {
            let mut g = crate::kernels::zeros(t * nh);
            linear(hg, nh, h, hn, t, &mut g);
            for (a, &g) in att.chunks_mut(hd).zip(&g) {
                let s = 1.0 / (1.0 + (-g).exp());
                a.iter_mut().for_each(|v| *v *= s);
            }
        }
        linear(&at.o, h, nh * hd, &att, t, y);
        for b in [qg, k, v, q, kn, att] {
            crate::kernels::recycle_local(b);
        }
    }

    pub(crate) fn gdn_forward(&self, gd: &Gdn, st: &mut GdnState, mut rec: Option<&mut GdnRecord>, hn: &[f32], t: usize, y: &mut [f32]) {
        let cfg = &self.cfg;
        let h = cfg.hidden_size;
        let eps = cfg.rms_norm_eps as f32;
        let (nk, nv, hdk, hdv) = (
            cfg.linear_num_key_heads,
            cfg.linear_num_value_heads,
            cfg.linear_key_head_dim,
            cfg.linear_value_head_dim,
        );
        let (key_dim, value_dim) = (nk * hdk, nv * hdv);
        let conv_dim = 2 * key_dim + value_dim;
        let kc = cfg.linear_conv_kernel_dim;

        // `qkv` and `z` are fully written by the matmuls, `c` by the convolution.
        let mut qkv = crate::kernels::scratch(t * conv_dim);
        let mut z = crate::kernels::scratch(t * value_dim);
        let mut b = crate::kernels::zeros(t * nv);
        let mut a = crate::kernels::zeros(t * nv);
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

        // Causal depthwise conv over time (kernel kc, left context from the state), then SiLU.
        let _timer = prof::start(Cat::Attention);
        let mut c = crate::kernels::scratch(t * conv_dim);
        gdn_conv(&gd.conv_w, &st.conv, &qkv, &mut c, conv_dim, kc);
        let rule = DeltaRule {
            nk,
            nv,
            hdk,
            hdv,
            tiled: cfg.v_heads_tiled,
            decay_coef: gd.decay_coef.clone(),
            dt_bias: gd.dt_bias.clone(),
        };
        if let Some(r) = rec.as_deref_mut() {
            r.s0.clear();
            r.s0.extend_from_slice(&st.s);
            r.conv0.clear();
            r.conv0.extend_from_slice(&st.conv);
            r.qkv.clone_from(&qkv);
            r.c.clone_from(&c);
            r.b.clone_from(&b);
            r.a.clone_from(&a);
            r.conv_dim = conv_dim;
        }
        gdn_conv_keep(&mut st.conv, &qkv);

        // Gated delta rule, recurrent over time, parallel over value heads.
        // The CPU rule writes every output (a device's pass gets zeros).
        let want_gpu = prefill_gpu_exp(cfg, t, "gdn");
        let mut out = if want_gpu {
            crate::kernels::zeros(t * value_dim)
        } else {
            crate::kernels::scratch(t * value_dim)
        };
        let sig = cfg.gdn_sigmoid_gate();
        // Qwen4-Exp prefill: the rule on the GPU (one pass over the chunk).
        let on_gpu = want_gpu && {
            let mut ba = crate::kernels::zeros(t * 2 * nv);
            for (ti, row) in ba.chunks_mut(2 * nv).enumerate() {
                row[..nv].copy_from_slice(&b[ti * nv..(ti + 1) * nv]);
                row[nv..].copy_from_slice(&a[ti * nv..(ti + 1) * nv]);
            }
            crate::gpu::active().is_some_and(|be| {
                be.gdn_rule(&mut crate::gpu::GdnJob {
                    c: &c,
                    ba: &ba,
                    state: &mut st.s,
                    out: &mut out,
                    t,
                    nk,
                    nv,
                    hdk,
                    hdv,
                    tiled: cfg.v_heads_tiled,
                    decay_coef: &gd.decay_coef,
                    dt_bias: &gd.dt_bias,
                })
            })
        };
        if !on_gpu {
            rule.run(&mut st.s, &c, &b, &a, t, Some(&mut out));
        }
        if let Some(r) = rec {
            r.rule = rule;
        }
        drop(_timer);

        gated_norm(&mut out, &z, &gd.norm_w, eps, sig, t * nv > 64);
        linear(&gd.out, h, value_dim, &out, t, y);
        for b in [qkv, z, c, out] {
            crate::kernels::recycle(b);
        }
    }
}

/// Gated DeltaNet's causal depthwise convolution over the tokens `qkv` (`[t, conv_dim]`, kernel
/// `kc`, the left context from the state `st_conv`: the last `kc - 1` inputs before the pass),
/// then SiLU, into `c`.
pub(crate) fn gdn_conv(weights: &[f32], st_conv: &[f32], qkv: &[f32], c: &mut [f32], conv_dim: usize, kc: usize) {
    let t = qkv.len() / conv_dim;
    // Input row `i` (negative: the rows kept from before the pass).
    let src = |i: isize| -> &[f32] {
        if i >= 0 {
            &qkv[i as usize * conv_dim..(i as usize + 1) * conv_dim]
        } else {
            let r = (kc as isize - 1 + i) as usize;
            &st_conv[r * conv_dim..(r + 1) * conv_dim]
        }
    };
    // Qwen keeps each channel's four taps together. Other kernel
    // sizes use one pass over the channels per tap.
    let mut wt = Vec::new();
    if kc != 4 {
        wt.resize(kc * conv_dim, 0.0);
        for (ch, w) in weights.chunks_exact(kc).enumerate() {
            for (j, &v) in w.iter().enumerate() {
                wt[j * conv_dim + ch] = v;
            }
        }
    }
    for_chunks(c, conv_dim, t > 1, |i, row| {
        crate::kernels::wide(
            #[inline(always)]
            || {
                if kc == 4 {
                    let [a, b, c, d] = [0, 1, 2, 3].map(|j| src(i as isize - 3 + j));
                    let taps = weights.as_chunks::<4>().0;
                    assert_eq!(taps.len(), conv_dim);
                    for (ch, (o, &[u, v, w, x])) in row.iter_mut().zip(taps).enumerate() {
                        *o = 0.0 + u * a[ch] + v * b[ch] + w * c[ch] + x * d[ch];
                    }
                } else {
                    row.fill(0.0);
                    for j in 0..kc {
                        let x = src(i as isize - (kc as isize - 1) + j as isize);
                        let w = &wt[j * conv_dim..(j + 1) * conv_dim];
                        for ((s, &w), &x) in row.iter_mut().zip(w).zip(x) {
                            *s += w * x;
                        }
                    }
                }
                for s in row.iter_mut() {
                    *s = *s / (1.0 + fast_exp(-*s));
                }
            },
        )
    });
}

/// The convolution's state after the tokens `qkv`: the last `kc - 1` raw inputs.
pub(crate) fn gdn_conv_keep(st_conv: &mut [f32], qkv: &[f32]) {
    let keep = st_conv.len();
    let new = keep.min(qkv.len());
    // Keep the suffix of the old history when a short pass only
    // replaces part of it. Longer passes replace the entire history.
    st_conv.copy_within(new.., 0);
    st_conv[keep - new..].copy_from_slice(&qkv[qkv.len() - new..]);
}

#[test]
fn gdn_convolution_matches_windows_and_preserves_history() {
    let mut seed = 12345u32;
    let mut values = |len| {
        (0..len)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                seed as i32 as f32 / 1.0e9
            })
            .collect::<Vec<_>>()
    };
    for (kc, dim) in [(1, 9), (3, 33), (4, 129), (4, 8192), (5, 23)] {
        let weights = values(kc * dim);
        let past = (kc - 1) * dim;
        let inputs = values(past + 8 * dim);
        let mut history = inputs[..past].to_vec();
        let mut start = 0;
        for t in [1, 2, 5] {
            let end = start + t * dim;
            let qkv = &inputs[past + start..past + end];
            let mut got = vec![f32::NAN; t * dim];
            gdn_conv(&weights, &history, qkv, &mut got, dim, kc);
            for (i, y) in got.iter().enumerate() {
                let mut v = 0.0;
                for j in 0..kc {
                    v += weights[(i % dim) * kc + j] * inputs[start + i + j * dim];
                }
                let expected = v / (1.0 + fast_exp(-v));
                assert_eq!(y.to_bits(), expected.to_bits(), "taps={kc} channels={dim} t={t} index={i}");
            }
            gdn_conv_keep(&mut history, qkv);
            assert_eq!(&history, &inputs[end..end + past]);
            start = end;
        }
    }
}

impl QwenModel<'_> {
    /// [`Self::gdn_forward`] of one token for each of several independent sequences (`sts`:
    /// their states; `hn`, `y`: `[sts.len(), hidden]`): the projections over all the rows (the
    /// weights read once), then each row's convolution and delta rule on its own state, as its
    /// one-token pass runs them.
    pub(crate) fn gdn_forward_rows(&self, gd: &Gdn, sts: &mut [&mut GdnState], hn: &[f32], y: &mut [f32]) {
        let cfg = &self.cfg;
        let (h, t) = (cfg.hidden_size, sts.len());
        let eps = cfg.rms_norm_eps as f32;
        let (nk, nv, hdk, hdv) = (
            cfg.linear_num_key_heads,
            cfg.linear_num_value_heads,
            cfg.linear_key_head_dim,
            cfg.linear_value_head_dim,
        );
        let (key_dim, value_dim) = (nk * hdk, nv * hdv);
        let conv_dim = 2 * key_dim + value_dim;
        let kc = cfg.linear_conv_kernel_dim;
        let mut qkv = crate::kernels::scratch(t * conv_dim);
        let mut z = crate::kernels::scratch(t * value_dim);
        let mut b = crate::kernels::zeros(t * nv);
        let mut a = crate::kernels::zeros(t * nv);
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
        let timer = prof::start(Cat::Attention);
        let mut c = crate::kernels::scratch(t * conv_dim);
        let mut out = crate::kernels::scratch(t * value_dim);
        let rule = DeltaRule {
            nk,
            nv,
            hdk,
            hdv,
            tiled: cfg.v_heads_tiled,
            decay_coef: gd.decay_coef.clone(),
            dt_bias: gd.dt_bias.clone(),
        };
        for (i, st) in sts.iter_mut().enumerate() {
            let row = &qkv[i * conv_dim..(i + 1) * conv_dim];
            let ci = &mut c[i * conv_dim..(i + 1) * conv_dim];
            gdn_conv(&gd.conv_w, &st.conv, row, ci, conv_dim, kc);
            gdn_conv_keep(&mut st.conv, row);
            rule.run(
                &mut st.s,
                ci,
                &b[i * nv..(i + 1) * nv],
                &a[i * nv..(i + 1) * nv],
                1,
                Some(&mut out[i * value_dim..(i + 1) * value_dim]),
            );
        }
        drop(timer);
        // (Each row's heads as its one-token pass norms them.)
        gated_norm(&mut out, &z, &gd.norm_w, eps, cfg.gdn_sigmoid_gate(), t * nv > 64);
        linear(&gd.out, h, value_dim, &out, t, y);
        for b in [qkv, z, c, out] {
            crate::kernels::recycle(b);
        }
    }
}

/// `x = a * hn + b * y` (MiniMax-01's post-norm residual).
fn residual_scaled(x: &mut [f32], hn: &[f32], a: f32, y: &[f32], b: f32) {
    for ((x, &n), &y) in x.iter_mut().zip(hn).zip(y) {
        *x = a * n + b * y;
    }
}

/// Gated DeltaNet's gated RMSNorm per head (`hdv = w.len()`): `norm(o) * w * silu(z)` (sigmoid(z)
/// for Qwen4-Exp).
pub(crate) fn gated_norm(out: &mut [f32], z: &[f32], w: &[f32], eps: f32, sig: bool, par: bool) {
    let hdv = w.len();
    for_chunks(out, hdv, par, |i, o| {
        let ss: f32 = o.iter().map(|v| v * v).sum::<f32>() / hdv as f32 + eps;
        let r = ss.powf(-0.5);
        let zz = &z[i * hdv..(i + 1) * hdv];
        if sig {
            for j in 0..hdv {
                o[j] = o[j] * r * w[j] * (1.0 / (1.0 + (-zz[j]).exp()));
            }
            return;
        }
        crate::kernels::wide(
            #[inline(always)]
            || {
                for j in 0..hdv {
                    let g = zz[j];
                    o[j] = o[j] * r * w[j] * (g / (1.0 + fast_exp(-g)));
                }
            },
        )
    });
}

/// The target of a DSpark draft ([`crate::dspark`]): Qwen3 dense, Qwen3.5 / 3.6 / 3.8 dense and
/// MoE. The verification forward records the Gated DeltaNet inputs, so a rejected draft rewinds
/// exactly (see [`QwenSession::rewind`]).
impl QwenModel<'_> {
    /// [`crate::dspark::Target::forward_feats`] on the GPU prefill plan (which copies the
    /// captured rows out); None (nothing changed) when it cannot run there.
    fn gpu_prefill_feats(
        &self,
        sess: &mut QwenSession,
        tokens: &[u32],
        mm: &[(usize, &[f32])],
        layers: &[usize],
        feats: &mut Vec<f32>,
    ) -> Option<Vec<f32>> {
        let (t, h) = (tokens.len(), self.cfg.hidden_size);
        let mut cap: Vec<usize> = layers.iter().filter(|&&l| l > 0).map(|&l| l - 1).collect();
        cap.sort_unstable();
        cap.dedup();
        if self.exp.is_some() || cap.last().is_some_and(|&l| l >= self.layers.len()) {
            return None;
        }
        let mut rows = Vec::new();
        let hs = self.gpu_prefill(sess, tokens, mm, &cap, &mut rows)?;
        let (nf, nc) = (layers.len(), cap.len());
        feats.clear();
        // (No layers: a pass without the features, `DsparkDecoder::prefill_plain`.)
        if nf == 0 {
            return Some(hs);
        }
        feats.resize(t * nf * h, 0.0);
        for_chunks(feats, nf * h, true, |ti, f| {
            for (fi, &l) in layers.iter().enumerate() {
                let out = &mut f[fi * h..(fi + 1) * h];
                if l == 0 {
                    match mm.iter().find(|m| m.0 == ti) {
                        Some(&(_, e)) => out.copy_from_slice(e),
                        None => self.embed.row(tokens[ti] as usize, out),
                    }
                } else {
                    let ci = cap.binary_search(&(l - 1)).unwrap();
                    out.copy_from_slice(&rows[(ti * nc + ci) * h..(ti * nc + ci + 1) * h]);
                }
            }
        });
        Some(hs)
    }

    /// [`crate::generate::TextLm::prefill_hidden`]: a chunk of fewer tokens than
    /// `PREFILL_GPU_MIN` runs on the prefill plan too (see `crate::model::small_prompt_gpu`).
    pub fn prefill_hidden(&self, sess: &mut QwenSession, tokens: &[u32], mm: &[(usize, &[f32])]) -> Vec<f32> {
        self.prefill_hidden_last(sess, tokens, mm, true)
    }

    /// [`Self::prefill_hidden`]; without `last` nothing reads the chunk's hidden states: the
    /// front of a split model then does not wait for the worker's half of the chunk, and what is
    /// returned means nothing.
    pub fn prefill_hidden_last(&self, sess: &mut QwenSession, tokens: &[u32], mm: &[(usize, &[f32])], last: bool) -> Vec<f32> {
        if self.is_front() {
            let want = if last { crate::split::Rows::Last } else { crate::split::Rows::None };
            return self.split_pass(sess, tokens, mm, crate::split::Entry::Prefill, false, want).rows;
        }
        self.prefill_hidden_local(sess, tokens, mm)
    }

    /// [`Self::prefill_hidden`] with every row's hidden state, for a decoder that reads them
    /// all (the MTP layer): a prompt chunk on the kernels plain decoding reads it with, so
    /// that the cache it leaves has plain decoding's bits ([`Self::forward_hidden_mm`] runs a
    /// chunk of 2 to 31 tokens on the host).
    pub fn prefill_hidden_rows(&self, sess: &mut QwenSession, tokens: &[u32], mm: &[(usize, &[f32])]) -> Vec<f32> {
        if self.is_front() {
            return self.forward_hidden_mm(sess, tokens, mm);
        }
        self.prefill_hidden_local(sess, tokens, mm)
    }

    /// [`Self::prefill_hidden`] of this model's own layers.
    pub(crate) fn prefill_hidden_local(&self, sess: &mut QwenSession, tokens: &[u32], mm: &[(usize, &[f32])]) -> Vec<f32> {
        let t = tokens.len();
        if (2..PREFILL_GPU_MIN).contains(&t)
            && self.exp.is_none()
            && crate::model::small_prompt_gpu()
            && prefill_gpu(PREFILL_GPU_MIN, "plan")
            && let Some(hs) = self.gpu_prefill(sess, tokens, mm, &[], &mut Vec::new())
        {
            return hs;
        }
        self.forward_impl(sess, tokens, mm, false, true)
    }
}

impl crate::dspark::Target for QwenModel<'_> {
    fn device_kv_slot<'s>(&self, sess: &'s mut QwenSession) -> Option<&'s mut crate::gpu::decode::Slot> {
        Some(&mut sess.gpu)
    }
    fn first_logits(&self, hidden: &[f32]) -> Vec<f32> {
        self.logits_device(hidden, 1)
    }
    fn prefill_feats(
        &self,
        sess: &mut QwenSession,
        tokens: &[u32],
        mm: &[(usize, &[f32])],
        layers: &[usize],
        feats: &mut Vec<f32>,
    ) -> Vec<f32> {
        let t = tokens.len();
        if t < PREFILL_GPU_MIN && crate::model::small_prompt_gpu() && prefill_gpu(PREFILL_GPU_MIN, "plan") {
            // One token: the one-token kernels (a verification pass of it); a few: the prefill plan.
            let hs = if t == 1 && mm.is_empty() {
                self.gpu_pass(sess, tokens, layers, feats, false).map(|r| r.0)
            } else {
                self.gpu_prefill_feats(sess, tokens, mm, layers, feats)
            };
            if let Some(hs) = hs {
                return hs;
            }
        }
        self.forward_feats(sess, tokens, mm, layers, feats)
    }
    fn forward_feats(
        &self,
        sess: &mut QwenSession,
        tokens: &[u32],
        mm: &[(usize, &[f32])],
        layers: &[usize],
        feats: &mut Vec<f32>,
    ) -> Vec<f32> {
        let (t, h) = (tokens.len(), self.cfg.hidden_size);
        // The residual entering layer `l` is layer `l - 1`'s output (the embeddings for 0).
        let mut cap: Vec<usize> = layers.iter().filter(|&&l| l > 0).map(|&l| l - 1).collect();
        cap.sort_unstable();
        cap.dedup();
        // A prompt: on the GPU prefill plan, which copies the captured rows out (a prefill pass
        // records nothing for rewinds: drafts are only rewound within a verification pass).
        if prefill_gpu(t, "plan")
            && let Some(hs) = self.gpu_prefill_feats(sess, tokens, mm, layers, feats)
        {
            return hs;
        }
        sess.capture = cap;
        sess.captured.clear();
        let hs = self.forward_impl(sess, tokens, mm, true, true);
        sess.capture.clear();
        let captured = std::mem::take(&mut sess.captured);
        let nf = layers.len();
        feats.clear();
        feats.resize(t * nf * h, 0.0);
        for (fi, &l) in layers.iter().enumerate() {
            let rows: Vec<f32> = if l == 0 {
                let mut x = crate::kernels::zeros(t * h);
                for (ti, row) in x.chunks_mut(h).enumerate() {
                    self.embed.row(tokens[ti] as usize, row);
                }
                for &(i, emb) in mm {
                    x[i * h..(i + 1) * h].copy_from_slice(emb);
                }
                x
            } else {
                captured
                    .iter()
                    .find(|c| c.0 == l - 1)
                    .map(|c| c.1.clone())
                    .unwrap_or_else(|| panic!("DSpark: target layer {l} out of range"))
            };
            for ti in 0..t {
                feats[(ti * nf + fi) * h..(ti * nf + fi + 1) * h].copy_from_slice(&rows[ti * h..(ti + 1) * h]);
            }
        }
        hs
    }
    fn forward_verify(&self, sess: &mut QwenSession, tokens: &[u32], layers: &[usize], feats: &mut Vec<f32>, fast: bool) -> Vec<f32> {
        if let Some(l) = self.gpu_verify(sess, tokens, layers, feats, fast) {
            return l;
        }
        let hs = crate::dspark::Target::forward_feats(self, sess, tokens, &[], layers, feats);
        self.logits(&hs, tokens.len())
    }
    fn embed_row(&self, token: u32, out: &mut [f32]) {
        if let Some(s) = &self.stream {
            s.need_ranges(&self.embed.row_ranges(token as usize, self.cfg.hidden_size));
        }
        self.embed.row(token as usize, out);
    }
    fn head_raw(&self, hidden: &[f32], t: usize) -> Vec<f32> {
        self.logits(hidden, t)
    }
    fn lm_head(&self) -> Option<&Lin<'_>> {
        // A folded head only runs through `linear` (which transforms its input).
        self.lm_head.fold.is_none().then_some(&self.lm_head)
    }
    fn head_rows(&self, tokens: &[u32], out: &mut [f32]) -> bool {
        self.lm_head.rows(tokens, self.cfg.hidden_size, out)
    }
    fn vocab_size(&self) -> usize {
        self.cfg.vocab_size
    }
    fn truncate(&self, sess: &mut QwenSession, len: usize) {
        sess.rewind(len).expect("DSpark rollback within the verification pass");
    }
    /// To a plain turn's start: the checkpoint taken there for a session with recurrent layers
    /// ([`QwenSession::cut_to`]; any position without them).
    fn cut_back(&self, sess: &mut QwenSession, len: usize) {
        if let Err(e) = sess.cut_to(len) {
            panic!("{e}");
        }
    }
}

/// A speculative decoder's checkpoints ([`crate::dspark::DsparkDecoder::checkpoint`]): the
/// session's own ([`QwenSession::checkpoint`]).
impl crate::dspark::CheckpointTarget for QwenModel<'_> {
    fn checkpoint(&self, sess: &mut QwenSession, max: usize) {
        sess.checkpoint(max)
    }
    fn has_checkpoint(&self, sess: &QwenSession, pos: usize) -> bool {
        sess.has_checkpoint(pos)
    }
    fn reachable(&self, sess: &QwenSession, len: usize) -> usize {
        sess.reachable(len)
    }
    fn cut_to(&self, sess: &mut QwenSession, len: usize) -> Result<()> {
        sess.cut_to(len)
    }
}

/// Snapshots ([`crate::snapshot`]): the position, the vision spans, the attention layers' KV
/// caches and the Gated DeltaNet layers' recurrent and convolution states (copied into the
/// session's own page-aligned buffers, which GPU decoding uses in place). A restored session
/// cannot rewind to before the restore point. Qwen4 also keeps its indexer keys, n-gram
/// contexts and convolution history. Explicit positions are unsupported.
impl crate::snapshot::SessionState for QwenSession {
    fn write_state<W: std::io::Write>(&self, w: &mut crate::snapshot::SnapWriter<W>) -> Result<()> {
        if self.positions.is_some() {
            bail!("session snapshots are not supported for explicit positions");
        }
        if self.split.is_some() {
            bail!("session snapshots are not supported for a model split across two machines");
        }
        w.u64s("qwen.pos", &[self.pos as u64])?;
        let spans: Vec<u64> = self.spans.iter().flat_map(|s| [s.start as u64, s.gh as u64, s.gw as u64]).collect();
        w.u64s("qwen.spans", &spans)?;
        for (l, c) in self.kv.iter().enumerate() {
            if let Some(c) = c {
                crate::snapshot::write_kv(w, &format!("qwen.kv.{l}"), c)?;
            }
        }
        for (l, g) in self.gdn.iter().enumerate() {
            if let Some(g) = g {
                w.f32s(&format!("qwen.gdn.{l}.s"), &g.s)?;
                w.f32s(&format!("qwen.gdn.{l}.conv"), &g.conv)?;
            }
        }
        if let Some(exp) = &self.exp {
            exp.write_state(w)?;
        }
        Ok(())
    }
    fn read_state(&mut self, r: &mut crate::snapshot::SnapReader) -> Result<()> {
        if self.split.is_some() {
            bail!("session snapshots are not supported for a model split across two machines");
        }
        let pos = usize::try_from(r.u64s_exact("qwen.pos", 1)?[0])?;
        let spans = r.u64s("qwen.spans", 3 << 20)?;
        if spans.len() % 3 != 0 {
            bail!("snapshot: bad vision spans");
        }
        self.spans = spans
            .chunks(3)
            .map(|s| VisionSpan {
                start: s[0] as usize,
                gh: s[1] as usize,
                gw: s[2] as usize,
            })
            .collect();
        if self.spans.iter().any(|s| s.start >= pos || s.gh == 0 || s.gw == 0) {
            bail!("snapshot: bad vision spans");
        }
        for (l, c) in self.kv.iter_mut().enumerate() {
            if let Some(c) = c {
                crate::snapshot::read_kv(r, &format!("qwen.kv.{l}"), c, pos)?;
            }
        }
        for (l, g) in self.gdn.iter_mut().enumerate() {
            if let Some(g) = g {
                r.f32s_into(&format!("qwen.gdn.{l}.s"), &mut g.s)?;
                r.f32s_into(&format!("qwen.gdn.{l}.conv"), &mut g.conv)?;
            }
        }
        if let Some(exp) = &mut self.exp {
            exp.read_state(r, pos)?;
        }
        self.rec_span = None;
        self.gpu_rec = None;
        self.gpu_states_kept = false;
        self.checkpoints.clear();
        self.pos = pos;
        Ok(())
    }
    fn truncatable(&self) -> bool {
        self.gdn.iter().all(|g| g.is_none()) && self.exp.is_none()
    }
}

impl crate::intervene::Host for QwenModel<'_> {
    fn n_layers(&self) -> usize {
        self.cfg.num_hidden_layers
    }
    fn hidden(&self) -> usize {
        self.cfg.hidden_size
    }
    fn mlp_inter(&self, layer: usize, target: Target) -> Option<usize> {
        self.layers.get(layer)?.ffn.inter(target)
    }
    fn down_column(&self, layer: usize, target: Target, n: usize) -> Vec<f32> {
        self.layers[layer].ffn.down_column(target, n, self.cfg.hidden_size)
    }
    fn component_hooks(&self) -> std::result::Result<(), String> {
        if (0..self.layers.len()).any(|l| self.cfg.postnorm_scales(l).is_some()) {
            return Err("its blocks rescale the residual stream instead of adding to it".into());
        }
        if self.exp.is_some() {
            return Err("this checkpoint runs through its own layer code".into());
        }
        Ok(())
    }
    fn out_proj(&self, layer: usize, component: crate::intervene::Component) -> Option<crate::intervene::OutProj<'_>> {
        use crate::intervene::{Component, OutProj};
        let cfg = &self.cfg;
        let l = self.layers.get(layer)?;
        match component {
            Component::Attn => match &l.mixer {
                Mixer::Attn(a) => Some(OutProj {
                    module: format!("layers.{layer}.self_attn.o_proj"),
                    lin: &a.o,
                    n_in: cfg.num_attention_heads * cfg.head_dim,
                    cols: None,
                }),
                Mixer::Gdn(g) => {
                    let (nk, nv, hdv) = (cfg.linear_num_key_heads, cfg.linear_num_value_heads, cfg.linear_value_head_dim);
                    Some(OutProj {
                        module: format!("layers.{layer}.linear_attn.out_proj"),
                        lin: &g.out,
                        n_in: nv * hdv,
                        cols: cfg.v_heads_tiled.then(|| crate::lora::tiled_v_rows(0, nk, nv, hdv)),
                    })
                }
                Mixer::Lightning(_) | Mixer::Conv(_) => None,
            },
            Component::Mlp => match &l.ffn {
                Ffn::Dense(m) => Some(OutProj {
                    module: format!("layers.{layer}.mlp.down_proj"),
                    lin: &m.down,
                    n_in: m.inter,
                    cols: None,
                }),
                Ffn::Moe(_) => None,
            },
        }
    }
}

impl Moe<'_> {
    /// The experts this layer would route `x` (`[t, H]`, the residual stream before the layer)
    /// to, approximating the layer's MoE input by `x` normed with `norm` (its post-attention
    /// norm): a guess made one layer ahead so that weight streaming can read them early.
    pub(crate) fn predict(&self, x: &[f32], t: usize, h: usize, norm: &[f32], eps: f32) -> Vec<usize> {
        let ne = self.experts.n_experts();
        let mut logits = crate::kernels::zeros(t * ne);
        for_chunks(&mut logits, ne, t > 1, |ti, l| {
            let mut xn = vec![0f32; h];
            rmsnorm_f32w(&x[ti * h..(ti + 1) * h], norm, eps, &mut xn);
            for (v, w) in l.iter_mut().zip(self.router.chunks(h)) {
                *v = dot(w, &xn);
            }
        });
        let mut used: Vec<usize> = logits.chunks(ne).flat_map(|l| self.route(l).into_iter().map(|r| r.0)).collect();
        used.sort_unstable();
        used.dedup();
        used
    }

    /// The chosen experts and their weights for one token's router logits.
    pub(crate) fn route(&self, logits: &[f32]) -> Vec<(usize, f32)> {
        let k = self.lamq.as_ref().map_or(self.experts.top_k, |l| l.top_k);
        match &self.route_bias {
            Some((bias, scale)) => crate::moe::route_sigmoid(logits, bias, k, *scale),
            None => crate::moe::route_softmax(logits, k, self.renorm),
        }
    }

    fn forward(&self, x: &[f32], t: usize, h: usize, y: &mut [f32], need: NeedExperts, hook: Option<&NeuronHook>) {
        // The shared expert, scaled by its sigmoid gate (if it has one), runs with the routed
        // experts (one batch per stage on the CPU decode path).
        let shared = self.shared.as_ref().map(|s| crate::moe::Shared {
            gate: &s.gate,
            up: &s.up,
            down: &s.down,
            inter: s.inter,
            act: s.act,
            hook,
            scale: self
                .shared_gate
                .as_ref()
                .map(|g| (0..t).map(|ti| 1.0 / (1.0 + (-dot(g, &x[ti * h..(ti + 1) * h])).exp())).collect()),
        });
        let ne = self.lamq.as_ref().map_or_else(|| self.experts.n_experts(), |l| l.n);
        let mut logits = crate::kernels::zeros(t * ne);
        match &self.router_mm {
            Some(r) if prefill_gpu(t, "router") => {
                let lin = r.get_or_init(|| {
                    let mut pv = crate::quant::PageVec::<u8>::zeroed(self.router.len() * 4);
                    for (d, v) in pv.as_chunks_mut::<4>().0.iter_mut().zip(&self.router) {
                        d.copy_from_slice(&v.to_le_bytes());
                    }
                    Lin::gguf(crate::ggml::GgufMatrix {
                        kind: crate::ggml::GgmlType::F32,
                        data: crate::quant::QBuf::from(pv),
                        n_out: ne,
                        n_in: h,
                        block_scales: None,
                        x4: false,
                    })
                });
                linear(lin, ne, h, x, t, &mut logits);
            }
            _ if crate::moe::router_chunked(t, ne) => crate::moe::router_logits(&self.router, x, h, t, &mut logits),
            _ => {
                // Blocks of tokens per router row (each row read once per block; the same dots).
                const RB: usize = 8;
                for_chunks(&mut logits, RB * ne, t > 1, |bi, l| {
                    for (e, w) in self.router.chunks(h).enumerate() {
                        for (j, xr) in x[bi * RB * h..].chunks(h).take(l.len() / ne).enumerate() {
                            l[j * ne + e] = dot(w, xr);
                        }
                    }
                });
            }
        }
        let routes: Vec<_> = logits.chunks(ne).map(|l| self.route(l)).collect();
        if let Some(lq) = &self.lamq {
            // The shared expert first (gated), then the routed experts add theirs.
            match &self.shared {
                Some(s) => {
                    s.forward(x, t, h, y, hook.map(|k| (k, Target::Shared)));
                    if let Some(g) = &self.shared_gate {
                        for (ti, row) in y[..t * h].chunks_mut(h).enumerate() {
                            let sg = 1.0 / (1.0 + (-dot(g, &x[ti * h..(ti + 1) * h])).exp());
                            row.iter_mut().for_each(|v| *v *= sg);
                        }
                    }
                }
                None => y[..t * h].fill(0.0),
            }
            lq.forward(x, t, &routes, y);
            return;
        }
        // The routed experts add to `y`, which a shared expert would have written first.
        if shared.is_none() {
            y[..t * h].fill(0.0);
        }
        self.experts.forward(x, t, h, &routes, y, need, hook, shared.as_ref());
    }
}

/// Qwen4-Exp passes of at least this many tokens (prefill) run Gated DeltaNet's rule and the
/// attention on the GPU when there is one, where the host runs the pass (the prefill plan
/// takes a pass of any length: `crate::model::small_prompt_gpu`).
pub(crate) const PREFILL_GPU_MIN: usize = 32;

/// A model whose device weights do not fit the card (a discrete one): its first `from`
/// layers run on the host's CPU kernels, the others and the head on the device, each pass
/// once across (the residual stream of its tokens), where the whole model's plans could not
/// be built and every pass ran on the host. Decode steps take `step` (the host's layers as a
/// one-token step on the CPU), prompts `prefill` (the host's layers as a prompt pass over
/// all of its tokens); a batched step is its rows' steps one after the other, and passes
/// these do not take (speculative verification, short passes, sessions with interventions)
/// are the host's alone. Models without recurrent layers.
pub(crate) struct Hybrid {
    from: usize,
    step: std::sync::Arc<dyn crate::gpu::decode::DecodePlan>,
    prefill: Option<std::sync::Arc<dyn crate::gpu::decode::DecodePlan>>,
    /// The host layers' prompt plan whose weights go to the card at each step
    /// ([`crate::gpu::decode::card_front`]): long prompts run every layer on the device.
    front: Option<(std::sync::Arc<dyn crate::gpu::decode::DecodePlan>, usize)>,
    /// What its plans take besides the layers ([`crate::gpu::decode::HybridRoom`]).
    room: crate::gpu::decode::HybridRoom,
}

thread_local! {
    /// The layers a host pass runs, when only the first ones ([`QwenModel::host_front`]).
    static HOST_UPTO: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
    /// The first layer a host pass runs and the residual stream entering it, when only the
    /// last ones ([`QwenModel::host_back`]).
    static HOST_BACK: std::cell::RefCell<Option<(usize, Vec<f32>)>> = const { std::cell::RefCell::new(None) };
}

/// Tokens per step of the Qwen4-Exp GPU prefill plan (`OXINFER_PREFILL_TOKENS`, default 2048:
/// 9-20% faster than 1024 at 4.5k tokens for ~1.5 GB more device memory).
pub(crate) fn prefill_plan_tokens() -> usize {
    std::env::var("OXINFER_PREFILL_TOKENS")
        .ok()
        .and_then(|v| v.parse().ok())
        .filter(|&n: &usize| n >= PREFILL_GPU_MIN)
        .unwrap_or(2048)
}

/// The key of the GPU prefill plan copying out the residual after each of `cap` in the model's
/// plan cache.
fn prefill_plan_key(cap: &[usize]) -> u64 {
    cap.iter().fold((1u64 << 61) | prefill_plan_tokens() as u64, |k, &l| {
        k.wrapping_mul(0x100000001b3).wrapping_add(l as u64 + 1)
    })
}

/// Whether a Qwen4-Exp pass of `t` tokens offloads past the matmuls (`OXINFER_PREFILL_GPU=0`: not).
fn prefill_gpu_exp(cfg: &QwenConfig, t: usize, what: &str) -> bool {
    cfg.is_exp() && prefill_gpu(t, what)
}

/// [`prefill_gpu_exp`] for a part known to be Qwen4-Exp's.
pub(crate) fn prefill_gpu(t: usize, what: &str) -> bool {
    static ON: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    let v = ON.get_or_init(|| std::env::var("OXINFER_PREFILL_GPU").unwrap_or_default());
    t >= PREFILL_GPU_MIN && v != "0" && (v.is_empty() || v == "1" || v.split(',').any(|x| x == what))
}

#[derive(Clone, Copy)]
struct SendPtrF(*mut f32);
unsafe impl Send for SendPtrF {}
unsafe impl Sync for SendPtrF {}
impl SendPtrF {
    #[inline(always)]
    fn get(self) -> *mut f32 {
        self.0
    }
}

#[cfg(all(
    test,
    feature = "gpu",
    any(
        all(any(target_os = "macos", target_os = "ios"), target_arch = "aarch64"),
        not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32"))
    )
))]
mod prefill_gpu_tests {
    use super::*;
    use crate::gpu::Backend;

    fn lcg(s: &mut u64) -> f32 {
        *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((*s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }

    fn close(a: &[f32], b: &[f32], tol: f32) {
        let scale = b.iter().fold(0f32, |m, v| m.max(v.abs()));
        let d = a.iter().zip(b).fold(0f32, |m, (x, y)| m.max((x - y).abs()));
        assert!(d <= tol * scale, "max diff {d} (scale {scale})");
    }

    /// `Backend::gdn_rule` against `DeltaRule::run` (then the gated norm, as the forward does).
    #[test]
    fn gdn_rule_matches_cpu() {
        #[cfg(any(target_os = "macos", target_os = "ios"))]
        let Ok(be) = crate::metal::MetalBackend::new() else { return };
        #[cfg(not(any(target_os = "macos", target_os = "ios")))]
        let Ok(be) = crate::cuda::CudaBackend::new(0) else { return };
        let (nk, nv, hdk, hdv, t) = (2, 6, 128, 128, 137);
        let mut sd = 5u64;
        let (key_dim, vd) = (nk * hdk, nv * hdv);
        let mut r = |n: usize, s: f32| (0..n).map(|_| s * lcg(&mut sd)).collect::<Vec<f32>>();
        let c = r(t * (2 * key_dim + vd), 1.0);
        let z = r(t * vd, 2.0);
        let b = r(t * nv, 2.0);
        let a = r(t * nv, 2.0);
        let s0 = r(nv * hdk * hdv, 0.1);
        let decay: Vec<f32> = r(nv, 1.0).iter().map(|v| -(v.abs() + 0.1)).collect();
        let dt = r(nv, 1.0);
        let w = r(hdv, 1.0).iter().map(|v| 1.0 + 0.5 * v).collect::<Vec<f32>>();
        for (tiled, sig) in [(false, true), (true, false)] {
            let rule = DeltaRule {
                nk,
                nv,
                hdk,
                hdv,
                tiled,
                decay_coef: decay.clone(),
                dt_bias: dt.clone(),
            };
            let mut s_cpu = s0.clone();
            let mut o_cpu = crate::kernels::zeros(t * vd);
            rule.run(&mut s_cpu, &c, &b, &a, t, Some(&mut o_cpu));
            let mut ba = crate::kernels::zeros(t * 2 * nv);
            for (ti, row) in ba.chunks_mut(2 * nv).enumerate() {
                row[..nv].copy_from_slice(&b[ti * nv..(ti + 1) * nv]);
                row[nv..].copy_from_slice(&a[ti * nv..(ti + 1) * nv]);
            }
            let mut s_gpu = s0.clone();
            let mut o_gpu = crate::kernels::zeros(t * vd);
            let mut job = crate::gpu::GdnJob {
                c: &c,
                ba: &ba,
                state: &mut s_gpu,
                out: &mut o_gpu,
                t,
                nk,
                nv,
                hdk,
                hdv,
                tiled,
                decay_coef: &decay,
                dt_bias: &dt,
            };
            #[cfg(not(any(target_os = "macos", target_os = "ios")))]
            {
                for bad in [0, 1, t - 1, usize::MAX] {
                    job.t = bad;
                    assert!(!be.gdn_rule(&mut job));
                    assert_eq!(job.state, s0);
                }
                job.t = t;
            }
            assert!(be.gdn_rule(&mut job));
            #[cfg(not(any(target_os = "macos", target_os = "ios")))]
            for (a, b) in s_cpu.iter().chain(&o_cpu).zip(s_gpu.iter().chain(&o_gpu)) {
                assert_eq!(a.to_bits(), b.to_bits());
            }
            gated_norm(&mut o_cpu, &z, &w, 1e-6, sig, false);
            gated_norm(&mut o_gpu, &z, &w, 1e-6, sig, false);
            close(&o_gpu, &o_cpu, 1e-4);
            close(&s_gpu, &s_cpu, 1e-4);
        }
    }

    /// `Backend::attention_cached` against the CPU attention, dense and over QSA selections.
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    #[test]
    fn attention_cached_matches_cpu() {
        let Ok(be) = crate::metal::MetalBackend::new() else { return };
        let (nh, nkv, hd, start, t) = (8, 2, 256, 300, 40);
        let mut sd = 9u64;
        let mut cache = LayerCache::new(nkv, hd);
        let len = start + t;
        let k: Vec<f32> = (0..len * nkv * hd).map(|_| lcg(&mut sd)).collect();
        let v: Vec<f32> = (0..len * nkv * hd).map(|_| lcg(&mut sd)).collect();
        cache.push(&k, &v, len);
        let q: Vec<f32> = (0..t * nh * hd).map(|_| 0.1 * lcg(&mut sd)).collect();
        // Every other token over a selection: a few blocks of 4 and its tail.
        let sel: Vec<Option<Vec<u32>>> = (0..t)
            .map(|i| {
                let p = (start + i) as u32;
                (i % 2 == 1).then(|| {
                    (0..p / 4)
                        .filter(|b| b % 3 == 0)
                        .flat_map(|b| 4 * b..4 * b + 4)
                        .chain(p / 4 * 4..=p)
                        .collect()
                })
            })
            .collect();
        for sel in [None, Some(&sel[..])] {
            let mut cpu = crate::kernels::zeros(t * nh * hd);
            match sel {
                Some(s) => crate::qwen4exp::attention_sel(&q, &cache, nh, t, start, s, &mut cpu),
                None => attention(&q, &cache, nh, t, start, None, &mut cpu),
            }
            let mut gpu = crate::kernels::zeros(t * nh * hd);
            let (kc, vc) = cache.data();
            assert!(be.attention_cached(&mut crate::gpu::AttnJob {
                q: &q,
                k: kc,
                v: vc,
                start,
                t,
                nh,
                nkv,
                hd,
                sel,
                out: &mut gpu,
            }));
            close(&gpu, &cpu, 1e-5);
        }
    }
}
