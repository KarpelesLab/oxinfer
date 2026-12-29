//! The preview transformer as a whole-pass device session sees it ([`Session`], CUDA's in
//! `cuda_magi2.rs`): the layers' weights (the dense projections' device copies, the routed
//! experts' device state, the norms, mHC and routing constants on the host, uploaded once) and a
//! pass's inputs (each modality's input rows in modality order, the diffusion time's rows, the
//! permutation to token order, the packed sequences' bounds, the rotary tables). The session
//! embeds the rows, runs every layer with the activations on the device and the output heads,
//! and hands back the velocities (modality order).

use crate::gpu::DeviceWeight;
use crate::gpu::dit::Lin;

/// One half (attention or MLP) of a layer's hyper-connection.
pub struct MhcHalf<'a> {
    /// `[sets][n C][2n + n^2]` (`x @ phi`): one set, or one per modality.
    pub phi: &'a [f32],
    pub sets: usize,
    /// `alpha_{pre,post,res}` times the `1 / sqrt(n C)` of the coefficients.
    pub alpha: [f32; 3],
    /// The pre, post and mixing biases (`n`, `n`, `n x n`).
    pub bias: Vec<f32>,
}

/// A layer's hyper-connection: the norm of the streams (`nm` sets of `n C`, empty: no weights)
/// and its two halves.
pub struct Mhc<'a> {
    pub norm: &'a [f32],
    pub attn: MhcHalf<'a>,
    pub mlp: MhcHalf<'a>,
}

/// The attention sublayer: one projection per modality (or one), the gate per query head.
pub struct Attn<'a> {
    /// `nm` sets of `hidden`.
    pub pre_norm: &'a [f32],
    pub qkv: Vec<Lin<'a>>,
    pub gate: Vec<Lin<'a>>,
    pub proj: Vec<Lin<'a>>,
    /// `nm` sets of `head_dim`.
    pub q_norm: &'a [f32],
    pub k_norm: &'a [f32],
    /// `[sink tokens, heads]` logits.
    pub sinks: Option<&'a [f32]>,
}

/// The dense SwiGLU (`swiglu7` over interleaved rows, or gate rows then value rows).
pub struct Dense<'a> {
    pub pre_norm: &'a [f32],
    pub up: Vec<Lin<'a>>,
    pub down: Vec<Lin<'a>>,
    pub halves: bool,
}

/// The multi-head MoE: split, routed experts, merge, plus the shared and per-modality experts.
pub struct Moe<'a> {
    /// Three sets of `hidden`.
    pub pre_norm: &'a [f32],
    pub split: Lin<'a>,
    pub merge: Lin<'a>,
    pub shared_up: Lin<'a>,
    pub shared_down: Lin<'a>,
    pub modal_up: Vec<Lin<'a>>,
    pub modal_down: Vec<Lin<'a>>,
    pub halves: bool,
    /// `[heads * experts, d_head]`, and the selection bias (`[heads * experts]`).
    pub router: &'a [f32],
    pub bias: &'a [f32],
    /// The routed experts' device state (`Backend::upload_moe`) and their layers (gate rows
    /// then up rows `[2 d_expert, d_head]`; down `[d_head, d_expert]`), global expert order.
    pub experts: &'a DeviceWeight,
    pub gate_up: &'a [crate::model::Lin<'a>],
    pub down: &'a [crate::model::Lin<'a>],
    pub heads: usize,
    /// Experts per head.
    pub experts_per_head: usize,
    pub top_k: usize,
    pub d_expert: usize,
    pub route_scale: f32,
    pub route_norm: bool,
    pub sigmoid: bool,
}

pub enum Mlp<'a> {
    Dense(Dense<'a>),
    Moe(Box<Moe<'a>>),
}

pub struct Layer<'a> {
    pub attn: Attn<'a>,
    pub mlp: Mlp<'a>,
    pub mhc: Mhc<'a>,
}

/// The pre- and post-adapter's weights, float32.
pub struct Adapters<'a> {
    /// Per modality (video, audio, text): the embedder's `[n C, n_in]` weight, its bias, n_in.
    pub embed: [(&'a [f32], &'a [f32], usize); 3],
    /// Video, audio: the final norm's weights (`n C`; zeros: none), the head's `[n_out, n C]`
    /// weight, n_out.
    pub head: [(&'a [f32], &'a [f32], usize); 2],
}

pub struct Model<'a> {
    pub layers: Vec<Layer<'a>>,
    pub adapters: Adapters<'a>,
    pub streams: usize,
    pub hidden: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    /// Rotated channel pairs per head (the rotary tables' width).
    pub rope_half: usize,
    /// Identifies the weights (the session's constants are made once per key).
    pub key: usize,
    /// Rows per chunk of the row-wise stages (0: the session's default).
    pub chunk: usize,
    /// Attention operands as pairs of halves (about float32) rather than halves.
    pub split_attention: bool,
    /// Entries per tile of the routed experts' grouped GEMMs: 64, 128, or 0 (128 when the
    /// experts average that many).
    pub moe_tile: usize,
}

/// How a pass may run on the device.
#[derive(Clone, Copy, Debug)]
pub struct Opts {
    /// Whether to ask the session at all.
    pub on: bool,
    pub chunk: usize,
    pub split_attention: bool,
    pub moe_tile: usize,
}

impl Opts {
    /// `OXINFER_MAGI2_SESSION=0` (off), `OXINFER_MAGI2_CHUNK=N` (rows per chunk),
    /// `OXINFER_MAGI2_ATTN=split`, `OXINFER_MAGI2_MOE_TILE=64|128`.
    pub fn from_env() -> Self {
        Self {
            on: std::env::var("OXINFER_MAGI2_SESSION").map_or(true, |v| v != "0"),
            chunk: std::env::var("OXINFER_MAGI2_CHUNK").ok().and_then(|v| v.parse().ok()).unwrap_or(0),
            split_attention: std::env::var("OXINFER_MAGI2_ATTN").is_ok_and(|v| v == "split"),
            moe_tile: std::env::var("OXINFER_MAGI2_MOE_TILE")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(0),
        }
    }
}

/// One pass's inputs.
pub struct Input<'a> {
    /// The input rows sorted by modality: the video rows (`n_in` of its embedder each), then the
    /// audio rows, then the text rows.
    pub x: &'a [f32],
    /// `[t, time_channels]` (sorted rows): written over the first channels of the embedded rows
    /// (empty: none).
    pub time: &'a [f32],
    pub time_channels: usize,
    /// Rows per modality (video, audio, text).
    pub counts: [usize; 3],
    /// `perm[i]`: the token at sorted row `i`.
    pub perm: &'a [u32],
    /// The packed sequences' bounds in token order (`cu_seqlens`).
    pub cu: &'a [usize],
    /// The rotary tables of the sorted rows (`[t, rope_half]` each).
    pub cos: &'a [f32],
    pub sin: &'a [f32],
}

/// Whole transformer passes on the device.
pub trait Session: Send {
    /// The velocities (`[t, max head n_out]`, modality order, text rows zero) into `out`; false
    /// when the device declined or failed (the caller runs the host path).
    fn forward(&mut self, m: &Model, x: &Input, out: &mut Vec<f32>) -> bool;
}
