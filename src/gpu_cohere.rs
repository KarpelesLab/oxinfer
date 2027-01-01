//! Whole Cohere Transcribe 2 encoder passes on an accelerator: the model describes its encoder
//! once per call ([`Encoder`]), the backend runs every conformer layer over the subsampled
//! positions with the activations kept on the device, and only the encoder output (and the block
//! outputs the alignment heads read) comes back ([`Session::encode`]).
//!
//! The layout is `crate::cohere_asr`'s: per layer half a SwiGLU feed-forward, self-attention
//! (per-head RMSNorm of the queries and keys, rotate-half RoPE, no mask), the convolution module
//! (pointwise to `2 d`, GLU, depthwise convolution over time, batch norm as a scale and a shift,
//! SiLU, pointwise), the other half feed-forward; RMSNorms before each, a final RMSNorm.

pub use super::whisper::Lin;

/// A SwiGLU feed-forward (`down(silu(gate x) * up x)`, the biases in the [`Lin`]s).
pub struct Ffn<'a> {
    pub gate: Lin<'a>,
    pub up: Lin<'a>,
    pub down: Lin<'a>,
}

pub struct Layer<'a> {
    pub norm_ff1: &'a [f32],
    pub ff1: Ffn<'a>,
    pub norm_att: &'a [f32],
    pub q: Lin<'a>,
    pub k: Lin<'a>,
    pub v: Lin<'a>,
    /// `[head_dim]` RMSNorm weights of the query and key heads.
    pub q_norm: &'a [f32],
    pub k_norm: &'a [f32],
    pub o: Lin<'a>,
    pub norm_conv: &'a [f32],
    /// `[2 d, d]`: the GLU's value rows then its gate rows.
    pub pw1: Lin<'a>,
    /// `[d, kernel]` depthwise weights and the optional bias.
    pub dw: &'a [f32],
    pub dw_b: Option<&'a [f32]>,
    pub bn_scale: &'a [f32],
    pub bn_shift: &'a [f32],
    pub pw2: Lin<'a>,
    pub norm_ff2: &'a [f32],
    pub ff2: Ffn<'a>,
}

pub struct Encoder<'a> {
    pub d: usize,
    pub heads: usize,
    pub head_dim: usize,
    pub inter: usize,
    /// The depthwise convolution's kernel (odd).
    pub kernel: usize,
    pub eps: f32,
    /// The feed-forwards' residual scale (0.5).
    pub ff_scale: f32,
    /// RoPE's inverse frequencies (`head_dim / 2`).
    pub inv_freq: &'a [f32],
    pub layers: Vec<Layer<'a>>,
    pub out_norm: &'a [f32],
}

/// A depthwise convolution, then a biased pointwise projection and SiLU.
pub struct SubStage<'a> {
    pub dw: &'a [f32],
    pub dw_bias: &'a [f32],
    pub pointwise: Lin<'a>,
}

/// Subsampling input and weights. Each spatial convolution uses stride two and
/// same padding. Filter layouts are `[channels, kernel, kernel]`.
pub struct Subsampler<'a> {
    /// Only the audio's valid frames, `[frames, mels]`.
    pub features: &'a [f32],
    pub mels: usize,
    pub kernel: usize,
    pub conv: &'a [f32],
    pub conv_bias: &'a [f32],
    pub stages: Vec<SubStage<'a>>,
    /// The last channel-major frequency rows projected to the encoder width.
    pub out: Lin<'a>,
}

pub trait Session: Send {
    /// Whether to prepare the device copies of subsampling weights.
    fn subsamples(&self) -> bool {
        false
    }

    /// Like [`Self::encode`], starting from normalized features. If this
    /// returns false the caller can still offer the subsampled rows.
    fn encode_features(
        &mut self,
        _m: &Encoder,
        _sub: &Subsampler,
        _taps: &[usize],
        _out: &mut Vec<f32>,
        _tap_out: &mut Vec<(usize, Vec<f32>)>,
    ) -> bool {
        false
    }

    /// Runs every layer over the `n` subsampled positions `x` (`[n, d]`): the final-normed output
    /// into `out` (`[n, d]`) and, for each block index of `taps`, that block's output before the
    /// final norm into `tap_out` (in the order of `taps`). False when the device declined or
    /// failed (the caller runs the per-op path).
    fn encode(
        &mut self,
        m: &Encoder,
        x: &[f32],
        n: usize,
        taps: &[usize],
        out: &mut Vec<f32>,
        tap_out: &mut Vec<(usize, Vec<f32>)>,
    ) -> bool;
}

/// The decoder's layers (`crate::cohere_asr`'s): RMSNorms before the self-attention (per-head
/// RMSNorm and rotate-half RoPE of the queries and keys, grouped key heads), the cross-attention
/// (per-head RMSNorm of the queries; the keys, normed, and values made once per sequence) and the
/// SwiGLU feed-forward; no biases.
pub struct DecLayer<'a> {
    pub self_norm: &'a [f32],
    pub q: Lin<'a>,
    pub k: Lin<'a>,
    pub v: Lin<'a>,
    pub o: Lin<'a>,
    pub q_norm: &'a [f32],
    pub k_norm: &'a [f32],
    pub cross_norm: &'a [f32],
    pub cq: Lin<'a>,
    pub co: Lin<'a>,
    pub cq_norm: &'a [f32],
    pub ffn_norm: &'a [f32],
    pub ffn: Ffn<'a>,
}

pub struct Decoder<'a> {
    pub d: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub inter: usize,
    pub vocab: usize,
    pub eps: f32,
    pub layers: Vec<DecLayer<'a>>,
    /// The final RMSNorm's weights.
    pub norm: &'a [f32],
    /// The output projection (`[vocab, d]`).
    pub head: Lin<'a>,
}

/// The encoder bridge and each decoder layer's cross-attention projections.
/// The bridge maps encoder rows to decoder width, with no bias.
pub struct Cross<'a> {
    pub bridge: Lin<'a>,
    pub layers: Vec<CrossLayer<'a>>,
}

pub struct CrossLayer<'a> {
    pub k: Lin<'a>,
    pub v: Lin<'a>,
    /// The key RMSNorm's weights, one per head dimension.
    pub norm: &'a [f32],
}

/// Decoder steps on the device for several sequences at once (the chunks of a recording): each
/// step feeds one token to each of some of the sequences, at its next position.
pub trait DecSession: Send {
    /// Starts `cross.len()` sequences (slot `i` of later steps: per layer the cross-attention's
    /// keys and values over its `ns[i]` encoder positions, `[ns[i], d]` rows each, the keys
    /// normed), their self-attention caches empty with room for `max_len` positions. False when
    /// the device declined.
    fn start(&mut self, m: &Decoder, cross: &[Vec<(Vec<f32>, Vec<f32>)>], ns: &[usize], max_len: usize) -> bool;
    /// Whether to offer this session the encoder rows directly. Avoids
    /// preparing extra device weights on backends that use [`Self::start`].
    fn projects_cross(&self) -> bool {
        false
    }

    /// As [`Self::start`], projecting keys and values directly into the cache from
    /// the encoder states (`[ns[i], cross.bridge.n_in]` per sequence). False
    /// lets the caller use the ordinary per-operation projections instead.
    fn start_encoded(&mut self, _m: &Decoder, _cross: &Cross, _states: &[&[f32]], _ns: &[usize], _max_len: usize) -> bool {
        false
    }

    /// One step: row `j` is `x[j]` (`[d]`, the token's embedding) of sequence `slots[j]` at its
    /// next position and rotate-half RoPE rows `cos[j]` / `sin[j]` (`[head_dim / 2]` each; no
    /// slot twice); with `logits`, every row's (`[rows, vocab]`).
    fn step(&mut self, m: &Decoder, slots: &[usize], x: &[f32], cos: &[f32], sin: &[f32], logits: Option<&mut [f32]>) -> bool;
}
