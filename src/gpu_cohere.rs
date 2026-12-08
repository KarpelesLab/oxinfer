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

pub trait Session: Send {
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
