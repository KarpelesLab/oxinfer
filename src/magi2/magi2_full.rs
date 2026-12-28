//! MAGI-2 (full, `sand-ai/MAGI-2`): what differs from the preview's layout. See docs/magi2.md
//! for what is read from the model card and the weight index, and what is inferred.

use crate::minimax_h3::dit::DLin;
use crate::safetensors::ModelFiles;
use anyhow::{Result, bail};

/// One half's fused mHC weights: the `[2n + n^2, n C]` projection and the pre, post and mixing
/// biases.
pub(crate) type FusedHalf<'a> = (DLin<'a>, Vec<f32>, Vec<f32>, Vec<f32>);

/// The norm weights and both halves of a layer's fused mHC (`mhc_attn.*`, `mhc_mlp.*`).
pub(crate) fn load_mhc_fused<'a>(
    files: &'a ModelFiles,
    p: &str,
    n: usize,
    c: usize,
    nm: usize,
) -> Result<(Vec<f32>, FusedHalf<'a>, FusedHalf<'a>)> {
    let _ = (files, n, c, nm);
    bail!("{p}: MAGI-2's fused mHC layout is not supported yet")
}
