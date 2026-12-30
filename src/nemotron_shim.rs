//! ShimQuant stores complete K or IQ blocks by extending each input row
//! to a multiple of 256 weights. Keep the matrix mapped, and extend the
//! *activation* with zeros instead. In particular, never use the padded
//! width for the residual stream, the convolution or the expert outputs.

use crate::model::{self, Lin, Weight};
use crate::safetensors::ModelFiles;
use anyhow::{Context, Result, ensure};
use std::borrow::Cow;
use std::collections::HashMap;

const PREFIX: &str = "lattice.pad.orig_ne0.";

fn matrix_name(key: &str, layers: usize) -> Result<String> {
    let name = key
        .strip_prefix(PREFIX)
        .with_context(|| format!("unknown ShimQuant metadata {key}"))?;
    let suffix = name.strip_prefix("blk.").and_then(|s| s.split_once('.')).map(|(_, n)| n);
    ensure!(
        matches!(
            suffix,
            Some(
                "ssm_in.weight"
                    | "attn_q.weight"
                    | "attn_k.weight"
                    | "attn_v.weight"
                    | "ffn_up_exps.weight"
                    | "ffn_down_exps.weight"
                    | "ffn_up_shexp.weight"
                    | "ffn_down_shexp.weight"
                    | "ffn_up.weight"
                    | "ffn_down.weight"
            )
        ),
        "unsupported ShimQuant projection {name}"
    );
    super::gguf_name(name, &[], layers)
        .map(|(s, _)| s)
        .with_context(|| format!("unknown ShimQuant matrix {name}"))
}

fn stored_width(cols: usize) -> Result<usize> {
    ensure!(cols > 0 && !cols.is_multiple_of(256), "invalid ShimQuant original width {cols}");
    cols.checked_next_multiple_of(256).context("ShimQuant width overflow")
}

pub(super) fn validate(h: &crate::gguf::Header) -> Result<()> {
    for (key, value) in &h.meta {
        if !key.starts_with("lattice.pad.") {
            continue;
        }
        matrix_name(key, h.n_layers())?;
        let cols = value
            .as_u64()
            .and_then(|n| usize::try_from(n).ok())
            .with_context(|| format!("invalid ShimQuant width in {key}"))?;
        let padded = stored_width(cols)?;
        // Later shards may carry the matrix. Its shape is checked again
        // after all shards have been opened and the model dimensions known.
        if let Some(t) = h.tensors.iter().find(|t| t.name == key[PREFIX.len()..]) {
            ensure!(
                t.ne.first() == Some(&padded),
                "ShimQuant {}: expected {padded} stored columns for {cols} inputs",
                t.name
            );
        }
    }
    Ok(())
}

pub(super) fn widths(files: &ModelFiles, layers: usize) -> Result<HashMap<String, usize>> {
    let mut widths = HashMap::new();
    if files.metadata("format") != Some("gguf") {
        return Ok(widths);
    }
    for (k, v) in files.metadata_with_prefix("lattice.pad.") {
        let name = matrix_name(k, layers)?;
        let cols = v.parse::<usize>().with_context(|| format!("invalid ShimQuant width in {k}"))?;
        let padded = stored_width(cols)?;
        let info = files.info(&name).with_context(|| format!("missing ShimQuant matrix {name}"))?;
        ensure!(
            info.shape.last() == Some(&padded)
                && (info.ggml.is_some() || (info.dtype == "F32" && files.total_bytes() <= super::EXACT_F32_BYTES)),
            "ShimQuant {name}: expected {padded} columns in a GGUF matrix"
        );
        ensure!(
            widths.insert(name.clone(), cols).is_none_or(|old| old == cols),
            "conflicting ShimQuant widths for {name}"
        );
    }
    Ok(widths)
}

impl super::Loader<'_, '_> {
    pub(super) fn input_width(&self, name: &str, expected: usize) -> Result<usize> {
        let Some(&cols) = self.shim.get(name) else { return Ok(expected) };
        ensure!(cols == expected, "ShimQuant {name}: declared {cols} inputs, expected {expected}");
        stored_width(cols)
    }
}

pub(super) fn width(l: &Lin, n: usize) -> usize {
    match &l.w {
        Weight::Gguf(g) => g.n_in,
        _ => n,
    }
}

pub(super) fn input(x: &[f32], n: usize, padded: usize) -> Cow<'_, [f32]> {
    if n == padded {
        return Cow::Borrowed(x);
    }
    assert!(padded > n && x.len().is_multiple_of(n));
    let mut y = vec![0.; x.len() / n * padded];
    for (src, dst) in x.chunks_exact(n).zip(y.chunks_exact_mut(padded)) {
        dst[..n].copy_from_slice(src);
    }
    Cow::Owned(y)
}

pub(super) fn linear(l: &Lin, rows: usize, n: usize, x: &[f32], t: usize, y: &mut [f32]) {
    let cols = width(l, n);
    model::linear(l, rows, cols, &input(x, n, cols), t, y);
}

pub(super) fn linear_multi(jobs: &mut [(&Lin, usize, &mut [f32])], n: usize, x: &[f32], t: usize) {
    let Some(first) = jobs.first() else { return };
    let cols = width(first.0, n);
    if jobs.iter().any(|(l, _, _)| width(l, n) != cols) {
        // A mixed attention projection may store just the queries padded.
        for (l, rows, y) in jobs {
            linear(l, *rows, n, x, t, y);
        }
    } else {
        model::linear_multi(jobs, cols, &input(x, n, cols), t);
    }
}

pub(super) fn linear_grouped(ls: &[&Lin], segs: &[(usize, usize)], rows: usize, n: usize, x: &[f32], y: &mut [f32]) {
    let Some(first) = ls.first() else { return };
    // All experts in a padded group are views of the same stacked tensor.
    let cols = width(first, n);
    debug_assert!(ls.iter().all(|l| width(l, n) == cols));
    model::linear_grouped(ls, segs, rows, cols, &input(x, n, cols), y);
}
