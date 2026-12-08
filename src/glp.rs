//! GLP vectors (GGUF Layer Projection, the format of weightless: <https://weightle.ss/>, spec
//! `docs/spec/GLP.md` of <https://github.com/msuiche/weightless>): per-layer directions in a
//! llama.cpp control-vector container (`direction.N`, F32, `n_embd` long) whose metadata says
//! what to do with them. `glp.mode = project` removes the component along each direction,
//! `h <- h - alpha (h . d) d`, which is not what an additive control vector does (`h <- h + v`):
//! read as one, such a file pushes every token along the direction instead. So the operation
//! travels with the data and this reader refuses what it does not implement rather than apply
//! it some other way.
//!
//! What is implemented, as [`crate::intervene::Glp`] entries of an intervention spec:
//! - `glp.mode`: `project`, and `add` (the default without the key: a plain llama.cpp control
//!   vector);
//! - `glp.spec_version` 1 to 3; rank-k files (`direction.N.j`, `glp.rank`, a verified
//!   orthonormal basis, `h <- h - sum_j alpha_j (h . d_j) d_j`), `glp.dir_scales` and
//!   `glp.layer_scales` (version 2 and later);
//! - `glp.hook_point`: `residual_stream_post_layer` (layer N's output, residual point
//!   `2N + 2`; the default), `attn_out_pre_residual` and `ffn_out_pre_residual` (the attention
//!   or MLP block's write alone, as [`crate::intervene::Heretic`] edits it). The hyper-connection
//!   fold site `hc_fold_pre_engram` (DeepSeek V4.1) is refused: no model here hooks it;
//! - `glp.layer_ids_zero_based` is checked against the tensor names, `glp.content_sha256`
//!   against the tensor bytes (a mismatch is a note, as in weightless's own audit), and a
//!   `glp.derived_at` other than the hook point is a note.
//!
//! The directions are applied as written (unit norm is the writer's contract, and the
//! reference readers do not renormalize); `alpha` never goes into the data.

use anyhow::{Context, Result, bail};
use std::collections::BTreeMap;
use std::path::Path;

/// What a file's directions do (`glp.mode`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Mode {
    /// `h <- h + alpha v` (llama.cpp's control vectors).
    Add,
    /// `h <- h - alpha (h . d) d`.
    Project,
}

/// Where a file's directions apply (`glp.hook_point`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Hook {
    /// `residual_stream_post_layer`: the residual after layer N (its output).
    ResidualPostLayer,
    /// `attn_out_pre_residual`: what layer N's attention block adds to the residual.
    AttnOut,
    /// `ffn_out_pre_residual`: what layer N's MLP / MoE block adds to the residual.
    FfnOut,
}

impl Hook {
    pub fn key(self) -> &'static str {
        match self {
            Hook::ResidualPostLayer => "residual_stream_post_layer",
            Hook::AttnOut => "attn_out_pre_residual",
            Hook::FfnOut => "ffn_out_pre_residual",
        }
    }
}

/// A GLP file, checked against the spec (not yet against a model: [`GlpFile::check_model`]).
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct GlpFile {
    pub mode: Mode,
    pub hook: Hook,
    /// `glp.spec_version` (1 for a file without `glp.*` keys).
    pub spec_version: u32,
    /// `glp.alpha_default`.
    pub alpha_default: Option<f32>,
    /// Directions per layer (`glp.rank`).
    pub rank: usize,
    /// Layer -> its `rank` directions (`direction.N`, then `direction.N.1`, ...).
    pub layers: BTreeMap<usize, Vec<Vec<f32>>>,
    /// `glp.dir_scales`: one multiplier per direction.
    pub dir_scales: Vec<f32>,
    /// `glp.layer_scales`: multipliers by layer (1 for the others).
    pub layer_scales: BTreeMap<usize, f32>,
    /// `general.base_model.0.name` (and `.version`, the commit), when the file says.
    pub base_model: Option<String>,
    /// Things worth telling the user that do not stop the file from applying.
    pub notes: Vec<String>,
}

fn meta_str<'a>(h: &'a crate::gguf::Header, k: &str) -> Option<&'a str> {
    h.meta.get(k).and_then(|v| v.as_str())
}

/// A number, written as one or as a string (`"1.0"`: some writers store every key as a string).
fn meta_num(h: &crate::gguf::Header, k: &str) -> Result<Option<f64>> {
    let Some(v) = h.meta.get(k) else { return Ok(None) };
    if let Some(x) = v.as_f64() {
        return Ok(Some(x));
    }
    match v.as_str().map(str::trim) {
        Some("") => Ok(None),
        Some(s) => s.parse::<f64>().map(Some).with_context(|| format!("{k}: {s:?} is not a number")),
        None => bail!("{k}: expected a number"),
    }
}

fn meta_bool(h: &crate::gguf::Header, k: &str) -> bool {
    match h.meta.get(k) {
        Some(crate::gguf::Value::Bool(b)) => *b,
        Some(v) => v.as_u64() == Some(1) || v.as_str().is_some_and(|s| matches!(s.trim(), "true" | "True" | "1")),
        None => false,
    }
}

/// `direction.N` -> (N, 0), `direction.N.j` -> (N, j).
fn direction_name(name: &str) -> Option<Result<(usize, usize)>> {
    let rest = name.strip_prefix("direction.")?;
    let (n, j) = rest.split_once('.').unwrap_or((rest, "0"));
    Some(match (n.parse(), j.parse()) {
        (Ok(n), Ok(j)) => Ok((n, j)),
        _ => Err(anyhow::anyhow!("malformed tensor name {name:?} (direction.N or direction.N.j)")),
    })
}

/// Whether a parsed GGUF header carries a GLP projection (or anything else a plain additive
/// reader would get wrong: rank > 1). Readers of additive vectors refuse those.
pub(crate) fn not_additive(h: &crate::gguf::Header) -> Option<String> {
    if let Some(m) = meta_str(h, "glp.mode")
        && m != "add"
    {
        return Some(format!("glp.mode = {m}"));
    }
    if h.meta.keys().any(|k| k.starts_with("dspark.")) && !h.meta.keys().any(|k| k.starts_with("glp.")) {
        return Some("a pre-GLP build (dspark.* keys)".into());
    }
    match meta_num(h, "glp.rank") {
        Ok(Some(r)) if r != 1.0 => Some(format!("glp.rank = {r}")),
        _ => None,
    }
}

impl GlpFile {
    /// Reads and checks a GLP (or plain llama.cpp control-vector) GGUF file.
    pub fn read(path: &Path) -> Result<GlpFile> {
        let bytes = std::fs::read(path).with_context(|| format!("{}", path.display()))?;
        Self::parse(&bytes).with_context(|| format!("{}", path.display()))
    }

    /// [`GlpFile::read`] of the file's bytes.
    pub fn parse(bytes: &[u8]) -> Result<GlpFile> {
        if !bytes.starts_with(b"GGUF") {
            bail!("not a GGUF file (a GLP vector is a GGUF control vector)");
        }
        let h = crate::gguf::parse_header(bytes, bytes.len())?;
        let mut notes = Vec::new();
        let any_glp = h.meta.keys().any(|k| k.starts_with("glp."));
        if !any_glp && h.meta.keys().any(|k| k.starts_with("dspark.")) {
            bail!("dspark.* keys without glp.* ones: a pre-GLP internal build; re-export or download it again");
        }
        let mode = match meta_str(&h, "glp.mode") {
            None if h.meta.contains_key("glp.mode") => bail!("glp.mode: expected a string"),
            None | Some("add") => Mode::Add,
            Some("project") => Mode::Project,
            Some(m) => bail!("glp.mode = {m:?}: not implemented here (add, project); refusing the file"),
        };
        let spec_version = match meta_num(&h, "glp.spec_version")? {
            None if any_glp && h.meta.contains_key("glp.mode") => {
                bail!("glp.mode without glp.spec_version; refusing the file")
            }
            None => 1,
            Some(v) if v == v.trunc() && (1.0..=3.0).contains(&v) => v as u32,
            Some(v) => bail!("glp.spec_version = {v}: not implemented here (1 to 3); refusing the file"),
        };
        let hook_key = meta_str(&h, "glp.hook_point");
        let hook = match hook_key {
            None | Some("residual_stream_post_layer") => Hook::ResidualPostLayer,
            Some("attn_out_pre_residual") => Hook::AttnOut,
            Some("ffn_out_pre_residual") => Hook::FfnOut,
            Some("hc_fold_pre_engram") => bail!(
                "glp.hook_point = hc_fold_pre_engram: the hyper-connection fold of DeepSeek V4.1 with its attention \
                 writer, which no model here hooks; refusing the file"
            ),
            Some(k) => bail!("glp.hook_point = {k:?}: not a hook point applied here; refusing the file"),
        };
        if let Some(d) = meta_str(&h, "glp.derived_at")
            && d != hook.key()
        {
            notes.push(format!(
                "a transferred vector: derived at {d}, applied at {} (its alpha belongs to the latter)",
                hook.key()
            ));
        }
        let alpha_default = meta_num(&h, "glp.alpha_default")?.map(|a| a as f32);
        if alpha_default.is_some_and(|a| !a.is_finite()) {
            bail!("glp.alpha_default is not finite");
        }
        let rank_declared = match meta_num(&h, "glp.rank")? {
            None => 1,
            Some(r) if r == r.trunc() && r >= 1.0 => r as usize,
            Some(r) => bail!("glp.rank = {r}: expected 1 or more"),
        };
        let scaled = h.meta.contains_key("glp.dir_scales") || h.meta.contains_key("glp.layer_scales");
        if spec_version < 2 && (rank_declared != 1 || scaled) {
            bail!("glp.rank > 1, glp.dir_scales and glp.layer_scales need glp.spec_version 2 (the file says 1); refusing the file");
        }

        // The directions, by layer and index.
        let mut grouped: BTreeMap<usize, BTreeMap<usize, Vec<f32>>> = BTreeMap::new();
        let mut hashed: Vec<((usize, usize), &[u8])> = Vec::new();
        let mut width = None;
        for t in &h.tensors {
            let Some(id) = direction_name(&t.name) else { continue };
            let (n, j) = id?;
            let raw = bytes.get(t.start..t.end).context("a tensor past the end of the file")?;
            let v: Vec<f32> = match t.ggml_type {
                0 => raw.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect(),
                1 if any_glp => bail!("{}: F16 (GLP directions are F32)", t.name),
                1 => raw
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|c| half::f16::from_le_bytes(*c).to_f32())
                    .collect(),
                k => bail!("{}: ggml type {k} (expected F32)", t.name),
            };
            if t.ne.iter().filter(|&&d| d != 1).count() > 1 {
                bail!("{}: not a vector ({:?})", t.name, t.ne);
            }
            if !v.iter().all(|x| x.is_finite()) || v.iter().all(|&x| x == 0.0) {
                bail!("{}: zero or not finite", t.name);
            }
            if *width.get_or_insert(v.len()) != v.len() {
                bail!("{}: {} values, other directions have {}", t.name, v.len(), width.unwrap());
            }
            if n == 0 && hook != Hook::ResidualPostLayer {
                bail!("direction.0 at {}: only residual_stream_post_layer can express layer 0", hook.key());
            }
            if grouped.entry(n).or_default().insert(j, v).is_some() {
                bail!("{}: twice in the file", t.name);
            }
            hashed.push(((n, j), raw));
        }
        if grouped.is_empty() {
            bail!("no direction.N tensors");
        }
        let mut layers = BTreeMap::new();
        for (n, js) in grouped {
            if !js.keys().copied().eq(0..js.len()) {
                bail!(
                    "layer {n}: directions {:?} are not 0..k-1 (a partial subspace)",
                    js.keys().collect::<Vec<_>>()
                );
            }
            if js.len() != rank_declared {
                bail!(
                    "layer {n} has {} direction(s), glp.rank says {rank_declared}; refusing the file",
                    js.len()
                );
            }
            layers.insert(n, js.into_values().collect::<Vec<_>>());
        }
        let rank = rank_declared;
        if rank > 1 {
            if mode == Mode::Add {
                bail!("an additive file of rank {rank}: not defined by the spec");
            }
            if !meta_bool(&h, "glp.orthonormal") {
                bail!("rank {rank} without glp.orthonormal = true: per-direction alphas only commute on an orthonormal basis");
            }
            for (n, basis) in &layers {
                for (i, a) in basis.iter().enumerate() {
                    for (j, b) in basis.iter().enumerate() {
                        let g = crate::kernels::dot(a, b) - if i == j { 1.0 } else { 0.0 };
                        if g.abs() > 1e-3 {
                            bail!("layer {n}: the basis is not orthonormal (|G - I| = {:.4} at {i},{j})", g.abs());
                        }
                    }
                }
            }
        }
        if let Some(ids) = meta_str(&h, "glp.layer_ids_zero_based").filter(|s| !s.trim().is_empty()) {
            let mut want = ids
                .split(',')
                .filter(|s| !s.trim().is_empty())
                .map(|s| s.trim().parse::<usize>())
                .collect::<std::result::Result<Vec<_>, _>>()
                .with_context(|| format!("glp.layer_ids_zero_based {ids:?}: not a list of layers"))?;
            want.sort_unstable();
            if !want.iter().eq(layers.keys()) {
                bail!(
                    "glp.layer_ids_zero_based ({ids}) does not match the direction tensors' layers ({:?}): a broken \
                     exporter, which would steer other layers than measured; refusing the file",
                    layers.keys().collect::<Vec<_>>()
                );
            }
        }
        let dir_scales = match meta_str(&h, "glp.dir_scales") {
            Some(s) => {
                let v = s
                    .split(',')
                    .map(|x| x.trim().parse::<f32>())
                    .collect::<std::result::Result<Vec<_>, _>>()
                    .with_context(|| format!("glp.dir_scales {s:?}"))?;
                if v.len() != rank {
                    bail!("glp.dir_scales has {} values for rank {rank}", v.len());
                }
                v
            }
            None => vec![1.0; rank],
        };
        let mut layer_scales = BTreeMap::new();
        if let Some(s) = meta_str(&h, "glp.layer_scales") {
            for pair in s.split(',').filter(|p| !p.trim().is_empty()) {
                let (l, m) = pair
                    .split_once(':')
                    .with_context(|| format!("glp.layer_scales {s:?}: expected L:m pairs"))?;
                let l = l.trim().parse::<usize>().with_context(|| format!("glp.layer_scales {s:?}"))?;
                let m = m.trim().parse::<f32>().with_context(|| format!("glp.layer_scales {s:?}"))?;
                layer_scales.insert(l, m);
            }
        }
        if let Some(want) = meta_str(&h, "glp.content_sha256") {
            match content_sha256(&mut hashed) {
                Some(got) if !got.eq_ignore_ascii_case(want.trim()) => notes.push(format!(
                    "glp.content_sha256 does not match the directions (the file says {}…, they hash to {}…)",
                    &want[..want.len().min(16)],
                    &got[..16]
                )),
                _ => {}
            }
        }
        let base_model = meta_str(&h, "general.base_model.0.name").map(|n| match meta_str(&h, "general.base_model.0.version") {
            Some(v) => format!("{n} @ {v}"),
            None => n.to_string(),
        });
        Ok(GlpFile {
            mode,
            hook,
            spec_version,
            alpha_default,
            rank,
            layers,
            dir_scales,
            layer_scales,
            base_model,
            notes,
        })
    }

    /// The strength of each direction of `layer`: `alpha` (default `glp.alpha_default`, else 1)
    /// times `glp.dir_scales[j]` times `glp.layer_scales[layer]`.
    pub fn alphas(&self, layer: usize, alpha: Option<f32>) -> Vec<f32> {
        let base = alpha.or(self.alpha_default).unwrap_or(1.0);
        let l = self.layer_scales.get(&layer).copied().unwrap_or(1.0);
        self.dir_scales.iter().map(|s| base * s * l).collect()
    }

    /// Checks the directions against a model of `n_layers` layers of width `hidden`.
    pub fn check_model(&self, n_layers: usize, hidden: usize) -> Result<()> {
        let (&last, basis) = self.layers.last_key_value().context("no directions")?;
        if basis[0].len() != hidden {
            bail!("the directions have {} values, the model's hidden size is {hidden}", basis[0].len());
        }
        if last >= n_layers {
            bail!("direction.{last} is past the model's {n_layers} layers");
        }
        Ok(())
    }
}

/// weightless's `glp.content_sha256`: SHA-256 of the direction tensors' bytes in (layer,
/// direction) order. None without a SHA-256 in the build.
#[allow(unused_variables)]
fn content_sha256(t: &mut [((usize, usize), &[u8])]) -> Option<String> {
    #[cfg(any(feature = "hf", feature = "server", feature = "fhe"))]
    {
        use purecrypto::hash::{Digest, Sha256};
        t.sort_by_key(|(k, _)| *k);
        let mut h = Sha256::new();
        for (_, raw) in t.iter() {
            h.update(raw);
        }
        return Some(h.finalize().iter().map(|b| format!("{b:02x}")).collect());
    }
    #[allow(unreachable_code)]
    None
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// A GGUF v3 file of string metadata and 1-D F32 tensors (weightless's test writer).
    pub(crate) fn write(meta: &[(&str, &str)], tensors: &[(&str, Vec<f32>)]) -> Vec<u8> {
        let s = |b: &mut Vec<u8>, x: &str| {
            b.extend_from_slice(&(x.len() as u64).to_le_bytes());
            b.extend_from_slice(x.as_bytes());
        };
        let mut b = b"GGUF".to_vec();
        b.extend_from_slice(&3u32.to_le_bytes());
        b.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        b.extend_from_slice(&(meta.len() as u64).to_le_bytes());
        for (k, v) in meta {
            s(&mut b, k);
            b.extend_from_slice(&8u32.to_le_bytes());
            s(&mut b, v);
        }
        let mut off = 0u64;
        for (name, v) in tensors {
            s(&mut b, name);
            b.extend_from_slice(&1u32.to_le_bytes());
            b.extend_from_slice(&(v.len() as u64).to_le_bytes());
            b.extend_from_slice(&0u32.to_le_bytes());
            b.extend_from_slice(&off.to_le_bytes());
            off += (v.len() as u64 * 4).next_multiple_of(32);
        }
        b.resize(b.len().next_multiple_of(32), 0);
        for (_, v) in tensors {
            for x in v {
                b.extend_from_slice(&x.to_le_bytes());
            }
            b.resize(b.len().next_multiple_of(32), 0);
        }
        b
    }

    pub(crate) fn project_meta(layers: &str, alpha: &str) -> Vec<(&'static str, String)> {
        vec![
            ("glp.mode", "project".into()),
            ("glp.hook_point", "residual_stream_post_layer".into()),
            ("glp.spec_version", "1".into()),
            ("glp.alpha_default", alpha.into()),
            ("glp.layer_ids_zero_based", layers.into()),
        ]
    }

    fn parse(meta: &[(&str, String)], tensors: &[(&str, Vec<f32>)]) -> Result<GlpFile> {
        let m: Vec<(&str, &str)> = meta.iter().map(|(k, v)| (*k, v.as_str())).collect();
        GlpFile::parse(&write(&m, tensors))
    }

    fn with(meta: &[(&'static str, String)], k: &'static str, v: &str) -> Vec<(&'static str, String)> {
        let mut m: Vec<_> = meta.iter().filter(|(x, _)| *x != k).cloned().collect();
        m.push((k, v.into()));
        m
    }

    #[test]
    fn reads_and_gates() {
        let d = |a: f32| vec![a, 0.0, 0.0, 1.0];
        let t = [("direction.1", d(0.0)), ("direction.2", d(1.0))];
        let meta = project_meta("1,2", "2.5");
        let f = parse(&meta, &t).unwrap();
        assert_eq!(
            (f.mode, f.hook, f.rank, f.spec_version),
            (Mode::Project, Hook::ResidualPostLayer, 1, 1)
        );
        assert_eq!(f.layers.keys().copied().collect::<Vec<_>>(), [1, 2]);
        assert_eq!(f.alphas(2, None), [2.5]);
        assert_eq!(f.alphas(2, Some(4.0)), [4.0]);
        assert!(f.check_model(3, 4).is_ok());
        assert!(f.check_model(2, 4).is_err(), "direction.2 past 2 layers");
        assert!(f.check_model(3, 5).is_err(), "width");

        // A plain llama.cpp control vector: additive.
        let f = parse(&[], &t).unwrap();
        assert_eq!(f.mode, Mode::Add);
        // Refusals.
        let bad = |m: &[(&str, String)], t: &[(&str, Vec<f32>)], why: &str| {
            let e = format!("{:#}", parse(m, t).unwrap_err());
            assert!(e.contains(why), "{e}");
        };
        bad(&with(&meta, "glp.mode", "ablate"), &t, "glp.mode");
        bad(&with(&meta, "glp.spec_version", "4"), &t, "spec_version");
        bad(&with(&meta, "glp.hook_point", "somewhere"), &t, "hook_point");
        bad(&with(&meta, "glp.hook_point", "hc_fold_pre_engram"), &t, "hc_fold_pre_engram");
        bad(&with(&meta, "glp.layer_ids_zero_based", "2,3"), &t, "layer_ids_zero_based");
        bad(&with(&meta, "glp.rank", "2"), &t, "spec_version 2");
        bad(&with(&meta, "glp.layer_scales", "1:2"), &t, "spec_version 2");
        let m0 = with(
            &with(&meta, "glp.hook_point", "ffn_out_pre_residual"),
            "glp.layer_ids_zero_based",
            "0,2",
        );
        bad(&m0, &[("direction.0", d(0.0)), ("direction.2", d(1.0))], "direction.0");
        bad(&meta, &[("direction.1", d(0.0)), ("direction.2", vec![1.0; 3])], "values");
        bad(&meta, &[("direction.1", vec![0.0; 4]), ("direction.2", d(1.0))], "zero");
        bad(&meta, &[("direction.x", d(0.0))], "malformed");
        bad(&[("dspark.mode", "project".into())], &t, "pre-GLP");
        // direction.0 at the residual is layer 0's output.
        let m0 = with(&meta, "glp.layer_ids_zero_based", "0,2");
        assert!(parse(&m0, &[("direction.0", d(0.0)), ("direction.2", d(1.0))]).is_ok());
        // A transferred vector is a note.
        let f = parse(&with(&meta, "glp.derived_at", "ffn_out_pre_residual"), &t).unwrap();
        assert!(f.notes[0].contains("transferred"), "{:?}", f.notes);
    }

    #[test]
    fn rank_k_and_scales() {
        let s = std::f32::consts::FRAC_1_SQRT_2;
        let meta: Vec<(&str, String)> = vec![
            ("glp.mode", "project".into()),
            ("glp.spec_version", "2".into()),
            ("glp.rank", "2".into()),
            ("glp.orthonormal", "true".into()),
            ("glp.alpha_default", "2".into()),
            ("glp.dir_scales", "1,0.5".into()),
            ("glp.layer_scales", "3:1.5".into()),
        ];
        let t = [
            ("direction.3", vec![s, s, 0.0]),
            ("direction.3.1", vec![s, -s, 0.0]),
            ("direction.4", vec![0.0, 0.0, 1.0]),
            ("direction.4.1", vec![1.0, 0.0, 0.0]),
        ];
        let f = parse(&meta, &t).unwrap();
        assert_eq!(f.rank, 2);
        assert_eq!(f.layers[&3].len(), 2);
        assert_eq!(f.alphas(3, None), [3.0, 1.5]);
        assert_eq!(f.alphas(4, None), [2.0, 1.0]);
        let e = format!("{:#}", parse(&with(&meta, "glp.orthonormal", "false"), &t).unwrap_err());
        assert!(e.contains("orthonormal"), "{e}");
        let mut skew = t.to_vec();
        skew[1].1 = vec![1.0, 0.0, 0.0];
        let e = format!("{:#}", parse(&meta, &skew).unwrap_err());
        assert!(e.contains("not orthonormal"), "{e}");
        let e = format!("{:#}", parse(&meta, &t[..3]).unwrap_err());
        assert!(e.contains("glp.rank"), "{e}");
    }

    #[cfg(any(feature = "hf", feature = "server", feature = "fhe"))]
    #[test]
    fn content_hash() {
        use purecrypto::hash::{Digest, Sha256};
        let (a, b) = (vec![1.0f32, 0.0], vec![0.0f32, 1.0]);
        let mut h = Sha256::new();
        for x in a.iter().chain(&b) {
            h.update(&x.to_le_bytes());
        }
        let good: String = h.finalize().iter().map(|b| format!("{b:02x}")).collect();
        // Written out of order: the hash runs over (layer, direction) order.
        let t = [("direction.2", b.clone()), ("direction.1", a.clone())];
        let meta = with(&project_meta("1,2", "1"), "glp.content_sha256", &good);
        assert!(parse(&meta, &t).unwrap().notes.is_empty());
        let meta = with(&meta, "glp.content_sha256", &"0".repeat(64));
        assert!(parse(&meta, &t).unwrap().notes[0].contains("content_sha256"));
    }
}
