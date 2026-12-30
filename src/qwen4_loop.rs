//! Looped Qwen4 (recurrent depth): the loop adapter of `sliderforthewin/Looped-Qwen4-35B-A3B`
//! (the `looped-qwen4-exp-v1` checkpoint of `jasontitus/loopedqwen-next`, MIT) over an unchanged
//! Qwen4-35B-A3B ([`crate::qwen4exp`]).
//!
//! The base's layers `core_start..core_end` (12..28: four blocks of three Gated DeltaNet layers and
//! one QSA layer) run `T` times per token; the prelude before them (the n-gram embedding included)
//! and the coda after them run once. With `A` the residual streams entering the core (`[hc, h]`
//! per token, the anchor) and `S` the streams leaving it in the previous pass (`S_0` after the
//! first, plain pass), each extra pass `p = 1..T-1` starts from the workspace entry
//!
//! ```text
//! ns = rmsnorm_s(S) (1 + w_s), na = rmsnorm_s(A) (1 + w_a)        per stream s
//! d  = B (A_r [ns ; na])                                         rank 128
//! x  = A + tanh(gs) (rms_match(ns, A) - A) + tanh(gm) rms_match(d, A)
//! ```
//!
//! and before each mixer layer (15, 19, 23, 27, the QSA layers) runs the cross-pass mixer, from
//! the same `S` (`mixer_source = core_exit`):
//!
//! ```text
//! d = B_l (A_l rmsnorm_s(S) (1 + w_l)),   x = (1 + tanh(dk)) x + tanh(g) rms_match(d, x)
//! ```
//!
//! `rms_match(u, r) = u sqrt(mean r^2 + eps) / sqrt(mean u^2 + eps)` per stream of 2048 (`eps`
//! 1e-6): the v4 form (`delta_rms_match`, `s_hat_mode = rms_match`). The gates are per element,
//! `g = g_base + g_pass[p_eff] + g_rem[r_eff]` with `p_eff = p - 1`, `r_eff = T - 1 - p`, both
//! clamped to `max_trained_passes - 2` (so depths past the trained 3 reuse the last slots). The
//! coda reads the last pass's exit, optionally pushed away from `S_0` first (LoopCD-Hidden,
//! `rms_match(S + w (S - S_0), S)` per stream; off by default). The checkpoint's LoRA pairs are
//! all zero (its `B` matrices: checked at load), so the layers run the base weights in every pass.
//!
//! Each pass keeps its own caches: an extra pass's layers have KV caches, indexer keys and Gated
//! DeltaNet states of their own (`crate::qwen::QwenSession` slots after the base layers'), as the
//! trainer runs every pass over the whole sequence and the authors' vLLM plugin allocates a cache
//! per pass and layer (`loop_pass_{p}.layers.{l}`).
//!
//! The bundle read is the canonical f32 checkpoint (`ckpt_best.safetensors` + `ckpt_best.json`):
//! the trainer's parameters as trained, folded here for any depth. The repository's other bundles
//! are derived from it for one depth each (`loop/`, `sushi/`, `mlx/`: bf16 projections, gates
//! pre-folded for T = 2 or 3, the `sushi/` ones with the tanh folded in); they are not read.

use crate::config::QwenConfig;
use crate::kernels::{dot, for_chunks};
use crate::model::Lin;
use anyhow::{Context, Result, bail};
use std::path::{Path, PathBuf};

/// The adapter's repository.
pub const REPO: &str = "sliderforthewin/Looped-Qwen4-35B-A3B";
/// The base model a bare [`REPO`] (or `REPO:QUANT`) model reference runs on.
pub const BASE_GGUF: &str = "unsloth/Qwen4-35B-A3B-GGUF";
/// The base's quantization when the reference names none.
pub const DEFAULT_QUANT: &str = "UD-Q4_K_M";
/// The canonical checkpoint and its metadata.
pub const CKPT: &str = "ckpt_best.safetensors";
pub const META: &str = "ckpt_best.json";
/// The adapter's RMS epsilon (`loop_math.RMS_EPS`).
pub const EPS: f32 = 1e-6;

/// How to run the loop ([`LoopAdapter::load`]).
#[derive(Clone, Debug, Default, PartialEq)]
#[non_exhaustive]
pub struct LoopOptions {
    /// Passes over the core (`T`; 1 is the base model). None: the checkpoint's `num_passes` (3).
    pub depth: Option<usize>,
    /// LoopCD-Hidden's `omega` (None: the checkpoint's, 0 = off).
    pub cd_omega: Option<f32>,
}

/// The base model of a model reference naming the adapter's repository (`REPO` or `REPO:QUANT`):
/// unsloth's GGUF of that quantization ([`DEFAULT_QUANT`] when none). None for other references.
pub fn base_of(spec: &str) -> Option<String> {
    let (repo, quant) = match spec.split_once(':') {
        Some((r, q)) => (r, q),
        None => (spec, DEFAULT_QUANT),
    };
    (repo.eq_ignore_ascii_case(REPO) && !quant.is_empty()).then(|| format!("{BASE_GGUF}:{quant}"))
}

/// The loop adapter a model reference implies (see [`base_of`]).
pub fn adapter_of(spec: &str) -> Option<String> {
    base_of(spec).map(|_| REPO.to_string())
}

/// The checkpoint file of an adapter reference: a `.safetensors` file, a folder holding
/// [`CKPT`], or (with the `hf` feature) a repository id of which [`CKPT`] and [`META`] are fetched.
pub fn resolve(spec: &str, cache_dir: Option<&Path>) -> Result<PathBuf> {
    let p = Path::new(spec);
    if p.is_file() {
        return Ok(p.to_path_buf());
    }
    if p.is_dir() {
        let f = p.join(CKPT);
        if f.is_file() {
            return Ok(f);
        }
        if p.join("loop_adapter_mlx.safetensors").is_file() {
            bail!(
                "{}: a loop sidecar pre-folded for one depth (loop_adapter_mlx.*); give the repository's canonical {CKPT} (with {META})",
                p.display()
            );
        }
        bail!("{}: no {CKPT} there", p.display());
    }
    #[cfg(feature = "hf")]
    {
        let dir = crate::hf::resolve_files(spec, &[CKPT, META], cache_dir)?;
        let f = dir.join(CKPT);
        if f.is_file() {
            return Ok(f);
        }
        bail!("{spec}: the repository has no {CKPT}");
    }
    #[cfg(not(feature = "hf"))]
    {
        let _ = cache_dir;
        bail!("{spec}: not a file or folder (built without the `hf` feature, so repo ids cannot be fetched)")
    }
}

/// The workspace entry's weights.
pub(crate) struct Entry {
    /// `[hc * h]` each, as applied (`1 + w`).
    pub norm_s: Vec<f32>,
    pub norm_a: Vec<f32>,
    /// `[rank, 2 hc h]` (input: `[ns ; na]`), f32.
    pub a: Vec<f32>,
    /// `[hc h, rank]`, f32.
    pub b: Vec<f32>,
    /// The same as device weights.
    pub a_lin: Lin<'static>,
    pub b_lin: Lin<'static>,
}

/// One cross-pass mixer's weights (before layer `layer`).
pub(crate) struct Mixer {
    pub layer: usize,
    pub norm: Vec<f32>,
    /// `[rank, hc h]` and `[hc h, rank]`, f32.
    pub a: Vec<f32>,
    pub b: Vec<f32>,
    pub a_lin: Lin<'static>,
    pub b_lin: Lin<'static>,
}

/// The gates of one extra pass, folded for the depth (see [`blend`]).
pub(crate) struct Pass {
    /// `[1 - tanh(gs) | tanh(gs) | tanh(gm)]`, `3 hc h`.
    pub entry: Vec<f32>,
    /// Per mixer, `[1 + tanh(dk) | tanh(g)]`, `2 hc h`.
    pub mixers: Vec<Vec<f32>>,
}

/// A loop adapter folded for one depth.
pub struct LoopAdapter {
    pub core_start: usize,
    pub core_end: usize,
    /// Passes over the core.
    pub depth: usize,
    /// Most passes the checkpoint allows (`max_passes`) and was trained at (`max_trained_passes`).
    pub max_passes: usize,
    pub max_trained_passes: usize,
    pub rank: usize,
    pub(crate) hc: usize,
    pub(crate) h: usize,
    pub(crate) entry: Entry,
    pub(crate) mixers: Vec<Mixer>,
    /// Pass `p` (1-based) is `passes[p - 1]`.
    pub(crate) passes: Vec<Pass>,
    /// LoopCD-Hidden: omega, against the first pass's exit (else the previous one's), and its
    /// [`blend`] coefficients (`[0 | 1]`).
    pub(crate) cd: Option<(f32, bool, Vec<f32>)>,
    pub source: PathBuf,
    /// Metadata and weights the model's session fingerprint must distinguish.
    pub(crate) snapshot_asset: (Option<u64>, Vec<u64>),
}

fn f32_lin(w: &[f32], n_out: usize, n_in: usize) -> Result<Lin<'static>> {
    let mut bytes = crate::quant::PageVec::<u8>::zeroed(w.len() * 4);
    for (o, v) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(w) {
        *o = v.to_le_bytes();
    }
    Ok(Lin::gguf(crate::ggml::GgufMatrix::new(
        crate::ggml::GgmlType::F32,
        bytes.into(),
        n_out,
        n_in,
    )?))
}

impl LoopAdapter {
    /// Loads the canonical checkpoint `path` (its metadata beside it, `.json`) for the Qwen4
    /// model of `cfg`, folded for the depth of `opts`.
    pub fn load(path: &Path, cfg: &QwenConfig, opts: &LoopOptions) -> Result<Self> {
        let meta_path = path.with_extension("json");
        let bytes = std::fs::read(&meta_path).with_context(|| meta_path.display().to_string())?;
        let meta: serde_json::Value = serde_json::from_slice(&bytes).with_context(|| meta_path.display().to_string())?;
        if meta["format"].as_str() != Some("looped-qwen4-exp-v1") {
            bail!(
                "{}: format {:?}, expected \"looped-qwen4-exp-v1\" (the canonical {CKPT})",
                meta_path.display(),
                meta["format"]
            );
        }
        let lc = &meta["loop_config"];
        let us = |k: &str| -> Result<usize> {
            lc[k]
                .as_u64()
                .map(|v| v as usize)
                .with_context(|| format!("{}: loop_config.{k} missing", meta_path.display()))
        };
        let st = |k: &str| lc[k].as_str().unwrap_or("");
        let (core_start, core_end, hc, h) = (us("core_start")?, us("core_end")?, us("hc_count")?, us("hidden_size")?);
        let (max_passes, max_trained) = (us("max_passes")?, us("max_trained_passes")?);
        if !cfg.is_exp() || cfg.hc_count != hc || cfg.hidden_size != h {
            bail!(
                "the loop adapter is for a Qwen4 model of {hc} streams of {h} (this one: {} of {})",
                cfg.hc_count,
                cfg.hidden_size
            );
        }
        if core_start == 0 || core_start >= core_end || core_end > cfg.num_hidden_layers {
            bail!(
                "loop core {core_start}..{core_end} outside the model's {} layers",
                cfg.num_hidden_layers
            );
        }
        if let Some(&ple) = cfg.ple_layer_ids.first()
            && ple > core_start
        {
            bail!(
                "the n-gram embedding (before layer {}) is inside the loop core {core_start}..{core_end}",
                ple - 1
            );
        }
        // The forms run here (the checkpoint's): others are refused rather than misread.
        let checks = [
            (st("s_hat_mode") == "rms_match", "s_hat_mode rms_match"),
            (st("mixer_source") == "core_exit", "mixer_source core_exit"),
            (lc["delta_rms_match"].as_bool() == Some(true), "delta_rms_match"),
            (lc["per_pass_conditioning"].as_bool() != Some(false), "per-pass conditioning"),
            (st("loop_cd_rms_mode") == "per_stream", "loop_cd_rms_mode per_stream"),
            (lc["loop_cd_rms_match"].as_bool() != Some(false), "loop_cd_rms_match"),
        ];
        for (ok, what) in checks {
            if !ok {
                bail!("{}: only the v4 loop ({what}) is supported", meta_path.display());
            }
        }
        let depth = opts.depth.unwrap_or(us("num_passes")?);
        if depth == 0 || depth > max_passes {
            bail!("loop depth {depth}: 1 to {max_passes} for this adapter");
        }
        let omega = opts.cd_omega.unwrap_or(lc["loop_cd_omega"].as_f64().unwrap_or(0.0) as f32);
        if omega != 0.0 && core_end >= cfg.num_hidden_layers {
            bail!("LoopCD-Hidden applies before the layers after the loop core, and there are none");
        }
        let cd_first = match st("loop_cd_ref") {
            "" | "first" => true,
            "prev" => false,
            r => bail!("loop_cd_ref {r:?}"),
        };

        let files = crate::safetensors::ModelFiles::open_file(path, true)?;
        let w = hc * h;
        let get = |name: &str, shape: &[usize]| -> Result<Vec<f32>> {
            let info = files.info(name).with_context(|| format!("{}: missing {name}", path.display()))?;
            if info.shape != shape {
                bail!("{}: {name} has shape {:?}, expected {shape:?}", path.display(), info.shape);
            }
            files.f32(name)
        };
        // Every LoRA B must be zero: the layers then run their base weights in every pass.
        for name in files.names() {
            if name.ends_with(".lora_b") && files.f32(name)?.iter().any(|&v| v != 0.0) {
                bail!(
                    "{}: {name} is not zero; loop adapters with layer LoRA updates are not supported",
                    path.display()
                );
            }
        }
        let one_plus = |v: Vec<f32>| -> Vec<f32> { v.into_iter().map(|x| 1.0 + x).collect() };
        let ea = files.info("workspace_entry.entry_a").context("missing workspace_entry.entry_a")?;
        let rank = ea.shape[0];
        let entry_a = get("workspace_entry.entry_a", &[rank, 2 * w])?;
        let entry_b = get("workspace_entry.entry_b", &[w, rank])?;
        let entry = Entry {
            norm_s: one_plus(get("workspace_entry.norm_s.weight", &[hc, h])?),
            norm_a: one_plus(get("workspace_entry.norm_a.weight", &[hc, h])?),
            a_lin: f32_lin(&entry_a, rank, 2 * w)?,
            b_lin: f32_lin(&entry_b, w, rank)?,
            a: entry_a,
            b: entry_b,
        };
        let mixer_layers: Vec<usize> = lc["mixer_layers"]
            .as_array()
            .context("loop_config.mixer_layers")?
            .iter()
            .map(|v| v.as_u64().map(|v| v as usize).context("mixer layer"))
            .collect::<Result<_>>()?;
        let mut mixers = Vec::new();
        for &l in &mixer_layers {
            if !(core_start..core_end).contains(&l) {
                bail!("mixer layer {l} outside the core {core_start}..{core_end}");
            }
            let p = format!("cross_pass_mixers.{l}.");
            let mr = files.info(&format!("{p}mix_a")).context("mixer")?.shape[0];
            let a = get(&format!("{p}mix_a"), &[mr, w])?;
            let b = get(&format!("{p}mix_b"), &[w, mr])?;
            if mr != rank {
                bail!("mixer {l} of rank {mr}, the entry's {rank}: one rank is supported");
            }
            mixers.push(Mixer {
                layer: l,
                norm: one_plus(get(&format!("{p}norm.weight"), &[hc, h])?),
                a_lin: f32_lin(&a, mr, w)?,
                b_lin: f32_lin(&b, w, mr)?,
                a,
                b,
            });
        }
        // Gates: base + pass[p_eff] + rem[r_eff] (`LoopNextConfig.pass_indices`).
        let n_slots = max_passes - 1;
        let cap = max_trained.saturating_sub(2).min(n_slots.saturating_sub(1));
        let gate = |base: &str, pass: &str, rem: &str, pe: usize, re: usize| -> Result<Vec<f32>> {
            let b = get(base, &[hc, h])?;
            let ps = get(pass, &[n_slots, hc, h])?;
            let rs = get(rem, &[n_slots, hc, h])?;
            Ok((0..w).map(|i| b[i] + ps[pe * w + i] + rs[re * w + i]).collect())
        };
        let mut passes = Vec::new();
        for p in 1..depth {
            let (pe, re) = ((p - 1).min(cap), (depth - 1 - p).min(cap));
            let we = "workspace_entry.";
            let gs = gate(
                &format!("{we}g_state_base"),
                &format!("{we}g_state_pass"),
                &format!("{we}g_state_rem"),
                pe,
                re,
            )?;
            let gm = gate(
                &format!("{we}g_mix_base"),
                &format!("{we}g_mix_pass"),
                &format!("{we}g_mix_rem"),
                pe,
                re,
            )?;
            let mut e = Vec::with_capacity(3 * w);
            e.extend(gs.iter().map(|v| 1.0 - v.tanh()));
            e.extend(gs.iter().map(|v| v.tanh()));
            e.extend(gm.iter().map(|v| v.tanh()));
            let mut ms = Vec::new();
            for m in &mixers {
                let q = format!("cross_pass_mixers.{}.", m.layer);
                let g = gate(&format!("{q}gamma"), &format!("{q}gamma_pass"), &format!("{q}gamma_rem"), pe, re)?;
                let dk = gate(
                    &format!("{q}delta_kappa"),
                    &format!("{q}dkappa_pass"),
                    &format!("{q}dkappa_rem"),
                    pe,
                    re,
                )?;
                let mut c = Vec::with_capacity(2 * w);
                c.extend(dk.iter().map(|v| 1.0 + v.tanh()));
                c.extend(g.iter().map(|v| v.tanh()));
                ms.push(c);
            }
            passes.push(Pass { entry: e, mixers: ms });
        }
        let cd = (omega != 0.0 && depth > 1).then(|| {
            let mut c = vec![0f32; 2 * w];
            c[w..].fill(1.0);
            (omega, cd_first, c)
        });
        Ok(LoopAdapter {
            core_start,
            core_end,
            depth,
            max_passes,
            max_trained_passes: max_trained,
            rank,
            hc,
            h,
            entry,
            mixers,
            passes,
            cd,
            source: path.to_path_buf(),
            snapshot_asset: (Some(crate::snapshot::hash_fast(&bytes)), files.snapshot_shards()?),
        })
    }

    /// Layers of the core.
    pub fn core_len(&self) -> usize {
        self.core_end - self.core_start
    }

    /// The layers the cross-pass mixers come before, in the order [`Self::mix`] numbers them.
    pub fn mixer_layers(&self) -> Vec<usize> {
        self.mixers.iter().map(|m| m.layer).collect()
    }

    /// LoopCD-Hidden's omega (0: off).
    pub fn cd_omega(&self) -> f32 {
        self.cd.as_ref().map_or(0.0, |c| c.0)
    }

    /// The cache slot of layer `l` in pass `p` (`n_layers` base slots first, then the core's
    /// layers of each extra pass).
    pub fn slot(&self, n_layers: usize, p: usize, l: usize) -> usize {
        if p == 0 {
            l
        } else {
            n_layers + (p - 1) * self.core_len() + (l - self.core_start)
        }
    }

    /// The layer each slot runs ([`Self::slot`]).
    pub fn slot_layers(&self, n_layers: usize) -> Vec<usize> {
        let mut v: Vec<usize> = (0..n_layers).collect();
        for _ in 1..self.depth {
            v.extend(self.core_start..self.core_end);
        }
        v
    }

    /// The order layers run in, as `(pass, layer)`: the prelude and the core's first pass, the
    /// core's extra passes, the coda.
    pub fn schedule(&self, n_layers: usize) -> Vec<(usize, usize)> {
        let mut v: Vec<(usize, usize)> = (0..self.core_end).map(|l| (0, l)).collect();
        for p in 1..self.depth {
            v.extend((self.core_start..self.core_end).map(|l| (p, l)));
        }
        v.extend((self.core_end..n_layers).map(|l| (0, l)));
        v
    }

    /// The index of the mixer before layer `l`, if any.
    pub fn mixer_at(&self, l: usize) -> Option<usize> {
        self.mixers.iter().position(|m| m.layer == l)
    }

    /// The workspace entry of pass `p` for `t` tokens: the anchors `a` and the previous pass's
    /// exits `s` (`[t, hc h]` each) into `x`.
    pub fn entry(&self, p: usize, a: &[f32], s: &[f32], t: usize, x: &mut [f32]) {
        let w = self.hc * self.h;
        let mut cat = vec![0f32; t * 2 * w];
        for_chunks(&mut cat, 2 * w, t > 1, |ti, row| {
            grouped(&s[ti * w..(ti + 1) * w], &self.entry.norm_s, self.h, &mut row[..w]);
            grouped(&a[ti * w..(ti + 1) * w], &self.entry.norm_a, self.h, &mut row[w..]);
        });
        let d = low_rank(&self.entry.a, &self.entry.b, &cat, t, 2 * w, self.rank, w);
        let coef = &self.passes[p - 1].entry;
        for_chunks(x, w, t > 1, |ti, row| {
            let r = ti * w..(ti + 1) * w;
            blend(&a[r.clone()], Some(&cat[ti * 2 * w..ti * 2 * w + w]), &d[r], coef, self.h, row);
        });
    }

    /// Mixer `mi` of pass `p` on the streams `x` from the previous pass's exits `s`.
    pub fn mix(&self, p: usize, mi: usize, x: &mut [f32], s: &[f32], t: usize) {
        let w = self.hc * self.h;
        let m = &self.mixers[mi];
        let mut u = vec![0f32; t * w];
        for_chunks(&mut u, w, t > 1, |ti, row| grouped(&s[ti * w..(ti + 1) * w], &m.norm, self.h, row));
        let d = low_rank(&m.a, &m.b, &u, t, w, self.rank, w);
        let coef = &self.passes[p - 1].mixers[mi];
        let x0 = x.to_vec();
        for_chunks(x, w, t > 1, |ti, row| {
            let r = ti * w..(ti + 1) * w;
            blend(&x0[r.clone()], None, &d[r], coef, self.h, row);
        });
    }

    /// LoopCD-Hidden on the last pass's exits `x` against `r` (the first pass's or the
    /// previous one's).
    pub fn loop_cd(&self, x: &mut [f32], r: &[f32], t: usize) {
        let Some((omega, _, coef)) = &self.cd else { return };
        let w = self.hc * self.h;
        let e: Vec<f32> = x.iter().zip(r).map(|(&m, &q)| m + omega * (m - q)).collect();
        let x0 = x.to_vec();
        for_chunks(x, w, t > 1, |ti, row| {
            let rg = ti * w..(ti + 1) * w;
            blend(&x0[rg.clone()], None, &e[rg], coef, self.h, row);
        });
    }

    /// Whether LoopCD-Hidden compares against the first pass's exit.
    pub fn cd_first(&self) -> bool {
        self.cd.as_ref().is_some_and(|c| c.1)
    }
}

/// `sqrt(mean x^2 + eps)`, accumulated in f64.
fn rms(x: &[f32]) -> f32 {
    ((x.iter().map(|&v| v as f64 * v as f64).sum::<f64>() / x.len() as f64) as f32 + EPS).sqrt()
}

/// RMSNorm of each stream of `h` of `x` (`eps` [`EPS`]) times `w`.
fn grouped(x: &[f32], w: &[f32], h: usize, out: &mut [f32]) {
    for ((xs, ws), os) in x.chunks(h).zip(w.chunks(h)).zip(out.chunks_mut(h)) {
        let r = 1.0 / rms(xs);
        for ((o, &v), &g) in os.iter_mut().zip(xs).zip(ws) {
            *o = v * r * g;
        }
    }
}

/// `B (A x)` for `t` rows of `n_in` (`A` `[rank, n_in]`, `B` `[n_out, rank]`), in f32.
fn low_rank(a: &[f32], b: &[f32], x: &[f32], t: usize, n_in: usize, rank: usize, n_out: usize) -> Vec<f32> {
    let mut lo = vec![0f32; t * rank];
    for_chunks(&mut lo, rank, t > 1, |ti, row| {
        let xr = &x[ti * n_in..(ti + 1) * n_in];
        for (k, o) in row.iter_mut().enumerate() {
            *o = dot(&a[k * n_in..(k + 1) * n_in], xr);
        }
    });
    let mut out = vec![0f32; t * n_out];
    for_chunks(&mut out, n_out, true, |ti, row| {
        let l = &lo[ti * rank..(ti + 1) * rank];
        for (o, br) in row.iter_mut().zip(b.chunks(rank)) {
            *o = dot(br, l);
        }
    });
    out
}

/// One token's loop blend (the device op `crate::gpu::decode::Op::LoopBlend`): per stream `s` of
/// `n`, `out = ca a + cu u rms(a_s) / rms(u_s) + cv v rms(a_s) / rms(v_s)` with `coef` `[ca | cu |
/// cv]` (`[ca | cv]` without `u`).
pub(crate) fn blend(a: &[f32], u: Option<&[f32]>, v: &[f32], coef: &[f32], n: usize, out: &mut [f32]) {
    let w = a.len();
    for s in 0..w / n {
        let r = s * n..(s + 1) * n;
        let ra = rms(&a[r.clone()]);
        let fu = u.map(|u| ra / rms(&u[r.clone()]));
        let fv = ra / rms(&v[r.clone()]);
        for i in r {
            let mut o = coef[i] * a[i];
            if let (Some(u), Some(fu)) = (u, fu) {
                o += coef[w + i] * u[i] * fu;
            }
            let cv = if u.is_some() { coef[2 * w + i] } else { coef[w + i] };
            out[i] = o + cv * v[i] * fv;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The adapter's repository as a model reference: unsloth's GGUF of the base, of the quant
    /// it names (UD-Q4_K_M by default), with the adapter; other references are left alone.
    #[test]
    fn model_reference() {
        assert_eq!(base_of(REPO).as_deref(), Some("unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M"));
        assert_eq!(
            base_of("sliderforthewin/looped-qwen4-35b-a3b:UD-Q4_K_XL").as_deref(),
            Some("unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL")
        );
        assert_eq!(adapter_of(REPO).as_deref(), Some(REPO));
        for other in [
            "unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M",
            "Qwen/Qwen4-35B-A3B",
            "sliderforthewin/Other",
            REPO_COLON_EMPTY,
        ] {
            assert_eq!(base_of(other), None, "{other}");
        }
        // The server: its base with the adapter as an option, under the reference's name.
        #[cfg(feature = "server")]
        {
            let s = crate::server::ModelSpec::parse(&format!("{REPO}:UD-Q4_K_XL,loop_depth=2")).unwrap();
            assert_eq!(s.id, format!("{REPO}:UD-Q4_K_XL"));
            assert_eq!(s.source, "unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL");
            assert_eq!(s.option("loop"), Some(REPO));
            assert_eq!(s.option("loop_depth"), Some("2"));
        }
    }

    const REPO_COLON_EMPTY: &str = "sliderforthewin/Looped-Qwen4-35B-A3B:";

    /// The blend's two forms, against the formula.
    #[test]
    fn blend_forms() {
        let (n, hc) = (4usize, 2usize);
        let w = n * hc;
        let v = |k: f32| -> Vec<f32> { (0..w).map(|i| ((i as f32 + k) * 0.7).sin() * (1.0 + k)).collect() };
        let (a, u, d) = (v(0.0), v(1.0), v(2.0));
        let rms = |x: &[f32]| ((x.iter().map(|&y| (y * y) as f64).sum::<f64>() / x.len() as f64) as f32 + EPS).sqrt();
        let coef: Vec<f32> = (0..3 * w).map(|i| 0.1 + 0.01 * i as f32).collect();
        let mut out = vec![0f32; w];
        blend(&a, Some(&u), &d, &coef, n, &mut out);
        for s in 0..hc {
            let r = s * n..(s + 1) * n;
            let (ra, ru, rd) = (rms(&a[r.clone()]), rms(&u[r.clone()]), rms(&d[r.clone()]));
            for i in r {
                let want = coef[i] * a[i] + coef[w + i] * u[i] * ra / ru + coef[2 * w + i] * d[i] * ra / rd;
                assert!((out[i] - want).abs() < 1e-5, "{i}: {} {want}", out[i]);
            }
        }
        blend(&a, None, &d, &coef[..2 * w], n, &mut out);
        for s in 0..hc {
            let r = s * n..(s + 1) * n;
            let (ra, rd) = (rms(&a[r.clone()]), rms(&d[r.clone()]));
            for i in r {
                let want = coef[i] * a[i] + coef[w + i] * d[i] * ra / rd;
                assert!((out[i] - want).abs() < 1e-5, "{i}: {} {want}", out[i]);
            }
        }
    }
}
