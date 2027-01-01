//! LoRA files merged into the UNet and text-encoder weights at load. Every targeted weight becomes
//! `W + scale * alpha / rank * up @ down` in f32 before it is converted to bf16, so a merged model
//! runs exactly like the base one, on the CPU and on the GPU backends. Rank-stabilized PEFT
//! adapters (`use_rslora`) divide by `sqrt(rank)` instead of `rank`.
//!
//! Two key layouts are read:
//! - kohya / A1111: `lora_unet_<module path with _>.lora_down.weight`, `.lora_up.weight` and
//!   `.alpha`, and `lora_te_text_model_encoder_...` for the text encoder (`lora_te1_` and
//!   `lora_te2_` for SDXL's two). The underscore path is matched against the underscore form of
//!   every weight of the base model, and for the UNet also against its names in the original
//!   (SGM) layout, which kohya's SDXL files use (`lora_unet_input_blocks_4_1_...`).
//! - diffusers / PEFT: `unet.<module>.lora_A.weight` / `.lora_B.weight` (also `.lora.down` /
//!   `.lora.up`, and the older `processor.to_q_lora.down` attention processors), with
//!   `text_encoder.` (and SDXL's `text_encoder_2.`) for the text side.
//!
//! On a convolution (LoCon) the down projection is itself a convolution (`[rank, in, kh, kw]`)
//! and the up projection a 1x1 one (`[out, rank, 1, 1]`), so both flatten to the same product
//! `[out, rank] @ [rank, in * kh * kw]`.

use super::ops::Tensors;
use crate::kernels::{axpy, for_chunks, recycle_local, scratch_local, weighted_values};
use anyhow::{Context, Result, bail};
use std::collections::{BTreeMap, HashMap};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};

/// One LoRA file and the strength it is merged with.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct LoraSpec {
    pub path: PathBuf,
    pub scale: f32,
}

impl LoraSpec {
    pub fn new(path: impl Into<PathBuf>, scale: f32) -> Self {
        Self { path: path.into(), scale }
    }
}

impl LoraSpec {
    /// `FILE[:SCALE]`; the scale defaults to 1.
    pub fn parse(s: &str) -> Result<Self> {
        if let Some((p, v)) = s.rsplit_once(':')
            && !p.is_empty()
            && let Ok(scale) = v.parse::<f32>()
        {
            return Ok(Self {
                path: PathBuf::from(p),
                scale,
            });
        }
        if s.is_empty() {
            bail!("--lora expects FILE[:SCALE]");
        }
        Ok(Self {
            path: PathBuf::from(s),
            scale: 1.0,
        })
    }
}

/// The model a LoRA module patches.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[non_exhaustive]
pub enum Part {
    Unet,
    Text,
    /// SDXL's second text encoder.
    Text2,
}

impl Part {
    /// The component's name in a diffusers file (key prefix, metadata section).
    fn section(self) -> &'static str {
        match self {
            Part::Unet => "unet",
            Part::Text => "text_encoder",
            Part::Text2 => "text_encoder_2",
        }
    }
}

#[derive(Clone, Copy)]
enum Role {
    Down,
    Up,
    Alpha,
}

/// Key suffixes, longest first where one ends another.
const SUFFIXES: [(&str, Role); 13] = [
    (".lora_down.weight", Role::Down),
    (".lora_up.weight", Role::Up),
    (".lora_A.default.weight", Role::Down),
    (".lora_B.default.weight", Role::Up),
    (".lora_A.weight", Role::Down),
    (".lora_B.weight", Role::Up),
    (".lora_linear_layer.down.weight", Role::Down),
    (".lora_linear_layer.up.weight", Role::Up),
    (".lora.down.weight", Role::Down),
    (".lora.up.weight", Role::Up),
    // Attention processors of older diffusers files: `attn1.processor.to_q_lora.down.weight`.
    ("_lora.down.weight", Role::Down),
    ("_lora.up.weight", Role::Up),
    (".alpha", Role::Alpha),
];

/// One low-rank pair of a LoRA file.
#[derive(Default)]
struct Module {
    file: usize,
    /// The original key prefix, for messages.
    key: String,
    down: Option<String>,
    up: Option<String>,
    alpha: Option<String>,
    /// The alpha from a PEFT `lora_adapter_metadata` header, for files without `.alpha` keys.
    meta_alpha: Option<f32>,
    rank_stabilized: bool,
    /// 0 not looked up yet, 1 matches nothing, 2 tied to a base weight.
    state: AtomicU8,
    applied: AtomicBool,
}

impl Module {
    fn strength(&self, scale: f32, rank: usize, alpha: Option<f32>) -> f32 {
        let rank = rank as f32;
        let alpha = alpha.or(self.meta_alpha).unwrap_or(rank);
        scale * alpha / if self.rank_stabilized { rank.sqrt() } else { rank }
    }
}

struct File {
    t: Tensors,
    scale: f32,
    name: String,
}

/// The LoRA files of a pipeline, parsed into modules that are not yet tied to a weight.
pub struct Loras {
    files: Vec<File>,
    modules: Vec<Module>,
    /// (part, module path, kohya underscore form) per module.
    targets: Vec<(Part, String, bool)>,
    /// Keys that are not low-rank pairs (LoHa, LoKr, DoRA scales, full diffs, ...), per file.
    unsupported: Vec<Vec<String>>,
}

/// The base model's module path for a key prefix: the part it patches, the path, and whether it
/// is kohya's underscore form.
fn target(prefix: &str) -> (Part, String, bool) {
    for (p, part) in [
        ("lora_unet_", Part::Unet),
        ("lora_te_", Part::Text),
        ("lora_te1_", Part::Text),
        ("lora_te2_", Part::Text2),
    ] {
        if let Some(rest) = prefix.strip_prefix(p) {
            return (part, rest.to_string(), true);
        }
    }
    let (part, path) = if let Some(r) = prefix.strip_prefix("unet.") {
        (Part::Unet, r)
    } else if let Some(r) = prefix.strip_prefix("text_encoder.") {
        (Part::Text, r)
    } else if let Some(r) = prefix.strip_prefix("text_encoder_2.") {
        (Part::Text2, r)
    } else {
        (Part::Unet, prefix)
    };
    // `attn1.processor.to_out` -> `attn1.to_out.0`, `attn1.processor.to_q` -> `attn1.to_q`.
    let path = match path.split_once(".processor.") {
        Some((a, "to_out")) => format!("{a}.to_out.0"),
        Some((a, b)) => format!("{a}.{b}"),
        None => path.to_string(),
    };
    (part, path, false)
}

/// Read PEFT settings for each component of one file. Diffusers headers use flattened
/// keys (`unet.lora_alpha`) or nested objects (`{"unet":{"lora_alpha":...}}`).
fn peft_metadata(meta: &serde_json::Value, modules: &mut [Module], targets: &[(Part, String, bool)]) {
    for part in [Part::Unet, Part::Text, Part::Text2] {
        let section = part.section();
        let get = |k: &str| meta.get(format!("{section}.{k}")).or_else(|| meta.get(section)?.get(k));
        let alpha = get("lora_alpha").and_then(|v| v.as_f64()).map(|a| a as f32);
        let rs = get("use_rslora").and_then(|v| v.as_bool()).unwrap_or(false);
        let patterns = get("alpha_pattern").and_then(|v| v.as_object()).filter(|p| !p.is_empty());
        let mut pending = Vec::new();
        for (m, (p, path, _)) in modules.iter_mut().zip(targets) {
            if *p != part {
                continue;
            }
            m.rank_stabilized = rs;
            if m.alpha.is_none() {
                m.meta_alpha = alpha;
                if patterns.is_some() {
                    pending.push((path, m));
                }
            }
        }
        let Some(patterns) = patterns else { continue };
        // PEFT takes the first matching suffix. Compile each regex once across all layers,
        // then release it before the next one, even for large pattern lists.
        for (pat, v) in patterns {
            if pending.is_empty() {
                break;
            }
            let Ok(re) = regex::Regex::new(&format!(r"^(.*\.)?({pat})$")) else {
                continue;
            };
            pending.retain_mut(|(path, m)| {
                if re.is_match(path) {
                    m.meta_alpha = v.as_f64().map(|a| a as f32);
                    false
                } else {
                    true
                }
            });
        }
    }
}

/// Flatten every dimension after the first, including a LoCon's spatial axes.
/// Check each tensor separately: a valid wide layer can overflow if multiplied
/// by its adapter's rank, even when all three matrices fit in memory.
fn matrix_shape(shape: &[usize]) -> Option<(usize, usize)> {
    let (&rows, dims) = shape.split_first()?;
    let len = dims.iter().try_fold(rows, |n, &d| n.checked_mul(d))?;
    (len != 0).then(|| (rows, len / rows))
}

impl Loras {
    pub fn open(specs: &[LoraSpec]) -> Result<Self> {
        let mut files = Vec::new();
        let mut modules: Vec<Module> = Vec::new();
        let mut targets = Vec::new();
        let mut unsupported = Vec::new();
        for (fi, s) in specs.iter().enumerate() {
            let t = Tensors::open(&s.path).with_context(|| format!("LoRA {}", s.path.display()))?;
            let meta: Option<serde_json::Value> = t.metadata("lora_adapter_metadata").and_then(|m| serde_json::from_str(m).ok());
            let mut by_prefix: BTreeMap<String, Module> = BTreeMap::new();
            let mut odd = Vec::new();
            for k in t.names() {
                let Some((prefix, role)) = SUFFIXES.iter().find_map(|(s, r)| k.strip_suffix(s).map(|p| (p, *r))) else {
                    odd.push(k.clone());
                    continue;
                };
                let m = by_prefix.entry(prefix.to_string()).or_insert_with(|| Module {
                    file: fi,
                    key: prefix.to_string(),
                    ..Default::default()
                });
                let slot = match role {
                    Role::Down => &mut m.down,
                    Role::Up => &mut m.up,
                    Role::Alpha => &mut m.alpha,
                };
                *slot = Some(k.clone());
            }
            let start = modules.len();
            for (prefix, m) in by_prefix {
                if m.down.is_none() || m.up.is_none() {
                    // An alpha without its pair belongs to an unsupported module kind.
                    odd.extend([m.down, m.up, m.alpha].into_iter().flatten());
                    continue;
                }
                targets.push(target(&prefix));
                modules.push(m);
            }
            if let Some(meta) = &meta {
                peft_metadata(meta, &mut modules[start..], &targets[start..]);
            }
            odd.sort();
            unsupported.push(odd);
            files.push(File {
                t,
                scale: s.scale,
                name: s.path.display().to_string(),
            });
        }
        Ok(Self {
            files,
            modules,
            targets,
            unsupported,
        })
    }

    pub fn is_empty(&self) -> bool {
        self.files.is_empty()
    }

    /// Ties the modules of `part` to the weights of `base`; returns the patches to install with
    /// `Tensors::set_lora` (None when nothing targets this part).
    pub fn resolve(self: &Arc<Self>, part: Part, base: &Tensors) -> Result<Option<Patches>> {
        let me = &**self;
        let kohya: HashMap<String, String> = if me.targets.iter().any(|(p, _, k)| *p == part && *k) {
            // The UNet also under its original (SGM) names: kohya's SDXL files use those.
            let sgm = if part == Part::Unet {
                super::xl::sgm_names(base)
            } else {
                Vec::new()
            };
            sgm.into_iter()
                .chain(
                    base.names()
                        .filter_map(|n| n.strip_suffix(".weight"))
                        .map(|m| (m.replace('.', "_"), format!("{m}.weight"))),
                )
                .collect()
        } else {
            HashMap::new()
        };
        let mut by_weight: HashMap<String, Vec<usize>> = HashMap::new();
        for (i, (p, path, k)) in me.targets.iter().enumerate() {
            if *p != part {
                continue;
            }
            let m = &me.modules[i];
            let w = if *k {
                kohya.get(path).cloned()
            } else {
                // Text-encoder keys saved from newer transformers lack the `text_model.` level.
                [format!("{path}.weight"), format!("text_model.{path}.weight")]
                    .into_iter()
                    .find(|w| base.has(w) && (part != Part::Unet || !w.starts_with("text_model.")))
            };
            let Some(w) = w else {
                m.state.store(1, Ordering::Relaxed);
                continue;
            };
            // Shapes must agree with the base weight: a LoRA for another model fails here.
            let f = &me.files[m.file];
            let ws = base.shape(&w)?;
            let (ds, us) = (f.t.shape(m.down.as_ref().unwrap())?, f.t.shape(m.up.as_ref().unwrap())?);
            let ok = matches!(
                (matrix_shape(&ws), matrix_shape(&ds), matrix_shape(&us)),
                (Some((out, cols)), Some((rank, input)), Some((rows, inner)))
                    if out == rows && cols == input && rank == inner
            );
            if !ok {
                bail!(
                    "LoRA {}: {} (down {ds:?}, up {us:?}) does not fit {w} {ws:?}; is it made for another base model?",
                    f.name,
                    m.key
                );
            }
            m.state.store(2, Ordering::Relaxed);
            by_weight.entry(w).or_default().push(i);
        }
        if by_weight.is_empty() {
            return Ok(None);
        }
        Ok(Some(Patches {
            loras: self.clone(),
            by_weight,
        }))
    }

    /// One line per file (`[lora FILE x1: 278 modules merged ...]`); errors when a file matched
    /// nothing at all.
    pub fn report(&self) -> Result<Vec<String>> {
        let mut lines = Vec::new();
        for (fi, f) in self.files.iter().enumerate() {
            let (matched, unmatched): (Vec<usize>, Vec<usize>) = (0..self.modules.len())
                .filter(|&i| self.modules[i].file == fi)
                .partition(|&i| self.modules[i].state.load(Ordering::Relaxed) == 2);
            // Matched but never read by the loaders (a weight the pipeline does not use) counts as
            // skipped.
            let (merged, unread): (Vec<usize>, Vec<usize>) =
                matched.into_iter().partition(|&i| self.modules[i].applied.load(Ordering::Relaxed));
            let count = |part| merged.iter().filter(|&&i| self.targets[i].0 == part).count();
            let text2 = match count(Part::Text2) {
                0 => String::new(),
                n => format!(", text encoder 2 {n}"),
            };
            let mut skipped: Vec<&str> = unmatched.iter().chain(&unread).map(|&i| self.modules[i].key.as_str()).collect();
            skipped.extend(self.unsupported[fi].iter().map(String::as_str));
            if merged.is_empty() {
                let mut names: Vec<&String> = f.t.names().collect();
                names.sort();
                bail!(
                    "LoRA {}: none of its {} keys match this model (e.g. {}); is it for another base model?",
                    f.name,
                    names.len(),
                    names.iter().take(3).map(|s| s.as_str()).collect::<Vec<_>>().join(", ")
                );
            }
            let mut s = format!(
                "[lora {} x{}: {} modules merged (unet {}, text encoder {}{text2})",
                f.name,
                f.scale,
                merged.len(),
                count(Part::Unet),
                count(Part::Text)
            );
            if !skipped.is_empty() {
                s.push_str(&format!(
                    "; {} modules or keys skipped (no such weight in this model, or an unsupported kind), e.g. {}",
                    skipped.len(),
                    skipped.iter().take(3).copied().collect::<Vec<_>>().join(", ")
                ));
            }
            s.push(']');
            lines.push(s);
        }
        Ok(lines)
    }
}

/// The LoRA updates of one component, by base weight name.
pub struct Patches {
    loras: Arc<Loras>,
    by_weight: HashMap<String, Vec<usize>>,
}

impl Patches {
    pub fn targets(&self, name: &str) -> bool {
        self.by_weight.contains_key(name)
    }

    /// Adds every update of `name` to `w` (PyTorch layout, `[out, ...]`).
    pub fn apply(&self, name: &str, out: usize, w: &mut [f32]) -> Result<()> {
        if !self.targets(name) {
            return Ok(());
        }
        if out == 0 || w.is_empty() || !w.len().is_multiple_of(out) {
            bail!("LoRA {name}: cannot split {} values into {out} nonempty rows", w.len());
        }
        let cols = w.len() / out;
        for update in self.updates(name, out, cols)? {
            for_chunks(w, ROWS.min(out) * cols, w.len() >= 4096, |i, block| {
                update.add_rows(i * ROWS, block);
            });
            update.applied();
        }
        Ok(())
    }

    /// Materialise the two low-rank factors, never the full update matrix. A
    /// direct bf16 loader can then merge one tile at a time in full precision.
    pub(super) fn updates(&self, name: &str, out: usize, rest: usize) -> Result<Vec<Update<'_>>> {
        let Some(list) = self.by_weight.get(name) else {
            return Ok(Vec::new());
        };
        let mut updates = Vec::with_capacity(list.len());
        for &i in list {
            let m = &self.loras.modules[i];
            let f = &self.loras.files[m.file];
            // A direct caller can supply a slice with a different shape from the
            // resolved weight. Never infer a new rank from such a slice.
            let down_name = m.down.as_ref().unwrap();
            let (rank, cols) = matrix_shape(&f.t.shape(down_name)?).context("invalid LoRA down projection")?;
            let up = f.t.f32(m.up.as_ref().unwrap())?;
            if cols != rest || out.checked_mul(rank) != Some(up.len()) {
                bail!(
                    "LoRA {name}: expected {} rows of {cols} values, got {out} rows of {rest}",
                    up.len() / rank
                );
            }
            let down = f.t.f32(down_name)?;
            let alpha = match &m.alpha {
                Some(a) => f.t.f32(a)?.first().copied(),
                None => None,
            };
            updates.push(Update {
                rank,
                cols,
                up,
                down,
                scale: m.strength(f.scale, rank, alpha),
                applied: &m.applied,
            });
        }
        Ok(updates)
    }
}

// Whole groups of 6 (AVX-512), 4 (NEON) or 2 (AVX2) rows.
pub(super) const ROWS: usize = 12;

pub(super) struct Update<'a> {
    rank: usize,
    cols: usize,
    up: Vec<f32>,
    down: Vec<f32>,
    scale: f32,
    applied: &'a AtomicBool,
}

impl Update<'_> {
    pub(super) fn applied(&self) {
        self.applied.store(true, Ordering::Relaxed);
    }

    /// Add `scale * (up @ down)` in row-major order. The attention kernel
    /// preserves the multiply then add per rank, and scales only completed sums.
    pub(super) fn add_rows(&self, first: usize, block: &mut [f32]) {
        const COLS: usize = 1280;
        let cols = self.cols;
        let n = block.len() / cols;
        debug_assert!(n <= ROWS && block.len().is_multiple_of(cols));
        let u = &self.up[first * self.rank..][..n * self.rank];
        let mut buf = scratch_local(n * cols.min(COLS));
        for start in (0..cols).step_by(COLS) {
            let width = COLS.min(cols - start);
            let delta = &mut buf[..n * width];
            weighted_values(u, &self.down[start..], cols, width, delta);
            for (row, d) in block.chunks_exact_mut(cols).zip(delta.chunks_exact(width)) {
                axpy(&mut row[start..][..width], self.scale, d);
            }
        }
        recycle_local(buf);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn invalid_lora_shapes_are_errors() -> Result<()> {
        assert_eq!(matrix_shape(&[usize::MAX, 2]), None);
        assert_eq!(matrix_shape(&[2, usize::MAX, usize::MAX]), None);
        assert_eq!(matrix_shape(&[4, 2, 3, 3]), Some((4, 18)));
        let resolve = |ws: &[usize], ds: &[usize], us: &[usize]| -> Result<Patches> {
            let file = crate::testdir::path("sd-lora-shapes.safetensors");
            let mut t = crate::flux::tiny::Tensors::new(1);
            t.add("layer.weight", ws, 0.0, 0.0);
            t.add("unet.layer.lora_A.weight", ds, 0.0, 1.0);
            t.add("unet.layer.lora_B.weight", us, 0.0, 1.0);
            t.write(&file)?;
            let base = Tensors::open(&file)?;
            let set = Arc::new(Loras::open(&[LoraSpec::new(file, 1.0)])?);
            set.resolve(Part::Unet, &base)?.context("missing patch")
        };
        for (ws, ds, us) in [
            (&[][..], &[2, 8][..], &[4, 2][..]),
            (&[0, 8], &[2, 8], &[0, 2]),
            (&[4, 0], &[2, 0], &[4, 2]),
            (&[4, 8], &[], &[4, 2]),
            (&[4, 8], &[0, 8], &[4, 0]),
            (&[4, 8], &[2, 8], &[]),
            (&[4, 8], &[2, 7], &[4, 2]),
            (&[4, 8], &[2, 8], &[4, 3]),
            (&[4, 8], &[2, 8], &[2, 4]),
        ] {
            let err = resolve(ws, ds, us).err().context("malformed LoRA accepted")?;
            assert!(err.to_string().contains("does not fit layer.weight"), "{err}");
        }
        let p = resolve(&[4, 8, 1, 1], &[2, 8], &[4, 2, 1, 1])?;
        let mut w = [0.0; 32];
        for (rows, len) in [(0, 32), (4, 0), (4, 31), (2, 8), (2, 16), (4, 16)] {
            assert!(p.apply("layer.weight", rows, &mut w[..len]).is_err());
            assert_eq!(w, [0.0; 32]);
        }
        p.apply("layer.weight", 4, &mut w)?;
        assert_eq!(w, [2.0; 32]);
        Ok(())
    }

    #[test]
    fn tiled_updates_keep_the_scalar_merge_bits() {
        // Partial row groups, a projection, and a flattened 3x3 kernel crossing a column tile.
        for (rows, cols, rank) in [(3, 7, 1), (13, 320, 4), (24, 1280, 16), (25, 9 * 161, 7)] {
            let values = |n| (0..n).map(|i| (i * 137 % 251) as f32 / 121.0 - 1.0).collect::<Vec<_>>();
            let up = values(rows * rank);
            let down = values(rank * cols);
            let mut got = values(rows * cols);
            let mut expected = got.clone();
            // A stack with unequal strengths also checks that recycled scratch is overwritten.
            for scale in [-0.7, 0.0, 1.25] {
                let flag = AtomicBool::new(false);
                let u = Update {
                    rank,
                    cols,
                    up: up.clone(),
                    down: down.clone(),
                    scale,
                    applied: &flag,
                };
                for (i, block) in got.chunks_mut(ROWS * cols).enumerate() {
                    u.add_rows(i * ROWS, block);
                }
                for (i, v) in expected.iter_mut().enumerate() {
                    let mut delta = 0.0;
                    for r in 0..rank {
                        delta += up[i / cols * rank + r] * down[r * cols + i % cols];
                    }
                    *v += scale * delta;
                    assert_eq!(got[i].to_bits(), v.to_bits(), "{rows}x{cols} rank {rank} at {i}");
                }
            }
        }
    }

    #[test]
    fn peft_strengths_are_component_specific() {
        let meta = serde_json::json!({
            "unet": {
                "lora_alpha": 6, "use_rslora": true,
                "alpha_pattern": { "[": 30, "attn.to_[qv]": 8, "to_q": 12 },
            },
            "text_encoder.lora_alpha": 16,
            "text_encoder.alpha_pattern": { "to_q": 4 },
            "text_encoder_2.use_rslora": true,
        });
        let targets = [
            "unet.block.attn.to_q",
            "unet.attn.to_v",
            "unet.attn.to_k",
            "text_encoder.attn.to_q",
            "text_encoder.attn.to_k",
            "text_encoder_2.attn.to_k",
            "unet.attn.to_q",
        ]
        .map(target);
        let mut modules = targets.each_ref().map(|_| Module::default());
        modules[6].alpha = Some("unet.attn.to_q.alpha".into());
        peft_metadata(&meta, &mut modules, &targets);
        // Rank 4: UNet and text encoder 2 use sqrt(4), text encoder 1 uses 4.
        // Invalid patterns are ignored, the first matching pattern wins, and explicit
        // alpha tensors take precedence without disabling rank stabilization.
        for (m, want) in modules.iter().zip([2.0, 2.0, 1.5, 0.5, 2.0, 1.0, 0.75]) {
            assert_eq!(m.strength(0.5, 4, m.alpha.as_ref().map(|_| 3.0)), want);
        }
    }

    #[test]
    fn spec_and_targets() {
        let s = LoraSpec::parse("a/b.safetensors:0.8").unwrap();
        assert_eq!((s.path, s.scale), (PathBuf::from("a/b.safetensors"), 0.8));
        assert_eq!(LoraSpec::parse("org/repo/x.safetensors").unwrap().scale, 1.0);
        assert_eq!(
            LoraSpec::parse("C:\\x.safetensors").unwrap().path,
            PathBuf::from("C:\\x.safetensors")
        );
        assert_eq!(
            target("lora_te_text_model_encoder_layers_0_mlp_fc1"),
            (Part::Text, "text_model_encoder_layers_0_mlp_fc1".into(), true)
        );
        assert_eq!(
            target("lora_te2_text_model_encoder_layers_31_self_attn_q_proj"),
            (Part::Text2, "text_model_encoder_layers_31_self_attn_q_proj".into(), true)
        );
        assert_eq!(
            target("text_encoder_2.text_model.encoder.layers.3.mlp.fc2"),
            (Part::Text2, "text_model.encoder.layers.3.mlp.fc2".into(), false)
        );
        assert_eq!(
            target("unet.down_blocks.0.attentions.0.transformer_blocks.0.attn1.processor.to_out"),
            (
                Part::Unet,
                "down_blocks.0.attentions.0.transformer_blocks.0.attn1.to_out.0".into(),
                false
            )
        );
        assert_eq!(
            target("text_encoder.text_model.encoder.layers.3.self_attn.q_proj"),
            (Part::Text, "text_model.encoder.layers.3.self_attn.q_proj".into(), false)
        );
    }
}
