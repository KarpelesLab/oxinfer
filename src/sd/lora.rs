//! LoRA files merged into the UNet and text-encoder weights at load. A plain LoRA gives
//! `W + scale * alpha / rank * up @ down` in f32 before it is converted to bf16, so a merged model
//! runs exactly like the base one, on the CPU and on the GPU backends. Rank-stabilized PEFT
//! adapters (`use_rslora`) divide by `sqrt(rank)` instead of `rank`. DoRA normalizes each
//! updated output row to its learned magnitude before blending at the requested strength.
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

mod factors;
#[cfg(test)]
mod variants;
use super::ops::Tensors;
use crate::kernels::{for_chunks, recycle_local, scratch_local};
use anyhow::{Context, Result, bail};
use factors::{Delta, Kron, Names, Piece, Shape};
use std::collections::{BTreeMap, HashMap};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};

/// One LoRA file and the strength it is merged with.
#[derive(Clone, Debug, PartialEq)]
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
            && !civitai_id(p, v)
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

/// Whether the `:N` that ends a `FILE[:SCALE]` argument is the id of a CivitAI model
/// (`civitai:N`, an AIR ending in `:civitai:N`) and not a scale.
fn civitai_id(file: &str, number: &str) -> bool {
    let f = file.to_ascii_lowercase();
    number.bytes().all(|b| b.is_ascii_digit()) && (f == "civitai" || (f.starts_with("urn:air:") && f.ends_with(":civitai")))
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
    LoRa(Piece),
    LoHa(usize, Piece),
    LoKr(usize, Option<Piece>),
    Alpha,
    Magnitude,
}

/// Key suffixes, longest first where one ends another.
const SUFFIXES: &[(&str, Role)] = &[
    (".lora_magnitude_vector.default.weight", Role::Magnitude),
    (".lora_magnitude_vector.weight", Role::Magnitude),
    (".lora_magnitude_vector.default", Role::Magnitude),
    (".lora_magnitude_vector", Role::Magnitude),
    (".dora_scale", Role::Magnitude),
    (".lora_down.weight", Role::LoRa(Piece::Down)),
    (".lora_up.weight", Role::LoRa(Piece::Up)),
    (".lora_A.default.weight", Role::LoRa(Piece::Down)),
    (".lora_B.default.weight", Role::LoRa(Piece::Up)),
    (".lora_A.weight", Role::LoRa(Piece::Down)),
    (".lora_B.weight", Role::LoRa(Piece::Up)),
    (".lora_linear_layer.down.weight", Role::LoRa(Piece::Down)),
    (".lora_linear_layer.up.weight", Role::LoRa(Piece::Up)),
    (".lora.down.weight", Role::LoRa(Piece::Down)),
    (".lora.up.weight", Role::LoRa(Piece::Up)),
    // Attention processors of older diffusers files: `attn1.processor.to_q_lora.down.weight`.
    ("_lora.down.weight", Role::LoRa(Piece::Down)),
    ("_lora.up.weight", Role::LoRa(Piece::Up)),
    (".lora_mid.weight", Role::LoRa(Piece::Core)),
    (".hada_w1_a", Role::LoHa(0, Piece::Up)),
    (".hada_w1_b", Role::LoHa(0, Piece::Down)),
    (".hada_t1", Role::LoHa(0, Piece::Core)),
    (".hada_w2_a", Role::LoHa(1, Piece::Up)),
    (".hada_w2_b", Role::LoHa(1, Piece::Down)),
    (".hada_t2", Role::LoHa(1, Piece::Core)),
    (".lokr_w1", Role::LoKr(0, None)),
    (".lokr_w2", Role::LoKr(1, None)),
    (".lokr_w1_a", Role::LoKr(0, Some(Piece::Up))),
    (".lokr_w1_b", Role::LoKr(0, Some(Piece::Down))),
    (".lokr_w2_a", Role::LoKr(1, Some(Piece::Up))),
    (".lokr_w2_b", Role::LoKr(1, Some(Piece::Down))),
    (".lokr_t2", Role::LoKr(1, Some(Piece::Core))),
    (".alpha", Role::Alpha),
];

/// Keys for one adapter module. A missing product can be an alpha
/// belonging to an unsupported layout, reported with other skipped keys.
enum Layout {
    LowRank(Names),
    Hadamard([Names; 2]),
    Kronecker([Kron; 2]),
}

impl Layout {
    fn shape(&self, t: &Tensors) -> Result<Shape> {
        match self {
            Self::LowRank(names) => names.shape(t, false),
            Self::Kronecker([a, b]) => a.combined(b, t),
            Self::Hadamard([a, b]) => {
                let first = a.shape(t, true)?;
                anyhow::ensure!(b.shape(t, true)? == first, "mismatched LoHa factors");
                Ok(first)
            }
        }
    }

    fn load(&self, t: &Tensors) -> Result<Delta> {
        Ok(match self {
            Self::LowRank(names) => Delta::LowRank(names.load(t, false)?),
            Self::Kronecker([a, b]) => Delta::Kronecker(a.load(t)?, b.load(t)?),
            Self::Hadamard([a, b]) => Delta::Hadamard(a.load(t, true)?, b.load(t, true)?),
        })
    }
}

/// One module of a LoRA file.
#[derive(Default)]
struct Module {
    file: usize,
    /// The original key prefix, for messages.
    key: String,
    layout: Option<Layout>,
    alpha: Option<String>,
    magnitude: Option<String>,
    /// The alpha from a PEFT `lora_adapter_metadata` header, for files without `.alpha` keys.
    meta_alpha: Option<f32>,
    /// PEFT's explicit rank for LoKr when neither factor has a low-rank pair.
    meta_rank: Option<usize>,
    rank_stabilized: bool,
    /// 0 not looked up yet, 1 matches nothing, 2 tied to a base weight.
    state: AtomicU8,
    applied: AtomicBool,
}

impl Module {
    fn strength(&self, scale: f32, rank: usize, alpha: Option<f32>) -> f32 {
        // LyCORIS encodes a pair of full LoKr matrices with unit gain.
        // Its stored alpha can be the original training dimension. PEFT
        // directories instead carry both alpha and r in the config.
        let rank = if rank == 0 {
            let Some(r) = self.meta_rank.filter(|_| alpha.is_none()) else {
                return scale;
            };
            r
        } else {
            rank
        } as f32;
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
    /// Keys that are not supported (full diffs, ...), per file.
    unsupported: Vec<Vec<String>>,
}

/// The base model's module path for a key prefix: the part it patches, the path, and whether it
/// is kohya's underscore form.
fn target(prefix: &str) -> (Part, String, bool) {
    for (p, part) in [
        ("lora_unet_", Part::Unet),
        ("lycoris_", Part::Unet),
        ("lora_te_", Part::Text),
        ("lora_te1_", Part::Text),
        ("lora_te2_", Part::Text2),
    ] {
        if let Some(rest) = prefix.strip_prefix(p) {
            return (part, rest.to_string(), true);
        }
    }
    // PEFT save_pretrained adds base_model.model., inside or outside
    // the optional component prefix in repackaged diffusers adapters.
    let prefix = prefix.strip_prefix("base_model.model.").unwrap_or(prefix);
    let (part, path) = if let Some(r) = prefix.strip_prefix("unet.") {
        (Part::Unet, r)
    } else if let Some(r) = prefix.strip_prefix("text_encoder.") {
        (Part::Text, r)
    } else if let Some(r) = prefix.strip_prefix("text_encoder_2.") {
        (Part::Text2, r)
    } else if prefix.starts_with("text_model.") {
        (Part::Text, prefix)
    } else {
        (Part::Unet, prefix)
    };
    let path = path.strip_prefix("base_model.model.").unwrap_or(path);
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
/// A stand-alone PEFT adapter keeps its settings at the root of adapter_config.json.
fn peft_metadata(meta: &serde_json::Value, modules: &mut [Module], targets: &[(Part, String, bool)]) {
    for part in [Part::Unet, Part::Text, Part::Text2] {
        let section = part.section();
        let get = |k: &str| {
            meta.get(format!("{section}.{k}"))
                .or_else(|| meta.get(section)?.get(k))
                .or_else(|| meta.get(k))
        };
        let alpha = get("lora_alpha")
            .or_else(|| get("alpha"))
            .and_then(|v| v.as_f64())
            .map(|a| a as f32);
        let rank = get("r")
            .and_then(|v| v.as_u64())
            .and_then(|r| usize::try_from(r).ok())
            .filter(|&r| r > 0);
        let rs = get("use_rslora").and_then(|v| v.as_bool()).unwrap_or(false);
        let patterns = get("alpha_pattern").and_then(|v| v.as_object()).filter(|p| !p.is_empty());
        let mut pending = Vec::new();
        for (m, (p, path, _)) in modules.iter_mut().zip(targets) {
            if *p != part {
                continue;
            }
            m.rank_stabilized = rs;
            m.meta_rank = rank;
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
            if !s.scale.is_finite() {
                bail!("LoRA strengths must be finite");
            }
            let path = if s.path.is_dir() {
                if !crate::lora::is_peft_dir(&s.path) {
                    bail!(
                        "LoRA {}: a PEFT directory needs adapter_config.json and adapter_model.safetensors",
                        s.path.display()
                    );
                }
                s.path.join("adapter_model.safetensors")
            } else {
                s.path.clone()
            };
            let t = Tensors::open(&path).with_context(|| format!("LoRA {}", path.display()))?;
            let meta: Option<serde_json::Value> = t.metadata("lora_adapter_metadata").and_then(|m| serde_json::from_str(m).ok());
            let mut by_prefix: BTreeMap<String, Module> = BTreeMap::new();
            let mut odd = Vec::new();
            for k in t.names() {
                let key = k.strip_suffix(".default").unwrap_or(k);
                let Some((prefix, role)) = SUFFIXES.iter().find_map(|(s, r)| key.strip_suffix(s).map(|p| (p, *r))) else {
                    odd.push(k.clone());
                    continue;
                };
                let m = by_prefix.entry(prefix.to_string()).or_insert_with(|| Module {
                    file: fi,
                    key: prefix.to_string(),
                    ..Default::default()
                });
                let slot = match role {
                    Role::LoRa(piece) => {
                        let Layout::LowRank(names) = m.layout.get_or_insert_with(|| Layout::LowRank(Names::default())) else {
                            bail!("mixed adapter layouts for {prefix}");
                        };
                        names.slot(piece)
                    }
                    Role::LoHa(i, piece) => {
                        let Layout::Hadamard(names) = m.layout.get_or_insert_with(|| Layout::Hadamard(Default::default())) else {
                            bail!("mixed adapter layouts for {prefix}");
                        };
                        names[i].slot(piece)
                    }
                    Role::LoKr(i, piece) => {
                        let Layout::Kronecker(names) = m.layout.get_or_insert_with(|| Layout::Kronecker(Default::default())) else {
                            bail!("mixed adapter layouts for {prefix}");
                        };
                        match piece {
                            Some(part) => names[i].pair.slot(part),
                            None => &mut names[i].full,
                        }
                    }
                    Role::Alpha => &mut m.alpha,
                    Role::Magnitude => &mut m.magnitude,
                };
                if let Some(previous) = slot.replace(k.clone()) {
                    bail!("LoRA {}: ambiguous keys {previous} and {k}", s.path.display());
                }
            }
            // Only PEFT wrappers opt in to a neighbouring configuration. A
            // diffusers or kohya file can live beside an unrelated adapter.
            let config = path.with_file_name("adapter_config.json");
            let meta = if meta.is_none()
                && by_prefix
                    .keys()
                    .any(|p| p.starts_with("base_model.model.") || p.contains(".base_model.model."))
                && crate::fsx::exists(&config)
            {
                let opts = crate::config::read_config(&config)?;
                if opts["fan_in_fan_out"] == true {
                    bail!("LoRA {}: transposed PEFT weights are unsupported", s.path.display());
                }
                Some(opts)
            } else {
                meta
            };
            let start = modules.len();
            for (prefix, m) in by_prefix {
                match &m.layout {
                    None if m.magnitude.is_some() => bail!("DoRA {prefix}: missing low-rank projection"),
                    None => {
                        odd.extend(m.alpha);
                        continue;
                    }
                    Some(Layout::LowRank(n)) if !n.complete() => {
                        if m.magnitude.is_some() || n.core.is_some() {
                            bail!("LoRA {prefix}: missing low-rank projection");
                        }
                        odd.extend([n.down.clone(), n.up.clone(), m.alpha].into_iter().flatten());
                        continue;
                    }
                    Some(Layout::Kronecker(n)) if !n.iter().all(Kron::complete) => {
                        bail!("LoKr {prefix}: incomplete or conflicting factors")
                    }
                    Some(Layout::Hadamard(n)) if !n.iter().all(Names::complete) => bail!("LoHa {prefix}: incomplete factors"),
                    _ => {}
                }
                if meta.as_ref().is_some_and(|v| v["use_dora"] == true) && m.magnitude.is_none() {
                    bail!("DoRA {prefix}: missing magnitude vector");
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
            // (A text encoder saved without its `text_model.` level has kohya's names with it.)
            let flat = part != Part::Unet && !base.has("text_model.embeddings.token_embedding.weight");
            sgm.into_iter()
                .chain(base.names().filter_map(|n| n.strip_suffix(".weight")).map(|m| {
                    let key = m.replace('.', "_");
                    let key = if flat && m != "text_projection" {
                        format!("text_model_{key}")
                    } else {
                        key
                    };
                    (key, format!("{m}.weight"))
                }))
                .collect()
        } else {
            HashMap::new()
        };
        let mut by_weight: HashMap<String, Vec<Link>> = HashMap::new();
        let mut weight_bytes = 0u64;
        for (i, (p, path, k)) in me.targets.iter().enumerate() {
            if *p != part {
                continue;
            }
            let m = &me.modules[i];
            let w = if *k {
                kohya.get(path).cloned()
            } else {
                // Text-encoder keys saved from newer transformers lack the `text_model.` level.
                // (And those of transformers 5 lack it where the adapter has it.)
                let flat = path.strip_prefix("text_model.").unwrap_or(path);
                [
                    format!("{path}.weight"),
                    format!("text_model.{path}.weight"),
                    format!("{flat}.weight"),
                ]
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
            let shape = m
                .layout
                .as_ref()
                .unwrap()
                .shape(&f.t)
                .with_context(|| format!("LoRA {}: {} does not fit {w} {ws:?}", f.name, m.key))?;
            if !shape.fits(&ws) {
                bail!(
                    "LoRA {}: {} ({shape:?}) does not fit {w} {ws:?}; is it made for another base model?",
                    f.name,
                    m.key
                );
            }
            if let Some(mag) = &m.magnitude {
                let shape = f.t.shape(mag)?;
                if shape.first() != ws.first() || !shape.iter().skip(1).all(|&d| d == 1) {
                    bail!(
                        "DoRA {mag}: expected one magnitude for each of {} output rows, got {shape:?}",
                        ws[0]
                    );
                }
            }
            m.state.store(2, Ordering::Relaxed);
            // Several adapters can modify the same matrix. The blend
            // stores just one copy, with two bytes per bf16 element.
            let patches = by_weight.entry(w).or_default();
            if patches.is_empty() {
                let size = ws.iter().fold(2u64, |n, &d| n.saturating_mul(d as u64));
                weight_bytes = weight_bytes.saturating_add(size);
            }
            patches.push(Link { module: i, shape });
        }
        if by_weight.is_empty() {
            return Ok(None);
        }
        Ok(Some(Patches {
            loras: self.clone(),
            by_weight,
            weight_bytes,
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

struct Link {
    module: usize,
    shape: Shape,
}

/// The LoRA updates of one component, by base weight name.
pub struct Patches {
    loras: Arc<Loras>,
    by_weight: HashMap<String, Vec<Link>>,
    pub(super) weight_bytes: u64,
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
            update.applied()?;
        }
        Ok(())
    }

    /// Materialise the factors, never the full update matrix. A
    /// direct bf16 loader can then merge one tile at a time in full precision.
    pub(super) fn updates(&self, name: &str, out: usize, rest: usize) -> Result<Vec<Update<'_>>> {
        let Some(list) = self.by_weight.get(name) else {
            return Ok(Vec::new());
        };
        let mut updates = Vec::with_capacity(list.len());
        for &Link { module: i, shape } in list {
            let m = &self.loras.modules[i];
            let f = &self.loras.files[m.file];
            // Never infer a new rank from a different slice supplied by a direct caller.
            if shape.cols != rest || shape.out != out {
                bail!(
                    "LoRA {name}: expected {} rows of {} values, got {out} rows of {rest}",
                    shape.out,
                    shape.cols
                );
            }
            let delta = m.layout.as_ref().unwrap().load(&f.t)?;
            let alpha = match &m.alpha {
                Some(a) => f.t.f32(a)?.first().copied(),
                None => None,
            };
            let dora = if let Some(key) = &m.magnitude {
                let magnitude = f.t.f32(key)?;
                if magnitude.len() != out || !magnitude.iter().all(|v| v.is_finite()) {
                    bail!("DoRA {key}: expected {out} finite magnitudes");
                }
                Some(Dora {
                    magnitude,
                    strength: f.scale,
                    invalid: AtomicBool::new(false),
                })
            } else {
                None
            };
            updates.push(Update {
                cols: rest,
                delta,
                scale: m.strength(if dora.is_some() { 1. } else { f.scale }, shape.rank, alpha),
                dora,
                applied: &m.applied,
            });
        }
        Ok(updates)
    }
}

// Whole groups of 6 (AVX-512), 4 (NEON) or 2 (AVX2) rows.
pub(super) const ROWS: usize = 12;

struct Dora {
    magnitude: Vec<f32>,
    strength: f32,
    invalid: AtomicBool,
}

pub(super) struct Update<'a> {
    cols: usize,
    delta: Delta,
    scale: f32,
    dora: Option<Dora>,
    applied: &'a AtomicBool,
}

impl Update<'_> {
    pub(super) fn applied(&self) -> Result<()> {
        if self.dora.as_ref().is_some_and(|d| d.invalid.load(Ordering::Relaxed)) {
            bail!("DoRA: cannot normalize an empty or non-finite weight direction");
        }
        self.applied.store(true, Ordering::Relaxed);
        Ok(())
    }

    pub(super) fn add_rows(&self, first: usize, block: &mut [f32]) {
        let Some(dora) = &self.dora else {
            self.add_direction(first, block);
            return;
        };
        if dora.strength == 0. {
            return;
        }
        // One magnitude per output channel. For a convolution the row
        // spans every input channel and kernel tap, before reordering.
        let mut direction = scratch_local(block.len());
        direction.copy_from_slice(block);
        self.add_direction(first, &mut direction);
        for ((dst, src), &mag) in block
            .chunks_exact_mut(self.cols)
            .zip(direction.chunks_exact(self.cols))
            .zip(&dora.magnitude[first..])
        {
            let norm = src.iter().map(|&v| (v as f64).powi(2)).sum::<f64>().sqrt();
            if !norm.is_finite() || norm == 0. {
                dora.invalid.store(true, Ordering::Relaxed);
                break;
            }
            let gain = mag as f64 / norm;
            for (w, &x) in dst.iter_mut().zip(src) {
                let normalized = (gain * x as f64) as f32;
                *w = if dora.strength == 1. {
                    normalized
                } else {
                    *w + dora.strength * (normalized - *w)
                };
            }
        }
        recycle_local(direction);
    }

    fn add_direction(&self, first: usize, block: &mut [f32]) {
        self.delta.add(first, self.cols, self.scale, block)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dora_uses_peft_settings_and_blends_the_normalized_delta() -> Result<()> {
        let dir = crate::testdir::TestDir::new("sd-dora");
        std::fs::write(dir.join("adapter_config.json"), r#"{"use_dora":true,"lora_alpha":2}"#)?;
        let mut t = crate::flux::tiny::Tensors::new(3);
        t.list.push(("layer.weight".into(), vec![2, 2], vec![1., 4., 1., 4.]));
        let base = dir.join("base.safetensors");
        t.write(&base)?;
        for (i, (prefix, key, alpha)) in [
            ("base_model.model.layer", "lora_magnitude_vector", false),
            ("unet.base_model.model.layer", "lora_magnitude_vector.default.weight", false),
            ("unet.layer", "lora_magnitude_vector.weight", true),
            ("lora_unet_layer", "dora_scale", true),
        ]
        .into_iter()
        .enumerate()
        {
            let path = dir.join(if i == 0 {
                "adapter_model.safetensors".to_string()
            } else {
                format!("dora{i}.safetensors")
            });
            let mut t = crate::flux::tiny::Tensors::new(4);
            t.list.push((format!("{prefix}.lora_A.weight"), vec![1, 2], vec![1., 0.]));
            t.add(&format!("{prefix}.lora_B.weight"), &[2, 1], 0., 1.);
            if alpha {
                t.add(&format!("{prefix}.alpha"), &[1], 0., 2.);
            }
            t.list.push((format!("{prefix}.{key}"), vec![2], vec![10., 2.5]));
            t.write(&path)?;
            let path = if i == 0 { path.parent().unwrap() } else { path.as_path() };
            for scale in [0., 1., 0.25, -0.5] {
                let mut model = Tensors::open(&base)?;
                let set = Arc::new(Loras::open(&[LoraSpec::new(path, scale)])?);
                model.set_lora(set.resolve(Part::Unet, &model)?);
                // Both directions are (3,4) with length 5. The learned
                // magnitudes give (6,8) and (1.5,2) before interpolation.
                assert_eq!(
                    model.f32("layer.weight")?,
                    [1. + 5. * scale, 4. + 4. * scale, 1. + 0.5 * scale, 4. - 2. * scale]
                );
                assert_eq!(set.report()?.len(), 1);
            }
        }
        Ok(())
    }

    #[test]
    fn dora_convolution_uses_the_entire_row_and_rejects_invalid_norms() -> Result<()> {
        let dir = crate::testdir::TestDir::new("sd-dora-conv");
        let mut t = crate::flux::tiny::Tensors::new(3);
        t.add("layer.weight", &[13, 161, 3, 3], 0., 1.);
        let base = dir.join("base.safetensors");
        t.write(&base)?;
        let check = |n, offset, magnitude| -> Result<Vec<f32>> {
            let file = crate::testdir::path("sd-dora.safetensors");
            let mut t = crate::flux::tiny::Tensors::new(2);
            t.add("lora_unet_layer.lora_down.weight", &[1, 161, 3, 3], 0., offset);
            t.add("lora_unet_layer.lora_up.weight", &[13, 1, 1, 1], 0., 1.);
            t.add("lora_unet_layer.dora_scale", &[n, 1, 1, 1], 0., magnitude);
            t.write(&file)?;
            let mut model = Tensors::open(&base)?;
            let set = Arc::new(Loras::open(&[LoraSpec::new(file, 1.)])?);
            model.set_lora(set.resolve(Part::Unet, &model)?);
            let _ = crate::sd::ops::Conv::load(&model, "layer")?;
            set.report()?;
            model.f32("layer.weight")
        };
        for row in check(13, 0.5, 6.)?.as_chunks::<{ 161 * 9 }>().0 {
            let norm = row.iter().map(|&x| (x as f64).powi(2)).sum::<f64>().sqrt();
            assert!((norm - 6.).abs() < 1e-6);
        }
        assert!(check(12, 1., 1.).is_err());
        assert!(check(13, -1., 1.).is_err());
        assert!(check(13, 1., f32::NAN).is_err());
        Ok(())
    }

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
                    cols,
                    delta: Delta::LowRank(factors::Product {
                        rank,
                        up: up.clone(),
                        down: down.clone(),
                    }),
                    scale,
                    dora: None,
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
        // A CivitAI model's id is not a scale; a scale follows it as it follows a path.
        for (spec, file, scale) in [
            ("civitai:123", "civitai:123", 1.0),
            ("civitai:123:0.8", "civitai:123", 0.8),
            ("civitai:123@456:2", "civitai:123@456", 2.0),
            ("urn:air:sdxl:lora:civitai:123", "urn:air:sdxl:lora:civitai:123", 1.0),
            ("urn:air:sdxl:lora:civitai:123@456:0.5", "urn:air:sdxl:lora:civitai:123@456", 0.5),
            ("styles/civitai:2", "styles/civitai", 2.0),
        ] {
            let s = LoraSpec::parse(spec).unwrap();
            assert_eq!((s.path, s.scale), (PathBuf::from(file), scale), "{spec}");
        }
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
