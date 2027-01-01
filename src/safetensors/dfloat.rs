//! DFloat11 safetensors. Upstream stores a group of projections in one stream
//! and keeps only the split points, so recover and check each shape before
//! allocating any output. Local packs store explicit shapes for other models.
use super::{PageVec, SafeTensors, Storage, TensorInfo, indexed_shards, unindexed_shards, words};
use crate::dfloat11::{BYTES_PER_THREAD, DFloat11Ref, THREADS_PER_BLOCK};
use anyhow::{Context, Result, bail, ensure};
use regex::Regex;
use serde_json::Value;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};

mod convert;
pub use convert::{pack, unpack};

const PARTS: [&str; 6] = [
    "luts",
    "encoded_exponent",
    "sign_mantissa",
    "output_positions",
    "gaps",
    "split_positions",
];

/// Upstream writes one file per compressed module beside model.safetensors.
/// Restrict sidecar discovery to supported modules, also when downloading.
pub(crate) fn sidecar(name: &str) -> bool {
    matches!(name, "model_embed_tokens.safetensors" | "lm_head.safetensors")
        || name
            .strip_prefix("model_layers_")
            .and_then(|s| s.strip_suffix(".safetensors"))
            .is_some_and(|s| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit()))
}

fn sources(dir: &Path, upstream: bool) -> Result<Vec<PathBuf>> {
    let single = dir.join("model.safetensors");
    let index = dir.join("model.safetensors.index.json");
    let mut files = if single.is_file() {
        vec![single]
    } else if index.is_file() {
        indexed_shards(dir, &index)?
    } else {
        unindexed_shards(dir)
    };
    if upstream {
        for entry in std::fs::read_dir(dir)? {
            let entry = entry?;
            if entry.file_name().to_str().is_some_and(sidecar) {
                files.push(entry.path());
            }
        }
        files.sort();
        files.dedup();
    }
    ensure!(!files.is_empty(), "no model safetensors in {}", dir.display());
    ensure!(
        files.iter().all(|p| p.extension().is_some_and(|e| e == "safetensors")),
        "expected safetensors shards"
    );
    Ok(files)
}

fn config(dir: &Path) -> Result<Value> {
    let p = dir.join("config.json");
    let v: Value = serde_json::from_slice(&std::fs::read(&p).with_context(|| p.display().to_string())?)?;
    ensure!(v.is_object(), "expected a model config object");
    Ok(v)
}

type Shapes = BTreeMap<String, Vec<usize>>;
type Tensors = Vec<(String, Vec<usize>)>;

enum Layout {
    Local(Shapes),
    Upstream(Vec<(Regex, Vec<String>)>),
}

fn dim(cfg: &Value, key: &str) -> Result<usize> {
    cfg[key]
        .as_u64()
        .and_then(|v| usize::try_from(v).ok())
        .filter(|&v| v != 0)
        .with_context(|| format!("missing or invalid {key} for DFloat11"))
}

fn shape(cfg: &Value, name: &str) -> Result<Vec<usize>> {
    let h = dim(cfg, "hidden_size")?;
    if matches!(name, "model.embed_tokens" | "lm_head") {
        return Ok(vec![dim(cfg, "vocab_size")?, h]);
    }
    let heads = dim(cfg, "num_attention_heads")?;
    let hd = if cfg["head_dim"].is_null() {
        ensure!(h.is_multiple_of(heads), "inconsistent head dimensions");
        h / heads
    } else {
        dim(cfg, "head_dim")?
    };
    let q = heads.checked_mul(hd).context("query size overflow")?;
    let kv = dim(cfg, "num_key_value_heads")?.checked_mul(hd).context("KV size overflow")?;
    let i = dim(cfg, "intermediate_size")?;
    Ok(match name {
        "self_attn.q_proj" => vec![q, h],
        "self_attn.k_proj" | "self_attn.v_proj" => vec![kv, h],
        "self_attn.o_proj" => vec![h, q],
        "mlp.gate_proj" | "mlp.up_proj" => vec![i, h],
        "mlp.down_proj" => vec![h, i],
        _ => bail!("unknown DFloat11 weight {name}"),
    })
}

impl Layout {
    fn new(cfg: &Value) -> Result<Self> {
        let d = &cfg["dfloat11_config"];
        ensure!(d.is_object(), "no dfloat11_config in config.json");
        ensure!(cfg!(target_endian = "little"), "DFloat11 checkpoints require a little-endian host");
        ensure!(
            d["bytes_per_thread"] == BYTES_PER_THREAD && d["threads_per_block"] == serde_json::json!([THREADS_PER_BLOCK]),
            "unsupported DFloat11 decoder layout (expected 8 bytes per thread and 512 threads per block)"
        );
        if let Some(shapes) = d.get("oxinfer_shapes") {
            ensure!(d["version"] == "oxinfer-1", "unsupported oxinfer DFloat11 format");
            return Ok(Self::Local(serde_json::from_value(shapes.clone())?));
        }
        ensure!(
            d["version"] == "0.2.0" && matches!(cfg["model_type"].as_str(), Some("qwen3" | "llama")),
            "unsupported upstream DFloat11 model (expected v0.2.0 dense Qwen3 or Llama)"
        );
        let patterns = d["pattern_dict"].as_object().context("missing DFloat11 pattern_dict")?;
        ensure!((1..=16).contains(&patterns.len()), "unexpected DFloat11 pattern count");
        let mut compiled = Vec::new();
        for (pattern, names) in patterns {
            let re = regex::RegexBuilder::new(&format!(r"\A(?:{pattern})\z"))
                .size_limit(256 << 10)
                .build()?;
            let attrs: Vec<String> = serde_json::from_value(names.clone())?;
            ensure!(attrs.len() <= 7, "unexpected DFloat11 group size");
            compiled.push((re, attrs));
        }
        Ok(Self::Upstream(compiled))
    }

    fn tensors(&mut self, cfg: &Value, group: &str) -> Result<Tensors> {
        let Self::Upstream(patterns) = self else {
            let Self::Local(shapes) = self else { unreachable!() };
            let dims = shapes.remove(group).with_context(|| format!("no shape for {group}"))?;
            return Ok(vec![(group.into(), dims)]);
        };
        let mut matches = patterns.iter().filter(|(r, _)| r.is_match(group));
        let (_, attrs) = matches.next().with_context(|| format!("no DFloat11 pattern for {group}"))?;
        ensure!(matches.next().is_none(), "ambiguous DFloat11 pattern for {group}");
        if attrs.is_empty() {
            ensure!(
                matches!(group, "model.embed_tokens" | "lm_head"),
                "unsupported DFloat11 group {group}"
            );
            return Ok(vec![(format!("{group}.weight"), shape(cfg, group)?)]);
        }
        let layer = group
            .strip_prefix("model.layers.")
            .and_then(|s| s.parse::<usize>().ok())
            .context("invalid layer name")?;
        ensure!(layer < dim(cfg, "num_hidden_layers")?, "out of range layer {layer}");
        attrs
            .iter()
            .map(|attr| Ok((format!("{group}.{attr}.weight"), shape(cfg, attr)?)))
            .collect()
    }
}

fn part<'a>(s: &'a SafeTensors, group: &str, key: &str) -> Result<&'a [u8]> {
    let name = format!("{group}.{key}");
    let i = s.info(&name).with_context(|| format!("missing {name}"))?;
    let dtype = if key == "split_positions" { "I64" } else { "U8" };
    let shape = if key == "luts" {
        i.shape.len() == 2 && i.shape[1] == 256
    } else {
        i.shape.len() == 1
    };
    ensure!(i.dtype == dtype && shape, "invalid tensor {name}");
    s.bytes(&name)
}

fn expand(s: &SafeTensors, group: &str, outputs: Tensors, decode: bool) -> Result<Option<SafeTensors>> {
    let indices = part(s, group, "output_positions")?;
    ensure!(indices.len().is_multiple_of(4), "truncated DFloat11 positions");
    let positions = words::<u32>(indices);
    let data = DFloat11Ref {
        luts: part(s, group, "luts")?,
        encoded_exponent: part(s, group, "encoded_exponent")?,
        sign_mantissa: part(s, group, "sign_mantissa")?,
        gaps: part(s, group, "gaps")?,
        output_positions: &positions,
    };
    let splits = words::<u64>(part(s, group, "split_positions")?);
    ensure!(splits.len() + 1 == outputs.len(), "DFloat11 split count mismatch");
    let mut tensors = HashMap::new();
    let mut start = 0usize;
    for (i, (name, shape)) in outputs.into_iter().enumerate() {
        let len = shape
            .iter()
            .try_fold(2usize, |n, &v| n.checked_mul(v))
            .context("invalid DFloat11 shape")?;
        let end = start.checked_add(len).context("DFloat11 size overflow")?;
        ensure!(
            len > 0 && splits.get(i).is_none_or(|&pos| pos == (end / 2) as u64),
            "wrong DFloat11 split for {name}"
        );
        let info = TensorInfo {
            dtype: "BF16".into(),
            shape,
            start,
            end,
            ..Default::default()
        };
        ensure!(tensors.insert(name, info).is_none(), "duplicate DFloat11 output");
        start = end;
    }
    let bytes = start;
    ensure!(bytes / 2 == data.sign_mantissa.len(), "DFloat11 tensor shape mismatch");
    if !decode {
        data.read_checkpoint(None)?;
        return Ok(None);
    }
    ensure!(
        bytes < (isize::MAX as usize).saturating_sub(16384) && crate::platform::fits_in_memory(bytes as u64),
        "insufficient memory to expand {group} to {bytes} BF16 bytes. Try 'oxinfer dfloat11 unpack' first"
    );
    let mut v = PageVec::<u64>::zeroed_state(bytes.div_ceil(8));
    // The page-aligned allocation covers all output bytes and every u16 is valid.
    let dst = unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr().cast::<u16>(), bytes / 2) };
    data.read_checkpoint(Some(dst))?;
    Ok(Some(SafeTensors {
        mmap: Storage::Heap(v, bytes, 0),
        tensors,
        metadata: HashMap::new(),
        folds: None,
    }))
}

fn visit(dir: &Path, cfg: &Value, decode: bool, mut emit: impl FnMut(SafeTensors) -> Result<()>) -> Result<usize> {
    let mut layout = Layout::new(cfg)?;
    let mut seen = HashSet::new();
    let mut groups = HashSet::new();
    for p in sources(dir, matches!(layout, Layout::Upstream(_)))? {
        let mut s = SafeTensors::open(&p, false)?;
        let mut names = s
            .names()
            .filter_map(|n| n.strip_suffix(".encoded_exponent").map(str::to_string))
            .collect::<Vec<_>>();
        names.sort();
        for name in &names {
            ensure!(groups.insert(name.clone()), "duplicate DFloat11 group {name}");
            let outputs = layout.tensors(cfg, name)?;
            for (weight, _) in &outputs {
                ensure!(seen.insert(weight.clone()), "duplicate tensor {weight}");
            }
            if let Some(out) = expand(&s, name, outputs, decode).with_context(|| format!("DFloat11 group {name} in {}", p.display()))? {
                emit(out)?;
            }
            for key in PARTS {
                s.tensors.remove(&format!("{name}.{key}"));
            }
        }
        for name in s.names() {
            ensure!(
                !name.rsplit_once('.').is_some_and(|(_, k)| PARTS.contains(&k)),
                "orphan DFloat11 tensor {name}"
            );
            ensure!(seen.insert(name.clone()), "duplicate tensor {name}");
        }
        if !s.tensors.is_empty() && decode {
            // A published layer shard also holds a few small norms. Copy those
            // out so the compressed mapping can be released immediately.
            if !names.is_empty() {
                let mut order: Vec<_> = s.names().cloned().collect();
                order.sort();
                let mut len = 0usize;
                for n in &order {
                    len = len
                        .checked_add(s.bytes(n)?.len())
                        .and_then(|v| v.checked_next_multiple_of(16))
                        .context("DFloat11 shard size overflow")?;
                }
                ensure!(
                    len <= s.len().saturating_add(16 * order.len()) && crate::platform::fits_in_memory(len as u64),
                    "invalid or oversized DFloat11 residual weights"
                );
                let mut v = PageVec::<u64>::zeroed_state(len / 8);
                // All bytes of the new allocation are initialized. Each copy is in bounds by the sum above.
                let buf = unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr().cast::<u8>(), len) };
                let mut start = 0;
                for n in order {
                    let bytes = s.bytes(&n)?;
                    let end = start + bytes.len();
                    buf[start..end].copy_from_slice(bytes);
                    let t = s.tensors.get_mut(&n).unwrap();
                    (t.start, t.end) = (start, end);
                    start = end.next_multiple_of(16);
                }
                s.mmap = Storage::Heap(v, len, 0);
            }
            emit(s)?;
        }
    }
    ensure!(
        !groups.is_empty(),
        "DFloat11 checkpoint contains no complete groups. Download the layer files alongside model.safetensors"
    );
    match layout {
        Layout::Local(shapes) => ensure!(shapes.is_empty(), "missing {} declared DFloat11 tensors", shapes.len()),
        Layout::Upstream(patterns) => {
            let layers = dim(cfg, "num_hidden_layers")?;
            for (re, _) in patterns {
                if re.is_match("model.layers.0") {
                    ensure!(
                        layers <= groups.len() && (0..layers).all(|i| groups.contains(&format!("model.layers.{i}"))),
                        "missing DFloat11 layer files, expected {layers} layers"
                    );
                }
                for name in ["lm_head", "model.embed_tokens"] {
                    ensure!(!re.is_match(name) || groups.contains(name), "missing DFloat11 group {name}");
                }
            }
        }
    }
    Ok(groups.len())
}

/// Validate every compressed stream and split without allocating BF16 weights.
/// Returns the number of groups. The stream format has no content checksum.
pub fn verify(dir: &Path) -> Result<usize> {
    visit(dir, &config(dir)?, false, |_| Ok(()))
}

pub(super) fn open(dir: &Path) -> Result<Option<Vec<SafeTensors>>> {
    let Ok(text) = std::fs::read_to_string(dir.join("config.json")) else {
        return Ok(None);
    };
    if !text.contains("\"dfloat11_config\"") {
        return Ok(None);
    }
    let cfg: Value = serde_json::from_str(&text)?;
    if cfg["dfloat11_config"].is_null() {
        return Ok(None);
    }
    let mut shards = Vec::new();
    visit(dir, &cfg, true, |s| {
        shards.push(s);
        Ok(())
    })?;
    Ok(Some(shards))
}
