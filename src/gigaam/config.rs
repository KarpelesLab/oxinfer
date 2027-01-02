//! Where a GigaAM checkpoint keeps its configuration (the reference's `cfg`, as JSON here):
//!
//! - the Hugging Face repositories: `config.json`, under `cfg.model.cfg` (v3, multilingual) or
//!   `cfg` (v4, multilingual v2), the weights in `pytorch_model.bin` / `model.safetensors`;
//! - a CDN checkpoint (`<name>.ckpt`, `torch.save({"cfg": ..., "state_dict": ...})`): the
//!   pickled configuration beside the weights. Its folder (as [`fetch_cdn`] makes it) has a
//!   `config.json` of `{"model_type": "gigaam", "checkpoint": "<name>.ckpt"}`;
//! - the VAD's `vad_config.json` beside `vad.safetensors`.

use super::weights::Weights;
use crate::torch::PyValue;
use anyhow::{Context, Result, bail};
use serde_json::{Map, Value};
use std::path::{Path, PathBuf};

/// A model configuration and the weights it goes with.
pub struct Checkpoint {
    pub cfg: Value,
    pub weights: Weights,
}

/// The CDN that hosts the reference's checkpoints (`gigaam/__init__.py`'s `_URL_DIR`).
pub const CDN: &str = "https://cdn.chatwm.opensmodel.sberdevices.ru/GigaAM";

/// The checkpoints on the CDN (the reference's model names).
pub const CDN_MODELS: &[&str] = &[
    "v1_ssl",
    "emo",
    "v1_ctc",
    "v1_rnnt",
    "v2_ssl",
    "v2_ctc",
    "v2_rnnt",
    "v3_ssl",
    "v3_ctc",
    "v3_rnnt",
    "v3_e2e_ctc",
    "v3_e2e_rnnt",
    "multilingual_ssl",
    "multilingual_ctc",
    "multilingual_large_ssl",
    "multilingual_large_ctc",
    "v4_ssl",
    "v4_ctc",
    "v4_rnnt",
    "multilingual_v2_ssl",
    "multilingual_v2_rnnt",
    "vad",
];

/// The MD5 of each CDN checkpoint (`gigaam/__init__.py`'s `_MODEL_HASHES`): a download is
/// checked against it ([`fetch_cdn`]).
pub const CDN_MD5: &[(&str, &str)] = &[
    ("vad", "de4f63d34555b07278c7e3022e2b4b7f"),
    ("emo", "7ce76f9535cb254488985057c0d33006"),
    ("v1_ctc", "f027f199e590a391d015aeede2e66174"),
    ("v1_rnnt", "02c758999bcdc6afcb2087ef256d47ef"),
    ("v1_ssl", "dc7f7b231f7f91c4968dc21910e7b396"),
    ("v2_ctc", "e00f59cb5d39624fb30d1786044795bf"),
    ("v2_rnnt", "547460139acfebd842323f59ed54ab54"),
    ("v2_ssl", "cd4cf819c8191a07b9d7edcad111668e"),
    ("v3_ctc", "73413e7be9c6a5935827bfab5c0dd678"),
    ("v3_rnnt", "0fd2c9a1ff66abd8d32a3a07f7592815"),
    ("v3_e2e_ctc", "367074d6498f426d960b25f49531cf68"),
    ("v3_e2e_rnnt", "2730de7545ac43ad256485a462b0a27a"),
    ("v3_ssl", "70cbf5ed7303a0ed242ddb257e9dc6a6"),
    ("multilingual_ctc", "5379d887c53ccd9cb95981e2a1832720"),
    ("multilingual_ssl", "af54fed7a0337eeae7c4a25b2f8779c8"),
    ("multilingual_large_ctc", "79a9adde50dd7f35bbf70927cb6557d0"),
    ("multilingual_large_ssl", "2ef65a2ca413f6e1f99a4df0e86c1cee"),
    ("v4_ctc", "7f81bb7c82588bf3f6956e9ca6ce9451"),
    ("v4_rnnt", "af1027b4fa8b306c7aa1974e4b740fe0"),
    ("v4_ssl", "22f509eba66cd723e06995e650ae99e8"),
    ("multilingual_v2_rnnt", "4c24acddcf2f81d512563067b40ca36d"),
    ("multilingual_v2_ssl", "ea8a54fb545b2e0f89a7f23dd9bcd807"),
];

/// The MD5 the reference checks CDN checkpoint `name` against.
pub fn cdn_md5(name: &str) -> Option<&'static str> {
    CDN_MD5.iter().find(|(n, _)| *n == name).map(|(_, h)| *h)
}

/// The model configuration inside a `config.json` (`cfg.model.cfg`, `cfg`, or the file itself
/// when it has an `encoder` section).
pub fn model_section(config: &Value) -> Option<&Value> {
    let c = config.get("cfg");
    c.and_then(|c| c.get("model"))
        .and_then(|m| m.get("cfg"))
        .filter(|v| v.get("encoder").is_some())
        .or(c.filter(|v| v.get("encoder").is_some()))
        .or(Some(config).filter(|v| v.get("encoder").is_some()))
}

/// A pickled value as JSON: dicts with string keys, lists, numbers; OmegaConf containers as
/// their content; anything else null.
pub fn py_to_json(v: &PyValue) -> Value {
    match v {
        PyValue::None => Value::Null,
        PyValue::Bool(b) => Value::Bool(*b),
        PyValue::Int(i) => Value::from(*i),
        PyValue::Float(f) => serde_json::Number::from_f64(*f).map_or(Value::Null, Value::Number),
        PyValue::Str(s) => Value::String(s.clone()),
        PyValue::List(l) | PyValue::Tuple(l) => Value::Array(l.iter().map(py_to_json).collect()),
        PyValue::Dict(d) => {
            let mut m = Map::new();
            for (k, v) in d {
                let key = match k {
                    PyValue::Str(s) => s.clone(),
                    PyValue::Int(i) => i.to_string(),
                    _ => continue,
                };
                m.insert(key, py_to_json(v));
            }
            Value::Object(m)
        }
        // OmegaConf containers and nodes (pickled DictConfig, ListConfig, AnyNode, ...):
        // their `_content` / `_val`.
        PyValue::Built(class, _, state) if class.starts_with("omegaconf.") => match (state.get("_content"), state.get("_val")) {
            (Some(c), _) => py_to_json(c),
            (None, Some(v)) => py_to_json(v),
            _ => Value::Null,
        },
        _ => Value::Null,
    }
}

/// Resolves OmegaConf's whole-value interpolations (`"${labels}"`, `"${a.b}"`) against `root`.
pub fn resolve_interpolations(root: &Value) -> Value {
    fn walk(v: &Value, root: &Value, depth: usize) -> Value {
        match v {
            Value::String(s) if depth < 16 => match s.strip_prefix("${").and_then(|r| r.strip_suffix('}')) {
                Some(path) if !path.contains(['$', '{', '}', ':']) => {
                    let mut cur = root;
                    for k in path.split('.') {
                        match cur.get(k) {
                            Some(n) => cur = n,
                            None => return v.clone(),
                        }
                    }
                    walk(cur, root, depth + 1)
                }
                _ => v.clone(),
            },
            Value::Array(a) => Value::Array(a.iter().map(|x| walk(x, root, depth)).collect()),
            Value::Object(m) => Value::Object(m.iter().map(|(k, x)| (k.clone(), walk(x, root, depth))).collect()),
            _ => v.clone(),
        }
    }
    walk(root, root, 0)
}

/// A JSON list of strings (`id2name`: a list, or a dict of index to name).
pub fn string_list(v: &Value) -> Option<Vec<String>> {
    match v {
        Value::Array(a) => a.iter().map(|x| x.as_str().map(str::to_string)).collect(),
        Value::Object(m) => {
            let mut items: Vec<(usize, String)> = m
                .iter()
                .map(|(k, v)| Some((k.parse().ok()?, v.as_str()?.to_string())))
                .collect::<Option<_>>()?;
            items.sort();
            Some(items.into_iter().map(|(_, s)| s).collect())
        }
        _ => None,
    }
}

/// A CDN checkpoint file: its configuration and weights.
pub fn load_ckpt(path: &Path) -> Result<Checkpoint> {
    let bytes = std::fs::read(path).with_context(|| path.display().to_string())?;
    let obj = crate::torch::read_object(&bytes).with_context(|| path.display().to_string())?;
    drop(bytes);
    let cfg = resolve_interpolations(&obj.get("cfg").map(py_to_json).unwrap_or(Value::Null));
    if cfg.get("encoder").is_none() {
        bail!("{}: no model configuration (cfg) in the checkpoint", path.display());
    }
    let files = crate::safetensors::ModelFiles::open_file(path, true)?;
    let prefix = if files.names().any(|n| n.starts_with("state_dict.")) {
        "state_dict."
    } else {
        ""
    };
    Ok(Checkpoint {
        cfg,
        weights: Weights::new(files, prefix),
    })
}

/// The configuration and weights of the checkpoint in `dir`.
pub fn load_config(dir: &Path) -> Result<Checkpoint> {
    // A GGUF conversion (transcribe.cpp's, audio.cpp's).
    if crate::gguf::is_gguf(dir) {
        return super::gguf::load(dir);
    }
    let cj = dir.join("config.json");
    if crate::fsx::exists(&cj) {
        let raw: Value = serde_json::from_slice(&std::fs::read(&cj)?).with_context(|| cj.display().to_string())?;
        if let Some(ck) = raw.get("checkpoint").and_then(Value::as_str) {
            return load_ckpt(&dir.join(ck));
        }
        // istupakov's onnx-asr exports (`gigaam-v3-onnx`, ...) say `model_type: gigaam` too.
        let onnx = std::fs::read_dir(dir).is_ok_and(|rd| rd.flatten().any(|e| e.path().extension().is_some_and(|x| x == "onnx")));
        if onnx && model_section(&raw).is_none() {
            bail!(
                "{}: an ONNX export of GigaAM (onnx-asr): not read here (its graph, not a checkpoint); the same weights are ai-sage/GigaAM-v3@REVISION (or gigaam:NAME)",
                dir.display()
            );
        }
        let cfg = model_section(&raw)
            .with_context(|| format!("{}: no GigaAM model configuration", cj.display()))?
            .clone();
        return Ok(Checkpoint {
            cfg,
            weights: Weights::open_dir(dir)?,
        });
    }
    // A folder with one CDN checkpoint and no config.json.
    if let Some(p) = single_ckpt(dir) {
        return load_ckpt(&p);
    }
    bail!("{}: no config.json and no GigaAM checkpoint (.ckpt)", dir.display())
}

fn single_ckpt(dir: &Path) -> Option<PathBuf> {
    let mut found: Vec<PathBuf> = std::fs::read_dir(dir)
        .ok()?
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|e| e == "ckpt"))
        .collect();
    (found.len() == 1).then(|| found.remove(0))
}

/// Whether the reference downloads a tokenizer beside checkpoint `name`
/// (`_download_tokenizer`: v1 RNN-T and the e2e models).
pub fn cdn_tokenizer(name: &str) -> bool {
    name == "v1_rnnt" || name.contains("e2e")
}

/// Exact source names only. A CDN key is never an arbitrary path or repository.
pub(crate) fn cdn_name(source: &str) -> Option<&str> {
    source.strip_prefix("gigaam:").filter(|n| CDN_MODELS.contains(n))
}

/// The tasks handled by the ASR loader. The VAD has a separate loader.
pub(crate) fn cdn_kind(name: &str) -> Option<super::Kind> {
    match name {
        "vad" => None,
        "emo" => Some(super::Kind::Emo),
        _ if !CDN_MODELS.contains(&name) => None,
        _ if name.ends_with("_ssl") => Some(super::Kind::Ssl),
        _ => Some(super::Kind::Asr),
    }
}

fn cdn_tokenizers(name: &str) -> Vec<String> {
    let mut toks = Vec::new();
    if cdn_tokenizer(name) {
        toks.push(format!("{name}_tokenizer.model"));
    }
    if name == "v4_rnnt" || name == "multilingual_v2_rnnt" {
        toks.push(format!("{name}_raw_tokenizer.model"));
        toks.push(format!("{name}_e2e_tokenizer.model"));
    }
    toks
}

/// The final files a successful CDN fetch writes. The config must point
/// at this exact checkpoint and all tokenizers must be present.
pub(crate) fn cdn_ready(dir: &Path, name: &str) -> bool {
    let present = |file: &str| dir.join(file).metadata().is_ok_and(|m| m.is_file() && m.len() != 0);
    let ckpt = format!("{name}.ckpt");
    if name == "vad" {
        return dir
            .join(&ckpt)
            .metadata()
            .is_ok_and(|m| m.is_file() && m.len() == super::vad::CDN_BYTES);
    }
    cdn_kind(name).is_some()
        && present(&ckpt)
        && cdn_tokenizers(name).iter().all(|t| present(t))
        && crate::fsx::read(&dir.join("config.json"))
            .ok()
            .and_then(|b| serde_json::from_slice::<Value>(&b).ok())
            .is_some_and(|v| v["model_type"] == super::MODEL_TYPE && v["model_name"] == name && v["checkpoint"] == ckpt)
}

/// Fetches CDN checkpoint `name` (and its tokenizer) into `<cache>/gigaam--<name>/` with a
/// `config.json` pointing at it, and returns the folder. The v4 and multilingual v2 dual-head
/// models' two tokenizers come along too.
#[cfg(feature = "hf")]
pub fn fetch_cdn(name: &str, cache_dir: Option<&Path>) -> Result<PathBuf> {
    if !CDN_MODELS.contains(&name) {
        bail!("gigaam:{name}: not a GigaAM model name (one of {})", CDN_MODELS.join(", "));
    }
    let dir = cache_dir
        .map(Path::to_path_buf)
        .unwrap_or_else(crate::hf::cache_root)
        .join(format!("gigaam--{name}"));
    std::fs::create_dir_all(&dir)?;
    let ckpt = format!("{name}.ckpt");
    // Checked against the reference's MD5 (a download that does not match is fetched again, and
    // refused when it does not match twice; a cached one is checked once, then recorded).
    let (label, url) = (format!("gigaam:{name}"), format!("{CDN}/{ckpt}"));
    match cdn_md5(name) {
        _ if name == "vad" => crate::hf::fetch_release(super::vad::CDN_ID, cache_dir)?.join(&ckpt),
        Some(md5) => crate::hf::fetch_url_md5(&label, &dir, &ckpt, &url, md5)?,
        None => crate::hf::fetch_url(&label, &dir, &ckpt, &url)?,
    };
    for t in cdn_tokenizers(name) {
        crate::hf::fetch_url(&format!("gigaam:{name}"), &dir, &t, &format!("{CDN}/{t}"))?;
    }
    let cj = dir.join("config.json");
    if !crate::fsx::exists(&cj) {
        let v = serde_json::json!({"model_type": super::MODEL_TYPE, "model_name": name, "checkpoint": ckpt});
        std::fs::write(&cj, serde_json::to_vec_pretty(&v)?)?;
    }
    Ok(dir)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sections() {
        let v3 = serde_json::json!({"model_type": "gigaam", "cfg": {"model": {"cfg": {"encoder": {"n_layers": 16}}}}});
        assert_eq!(model_section(&v3).unwrap()["encoder"]["n_layers"], 16);
        let v4 = serde_json::json!({"model_type": "gigaam", "cfg": {"encoder": {"x": 1}}});
        assert_eq!(model_section(&v4).unwrap()["encoder"]["x"], 1);
        let vad = serde_json::json!({"model_name": "vad", "encoder": {"y": 2}});
        assert_eq!(model_section(&vad).unwrap()["encoder"]["y"], 2);
        assert!(model_section(&serde_json::json!({"model_type": "gigaam"})).is_none());
        // Every CDN checkpoint has the reference's MD5.
        for n in CDN_MODELS {
            assert!(cdn_md5(n).is_some_and(|h| h.len() == 32), "{n}");
        }
        let r = resolve_interpolations(&serde_json::json!({"labels": ["a", "b"], "decoding": {"vocabulary": "${labels}"}}));
        assert_eq!(r["decoding"]["vocabulary"], serde_json::json!(["a", "b"]));
        assert_eq!(
            string_list(&serde_json::json!({"1": "b", "0": "a"})).unwrap(),
            vec!["a".to_string(), "b".to_string()]
        );
    }
}
