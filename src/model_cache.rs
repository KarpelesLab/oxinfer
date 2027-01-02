//! The model cache on disk: the folders repo ids are fetched into (`$OXINFER_CACHE`, default
//! `~/.cache/oxinfer/hub`, one `org--name` folder per repository; see `crate::hf`), listed with
//! their size and when they were last used, and removed one at a time (`oxinfer models list`,
//! `oxinfer models rm`, the web GUI's storage page, `oxi_cache_list` / `oxi_cache_remove` in the C
//! API).
//!
//! Nothing here fetches anything, so it works without the `hf` feature. [`remove`] only ever
//! deletes a direct child of the cache directory, named by its folder name (`org--name`) or its
//! repo id (`org/name`): names with path separators, `..`, a leading dot or a NUL are refused, and
//! the folder's resolved location must be inside the resolved cache directory (a symbolic link in
//! the cache is removed as a link, never followed).

use anyhow::{Context, Result, bail};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

mod component;
pub(crate) mod select;

pub use component::Component;
pub(crate) use component::component;

// Keep exact paths from each source. Only a bare repository ID assembles
// a pipeline. File and :QUANT requests still select individual components.
pub(crate) struct Bundle {
    #[cfg(feature = "hf")]
    pub base_repo: &'static str,
    pub repo: &'static str,
    pub weights: &'static [&'static str],
    pub base: &'static [&'static str],
}

pub(crate) fn qwen21_pipeline(repo: &str) -> Option<Bundle> {
    use crate::qwen_image::{heretic, omni};
    let (repo, weights, base): (_, &[_], _) = match repo {
        omni::REPO => (omni::REPO, &[omni::TRANSFORMER], omni::BASE_FILES),
        heretic::REPO => (heretic::REPO, &[heretic::ENCODER, heretic::PROJECTOR], heretic::BASE_FILES),
        _ => return None,
    };
    Some(Bundle {
        #[cfg(feature = "hf")]
        base_repo: omni::BASE,
        repo,
        weights,
        base,
    })
}

/// A repository assembled with specific files from a second, compatible checkpoint.
pub(crate) fn bundle(repo: &str) -> Option<Bundle> {
    use crate::decide::jeff;
    if repo == jeff::REPO {
        Some(Bundle {
            #[cfg(feature = "hf")]
            base_repo: jeff::BASE,
            repo: jeff::REPO,
            weights: jeff::ROUTER_FILES,
            base: jeff::BASE_FILES,
        })
    } else {
        qwen21_pipeline(repo)
    }
}

impl Bundle {
    pub(crate) fn ready(&self, dir: &Path) -> bool {
        self.weights.iter().chain(self.base).all(|name| dir.join(name).is_file())
    }
}

/// The file a load writes in a model's folder to record when it was last used ([`touch`]).
pub const LAST_USED_FILE: &str = ".oxinfer-last-used";

/// One folder of the cache.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct Entry {
    /// The folder name (`Qwen--Qwen3.5-0.8B`).
    pub name: String,
    /// The repo id it holds (`Qwen/Qwen3.5-0.8B`) or the native CDN ID (`gigaam:v3_ssl`).
    pub repo: Option<String>,
    pub path: PathBuf,
    /// Bytes of its files (symbolic links not followed).
    pub bytes: u64,
    pub files: usize,
    /// Seconds since the epoch of the newest file.
    pub modified: Option<u64>,
    /// Seconds since the epoch of the last load by oxinfer ([`touch`]), when recorded.
    pub last_used: Option<u64>,
    /// The GGUF model files in it (relative paths; vision projectors and n-gram tables left out), sorted.
    pub ggufs: Vec<String>,
    // Includes the later shards. Keep the lengths from the very same
    // directory walk as the file count and total bytes.
    gguf_bytes: BTreeMap<String, u64>,
    /// Files only used inside another model's pipeline.
    pub component: Option<&'static Component>,
    /// It holds a model's configuration (`config.json`, `model_index.json`, `modules.json`,
    /// `meta.yaml`), a GGUF file, a checkpoint of the voice isolator or the checkpoints of a
    /// Demucs model: something a loader can open, though weights may still be missing (an
    /// interrupted download). Always false for a known supporting component.
    pub usable: bool,
}

impl Entry {
    /// The model specs that load what is in the folder: `org/name` for a repository with a
    /// configuration, `org/name:QUANT` for each GGUF file (or its path when no quant suffix can
    /// be told), the folder's path for the others; for the Demucs checkpoints' folder, the names
    /// of the models whose files are all there (`htdemucs`, ...).
    pub fn specs(&self) -> Vec<String> {
        self.checkpoints().into_iter().map(|(spec, _)| spec).collect()
    }

    /// Loadable specs and bytes per checkpoint. For GGUFs, count the
    /// selected weights and their shards. The entry's own byte count
    /// remains the disk usage of the entire folder.
    pub(crate) fn checkpoints(&self) -> Vec<(String, u64)> {
        if !self.usable {
            return Vec::new();
        }
        let folder = |spec| (spec, self.bytes);
        if let Some(pipeline) = self.repo.as_deref().and_then(bundle) {
            return vec![folder(pipeline.repo.to_owned())];
        }
        if self.name == crate::demucs::CACHE_FOLDER {
            return crate::demucs::MODELS
                .iter()
                .filter_map(|m| crate::demucs::cached_bytes(&self.path, m.0).map(|n| (m.0.to_owned(), n)))
                .collect();
        }
        if let Some(repo) = self.repo.as_deref().filter(|r| crate::zonos::small::bundle::is_repo(r)) {
            return crate::zonos::small::bundle::BACKBONES
                .into_iter()
                .filter_map(|(q, file)| Some((format!("{repo}:{q}"), self.weight_bytes(file)?)))
                .collect();
        }
        // A ZONOS3 repository: its GGUF files are the parts of one model, named by the repo id.
        if crate::zonos::is_zonos(&self.path) {
            return vec![folder(
                self.repo.clone().unwrap_or_else(|| self.path.to_string_lossy().into_owned()),
            )];
        }
        let mut out: Vec<_> = select::gguf_selections(self.repo.as_deref().unwrap_or_default(), &self.ggufs)
            .into_iter()
            .filter_map(|(g, q, _)| {
                let bytes = self.weight_bytes(g)?;
                let model = match (&self.repo, q) {
                    (Some(r), Some(q)) if g.ends_with(".gguf") => format!("{r}:{q}"),
                    _ => self.path.join(g).to_string_lossy().into_owned(),
                };
                Some((model, bytes))
            })
            .collect();
        if let Some(repo) = self.repo.as_deref().filter(|r| mixed_repo(r)) {
            if has_base(&self.path) {
                out.push(folder(repo.to_owned()));
            }
        } else if self.ggufs.is_empty() || has_config(&self.path) {
            match &self.repo {
                Some(r) if self.ggufs.is_empty() => out.push(folder(r.clone())),
                _ => out.push(folder(self.path.to_string_lossy().into_owned())),
            }
        }
        out.dedup();
        out
    }

    fn weight_bytes(&self, name: &str) -> Option<u64> {
        let first = self.gguf_bytes.get(name).copied().filter(|&n| n > 0)?;
        if self.repo.as_deref().is_some_and(crate::zonos::small::bundle::is_repo) {
            return crate::zonos::small::bundle::COMPANIONS.iter().try_fold(first, |n, f| {
                Some(n.saturating_add(*self.gguf_bytes.get(*f).filter(|&&size| size > 0)?))
            });
        }
        if crate::ajax::gguf_quant(name).is_some() {
            return Some(first.saturating_add(*self.gguf_bytes.get(crate::ajax::GGUF_ADAPTER).filter(|&&n| n > 0)?));
        }
        let Some((pre, _, count, digits)) = crate::gguf::split_name(name) else {
            return Some(first);
        };
        if count == 0 {
            return None;
        }
        let mut size = first;
        for i in 2..=count {
            let part = format!("{pre}-{i:0digits$}-of-{count:0digits$}.gguf");
            let Some(&bytes) = self.gguf_bytes.get(&part) else {
                // A shared table can have an unrelated name. Ask the
                // loader only when the ordinary numbered parts fall short.
                let parts = crate::gguf::split_files(&self.path.join(name)).ok()?;
                return parts.iter().try_fold(0u64, |size, p| {
                    let md = p.metadata().ok()?;
                    (md.is_file() && md.len() > 0).then(|| size.saturating_add(md.len()))
                });
            };
            if bytes == 0 {
                return None;
            }
            size = size.saturating_add(bytes);
        }
        Some(size)
    }

    pub fn to_json(&self) -> serde_json::Value {
        let models = self.checkpoints();
        serde_json::json!({
            "name": self.name,
            "repo": self.repo,
            "path": self.path.display().to_string(),
            "bytes": self.bytes,
            "files": self.files,
            "modified": self.modified,
            "last_used": self.last_used,
            "ggufs": self.ggufs,
            "component": self.component,
            "usable": self.usable && !models.is_empty(),
            "specs": models.iter().map(|(spec, _)| spec).collect::<Vec<_>>(),
            "checkpoints": models.iter().map(|(model, bytes)| serde_json::json!({"model":model,"bytes":bytes})).collect::<Vec<_>>(),
        })
    }
}

/// The quant suffix of a GGUF file name, as `org/name:QUANT` matches it (`Llama-3.2-1B-Q4_K_M.gguf`
/// gives `Q4_K_M`; the first part of a split file gives the quant of the whole).
pub fn gguf_quant(file: &str) -> Option<String> {
    let base = file.rsplit('/').next().unwrap_or(file);
    let stem = base.strip_suffix(".gguf").or_else(|| base.strip_suffix(".GGUF"))?;
    let stem = match crate::gguf::split_name(base) {
        Some((pre, 1, _, _)) => pre.to_string(),
        Some(_) => return None,
        None => stem.to_string(),
    };
    let (_, q) = stem.rsplit_once(['-', '.'])?;
    (!q.is_empty()).then(|| q.to_string())
}

/// What every [`pick_quant_message`] says.
pub const PICK_QUANT: &str = "holds GGUF files";

/// What a repository of GGUF files named without a quant is answered: `repo` holds the GGUF
/// model files `files` (repository paths) and none of them was asked for. Names the quants
/// `repo:QUANT` takes ([`gguf_quant`] of each file; sidecars and the later parts of split files
/// left out) and one of them to try: a 4-bit one when the repository has it (`Q4_K_M`,
/// then `Q4_0`, `Q4_K_S`, `Q4_K`), else `Q8_0`, else the first.
///
/// The message holds [`PICK_QUANT`], by which the server tells this answer from a failed load.
pub fn pick_quant_message(repo: &str, files: &[&str]) -> String {
    let sidecar = |f: &str| {
        let base = f.rsplit('/').next().unwrap_or(f).to_ascii_lowercase();
        ["mtp-", "dflash-", "mmproj"].iter().any(|p| base.starts_with(p))
            || crate::gguf::is_dspark_name(&base)
            || crate::gguf::is_ngram_name(&base)
    };
    let mut quants: Vec<String> = Vec::new();
    let mut unnamed: Vec<&str> = Vec::new();
    for f in files.iter().filter(|f| !sidecar(f)) {
        match gguf_quant(f) {
            Some(q) if !quants.iter().any(|x| x.eq_ignore_ascii_case(&q)) => quants.push(q),
            Some(_) => {}
            // (A later part of a split file is its first part's.)
            None if crate::gguf::split_name(f).is_some() => {}
            None => unnamed.push(f),
        }
    }
    let Some(first) = quants.first() else {
        return format!(
            "{repo} holds GGUF files, none with a quant in its name; name the file as {repo}/FILE: {}",
            files.join(", ")
        );
    };
    let pick = ["Q4_K_M", "Q4_0", "Q4_K_S", "Q4_K", "Q8_0"]
        .iter()
        .find_map(|p| quants.iter().find(|q| q.eq_ignore_ascii_case(p)))
        .unwrap_or(first);
    let mut msg = format!(
        "{repo} holds GGUF files; pick one as {repo}:QUANT, for example {repo}:{pick} (its quants: {})",
        quants.join(", ")
    );
    if !unnamed.is_empty() {
        msg.push_str(&format!("; without a quant in the name: {}", unnamed.join(", ")));
    }
    msg
}

/// The cache directory: `cache_dir`, else `$OXINFER_CACHE`, else `~/.cache/oxinfer/hub`.
pub fn root(cache_dir: Option<&Path>) -> PathBuf {
    cache_dir.map(Path::to_path_buf).unwrap_or_else(crate::advisor::default_cache_dir)
}

// A repository can publish both its safetensors and several independent
// GGUFs. A quant download alone must never make the larger base look ready.
pub(crate) fn mixed_repo(repo: &str) -> bool {
    crate::advisor::lookup(repo).is_some_and(|m| matches!(m.source, crate::advisor::Source::Safetensors))
        && crate::advisor::CATALOG
            .iter()
            .any(|m| m.repo.split_once(':').is_some_and(|(r, _)| r.eq_ignore_ascii_case(repo)))
}

pub(crate) fn has_base(dir: &Path) -> bool {
    if !dir.join("config.json").is_file() {
        return false;
    }
    let index = dir.join("model.safetensors.index.json");
    dir.join("model.safetensors").is_file()
        || (index.metadata().is_ok_and(|m| m.is_file() && m.len() <= 16 << 20)
            && crate::safetensors::indexed_shards(dir, &index).is_ok_and(|v| !v.is_empty() && v.iter().all(|p| p.is_file())))
}

// One cache root per survey. Read each repository at most once, and
// check every part even in a build that only opens local files.
#[derive(Default)]
pub(crate) struct QuantFiles {
    #[cfg(feature = "hf")]
    repos: std::collections::HashMap<String, crate::hf::CachedGgufs>,
    #[cfg(not(feature = "hf"))]
    repos: std::collections::HashMap<String, Entry>,
}

impl QuantFiles {
    pub(crate) fn find(&mut self, repo: &str, quant: &str, cache: Option<&Path>) -> Option<(PathBuf, u64)> {
        #[cfg(feature = "hf")]
        {
            self.repos
                .entry(repo.to_owned())
                .or_insert_with(|| crate::hf::CachedGgufs::read(repo, cache))
                .find(quant)
        }
        #[cfg(not(feature = "hf"))]
        {
            use std::collections::hash_map;
            let e = match self.repos.entry(repo.to_owned()) {
                hash_map::Entry::Occupied(e) => e.into_mut(),
                hash_map::Entry::Vacant(e) => e.insert(entry_at(&root(cache).join(repo.replace('/', "--"))).ok()?),
            };
            let files = e.ggufs.iter().filter_map(|g| Some((g.as_str(), select::gguf_stem(g)?)));
            let names = select::gguf_hits(files, quant);
            let [name] = names.as_slice() else { return None };
            Some((e.path.join(name), e.weight_bytes(name)?))
        }
    }
}

#[cfg(all(feature = "server", not(target_arch = "wasm32")))]
pub(crate) fn cached_quant(repo: &str, quant: &str, cache: Option<&Path>) -> Option<PathBuf> {
    QuantFiles::default().find(repo, quant, cache).map(|(path, _)| path)
}

fn has_config(dir: &Path) -> bool {
    // (The voice isolator's repository has no configuration: its checkpoints stand for it.)
    ["config.json", "model_index.json", "modules.json", "meta.yaml"]
        .iter()
        .chain(&crate::voice_isolator::FILES)
        .any(|f| dir.join(f).is_file())
}

fn secs(t: std::io::Result<std::time::SystemTime>) -> Option<u64> {
    t.ok()?.duration_since(UNIX_EPOCH).ok().map(|d| d.as_secs())
}

#[derive(Default)]
struct Inventory {
    bytes: u64,
    files: usize,
    modified: Option<u64>,
    gguf_bytes: BTreeMap<String, u64>,
}

/// Walks `dir` without following links.
fn walk(dir: &Path, rel: &str, depth: usize, acc: &mut Inventory) {
    let Ok(rd) = std::fs::read_dir(dir) else { return };
    for e in rd.flatten() {
        // DirEntry::metadata never follows a symlink. Only directories
        // and actual model files need a relative path in the inventory.
        let Ok(md) = e.metadata() else { continue };
        let name = e.file_name();
        let name = name.to_string_lossy();
        let relative = || {
            if rel.is_empty() {
                name.to_string()
            } else {
                format!("{rel}/{name}")
            }
        };
        if md.is_dir() {
            if depth < 8 {
                walk(&e.path(), &relative(), depth + 1, acc);
            }
        } else if md.is_file() {
            if name == LAST_USED_FILE {
                continue;
            }
            acc.bytes += md.len();
            acc.files += 1;
            acc.modified = acc.modified.max(secs(md.modified()));
            if !name.as_bytes().last_chunk::<5>().is_some_and(|s| s.eq_ignore_ascii_case(b".gguf")) {
                continue;
            }
            if !crate::gguf::is_mmproj_name(&name) && !crate::gguf::is_ngram_name(&name) {
                let path = relative();
                if !crate::minicpmo::auxiliary(&path) {
                    acc.gguf_bytes.insert(path, md.len());
                }
            }
        }
    }
}

/// The entry for the folder at `path` (a direct child of the cache).
pub fn entry_at(path: &Path) -> Result<Entry> {
    let md = path.symlink_metadata().with_context(|| format!("{}", path.display()))?;
    let name = path.file_name().context("no folder name")?.to_string_lossy().into_owned();
    let mut acc = Inventory::default();
    let target = if md.file_type().is_symlink() {
        std::fs::canonicalize(path).ok()
    } else {
        Some(path.to_path_buf())
    };
    if let Some(t) = &target {
        if t.is_dir() {
            walk(t, "", 0, &mut acc);
        } else if let Ok(m) = t.metadata() {
            acc.bytes = m.len();
            acc.files = 1;
            acc.modified = secs(m.modified());
        }
    }
    let mut ggufs: Vec<_> = acc
        .gguf_bytes
        .keys()
        .filter(|g| !matches!(crate::gguf::split_name(g), Some((_, i, _, _)) if i != 1))
        .filter(|g| {
            !g.eq_ignore_ascii_case(crate::ajax::GGUF_ADAPTER)
                && (crate::ajax::gguf_quant(g).is_none() || acc.gguf_bytes.get(crate::ajax::GGUF_ADAPTER).is_some_and(|&n| n > 0))
        })
        .cloned()
        .collect();
    let last_used = std::fs::read_to_string(path.join(LAST_USED_FILE))
        .ok()
        .and_then(|s| s.trim().parse().ok())
        .or_else(|| secs(std::fs::metadata(path.join(LAST_USED_FILE)).and_then(|m| m.modified())));
    // GigaAM's CDN is not a Hugging Face repository. Its cache writer
    // stores the source as gigaam--NAME, including the original .ckpt.
    let cdn = name.strip_prefix("gigaam--").filter(|n| {
        crate::gigaam::config::CDN_MODELS.contains(n) && (path.join(format!("{n}.ckpt")).is_file() || crate::gigaam::is_gigaam(path))
    });
    let repo = cdn.map(|n| format!("gigaam:{n}")).or_else(|| {
        name.split_once("--")
            .filter(|(o, n)| !o.is_empty() && !n.is_empty() && !n.contains("--"))
            .map(|(o, n)| format!("{o}/{n}"))
    });
    let small = repo.as_deref().is_some_and(crate::zonos::small::bundle::is_repo);
    if small {
        use crate::zonos::small::bundle::{BACKBONES, COMPANIONS};
        let have = |name: &str| acc.gguf_bytes.get(name).is_some_and(|&n| n > 0);
        ggufs.retain(|g| BACKBONES.iter().any(|(_, name)| name == g) && have(g) && COMPANIONS.iter().all(|f| have(f)));
    }
    let component = component(repo.as_deref().unwrap_or(&name));
    Ok(Entry {
        component,
        usable: if component.is_some() {
            false
        } else if small {
            !ggufs.is_empty()
        } else if let Some(n) = cdn {
            crate::gigaam::config::cdn_ready(path, n)
        } else if repo.as_deref().is_some_and(crate::magi2::is_repo) || crate::magi2::is_preview_dir(path) {
            cfg!(feature = "media") && crate::magi2::preview_ready(path)
        } else if let Some(ready) = repo.as_deref().and_then(|r| crate::ajax::ready(r, path)) {
            ready
        } else if let Some(pipeline) = repo.as_deref().and_then(bundle) {
            pipeline.ready(path)
        } else {
            has_config(path) || !ggufs.is_empty() || (name == crate::demucs::CACHE_FOLDER && !crate::demucs::cached_models(path).is_empty())
        },
        repo,
        path: path.to_path_buf(),
        bytes: acc.bytes,
        files: acc.files,
        modified: acc.modified,
        last_used,
        ggufs,
        gguf_bytes: acc.gguf_bytes,
        name,
    })
}

/// Every folder of the cache, by name. A cache directory that does not exist is empty.
pub fn list(cache_dir: Option<&Path>) -> Result<Vec<Entry>> {
    let root = root(cache_dir);
    let rd = match std::fs::read_dir(&root) {
        Ok(rd) => rd,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(e).with_context(|| format!("read {}", root.display())),
    };
    let mut out: Vec<Entry> = rd
        .flatten()
        .filter(|e| !e.file_name().to_string_lossy().starts_with('.'))
        .filter(|e| e.file_type().is_ok_and(|t| t.is_dir() || t.is_symlink()))
        .filter_map(|e| entry_at(&e.path()).ok())
        .collect();
    out.sort_by_cached_key(|a| a.name.to_lowercase());
    Ok(out)
}

/// A model given as one file of a repository, `org/name/path/in/repo` (the catalog's Sulphur-3
/// transformers): the repository and the path. None for a repo id, `org/name:QUANT`, or anything
/// that is not such a name (an absolute path, an empty or dotted component).
pub fn file_spec(spec: &str) -> Option<(String, String)> {
    let parts: Vec<&str> = spec.split('/').collect();
    if parts.len() < 3 || spec.contains(':') || parts.iter().any(|s| s.is_empty() || s.starts_with('.') || s.contains('\\')) {
        return None;
    }
    Some((format!("{}/{}", parts[0], parts[1]), parts[2..].join("/")))
}

/// The folder name of a cache entry given as a folder name (`org--name`) or a repo id
/// (`org/name`, `org/name:QUANT`): refused unless it is one plain path component.
pub fn folder_name(name: &str) -> Result<String> {
    let name = name.trim();
    if crate::demucs::is_model_name(name) {
        return Ok(crate::demucs::CACHE_FOLDER.into());
    }
    if let Some(n) = crate::gigaam::config::cdn_name(name) {
        return Ok(format!("gigaam--{n}"));
    }
    let name = match name.split_once(':') {
        // org/name:QUANT names the repo's folder.
        Some((repo, _)) if repo.split('/').count() == 2 => repo,
        _ => name,
    };
    // (LTX-2.5's files are those of its public mirror.)
    let name = crate::ltx::fetch_repo(name);
    let folder = match name.split('/').collect::<Vec<_>>()[..] {
        [one] => one.to_string(),
        [org, repo] if !org.is_empty() && !repo.is_empty() => format!("{org}--{repo}"),
        _ => bail!("{name:?}: not a cache folder name or a repo id (org/name)"),
    };
    if folder.is_empty()
        || folder.starts_with('.')
        || folder.contains(['/', '\\', '\0', ':'])
        || folder == ".."
        || Path::new(&folder).components().count() != 1
    {
        bail!("{name:?}: not a cache folder name");
    }
    Ok(folder)
}

/// The path of the cache entry `name` ([`folder_name`]), checked to be a direct child of the cache
/// directory once resolved. Errors when there is no such entry.
pub fn locate(name: &str, cache_dir: Option<&Path>) -> Result<PathBuf> {
    let folder = folder_name(name)?;
    let root = root(cache_dir);
    let path = root.join(&folder);
    let md = path
        .symlink_metadata()
        .with_context(|| format!("{name}: not in the cache ({})", root.display()))?;
    if !md.file_type().is_symlink() {
        // Resolved, the entry must sit directly in the resolved cache directory.
        let real_root = std::fs::canonicalize(&root).with_context(|| format!("{}", root.display()))?;
        let real = std::fs::canonicalize(&path).with_context(|| format!("{}", path.display()))?;
        if real.parent() != Some(real_root.as_path()) || real == real_root {
            bail!("{name}: resolves outside the cache directory");
        }
    }
    Ok(path)
}

/// The top-level cache folder holding the files of model `source` (a repo id, `org/name:QUANT`,
/// or a path inside the cache), if it is in the cache.
pub fn folder_of(source: &str, cache_dir: Option<&Path>) -> Option<PathBuf> {
    let root = root(cache_dir);
    let p = Path::new(source);
    if p.is_absolute() || p.exists() {
        let real_root = std::fs::canonicalize(&root).ok()?;
        let real = std::fs::canonicalize(p).ok()?;
        let rel = real.strip_prefix(&real_root).ok()?;
        let first = rel.components().next()?;
        return Some(root.join(first.as_os_str()));
    }
    let folder = folder_name(source).ok()?;
    let path = root.join(folder);
    path.exists().then_some(path)
}

/// Records now as the last use of the cache folder holding `source` (a small file in it), when
/// it is in the cache. Errors are ignored: this is bookkeeping.
pub fn touch(source: &str, cache_dir: Option<&Path>) {
    if let Some(dir) = folder_of(source, cache_dir)
        && dir.is_dir()
    {
        let now = std::time::SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let _ = std::fs::write(dir.join(LAST_USED_FILE), format!("{now}\n"));
    }
}

/// Deletes the cache entry `name` (a folder name `org--name` or a repo id `org/name`; see
/// [`locate`] for what is refused) with everything in it; returns the bytes freed. A symbolic link
/// is removed as a link. The caller checks that the model is not in use.
pub fn remove(name: &str, cache_dir: Option<&Path>) -> Result<u64> {
    if crate::demucs::is_model_name(name.trim()) {
        bail!(
            "{name} shares its cache with other Demucs models. To remove all of them specify {}",
            crate::demucs::CACHE_FOLDER
        );
    }
    let path = locate(name, cache_dir)?;
    let md = path.symlink_metadata()?;
    if md.file_type().is_symlink() {
        std::fs::remove_file(&path).with_context(|| format!("remove {}", path.display()))?;
        return Ok(0);
    }
    let bytes = entry_at(&path).map(|e| e.bytes).unwrap_or(0);
    if md.is_dir() {
        // std's remove_dir_all removes links inside without following them.
        std::fs::remove_dir_all(&path).with_context(|| format!("remove {}", path.display()))?;
    } else {
        std::fs::remove_file(&path).with_context(|| format!("remove {}", path.display()))?;
    }
    Ok(bytes)
}

/// `(free, total)` bytes of the file system holding the cache directory, when the platform says.
pub fn disk_space(cache_dir: Option<&Path>) -> Option<(u64, u64)> {
    crate::platform::disk_space(&root(cache_dir))
}

/// The cache as JSON: `{"path", "free", "total", "entries": [...]}` (the C API's and the web
/// GUI's format).
pub fn to_json(cache_dir: Option<&Path>) -> Result<serde_json::Value> {
    Ok(entries_json(cache_dir, &list(cache_dir)?))
}

/// Allow the web server to attach live status to the same snapshot it serializes.
pub(crate) fn entries_json(cache_dir: Option<&Path>, entries: &[Entry]) -> serde_json::Value {
    let disk = disk_space(cache_dir);
    serde_json::json!({
        "path": root(cache_dir).display().to_string(),
        "free": disk.map(|d| d.0),
        "total": disk.map(|d| d.1),
        "bytes": entries.iter().map(|e| e.bytes).sum::<u64>(),
        "entries": entries.iter().map(Entry::to_json).collect::<Vec<_>>(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp(tag: &str) -> PathBuf {
        let d = crate::testdir::path(&format!("cache-{tag}"));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn names() {
        assert_eq!(folder_name("Qwen/Qwen3-0.6B").unwrap(), "Qwen--Qwen3-0.6B");
        assert_eq!(folder_name("org/repo:Q4_K_M").unwrap(), "org--repo");
        assert_eq!(folder_name("Qwen--Qwen3-0.6B").unwrap(), "Qwen--Qwen3-0.6B");
        for bad in [
            "", "..", ".", "../x", "a/b/c", "/etc", "a\\b", ".hidden", "../..", "a\0b", "/", "c:x",
        ] {
            assert!(folder_name(bad).is_err(), "{bad:?} accepted");
        }
        assert_eq!(gguf_quant("Llama-3.2-1B-Instruct-Q4_K_M.gguf").as_deref(), Some("Q4_K_M"));
        assert_eq!(gguf_quant("model.Q8_0.gguf").as_deref(), Some("Q8_0"));
        assert_eq!(gguf_quant("sub/x-UD-Q2_K_XL-00001-of-00003.gguf").as_deref(), Some("Q2_K_XL"));
        assert_eq!(gguf_quant("x-UD-Q2_K_XL-00002-of-00003.gguf"), None);
    }

    #[test]
    fn file_specs() {
        assert_eq!(
            file_spec("SulphurAI/Sulphur-3/quantized/s3_w4a8.safetensors"),
            Some(("SulphurAI/Sulphur-3".to_string(), "quantized/s3_w4a8.safetensors".to_string()))
        );
        for no in [
            "org/name",
            "org/name:Q4_0",
            "/abs/path/file.safetensors",
            "org/name/../x",
            "org//x",
            "o/n/f.safetensors:1",
        ] {
            assert_eq!(file_spec(no), None, "{no}");
        }
    }

    #[test]
    fn quant_hint() {
        let m = pick_quant_message(
            "city96/FLUX.1-schnell-gguf",
            &[
                "flux1-schnell-F16.gguf",
                "flux1-schnell-Q2_K.gguf",
                "flux1-schnell-Q4_0.gguf",
                "flux1-schnell-Q8_0.gguf",
            ],
        );
        assert_eq!(
            m,
            "city96/FLUX.1-schnell-gguf holds GGUF files; pick one as city96/FLUX.1-schnell-gguf:QUANT, \
             for example city96/FLUX.1-schnell-gguf:Q4_0 (its quants: F16, Q2_K, Q4_0, Q8_0)"
        );
        // Q4_K_M first; split files once; sidecars and projectors not offered.
        let m = pick_quant_message(
            "o/r",
            &[
                "IQ2_XXS/m-IQ2_XXS-00001-of-00002.gguf",
                "IQ2_XXS/m-IQ2_XXS-00002-of-00002.gguf",
                "m-Q4_K_M.gguf",
                "m-Q8_0.gguf",
                "mtp-m-Q8_0.gguf",
                "mmproj-m-F16.gguf",
            ],
        );
        assert!(m.contains("for example o/r:Q4_K_M (its quants: IQ2_XXS, Q4_K_M, Q8_0)"), "{m}");
        // One file, the quant in lower case (isaiahbjork/orpheus-3b-0.1-ft-Q4_K_M-GGUF).
        let m = pick_quant_message("o/r", &["orpheus-3b-0.1-ft-q4_k_m.gguf"]);
        assert!(m.contains("for example o/r:q4_k_m (its quants: q4_k_m)"), "{m}");
        let m = pick_quant_message("o/r", &["m-IQ2_S-00001-of-00002.gguf", "ngram/m-ngram-Q8_0.gguf"]);
        assert!(m.contains("for example o/r:IQ2_S (its quants: IQ2_S)"), "{m}");
        // No quant to name.
        assert!(pick_quant_message("o/r", &["model.gguf"]).contains("o/r/FILE: model.gguf"));
    }

    #[test]
    fn incomplete_gguf_is_not_a_checkpoint() {
        let root = tmp("checkpoint-parts");
        let folder = root.join("org--bundle");
        std::fs::create_dir_all(&folder).unwrap();
        let first = folder.join("m-Q4_K_M-00001-of-00002.gguf");
        let second = folder.join("m-Q4_K_M-00002-of-00002.gguf");
        std::fs::write(&first, b"first").unwrap();
        std::fs::write(folder.join("other.bin"), b"other file").unwrap();
        for empty in [false, true] {
            if empty {
                std::fs::write(&second, []).unwrap();
            }
            let e = entry_at(&folder).unwrap();
            assert!(e.specs().is_empty());
            assert_eq!(e.to_json()["usable"], false);
        }
        std::fs::write(&second, b"next").unwrap();
        let e = entry_at(&folder).unwrap();
        assert_eq!(e.bytes, 19);
        assert_eq!(e.checkpoints(), [("org/bundle:Q4_K_M".to_string(), 9)]);
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn cached_variants_keep_unambiguous_names_and_separate_sizes() {
        let root = tmp("checkpoint-variants");
        let folder = root.join("org--bundle");
        std::fs::create_dir_all(&folder).unwrap();
        for (name, len) in [
            ("m-AD-Q4_K_M.gguf", 11),
            ("m-UD-Q4_K_M-00001-of-00002.gguf", 5),
            ("m-UD-Q4_K_M-00002-of-00002.gguf", 8),
            ("dflash-m-Q4_K_M.gguf", 7),
            ("m-UD-IQ2_XXS.gguf", 4),
            ("m-Q8_0-01-of-02.gguf", 15),
            ("text.bin", 10),
        ] {
            std::fs::write(folder.join(name), vec![0; len]).unwrap();
        }
        let e = entry_at(&folder).unwrap();
        assert_eq!(e.bytes, 60);
        let json = e.to_json();
        assert_eq!(
            json["specs"],
            serde_json::json!(["org/bundle:AD-Q4_K_M", "org/bundle:UD-IQ2_XXS", "org/bundle:UD-Q4_K_M"])
        );
        assert_eq!(
            json["checkpoints"],
            serde_json::json!([
                {"model":"org/bundle:AD-Q4_K_M","bytes":11},
                {"model":"org/bundle:UD-IQ2_XXS","bytes":4},
                {"model":"org/bundle:UD-Q4_K_M","bytes":13},
            ])
        );
        for spec in e.specs() {
            let (_, quant) = spec.split_once(':').unwrap();
            assert!(QuantFiles::default().find("org/bundle", quant, Some(&root)).is_some());
        }
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn inventory_keeps_one_snapshot_and_only_first_shards() {
        let root = tmp("inventory");
        let nested = root.join("org--one/weights");
        std::fs::create_dir_all(&nested).unwrap();
        for name in [
            "first-01-of-02.gguf",
            "first-02-of-02.gguf",
            "second.GGUF",
            "MMProj-F16.GGUF",
            "f",
            "文",
        ] {
            std::fs::write(nested.join(name), b"x").unwrap();
        }
        #[cfg(unix)]
        std::os::unix::fs::symlink(nested.join("f"), nested.join("ignored.gguf")).unwrap();
        let entries = list(Some(&root)).unwrap();
        assert_eq!(entries[0].ggufs, ["weights/first-01-of-02.gguf", "weights/second.GGUF"]);
        assert_eq!(entries[0].files, 6);
        std::fs::write(nested.join("new.gguf"), b"1").unwrap();
        std::fs::remove_file(nested.join("first-02-of-02.gguf")).unwrap();
        let snapshot = entries_json(Some(&root), &entries);
        let checkpoints = &snapshot["entries"][0]["checkpoints"];
        assert_eq!(checkpoints[0]["bytes"], 2);
        assert_eq!(checkpoints[1]["bytes"], 1);
        assert!(checkpoints[1]["model"].as_str().unwrap().ends_with("second.GGUF"));
        std::fs::write(nested.join("first-02-of-02.gguf"), b"x").unwrap();
        assert_eq!(snapshot["bytes"], 6);
        assert_eq!(snapshot["entries"][0], entries[0].to_json());
        assert_eq!(to_json(Some(&root)).unwrap()["bytes"], 7);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn list_and_remove() {
        let root = tmp("lr");
        let outside = tmp("lr-outside");
        std::fs::write(outside.join("keep.bin"), b"precious").unwrap();
        let m = root.join("org--model");
        std::fs::create_dir_all(m.join("sub")).unwrap();
        std::fs::write(m.join("config.json"), b"{}").unwrap();
        std::fs::write(m.join("sub/w.safetensors"), vec![0u8; 1000]).unwrap();
        let g = root.join("org--gguf");
        std::fs::create_dir_all(g.join("ngram")).unwrap();
        std::fs::write(g.join("m-Q4_K_M.gguf"), b"GGUF").unwrap();
        std::fs::write(g.join("mmproj-f16.gguf"), b"GGUF").unwrap();
        std::fs::write(g.join("ngram/m-ngram-Q8_0.gguf"), b"GGUF").unwrap();
        #[cfg(unix)]
        std::os::unix::fs::symlink(&outside, root.join("link")).unwrap();
        let l = list(Some(&root)).unwrap();
        let e = l.iter().find(|e| e.name == "org--model").unwrap();
        assert_eq!((e.bytes, e.files, e.usable, e.repo.as_deref()), (1002, 2, true, Some("org/model")));
        assert_eq!(e.specs(), vec!["org/model".to_string()]);
        let e = l.iter().find(|e| e.name == "org--gguf").unwrap();
        assert_eq!(e.ggufs, vec!["m-Q4_K_M.gguf".to_string()]);
        assert_eq!(e.specs(), vec!["org/gguf:Q4_K_M".to_string()]);
        // The voice isolator's folder has no configuration; ZONOS3's GGUF files are one model.
        let iso = root.join("inworld--voice-isolator");
        std::fs::create_dir_all(&iso).unwrap();
        std::fs::write(iso.join("denoiser.safetensors"), b"x").unwrap();
        let z = root.join("Zyphra--ZONOS3-Mini");
        std::fs::create_dir_all(z.join("gguf")).unwrap();
        for f in ["backbone-ptq.gguf", "zac-keep2.gguf", "spk-encoder.gguf"] {
            std::fs::write(z.join("gguf").join(f), b"GGUF").unwrap();
        }
        let l = list(Some(&root)).unwrap();
        let e = l.iter().find(|e| e.name == "inworld--voice-isolator").unwrap();
        assert!(e.usable);
        assert_eq!(e.specs(), vec!["inworld/voice-isolator".to_string()]);
        let e = l.iter().find(|e| e.name == "Zyphra--ZONOS3-Mini").unwrap();
        assert!(e.usable);
        assert_eq!(e.specs(), vec!["Zyphra/ZONOS3-Mini".to_string()]);
        touch("org/model", Some(&root));
        assert!(entry_at(&m).unwrap().last_used.is_some());
        assert_eq!(folder_of("org/model", Some(&root)), Some(root.join("org--model")));
        assert_eq!(
            folder_of(&m.join("sub").to_string_lossy(), Some(&root)),
            Some(root.join("org--model"))
        );
        // Traversal and missing entries are refused, and nothing outside is touched.
        for bad in ["../lr-outside", "..", "org--model/sub", "/", "missing"] {
            assert!(remove(bad, Some(&root)).is_err(), "{bad:?} removed");
        }
        #[cfg(unix)]
        {
            // A link is removed as a link.
            assert_eq!(remove("link", Some(&root)).unwrap(), 0);
            assert!(outside.join("keep.bin").exists());
        }
        assert_eq!(remove("org/model", Some(&root)).unwrap(), 1002);
        assert!(!m.exists());
        assert!(root.exists() && g.exists());
        std::fs::remove_dir_all(&root).ok();
        std::fs::remove_dir_all(&outside).ok();
    }
}
