//! Fetching and caching HuggingFace model repositories by name, over rsurl (pure-Rust HTTP).
//!
//! `--model google/gemma-4-E4B-it` resolves to `$OXINFER_CACHE/google--gemma-4-E4B-it` (default
//! `~/.cache/oxinfer/hub`), downloading the config, tokenizer, template and safetensors files that
//! are missing or incomplete. Downloads are resumable. Gated repos need `HF_TOKEN`.
//!
//! A file under its final name is a finished download: a download in progress lives in
//! `<name>.rsurlpart`, is checked against the listed size and (for the files a hub lists a sum
//! of) content, and is then renamed into place. One process and one thread at a time
//! download a given file (the `lock` submodule); the others wait and find it whole. What was
//! checked is written down in the repository's folder, and [`verify()`] checks the files that are
//! there against the hub's sums (the `integrity` submodule).
//!
//! Files come from the ATOnline mirror when it carries the repo (`AI/Model:get`, which lists
//! every file with a download URL), otherwise from huggingface.co; `OXINFER_HUB` overrides.
//!
//! Every load asks the hub for the repository's file list, within a few seconds when the cache
//! already holds what the load needs: a hub that does not answer in that time is passed over with
//! one note and the cached files are used. Offline ([`set_offline`], `HF_HUB_OFFLINE=1`) nothing
//! is asked at all. No step of a request waits without a bound (the `net` submodule).

use crate::model_cache::{Bundle, bundle, qwen21_pipeline};
use anyhow::{Context, Result, anyhow, bail};
use rsurl::DownloadOptions;
use serde::Deserialize;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

#[cfg(test)]
mod audit;
mod civitai;
mod integrity;
mod lock;
mod net;
#[cfg(test)]
mod offline_tests;
mod token;

use crate::zonos::small::bundle as zonos_small;
pub use integrity::damage_hint;
use integrity::{Check, Sum};

/// `$OXINFER_CACHE`, else `~/.cache/oxinfer/hub` (on iOS, where `HOME` is the app's sandbox:
/// `Library/Application Support/oxinfer/hub` in it, which the system does not purge).
pub fn cache_root() -> PathBuf {
    if let Ok(p) = std::env::var("OXINFER_CACHE") {
        return PathBuf::from(p);
    }
    let home = PathBuf::from(std::env::var("HOME").unwrap_or_else(|_| ".".to_string()));
    if cfg!(target_os = "ios") {
        return home.join("Library").join("Application Support").join("oxinfer").join("hub");
    }
    home.join(".cache").join("oxinfer").join("hub")
}

/// Download progress reported to a [`with_progress`] hook.
#[derive(Clone, Copy, Debug, Default)]
#[non_exhaustive]
pub struct Progress<'a> {
    pub repo: &'a str,
    /// The file being fetched (path in the repository).
    pub file: &'a str,
    /// 1-based index of the file among the `count` large files of this fetch (0 for metadata).
    pub index: usize,
    pub count: usize,
    /// Bytes on disk so far (including a resumed part) and the file size when known.
    pub done: u64,
    pub total: Option<u64>,
}

type ProgressHook<'f> = dyn FnMut(&Progress) -> bool + 'f;

thread_local! {
    static HOOK: std::cell::Cell<Option<*mut ProgressHook<'static>>> = const { std::cell::Cell::new(None) };
}

/// Unwinding payload of a cancelled download.
struct Cancelled;

/// Runs `f` (a [`resolve`], [`resolve_file`] or [`resolve_gguf`] call on this thread) with
/// `hook` receiving download progress; returning false from the hook cancels the download (the
/// partial file stays and a later fetch resumes it) and makes this return an error.
pub fn with_progress<T>(hook: &mut ProgressHook<'_>, f: impl FnOnce() -> Result<T>) -> Result<T> {
    let p: *mut ProgressHook<'_> = hook;
    // SAFETY: the pointer is only dereferenced on this thread while `hook` is borrowed (it is
    // removed before returning, also when unwinding through `catch_unwind`).
    let p: *mut ProgressHook<'static> = unsafe { std::mem::transmute(p) };
    let prev = HOOK.with(|h| h.replace(Some(p)));
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f));
    HOOK.with(|h| h.set(prev));
    match r {
        Ok(r) => r,
        Err(e) if e.is::<Cancelled>() => bail!("download cancelled"),
        Err(e) => std::panic::resume_unwind(e),
    }
}

/// Reports progress to the hook of [`with_progress`], if any; unwinds out of the download when it
/// asks to cancel.
fn report(p: &Progress) {
    // Taken while called, so the hook is never re-entered.
    let Some(h) = HOOK.with(|c| c.take()) else {
        return;
    };
    // SAFETY: see `with_progress`.
    let keep = unsafe { (*h)(p) };
    HOOK.with(|c| c.set(Some(h)));
    if !keep {
        std::panic::resume_unwind(Box::new(Cancelled));
    }
}

// Service model IDs are sometimes passed in place of a checkpoint. A
// directory with the same name or a working repository still takes priority.
const QWEN_IMAGE_35: &str = "Qwen-Image-3.5 is hosted on QwenCloud. No public 3.5 weights were available at launch for local inference. For local generation or editing, choose Qwen/Qwen-Image-2.1 or Qwen/Qwen-Image-2.1-Turbo.";

/// A local directory is used as is; otherwise `spec` must be a repo id (`org/name`), which is
/// fetched into the cache (if needed) and its directory returned. For `org/name:QUANT` the
/// repository's vision projector comes along when it has one ([`resolve_with`] with
/// [`Mmproj::Auto`](crate::pixtral::Mmproj::Auto)), and the DSpark draft the model uses by
/// default ([`resolve_for`] with [`Fetch::Default`](crate::dspark::Fetch::Default)).
/// `org/name@revision` fetches a branch, tag or commit ([`split_revision`]); `gigaam:NAME` one of
/// the GigaAM checkpoints Sber's CDN serves ([`crate::gigaam::config::fetch_cdn`]).
pub fn resolve(spec: &str, cache_dir: Option<&Path>) -> Result<PathBuf> {
    resolve_with(spec, cache_dir, &crate::pixtral::Mmproj::Auto)
}

/// [`resolve`] with the model's `mmproj` choice: for a GGUF repository (`org/name:QUANT`),
/// `auto` also fetches one of its top-level `mmproj*.gguf` vision files beside the model
/// ([`resolve_gguf_with`]); `none` or a given file fetch none. The repository's default DSpark
/// draft comes along ([`resolve_for`]).
pub fn resolve_with(spec: &str, cache_dir: Option<&Path>, mmproj: &crate::pixtral::Mmproj) -> Result<PathBuf> {
    resolve_for(spec, cache_dir, mmproj, crate::dspark::Fetch::Default)
}

/// [`resolve_with`] with the model's draft choice too: for a GGUF repository (`org/name:QUANT`),
/// which of its own DSpark draft files is fetched where the model then finds it
/// ([`resolve_gguf_for`]).
pub fn resolve_for(spec: &str, cache_dir: Option<&Path>, mmproj: &crate::pixtral::Mmproj, draft: crate::dspark::Fetch) -> Result<PathBuf> {
    let p = Path::new(spec);
    if p.is_dir() {
        return Ok(p.to_path_buf());
    }
    if let Some(model) = crate::gguf::local_model(p)? {
        return Ok(model);
    }
    if civitai::parse(spec).is_some() {
        bail!(
            "{spec}: a CivitAI file is a LoRA here (--lora {spec}). A CivitAI checkpoint is a single file, which the Stable \
             Diffusion loader does not read: use a diffusers conversion of it from Hugging Face (docs/stable-diffusion.md, \
             \"Community checkpoints\")"
        );
    }
    if crate::groova::is_repo(spec) {
        bail!("{}", crate::groova::STATUS);
    }
    if crate::joi::is_repo(spec) {
        bail!("{}", crate::joi::STATUS);
    }
    if crate::skycua::is_repo(spec) {
        bail!("{}", crate::skycua::STATUS);
    }
    if crate::neutrino::is_repo(spec) || crate::neutrino::is_file(p) {
        bail!("{}", crate::neutrino::STATUS);
    }
    if spec.eq_ignore_ascii_case("qwen-image-3.5") {
        bail!("{QWEN_IMAGE_35}");
    }
    if crate::demucs::is_model_name(spec) {
        return fetch_release(spec, cache_dir);
    }
    // A GigaAM checkpoint of Sber's CDN by the reference's name (`gigaam:v2_rnnt`).
    if let Some(name) = spec.strip_prefix("gigaam:") {
        return crate::gigaam::config::fetch_cdn(name, cache_dir);
    }
    if let Some((repo, quant)) = spec.split_once(':')
        && repo.split('/').count() == 2
    {
        return resolve_gguf_for(repo, quant, cache_dir, mmproj, draft);
    }
    // One file of a repository (`org/name/path/file.safetensors`: a single-file checkpoint).
    if let Some((repo, file)) = crate::model_cache::file_spec(spec) {
        if let Some(q) = bundled_gguf_quant(&repo, &file) {
            return resolve_gguf_for(&repo, q, cache_dir, mmproj, draft);
        }
        return resolve_file(spec, cache_dir);
    }
    let parts: Vec<&str> = spec.split('/').collect();
    if parts.len() != 2 || parts.iter().any(|s| s.is_empty() || s.starts_with('.')) || spec.starts_with('/') {
        bail!("{spec}: not an existing directory and not a HuggingFace repo id of the form org/name");
    }
    // (LTX-2.5's release is gated: its public mirror, as the loader reads it.)
    let spec = crate::ltx::fetch_repo(spec);
    let dir = repo_dir(spec, cache_dir);
    fetch_repo(spec, &dir)?;
    Ok(dir)
}

// Some named GGUF files select a checkpoint with mandatory companions.
// Resolving, planning and verifying the same spec must agree on those files.
fn bundled_gguf_quant(repo: &str, file: &str) -> Option<&'static str> {
    if zonos_small::is_repo(repo) {
        return zonos_small::BACKBONES.iter().find(|(_, name)| *name == file).map(|&(q, _)| q);
    }
    crate::ajax::gguf_quant(file)
}

/// Errors unless `spec` has the form of a repo id (`org/name`).
fn check_repo_id(spec: &str) -> Result<()> {
    let parts: Vec<&str> = spec.split('/').collect();
    if parts.len() != 2 || parts.iter().any(|s| s.is_empty() || s.starts_with('.')) || spec.starts_with('/') {
        bail!("{spec}: not an existing directory and not a HuggingFace repo id of the form org/name");
    }
    Ok(())
}

/// The folder of `repo` in the cache.
fn repo_dir(repo: &str, cache_dir: Option<&Path>) -> PathBuf {
    cache_dir
        .map(Path::to_path_buf)
        .unwrap_or_else(cache_root)
        .join(repo.replace('/', "--"))
}

/// Fetches the files of `names` that the listing has.
fn fetch_present(repo: &str, dir: &Path, list: &Listing, names: &[&str]) -> Result<()> {
    let present: Vec<&&str> = names.iter().filter(|n| list.contains_key(**n)).collect();
    for (i, n) in present.iter().enumerate() {
        let (size, src) = &list[**n];
        fetch_file(repo, dir, n, *size, src, i + 1, present.len())?;
    }
    Ok(())
}

/// Some files of a repo: a local directory is used as is; otherwise the files of `names` that
/// repo `spec` (`org/name`) has are fetched into its cache directory, which is returned. For
/// add-ons such as decision assets, without the weights.
pub fn resolve_files(spec: &str, names: &[&str], cache_dir: Option<&Path>) -> Result<PathBuf> {
    let p = Path::new(spec);
    if p.is_dir() {
        return Ok(p.to_path_buf());
    }
    check_repo_id(spec)?;
    let dir = repo_dir(spec, cache_dir);
    with_listing(spec, &dir, &|list| fetch_present(spec, &dir, list, names))?;
    Ok(dir)
}

/// Every file of repo `spec` under the folder `prefix` (`audio_tokenizer/`), fetched into the
/// repo's cache directory, which is returned: the parts of a model its main download leaves out.
pub fn resolve_prefix(spec: &str, prefix: &str, cache_dir: Option<&Path>) -> Result<PathBuf> {
    check_repo_id(spec)?;
    let dir = repo_dir(spec, cache_dir);
    let prefix = format!("{}/", prefix.trim_end_matches('/'));
    with_listing(spec, &dir, &|list| {
        let mut names: Vec<&str> = list.keys().map(String::as_str).filter(|n| n.starts_with(&prefix)).collect();
        if names.is_empty() {
            bail!("{spec} has no {prefix} folder");
        }
        names.sort_unstable();
        fetch_present(spec, &dir, list, &names)
    })?;
    Ok(dir)
}

/// A single file: a local path is used as is; otherwise `spec` is `org/name/path/in/repo` (or
/// `org/name` when the repo holds exactly one safetensors file), fetched into the repo's cache
/// directory. For LoRA files and other single-file downloads.
pub fn resolve_file(spec: &str, cache_dir: Option<&Path>) -> Result<PathBuf> {
    let p = Path::new(spec);
    if p.is_file() {
        return Ok(p.to_path_buf());
    }
    // A file of CivitAI (`civitai:MODEL[@VERSION]`, an AIR, a page URL).
    if let Some(r) = civitai::parse(spec) {
        return civitai::resolve(spec, r, cache_dir);
    }
    if let Some((repo, quant)) = spec.split_once(':')
        && repo.split('/').count() == 2
    {
        return resolve_gguf_for(repo, quant, cache_dir, &crate::pixtral::Mmproj::None, crate::dspark::Fetch::None);
    }
    let parts: Vec<&str> = spec.split('/').collect();
    if parts.len() < 2 || parts.iter().any(|s| s.is_empty() || s.starts_with('.')) || spec.starts_with('/') {
        bail!("{spec}: not an existing file and not a HuggingFace path of the form org/name/file");
    }
    let repo = format!("{}/{}", parts[0], parts[1]);
    let dir = repo_dir(&repo, cache_dir);
    with_listing(&repo, &dir, &|list| {
        let name = if parts.len() > 2 {
            parts[2..].join("/")
        } else {
            let mut st: Vec<&String> = list.keys().filter(|k| k.ends_with(".safetensors")).collect();
            st.sort();
            match st.as_slice() {
                [one] => one.to_string(),
                [] => bail!("{repo}: no safetensors file in the repository"),
                many => bail!(
                    "{repo} has several safetensors files; name one as {repo}/FILE: {}",
                    many.iter().map(|s| s.as_str()).collect::<Vec<_>>().join(", ")
                ),
            }
        };
        let (size, src) = list.get(&name).with_context(|| format!("{repo}: no file {name}"))?;
        fetch_file(&repo, &dir, &name, *size, src, 1, 1)?;
        Ok(dir.join(name))
    })
}

/// Input towers shared by MiniCPM-o 5.5 quantizations. Both are optional,
/// so text-only or partially downloaded installations keep working.
fn minicpmo_inputs(repo: &str, list: &Listing, choice: &crate::pixtral::Mmproj) -> Vec<String> {
    if !repo.eq_ignore_ascii_case(crate::minicpmo::REPO) || *choice != crate::pixtral::Mmproj::Auto {
        return vec![];
    }
    [crate::minicpmo::VISION, crate::minicpmo::AUDIO]
        .into_iter()
        .filter(|n| list.contains_key(*n))
        .map(str::to_owned)
        .collect()
}

/// The GGUF files of a listing that can be selected by quant, sorted.
fn gguf_models(list: &Listing) -> Vec<&String> {
    let mut v: Vec<&String> = list
        .keys()
        .filter(|k| {
            k.ends_with(".gguf")
                && !k.eq_ignore_ascii_case(crate::ajax::GGUF_ADAPTER)
                && !crate::minicpmo::auxiliary(k)
                && !crate::gguf::is_mmproj_name(k)
                && !crate::gguf::is_ngram_name(k)
        })
        .collect();
    v.sort();
    v
}

/// `org/name:QUANT` for a repository of GGUF files (as llama.cpp's `-hf`): the file whose name
/// ends in `QUANT.gguf` (case-insensitive, e.g. `Q4_K_M` or `FastMTP-32K`) and its split parts,
/// with the repository's vision projector when it has one ([`resolve_gguf_with`] with
/// [`Mmproj::Auto`](crate::pixtral::Mmproj::Auto)).
pub fn resolve_gguf(repo: &str, quant: &str, cache_dir: Option<&Path>) -> Result<PathBuf> {
    resolve_gguf_with(repo, quant, cache_dir, &crate::pixtral::Mmproj::Auto)
}

/// [`resolve_gguf`] with the model's `mmproj` choice: `auto` also fetches the repository's
/// top-level `mmproj*.gguf` (BF16, else F16, else F32, else another) beside the model, where
/// [`crate::pixtral::mmproj_for`] finds it, unless one is there already; `none` or a given file
/// fetch no projector. The repository's default DSpark draft comes along ([`resolve_gguf_for`]
/// with [`Fetch::Default`](crate::dspark::Fetch::Default)).
pub fn resolve_gguf_with(repo: &str, quant: &str, cache_dir: Option<&Path>, mmproj: &crate::pixtral::Mmproj) -> Result<PathBuf> {
    resolve_gguf_for(repo, quant, cache_dir, mmproj, crate::dspark::Fetch::Default)
}

/// [`resolve_gguf_with`] with the model's draft choice too. The repository's own DSpark draft
/// (`dspark*.gguf` or `*-DSpark.gguf`, in the model's folder or the one above a folder of parts:
/// where [`crate::dspark::draft_for`] looks) is fetched to the same place in the cache:
/// [`Fetch::Default`](crate::dspark::Fetch::Default) when the model then uses it without being
/// asked ([`crate::dspark::default_draft`]: Mistral Large 4, DeepSeek V4 / V4.1 and the models
/// with a default [`crate::dspark::KNOWN`] draft), [`Fetch::Any`](crate::dspark::Fetch::Any)
/// whenever the repository has one, [`Fetch::None`](crate::dspark::Fetch::None) never. Of
/// several the `Q8_0` one, as [`crate::dspark::draft_in`]; none when a draft is beside the
/// model already.
pub fn resolve_gguf_for(
    repo: &str,
    quant: &str,
    cache_dir: Option<&Path>,
    mmproj: &crate::pixtral::Mmproj,
    draft: crate::dspark::Fetch,
) -> Result<PathBuf> {
    let dir = repo_dir(repo, cache_dir);
    with_listing(repo, &dir, &|list| fetch_gguf(repo, quant, &dir, list, mmproj, draft))
}

/// The first file of GGUF repository `repo`'s `quant` model when every part of it is in the
/// cache already: the file a load of `org/name:QUANT` would open ([`resolve_gguf_for`] on the
/// cache's own listing), found without asking a hub or fetching anything. The parts may be in a
/// folder of the repository (`UD-Q4_K_M/name-00001-of-00002.gguf`). None when a part is missing
/// or the name matches no file or several.
pub fn cached_gguf(repo: &str, quant: &str, cache_dir: Option<&Path>) -> Option<PathBuf> {
    CachedGgufs::read(repo, cache_dir).find(quant).map(|(path, _)| path)
}

/// A local repository snapshot, scoped to one catalog request. The next
/// request sees downloads and removals, even in nested shard folders.
pub(crate) struct CachedGgufs {
    small: bool,
    dir: PathBuf,
    files: Listing,
    // Every stem is a prefix of its first shard's name.
    stems: Vec<(String, usize)>,
}

impl CachedGgufs {
    pub(crate) fn read(repo: &str, cache_dir: Option<&Path>) -> Self {
        let dir = repo_dir(repo, cache_dir);
        let files = cached_files(&dir, true);
        let stems = gguf_models(&files)
            .into_iter()
            .filter_map(|name| Some((name.clone(), gguf_stem(name)?.len())))
            .collect();
        Self {
            dir,
            files,
            stems,
            small: zonos_small::is_repo(repo),
        }
    }

    pub(crate) fn find(&self, quant: &str) -> Option<(PathBuf, u64)> {
        let hits = gguf_hits(self.stems.iter().map(|(name, end)| (name.as_str(), &name[..*end])), quant);
        let [name] = hits.as_slice() else { return None };
        let parts = gguf_shards(name, &self.files, Some(&self.dir), self.small).ok()?;
        let bytes = parts
            .iter()
            .try_fold(0u64, |bytes, p| Some(bytes.saturating_add(self.files.get(p)?.0?)))?;
        Some((self.dir.join(name), bytes))
    }
}

/// Fetches the MTP sidecar of GGUF repository `repo` for its `quant` model
/// ([`crate::gguf::mtp_sidecar_name`]) into the cache beside the model; None when the repository has none.
/// For `--mtp` on a model whose file has no MTP layer of its own.
pub fn resolve_gguf_mtp(repo: &str, quant: &str, cache_dir: Option<&Path>) -> Result<Option<PathBuf>> {
    let dir = repo_dir(repo, cache_dir);
    with_listing(repo, &dir, &|list| {
        let (name, _) = gguf_parts(repo, quant, list, Some(&dir))?;
        let Some(side) = crate::gguf::mtp_sidecar_name(list.keys().map(String::as_str), &name) else {
            return Ok(None);
        };
        let (size, src) = &list[&side];
        let have = std::fs::metadata(dir.join(&side)).map_or(0, |m| m.len());
        if have == 0 || size.is_some_and(|s| s != have) {
            eprintln!(
                "note: also fetching {side}{}, the repository's MTP layer (the model's file has none)",
                size.map_or(String::new(), |s| format!(" ({})", human_gb(s)))
            );
        }
        fetch_file(repo, &dir, &side, *size, src, 1, 1)?;
        Ok(Some(dir.join(&side)))
    })
}

/// The fetch of [`resolve_gguf_for`] from one listing. The model's parts are needed; the vision
/// projector and the draft are extras, and a failure to fetch one is a note, not an error (the
/// model then loads without image input or decodes without the draft, and a later load tries
/// again).
fn fetch_gguf(
    repo: &str,
    quant: &str,
    dir: &Path,
    list: &Listing,
    mmproj: &crate::pixtral::Mmproj,
    draft: crate::dspark::Fetch,
) -> Result<PathBuf> {
    let (name, parts) = gguf_parts(repo, quant, list, Some(dir))?;
    let proj = gguf_mmproj(list, &name, &mmprojs_present(dir, &name), mmproj);
    let draft = gguf_draft(repo, list, dir, &name, draft);
    let towers = minicpmo_inputs(repo, list, mmproj);
    let count = parts.len() + towers.len() + usize::from(proj.is_some()) + usize::from(draft.is_some());
    for (i, p) in parts.iter().enumerate() {
        let (size, src) = list
            .get(p)
            .with_context(|| format!("{repo}: split GGUF part {p} is not in the listing"))?;
        fetch_file(repo, dir, p, *size, src, i + 1, count)?;
    }
    if let Some(p) = &proj {
        let (size, src) = &list[p];
        let have = std::fs::metadata(dir.join(p)).map_or(0, |m| m.len());
        if have == 0 || size.is_some_and(|s| s != have) {
            eprintln!(
                "note: also fetching {p}{}, the repository's vision projector for image input (mmproj none skips it)",
                size.map_or(String::new(), |s| format!(" ({})", human_gb(s)))
            );
        }
        if let Err(e) = fetch_file(repo, dir, p, *size, src, parts.len() + 1, count) {
            eprintln!("note: {p} was not fetched ({e:#}); {name} loads without image input until a later load completes it");
        }
    }
    for (i, p) in towers.iter().enumerate() {
        let (size, src) = &list[p];
        if let Err(e) = fetch_file(repo, dir, p, *size, src, parts.len() + usize::from(proj.is_some()) + i + 1, count) {
            eprintln!("note: MiniCPM-o input encoder {p} was not fetched ({e:#}). Text input is still available.");
        }
    }
    if let Some(p) = &draft {
        let (size, src) = &list[p];
        let have = std::fs::metadata(dir.join(p)).map_or(0, |m| m.len());
        if have == 0 || size.is_some_and(|s| s != have) {
            eprintln!(
                "note: also fetching {p}{}, the repository's DSpark draft for speculative decoding (draft none skips it)",
                size.map_or(String::new(), |s| format!(" ({})", human_gb(s)))
            );
        }
        if let Err(e) = fetch_file(repo, dir, p, *size, src, count, count) {
            eprintln!("note: {p} was not fetched ({e:#}); {name} decodes without its draft until a later load completes it");
        }
    }
    // The shared part also under the name of the part it stands for, as llama.cpp opens the
    // parts by name (oxinfer finds it by its header either way).
    #[cfg(any(unix, target_os = "fullrust"))]
    for (link, target) in shared_part_links(&name, &parts) {
        let at = dir.join(&link);
        if !at.exists()
            && let Err(e) = std::os::unix::fs::symlink(&target, &at)
            // (Another load of the same model made it meanwhile.)
            && e.kind() != std::io::ErrorKind::AlreadyExists
        {
            eprintln!("note: could not link {link} to {target}");
        }
    }
    Ok(dir.join(name))
}

/// The `mmproj*.gguf` files already in the cache beside GGUF model `name` of the repository cached
/// in `dir`, as repository paths: in the model's folder and, for a model in a subfolder, the
/// repository's top level (the folders [`crate::pixtral::mmproj_for`] looks in).
fn mmprojs_present(dir: &Path, name: &str) -> Vec<String> {
    let mut folders = vec![String::new()];
    if let Some((sub, _)) = name.rsplit_once('/') {
        folders.push(format!("{sub}/"));
    }
    let mut out = Vec::new();
    for f in folders {
        let Ok(rd) = std::fs::read_dir(dir.join(&f)) else { continue };
        for e in rd.flatten() {
            let n = e.file_name().to_string_lossy().into_owned();
            if crate::gguf::is_mmproj_name(&n) {
                out.push(format!("{f}{n}"));
            }
        }
    }
    out.sort();
    out
}

/// The vision projector of a GGUF repository to fetch beside its model `name`, given the
/// `mmproj*.gguf` files the cache has beside it already (`present`, as repository paths) and the
/// model's `mmproj` choice. With `auto`, one of the listing's top-level `mmproj*.gguf` files:
/// BF16, else F16, else F32, else the first other one; never one in a subfolder (unsloth's
/// `Old_Support/`) or one not named `.gguf`. None with `none` or a given file, when the
/// repository has none, when the model is more than one folder down (where
/// [`crate::pixtral::mmproj_for`] would not find it), or when another projector is present
/// already; a listed one that is present (perhaps partly) is returned, so that it completes.
fn gguf_mmproj(list: &Listing, name: &str, present: &[String], mmproj: &crate::pixtral::Mmproj) -> Option<String> {
    if *mmproj != crate::pixtral::Mmproj::Auto || name.matches('/').count() > 1 {
        return None;
    }
    let mut cands: Vec<&String> = list.keys().filter(|k| !k.contains('/') && crate::gguf::is_mmproj_name(k)).collect();
    if !present.is_empty() {
        return present.iter().find(|p| cands.contains(p)).cloned();
    }
    let rank = |n: &str| {
        let n = n.to_ascii_lowercase();
        if n.contains("bf16") {
            0
        } else if n.contains("f16") {
            1
        } else if n.contains("f32") {
            2
        } else {
            3
        }
    };
    cands.sort_by(|a, b| rank(a).cmp(&rank(b)).then_with(|| a.cmp(b)));
    cands.first().map(|s| s.to_string())
}

/// The DSpark draft of a GGUF repository to fetch for its model `name` (cached in `dir`), given
/// the model's draft choice: a file of the listing named as a release names its draft
/// ([`crate::gguf::is_dspark_name`]) in the first of the folders [`crate::dspark::draft_for`]
/// looks in that has one, the model's own and then the one above it in the repository (unsloth
/// and AtomicChat keep the parts in a folder per quantization and the draft at the top level).
/// Of several there, the first that says `Q8_0`, else the first (as
/// [`crate::dspark::draft_in`]): one alone is fetched, since several drafts in a folder are
/// found as none.
///
/// None with [`Fetch::None`](crate::dspark::Fetch::None); with
/// [`Fetch::Default`](crate::dspark::Fetch::Default) or
/// [`Fetch::DefaultOn`](crate::dspark::Fetch::DefaultOn) unless the load uses that draft by
/// default where it decodes ([`crate::dspark::Decodes`]: by the names,
/// [`crate::dspark::default_by_name`], else by the draft's own metadata,
/// [`draft_steps_by_header`]; not where plain decoding is preferred, unless the model's
/// steps run on the CPU with any backend ([`crate::dspark::Steps`]), and Inkling-2's
/// drafter only where the passes run on a device that verifies cheaply); when the
/// repository has none there (a draft in a folder of its own, as unsloth's `dspark/`, is not
/// found by the model either); or when the folder holds another draft file already. A listed
/// one that is there (perhaps partly) is returned, so that it completes.
fn gguf_draft(repo: &str, list: &Listing, dir: &Path, name: &str, draft: crate::dspark::Fetch) -> Option<String> {
    use crate::dspark::Fetch;
    if draft == Fetch::None {
        return None;
    }
    // (`org/name:DSpark` names the draft itself.)
    if crate::gguf::is_dspark_name(name) {
        return None;
    }
    let at = folder_of(name);
    let mut folders = vec![at];
    if !at.is_empty() {
        folders.push(folder_of(at));
    }
    let pick = folders.into_iter().find_map(|f| {
        let mut listed: Vec<&String> = list
            .keys()
            .filter(|k| folder_of(k) == f && crate::gguf::is_dspark_name(k) && crate::gguf::split_name(k).is_none())
            .collect();
        listed.sort();
        let present: Vec<String> = std::fs::read_dir(dir.join(f))
            .map(|rd| rd.flatten().map(|e| e.file_name().to_string_lossy().into_owned()).collect())
            .unwrap_or_default();
        let present: Vec<String> = present
            .into_iter()
            .filter(|n| crate::gguf::is_dspark_name(n))
            .map(|n| if f.is_empty() { n } else { format!("{f}/{n}") })
            .collect();
        if !present.is_empty() {
            // (Some(None): a draft is there that the listing does not have; nothing joins it.)
            return Some(match present.as_slice() {
                [one] => listed.iter().find(|l| **l == one).map(|l| l.to_string()),
                _ => None,
            });
        }
        let q8 = listed.iter().find(|l| l.to_ascii_uppercase().contains("Q8_0"));
        q8.or(listed.first()).map(|l| Some(l.to_string()))
    })??;
    // (Where the load decodes is asked only now, with a draft that could come: it may probe
    // the platform's devices.)
    let Some(on) = draft.decodes() else {
        return Some(pick);
    };
    // (Where the model's steps run decides with it, `dspark::Steps`, the load's own table: by
    // the names, else by the draft's metadata. A family whose steps run on the CPU with any
    // backend brings its draft where plain decoding is preferred too.)
    let default = crate::dspark::default_by_name(repo, &dir.join(name), &pick, on)
        || draft_steps_by_header(repo, list, dir, &pick).is_some_and(|steps| on.at(steps).drafts());
    default.then_some(pick)
}

/// In a repository's cache folder: what the headers of its draft files said
/// ([`draft_steps_by_header`]), a line per file (`size`, `name`, then `cpu` or `device` for a
/// draft its model uses by default, by where that model's steps run, or `other`;
/// tab-separated). Not a file of the repository ([`cached_listing`] leaves it out). (A line
/// saying `default` is of a version that did not tell the two apart: the header is read
/// again and the line replaced.)
const DRAFT_NOTES: &str = ".oxinfer-drafts";

/// How much of a draft file's start is read for its metadata: the keys that tell the draft's
/// kind come before the tokenizer's tables (5 to 14 MB in the drafts published so far).
const DRAFT_HEAD: u64 = 1 << 20;

/// Whether the listed draft file `pick` of `repo` (cached in `dir`) is one its model uses by
/// default, told from the draft's own GGUF metadata, and then where that model's decode steps
/// run ([`crate::dspark::Steps::of_draft`]): a Mistral Large 4 or DeepSeek V4 / V4.1 draft
/// under any name, as a fine-tune's repository may give it. The metadata is the file's in the
/// cache when it is whole there; else the file's first megabyte is asked of the hub once, and
/// the answer kept in the cache folder ([`DRAFT_NOTES`]) for the later loads. None when it is
/// no such draft or cannot be told (no answer in time, a file that is not a GGUF draft): the
/// model then loads without it, and `draft=auto` fetches it whatever its kind.
fn draft_steps_by_header(repo: &str, list: &Listing, dir: &Path, pick: &str) -> Option<crate::dspark::Steps> {
    use crate::dspark::Steps;
    let (size, src) = list.get(pick)?;
    let at = dir.join(pick);
    if std::fs::metadata(&at).is_ok_and(|m| m.len() > 0 && size.is_none_or(|s| s == m.len())) {
        return crate::gguf::read_header(&at).ok().and_then(|h| Steps::of_draft(&h));
    }
    let key = format!("{}\t{pick}\t", size.unwrap_or(0));
    let notes = dir.join(DRAFT_NOTES);
    let known = std::fs::read_to_string(&notes).unwrap_or_default();
    match known.lines().find_map(|l| l.strip_prefix(&key)) {
        Some("cpu") => return Some(Steps::Cpu),
        Some("device") => return Some(Steps::Device),
        Some("metal") => return Some(Steps::Metal),
        Some("other") => return None,
        _ => {}
    }
    let head = match src {
        Source::Inline(b) => b.clone(),
        Source::Cached => return None,
        Source::Url(u, _) => fetch_head(&format!("{repo}/{pick}"), u, DRAFT_HEAD).ok()?,
    };
    let (h, whole) = crate::gguf::parse_meta_prefix(&head).ok()?;
    let steps = Steps::of_draft(&h);
    let default = steps.is_some();
    // Not told yet: a draft's own keys may lie past what was read (never seen so far).
    let told = default || whole || !matches!(h.arch(), "dflash" | "dspark") || h.meta.keys().any(|k| k.starts_with("tokenizer."));
    if told && matches!(src, Source::Url(..)) && std::fs::create_dir_all(dir).is_ok() {
        // Another load may be adding its own line: one at a time, each on what the file holds
        // then, and the file replaced whole (a reader never sees part of a line).
        if let Ok(_held) = lock::hold(dir, DRAFT_NOTES, &mut |_| {}) {
            let known = std::fs::read_to_string(&notes).unwrap_or_default();
            let said = |l: &str| l.strip_prefix(&key).is_some_and(|v| v != "default");
            if !known.lines().any(said) {
                let mut kept: String = known.lines().filter(|l| !l.starts_with(&key)).map(|l| format!("{l}\n")).collect();
                kept += &format!(
                    "{key}{}\n",
                    match steps {
                        Some(Steps::Cpu) => "cpu",
                        Some(Steps::Device) => "device",
                        Some(Steps::Metal) => "metal",
                        None => "other",
                    }
                );
                let _ = lock::write_atomic(dir, DRAFT_NOTES, kept.as_bytes());
            }
        }
    }
    steps
}

/// The first `n` bytes of the file at `url` (`what` names it in errors), within the time a
/// listing has when the cache can serve the load.
fn fetch_head(what: &str, url: &str, n: u64) -> Result<Vec<u8>> {
    refuse_cache_only(what)?;
    let cfg = net::cfg();
    if cfg.offline {
        bail!("{what}: offline");
    }
    let req = net::request(&cfg, url, cfg.is_hf(url))?.header("Range", &format!("bytes=0-{}", n - 1));
    let resp = net::send(req, cfg.check).with_context(|| what.to_string())?;
    match resp.status {
        206 => Ok(resp.body),
        // (A file no longer than that, or a server without ranges that sent a short one.)
        200 if resp.body.len() as u64 <= n => Ok(resp.body),
        s => bail!("{what}: HTTP {s}"),
    }
}

/// The folder of a repository path (empty at the top level).
fn folder_of(name: &str) -> &str {
    name.rsplit_once('/').map_or("", |(d, _)| d)
}

/// The split parts of `name` that `parts` fetches under another name (see [`gguf_parts`]), as
/// (part name, the fetched file as a link beside that part reaches it): a shared part is in the
/// parts' folder or in the one above.
#[cfg_attr(not(unix), allow(dead_code))]
fn shared_part_links(name: &str, parts: &[String]) -> Vec<(String, String)> {
    let Some((pre, _, count, digits)) = crate::gguf::split_name(name) else {
        return Vec::new();
    };
    (1..=count)
        .zip(parts)
        .map(|(i, p)| (format!("{pre}-{i:0digits$}-of-{count:0digits$}.gguf"), p))
        .filter(|(want, p)| want != *p)
        .filter_map(|(want, p)| {
            let base = p.rsplit('/').next().unwrap_or(p);
            let (at, of) = (folder_of(&want), folder_of(p));
            let target = if at == of {
                base.to_string()
            } else if !at.is_empty() && folder_of(at) == of {
                format!("../{base}")
            } else if !of.is_empty() && folder_of(of) == at {
                p[if at.is_empty() { 0 } else { at.len() + 1 }..].to_string()
            } else {
                return None;
            };
            Some((want, target))
        })
        .collect()
}

use crate::model_cache::select::{gguf_hits, gguf_selections, gguf_stem};

// Distinguish a missing or ambiguous suffix from hub and file errors.
// The setup dialog can offer choices from this same listing.
#[derive(Debug)]
struct PickGguf(String);

impl std::fmt::Display for PickGguf {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

/// The GGUF file of `repo` for `quant` and its parts (itself alone unless it is split).
fn gguf_parts(repo: &str, quant: &str, list: &Listing, dir: Option<&Path>) -> Result<(String, Vec<String>)> {
    let ggufs = gguf_models(list);
    let files = ggufs.iter().filter_map(|f| Some((f.as_str(), gguf_stem(f)?)));
    let hits = gguf_hits(files, quant);
    let name = match hits.as_slice() {
        [one] => one.to_string(),
        [] => bail!(PickGguf(format!(
            "{repo}: no GGUF file for {quant}; available: {}",
            ggufs.iter().map(|f| f.as_str()).collect::<Vec<_>>().join(", ")
        ))),
        many => bail!(PickGguf(format!("{repo}: several GGUF files match {quant}: {}", many.join(", ")))),
    };
    let parts = gguf_shards(&name, list, dir, zonos_small::is_repo(repo))?;
    Ok((name, parts))
}

fn gguf_shards(name: &str, list: &Listing, dir: Option<&Path>, small: bool) -> Result<Vec<String>> {
    if small {
        if !zonos_small::BACKBONES.iter().any(|(_, f)| *f == name) {
            bail!("{name} is not a ZONOS3-Small backbone. Select Q4_0 or Q8_0.");
        }
        let mut files = Vec::new();
        for f in std::iter::once(name).chain(zonos_small::COMPANIONS) {
            if list.get(f).is_none_or(|info| info.0 == Some(0)) {
                bail!("ZONOS3-Small needs {f} for {name}");
            }
            files.push(f.to_string());
        }
        return Ok(files);
    }
    if crate::ajax::gguf_quant(name).is_some() {
        let adapter = crate::ajax::GGUF_ADAPTER;
        if list.get(adapter).is_none_or(|info| info.0 == Some(0)) || list.get(name).is_some_and(|info| info.0 == Some(0)) {
            bail!("{name}: Ajax-9B needs {adapter} beside the base GGUF");
        }
        return Ok(vec![name.into(), adapter.into()]);
    }
    let mut parts: Vec<String> = match crate::gguf::split_name(name) {
        Some((_, _, 0, _)) => bail!("{name}: split GGUF with no parts"),
        Some((pre, _, count, digits)) if count > list.len() => {
            // A split needs one listed file per part, including any shared
            // table. Report the missing name without allocating a list of
            // the size claimed by the filename.
            for i in 1..=count {
                let part = format!("{pre}-{i:0digits$}-of-{count:0digits$}.gguf");
                if !list.contains_key(&part) {
                    bail!("{name}: missing part {part}");
                }
            }
            unreachable!("more distinct part names than files in the listing")
        }
        Some((pre, _, count, digits)) => (1..=count)
            .map(|i| format!("{pre}-{i:0digits$}-of-{count:0digits$}.gguf"))
            .collect(),
        None => return Ok(vec![name.to_owned()]),
    };
    // A part the listing does not have can be a file every quantization of the repository shares
    // and that is named as none of them: ISTA-DASLab's DeepSeek V4.1 builds count
    // `DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf` (the engram tables, at the repository's root) as
    // their last part. One unsplit GGUF whose name says "engram", in the folder of the parts or
    // in the one above (the Coder builds keep their parts in `IQ2_XXS/` and the tables at the
    // root; the loader looks in both), stands for one missing part.
    //
    // ISTA-DASLab's Qwen4-35B-A3B builds do the same with the n-gram table, in a folder below the
    // parts and at two precisions (`ngram/Qwen4-35B-A3B-ngram-BF16.gguf`, `-Q8_0.gguf`): a name
    // that says "ngram" (as "engram" does) one folder down counts too. Of several, the one
    // already in the cache (`dir`), else the smallest download: the table is read a few rows per
    // token, so its precision costs neither memory nor speed.
    let at = folder_of(name);
    let missing: Vec<usize> = (0..parts.len()).filter(|&i| !list.contains_key(&parts[i])).collect();
    let [missing] = missing.as_slice() else { return Ok(parts) };
    let mut shared: Vec<&String> = list
        .keys()
        .filter(|f| {
            let base = f.rsplit('/').next().unwrap_or(f);
            let of = folder_of(f);
            let near = of == at || (!at.is_empty() && of == folder_of(at)) || (!of.is_empty() && folder_of(of) == at);
            near && base.ends_with(".gguf")
                && !crate::gguf::is_mmproj_name(base)
                && !crate::gguf::is_dspark_name(base)
                && crate::gguf::split_name(base).is_none()
                && base.to_ascii_lowercase().contains("ngram")
        })
        .collect();
    let complete = |f: &str| {
        let size = list.get(f).and_then(|(s, _)| *s);
        dir.and_then(|d| std::fs::metadata(d.join(f)).ok())
            .is_some_and(|m| m.len() > 0 && size.is_none_or(|s| s == m.len()))
    };
    shared.sort_by_key(|f| {
        (
            !complete(f),
            list.get(f.as_str()).and_then(|(s, _)| *s).unwrap_or(u64::MAX),
            f.as_str(),
        )
    });
    if let Some(f) = shared.first() {
        parts[*missing] = f.to_string();
    }
    Ok(parts)
}

/// One unambiguous `org/name:QUANT` selection. Sizes include split weights
/// and any shared tables, excluding optional projectors and draft models.
#[derive(Clone, Debug, serde::Serialize)]
#[non_exhaustive]
pub struct GgufVariant {
    pub model: String,
    pub quant: String,
    /// The single file or the first part of a split model.
    pub file: String,
    pub parts: usize,
    /// Weight bytes. None if the listing omits a size.
    pub bytes: Option<u64>,
    /// Bytes to fetch before resuming partial files. Reusable links cost zero.
    pub missing: Option<u64>,
    /// Every weight is present under its final name at the listed size.
    pub cached: bool,
    /// Same-size files whose recorded checksums differ from the listing.
    pub changed_files: usize,
    /// The specific selection has an entry in the built-in catalog.
    pub curated: bool,
}

/// Compare GGUFs using one repository listing, without fetching weights,
/// projectors, draft metadata or checksums. Offline this sees only the cache.
/// A filename alone cannot establish support. Use [`plan`] on a selection
/// to include the additional files a load would request.
pub fn gguf_variants(repo: &str, cache_dir: Option<&Path>) -> Result<Vec<GgufVariant>> {
    check_repo_id(repo)?;
    if repo.contains([':', '\\']) || Path::new(repo).exists() {
        bail!("expected a repository ID (org/name)");
    }
    let dir = repo_dir(repo, cache_dir);
    with_listing(repo, &dir, &|list| Ok(list_ggufs(repo, &dir, list)))
}

fn list_ggufs(repo: &str, dir: &Path, list: &Listing) -> Vec<GgufVariant> {
    let mut rows = Vec::new();
    for (name, quant, curated) in gguf_selections(repo, gguf_models(list)) {
        let Some(quant) = quant else { continue };
        let Ok(mut parts) = gguf_shards(name, list, Some(dir), zonos_small::is_repo(repo)) else {
            continue;
        };
        parts.extend(minicpmo_inputs(repo, list, &crate::pixtral::Mmproj::Auto));
        if !parts.iter().all(|p| list.contains_key(p)) {
            continue;
        }
        let mut row = GgufVariant {
            model: format!("{repo}:{quant}"),
            quant: quant.to_string(),
            file: name.to_string(),
            parts: parts.len(),
            bytes: Some(0),
            missing: Some(0),
            cached: true,
            changed_files: 0,
            curated,
        };
        for part in parts {
            let entry = list.get(&part);
            let file = PlanFile::inspect(repo, dir, part, entry);
            row.bytes = row.bytes.and_then(|n| n.checked_add(file.size?));
            row.missing = row.missing.and_then(|n| n.checked_add(file.size?.saturating_sub(file.have)));
            row.cached &= matches!(
                file.cache,
                CacheState::Matches | CacheState::Recorded | CacheState::Unverified | CacheState::Changed
            );
            row.changed_files += usize::from(file.cache == CacheState::Changed);
        }
        rows.push(row);
    }
    rows.sort_by(|a, b| (a.bytes.unwrap_or(u64::MAX), &a.model).cmp(&(b.bytes.unwrap_or(u64::MAX), &b.model)));
    rows
}

/// What the download planner can tell from the listing and cache records.
/// Planning never reads a weight file to compute its checksum.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum CacheState {
    /// No file in the cache.
    Missing,
    /// A download left a sidecar. Only the downloader knows how much can be resumed.
    Partial,
    /// Another verified file can be hard-linked under this name.
    Reusable,
    /// A file under its final name has a different length. A load downloads it again.
    WrongSize,
    /// Present without a current verification record.
    Unverified,
    /// Verified earlier, but this listing gives no comparable checksum.
    Recorded,
    /// The unchanged file's verification record agrees with the listing.
    Matches,
    /// The recorded checksum differs from the listing despite equal size.
    /// A load keeps this file. Use [`verify`] to inspect or replace it.
    Changed,
}

/// One file of a [`Plan`].
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct PlanFile {
    /// The path in the repository.
    pub name: String,
    /// Its size, when the listing gives it.
    pub size: Option<u64>,
    /// Bytes a normal load can use without fetching the file, including a reusable link.
    pub have: u64,
    /// How the local file compares to the listing.
    pub cache: CacheState,
}

impl PlanFile {
    fn inspect(repo: &str, dir: &Path, name: String, entry: Option<&(Option<u64>, Source)>) -> Self {
        let size = entry.and_then(|(s, _)| *s);
        let sum = match entry {
            Some((_, Source::Url(_, Some(Check::Sum(s))))) => Some(s),
            _ => None,
        };
        let path = dir.join(&name);
        let local = std::fs::metadata(&path).ok().filter(|m| m.is_file()).map(|m| m.len());
        let (have, cache) = if let Some(n) = local.filter(|&n| n > 0 && size.is_none_or(|s| n == s)) {
            let state = match (integrity::recorded(dir, &name), sum) {
                (None, _) => CacheState::Unverified,
                (Some(w), Some(s)) if w == *s => CacheState::Matches,
                (Some(w), Some(s)) if w.kind() == s.kind() => CacheState::Changed,
                (Some(_), _) => CacheState::Recorded,
            };
            (n, state)
        } else if let (Some(n), Some(s)) = (size, sum)
            && reusable_file(repo, dir, &name, s, n).is_some()
        {
            (n, CacheState::Reusable)
        } else {
            // A .rsurlpart can be sparse, with a trailer and unwritten chunks.
            // Its length is neither the number of bytes present nor a resume offset.
            let target = match sum {
                Some(Sum::GitSha1(_) | Sum::Md5(_)) => lock::stage(dir, &name),
                _ => path,
            };
            let state = if part_file(&target).is_file() {
                CacheState::Partial
            } else if local.is_some() {
                CacheState::WrongSize
            } else {
                CacheState::Missing
            };
            (0, state)
        };
        Self { name, size, have, cache }
    }
}

/// What fetching a model takes ([`plan`]).
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct Plan {
    /// The repository (`org/name`).
    pub repo: String,
    /// Its folder in the cache.
    pub dir: PathBuf,
    /// The files [`resolve`] fetches, in order (the small configuration files it reads to decide
    /// are not counted).
    pub files: Vec<PlanFile>,
}

impl Plan {
    /// Bytes of all the files (those of unknown size not counted).
    pub fn total(&self) -> u64 {
        self.files.iter().map(|f| f.size.unwrap_or(f.have)).sum()
    }
    /// Known bytes still to download, before resuming any partial files.
    pub fn missing(&self) -> u64 {
        self.files.iter().map(|f| f.size.map_or(0, |s| s.saturating_sub(f.have))).sum()
    }
    pub fn to_json(&self) -> serde_json::Value {
        serde_json::json!({
            "repo": self.repo,
            "dir": self.dir.display().to_string(),
            "total": self.total(),
            "missing": self.missing(),
            "changed_files": self.files.iter().filter(|f| f.cache == CacheState::Changed).count(),
            "files": self.files.iter().map(|f| serde_json::json!({"name": f.name, "size": f.size, "have": f.have, "cache": f.cache})).collect::<Vec<_>>(),
        })
    }
}

/// The files a [`resolve`] of `spec` (`org/name`, `org/name:QUANT` or one file of a repository,
/// `org/name/path/file`) would fetch, with their sizes and what the cache already has, without
/// downloading anything (the few small files that decide which weights are needed, such as a
/// weight index, are read into memory). Errors for a local path.
pub fn plan(spec: &str, cache_dir: Option<&Path>) -> Result<Plan> {
    with_planned(spec, cache_dir, None, &inspect_plan)
}

fn inspect_plan(repo: &str, dir: &Path, list: &Listing, names: Vec<String>) -> Result<Plan> {
    Ok(Plan {
        repo: repo.to_string(),
        dir: dir.to_path_buf(),
        files: names
            .into_iter()
            .map(|name| {
                let entry = list.get(&name);
                PlanFile::inspect(repo, dir, name, entry)
            })
            .collect(),
    })
}

#[cfg(feature = "server")]
pub(crate) enum SetupPlan {
    Ready(Plan),
    Choose(Vec<GgufVariant>),
}

#[cfg(feature = "server")]
pub(crate) fn setup_plan(spec: &str, cache_dir: Option<&Path>) -> Result<SetupPlan> {
    with_planned(spec, cache_dir, Some(SetupPlan::Choose), &|repo, dir, list, names| {
        inspect_plan(repo, dir, list, names).map(SetupPlan::Ready)
    })
}

// Fixed CDN releases. The six Demucs checkpoints share one directory. A plan names
// just the files in the selected bag, even if the directory already exists.
fn release_plan<T>(spec: &str, cache_dir: Option<&Path>, f: &Planned<'_, T>) -> Result<T> {
    if spec == crate::gigaam::vad::CDN_ID {
        let dir = cache_dir.map_or_else(cache_root, Path::to_path_buf).join("gigaam--vad");
        let name = String::from("vad.ckpt");
        let url = format!("{}/{name}", crate::gigaam::config::CDN);
        let hash = "b0673c0184bc30c4839e6e878d1a9d70c86fa538a29e55b24c382ddcb9afb2bf";
        let sum = Sum::Sha256(sha256_of_hex(hash).context("invalid GigaAM VAD hash")?);
        let src = Source::Url(url, Some(Check::Sum(sum)));
        let list = Listing::from([(name.clone(), (Some(crate::gigaam::vad::CDN_BYTES), src))]);
        return f(spec, &dir, &list, vec![name]);
    }
    use crate::demucs;
    let dir = cache_dir.map_or_else(cache_root, Path::to_path_buf).join(demucs::CACHE_FOLDER);
    let members = demucs::named_bag(spec).map_or_else(|| vec![spec.to_owned()], |b| b.models);
    let mut list = Listing::new();
    let mut names = Vec::new();
    for sig in members {
        let name = demucs::file_name(&sig).context("unknown Demucs checkpoint")?;
        let (size, hash) = demucs::checkpoint(&sig).context("missing Demucs file information")?;
        let check = Check::Sum(Sum::Sha256(sha256_of_hex(hash).context("invalid Demucs SHA-256")?));
        let url = format!("{}{name}", demucs::ROOT_URL);
        list.insert(name.clone(), (Some(size), Source::Url(url, Some(check))));
        names.push(name);
    }
    f(spec, &dir, &list, names)
}

pub(crate) fn fetch_release(spec: &str, cache_dir: Option<&Path>) -> Result<PathBuf> {
    release_plan(spec, cache_dir, &|repo, dir, list, names| {
        for (i, name) in names.iter().enumerate() {
            let (size, src) = &list[name];
            let path = dir.join(name);
            if offline() && !path.metadata().is_ok_and(|m| m.is_file() && Some(m.len()) == *size) {
                bail!(
                    "{repo}/{name}: missing or incomplete in {} and the client is offline",
                    dir.display()
                );
            }
            fetch_file(repo, dir, name, *size, src, i + 1, names.len())?;
            // Older oxinfer downloads and manually supplied files have no
            // verification record. Do not silently replace a bad local copy.
            if let (Some(n), Source::Url(_, Some(Check::Sum(sum)))) = (size, src)
                && integrity::recorded(dir, name) != Some(*sum)
                && integrity::Checks::new(dir).check(name, *n, sum, &mut |_, _| {})? != *sum
            {
                bail!("{repo}/{name}: SHA-256 mismatch, run oxinfer --model {repo} --refetch to replace it");
            }
        }
        Ok(dir.to_owned())
    })
}

/// What [`with_planned`] runs: `f(repository, its cache folder, its listing, names)`.
type Planned<'a, T> = dyn Fn(&str, &Path, &Listing, Vec<String>) -> Result<T> + 'a;

/// Runs `f(repository, its cache folder, its listing, names)` on the files a [`resolve`] of
/// `spec` would fetch (see [`plan`]); as [`with_listing`], it may run `f` twice.
fn with_planned<T>(spec: &str, cache_dir: Option<&Path>, choose: Option<fn(Vec<GgufVariant>) -> T>, f: &Planned<T>) -> Result<T> {
    if crate::groova::is_repo(spec) {
        bail!("{}", crate::groova::STATUS);
    }
    if crate::joi::is_repo(spec) {
        bail!("{}", crate::joi::STATUS);
    }
    if crate::skycua::is_repo(spec) {
        bail!("{}", crate::skycua::STATUS);
    }
    if crate::neutrino::is_repo(spec) {
        bail!("{}", crate::neutrino::STATUS);
    }
    if Path::new(spec).exists() {
        bail!("{spec}: a local path, nothing to fetch");
    }
    if spec == crate::gigaam::vad::CDN_ID || crate::demucs::is_model_name(spec) {
        return release_plan(spec, cache_dir, f);
    }
    if let Some(pipeline) = bundle(spec) {
        return pipeline.with_files(&repo_dir(spec, cache_dir), f);
    }
    let file = crate::model_cache::file_spec(spec);
    let (repo, quant) = match (&file, spec.split_once(':')) {
        (Some((repo, _)), _) => (repo.as_str(), None),
        (None, Some((r, q))) if r.split('/').count() == 2 => (r, Some(q)),
        _ => (spec, None),
    };
    let parts: Vec<&str> = repo.split('/').collect();
    if parts.len() != 2 || parts.iter().any(|s| s.is_empty() || s.starts_with('.')) || repo.starts_with('/') {
        bail!("{spec}: not a HuggingFace repo id of the form org/name (or org/name:QUANT, or org/name/FILE)");
    }
    let repo = crate::ltx::fetch_repo(repo);
    let dir = repo_dir(repo, cache_dir);
    with_listing(repo, &dir, &|list| {
        let names = match &file {
            Some((_, path)) if let Some(q) = bundled_gguf_quant(repo, path) => {
                spec_files(repo, Some(q), &dir, list, crate::dspark::Fetch::Default, &mut |name| {
                    peek_meta(repo, &dir, list, name)
                })?
            }
            Some((_, path)) if list.contains_key(path) => vec![path.clone()],
            Some((_, path)) => bail!("{repo}: no file {path}"),
            None => match spec_files(repo, quant, &dir, list, crate::dspark::Fetch::Default, &mut |name| {
                peek_meta(repo, &dir, list, name)
            }) {
                Ok(names) => names,
                Err(e) => {
                    if let Some(choose) = choose
                        && e.is::<PickGguf>()
                    {
                        let rows = list_ggufs(repo, &dir, list);
                        if !rows.is_empty() {
                            return Ok(choose(rows));
                        }
                    }
                    return Err(e);
                }
            },
        };
        // A file the cache's own listing lacks is one the cache cannot give.
        if let Some(gone) = names.iter().find(|n| is_cached_listing(list) && !list.contains_key(*n)) {
            bail!("{repo}: {gone} is not in the cache");
        }
        f(repo, &dir, list, names)
    })
}

/// What [`verify()`] found of one file of the cache.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Checked {
    /// Read and hashed now: it has the sum the hub lists.
    Ok,
    /// Verified before (when it was downloaded, or by an earlier check) and not changed since:
    /// not read again.
    Recorded,
    /// It was wrong, was fetched again and is now verified (only with `refetch`).
    Refetched,
    /// Not the file the hub lists: another size, or another sum.
    Wrong,
    /// No hub gives a sum to check it against (and it has no record): its size is all that is
    /// known.
    NoHash,
    /// Not in the cache: a load fetches it.
    Missing,
}

/// One file of a [`Verification`].
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct VerifiedFile {
    /// The path in the repository.
    pub name: String,
    /// Its size in the cache (None when it is not there).
    pub size: Option<u64>,
    pub state: Checked,
    /// What was compared, in words (the line [`verify()`] printed for it).
    pub note: String,
}

/// What [`verify()`] found.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct Verification {
    /// The repository (`org/name`).
    pub repo: String,
    /// Its folder in the cache.
    pub dir: PathBuf,
    /// The files a load would use, in order.
    pub files: Vec<VerifiedFile>,
}

impl Verification {
    /// How many files are in `state`.
    pub fn count(&self, state: Checked) -> usize {
        self.files.iter().filter(|f| f.state == state).count()
    }
}

/// Checks the files of the cache that a [`resolve`] of `spec` would use (`org/name`,
/// `org/name:QUANT` or one file, `org/name/path/file`: those of [`plan`]) against the sums the
/// hub lists, and says of each what it found, on the standard error and in what it returns.
///
/// A file with a record of an earlier verification that has not changed since (same size and
/// modification time) is not read again; any other is read and hashed (SHA-256 for a file kept
/// in LFS, the git blob id for the others; a file of the mirror against huggingface.co's
/// listing), with a progress line, and written down when it is right. Nothing is downloaded
/// and nothing removed unless `refetch` is set: a wrong file is then removed and fetched again,
/// which also verifies it. A file that is not in the cache is reported and left to the next
/// load. Offline, or when no hub answers, the records are all there is to go by.
///
/// The error is of the listing or of reading a file; wrong files are in the result
/// ([`Verification::count`] of [`Checked::Wrong`]), not an error.
pub fn verify(spec: &str, cache_dir: Option<&Path>, refetch: bool) -> Result<Verification> {
    with_planned(spec, cache_dir, None, &|repo, dir, list, names| {
        let cfg = net::cfg();
        eprintln!(
            "[verifying {} file{} of {repo} in {}]",
            names.len(),
            if names.len() == 1 { "" } else { "s" },
            dir.display()
        );
        let mut checks = integrity::Checks::new(dir);
        let mut files = Vec::with_capacity(names.len());
        for (i, name) in names.iter().enumerate() {
            let (listed, src) = list.get(name).with_context(|| format!("{repo}: {name} is not in the listing"))?;
            // A recorded or missing file needs no hashing loop. Still give
            // a background caller a chance to cancel between files.
            report(&Progress {
                repo,
                file: name,
                index: i + 1,
                count: names.len(),
                done: 0,
                total: *listed,
            });
            let mut f = verify_file(&cfg, repo, &mut checks, name, *listed, src, (i + 1, names.len()))?;
            if f.state == Checked::Wrong && refetch {
                if matches!(src, Source::Cached) {
                    f.note += "; not fetched again: no hub was asked";
                } else {
                    eprintln!("  WRONG     {name}: {}; removing it and fetching it again", f.note);
                    integrity::forget(dir, name);
                    std::fs::remove_file(dir.join(name)).with_context(|| format!("remove {}", dir.join(name).display()))?;
                    fetch_file(repo, dir, name, *listed, src, i + 1, names.len())?;
                    f.size = std::fs::metadata(dir.join(name)).ok().map(|m| m.len());
                    f.state = Checked::Refetched;
                    f.note = match integrity::recorded(dir, name) {
                        Some(s) => format!("fetched again, {} checked", s.kind()),
                        None => "fetched again, checked by size only".to_string(),
                    };
                }
            }
            let tag = match f.state {
                Checked::Ok | Checked::Recorded => "ok",
                Checked::Refetched => "refetched",
                Checked::Wrong => "WRONG",
                Checked::NoHash => "no hash",
                Checked::Missing => "missing",
            };
            eprintln!("  {tag:<9} {name}: {}", f.note);
            report(&Progress {
                repo,
                file: name,
                index: i + 1,
                count: names.len(),
                done: f.size.unwrap_or(0),
                total: f.size,
            });
            files.push(f);
        }
        Ok(Verification {
            repo: repo.to_string(),
            dir: dir.to_path_buf(),
            files,
        })
    })
}

/// [`verify()`] of one file: `listed` and `src` are the listing's, `nth` its place among the files.
fn verify_file(
    cfg: &net::Cfg,
    repo: &str,
    checks: &mut integrity::Checks<'_>,
    name: &str,
    listed: Option<u64>,
    src: &Source,
    nth: (usize, usize),
) -> Result<VerifiedFile> {
    use std::io::IsTerminal;
    let dir = checks.dir;
    let path = dir.join(name);
    let size = std::fs::metadata(&path).ok().filter(|m| m.is_file()).map(|m| m.len());
    let found = |state, note: String| {
        Ok(VerifiedFile {
            name: name.to_string(),
            size,
            state,
            note,
        })
    };
    let Some(have) = size else {
        return found(Checked::Missing, "not in the cache; a load fetches it".to_string());
    };
    if let Some(l) = listed.filter(|l| *l != have) {
        return found(Checked::Wrong, format!("{have} bytes, the hub lists {l}"));
    }
    let (sum, _) = integrity::check_of(cfg, repo, name, Some(have), src);
    let was = integrity::recorded(dir, name);
    let sum = match (was, sum) {
        (Some(w), Some(s)) if w == s => return found(Checked::Recorded, format!("{}, {} verified earlier", human_gb(have), s.kind())),
        (Some(w), Some(s)) if w.kind() == s.kind() => {
            return found(
                Checked::Wrong,
                format!(
                    "its {} is {}, the hub now lists {} (another revision of the file)",
                    s.kind(),
                    w.hex(),
                    s.hex()
                ),
            );
        }
        (Some(w), None) => {
            return found(
                Checked::Recorded,
                format!("{}, {} verified earlier; no hub lists a hash now", human_gb(have), w.kind()),
            );
        }
        (None, None) => {
            let why = match src {
                Source::Cached => "no hub was asked",
                _ => "no hub lists a hash for it",
            };
            return found(Checked::NoHash, format!("{}, {why}: only its size is known", human_gb(have)));
        }
        (_, Some(s)) => s,
    };
    let (t0, tty) = (Instant::now(), std::io::stderr().is_terminal());
    let label = format!("[{}/{}] {name}", nth.0, nth.1);
    let mut last = Instant::now();
    let got = checks.check(name, have, &sum, &mut |done, total| {
        report(&Progress {
            repo,
            file: name,
            index: nth.0,
            count: nth.1,
            done,
            total: Some(total),
        });
        // A terminal has a progress line; a log one line every 30 s of a long file.
        if last.elapsed() >= if tty { Duration::from_millis(200) } else { Duration::from_secs(30) } {
            last = Instant::now();
            let line = progress_line(&label, done, Some(total), t0.elapsed().as_secs_f64());
            if tty {
                eprint!("\r\x1b[K{line}");
            } else {
                eprintln!("{line}");
            }
        }
    })?;
    if tty {
        eprint!("\r\x1b[K");
    }
    if got != sum {
        return found(
            Checked::Wrong,
            format!("its {} is {}, the hub lists {}", sum.kind(), got.hex(), sum.hex()),
        );
    }
    let secs = t0.elapsed().as_secs_f64().max(1e-3);
    found(
        Checked::Ok,
        format!(
            "{}, {} checked in {secs:.0}s ({:.0} MB/s)",
            human_gb(have),
            sum.kind(),
            have as f64 / secs / 1e6
        ),
    )
}

/// The files a fetch of `repo` (of its `quant` file for `org/name:QUANT`) into `dir` takes from
/// `list`: what [`plan`] counts, [`resolve`] fetches and the catalog audit checks. `draft`: the
/// draft choice of the load it is for (on this machine for a plan; on a device that uses every
/// default draft for the audit, which checks the most a fetch takes).
fn spec_files(
    repo: &str,
    quant: Option<&str>,
    dir: &Path,
    list: &Listing,
    draft: crate::dspark::Fetch,
    meta: &mut Meta,
) -> Result<Vec<String>> {
    match quant {
        Some(q) => {
            let (name, mut parts) = gguf_parts(repo, q, list, Some(dir))?;
            parts.extend(gguf_mmproj(
                list,
                &name,
                &mmprojs_present(dir, &name),
                &crate::pixtral::Mmproj::Auto,
            ));
            parts.extend(minicpmo_inputs(repo, list, &crate::pixtral::Mmproj::Auto));
            parts.extend(gguf_draft(repo, list, dir, &name, draft));
            Ok(parts)
        }
        None => repo_files(repo, list, meta, Some(dir)),
    }
}

/// Percent-encodes a repository path for a URL (keeps `/` and unreserved characters).
fn url_path(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for b in s.bytes() {
        if b.is_ascii_alphanumeric() || b"-._~/".contains(&b) {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

pub use civitai::{check_key as check_civitai_key, env_key as civitai_env_key, set_stored_key as set_stored_civitai_key};
#[cfg(test)]
pub(crate) use civitai::{with_host as with_civitai_host, with_server as with_civitai_server};
#[cfg(test)]
pub(crate) use token::{TEST_LOCK as TOKEN_TEST_LOCK, testing as token_testing, with_endpoint};
pub use token::{TokenCheck, check_token, env_token, set_stored_token};

/// The token sent to the HuggingFace endpoint: the environment's, else the one a server stores
/// ([`set_stored_token`]).
fn token() -> Option<String> {
    token::current()
}

/// The body of a plain GET of `url` (no HuggingFace token), for image URLs in decision requests
/// and release archives: any size, so without a deadline for the whole of it, but with the
/// client's bounds on the lookup, each connection attempt and each silence of the server.
///
/// The connection is closed with the response (HTTP/1.1, `Connection: close`). The client
/// library otherwise keeps it for the next request to that host, with no limit of time: a
/// server that asks GitHub for the latest release once an hour, or fetches the images its
/// requests name, would hold a socket to each host for as long as it runs, long after the other
/// end closed it.
pub fn http_get(url: &str) -> Result<Vec<u8>> {
    let resp = net::request(&net::cfg(), url, false)?
        .http11_only()
        .header("Connection", "close")
        .send()
        .map_err(|e| anyhow!("{url}: {e}"))?;
    if resp.status != 200 {
        bail!("{url}: HTTP {}", resp.status);
    }
    Ok(resp.body)
}

/// Fetches `url` into `dir/name` for a checkpoint that no hub lists (a model released as plain
/// files), as a repository's file is fetched: resumable through a `.rsurlpart` file, with the
/// progress hook and the terminal's progress line; `label` names it there. A file already under
/// its final name is taken as whole. Offline or under [`cache_only`] a missing file is an error.
pub fn fetch_url(label: &str, dir: &Path, name: &str, url: &str) -> Result<PathBuf> {
    let path = dir.join(name);
    if std::fs::metadata(&path).is_ok_and(|m| m.len() > 0) {
        return Ok(path);
    }
    if offline() {
        bail!("{label}/{name}: not in the cache ({}) and the client is offline", dir.display());
    }
    fetch_file(label, dir, name, None, &Source::Url(url.to_string(), None), 1, 1)?;
    Ok(path)
}

/// [`fetch_url`] for a file whose publisher gives its MD5 (`md5`, 32 hex digits): a download is
/// checked against it, fetched once more from the start when it does not match, and refused
/// (nothing kept) when it does not match twice, as a file with a SHA-256 in a hub's listing is.
/// A file already in the cache is checked once (read whole; then recorded, as a verified hub
/// file is): one that does not have the sum is removed and fetched again.
pub fn fetch_url_md5(label: &str, dir: &Path, name: &str, url: &str, md5: &str) -> Result<PathBuf> {
    let sum = integrity::unhex::<16>(md5)
        .map(Sum::Md5)
        .with_context(|| format!("{label}/{name}: bad md5 {md5:?}"))?;
    let path = dir.join(name);
    if std::fs::metadata(&path).is_ok_and(|m| m.len() > 0) {
        if integrity::recorded(dir, name) == Some(sum) {
            return Ok(path);
        }
        let got = integrity::sum_of_file(&path, &sum, &mut |_, _| {}).with_context(|| format!("read {}", path.display()))?;
        if got == sum {
            // (A cache that cannot be written to any more keeps the file and has no record.)
            let _ = integrity::record(dir, name, &sum);
            return Ok(path);
        }
        eprintln!(
            "note: {label}/{name} in the cache does not have the md5 its publisher gives ({md5}, it has {}); removed, fetching it again",
            got.hex()
        );
        integrity::forget(dir, name);
        std::fs::remove_file(&path).with_context(|| format!("remove {}", path.display()))?;
    }
    if offline() {
        bail!("{label}/{name}: not in the cache ({}) and the client is offline", dir.display());
    }
    fetch_file(label, dir, name, None, &Source::Url(url.to_string(), Some(Check::Sum(sum))), 1, 1)?;
    Ok(path)
}

thread_local! {
    /// This thread serves from the cache alone ([`cache_only`]).
    static CACHE_ONLY: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// What a load that would need the network says under [`cache_only`]; the server tells such
/// loads by it.
pub const CACHE_ONLY_WHY: &str = "downloads are not allowed for this request";

/// Runs `f` with this thread's repository loads served from the cache alone, as offline: no hub
/// is asked for a listing and no file is fetched, and a load the cache cannot serve fails with
/// [`CACHE_ONLY_WHY`] in its error. For the requests of a caller that may use the models that
/// are downloaded but must not download any (the server's user keys). Only this thread: a
/// thread started inside `f` is not covered unless it enters its own scope
/// ([`is_cache_only`] says whether to). [`http_get`] is not a repository load and still works.
pub fn cache_only<T>(f: impl FnOnce() -> T) -> T {
    struct Reset(bool);
    impl Drop for Reset {
        fn drop(&mut self) {
            CACHE_ONLY.with(|c| c.set(self.0));
        }
    }
    let _reset = Reset(CACHE_ONLY.with(|c| c.replace(true)));
    f()
}

/// Whether `e` says that no hub answered (as opposed to a hub answering "no"): the error of a
/// load or a [`plan`] that needed a listing or a file and could not ask for it.
pub fn hub_unreachable(e: &anyhow::Error) -> bool {
    net::is_unreachable(e)
}

/// Whether this thread is inside [`cache_only`].
pub fn is_cache_only() -> bool {
    CACHE_ONLY.with(|c| c.get())
}

/// Runs `f` with this thread's hub client pointed at local servers, the bounds of its requests
/// a second or two (tests of other modules that must tell whether a hub was asked).
#[cfg(test)]
pub(crate) fn with_test_hubs<T>(hf: std::net::SocketAddr, mirror: std::net::SocketAddr, f: impl FnOnce() -> T) -> T {
    let long = Duration::from_secs(30);
    let cfg = net::Cfg {
        hf: format!("http://{hf}"),
        mirror_api: format!("http://{mirror}/Model:get"),
        hub: Some(Hub::Auto),
        offline: false,
        check: Duration::from_millis(1500),
        meta: Duration::from_millis(3000),
        connect: long,
        stall: Duration::from_millis(1000),
        retries: 1,
        backoff: Duration::from_millis(10),
        down_for: Duration::from_secs(600),
        settle: Duration::from_millis(40),
        resolver: std::sync::Arc::new(net::Eyeballs::system(long, long, Duration::from_millis(50))),
    };
    net::with_cfg(cfg, f)
}

/// The error of a network access to a hub attempted under [`cache_only`].
fn refuse_cache_only(what: &str) -> Result<()> {
    if is_cache_only() {
        bail!("{what}: {CACHE_ONLY_WHY}");
    }
    Ok(())
}

/// 0 = unset (the environment decides), 1 = offline, 2 = online.
static OFFLINE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Offline mode for later loads, overriding the environment: a repo id is served from the cache
/// without asking any hub, and a load the cache cannot serve fails at once.
pub fn set_offline(offline: bool) {
    OFFLINE.store(if offline { 1 } else { 2 }, std::sync::atomic::Ordering::Relaxed);
}

/// Whether the hub client is offline: what [`set_offline`] was given, else `HF_HUB_OFFLINE` or
/// `OXINFER_OFFLINE` set to `1`, `true`, `yes` or `on`.
pub fn offline() -> bool {
    match OFFLINE.load(std::sync::atomic::Ordering::Relaxed) {
        1 => true,
        2 => false,
        _ => ["HF_HUB_OFFLINE", "OXINFER_OFFLINE"]
            .iter()
            .any(|v| std::env::var(v).is_ok_and(|v| net::truthy(&v))),
    }
}

#[derive(Deserialize)]
struct Sibling {
    rfilename: String,
    #[serde(default)]
    size: Option<u64>,
    /// What the hub knows of a file kept in LFS (the weights).
    #[serde(default)]
    lfs: Option<Lfs>,
    /// The id of the file as a git blob (asked for with `blobs=true`): of its content for a
    /// file kept in git, of the LFS pointer for a file kept in LFS.
    #[serde(default, rename = "blobId")]
    blob_id: Option<String>,
}

#[derive(Deserialize)]
struct Lfs {
    /// The SHA-256 of the file's content, in hex.
    #[serde(default)]
    sha256: String,
}

/// The 32 bytes of a SHA-256 given as 64 hex digits; None for anything else.
fn sha256_of_hex(hex: &str) -> Option<[u8; 32]> {
    integrity::unhex(hex)
}

/// Reuse the hub verification record for the same bytes, or hash a local
/// checkpoint once when attaching an adapter pinned to a particular base.
pub(crate) fn matches_sha256(dir: &Path, name: &str, hex: &str) -> Result<bool> {
    let expected = Sum::Sha256(sha256_of_hex(hex).context("invalid SHA-256 digest")?);
    if let Some(got @ Sum::Sha256(_)) = integrity::recorded(dir, name) {
        return Ok(got == expected);
    }
    let size = std::fs::metadata(dir.join(name))?.len();
    Ok(integrity::Checks::new(dir).check(name, size, &expected, &mut |_, _| {})? == expected)
}

impl Sibling {
    /// What the listing says of the file's content: the SHA-256 of a file kept in LFS, the git
    /// blob id of any other.
    fn sum(&self) -> Option<Sum> {
        match &self.lfs {
            Some(l) => sha256_of_hex(&l.sha256).map(Sum::Sha256),
            None => self.blob_id.as_deref().and_then(integrity::unhex).map(Sum::GitSha1),
        }
    }
}

#[derive(Deserialize)]
struct RepoInfo {
    #[serde(default)]
    siblings: Vec<Sibling>,
}

const SMALL_FILES: [&str; 9] = [
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "chat_template.jinja",
    "processor_config.json",
    "preprocessor_config.json",
    "video_preprocessor_config.json",
];

/// Where a repository file comes from.
#[derive(Clone)]
enum Source {
    /// A URL, with what the content is checked against, when anything: the sum huggingface.co's
    /// listing gives (the SHA-256 of a file kept in LFS, the git blob id of any other), or for
    /// a file of the mirror, whose listing has none, that listing looked up ([`Check::Hub`]).
    Url(String, Option<Check>),
    /// Small files the mirror inlines as `data:` URLs.
    Inline(Vec<u8>),
    /// A file of the cache's own listing ([`cached_listing`]): on disk, with nowhere to fetch it
    /// from.
    Cached,
}

/// A repository's file listing: name -> (size, source).
type Listing = HashMap<String, (Option<u64>, Source)>;

/// The ATOnline model mirror: `AI/Model:get` lists a repo's files with download URLs.
pub const MIRROR_API: &str = "https://ws.atonline.com/_special/rest/AI/Model:get";

#[derive(Deserialize)]
struct MirrorFile {
    #[serde(rename = "Filename")]
    filename: String,
    #[serde(rename = "Size")]
    size: String,
    #[serde(rename = "Url")]
    url: String,
}

#[derive(Deserialize)]
struct MirrorModel {
    #[serde(rename = "Files")]
    files: Vec<MirrorFile>,
}

#[derive(Deserialize)]
struct MirrorReply {
    data: MirrorModel,
}

/// A status that says the server could not answer now (as opposed to "no"): the hub counts as
/// not reachable.
fn try_later(status: u16) -> bool {
    status == 408 || status == 429 || status >= 500
}

/// Lists `repo` on the mirror within `total`; Ok(None) when the mirror does not carry it.
fn list_mirror(cfg: &net::Cfg, repo: &str, total: Duration) -> Result<Option<Listing>> {
    let api = format!("{}?key={repo}", cfg.mirror_api);
    let resp = net::send(net::request(cfg, &api, false)?, total).with_context(|| api.clone())?;
    match resp.status {
        200 => {}
        404 => return Ok(None),
        s if try_later(s) => return Err(net::unreachable(format!("{api}: HTTP {s}"))),
        s => bail!("{api}: HTTP {s}"),
    }
    // Not the mirror's JSON: something on the way answered in its place (a captive portal).
    let reply: MirrorReply =
        serde_json::from_slice(&resp.body).map_err(|e| net::unreachable(format!("{api}: not the mirror's answer ({e})")))?;
    let mut out = Listing::new();
    for f in reply.data.files {
        let src = match f.url.strip_prefix("data:") {
            Some(d) => {
                let b64 = d
                    .split_once(";base64,")
                    .map(|(_, b)| b)
                    .with_context(|| format!("{}: unsupported data URL", f.filename))?;
                Source::Inline(crate::b64::decode(b64).with_context(|| format!("{}: bad base64", f.filename))?)
            }
            None => Source::Url(f.url, Some(Check::Hub)),
        };
        out.insert(f.filename, (f.size.parse().ok(), src));
    }
    Ok(Some(out))
}

/// `org/name@revision` split into the repository and the revision (a branch, tag or commit;
/// None without `@`). A revision's files are cached in their own folder (`org--name@revision`)
/// and listed on huggingface.co only (the mirror carries the main branch).
pub fn split_revision(repo: &str) -> (&str, Option<&str>) {
    match repo.split_once('@') {
        Some((r, rev)) if !rev.is_empty() => (r, Some(rev)),
        _ => (repo, None),
    }
}

/// Lists `repo` on huggingface.co (or the `HF_ENDPOINT` server) within `total`.
fn list_hf(cfg: &net::Cfg, repo: &str, total: Duration) -> Result<Listing> {
    let hf = &cfg.hf;
    let (name, rev) = split_revision(repo);
    let api = match rev {
        Some(r) => format!("{hf}/api/models/{name}/revision/{}?blobs=true", url_path(r)),
        None => format!("{hf}/api/models/{repo}?blobs=true"),
    };
    let resp = net::send(net::request(cfg, &api, true)?, total).with_context(|| api.clone())?;
    match resp.status {
        200 => {}
        401 | 403 | 404 if name.eq_ignore_ascii_case("Qwen/Qwen-Image-3.5") => {
            bail!("{repo}: no checkpoint available from {hf} (HTTP {}). {QWEN_IMAGE_35}", resp.status)
        }
        // (Without a token the hub answers 401 for a repository that does not exist, too.)
        401 | 403 => bail!("{}", token::denied(repo, resp.status)),
        404 => bail!("{repo}: repository not found on {hf}"),
        s if try_later(s) => return Err(net::unreachable(format!("{api}: HTTP {s}"))),
        s => bail!("{api}: HTTP {s}"),
    }
    let info: RepoInfo = serde_json::from_slice(&resp.body).map_err(|e| net::unreachable(format!("{api}: not the hub's answer ({e})")))?;
    Ok(info
        .siblings
        .into_iter()
        .map(|s| {
            let url = format!("{hf}/{name}/resolve/{}/{}", url_path(rev.unwrap_or("main")), url_path(&s.rfilename));
            let sum = s.sum().map(Check::Sum);
            (s.rfilename, (s.size, Source::Url(url, sum)))
        })
        .collect())
}

/// Where repositories are fetched from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Hub {
    /// The mirror, then huggingface.co for repos it does not carry (the default).
    Auto,
    /// The ATOnline mirror only.
    Mirror,
    /// huggingface.co only.
    HuggingFace,
}

static HUB: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Selects the hub for later fetches, overriding `OXINFER_HUB`.
pub fn set_hub(hub: Hub) {
    HUB.store(hub as u8 + 1, std::sync::atomic::Ordering::Relaxed);
}

/// The hub in use: the one given to [`set_hub`], else `OXINFER_HUB=auto|mirror|hf`, else `Auto`.
pub fn hub() -> Result<Hub> {
    Ok(match HUB.load(std::sync::atomic::Ordering::Relaxed) {
        1 => Hub::Auto,
        2 => Hub::Mirror,
        3 => Hub::HuggingFace,
        _ => match std::env::var("OXINFER_HUB").unwrap_or_default().as_str() {
            "" | "auto" => Hub::Auto,
            "mirror" => Hub::Mirror,
            "hf" => Hub::HuggingFace,
            h => bail!("OXINFER_HUB={h}: expected auto, mirror or hf"),
        },
    })
}

/// The hub's listing of `repo`, the whole of it within `total`. An error that is
/// [`net::is_unreachable`] says that no hub answered; any other is a hub's answer.
fn listing(cfg: &net::Cfg, repo: &str, total: Duration) -> Result<Listing> {
    refuse_cache_only(repo)?;
    let t0 = Instant::now();
    let left = || total.saturating_sub(t0.elapsed());
    let hub = match cfg.hub {
        Some(h) => h,
        None => hub()?,
    };
    // A revision is huggingface.co's alone.
    let hub = if split_revision(repo).1.is_some() && hub == Hub::Auto {
        Hub::HuggingFace
    } else {
        hub
    };
    match hub {
        Hub::HuggingFace => list_hf(cfg, repo, total),
        Hub::Mirror => list_mirror(cfg, repo, total)?.with_context(|| format!("{repo}: not on the mirror ({})", cfg.mirror_api)),
        // The mirror gets half of the time, so that huggingface.co can still be asked.
        Hub::Auto => match list_mirror(cfg, repo, total / 2) {
            Ok(Some(l)) => Ok(l),
            Ok(None) => list_hf(cfg, repo, left()),
            Err(mirror) => match list_hf(cfg, repo, left()) {
                Ok(l) => {
                    eprintln!("[mirror unavailable ({mirror:#}); using {}]", cfg.hf);
                    Ok(l)
                }
                // A mirror that did not answer may be the one place that carries the repo:
                // whatever the other hub says, the listing is not known.
                Err(hf) if net::is_unreachable(&mirror) => Err(net::unreachable(format!("{mirror:#}; {hf:#}"))),
                Err(hf) => Err(hf),
            },
        },
    }
}

/// The cache's own listing of a repository: every file of its folder `dir` under the name the
/// repository gives it, with its size on disk. A download in progress is kept in a
/// `.rsurlpart` file beside the final name until it is whole, so a file under its final name is
/// a complete one; empty files (never a download's result) and the part files are left out.
fn cached_listing(dir: &Path) -> Listing {
    cached_files(dir, false)
}

fn cached_files(dir: &Path, gguf_only: bool) -> Listing {
    fn walk(dir: &Path, prefix: &str, out: &mut Listing, gguf_only: bool) {
        let Ok(rd) = std::fs::read_dir(dir) else { return };
        for e in rd.flatten() {
            // DirEntry often already knows the type. In a mixed repo skip
            // unrelated files before constructing paths and reading sizes.
            let file = e.file_name();
            let file = file.to_string_lossy();
            let wanted = !gguf_only || file.ends_with(".gguf");
            let Ok(ty) = e.file_type() else { continue };
            if !wanted && !ty.is_symlink() && !ty.is_dir() {
                continue;
            }
            // Follow file links, e.g. shared GGUF parts, and folders.
            let md = if ty.is_symlink() {
                std::fs::metadata(e.path())
            } else {
                e.metadata()
            };
            let Ok(md) = md else { continue };
            if md.is_dir() {
                if !prefix.is_empty() || file != lock::DIR {
                    walk(&e.path(), &format!("{prefix}{file}/"), out, gguf_only);
                }
            } else if wanted
                && md.is_file()
                && md.len() > 0
                && !file.ends_with(".rsurlpart")
                && (!prefix.is_empty() || (file != DRAFT_NOTES && file != integrity::RECORDS))
            {
                out.insert(format!("{prefix}{file}"), (Some(md.len()), Source::Cached));
            }
        }
    }
    let mut out = Listing::new();
    walk(dir, "", &mut out, gguf_only);
    out
}

/// Whether `list` is the cache's own ([`cached_listing`]) rather than a hub's.
fn is_cached_listing(list: &Listing) -> bool {
    list.values().any(|(_, s)| matches!(s, Source::Cached))
}

/// Until when each hub that did not answer is left alone (see [`with_listing`]), by endpoint.
static HUB_DOWN: std::sync::Mutex<Vec<(String, Instant)>> = std::sync::Mutex::new(Vec::new());

/// Runs `f`, the part of a load that reads a repository's listing and fetches from it, on the
/// hub's listing of `repo` or, when no hub is to be asked or none answers, on the cache's own
/// ([`cached_listing`] of `dir`).
///
/// A load asks the hub every time, as huggingface_hub does, so that a repository that changed is
/// fetched again; what bounds the cost is the time given to the question. When the cache holds
/// files of the repository the hub has `check` (5 s) for the whole listing, both hubs together,
/// and a hub that does not answer is passed over: one note, then the cached files, and for the
/// next minute loads the cache can serve do not ask again. Only when the cache cannot serve the
/// load (nothing cached, or `f` fails on the cached files) does the listing get `meta` (30 s),
/// and its failure is the load's. Offline, `f` runs on the cached files alone. `f` may run twice.
fn with_listing<T>(repo: &str, dir: &Path, f: &dyn Fn(&Listing) -> Result<T>) -> Result<T> {
    let cfg = net::cfg();
    let cached = cached_listing(dir);
    let at = dir.display();
    if cfg.offline || is_cache_only() {
        const OFFLINE: &str = "offline (HF_HUB_OFFLINE, OXINFER_OFFLINE or --offline)";
        let why = if is_cache_only() { CACHE_ONLY_WHY } else { OFFLINE };
        if cached.is_empty() {
            let hint = if split_revision(repo).0.eq_ignore_ascii_case("Qwen/Qwen-Image-3.5") {
                format!(". {QWEN_IMAGE_35}")
            } else {
                String::new()
            };
            bail!("{repo}: {why}, and the repository is not in the cache ({at}){hint}");
        }
        return f(&cached).map_err(|e| anyhow!("{repo}: {why}, and the cache ({at}) cannot serve this load: {e:#}"));
    }
    let key = format!("{} {}", cfg.mirror_api, cfg.hf);
    // Why the cached files do not do, when they were tried.
    let mut lacking = None;
    if !cached.is_empty() {
        let down = {
            let d = HUB_DOWN.lock().unwrap_or_else(|e| e.into_inner());
            d.iter().any(|(k, until)| *k == key && Instant::now() < *until)
        };
        if down {
            match f(&cached) {
                Ok(v) => return Ok(v),
                Err(e) => lacking = Some(e),
            }
        } else {
            match listing(&cfg, repo, cfg.check) {
                Ok(list) => return f(&list),
                Err(e) if net::is_unreachable(&e) => match f(&cached) {
                    Ok(v) => {
                        let mut d = HUB_DOWN.lock().unwrap_or_else(|e| e.into_inner());
                        d.retain(|(k, _)| *k != key);
                        d.push((key, Instant::now() + cfg.down_for));
                        eprintln!(
                            "[the hub did not answer ({e:#}); using the cached files of {repo}, and not asking again for {} s]",
                            cfg.down_for.as_secs()
                        );
                        return Ok(v);
                    }
                    Err(e) => lacking = Some(e),
                },
                Err(e) => return Err(e),
            }
        }
    }
    // The cache cannot serve this load: the listing is needed, with the time that takes.
    match (listing(&cfg, repo, cfg.meta), lacking) {
        (Ok(list), _) => {
            // It answers again.
            HUB_DOWN.lock().unwrap_or_else(|e| e.into_inner()).retain(|(k, _)| *k != key);
            f(&list)
        }
        (Err(e), Some(lacking)) if net::is_unreachable(&e) => {
            bail!("{repo}: the hub did not answer ({e:#}), and the cache ({at}) cannot serve this load: {lacking:#}")
        }
        // Nothing cached and no hub: said as that, and still told from a hub's "no".
        (Err(e), None) if net::is_unreachable(&e) => Err(net::unreachable(format!(
            "{repo}: the hub did not answer ({e:#}), and the repository is not in the cache ({at})"
        ))),
        (Err(e), _) => Err(e),
    }
}

/// An ANEMLL Core ML repository: `meta.yaml` plus compiled `.mlmodelc` directories.
fn is_anemll_listing(list: &Listing) -> bool {
    list.contains_key("meta.yaml") && list.keys().any(|k| k.contains(".mlmodelc/"))
}

/// Files of an ANEMLL repository worth fetching: everything but its Python chat scripts,
/// uncompiled `.mlpackage`s and Finder / git metadata.
fn anemll_wanted(name: &str) -> bool {
    let base = name.rsplit('/').next().unwrap_or(name);
    !(base == ".DS_Store"
        || base == ".gitattributes"
        || (base.starts_with("chat") && base.ends_with(".py"))
        || name.contains(".mlpackage/"))
}

/// Plan and download agree on files reusable without another transfer.
/// The shared Qwen components can be linked in either direction, only
/// when their verified SHA-256 and file metadata match the listing.
fn reusable_file(repo: &str, dir: &Path, name: &str, sum: &integrity::Sum, size: u64) -> Option<PathBuf> {
    use crate::qwen_image::omni;
    if let Some(other) = integrity::same_content(dir, name, sum, size) {
        return Some(dir.join(other));
    }
    if !matches!(sum, integrity::Sum::Sha256(_)) || (repo != omni::BASE && !qwen21_shared(repo, name)) {
        return None;
    }
    // Only consider files shipped unmodified by the base repository.
    let parent = dir.parent()?;
    [omni::BASE, omni::REPO, crate::qwen_image::heretic::REPO]
        .into_iter()
        .filter(|&id| id != repo && (id == omni::BASE || qwen21_shared(id, name)))
        .find_map(|id| {
            let base = parent.join(id.replace('/', "--"));
            let path = base.join(name);
            let md = path.symlink_metadata().ok()?;
            (md.is_file() && md.len() == size && integrity::recorded(&base, name).as_ref() == Some(sum)).then_some(path)
        })
}

fn qwen21_shared(repo: &str, name: &str) -> bool {
    qwen21_pipeline(repo).is_some_and(|p| p.base.contains(&name))
}

impl Bundle {
    fn with_files<T>(&self, dir: &Path, f: &Planned<T>) -> Result<T> {
        with_listing(self.repo, dir, &|weights| {
            with_listing(self.base_repo, dir, &|base| {
                let mut files = Vec::new();
                let mut list = Listing::new();
                for (repo, source, names) in [(self.repo, weights, self.weights), (self.base_repo, base, self.base)] {
                    for &name in names {
                        let file = source.get(name).with_context(|| format!("{repo}: missing {name}"))?;
                        list.insert(name.to_string(), file.clone());
                        files.push(name.to_string());
                    }
                }
                f(self.repo, dir, &list, files)
            })
        })
    }
}

fn fetch_repo(repo: &str, dir: &Path) -> Result<()> {
    if let Some(pipeline) = bundle(repo) {
        return pipeline.with_files(dir, &|repo, dir, list, files| fetch_listed(repo, dir, list, &files));
    }
    with_listing(repo, dir, &|list| {
        let files = repo_files(repo, list, &mut |name| fetch_meta(repo, dir, list, name), Some(dir))?;
        fetch_listed(repo, dir, list, &files)
    })
}

/// Reads a small file of the listing that decides which files a fetch takes (`modules.json`,
/// a weight index), fetching it into the repository's folder.
type Meta<'a> = dyn FnMut(&str) -> Result<Vec<u8>> + 'a;

fn fetch_meta(repo: &str, dir: &Path, list: &Listing, name: &str) -> Result<Vec<u8>> {
    let (size, src) = list.get(name).with_context(|| format!("{repo}: {name} is not in the listing"))?;
    fetch_file(repo, dir, name, *size, src, 0, 0)?;
    std::fs::read(dir.join(name)).with_context(|| format!("read {}", dir.join(name).display()))
}

/// The same without writing anything: the cached copy, else the file fetched into memory.
fn peek_meta(repo: &str, dir: &Path, list: &Listing, name: &str) -> Result<Vec<u8>> {
    let (size, src) = list.get(name).with_context(|| format!("{repo}: {name} is not in the listing"))?;
    if let Ok(b) = std::fs::read(dir.join(name))
        && size.is_none_or(|s| s == b.len() as u64)
    {
        return Ok(b);
    }
    match src {
        Source::Inline(b) => Ok(b.clone()),
        Source::Cached => bail!("{repo}/{name}: not whole in the cache"),
        Source::Url(u, _) => {
            refuse_cache_only(&format!("{repo}/{name}"))?;
            let cfg = net::cfg();
            let resp = net::send(net::request(&cfg, u, cfg.is_hf(u))?, cfg.meta).with_context(|| format!("{repo}/{name}"))?;
            if cfg.is_hf(u) && matches!(resp.status, 401 | 403) {
                bail!("{}", token::denied(&format!("{repo}/{name}"), resp.status));
            }
            if resp.status != 200 {
                bail!("{repo}/{name}: HTTP {}", resp.status);
            }
            Ok(resp.body)
        }
    }
}

/// Fetches `files` of the listing (counted 1 to N in the progress reports).
fn fetch_listed(repo: &str, dir: &Path, list: &Listing, files: &[String]) -> Result<()> {
    let count = files.len();
    for (i, f) in files.iter().enumerate() {
        let (size, src) = list.get(f).with_context(|| format!("{repo}: {f} is not in the listing"))?;
        fetch_file(repo, dir, f, *size, src, i + 1, count)?;
    }
    Ok(())
}

/// A model family's own repository layout: the files a download of the repository takes, told
/// from the sorted names of its listing; None when the repository is not that family's.
type Layout = fn(names: &[&str]) -> Option<Vec<String>>;

/// The families whose repositories are laid out neither as a transformers checkpoint nor as a
/// diffusers pipeline. Each function is the family's own and stands beside its loader, which
/// fetches by the same list: a download through the server (the GUI's, a request's, a cluster
/// member's) and a load from the command line take the same files. A family whose loader calls
/// [`resolve_files`] with names of its own belongs here.
const LAYOUTS: &[Layout] = &[
    crate::hunyuan_world::repo_files,
    crate::lamq::repo_files,
    crate::voice_isolator::repo_files,
    crate::ocria::repo_files,
    crate::zonos::repo_files,
    crate::ltx::repo_files,
    crate::longcat_avatar::repo_files,
    crate::magi2::repo_files,
];

/// Parts of a model that its family's loader reads from the same repository beside the
/// transformers checkpoint, fetched with it when the repository has them: single files and
/// whole folders, each named by its family's constant (which the loader reads them by).
const EXTRA_FILES: &[&str] = &[crate::fish::CODEC_FILE, crate::arktts::CODEC_FILE];
const EXTRA_FOLDERS: &[&str] = &[
    crate::lfm3_omni::CODEC_DIR,
    crate::nemotron_image::TOKENIZER_DIR,
    crate::cohere_asr::ALIGNMENT_TOKENIZER_DIR,
];

/// The files a fetch of the repository takes (besides the small ones `meta` reads).
fn repo_files(repo: &str, list: &Listing, meta: &mut Meta, dir: Option<&Path>) -> Result<Vec<String>> {
    if crate::groova::is_repo(repo) {
        bail!("{}", crate::groova::STATUS);
    }
    if crate::joi::is_repo(repo) {
        bail!("{}", crate::joi::STATUS);
    }
    if crate::skycua::is_repo(repo) {
        bail!("{}", crate::skycua::STATUS);
    }
    if crate::neutrino::is_repo(repo) {
        bail!("{}", crate::neutrino::STATUS);
    }
    if zonos_small::is_repo(repo) {
        // The top-level safetensors are an independent, much larger Transformers export.
        return gguf_shards(zonos_small::BACKBONES[0].1, list, dir, true);
    }
    if let Some(weights) = crate::ajax::tensors(repo) {
        for &name in ["config.json", "tokenizer.json"].iter().chain(weights) {
            list.get(name)
                .with_context(|| format!("{repo}: missing required Ajax-9B file {name}"))?;
        }
        return Ok(SMALL_FILES
            .iter()
            .filter(|k| list.contains_key(**k))
            .chain(weights)
            .map(|s| s.to_string())
            .collect());
    }
    // The panorama auxiliaries have no transformers tokenizer.json. CLIPSeg
    // needs both original BPE files and MoGe reads a single PyTorch archive.
    let required: &[&str] = if repo.eq_ignore_ascii_case(crate::hunyuan_world::segment::REPO) {
        &["config.json", "vocab.json", "merges.txt", "model.safetensors"]
    } else if repo.eq_ignore_ascii_case(crate::hunyuan_world::moge::REPO) {
        &["model.pt"]
    } else {
        &[]
    };
    if !required.is_empty() {
        return required
            .iter()
            .map(|&file| {
                list.get(file).with_context(|| format!("{repo}: missing {file}"))?;
                Ok(file.to_owned())
            })
            .collect();
    }
    let mut names: Vec<&str> = list.keys().map(String::as_str).collect();
    names.sort_unstable();
    if let Some(files) = LAYOUTS.iter().find_map(|layout| layout(&names)) {
        return Ok(files);
    }
    if list.contains_key("model_index.json") {
        return diffusers_component_files(list, &[], meta, dir);
    }
    if is_anemll_listing(list) {
        let mut files: Vec<String> = list.keys().filter(|k| anemll_wanted(k)).cloned().collect();
        files.sort();
        return Ok(files);
    }
    let mut files: Vec<String> = SMALL_FILES
        .iter()
        .filter(|f| list.contains_key(**f))
        .map(|f| f.to_string())
        .collect();
    // Mistral 5: Mistral's own files only (`params.json`, the tekken vocabulary), no
    // transformers configuration.
    let native = !list.contains_key("config.json") && list.contains_key("params.json");
    if native {
        files.extend(
            crate::mistral5::NATIVE_FILES
                .iter()
                .filter(|f| list.contains_key(**f))
                .map(|f| f.to_string()),
        );
    }
    // Qwen4: no tokenizer.json at the top (a tiktoken vocabulary and Python code), the
    // conventional tokenizer and its chat template in `tokenizer-compat/`.
    if !list.contains_key("tokenizer.json") {
        let compat = crate::engine::COMPAT_TOKENIZER_DIR;
        files.extend(
            ["tokenizer.json", "tokenizer_config.json", "chat_template.jinja"]
                .iter()
                .map(|f| format!("{compat}/{f}"))
                .filter(|f| list.contains_key(f)),
        );
    }
    // Jev decision bundles: the head, adapter and configs (`crate::decide`); the LM-head
    // readout's adapter only when there is no slot head.
    let mut decision: Vec<&str> = crate::decide::ASSET_FILES.to_vec();
    if list.contains_key("decision_config.json") && list.contains_key("readout.safetensors") {
        decision.extend(["decision_config.json", "readout.safetensors"]);
    }
    if !list.contains_key("head.safetensors") {
        decision.extend(crate::decide::LM_ADAPTER_FILES);
    }
    decision.retain(|f| list.contains_key(*f) && !files.iter().any(|g| g == f));
    files.extend(decision.into_iter().map(str::to_string));
    // sentence-transformers layout (embedding models): the module list, the prompts, and each
    // module's folder (pooling, dense projections); BGE-M3's sparse and multi-vector heads.
    if list.contains_key("modules.json") {
        let modules: serde_json::Value = serde_json::from_slice(&meta("modules.json")?)?;
        for f in [
            "config_sentence_transformers.json",
            "sentence_bert_config.json",
            "sparse_linear.pt",
            "colbert_linear.pt",
        ] {
            if list.contains_key(f) {
                files.push(f.into());
            }
        }
        for m in modules.as_array().into_iter().flatten() {
            let path = m["path"].as_str().unwrap_or_default();
            if path.is_empty() {
                continue;
            }
            // A dense module named `X_N` may have siblings `X_M`: the same projection to other
            // output sizes (stella's `2_Dense_256` ... `2_Dense_8192`), a few MB each.
            let mut paths = vec![path.to_string()];
            if let Some((stem, n)) = path.rsplit_once('_')
                && n.parse::<usize>().is_ok()
            {
                let mut sib: Vec<String> = list
                    .keys()
                    .filter_map(|k| k.strip_suffix("/config.json"))
                    .filter(|p| *p != path)
                    .filter(|p| {
                        p.strip_prefix(stem)
                            .and_then(|r| r.strip_prefix('_'))
                            .is_some_and(|m| m.parse::<usize>().is_ok())
                    })
                    .map(str::to_string)
                    .collect();
                sib.sort();
                paths.extend(sib);
            }
            for path in &paths {
                for f in ["config.json", "model.safetensors", "pytorch_model.bin"] {
                    let name = format!("{path}/{f}");
                    if list.contains_key(&name) && !(f == "pytorch_model.bin" && list.contains_key(&format!("{path}/model.safetensors"))) {
                        files.push(name);
                    }
                }
            }
        }
    }
    // Mistral's own layout (`consolidated*.safetensors`, read by transformers through
    // config.json's `transformers_weights`) when there is no transformers-named copy.
    let index = ["model.safetensors.index.json", "consolidated.safetensors.index.json"]
        .into_iter()
        .find(|n| list.contains_key(*n) && (n.starts_with("model") || list.contains_key("config.json") || native));
    if list.contains_key("model.safetensors") {
        files.push("model.safetensors".into());
        // Upstream DFloat11 leaves norms and other uncompressed weights in
        // model.safetensors and ships the compressed layers separately.
        #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
        if list.contains_key("model_layers_0.safetensors") && list.contains_key("config.json") {
            let cfg: serde_json::Value = serde_json::from_slice(&meta("config.json")?)?;
            if cfg["dfloat11_config"].is_object() {
                files.extend(
                    names
                        .iter()
                        .filter(|n| crate::safetensors::dfloat::sidecar(n))
                        .map(|n| n.to_string()),
                );
            }
        }
    } else if let Some(index) = index {
        let idx: serde_json::Value = serde_json::from_slice(&meta(index)?)?;
        let mut shards: Vec<String> = idx["weight_map"]
            .as_object()
            .context("weight_map")?
            .values()
            .filter_map(|v| v.as_str().map(str::to_string))
            .collect();
        shards.sort();
        shards.dedup();
        files.extend(shards);
    } else if list.keys().any(|n| crate::safetensors::is_shard_name(n)) {
        // Shards without an index (baidu/ERNIE-5.5-Flash-Base).
        let mut shards: Vec<String> = list.keys().filter(|n| crate::safetensors::is_shard_name(n)).cloned().collect();
        shards.sort();
        files.extend(shards);
    } else if list.contains_key("diffusion_pytorch_model.safetensors") {
        // A single diffusers component (a ControlNet repo).
        files.push("diffusion_pytorch_model.safetensors".into());
    } else if list.contains_key("pytorch_model.bin") {
        files.push("pytorch_model.bin".into());
    } else if list.contains_key("pytorch_model.bin.index.json") {
        // Sharded PyTorch checkpoints (e.g. deepseek-ai/Janus-Pro-7B).
        let idx: serde_json::Value = serde_json::from_slice(&meta("pytorch_model.bin.index.json")?)?;
        let mut shards: Vec<String> = idx["weight_map"]
            .as_object()
            .context("weight_map")?
            .values()
            .filter_map(|v| v.as_str().map(str::to_string))
            .collect();
        shards.sort();
        shards.dedup();
        files.extend(shards);
    } else if !gguf_models(list).is_empty() {
        let ggufs: Vec<&str> = gguf_models(list).iter().map(|f| f.as_str()).collect();
        bail!(PickGguf(crate::model_cache::pick_quant_message(repo, &ggufs)));
    } else {
        let (n, s) = (list.len(), if list.len() == 1 { "" } else { "s" });
        bail!(
            "{repo}: no weights found among {} (looked for model.safetensors, safetensors shards or their index, \
             diffusion_pytorch_model.safetensors, pytorch_model.bin or its index, a diffusers model_index.json, GGUF \
             files, and the layouts of the model families that have their own)",
            if is_cached_listing(list) {
                format!("the {n} file{s} of it in the cache")
            } else {
                format!("its {n} file{s}")
            }
        );
    }
    for f in EXTRA_FILES {
        if list.contains_key(*f) && !files.iter().any(|g| g == f) {
            files.push(f.to_string());
        }
    }
    for folder in EXTRA_FOLDERS {
        let pre = format!("{folder}/");
        files.extend(names.iter().filter(|n| n.starts_with(&pre)).map(|n| n.to_string()));
    }
    // CellGemma: its expression decoders, sample controls and knowledge-graph sentences.
    for f in crate::cellgemma::repo_files(&names) {
        if !files.contains(&f) {
            files.push(f);
        }
    }
    // GigaAM: the decodings' SentencePiece models (`tokenizer.model`, v4's `e2e_` / `raw_`).
    for f in crate::gigaam::repo_files(&names) {
        if !files.contains(&f) {
            files.push(f);
        }
    }
    // Clef-2: the joint schema head, and Qwen4's tiktoken vocabulary (no tokenizer.json).
    for f in crate::clef::repo_files(&names) {
        if !files.contains(&f) {
            files.push(f);
        }
    }
    Ok(files)
}

/// A diffusers pipeline repository (`model_index.json`) without the components in `skip` (e.g.
/// `["transformer"]` when its weights come from elsewhere): a local directory is used as is.
pub fn resolve_diffusers(spec: &str, skip: &[&str], cache_dir: Option<&Path>) -> Result<PathBuf> {
    let p = Path::new(spec);
    if p.is_dir() {
        return Ok(p.to_path_buf());
    }
    check_repo_id(spec)?;
    let dir = repo_dir(spec, cache_dir);
    with_listing(spec, &dir, &|list| {
        if !list.contains_key("model_index.json") {
            bail!("{spec}: not a diffusers pipeline (no model_index.json)");
        }
        let files = diffusers_component_files(list, skip, &mut |name| fetch_meta(spec, &dir, list, name), Some(&dir))?;
        fetch_listed(spec, &dir, list, &files)
    })?;
    Ok(dir)
}

/// The files of a diffusers pipeline: `model_index.json` and, for each component it names (but
/// those in `skip` and the safety checker), the component folder's configs, tokenizer files and
/// weights (sharded or not; the full-precision file over an `.fp16` variant and over a
/// `.non_ema` copy, safetensors over `.bin`). Top-level
/// single-file checkpoints (`flux1-dev.safetensors`, `ae.safetensors`, ...) are left out.
fn diffusers_component_files(list: &Listing, skip: &[&str], meta: &mut Meta, dir: Option<&Path>) -> Result<Vec<String>> {
    let index: serde_json::Value = serde_json::from_slice(&meta("model_index.json")?)?;
    // MOSS-Image's text encoder is Qwen/Qwen3.5-9B unchanged: not fetched again when the cache
    // holds that repo (the pipeline reads it from there).
    let mut skip = skip.to_vec();
    if index["_class_name"] == "MOSSImagePipeline"
        && dir.is_some_and(|dir| {
            dir.parent().is_some_and(|root| {
                let q = root.join(crate::moss_image::QWEN35_9B.replace('/', "--"));
                ["model.safetensors.index.json", "model.safetensors"]
                    .iter()
                    .any(|n| q.join(n).exists())
            }) && !dir.join("text_encoder").join("model.safetensors.index.json").exists()
        })
    {
        skip.push("text_encoder");
    }
    let mut files: Vec<String> = Vec::new();
    for (comp, v) in index.as_object().context("model_index.json is not an object")? {
        let named = v.as_array().is_some_and(|a| a.first().is_some_and(|x| !x.is_null()));
        // (The safety checker is a classifier no pipeline here runs.)
        if comp.starts_with('_') || skip.contains(&comp.as_str()) || !named || comp == "safety_checker" {
            continue;
        }
        let pre = format!("{comp}/");
        let mut names: Vec<&String> = list
            .keys()
            .filter(|k| k.starts_with(&pre) && !k[pre.len()..].contains('/'))
            .collect();
        names.sort();
        let has = |n: &str| list.contains_key(&format!("{pre}{n}"));
        let any_st = names.iter().any(|n| n.ends_with(".safetensors"));
        let weights_index = names.iter().find(|n| n.ends_with(".safetensors.index.json")).map(|s| s.to_string());
        for n in names {
            let base = &n[pre.len()..];
            let keep = if base.ends_with(".safetensors") {
                // Shards come from the index below; prefer full precision over `.fp16`, and the
                // EMA weights (the plain name) over a `.non_ema` copy kept for training.
                weights_index.is_none()
                    && [".fp16.safetensors", ".non_ema.safetensors"]
                        .iter()
                        .all(|v| base.strip_suffix(v).is_none_or(|full| !has(&format!("{full}.safetensors"))))
            } else if base.ends_with(".bin") {
                !any_st
            } else {
                [".json", ".txt", ".model", ".tiktoken"].iter().any(|e| base.ends_with(e))
            };
            if keep {
                files.push(n.clone());
            }
        }
        if let Some(idx) = weights_index {
            let v: serde_json::Value = serde_json::from_slice(&meta(&idx)?)?;
            let mut shards: Vec<String> = v["weight_map"]
                .as_object()
                .context("weight_map")?
                .values()
                .filter_map(|x| x.as_str().map(|s| format!("{pre}{s}")))
                .collect();
            shards.sort();
            shards.dedup();
            files.extend(shards);
        }
    }
    Ok(files)
}

fn human_gb(b: u64) -> String {
    if b >= 1_000_000_000 {
        format!("{:.2} GB", b as f64 / 1e9)
    } else {
        format!("{:.1} MB", b as f64 / 1e6)
    }
}

/// When a download whose progress goes to a log (stderr is not a terminal) writes a line: the
/// last one of the file always, and before it one per tenth of the file that takes
/// [`LogPace::EVERY`] seconds or more (a file that is there in less writes its last line only;
/// a slow one a line every [`LogPace::AT_LEAST`] seconds whatever it advanced). So a file
/// writes eleven lines at most, and one more per ten minutes it takes. A download of unknown
/// size writes one per [`LogPace::EVERY`] seconds.
#[derive(Default)]
struct LogPace {
    /// Seconds into the download of the last line (0 before the first).
    last: f64,
    /// The tenth of the file the last line was in.
    tenth: u64,
    /// The file's last line is written (a download that starts over reports its end again).
    ended: bool,
}

impl LogPace {
    const EVERY: f64 = 30.0;
    const AT_LEAST: f64 = 600.0;

    /// Whether the report of `done` bytes of `total`, `secs` seconds into the download, is a
    /// line of the log.
    fn due(&mut self, done: u64, total: Option<u64>, secs: f64) -> bool {
        let since = secs - self.last;
        let due = match total.filter(|&t| t > 0) {
            Some(t) if done >= t => !std::mem::replace(&mut self.ended, true),
            Some(t) => {
                let tenth = (done as u128 * 10 / t as u128) as u64;
                let stepped = tenth != self.tenth && since >= Self::EVERY;
                if stepped {
                    self.tenth = tenth;
                }
                stepped || since >= Self::AT_LEAST
            }
            None => since >= Self::EVERY,
        };
        if due {
            self.last = secs;
        }
        due
    }
}

/// Renders a progress line: `[=====>     ]  42.0%  3.21/7.64 GB  31 MB/s  eta 2m10s`.
fn progress_line(label: &str, done: u64, total: Option<u64>, secs: f64) -> String {
    let rate = done as f64 / secs.max(1e-3);
    let speed = format!("{:5.0} MB/s", rate / 1e6);
    match total {
        Some(t) if t > 0 => {
            let frac = (done as f64 / t as f64).clamp(0.0, 1.0);
            let width = 30usize;
            let filled = (frac * width as f64) as usize;
            let bar: String = (0..width)
                .map(|i| {
                    if i < filled {
                        '='
                    } else if i == filled {
                        '>'
                    } else {
                        ' '
                    }
                })
                .collect();
            let eta = if rate > 0.0 { ((t - done) as f64 / rate) as u64 } else { 0 };
            // The rate is noise for the first second; show no estimate yet.
            let eta_s = if secs < 1.0 {
                "--".to_string()
            } else if eta >= 3600 {
                format!("{}h{:02}m", eta / 3600, (eta % 3600) / 60)
            } else if eta >= 60 {
                format!("{}m{:02}s", eta / 60, eta % 60)
            } else {
                format!("{eta}s")
            };
            format!(
                "  {label} [{bar}] {:5.1}%  {}/{}  {speed}  eta {eta_s}",
                frac * 100.0,
                human_gb(done),
                human_gb(t)
            )
        }
        _ => format!("  {label} {}  {speed}", human_gb(done)),
    }
}

/// Fetches file `name` of `repo` into the cache folder `dir`, unless it is there already.
///
/// A file under its final name with the listed size (any size when the listing gives none) is
/// taken as whole: nothing but a finished download or an atomic write puts one there. One that
/// has no record of its content is looked at first ([`integrity::accept`]: a file of zeros is an
/// error). Otherwise this takes the file's lock ([`lock::hold`]), so that one process and one
/// thread at a time download it: whoever comes second waits, says so once, and finds the file
/// whole when the first is done (or carries on from the first one's `.rsurlpart` if that one
/// failed or was killed). The download itself is rsurl's: a single stream into
/// `<name>.rsurlpart`, resumed from the state kept at the end of that file, checked against the
/// size and, when a hub lists one, the sum of the content ([`integrity::check_of`]), and only then
/// renamed to the final name; a file that was checked is written down as verified
/// ([`integrity::record`]).
///
/// A file whose listed SHA-256 is that of another file of the folder, verified and unchanged
/// ([`integrity::same_content`]), is not downloaded: it becomes a hard link to that file.
fn fetch_file(repo: &str, dir: &Path, name: &str, expected: Option<u64>, src: &Source, index: usize, count: usize) -> Result<()> {
    use std::io::IsTerminal;
    // The name comes from the hub's listing (or a file of the repository): a file under the
    // cache folder, never a path out of it.
    if !Path::new(name).components().all(|c| matches!(c, std::path::Component::Normal(_))) {
        bail!("{repo}: refusing the file name {name:?} (not a path inside the repository)");
    }
    let path = dir.join(name);
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).with_context(|| format!("create {}", parent.display()))?;
    }
    let progress = |done: u64, total: Option<u64>| {
        report(&Progress {
            repo,
            file: name,
            index,
            count,
            done,
            total,
        })
    };
    let whole = || {
        std::fs::metadata(&path)
            .ok()
            .map(|md| md.len())
            .filter(|&n| n > 0 && expected.is_none_or(|s| s == n))
    };
    let there = |n: u64| -> Result<()> {
        integrity::accept(repo, dir, name)?;
        progress(n, Some(n));
        Ok(())
    };
    if let Some(n) = whole() {
        return there(n);
    }
    match src {
        Source::Cached => bail!("{repo}/{name}: not whole in the cache"),
        Source::Url(..) => refuse_cache_only(&format!("{repo}/{name}"))?,
        Source::Inline(_) => {}
    }
    let _held = lock::hold(dir, name, &mut |first| {
        if first {
            eprintln!("[waiting for another download of {repo}/{name}]");
        }
        // (Lets a progress hook cancel the wait.)
        progress(0, expected);
    })?;
    // Whoever held the lock may have fetched it.
    if let Some(n) = whole() {
        return there(n);
    }
    let cfg = net::cfg();
    if matches!(src, Source::Url(..)) {
        // A part file that grows while this holds the lock: a program without the lock.
        integrity::settle(&part_file(&path), cfg.settle, &mut |first| {
            if first {
                eprintln!(
                    "[waiting for another program that downloads {repo}/{name} without the lock (an older oxinfer?): its part file is being written]"
                );
            }
            progress(0, expected);
        });
        if let Some(n) = whole() {
            return there(n);
        }
    }
    let (sum, at_hub) = integrity::check_of(&cfg, repo, name, expected, src);
    // The file is replaced: what was known of the old one is not known of the new.
    integrity::forget(dir, name);
    // The same content under another name of the repository, verified when it was fetched: the
    // file becomes a link to it and nothing is downloaded. (AtomicChat's DeepSeek V4.1 GSQ-RCO
    // builds: every build with an IQ4_NL engram table lists the same 110.6 GB part, and a
    // build and its compact-table twin the same four parts of experts.) A file system that
    // refuses the link leaves the download.
    if let (Some(s), Some(size), Source::Url(..)) = (sum, expected, src)
        && let Some(other) = reusable_file(repo, dir, name, &s, size)
    {
        let _ = std::fs::remove_file(&path);
        if std::fs::hard_link(&other, &path).is_ok() {
            let _ = std::fs::remove_file(part_file(&path));
            let _ = integrity::record(dir, name, &s);
            eprintln!(
                "[{repo}/{name}: the content of {} ({}, the same {}), linked to it]",
                other.display(),
                human_gb(size),
                s.kind()
            );
            progress(size, Some(size));
            return Ok(());
        }
    }
    let url = match src {
        Source::Inline(b) => match sum {
            Some(s) if integrity::sum_of_bytes(b, &s) != s => {
                eprintln!(
                    "note: {repo}/{name} as the mirror sends it does not have the {} that {} lists; fetching it there",
                    s.kind(),
                    cfg.hf
                );
                at_hub.as_deref().with_context(|| format!("{repo}/{name}: no URL on {}", cfg.hf))?
            }
            _ => {
                lock::write_atomic(dir, name, b)?;
                if let Some(s) = sum {
                    let _ = integrity::record(dir, name, &s);
                }
                progress(b.len() as u64, Some(b.len() as u64));
                return Ok(());
            }
        },
        Source::Cached => bail!("{repo}/{name}: not whole in the cache"),
        Source::Url(u, _) => u.as_str(),
    };
    progress(0, expected);
    let t0 = Instant::now();
    let label = format!("[{index}/{count}] {name}");
    let tty = std::io::stderr().is_terminal();
    let options = |sha256: Option<[u8; 32]>| {
        let (prepo, pname, plabel) = (repo.to_string(), name.to_string(), label.clone());
        let t0 = Instant::now();
        let mut last = Instant::now();
        let mut pace = LogPace::default();
        let mut checking = false;
        DownloadOptions {
            progress: Some(Box::new(move |done: u64, total: Option<u64>| {
                report(&Progress {
                    repo: &prepo,
                    file: &pname,
                    index,
                    count,
                    done,
                    total,
                });
                let secs = t0.elapsed().as_secs_f64();
                if tty {
                    if last.elapsed().as_millis() >= 200 {
                        last = Instant::now();
                        eprint!("\r\x1b[K{}", progress_line(&plabel, done, total, secs));
                    }
                } else if pace.due(done, total, secs) {
                    eprintln!("{}", progress_line(&plabel, done, total, secs));
                }
                // The last bytes are in: what follows, silently, is the reading back of a large
                // file for its SHA-256.
                if sha256.is_some() && total == Some(done) && done >= VERIFY_NOTE && !checking {
                    checking = true;
                    if tty {
                        eprint!("\r\x1b[K");
                    }
                    eprintln!("  {plabel}: checking the sha256 of {}", human_gb(done));
                }
            })),
            // A connection that says nothing for `stall` is dropped (the request's read timeout)
            // and the download resumes on a new one from the bytes it has, a few times over: the
            // count starts again whenever an attempt adds bytes, so only a download that cannot
            // advance at all gives up.
            max_retries: cfg.retries,
            initial_backoff: cfg.backoff,
            max_backoff: cfg.backoff * 16,
            // Checked on the part file, before it gets its final name; a file that does not
            // match is removed.
            expected_sha256: sha256,
            ..Default::default()
        }
    };
    eprintln!(
        "[fetching {repo}/{name}{}]",
        expected.map(|s| format!(" ({})", human_gb(s))).unwrap_or_default()
    );
    // One download from `url`, checked: an error that is `not_the_content` when what came does
    // not have the sum, and nothing of it is then kept.
    let download = |url: &str| -> Result<rsurl::DownloadOutcome> {
        // (The token of a hub goes to that hub alone; a redirect to another host gets none.)
        let request = civitai::authorize(net::request(&cfg, url, cfg.is_hf(url))?, url);
        match sum {
            // rsurl checks a SHA-256 itself; any other sum is checked here, on a download made
            // beside the lock file (the one place of this folder that is not the repository's)
            // and given its final name after.
            Some(s @ (Sum::GitSha1(_) | Sum::Md5(_))) => {
                let stage = lock::stage(dir, name);
                let out = request.download_resumable(&stage, options(None))?;
                let got = integrity::sum_of_file(&stage, &s, &mut |_, _| {}).with_context(|| format!("read {}", stage.display()))?;
                if got != s {
                    let _ = std::fs::remove_file(&stage);
                    return Err(anyhow::Error::new(OtherContent));
                }
                std::fs::rename(&stage, &path).with_context(|| format!("write {}", path.display()))?;
                // (What an interrupted download left under the final name's part file.)
                let _ = std::fs::remove_file(part_file(&path));
                Ok(out)
            }
            Some(Sum::Sha256(h)) => Ok(request.download_resumable(&path, options(Some(h)))?),
            None => Ok(request.download_resumable(&path, options(None))?),
        }
    };
    let mut from = url;
    let mut out = download(from);
    if out.as_ref().is_err_and(not_the_content) {
        // What was on disk is gone: a part file from an earlier run that held something else
        // (two downloads at once before they were locked, a damaged disk) is the usual cause,
        // and a download from the first byte the cure. A file of the mirror may also be another
        // revision than the one huggingface.co lists: it is fetched there. A second mismatch is
        // the hub's.
        if tty {
            eprint!("\r\x1b[K");
        }
        let what = sum.map_or("sum", |s| s.kind());
        match &at_hub {
            Some(hub) if hub.as_str() != from => {
                eprintln!(
                    "note: {repo}/{name} did not have the {what} that {} lists; removed, fetching it there",
                    cfg.hf
                );
                from = hub.as_str();
            }
            _ => eprintln!("note: {repo}/{name} did not have the {what} the hub lists; removed, fetching it again from the start"),
        }
        out = download(from);
    }
    let out = out.map_err(|e| match e.downcast_ref::<rsurl::Error>() {
        Some(rsurl::Error::Status {
            code: code @ (401 | 403), ..
        }) if civitai::denied("", from, *code).is_some() => {
            anyhow!(
                "download {}",
                civitai::denied(&format!("{repo}/{name}"), from, *code).unwrap_or_default()
            )
        }
        // The hub lists a gated repository to anyone and refuses its files.
        Some(rsurl::Error::Status {
            code: code @ (401 | 403), ..
        }) if cfg.is_hf(from) => {
            anyhow!("download {}", token::denied(&format!("{repo}/{name}"), *code))
        }
        _ if not_the_content(&e) => anyhow!(
            "download {repo}/{name}: twice the content did not have the {} the hub lists for it ({}); nothing was kept",
            sum.map_or("sum", |s| s.kind()),
            sum.map(|s| s.hex()).unwrap_or_default()
        ),
        _ => anyhow!("download {repo}/{name}: {e:#}"),
    })?;
    let secs = t0.elapsed().as_secs_f64().max(1e-3);
    if tty {
        eprint!("\r\x1b[K");
    }
    eprintln!(
        "  {label}: done, {} in {:.0}s ({:.0} MB/s){}{}",
        human_gb(out.bytes_written + out.resumed_from),
        secs,
        out.bytes_written as f64 / secs / 1e6,
        if out.resumed_from > 0 {
            format!(", resumed from {}", human_gb(out.resumed_from))
        } else {
            String::new()
        },
        sum.map(|s| format!(", {} checked", s.kind())).unwrap_or_default()
    );
    if let (Some(exp), Ok(md)) = (expected, std::fs::metadata(&path))
        && md.len() != exp
    {
        bail!("{}: size {} after download, expected {exp}", path.display(), md.len());
    }
    if let Some(s) = sum {
        // (A cache that cannot be written to any more keeps the file and has no record.)
        let _ = integrity::record(dir, name, &s);
    }
    Ok(())
}

/// The file a download of `path` is written to until it is whole (rsurl's name for it).
fn part_file(path: &Path) -> PathBuf {
    let mut p = path.as_os_str().to_os_string();
    p.push(".rsurlpart");
    PathBuf::from(p)
}

/// From this size on, the check of a download's SHA-256 is announced (it reads the file back:
/// seconds per gigabyte).
const VERIFY_NOTE: u64 = 256 << 20;

/// The error of a download whose content did not have the sum it was checked against here (a
/// git blob id; see [`not_the_content`]).
#[derive(Debug)]
struct OtherContent;

impl std::fmt::Display for OtherContent {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("the downloaded file does not have the listed sum")
    }
}

impl std::error::Error for OtherContent {}

/// Whether a download failed because the finished file did not have the expected sum (nothing
/// of it is then left).
///
/// rsurl (0.1.20 to 0.1.23, the latest) has no error of its own for a SHA-256 that does not
/// match: it is `Error::BadResponse` with this text, which is all there is to tell it by. The
/// test `a_download_with_other_content_is_not_kept` fails when an update of rsurl changes the
/// text (the second fetch it counts is not made); a variant of its own in rsurl would replace
/// the comparison.
fn not_the_content(e: &anyhow::Error) -> bool {
    e.is::<OtherContent>()
        || matches!(e.downcast_ref::<rsurl::Error>(), Some(rsurl::Error::BadResponse(m)) if m.contains("SHA-256 verification"))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The lines a download of `total` bytes at `rate` bytes a second logs, reported every
    /// `tick` seconds and at its end: (the count, whether the last report was one).
    fn log_lines(total: u64, rate: f64, tick: f64) -> (usize, bool) {
        let (mut pace, mut lines, mut secs) = (LogPace::default(), 0, 0.0);
        loop {
            secs += tick;
            let done = ((rate * secs) as u64).min(total);
            let due = pace.due(done, Some(total), secs);
            lines += due as usize;
            if done == total {
                // (A download that starts over reports its end again: no second last line.)
                assert!(!pace.due(done, Some(total), secs + 1.0));
                return (lines, due);
            }
        }
    }

    #[test]
    fn a_logged_download_writes_few_lines() {
        // 5.8 MB at 6 MB/s, reported every 16 kB: the last line only (twenty lines before).
        assert_eq!(log_lines(5_800_000, 6e6, 16384.0 / 6e6), (1, true));
        // Anything under 30 s: the same.
        assert_eq!(log_lines(170_000_000, 6e6, 0.01), (1, true));
        // 970 MB at 6 MB/s (162 s): a line per 30 s as tenths go by, and the last.
        assert_eq!(log_lines(970_000_000, 6e6, 0.05), (6, true));
        // 49.1 GB at 6 MB/s (2 h 16 min, 13.6 min a tenth): a line per tenth, one ten minutes
        // after each, and the last.
        assert_eq!(log_lines(49_100_000_000, 6e6, 0.5), (20, true));
        // Whatever the speed and the size: eleven lines and one per ten minutes at most.
        for (total, rate) in [
            (1u64, 1.0),
            (1000, 1e9),
            (233_000_000_000, 5.5e6),
            (233_000_000_000, 8.5e9),
            (7_980_000_000, 1e5),
        ] {
            let secs = total as f64 / rate;
            let (n, last) = log_lines(total, rate, (secs / 20_000.0).max(1e-6));
            assert!(last && n <= 11 + (secs / LogPace::AT_LEAST) as usize, "{total} at {rate}: {n}");
            assert!(n > (secs / LogPace::AT_LEAST / 2.0) as usize, "{total} at {rate}: {n}");
        }
        // A size nobody gave: a line per 30 s.
        let mut pace = LogPace::default();
        let n = (1..=1000).filter(|&i| pace.due(i * 1000, None, i as f64 * 0.1)).count();
        assert_eq!(n, 3);
    }

    #[test]
    fn ajax_plans_include_the_adapter_and_skip_tool_routers() -> Result<()> {
        let root = crate::testdir::TestDir::new("ajax-plans");
        let dir = root.path();
        let repo = "pewdsiepie/Ajax-9B-GGUF";
        let mut list = listing_of(&[
            "ajax-base-Q4_K_M.gguf",
            "ajax-base-Q8_0.gguf",
            "ajax-adapter-f32.gguf",
            "mmproj-ajax-f16.gguf",
        ]);
        let rows = list_ggufs(repo, dir, &list);
        assert_eq!(rows.len(), 2);
        assert!(rows.iter().all(|g| g.parts == 2 && g.bytes == Some(2)));
        let mut no_read = |n: &str| bail!("unexpected file read {n}");
        for q in ["Q4_K_M", "Q8_0"] {
            let names = spec_files(repo, Some(q), dir, &list, crate::dspark::Fetch::None, &mut no_read)?;
            assert_eq!(
                names,
                [
                    format!("ajax-base-{q}.gguf"),
                    "ajax-adapter-f32.gguf".into(),
                    "mmproj-ajax-f16.gguf".into()
                ]
            );
        }
        assert!(gguf_parts(repo, "F32", &list, None).is_err());
        list.remove("ajax-adapter-f32.gguf");
        assert!(gguf_parts(repo, "Q4_K_M", &list, None).is_err());
        for r in [crate::ajax::BASE, crate::ajax::MLX4, crate::ajax::MLX8, crate::ajax::GPTQ] {
            let mut names = vec![
                "config.json",
                "tokenizer.json",
                "serve_ajax.py",
                "router/ajax-router/adapter_model.safetensors",
            ];
            names.extend(crate::ajax::tensors(r).unwrap());
            let mut list = listing_of(&names);
            let files = repo_files(r, &list, &mut no_read, None)?;
            assert!(files.iter().any(|n| n.starts_with("ajax-adapter/") && n.ends_with(".safetensors")));
            assert!(!files.iter().any(|n| n.starts_with("router/") || n.ends_with(".py")));
            list.remove("ajax-adapter/adapter_config.json");
            assert!(repo_files(r, &list, &mut no_read, None).is_err());
        }
        Ok(())
    }

    fn listing_of(names: &[&str]) -> Listing {
        names
            .iter()
            .map(|n| (n.to_string(), (Some(1), Source::Inline(Vec::new()))))
            .collect()
    }

    /// The files a fetch takes from a listing of `names` (no small file is read).
    fn files_of(names: &[&str]) -> Result<Vec<String>> {
        repo_files("org/name", &listing_of(names), &mut |n| bail!("{n}: not to be read"), None)
    }

    #[test]
    fn dfloat11_downloads_compressed_groups_beside_native_weights() -> Result<()> {
        let listing = listing_of(&[
            "config.json",
            "model.safetensors",
            "model_layers_0.safetensors",
            "model_layers_11.safetensors",
            "model_embed_tokens.safetensors",
            "lm_head.safetensors",
            "model_layers_bad.safetensors",
            "nested/model_layers_0.safetensors",
            "draft.safetensors",
        ]);
        for df11 in [false, true] {
            let got = repo_files(
                "org/name",
                &listing,
                &mut |name| {
                    assert_eq!(name, "config.json");
                    Ok(if df11 {
                        br#"{"dfloat11_config":{}}"#.to_vec()
                    } else {
                        b"{}".to_vec()
                    })
                },
                None,
            )?;
            let mut expected = vec!["config.json", "model.safetensors"];
            if df11 {
                expected.extend([
                    "lm_head.safetensors",
                    "model_embed_tokens.safetensors",
                    "model_layers_0.safetensors",
                    "model_layers_11.safetensors",
                ]);
            }
            assert_eq!(got, expected);
        }
        Ok(())
    }

    #[test]
    fn ora_glimmer_uses_only_the_root_export() -> Result<()> {
        let first = "model-00001-of-00002.safetensors";
        let second = "model-00002-of-00002.safetensors";
        let index = "model.safetensors.index.json";
        let listing = listing_of(&[
            "config.json",
            "tokenizer.json",
            first,
            second,
            index,
            "exllamav3/config.json",
            "exllamav3/model.safetensors",
        ]);
        let got = repo_files(
            crate::glimmer::ora::REPO,
            &listing,
            &mut |f| {
                assert_eq!(f, index);
                Ok(serde_json::to_vec(&serde_json::json!({"weight_map":{"a":first,"b":second}}))?)
            },
            None,
        )?;
        // The metadata callback has already read the index.
        for file in ["config.json", "tokenizer.json", first, second] {
            assert!(got.iter().any(|name| name == file), "{got:?}");
        }
        assert!(!got.iter().any(|name| name.starts_with("exllamav3/")));
        Ok(())
    }

    #[test]
    fn hunyuan_world_auxiliary_checkpoints() -> Result<()> {
        use crate::hunyuan_world::{moge, segment};
        let plan = |id, files: &[&str]| repo_files(id, &listing_of(files), &mut |n| bail!("{n}: not to be read"), None);
        let clip = ["config.json", "vocab.json", "merges.txt", "model.safetensors", "pytorch_model.bin"];
        assert_eq!(plan(segment::REPO, &clip)?, clip[..4]);
        assert!(plan(segment::REPO, &clip[2..]).is_err());
        assert_eq!(plan(moge::REPO, &["model.pt", "README.md"])?, ["model.pt"]);
        Ok(())
    }

    #[test]
    fn voice_isolator_layout() {
        // inworld/voice-isolator: two checkpoints at the top level, no config.json.
        let repo = [
            ".gitattributes",
            "LICENSE",
            "NOTICE",
            "README.md",
            "denoiser.safetensors",
            "denoiser_realtime.safetensors",
            "docs/assets/architecture-dark.svg",
        ];
        assert_eq!(files_of(&repo).unwrap(), ["denoiser.safetensors", "denoiser_realtime.safetensors"]);
        // What the cache holds after a load of one mode.
        assert_eq!(
            files_of(&["denoiser_realtime.safetensors"]).unwrap(),
            ["denoiser_realtime.safetensors"]
        );
        // A transformers checkpoint that happens to hold a file of that name is not one.
        assert_eq!(
            files_of(&["config.json", "denoiser.safetensors", "model.safetensors"]).unwrap(),
            ["config.json", "model.safetensors"]
        );
        // The loader's file of each mode is one of those.
        for mode in [crate::voice_isolator::Mode::Offline, crate::voice_isolator::Mode::Streaming] {
            assert!(files_of(&repo).unwrap().iter().any(|f| f == mode.file()));
        }
        assert!(files_of(&["README.md", "weights.safetensors"]).is_err());
    }

    #[test]
    fn ocria_layout() {
        // llamaindex/OCRia-nano-1: ONNX files, a config.json that names no weights.
        let repo = [
            "README.md",
            "assets/ocr_routing.png",
            "config.json",
            "det.meta.json",
            "det.onnx",
            "rec_cjk.charset.json",
            "rec_cjk.onnx",
            "rec_latin.charset.json",
            "rec_latin.onnx",
            "rec_rtl.charset.json",
            "rec_rtl.meta.json",
            "rec_rtl.onnx",
            "rec_world.charset.json",
            "rec_world.onnx",
            "router.onnx",
            "tablenet.bin",
            "tablenet.onnx",
        ];
        let got = files_of(&repo).unwrap();
        // What the loader asks for with its default options, as far as the repository has it.
        let o = crate::ocria::OcrOptions::default();
        let want: Vec<String> = crate::ocria::files_for(&o.scripts, o.layoutnet)
            .into_iter()
            .filter(|f| repo.contains(&f.as_str()))
            .collect();
        assert_eq!(got, want);
        for f in [
            "det.onnx",
            "router.onnx",
            "config.json",
            "rec_latin.onnx",
            "rec_rtl.meta.json",
            "rec_world.charset.json",
        ] {
            assert!(got.iter().any(|g| g == f), "{f}");
        }
        assert!(!got.iter().any(|g| g.starts_with("tablenet") || g.starts_with("assets/")));
        // Without the detector it is not an OCRia repository.
        assert!(files_of(&["config.json", "router.onnx"]).is_err());
    }

    #[test]
    fn zonos_small_takes_one_backbone_and_three_shared_files() -> Result<()> {
        let repo = crate::zonos::small::REPO;
        let [(q4, a), (q8, b)] = zonos_small::BACKBONES;
        let [codec, wave, reference] = zonos_small::COMPANIONS;
        let mut list = listing_of(&[
            a,
            b,
            codec,
            wave,
            reference,
            "config.json",
            "model.safetensors.index.json",
            "zonos3/lm_experts_bf16.safetensors",
        ]);
        let dir = crate::testdir::path("zonos-small-variants");
        assert_eq!(
            repo_files(repo, &list, &mut |_| bail!("no metadata needed"), None)?,
            [a, codec, wave, reference]
        );
        for (q, name) in [(q4, a), (q8, b)] {
            assert_eq!(gguf_parts(repo, q, &list, None)?.1, [name, codec, wave, reference]);
        }
        let variants = list_ggufs(repo, &dir, &list);
        assert_eq!(variants.len(), 2);
        assert!(variants.iter().all(|v| v.parts == 4 && v.bytes == Some(4)));
        assert!(gguf_parts(repo, "encoder", &list, None).is_err());
        list.remove(reference);
        assert!(gguf_parts(repo, q4, &list, None).is_err());
        assert!(list_ggufs(repo, &dir, &list).is_empty());
        Ok(())
    }

    #[test]
    fn zonos_small_plans_the_same_bundle_for_backbone_and_quant() -> Result<()> {
        let root = crate::testdir::TestDir::new("zonos-small-hf-plan");
        let repo = crate::zonos::small::REPO;
        let dir = repo_dir(repo, Some(&root));
        std::fs::create_dir_all(dir.join("gguf"))?;
        for file in zonos_small::BACKBONES
            .map(|(_, name)| name)
            .into_iter()
            .chain(zonos_small::COMPANIONS)
        {
            std::fs::write(dir.join(file), [1; 8])?;
        }
        cache_only(|| {
            for (q, name) in zonos_small::BACKBONES {
                for spec in [format!("{repo}:{q}"), format!("{repo}/{name}")] {
                    let p = plan(&spec, Some(&root))?;
                    assert_eq!(p.files.len(), 4);
                    assert_eq!(p.files[0].name, name);
                    assert_eq!(p.total(), 32);
                    assert_eq!(p.missing(), 0);
                    assert_eq!(resolve(&spec, Some(&root))?, dir.join(name));
                }
            }
            assert_eq!(plan(repo, Some(&root))?.files[0].name, zonos_small::BACKBONES[0].1);
            std::fs::remove_file(dir.join(zonos_small::COMPANIONS[1]))?;
            assert!(plan(&format!("{repo}/{}", zonos_small::BACKBONES[0].1), Some(&root)).is_err());
            Ok(())
        })
    }

    #[test]
    fn zonos_layout() {
        // Zyphra/ZONOS3-Mini: GGUF parts under gguf/, none of them a model of its own.
        let repo = [
            "README.md",
            "autoencoder/generator.pt",
            "autoencoder/teacher/config.json",
            "autoencoder/teacher/model.safetensors",
            "gguf/backbone-ptq-edit.gguf",
            "gguf/backbone-ptq.gguf",
            "gguf/edit/accents.gguf",
            "gguf/spk-encoder.gguf",
            "gguf/ssl-teacher.gguf",
            "gguf/steer.gguf",
            "gguf/voices/English/Cillian_en-Irish_M_1.codes.npy",
            "gguf/voices/English/Cillian_en-Irish_M_1.embedding.npy",
            "gguf/voices/English/Cillian_en-Irish_M_1.wav",
            "gguf/zac-encoder.gguf",
            "gguf/zac-keep2.gguf",
            "gguf/zac.gguf",
            "web/companions/steer.gguf",
        ];
        assert_eq!(
            files_of(&repo).unwrap(),
            [
                "gguf/backbone-ptq.gguf",
                "gguf/spk-encoder.gguf",
                "gguf/zac-keep2.gguf",
                "gguf/voices/English/Cillian_en-Irish_M_1.embedding.npy",
                "gguf/voices/English/Cillian_en-Irish_M_1.codes.npy",
            ]
        );
        // Every file of the layout is one the loader asks for.
        let load = crate::zonos::files_for("zac-keep2.gguf");
        assert!(files_of(&repo).unwrap().iter().all(|f| load.contains(f)));
        // Another repository of GGUF files still asks for a quant, and says which it has.
        let e = files_of(&["README.md", "model-Q4_0.gguf", "model-Q8_0.gguf", "mmproj-model-F16.gguf"]).unwrap_err();
        assert_eq!(
            format!("{e:#}"),
            "org/name holds GGUF files; pick one as org/name:QUANT, for example org/name:Q4_0 (its quants: Q4_0, Q8_0)"
        );
        // A repository without weights says what was looked for.
        let e = format!("{:#}", files_of(&["README.md", "weights.npz"]).unwrap_err());
        assert!(
            e.starts_with("org/name: no weights found among its 2 files (looked for model.safetensors"),
            "{e}"
        );
        assert!(e.contains("model.safetensors") && e.contains("GGUF"), "{e}");
    }

    #[test]
    fn ltx_layout() {
        use crate::ltx::files as f;
        // comfyicu/LTX-2.5 (the release's layout): every variant of every part.
        let repo = [
            "README.md",
            f::DEV_BF16,
            f::DEV_INT8,
            f::DISTILLED_BF16,
            f::DISTILLED_INT8,
            f::DISTILLED_NVFP4,
            f::SPATIAL_UPSAMPLER,
            f::TEMPORAL_UPSAMPLER,
            f::DISTILLED_LORA,
            f::DURATION_HEAD,
            f::TEXT_BF16,
            f::TEXT_INT8,
            f::AUDIO_VAE,
            f::VIDEO_VAE_DIFF,
            f::VIDEO_VAE,
        ];
        let got = files_of(&repo).unwrap();
        // What the loader fetches with its default options.
        assert_eq!(got, crate::ltx::files_for(&crate::ltx::FetchOptions::default()));
        assert_eq!(
            got,
            [
                f::DISTILLED_INT8,
                f::TEXT_INT8,
                f::VIDEO_VAE,
                f::AUDIO_VAE,
                f::SPATIAL_UPSAMPLER,
                f::DURATION_HEAD
            ]
        );
        // The release is gated: fetched from its mirror, into the mirror's folder.
        assert_eq!(crate::ltx::fetch_repo("Lightricks/LTX-2.5"), f::MIRROR);
        assert_eq!(crate::ltx::fetch_repo("org/name"), "org/name");
        assert_eq!(
            crate::model_cache::folder_name("Lightricks/LTX-2.5").unwrap(),
            crate::model_cache::folder_name(f::MIRROR).unwrap()
        );
    }

    #[test]
    fn ltx23_layout() {
        use crate::ltx::v23::files as f;
        // Lightricks/LTX-2.3: the default checkpoint (distilled 1.1) and the x2 upsampler.
        let repo = [
            ".gitattributes",
            "README.md",
            f::DEV,
            f::DISTILLED_11,
            f::DISTILLED_LORA_11,
            f::DISTILLED_LORA_10,
            f::DISTILLED_10,
            f::SPATIAL_X1_5,
            f::SPATIAL_X2,
            f::TEMPORAL_X2,
            "ltx2.3-open.png",
        ];
        assert_eq!(files_of(&repo).unwrap(), [f::DISTILLED_11, f::SPATIAL_X2]);
        // Its FP8 and NVFP4 repositories: their checkpoint.
        assert_eq!(files_of(&["README.md", f::DEV_FP8, f::DISTILLED_FP8]).unwrap(), [f::DISTILLED_FP8]);
        assert_eq!(files_of(&["README.md", f::DEV_NVFP4]).unwrap(), [f::DEV_NVFP4]);
        // Public: fetched from the release itself.
        assert_eq!(crate::ltx::fetch_repo(crate::ltx::v23::REPO), crate::ltx::v23::REPO);
        assert!(crate::ltx::is_repo(crate::ltx::v23::REPO) && crate::ltx::is_repo(crate::ltx::v23::FP8_REPO));
    }

    /// mistralai/NemoChonk-Nano-95B-A7B-Preview: Mistral's own files only, the shards its index
    /// names.
    #[test]
    fn mistral5_native_layout() {
        let names = [
            "LICENSE",
            "README.md",
            "consolidated-00001-of-00002.safetensors",
            "consolidated-00002-of-00002.safetensors",
            "consolidated.safetensors.index.json",
            "params.json",
            "tekken.json",
        ];
        let index = br#"{"weight_map": {"a": "consolidated-00001-of-00002.safetensors", "b": "consolidated-00002-of-00002.safetensors"}}"#;
        let got = repo_files(
            "org/name",
            &listing_of(&names),
            &mut |n| match n {
                "consolidated.safetensors.index.json" => Ok(index.to_vec()),
                _ => bail!("{n}: not to be read"),
            },
            None,
        )
        .unwrap();
        assert_eq!(
            got,
            [
                "params.json",
                "tekken.json",
                "consolidated-00001-of-00002.safetensors",
                "consolidated-00002-of-00002.safetensors"
            ]
        );
    }

    /// Qwen/Qwen4-35B-A3B: no tokenizer.json at the top (tiktoken and Python code), the
    /// conventional tokenizer and template in `tokenizer-compat/`, fetched; not its vocab files.
    #[test]
    fn qwen4_compat_tokenizer() {
        let got = files_of(&[
            "config.json",
            "encoding_qwen4.py",
            "model.safetensors",
            "tiktoken.model",
            "tokenizer-compat/chat_template.jinja",
            "tokenizer-compat/merges.txt",
            "tokenizer-compat/tokenizer.json",
            "tokenizer-compat/tokenizer_config.json",
            "tokenizer-compat/vocab.json",
            "tokenizer_config.json",
        ])
        .unwrap();
        assert_eq!(
            got,
            [
                "config.json",
                "tokenizer_config.json",
                "tokenizer-compat/tokenizer.json",
                "tokenizer-compat/tokenizer_config.json",
                "tokenizer-compat/chat_template.jinja",
                "model.safetensors"
            ]
        );
        // With a tokenizer.json at the top, the folder is left.
        let got = files_of(&[
            "config.json",
            "model.safetensors",
            "tokenizer-compat/tokenizer.json",
            "tokenizer.json",
        ])
        .unwrap();
        assert_eq!(got, ["config.json", "tokenizer.json", "model.safetensors"]);
    }

    /// LookAtMyQuant packs (shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-3.5-10.6GB): every file
    /// but the card, the cold experts and the n-gram table included.
    #[test]
    fn lamq_pack() {
        let got = files_of(&[
            ".gitattributes",
            "README.md",
            "config.json",
            "embed_meta.json",
            "embed_packed.safetensors",
            "layer_00_cold.bin",
            "layer_00_meta.json",
            "layer_00_packed.safetensors",
            "luts.safetensors",
            "manifest.json",
            "ple_ngram.bin",
            "steering.safetensors",
            "tokenizer.json",
        ])
        .unwrap();
        assert_eq!(
            got,
            [
                "config.json",
                "embed_meta.json",
                "embed_packed.safetensors",
                "layer_00_cold.bin",
                "layer_00_meta.json",
                "layer_00_packed.safetensors",
                "luts.safetensors",
                "manifest.json",
                "ple_ngram.bin",
                "steering.safetensors",
                "tokenizer.json"
            ]
        );
    }

    #[test]
    fn family_extras() {
        // fishaudio/drama-3, Edge0/Audio8-TTS-Realistic-Air: the codec beside the checkpoint.
        let got = files_of(&["README.md", "codec.pth", "config.json", "model.safetensors", "tokenizer.json"]).unwrap();
        assert_eq!(got, ["config.json", "tokenizer.json", "model.safetensors", "codec.pth"]);
        // LiquidAI/LFM3-Omni-2B: the codec's folder.
        let got = files_of(&[
            "audio_tokenizer/config.json",
            "audio_tokenizer/model.safetensors",
            "config.json",
            "model.safetensors",
            "modeling_lfm3.py",
        ])
        .unwrap();
        assert_eq!(
            got,
            [
                "config.json",
                "model.safetensors",
                "audio_tokenizer/config.json",
                "audio_tokenizer/model.safetensors"
            ]
        );
        // nvidia/Nemotron-Labs-Image-30B-A3B: the image tokenizer's folder.
        let got = files_of(&[
            "Nemotron-Labs-Image-Tokenizer/config.json",
            "Nemotron-Labs-Image-Tokenizer/model.safetensors",
            "config.json",
            "model.safetensors",
        ])
        .unwrap();
        assert!(
            got.iter().any(|f| f == "Nemotron-Labs-Image-Tokenizer/model.safetensors"),
            "{got:?}"
        );
        // A repository without them takes nothing more.
        assert_eq!(
            files_of(&["config.json", "model.safetensors"]).unwrap(),
            ["config.json", "model.safetensors"]
        );
    }

    #[test]
    fn longcat_avatar_layout() {
        // meituan-longcat/LongCat-Video-Avatar-1.6: a model_index.json that names no component.
        let repo = [
            "base_model/config.json",
            "base_model/diffusion_pytorch_model-00001-of-00006.safetensors",
            "base_model/diffusion_pytorch_model.safetensors.index.json",
            "base_model_int8/config.json",
            "base_model_int8/quantization_config.json",
            "base_model_int8/quantized_model-00001-of-00002.safetensors",
            "base_model_int8/quantized_model-00002-of-00002.safetensors",
            "base_model_int8/quantized_model.safetensors.index.json",
            "config.json",
            "loraA/lora.safetensors",
            "loraB/lora.safetensors",
            "model_index.json",
            "scheduler/scheduler_config.json",
            "vocal_separator/Kim_Vocal_2.onnx",
            "whisper-large-v3/config.json",
            "whisper-large-v3/flax_model.msgpack",
            "whisper-large-v3/model.safetensors",
            "whisper-large-v3/preprocessor_config.json",
            "whisper-large-v3/pytorch_model.bin",
        ];
        assert_eq!(
            files_of(&repo).unwrap(),
            [
                "config.json",
                "model_index.json",
                "scheduler/scheduler_config.json",
                "loraA/lora.safetensors",
                "loraB/lora.safetensors",
                "whisper-large-v3/config.json",
                "whisper-large-v3/preprocessor_config.json",
                "whisper-large-v3/model.safetensors",
                "base_model_int8/config.json",
                "base_model_int8/quantized_model-00001-of-00002.safetensors",
                "base_model_int8/quantized_model-00002-of-00002.safetensors",
                "base_model_int8/quantized_model.safetensors.index.json",
            ]
        );
    }

    /// DevQuasar/mistralai.NemoChonk-Nano-95B-A7B-Preview-GGUF: a folder a quant, single files
    /// `name.f16.gguf.Q2_K.gguf` and parts `name.f16.gguf.Q4_K_M.gguf-00001-of-00005.gguf`, the
    /// MTP head and the projector at the top level.
    #[test]
    fn gguf_parts_named_after_a_whole_file() {
        let n = "mistralai.NemoChonk-Nano-95B-A7B-Preview.f16.gguf";
        let mut names = vec![
            format!("Q2_K/{n}.Q2_K.gguf"),
            format!("Q3_K_M/{n}.Q3_K_M.gguf"),
            format!("mtp-{n}"),
            format!("mmproj-{n}"),
        ];
        names.extend((1..=5).map(|i| format!("Q4_K_M/{n}.Q4_K_M.gguf-0000{i}-of-00005.gguf")));
        names.extend((1..=9).map(|i| format!("Q8_0/{n}.Q8_0.gguf-0000{i}-of-00009.gguf")));
        let list = listing_of(&names.iter().map(String::as_str).collect::<Vec<_>>());
        let (name, parts) = gguf_parts("r/x", "Q2_K", &list, None).unwrap();
        assert_eq!((name.as_str(), parts.len()), (names[0].as_str(), 1));
        let (name, parts) = gguf_parts("r/x", "Q4_K_M", &list, None).unwrap();
        assert_eq!(name, names[4]);
        assert_eq!(parts, names[4..9]);
        assert_eq!(gguf_parts("r/x", "Q8_0", &list, None).unwrap().1, names[9..]);
        assert_eq!(
            crate::gguf::mtp_sidecar_name(names.iter().map(String::as_str), &names[4]).as_deref(),
            Some(names[2].as_str())
        );
    }

    /// meta-models/Muse-Glimmer-1.5-30B-GGUF: the model, its DFlash-2 drafter with the same
    /// quant suffix and the projector at the top level. `:Q4_K` is the model, the drafter is
    /// the repository's draft, the projector its mmproj file.
    #[test]
    fn gguf_muse_glimmer() {
        use crate::pixtral::Mmproj;
        let names = [
            ".gitattributes",
            "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf",
            "README.md",
            "dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf",
            "mmproj-Muse-Glimmer-1.5-30B-INT4.gguf",
        ];
        let list = listing_of(&names);
        for q in ["Q4_K", "INT4-Q4_K", "q4_k"] {
            let (name, parts) = gguf_parts("r/x", q, &list, None).unwrap();
            assert_eq!((name.as_str(), parts.len()), (names[1], 1), "{q:?}");
        }
        assert_eq!(gguf_mmproj(&list, names[1], &[], &Mmproj::Auto).as_deref(), Some(names[4]));
        assert!(crate::gguf::is_dspark_name(names[3]) && !crate::gguf::is_dspark_name(names[1]));
        assert!(crate::gguf::is_mmproj_name(names[4]) && !crate::gguf::is_mmproj_name(names[3]));
        let dir = crate::testdir::path("hf-glimmer-gguf");
        std::fs::create_dir_all(&dir).unwrap();
        assert_eq!(
            gguf_draft("r/x", &list, &dir, names[1], crate::dspark::Fetch::Any).as_deref(),
            Some(names[3])
        );
        assert_eq!(gguf_draft("r/x", &list, &dir, names[1], crate::dspark::Fetch::None), None);
    }

    /// AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF: 20 models at the top level (llama.cpp's
    /// quants, AtomicChat's AD and (GSQ-)RCO builds), the rank-1 LoRA, two projectors and
    /// ggml-org's two DFlash-2 drafters, whose names carry no model's quant. Every quant names one
    /// model (`:IQ2_XXS` is not the RCO builds `-IQ2_XXS_S` / `_RXS`, nor `:IQ3_S` `-IQ3_S_RCO`);
    /// the projector is the BF16 one, the drafter the Q8_0 one.
    #[test]
    fn gguf_muse_glimmer_uncensored() {
        use crate::pixtral::Mmproj;
        let p = "Muse-Glimmer-1.5-30B-Uncensored-";
        let quants = [
            "AD-IQ2_V2",
            "AD-IQ2_XXXXS",
            "GSQ-RCO-7950M-IQ2_XXS_S",
            "IQ2_M",
            "IQ2_S",
            "IQ2_XS",
            "IQ2_XXS",
            "IQ3_S",
            "IQ3_XXS",
            "IQ4_XS",
            "Q2_K",
            "Q3_K_M",
            "Q4_K_M",
            "Q5_K_M",
            "Q6_K",
            "Q8_0",
            "RCO-10650M-IQ3_S_RCO",
            "RCO-7460M-IQ2_XXS_RXS",
            "RCO-8700M-IQ2_XXS_RM",
            "RCO-9800M-IQ2_XXS_RL",
        ];
        let mut names: Vec<String> = [
            ".gitattributes",
            "LICENSE",
            "README.md",
            "SHA256SUMS",
            "gsq-results.json",
            "results.json",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        names.extend(quants.iter().map(|q| format!("{p}{q}.gguf")));
        names.push(format!("{p}LoRA.gguf"));
        names.extend(
            [
                "dflash-Muse-Glimmer-1.5-30B-Q4_0.gguf",
                "dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf",
                "mmproj-Muse-Glimmer-1.5-30B-Uncensored-BF16.gguf",
                "mmproj-Muse-Glimmer-1.5-30B-Uncensored-F16.gguf",
            ]
            .map(String::from),
        );
        let list = listing_of(&names.iter().map(String::as_str).collect::<Vec<_>>());
        for q in quants {
            let (name, parts) = gguf_parts("r/x", q, &list, None).unwrap();
            assert_eq!(name, format!("{p}{q}.gguf"), "{q:?}");
            assert_eq!(parts, std::slice::from_ref(&name));
        }
        // (The short names of AtomicChat's builds; the Q8_0 model, not the Q8_0 drafter.)
        for (q, want) in [
            ("IQ2_V2", "AD-IQ2_V2"),
            ("IQ2_XXS_S", "GSQ-RCO-7950M-IQ2_XXS_S"),
            ("IQ2_XXS_RXS", "RCO-7460M-IQ2_XXS_RXS"),
            ("IQ3_S_RCO", "RCO-10650M-IQ3_S_RCO"),
            ("q8_0", "Q8_0"),
        ] {
            assert_eq!(gguf_parts("r/x", q, &list, None).unwrap().0, format!("{p}{want}.gguf"), "{q:?}");
        }
        assert!(gguf_parts("r/x", "Q4_K", &list, None).is_err());
        let model = format!("{p}Q4_K_M.gguf");
        assert_eq!(
            gguf_mmproj(&list, &model, &[], &Mmproj::Auto).as_deref(),
            Some("mmproj-Muse-Glimmer-1.5-30B-Uncensored-BF16.gguf")
        );
        let dir = crate::testdir::path("hf-glimmer-uncensored-gguf");
        std::fs::create_dir_all(&dir).unwrap();
        assert_eq!(
            gguf_draft("r/x", &list, &dir, &model, crate::dspark::Fetch::Any).as_deref(),
            Some("dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf")
        );
        assert_eq!(gguf_draft("r/x", &list, &dir, &model, crate::dspark::Fetch::None), None);
        // (The LoRA is neither a model's quant nor a projector or a drafter.)
        let lora = format!("{p}LoRA.gguf");
        assert!(!crate::gguf::is_dspark_name(&lora) && !crate::gguf::is_mmproj_name(&lora));
    }

    #[test]
    fn minicpmo_plans_input_towers_without_listing_them_as_chat_models() -> Result<()> {
        use crate::minicpmo::{AUDIO, REPO, VISION};
        use crate::pixtral::Mmproj;
        let dir = crate::testdir::TestDir::new("hf-minicpmo");
        let model = "MiniCPM-o-5_5-Uncensored-Q4_K_M.gguf";
        let list = listing_of(&[
            model,
            VISION,
            AUDIO,
            "tts/MiniCPM-o-5_5-projector-F16.gguf",
            "tts/MiniCPM-o-5_5-tts-F16.gguf",
            "token2wav-gguf/encoder.gguf",
            "token2wav-gguf/prompt_cache.gguf",
            "token2wav-gguf/flow_extra.gguf",
            "token2wav-gguf/causal_hift.gguf",
            "token2wav-gguf/flow_matching.gguf",
        ]);
        assert_eq!(gguf_models(&list), [model]);
        let rows = list_ggufs(REPO, &dir, &list);
        assert_eq!(rows.len(), 1);
        assert!(rows[0].curated);
        assert_eq!(rows[0].parts, 3);
        let plan = spec_files(REPO, Some("Q4_K_M"), &dir, &list, crate::dspark::Fetch::None, &mut |_| {
            bail!("unexpected metadata read")
        })?;
        assert_eq!(plan, [model, VISION, AUDIO]);
        assert!(minicpmo_inputs(REPO, &list, &Mmproj::None).is_empty());
        assert!(minicpmo_inputs("other/model", &list, &Mmproj::Auto).is_empty());
        Ok(())
    }

    #[test]
    fn chips_gguf_selects_one_file_per_quant() {
        let repo = "Kujirachan/Muse-Glimmer-1.5-30B-CHiPS-Abliterated-V2-GGUF";
        let quants = [
            "BF16",
            "NVFP4",
            "Q8_0",
            "UD-IQ2_M",
            "UD-IQ2_XS",
            "UD-IQ2_XXS",
            "UD-IQ3_M",
            "UD-IQ3_XXS",
            "UD-IQ4_XS",
            "UD-Q2_K_XL",
            "UD-Q3_K_XL",
            "UD-Q4_K_XL",
            "UD-Q5_K_L",
            "UD-Q5_K_M",
            "UD-Q5_K_XL",
            "UD-Q6_K_XL",
        ];
        let names = quants.map(|q| format!("Muse-Glimmer-1.5-30B-CHiPS-Abliterated-V2-{q}.gguf"));
        let list = listing_of(&names.each_ref().map(String::as_str));
        let dir = crate::testdir::TestDir::new("hf-chips");
        let all = list_ggufs(repo, &dir, &list);
        assert_eq!(all.len(), quants.len());
        assert_eq!(all.iter().filter(|row| row.curated).count(), 4);
        for (q, name) in quants.into_iter().zip(names) {
            let (selected, parts) = gguf_parts(repo, q, &list, None).unwrap();
            assert_eq!(selected, name);
            assert!(all.iter().any(|v| v.file == name && v.quant == q && v.parts == 1 && !v.cached));
            assert_eq!(parts, [name]);
            assert!(gguf_mmproj(&list, &selected, &[], &crate::pixtral::Mmproj::Auto).is_none());
            assert!(gguf_draft(repo, &list, &dir, &selected, crate::dspark::Fetch::Any).is_none());
        }
    }

    #[test]
    fn enpitsu_ja_models_and_sidecars() {
        let repo = "yasono-enpitsu/Muse-Glimmer-1.5-30B-Enpitsu-JA-Uncensored";
        let prefix = repo.split_once('/').unwrap().1;
        let model = |version, q| format!("{prefix}-v{version}-{q}.gguf");
        let compact = format!("dflash-{}", model("1.0", "Q3_K_M"));
        let standard = format!("dflash-{}", model("1.0", "Q4_K_M"));
        let tower = "mmproj-Muse-Glimmer-1.5-30B-BF16.gguf";
        let list = listing_of(&[
            &model("1.1", "IQ3_S"),
            &model("1.0", "IQ2_M"),
            &model("1.0", "Q4_K_M"),
            &compact,
            &standard,
            tower,
            "Muse-Glimmer-1.5-30B-Enpitsu-JA-Uncensored-v1.0-NVFP4-DFlash2.basalt",
        ]);
        let dir = crate::testdir::TestDir::new("hf-enpitsu-ja");
        for (q, version) in [("IQ3_S", "1.1"), ("IQ2_M", "1.0"), ("Q4_K_M", "1.0")] {
            let (selected, _) = gguf_parts(repo, q, &list, None).unwrap();
            assert_eq!(selected, model(version, q));
            assert_eq!(
                gguf_mmproj(&list, &selected, &[], &crate::pixtral::Mmproj::Auto).as_deref(),
                Some(tower)
            );
            assert_eq!(
                gguf_draft(repo, &list, &dir, &selected, crate::dspark::Fetch::Any).as_ref(),
                Some(&compact)
            );
        }
    }

    /// OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF: models, projector and MTP sidecars at the
    /// top level, the sidecars with the models' quant suffixes.
    #[test]
    fn gguf_with_mtp_sidecars() {
        use crate::gguf::mtp_sidecar_name;
        use crate::pixtral::Mmproj;
        let names = [
            ".gitattributes",
            "Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf",
            "Qwen4-35B-A3B-Uncensored-Q6_K.gguf",
            "Qwen4-35B-A3B-Uncensored-Q8_0.gguf",
            "README.md",
            "mmproj-Qwen4-35B-A3B-Uncensored-BF16.gguf",
            "mtp-Qwen4-35B-A3B-Uncensored-BF16.gguf",
            "mtp-Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf",
            "mtp-Qwen4-35B-A3B-Uncensored-Q8_0.gguf",
        ];
        let list = listing_of(&names);
        for (q, model, mtp) in [
            (
                "Q4_K_M",
                "Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf",
                "mtp-Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf",
            ),
            // No sidecar of its quant: the Q8_0 one.
            (
                "Q6_K",
                "Qwen4-35B-A3B-Uncensored-Q6_K.gguf",
                "mtp-Qwen4-35B-A3B-Uncensored-Q8_0.gguf",
            ),
            (
                "Q8_0",
                "Qwen4-35B-A3B-Uncensored-Q8_0.gguf",
                "mtp-Qwen4-35B-A3B-Uncensored-Q8_0.gguf",
            ),
        ] {
            let (name, parts) = gguf_parts("r/x", q, &list, None).unwrap();
            assert_eq!((name.as_str(), parts.len()), (model, 1), "{q}");
            assert_eq!(
                gguf_mmproj(&list, &name, &[], &Mmproj::Auto).as_deref(),
                Some("mmproj-Qwen4-35B-A3B-Uncensored-BF16.gguf")
            );
            assert_eq!(mtp_sidecar_name(names, &name).as_deref(), Some(mtp), "{q}");
        }
        // unsloth's layout: the model in a folder per quant, the sidecars in `MTP/` at the top;
        // none elsewhere, and other sidecars (`dflash-`) are not MTP layers.
        let names = [
            "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf",
            "MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf",
            "MTP/mtp-Qwen4-35B-A3B-Q4_K.gguf",
            "MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf",
            "other/mtp-x-Q8_0.gguf",
        ];
        assert_eq!(
            mtp_sidecar_name(names, names[0]).as_deref(),
            Some("MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf")
        );
        assert_eq!(
            mtp_sidecar_name(["a/b/m-Q4.gguf", "mtp-m-Q4.gguf", "dflash-m.gguf"], "a/b/m-Q4.gguf"),
            None
        );
        assert_eq!(mtp_sidecar_name(["m-Q4.gguf", "mmproj-m.gguf"], "m-Q4.gguf"), None);
        // ggml-org/Qwen4-35B-A3B-GGUF: models in three parts at the top level, sidecars beside.
        let names = [
            "Qwen4-35B-A3B-Q4_K-00001-of-00003.gguf",
            "Qwen4-35B-A3B-Q4_K-00002-of-00003.gguf",
            "Qwen4-35B-A3B-Q4_K-00003-of-00003.gguf",
            "Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf",
            "Qwen4-35B-A3B-Q4_K_M-00002-of-00003.gguf",
            "Qwen4-35B-A3B-Q4_K_M-00003-of-00003.gguf",
            "Qwen4-35B-A3B-Q8_0-00001-of-00003.gguf",
            "Qwen4-35B-A3B-Q8_0-00002-of-00003.gguf",
            "Qwen4-35B-A3B-Q8_0-00003-of-00003.gguf",
            "mmproj-Qwen4-35B-A3B-Q8_0.gguf",
            "mtp-Qwen4-35B-A3B-BF16.gguf",
            "mtp-Qwen4-35B-A3B-Q4_0.gguf",
            "mtp-Qwen4-35B-A3B-Q8_0.gguf",
        ];
        let list = listing_of(&names);
        for q in ["Q4_K", "Q4_K_M", "Q8_0"] {
            let (name, parts) = gguf_parts("r/x", q, &list, None).unwrap();
            assert_eq!(name, format!("Qwen4-35B-A3B-{q}-00001-of-00003.gguf"));
            assert_eq!(parts.len(), 3);
            assert_eq!(
                gguf_mmproj(&list, &name, &[], &Mmproj::Auto).as_deref(),
                Some("mmproj-Qwen4-35B-A3B-Q8_0.gguf")
            );
            assert_eq!(mtp_sidecar_name(names, &name).as_deref(), Some("mtp-Qwen4-35B-A3B-Q8_0.gguf"));
        }
        // bartowski/OpenUncensored_Qwen4-35B-A3B-Uncensored-GGUF: single files with the MTP
        // layer inside (no sidecar), the larger quants in two parts in a folder, two projectors.
        let names = [
            "OpenUncensored_Qwen4-35B-A3B-Uncensored-Q4_K_L.gguf",
            "OpenUncensored_Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf",
            "OpenUncensored_Qwen4-35B-A3B-Uncensored-Q8_0/OpenUncensored_Qwen4-35B-A3B-Uncensored-Q8_0-00001-of-00002.gguf",
            "OpenUncensored_Qwen4-35B-A3B-Uncensored-Q8_0/OpenUncensored_Qwen4-35B-A3B-Uncensored-Q8_0-00002-of-00002.gguf",
            "OpenUncensored_Qwen4-35B-A3B-Uncensored-imatrix.gguf",
            "mmproj-OpenUncensored_Qwen4-35B-A3B-Uncensored-bf16.gguf",
            "mmproj-OpenUncensored_Qwen4-35B-A3B-Uncensored-f16.gguf",
        ];
        let list = listing_of(&names);
        for (q, model, n) in [("Q4_K_M", names[1], 1), ("Q8_0", names[2], 2)] {
            let (name, parts) = gguf_parts("r/x", q, &list, None).unwrap();
            assert_eq!((name.as_str(), parts.len()), (model, n), "{q}");
            assert_eq!(gguf_mmproj(&list, &name, &[], &Mmproj::Auto).as_deref(), Some(names[5]));
            assert_eq!(mtp_sidecar_name(names, &name), None);
        }
        // A split model's own quant.
        let names = ["m-Q4_0-00001-of-00002.gguf", "mtp-m-Q8_0.gguf", "mtp-m-Q4_0.gguf"];
        assert_eq!(mtp_sidecar_name(names, names[0]).as_deref(), Some("mtp-m-Q4_0.gguf"));
    }

    #[test]
    fn gguf_copy_in_a_folder() {
        // AtomicChat/Inkling-2-Mini-Uncensored-GGUF: a quant at the top level and again under
        // research/DATE/.
        let list = listing_of(&[
            "Inkling-2-Mini-Uncensored-AD-IQ2_M.gguf",
            "Inkling-2-Mini-Uncensored-AD-Q4_K.gguf",
            "experimental/2026-11-26/Inkling-2-Mini-Uncensored-AD-IQ1_M.gguf",
            "experimental/2026-11-26/Inkling-2-Mini-Uncensored-AD-IQ2_M.gguf",
            "research/2026-11-26/Inkling-2-Mini-Uncensored-AD-Q4_K.gguf",
        ]);
        let (name, parts) = gguf_parts("r/x", "AD-Q4_K", &list, None).unwrap();
        assert_eq!(name, "Inkling-2-Mini-Uncensored-AD-Q4_K.gguf");
        assert_eq!(parts, [name]);
        // Only in a folder: still found.
        assert_eq!(
            gguf_parts("r/x", "AD-IQ1_M", &list, None).unwrap().0,
            "experimental/2026-11-26/Inkling-2-Mini-Uncensored-AD-IQ1_M.gguf"
        );
        // Two at the same depth stay ambiguous.
        let list = listing_of(&["a/m-Q4_0.gguf", "b/m-Q4_0.gguf"]);
        assert!(format!("{:#}", gguf_parts("r/x", "Q4_0", &list, None).unwrap_err()).contains("several GGUF files match"));
    }

    #[test]
    fn diffusers_variants() {
        // stable-diffusion-v1-5: the unet three times over, and a safety checker.
        let names = [
            "model_index.json",
            "safety_checker/config.json",
            "safety_checker/model.safetensors",
            "text_encoder/config.json",
            "text_encoder/model.fp16.safetensors",
            "text_encoder/model.safetensors",
            "unet/config.json",
            "unet/diffusion_pytorch_model.bin",
            "unet/diffusion_pytorch_model.fp16.safetensors",
            "unet/diffusion_pytorch_model.non_ema.safetensors",
            "unet/diffusion_pytorch_model.safetensors",
            "v1-5-pruned.safetensors",
            "vae/config.json",
            "vae/diffusion_pytorch_model.fp16.safetensors",
        ];
        let index = br#"{"_class_name": "StableDiffusionPipeline", "safety_checker": ["stable_diffusion", "StableDiffusionSafetyChecker"],
            "text_encoder": ["transformers", "CLIPTextModel"], "unet": ["diffusers", "UNet2DConditionModel"],
            "vae": ["diffusers", "AutoencoderKL"], "requires_safety_checker": true}"#;
        let got = repo_files(
            "org/name",
            &listing_of(&names),
            &mut |n| {
                assert_eq!(n, "model_index.json");
                Ok(index.to_vec())
            },
            None,
        )
        .unwrap();
        assert_eq!(
            got,
            [
                "text_encoder/config.json",
                "text_encoder/model.safetensors",
                "unet/config.json",
                "unet/diffusion_pytorch_model.safetensors",
                "vae/config.json",
                // The only precision the component has.
                "vae/diffusion_pytorch_model.fp16.safetensors",
            ]
        );
    }

    #[test]
    fn gguf_mmproj_choice() {
        use crate::pixtral::Mmproj;
        let auto = Mmproj::Auto;
        // unsloth/Inkling-2-Mini-GGUF's layout.
        let mut names = vec![
            "Inkling-2-Mini-IQ3_XXS.gguf",
            "Inkling-2-Mini-Q4_K_M.gguf",
            "mmproj-F32.gguf",
            "mmproj-F16.gguf",
            "mmproj-BF16.gguf",
            "Old_Support/mmproj-BF16.gguf_file",
            "Old_Support/mmproj-F16.gguf_file",
            "README.md",
        ];
        let list = listing_of(&names);
        let m = "Inkling-2-Mini-IQ3_XXS.gguf";
        assert_eq!(gguf_mmproj(&list, m, &[], &auto).as_deref(), Some("mmproj-BF16.gguf"));
        // The model choice is unchanged by the projectors.
        assert_eq!(gguf_parts("r/x", "IQ3_XXS", &list, None).unwrap().1, [m]);
        // BF16, then F16, then F32, then any other.
        names.retain(|n| *n != "mmproj-BF16.gguf");
        assert_eq!(gguf_mmproj(&listing_of(&names), m, &[], &auto).as_deref(), Some("mmproj-F16.gguf"));
        names.retain(|n| *n != "mmproj-F16.gguf");
        assert_eq!(gguf_mmproj(&listing_of(&names), m, &[], &auto).as_deref(), Some("mmproj-F32.gguf"));
        names.retain(|n| *n != "mmproj-F32.gguf");
        names.push("mmproj-model-Q8_0.gguf");
        assert_eq!(
            gguf_mmproj(&listing_of(&names), m, &[], &auto).as_deref(),
            Some("mmproj-model-Q8_0.gguf")
        );
        // Only files in subfolders, or not named .gguf: none.
        let only_old = listing_of(&[
            m,
            "Old_Support/mmproj-BF16.gguf_file",
            "Old_Support/mmproj-F16.gguf",
            "mmproj-F16.gguf_file",
        ]);
        assert_eq!(gguf_mmproj(&only_old, m, &[], &auto), None);
        // A text-only repository: none.
        assert_eq!(gguf_mmproj(&listing_of(&[m]), m, &[], &auto), None);
        // The mmproj option: none, or a file of the user's, fetch nothing.
        assert_eq!(gguf_mmproj(&list, m, &[], &Mmproj::None), None);
        assert_eq!(gguf_mmproj(&list, m, &[], &Mmproj::File("/x/mmproj-F16.gguf".into())), None);
        // A projector already beside the model: none fetched, whatever its name; a listed one
        // that is present (perhaps an interrupted download) is completed instead.
        assert_eq!(gguf_mmproj(&list, m, &["mmproj-mine.gguf".into()], &auto), None);
        assert_eq!(
            gguf_mmproj(&list, m, &["mmproj-F16.gguf".into()], &auto).as_deref(),
            Some("mmproj-F16.gguf")
        );
        // A split model one folder down (unsloth's large models): the top-level projector, which
        // mmproj_for finds in the folder above; deeper, none.
        let split = listing_of(&[
            "Q4_K_M/x-Q4_K_M-00001-of-00002.gguf",
            "Q4_K_M/x-Q4_K_M-00002-of-00002.gguf",
            "mmproj-F16.gguf",
        ]);
        assert_eq!(
            gguf_mmproj(&split, "Q4_K_M/x-Q4_K_M-00001-of-00002.gguf", &[], &auto).as_deref(),
            Some("mmproj-F16.gguf")
        );
        assert_eq!(gguf_mmproj(&split, "a/b/x-Q4_K_M.gguf", &[], &auto), None);
        assert_eq!(
            gguf_mmproj(
                &split,
                "Q4_K_M/x-Q4_K_M-00001-of-00002.gguf",
                &["Q4_K_M/mmproj-x.gguf".into()],
                &auto
            ),
            None
        );
    }

    #[test]
    fn mmprojs_on_disk() {
        let dir = crate::testdir::path("mmproj-present");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("Q4")).unwrap();
        let m = "Q4/x-Q4-00001-of-00002.gguf";
        assert!(mmprojs_present(&dir, m).is_empty());
        for f in ["mmproj-F16.gguf", "mmproj-F16.gguf_file", "x.gguf", "Q4/mmproj-own.gguf"] {
            std::fs::write(dir.join(f), b"x").unwrap();
        }
        assert_eq!(mmprojs_present(&dir, m), ["Q4/mmproj-own.gguf", "mmproj-F16.gguf"]);
        assert_eq!(mmprojs_present(&dir, "x.gguf"), ["mmproj-F16.gguf"]);
        // What resolve_gguf_with fetches is what mmproj_for then finds.
        assert_eq!(crate::pixtral::mmproj_for(&dir.join("x.gguf")), Some(dir.join("mmproj-F16.gguf")));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// The repository's DSpark draft a fetch of `org/name:QUANT` takes, on listings as the
    /// repositories have them.
    #[test]
    fn gguf_draft_choice() {
        use crate::dspark::{Decodes, Fetch};
        // (Where the load decodes is given: the machine the tests run on does not decide.)
        const ON_CPU: Fetch = Fetch::DefaultOn(Decodes::CPU);
        // Metal on an M4 / M5 class GPU; a discrete CUDA card, which decodes plainly.
        const ON_DEVICE: Fetch = Fetch::DefaultOn(Decodes::DEVICE);
        const ON_PLAIN: Fetch = Fetch::DefaultOn(Decodes::PLAIN);
        // Metal on an M1 to M3 class GPU, a unified-memory CUDA device.
        const ON_STEPS: Fetch = Fetch::DefaultOn(Decodes::STEPS);
        // (A cache folder that does not exist: nothing is there yet.)
        let cache = crate::testdir::path("no-draft-cache");
        let draft_of = |repo: &str, names: &[String], quant: &str, how: Fetch| -> Option<String> {
            let list = listing_of(&names.iter().map(String::as_str).collect::<Vec<_>>());
            let dir = cache.join(repo.replace('/', "--"));
            let (name, parts) = gguf_parts(repo, quant, &list, Some(&dir)).unwrap();
            let d = gguf_draft(repo, &list, &dir, &name, how);
            // A draft is never a part, and what `plan` counts is what the fetch takes.
            assert!(
                crate::gguf::is_dspark_name(&name) || parts.iter().all(|p| !crate::gguf::is_dspark_name(p)),
                "{parts:?}"
            );
            if matches!(how, Fetch::DefaultOn(_)) {
                let all = spec_files(repo, Some(quant), &dir, &list, how, &mut |n| bail!("{n}: not to be read")).unwrap();
                assert_eq!(all[..parts.len()], parts[..]);
                assert_eq!(
                    all.iter().filter(|f| crate::gguf::is_dspark_name(f)).collect::<Vec<_>>(),
                    d.iter().collect::<Vec<_>>()
                );
                assert_eq!(all.last().filter(|f| crate::gguf::is_dspark_name(f)), d.as_ref());
            }
            d
        };
        let split = |pre: &str, n: usize| -> Vec<String> { (1..=n).map(|i| format!("{pre}-{i:05}-of-{n:05}.gguf")).collect() };
        let with = |mut v: Vec<String>, more: &[&str]| -> Vec<String> {
            v.extend(more.iter().map(|s| s.to_string()));
            v
        };

        // AtomicChat's DeepSeek V4.1 1214: the parts in a folder, the draft at the top level.
        let repo = "AtomicChat/DeepSeek-V4.1-Flash-1214-GGUF";
        let names = with(
            [
                split("AD-MXFP4/DeepSeek-V4.1-Flash-1214-AD-MXFP4", 10),
                split("AD-IQ1_M/DeepSeek-V4.1-Flash-1214-AD-IQ1_M", 6),
            ]
            .concat(),
            &["DeepSeek-V4.1-Flash-1214-DSpark.gguf", "mmproj-DeepSeek-V4.1-Flash-1214-BF16.gguf"],
        );
        let draft = Some("DeepSeek-V4.1-Flash-1214-DSpark.gguf".to_string());
        assert_eq!(draft_of(repo, &names, "AD-MXFP4", ON_CPU), draft);
        assert_eq!(draft_of(repo, &names, "AD-MXFP4", ON_DEVICE), draft);
        // A discrete CUDA card decodes plainly, but V4.1's steps are the CPU's there (they run
        // on a device with Metal only): its draft comes there too.
        assert_eq!(draft_of(repo, &names, "AD-MXFP4", ON_PLAIN), draft);
        assert_eq!(draft_of(repo, &names, "AD-MXFP4", Fetch::Any), draft);
        assert_eq!(draft_of(repo, &names, "AD-IQ1_M", Fetch::Any), draft);
        assert_eq!(draft_of(repo, &names, "AD-MXFP4", Fetch::None), None);
        // Named by `:DSpark` the draft is the file asked for, alone.
        assert_eq!(draft_of(repo, &names, "DSpark", Fetch::Any), None);
        let list = listing_of(&names.iter().map(String::as_str).collect::<Vec<_>>());
        let (name, parts) = gguf_parts(repo, "DSpark", &list, None).unwrap();
        assert_eq!((name.as_str(), parts.len()), ("DeepSeek-V4.1-Flash-1214-DSpark.gguf", 1));

        // unsloth's Mistral Large 4 and DeepSeek V4.1 1017 and 1214: a Q8_0 draft at the top level, a
        // BF16 one in `dspark/` (where no model looks). A model quantization named as the draft
        // (`Q8_0`) is the model.
        for (repo, m) in [
            ("unsloth/Mistral-Large-4-1T-A52B-GGUF", "Mistral-Large-4-1T-A52B"),
            ("unsloth/DeepSeek-V4.1-Flash-1017-GGUF", "DeepSeek-V4.1-Flash-1017"),
            ("unsloth/DeepSeek-V4.1-Flash-1214-GGUF", "DeepSeek-V4.1-Flash-1214"),
        ] {
            let names = with(
                [split(&format!("UD-Q2_K_XL/{m}-UD-Q2_K_XL"), 9), split(&format!("Q8_0/{m}-Q8_0"), 3)].concat(),
                &[
                    &format!("dspark-{m}-Q8_0.gguf"),
                    &format!("dspark/dspark-{m}-BF16.gguf"),
                    "mmproj-BF16.gguf",
                    "mmproj-F16.gguf",
                ],
            );
            for q in ["UD-Q2_K_XL", "Q8_0"] {
                assert_eq!(
                    draft_of(repo, &names, q, ON_CPU),
                    Some(format!("dspark-{m}-Q8_0.gguf")),
                    "{repo}:{q}"
                );
                // Where plain decoding is preferred: Mistral Large 4's steps run on the CPU
                // with any backend and V4.1's off Metal, so their drafts come there too.
                assert_eq!(
                    draft_of(repo, &names, q, ON_PLAIN),
                    Some(format!("dspark-{m}-Q8_0.gguf")),
                    "{repo}:{q}"
                );
            }
        }
        // A DeepSeek V4 repository with its draft at the top level (none publishes one yet):
        // as Mistral Large 4.
        let names = with(split("UD-IQ1_S/DeepSeek-V4-Flash-UD-IQ1_S", 3), &["dspark-DeepSeek-V4-Flash.gguf"]);
        for on in [ON_CPU, ON_DEVICE, ON_STEPS, ON_PLAIN] {
            assert_eq!(
                draft_of("unsloth/DeepSeek-V4-Flash-GGUF", &names, "UD-IQ1_S", on),
                Some("dspark-DeepSeek-V4-Flash.gguf".to_string()),
                "{on:?}"
            );
        }

        // unsloth's Inkling-2 Mini: models and two drafts at the top level. The model has a
        // known draft that is a default where the passes run on a device; one draft is taken
        // (two in a folder are found as none). On the CPU (or Vulkan, whose passes are the
        // CPU's), on a discrete CUDA card, and on an M1 to M3 class Apple GPU or a unified-memory
        // CUDA device (whose passes cost most of their tokens in steps) the run does not use
        // it: not fetched unasked.
        let repo = "unsloth/Inkling-2-Mini-GGUF";
        let names: Vec<String> = [
            "Inkling-2-Mini-UD-IQ3_XXS.gguf",
            "Inkling-2-Mini-UD-Q8_K_XL.gguf",
            "dspark-Inkling-2-Mini-Q8_0.gguf",
            "dspark-Inkling-2-Mini-Q8_0_Old.gguf",
            "dspark/dspark-Inkling-2-Mini-BF16.gguf",
            "mmproj-BF16.gguf",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        assert!(
            crate::dspark::KNOWN
                .iter()
                .any(|k| k.1 == repo && k.2 == crate::dspark::ByDefault::Device)
        );
        let draft = Some("dspark-Inkling-2-Mini-Q8_0.gguf".to_string());
        assert_eq!(draft_of(repo, &names, "UD-IQ3_XXS", ON_DEVICE), draft);
        assert_eq!(draft_of(repo, &names, "UD-IQ3_XXS", ON_CPU), None);
        assert_eq!(draft_of(repo, &names, "UD-IQ3_XXS", ON_PLAIN), None);
        assert_eq!(draft_of(repo, &names, "UD-IQ3_XXS", ON_STEPS), None);
        assert_eq!(draft_of(repo, &names, "UD-IQ3_XXS", Fetch::Any), draft);

        // AtomicChat's Inkling-2 Mini (its listing of December 2026): the models at the top
        // level and in `BF16/`, one draft (the merged converter's) at the top level. The
        // repository's name is the model's.
        let repo = "AtomicChat/Inkling-2-Mini-GGUF";
        let names = with(
            split("BF16/Inkling-2-Mini-BF16", 2),
            &[
                "Inkling-2-Mini-AD-IQ1_M.gguf",
                "Inkling-2-Mini-AD-IQ1_S.gguf",
                "Inkling-2-Mini-AD-IQ2_M.gguf",
                "Inkling-2-Mini-AD-IQ2_S.gguf",
                "Inkling-2-Mini-AD-IQ2_XXS-Q2.gguf",
                "Inkling-2-Mini-AD-IQ2_XXS.gguf",
                "Inkling-2-Mini-AD-IQ3_S.gguf",
                "Inkling-2-Mini-AD-IQ3_XXS.gguf",
                "Inkling-2-Mini-AD-IQ4_XS.gguf",
                "Inkling-2-Mini-AD-Q4_K.gguf",
                "Inkling-2-Mini-AD-Q5_K.gguf",
                "Inkling-2-Mini-AD-Q6_K.gguf",
                "Inkling-2-Mini-Atomic-keep-down-tail.gguf",
                "Inkling-2-Mini-Atomic-outer-rebalance.gguf",
                "Inkling-2-Mini-Atomic-reasoning-core.gguf",
                "Inkling-2-Mini-Atomic-reasoning-outer-rebalance.gguf",
                "Inkling-2-Mini-Q4_K_M.gguf",
                "Inkling-2-Mini-Q5_K_M.gguf",
                "Inkling-2-Mini-Q6_K.gguf",
                "Inkling-2-Mini-Q8_0.gguf",
                "dspark-Inkling-2-Mini-Q8_0.gguf",
                "mmproj-Inkling-2-Mini-BF16.gguf",
                "mmproj-Inkling-2-Mini-F16.gguf",
                "mmproj-Inkling-2-Mini-Q8_0.gguf",
            ],
        );
        for (q, model) in [
            ("AD-IQ2_M", "Inkling-2-Mini-AD-IQ2_M.gguf"),
            ("AD-IQ2_XXS", "Inkling-2-Mini-AD-IQ2_XXS.gguf"),
            ("AD-IQ2_XXS-Q2", "Inkling-2-Mini-AD-IQ2_XXS-Q2.gguf"),
            ("Atomic-reasoning-core", "Inkling-2-Mini-Atomic-reasoning-core.gguf"),
            ("Q8_0", "Inkling-2-Mini-Q8_0.gguf"),
            ("BF16", "BF16/Inkling-2-Mini-BF16-00001-of-00002.gguf"),
        ] {
            let list = listing_of(&names.iter().map(String::as_str).collect::<Vec<_>>());
            assert_eq!(gguf_parts(repo, q, &list, None).unwrap().0, model, "{q}");
            assert_eq!(
                draft_of(repo, &names, q, ON_DEVICE),
                Some("dspark-Inkling-2-Mini-Q8_0.gguf".to_string()),
                "{q}"
            );
            assert_eq!(draft_of(repo, &names, q, ON_CPU), None, "{q}");
            assert_eq!(draft_of(repo, &names, q, ON_PLAIN), None, "{q}");
            assert_eq!(draft_of(repo, &names, q, ON_STEPS), None, "{q}");
            assert_eq!(draft_of(repo, &names, q, Fetch::None), None, "{q}");
        }

        // unsloth's MiniMax M3.1 Flash: a draft no model uses unless asked (`draft=auto`).
        let repo = "unsloth/MiniMax-M3.1-Flash-GGUF";
        let names = with(
            split("UD-Q2_K_XL/MiniMax-M3.1-Flash-UD-Q2_K_XL", 4),
            &["dspark-MiniMax-M3.1-Flash-Q8_0.gguf", "mmproj-BF16.gguf"],
        );
        assert_eq!(draft_of(repo, &names, "UD-Q2_K_XL", ON_CPU), None);
        assert_eq!(
            draft_of(repo, &names, "UD-Q2_K_XL", Fetch::Any),
            Some("dspark-MiniMax-M3.1-Flash-Q8_0.gguf".to_string())
        );

        // No draft where the model looks: unsloth's DeepSeek V4 (none), Qwen4's `MTP/` folder,
        // a draft two folders above or in a neighbouring folder.
        let names = split("UD-Q2_K_XL/DeepSeek-V4-Flash-UD-Q2_K_XL", 3);
        assert_eq!(draft_of("unsloth/DeepSeek-V4-Flash-GGUF", &names, "UD-Q2_K_XL", Fetch::Any), None);
        let names = with(
            split("UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M", 2),
            &["MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf", "MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf"],
        );
        assert_eq!(draft_of("unsloth/Qwen4-35B-A3B-GGUF", &names, "UD-Q4_K_M", Fetch::Any), None);
        let names = with(
            split("a/Q4/DeepSeek-V4.1-x-Q4", 2),
            &["DeepSeek-V4.1-x-DSpark.gguf", "a/other/dspark-x.gguf"],
        );
        assert_eq!(draft_of("r/DeepSeek-V4.1-x-GGUF", &names, "Q4", Fetch::Any), None);
        // The model's own folder comes before the one above.
        let names = with(names, &["a/dspark-above.gguf", "a/Q4/dspark-beside.gguf"]);
        assert_eq!(
            draft_of("r/DeepSeek-V4.1-x-GGUF", &names, "Q4", ON_CPU),
            Some("a/Q4/dspark-beside.gguf".to_string())
        );
    }

    /// What `resolve_gguf_for` fetches (here from a listing that holds the files) is what draft
    /// discovery then finds and uses by default; a draft that is there already is left alone.
    #[test]
    fn drafts_on_disk() {
        use crate::deepseek4::tiny;
        use crate::dspark::{Decodes, Fetch};
        // (Where the load decodes is given: the machine the tests run on does not decide.)
        const ON_CPU: Fetch = Fetch::DefaultOn(Decodes::CPU);
        let root = crate::testdir::path("draft-fetch");
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let cfg = crate::config::DeepSeek4Config::from_json(tiny::v41_json(serde_json::json!({}))).unwrap();
        let made = root.join("made.gguf");
        tiny::write_draft(&made, &cfg, 3, 5).unwrap();
        let draft = std::fs::read(&made).unwrap();
        let repo = "org/DeepSeek-V4.1-Tiny-GGUF";
        let file = |b: &[u8]| (Some(b.len() as u64), Source::Inline(b.to_vec()));
        let model = b"GGUF\x03\0\0\0";
        let list: Listing = [
            ("AD-X/Tiny-AD-X-00001-of-00002.gguf", file(model)),
            ("AD-X/Tiny-AD-X-00002-of-00002.gguf", file(model)),
            ("Tiny-BF16.gguf", file(model)),
            ("Tiny-DSpark.gguf", file(&draft)),
        ]
        .into_iter()
        .map(|(n, f)| (n.to_string(), f))
        .collect();
        let none = crate::pixtral::Mmproj::None;
        let files = |dir: &Path| -> Vec<String> {
            let mut v: Vec<String> = cached_listing(dir).into_keys().collect();
            v.sort();
            v
        };
        let parts = ["AD-X/Tiny-AD-X-00001-of-00002.gguf", "AD-X/Tiny-AD-X-00002-of-00002.gguf"];

        // draft=none: the model alone, and no draft is found.
        let dir = root.join("plain");
        let m = fetch_gguf(repo, "AD-X", &dir, &list, &none, Fetch::None).unwrap();
        assert_eq!(m, dir.join(parts[0]));
        assert_eq!(files(&dir), parts);
        assert_eq!(crate::dspark::draft_for(&m), None);

        // A discrete CUDA card decodes plainly, but V4.1's steps are the CPU's there: the draft
        // comes, and the rule the fetch followed is the one the load follows
        // (`default_draft_on`).
        let on = Decodes::PLAIN;
        let dir = root.join("discrete");
        let m = fetch_gguf(repo, "AD-X", &dir, &list, &none, Fetch::DefaultOn(on)).unwrap();
        assert_eq!(files(&dir), [parts[0], parts[1], "Tiny-DSpark.gguf"]);
        assert_eq!(crate::dspark::default_draft_on(&m, true, on), Some(dir.join("Tiny-DSpark.gguf")));
        // A device failing to start, the run falls back to another: the load fetches again for
        // where it decodes ([`Fetch::after_start`]), and a draft the first fetch left out is
        // there for that run. Inkling-2 Mini's draft is one a device's passes decide: left out
        // for the CPU, brought for a device that verifies cheaply.
        let ink = "unsloth/Inkling-2-Mini-GGUF";
        let ink_list: Listing = [
            ("Inkling-2-Mini-UD-IQ3_XXS.gguf", file(model)),
            ("dspark-Inkling-2-Mini-Q8_0.gguf", file(model)),
        ]
        .into_iter()
        .map(|(n, f)| (n.to_string(), f))
        .collect();
        let fell_back = root.join("fell-back");
        let first = Fetch::DefaultOn(Decodes::CPU);
        let m2 = fetch_gguf(ink, "UD-IQ3_XXS", &fell_back, &ink_list, &none, first).unwrap();
        assert_eq!(files(&fell_back), ["Inkling-2-Mini-UD-IQ3_XXS.gguf"]);
        assert!(first.after_start(Decodes::CPU).is_none());
        let again = first.after_start(Decodes::DEVICE).unwrap();
        assert_eq!(fetch_gguf(ink, "UD-IQ3_XXS", &fell_back, &ink_list, &none, again).unwrap(), m2);
        assert_eq!(
            files(&fell_back),
            ["Inkling-2-Mini-UD-IQ3_XXS.gguf", "dspark-Inkling-2-Mini-Q8_0.gguf"]
        );

        // The default: the draft above the folder of parts, found from the first part and from
        // the folder; fetching again (the file is whole) changes nothing.
        let dir = root.join("org--DeepSeek-V4.1-Tiny-GGUF");
        for _ in 0..2 {
            let m = fetch_gguf(repo, "AD-X", &dir, &list, &none, ON_CPU).unwrap();
            assert_eq!(files(&dir), [parts[0], parts[1], "Tiny-DSpark.gguf"]);
            let at = dir.join("Tiny-DSpark.gguf");
            assert_eq!(std::fs::read(&at).unwrap(), draft);
            for model in [m.as_path(), m.parent().unwrap()] {
                assert_eq!(crate::dspark::default_draft(model).as_deref(), Some(at.as_path()));
            }
            assert_eq!(crate::gguf::model_in_dir(m.parent().unwrap()), Some(m.clone()));
        }
        // A model at the top level takes the draft beside it, and the draft is not the model.
        let m = fetch_gguf(repo, "BF16", &dir, &list, &none, ON_CPU).unwrap();
        assert_eq!(m, dir.join("Tiny-BF16.gguf"));
        assert_eq!(crate::dspark::default_draft(&m), Some(dir.join("Tiny-DSpark.gguf")));
        // A draft of another size than the listing says is fetched again.
        std::fs::write(dir.join("Tiny-DSpark.gguf"), &draft[..draft.len() / 2]).unwrap();
        assert_eq!(gguf_draft(repo, &list, &dir, parts[0], ON_CPU).as_deref(), Some("Tiny-DSpark.gguf"));
        fetch_gguf(repo, "AD-X", &dir, &list, &none, ON_CPU).unwrap();
        assert_eq!(std::fs::read(dir.join("Tiny-DSpark.gguf")).unwrap(), draft);

        // A draft placed by hand: nothing joins it (two in a folder would be found as none).
        let dir = root.join("own");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::copy(&made, dir.join("dspark-own.gguf")).unwrap();
        let m = fetch_gguf(repo, "AD-X", &dir, &list, &none, ON_CPU).unwrap();
        assert_eq!(files(&dir), [parts[0], parts[1], "dspark-own.gguf"]);
        assert_eq!(crate::dspark::default_draft(&m), Some(dir.join("dspark-own.gguf")));

        // Offline, the listing is the cache's: with the draft there it is counted, without it
        // the model resolves alone.
        let dir = root.join("org--DeepSeek-V4.1-Tiny-GGUF");
        let cached = cached_listing(&dir);
        assert!(is_cached_listing(&cached));
        assert_eq!(
            gguf_draft(repo, &cached, &dir, parts[0], ON_CPU).as_deref(),
            Some("Tiny-DSpark.gguf")
        );
        fetch_gguf(repo, "AD-X", &dir, &cached, &none, ON_CPU).unwrap();
        let dir = root.join("plain");
        let cached = cached_listing(&dir);
        assert_eq!(gguf_draft(repo, &cached, &dir, parts[0], ON_CPU), None);
        fetch_gguf(repo, "AD-X", &dir, &cached, &none, ON_CPU).unwrap();
        assert_eq!(files(&dir), parts);
        std::fs::remove_dir_all(&root).unwrap();
    }

    /// A family whose decode steps run on the CPU with any backend ([`crate::dspark::Steps`]:
    /// Mistral Large 4, DeepSeek V4) brings its default draft where plain decoding is
    /// preferred too (a discrete CUDA card), told by the repository's name or, under names
    /// that say nothing, by the draft's own metadata; DeepSeek V4.1, whose steps run on a device
    /// with Metal only, likewise. And
    /// what each fetch brought is what the load then uses there
    /// ([`crate::dspark::default_draft_on`]): the two read one table, so neither a draft that
    /// is fetched and left unused nor one that is used only when it happens to be on disk.
    #[test]
    fn cpu_families_fetch_their_draft_on_a_plain_device() {
        use crate::deepseek4::tiny;
        use crate::dspark::{Decodes, Fetch};
        let root = crate::testdir::path("draft-steps");
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let made = |name: &str, write: &dyn Fn(&Path)| -> Vec<u8> {
            let p = root.join(name);
            write(&p);
            std::fs::read(&p).unwrap()
        };
        let v4 = crate::config::DeepSeek4Config::from_json(tiny::v4_json(serde_json::json!({}))).unwrap();
        let v41 = crate::config::DeepSeek4Config::from_json(tiny::v41_json(serde_json::json!({}))).unwrap();
        let v4 = made("v4.gguf", &|p| tiny::write_draft(p, &v4, 3, 5).unwrap());
        let v41 = made("v41.gguf", &|p| tiny::write_draft(p, &v41, 3, 5).unwrap());
        let mla = made("mla.gguf", &|p| tiny::write_mla_draft_stub(p, 16).unwrap());
        let file = |b: &[u8]| (Some(b.len() as u64), Source::Inline(b.to_vec()));
        let model = b"GGUF\x03\0\0\0";
        let none = crate::pixtral::Mmproj::None;
        let draft = "dspark-Tiny-Q8_0.gguf";
        for (repo, bytes, cpu) in [
            // By the repository's name.
            ("org/DeepSeek-V4-Tiny-GGUF", &v4, true),
            ("org/Mistral-Large-4-Tiny-GGUF", &mla, true),
            ("org/DeepSeek-V4.1-Tiny-GGUF", &v41, true),
            // A fine-tune under another name: by the draft's metadata.
            ("org/Fine-Tune-A-GGUF", &v4, true),
            ("org/Fine-Tune-B-GGUF", &mla, true),
            ("org/Fine-Tune-C-GGUF", &v41, true),
        ] {
            let list: Listing = [
                ("Q4/Tiny-Q4-00001-of-00002.gguf", file(model)),
                ("Q4/Tiny-Q4-00002-of-00002.gguf", file(model)),
                (draft, file(bytes)),
            ]
            .into_iter()
            .map(|(n, f)| (n.to_string(), f))
            .collect();
            for (tag, on) in [
                ("cpu", Decodes::CPU),
                ("device", Decodes::DEVICE),
                ("steps", Decodes::STEPS),
                ("plain", Decodes::PLAIN),
            ] {
                let what = format!("{repo} on {tag}");
                let dir = root.join(format!("{}-{tag}", repo.replace('/', "--")));
                let m = fetch_gguf(repo, "Q4", &dir, &list, &none, Fetch::DefaultOn(on)).unwrap();
                let want = on.drafts() || cpu;
                assert_eq!(dir.join(draft).is_file(), want, "{what}: fetched");
                assert_eq!(
                    crate::dspark::default_draft_on(&m, true, on),
                    want.then(|| dir.join(draft)),
                    "{what}: used"
                );
                // Asked for, it comes anywhere; the load's own rule does not move.
                fetch_gguf(repo, "Q4", &dir, &list, &none, Fetch::Any).unwrap();
                assert!(dir.join(draft).is_file(), "{what}");
                assert_eq!(
                    crate::dspark::default_draft_on(&m, true, on).is_some(),
                    want,
                    "{what}: used once there"
                );
            }
        }
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn shared_engram_part() {
        // ISTA-DASLab's DeepSeek V4.1 builds: five named parts of six, the sixth shared.
        let pre = "DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ1_M";
        let mut names: Vec<String> = (1..=5).map(|i| format!("{pre}-0000{i}-of-00006.gguf")).collect();
        names.push("DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00001-of-00006.gguf".into());
        names.push("DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf".into());
        names.push("mmproj-DeepSeek-V4.1-Flash-1017-BF16.gguf".into());
        let list = listing_of(&names.iter().map(String::as_str).collect::<Vec<_>>());
        let (name, parts) = gguf_parts("r/x", "IQ1_M", &list, None).unwrap();
        assert_eq!(name, format!("{pre}-00001-of-00006.gguf"));
        assert_eq!(parts.len(), 6);
        assert_eq!(parts[5], "DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf");
        assert_eq!(
            shared_part_links(&name, &parts),
            vec![(
                format!("{pre}-00006-of-00006.gguf"),
                "DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf".to_string()
            )]
        );
        // The Coder builds: the parts in a folder, the tables at the top level.
        let pre = "IQ2_XXS/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ2_XXS";
        let mut names: Vec<String> = (1..=5).map(|i| format!("{pre}-0000{i}-of-00006.gguf")).collect();
        names.push("DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf".into());
        let list = listing_of(&names.iter().map(String::as_str).collect::<Vec<_>>());
        let (name, parts) = gguf_parts("r/x", "IQ2_XXS", &list, None).unwrap();
        assert_eq!(parts[5], "DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf");
        assert!(parts.iter().all(|p| list.contains_key(p)));
        assert_eq!(
            shared_part_links(&name, &parts),
            vec![(
                format!("{pre}-00006-of-00006.gguf"),
                "../DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf".to_string()
            )]
        );
        // AtomicChat's 1214 builds: every part in the build's folder, the table among them; the
        // DSpark draft and the projector at the top level are not parts.
        let pre = "AD-MXFP4/DeepSeek-V4.1-Flash-1214-AD-MXFP4";
        let mut names: Vec<String> = (1..=10).map(|i| format!("{pre}-{i:05}-of-00010.gguf")).collect();
        names.push("DeepSeek-V4.1-Flash-1214-DSpark.gguf".into());
        names.push("mmproj-DeepSeek-V4.1-Flash-1214-BF16.gguf".into());
        let list = listing_of(&names.iter().map(String::as_str).collect::<Vec<_>>());
        let (name, parts) = gguf_parts("r/x", "AD-MXFP4", &list, None).unwrap();
        assert_eq!(name, format!("{pre}-00001-of-00010.gguf"));
        assert_eq!(parts, names[..10]);
        assert!(shared_part_links(&name, &parts).is_empty());
        // Every part listed: nothing replaced, nothing linked.
        let list = listing_of(&["x-Q4-00001-of-00002.gguf", "x-Q4-00002-of-00002.gguf", "Engram.gguf"]);
        let (name, parts) = gguf_parts("r/x", "Q4", &list, None).unwrap();
        assert_eq!(parts, ["x-Q4-00001-of-00002.gguf", "x-Q4-00002-of-00002.gguf"]);
        assert!(shared_part_links(&name, &parts).is_empty());
    }

    #[cfg(feature = "server")]
    #[test]
    fn setup_offers_gguf_choices_only_for_missing_or_ambiguous_suffixes() {
        let dir = crate::testdir::TestDir::new("hf-gguf-setup");
        let repo = "r/setup";
        let cache = repo_dir(repo, Some(&dir));
        std::fs::create_dir_all(&cache).unwrap();
        for name in ["m-AD-Q4_K.gguf", "m-UD-Q4_K.gguf", "m-Q8_0.gguf"] {
            std::fs::write(cache.join(name), [1; 10]).unwrap();
        }
        cache_only(|| {
            for spec in [repo, "r/setup:Q4_K", "r/setup:Q3"] {
                assert!(plan(spec, Some(&dir)).is_err());
                let SetupPlan::Choose(choices) = setup_plan(spec, Some(&dir)).unwrap() else {
                    panic!("expected choices for {spec}");
                };
                assert_eq!(choices.len(), 3);
                for c in choices {
                    let SetupPlan::Ready(p) = setup_plan(&c.model, Some(&dir)).unwrap() else {
                        panic!("{} must select a file", c.model);
                    };
                    assert_eq!(p.files[0].name, c.file);
                }
            }
            assert!(setup_plan("r/setup/no-file.gguf", Some(&dir)).is_err());
            assert!(setup_plan("r/absent", Some(&dir)).is_err());
        });
    }

    #[test]
    fn gguf_variants_round_trip_parts_and_skip_ambiguous_or_incomplete_files() {
        let dir = crate::testdir::TestDir::new("gguf-variants");
        let a = "model-UD-Q4_K_M-00001-of-00002.gguf";
        let b = "model-UD-Q4_K_M-00002-of-00002.gguf";
        let mut list = listing_of(&[
            a,
            b,
            "mmproj-model-BF16.gguf",
            "mtp-model-F16.gguf",
            "dflash-model-Q4_K.gguf",
            "model-LoRA.gguf",
            "dspark-Q4.gguf",
            "model-IQ1_S-00001-of-00003.gguf",
            "model-AD-Q4_K_M.gguf",
            "model.Q8_0.gguf-00001-of-00002.gguf",
            "model.Q8_0.gguf-00002-of-00002.gguf",
            "a/first-Q3_K.gguf",
            "b/first-Q3_K.gguf",
            "old/model-AD-Q4_K_M.gguf",
            "m-IQ4_XS.gguf",
        ]);
        list.get_mut(a).unwrap().0 = Some(10);
        list.get_mut(b).unwrap().0 = Some(7);
        list.get_mut("m-IQ4_XS.gguf").unwrap().0 = None;
        std::fs::write(dir.join(a), [1; 10]).unwrap();
        let rows = list_ggufs("r/x", &dir, &list);
        assert_eq!(
            rows.iter().map(|r| r.quant.as_str()).collect::<Vec<_>>(),
            ["AD-Q4_K_M", "Q8_0", "UD-Q4_K_M", "IQ4_XS"]
        );
        assert_eq!(rows[0].file, "model-AD-Q4_K_M.gguf");
        assert_eq!(rows[1].parts, 2);
        assert_eq!((rows[2].bytes, rows[2].missing, rows[2].cached), (Some(17), Some(7), false));
        assert_eq!((rows[3].bytes, rows[3].missing), (None, None));
        for row in rows {
            let (name, parts) = gguf_parts("r/x", &row.quant, &list, None).unwrap();
            assert_eq!((name, parts.len()), (row.file, row.parts));
        }
        std::fs::write(dir.join(b), [2; 7]).unwrap();
        let rows = list_ggufs("r/x", &dir, &list);
        assert!(rows[2].cached);
        assert_eq!(rows[2].missing, Some(0));
    }

    #[test]
    fn shared_ngram_part() {
        // ISTA-DASLab's Qwen4-35B-A3B builds: the n-gram table, part 2 of every build, in
        // `ngram/` at two precisions.
        let pre = "Qwen4-35B-A3B-GSQ-RCO-IQ2_S";
        let mut list = listing_of(&[
            "Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf",
            "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf",
            "Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf",
            "Qwen4-35B-A3B-GSQ-RCO-Q2_K_XL-00001-of-00002.gguf",
            "mmproj-Qwen4-35B-A3B-BF16.gguf",
            "ngram/Qwen4-35B-A3B-ngram-BF16.gguf",
            "ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf",
        ]);
        list.get_mut("ngram/Qwen4-35B-A3B-ngram-BF16.gguf").unwrap().0 = Some(40_960_000_000);
        list.get_mut("ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf").unwrap().0 = Some(21_760_000_000);
        for q in ["IQ2_S", "Q2_K_XL", "IQ3_XXS", "IQ3_S"] {
            let (name, parts) = gguf_parts("r/x", q, &list, None).unwrap();
            assert_eq!(name, format!("Qwen4-35B-A3B-GSQ-RCO-{q}-00001-of-00002.gguf"));
            assert_eq!(parts, [name, "ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf".to_string()]);
        }
        for q in ["BF16", "Q8_0"] {
            assert!(gguf_parts("r/x", q, &list, None).is_err());
        }
        let (name, parts) = gguf_parts("r/x", "IQ2_S", &list, None).unwrap();
        // The smaller table unless the other is in the cache already.
        assert_eq!(parts, [name.clone(), "ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf".to_string()]);
        assert_eq!(
            shared_part_links(&name, &parts),
            vec![(
                format!("{pre}-00002-of-00002.gguf"),
                "ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf".to_string()
            )]
        );
        let dir = crate::testdir::path("ngram-part");
        std::fs::create_dir_all(dir.join("ngram")).unwrap();
        list.get_mut("ngram/Qwen4-35B-A3B-ngram-BF16.gguf").unwrap().0 = Some(3);
        std::fs::write(dir.join("ngram/Qwen4-35B-A3B-ngram-BF16.gguf"), b"abc").unwrap();
        let choices = list_ggufs("r/x", &dir, &list);
        assert_eq!(choices.len(), 4);
        assert!(
            choices
                .iter()
                .all(|row| row.parts == 2 && row.bytes == Some(4) && row.missing == Some(1))
        );
        let (_, parts) = gguf_parts("r/x", "IQ2_S", &list, Some(&dir)).unwrap();
        assert_eq!(parts[1], "ngram/Qwen4-35B-A3B-ngram-BF16.gguf");
        std::fs::remove_dir_all(&dir).unwrap();
        // A model in a subfolder links to its table by the path from there.
        let list = listing_of(&["Q2/m-Q2-00001-of-00002.gguf", "Q2/ngram/t-ngram.gguf"]);
        let (name, parts) = gguf_parts("r/x", "Q2", &list, None).unwrap();
        assert_eq!(
            shared_part_links(&name, &parts),
            vec![("Q2/m-Q2-00002-of-00002.gguf".to_string(), "ngram/t-ngram.gguf".to_string())]
        );
    }
}
