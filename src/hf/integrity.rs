//! What is known of the content of a cache file, beyond its size.
//!
//! - The hubs' sums ([`Sum`]): huggingface.co lists the SHA-256 of a file it keeps in LFS and
//!   the git blob SHA-1 of every other file; the mirror lists neither, so a file that comes from
//!   it is checked against huggingface.co's listing of the same repository ([`check_of`]: one
//!   small request per repository, kept for a minute).
//! - The record ([`RECORDS`], a file of the repository's cache folder): a file whose content
//!   was checked against a sum is written down with its size and modification time, so that
//!   "verified" is known later without reading the file again ([`record`], [`recorded`]).
//! - The look at a file that has no record ([`accept`]): the first block and a few blocks spread
//!   over a GGUF or safetensors file must not all be zeros, which is what the downloads that ran
//!   together before they were locked left, and what a file system gives for the blocks it never
//!   wrote. It reads some 130 KB of a file of any size.
//! - The check of the cache against the hub ([`super::verify()`], `oxinfer --verify`).
//! - The wait for a writer that holds no lock ([`settle`]: an older `oxinfer`).

use super::*;
use purecrypto::hash::{Digest, Md5, Sha1, Sha256};
use std::collections::HashMap;
use std::io::{Read, Seek, SeekFrom};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::UNIX_EPOCH;

/// The record of the verified files of a repository's cache folder: a JSON object,
/// `{"version": 1, "files": {NAME: {"size": N, "mtime_ns": T, "sha256" | "git_sha1" | "md5": HEX}}}`.
/// Written whole and renamed into place under its own lock; not a file of the repository.
pub(super) const RECORDS: &str = ".oxinfer-verified";

/// What a hub lists of a file's content.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Sum {
    /// The SHA-256 of the content (a file kept in LFS: the weights).
    Sha256([u8; 32]),
    /// The id of the content as a git blob: the SHA-1 of `blob <length>\0` and the content
    /// (a file kept in git itself: configurations, tokenizers).
    GitSha1([u8; 20]),
    /// The MD5 of the content: what a file's publisher gives beside it, outside a hub (Sber's
    /// CDN for the GigaAM checkpoints, the reference's `_MODEL_HASHES`).
    Md5([u8; 16]),
}

impl Sum {
    /// Its name in a message.
    pub fn kind(&self) -> &'static str {
        match self {
            Sum::Sha256(_) => "sha256",
            Sum::GitSha1(_) => "git sha1",
            Sum::Md5(_) => "md5",
        }
    }

    /// Its key in the record.
    fn key(&self) -> &'static str {
        match self {
            Sum::Sha256(_) => "sha256",
            Sum::GitSha1(_) => "git_sha1",
            Sum::Md5(_) => "md5",
        }
    }

    pub fn hex(&self) -> String {
        let bytes: &[u8] = match self {
            Sum::Sha256(h) => h,
            Sum::GitSha1(h) => h,
            Sum::Md5(h) => h,
        };
        bytes.iter().map(|b| format!("{b:02x}")).collect()
    }
}

/// The `N` bytes given as `2 N` hex digits; None for anything else.
pub(super) fn unhex<const N: usize>(hex: &str) -> Option<[u8; N]> {
    let hex = hex.as_bytes();
    if hex.len() != 2 * N || !hex.iter().all(u8::is_ascii_hexdigit) {
        return None;
    }
    let mut out = [0u8; N];
    for (o, pair) in out.iter_mut().zip(hex.chunks(2)) {
        *o = u8::from_str_radix(std::str::from_utf8(pair).ok()?, 16).ok()?;
    }
    Some(out)
}

/// A hash of either kind under way.
enum Hasher {
    Sha256(Sha256),
    GitSha1(Sha1),
    Md5(Md5),
}

impl Hasher {
    /// For content of `len` bytes, of the kind of `like`.
    fn new(like: &Sum, len: u64) -> Hasher {
        match like {
            Sum::Sha256(_) => Hasher::Sha256(Sha256::new()),
            Sum::GitSha1(_) => {
                let mut h = Sha1::new();
                h.update(format!("blob {len}\0").as_bytes());
                Hasher::GitSha1(h)
            }
            Sum::Md5(_) => Hasher::Md5(Md5::new()),
        }
    }

    fn update(&mut self, b: &[u8]) {
        match self {
            Hasher::Sha256(h) => h.update(b),
            Hasher::GitSha1(h) => h.update(b),
            Hasher::Md5(h) => h.update(b),
        }
    }

    fn sum(self) -> Sum {
        match self {
            Hasher::Sha256(h) => Sum::Sha256(h.finalize()),
            Hasher::GitSha1(h) => Sum::GitSha1(h.finalize()),
            Hasher::Md5(h) => Sum::Md5(h.finalize()),
        }
    }
}

/// The sum of `bytes`, of the kind of `like`.
pub(super) fn sum_of_bytes(bytes: &[u8], like: &Sum) -> Sum {
    let mut h = Hasher::new(like, bytes.len() as u64);
    h.update(bytes);
    h.sum()
}

/// The sum of the file at `path`, of the kind of `like`; `progress(bytes read, of)` is called
/// as it is read.
pub(super) fn sum_of_file(path: &Path, like: &Sum, progress: &mut dyn FnMut(u64, u64)) -> std::io::Result<Sum> {
    hash_file(path, like, progress).map(|(sum, _)| sum)
}

// Also return the metadata of the open file so a later record cannot
// attach this checksum to another file installed at the same path.
fn hash_file(path: &Path, like: &Sum, progress: &mut dyn FnMut(u64, u64)) -> std::io::Result<(Sum, std::fs::Metadata)> {
    let mut f = std::fs::File::open(path)?;
    let md = f.metadata()?;
    let len = md.len();
    let mut h = Hasher::new(like, len);
    let mut buf = vec![0u8; len.clamp(1, 4 << 20) as usize];
    let mut done = 0u64;
    loop {
        let n = match f.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        };
        h.update(&buf[..n]);
        done += n as u64;
        progress(done, len);
    }
    if done != len || !unchanged(&md, path) {
        return Err(std::io::Error::other("file changed during verification; retry the check"));
    }
    Ok((h.sum(), md))
}

fn unchanged(before: &std::fs::Metadata, path: &Path) -> bool {
    let Ok(now) = std::fs::metadata(path) else { return false };
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if (now.dev(), now.ino()) != (before.dev(), before.ino()) {
            return false;
        }
    }
    now.len() == before.len() && now.modified().ok() == before.modified().ok()
}

/// The size and the modification time (nanoseconds since 1970) of the file at `path`.
pub(super) fn stamp(path: &Path) -> Option<(u64, u64)> {
    metadata_stamp(&std::fs::metadata(path).ok()?)
}

fn metadata_stamp(md: &std::fs::Metadata) -> Option<(u64, u64)> {
    if !md.is_file() {
        return None;
    }
    let t = md.modified().ok()?.duration_since(UNIX_EPOCH).ok()?;
    Some((md.len(), u64::try_from(t.as_nanos()).ok()?))
}

type Records = serde_json::Map<String, serde_json::Value>;

/// A record file as it was read: its path, the size and time it had, its records.
type ReadRecords = (PathBuf, (u64, u64), Arc<Records>);

/// The record files read.
static READ: Mutex<Vec<ReadRecords>> = Mutex::new(Vec::new());

/// The records in the file at `path`; none when it is not there or is something else.
fn read_records(path: &Path) -> Records {
    std::fs::read(path)
        .ok()
        .and_then(|b| serde_json::from_slice::<serde_json::Value>(&b).ok())
        .and_then(|mut v| match v["files"].take() {
            serde_json::Value::Object(m) => Some(m),
            _ => None,
        })
        .unwrap_or_default()
}

/// The records of the cache folder `dir`, as they are on disk now (kept between two reads for
/// as long as the file does not change).
fn records(dir: &Path) -> Arc<Records> {
    let path = dir.join(RECORDS);
    let Some(at) = stamp(&path) else {
        return Arc::default();
    };
    let mut read = READ.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((_, _, r)) = read.iter().find(|(p, s, _)| *p == path && *s == at) {
        return r.clone();
    }
    let files = Arc::new(read_records(&path));
    read.retain(|(p, _, _)| *p != path);
    // (A process that loads from very many folders does not keep them all.)
    if read.len() >= 64 {
        read.remove(0);
    }
    read.push((path, at, files.clone()));
    files
}

/// Whether record `e` is of a file with this size and time.
fn is_of(e: &serde_json::Value, at: (u64, u64)) -> bool {
    e["size"].as_u64() == Some(at.0) && e["mtime_ns"].as_u64() == Some(at.1)
}

/// The sum that file `name` of the cache folder `dir` was verified to have, when it has not
/// changed since (same size, same modification time).
pub(super) fn recorded(dir: &Path, name: &str) -> Option<Sum> {
    let at = stamp(&dir.join(name))?;
    let all = records(dir);
    let e = all.get(name).filter(|e| is_of(e, at))?;
    match (e["sha256"].as_str(), e["git_sha1"].as_str(), e["md5"].as_str()) {
        (Some(h), _, _) => unhex(h).map(Sum::Sha256),
        (None, Some(h), _) => unhex(h).map(Sum::GitSha1),
        (None, None, Some(h)) => unhex(h).map(Sum::Md5),
        (None, None, None) => None,
    }
}

/// Another file of the cache folder `dir` than `name` that was verified to have the SHA-256
/// `sum` and has not changed since, of `size` bytes: the same content under another name (a
/// repository of several builds that share parts lists one content under each build's name).
/// The first by name.
pub(super) fn same_content(dir: &Path, name: &str, sum: &Sum, size: u64) -> Option<String> {
    let Sum::Sha256(_) = sum else { return None };
    let hex = sum.hex();
    let all = records(dir);
    let mut names: Vec<&String> = all
        .iter()
        .filter(|(n, e)| n.as_str() != name && e["sha256"].as_str() == Some(hex.as_str()) && e["size"].as_u64() == Some(size))
        .map(|(n, _)| n)
        .collect();
    names.sort();
    names
        .into_iter()
        .find(|n| stamp(&dir.join(n)).is_some_and(|at| is_of(&all[n.as_str()], at)))
        .cloned()
}

/// Rewrites the record of `dir` with `change` applied, under the record's lock; the records of
/// files that are gone or have changed are dropped on the way.
fn rewrite(dir: &Path, change: &dyn Fn(&mut Records)) -> Result<()> {
    let _held = lock::hold(dir, RECORDS, &mut |_| {})?;
    // (Read anew: two writes within one tick of the clock leave a file that looks unchanged.)
    let mut files = read_records(&dir.join(RECORDS));
    change(&mut files);
    files.retain(|name, e| stamp(&dir.join(name)).is_some_and(|at| is_of(e, at)));
    let v = serde_json::json!({"version": 1, "files": files});
    let done = lock::write_atomic(dir, RECORDS, serde_json::to_string_pretty(&v)?.as_bytes());
    let path = dir.join(RECORDS);
    READ.lock().unwrap_or_else(|e| e.into_inner()).retain(|(p, _, _)| *p != path);
    done
}

/// A verification pass can visit hundreds of files. Rewriting the
/// entire record after each one takes quadratic work. Save them together
/// at the end of the pass, checkpointing progress on long checks.
/// As for single files, a read-only cache can be checked without saving.
pub(super) struct Checks<'a> {
    pub dir: &'a Path,
    pending: Vec<(String, std::fs::Metadata, Sum)>,
    last_save: Instant,
}

impl<'a> Checks<'a> {
    pub(super) fn new(dir: &'a Path) -> Self {
        Self {
            dir,
            pending: Vec::new(),
            last_save: Instant::now(),
        }
    }

    pub(super) fn check(&mut self, name: &str, size: u64, want: &Sum, progress: &mut dyn FnMut(u64, u64)) -> Result<Sum> {
        let path = self.dir.join(name);
        let (got, md) = hash_file(&path, want, progress).with_context(|| format!("read {}", path.display()))?;
        if md.len() != size {
            bail!("{} changed size during verification; retry the check", path.display());
        }
        if got == *want {
            self.pending.push((name.to_owned(), md, got));
            if self.last_save.elapsed() >= Duration::from_secs(2) {
                self.save();
            }
        }
        Ok(got)
    }

    fn save(&mut self) {
        if self.pending.is_empty() {
            return;
        }
        // Merge with records from other writers under the usual lock.
        // Re-check each file before replacing any existing record.
        let _ = rewrite(self.dir, &|files| {
            for (name, md, sum) in &self.pending {
                let path = self.dir.join(name);
                if let Some(at) = metadata_stamp(md)
                    && unchanged(md, &path)
                {
                    files.insert(name.clone(), record_value(at, sum));
                    forget_accepted(&path);
                }
            }
        });
        self.pending.clear();
        self.last_save = Instant::now();
    }
}

impl Drop for Checks<'_> {
    fn drop(&mut self) {
        // Keep completed work even if a later file fails or is cancelled.
        self.save();
    }
}

fn record_value(at: (u64, u64), sum: &Sum) -> serde_json::Value {
    serde_json::json!({"size": at.0, "mtime_ns": at.1, sum.key(): sum.hex()})
}

/// Writes down that file `name` of the cache folder `dir`, as it is now, has the sum `sum`.
pub(super) fn record(dir: &Path, name: &str, sum: &Sum) -> Result<()> {
    let at = stamp(&dir.join(name)).with_context(|| format!("{}: not a file", dir.join(name).display()))?;
    let e = record_value(at, sum);
    rewrite(dir, &|files| {
        files.insert(name.to_string(), e.clone());
    })?;
    forget_accepted(&dir.join(name));
    Ok(())
}

/// Drops the record of file `name` of `dir` (it is about to be removed or replaced).
pub(super) fn forget(dir: &Path, name: &str) {
    if records(dir).contains_key(name) {
        let _ = rewrite(dir, &|files| {
            files.remove(name);
        });
    }
    forget_accepted(&dir.join(name));
}

/// How a file's source says its content can be checked.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Check {
    /// Against this sum, which the listing gives.
    Sum(Sum),
    /// Against what huggingface.co lists for the file of that name (a file of the mirror, whose
    /// listing has no sums).
    Hub,
}

/// huggingface.co's listings asked for their sums, by endpoint and repository, with the time
/// each was asked at; None: it gave none.
type HubList = OnceLock<(Instant, Option<Arc<Listing>>)>;
type HubLists = Vec<(String, Arc<HubList>)>;
static HUB_LISTS: Mutex<HubLists> = Mutex::new(Vec::new());

/// huggingface.co's listing of `repo`, for the sums of files that come from the mirror: asked
/// once and kept for as long as a hub that does not answer is left alone (a minute), with the
/// time a load gives to a listing it can do without (5 s). None, with one note, when it gives
/// none (not reachable, or a repository it refuses without a token); None without asking when
/// the client is offline or pinned to the mirror.
fn hub_listing(cfg: &net::Cfg, repo: &str) -> Option<Arc<Listing>> {
    if cfg.offline || is_cache_only() || cfg.hub.or_else(|| hub().ok()) != Some(Hub::Auto) {
        return None;
    }
    let key = format!("{} {repo}", cfg.hf);
    // Share the in-flight lookup for this repository. Neither a cached hit
    // nor a different repository waits for another repository's network I/O.
    let cell = {
        let mut lists = HUB_LISTS.lock().unwrap_or_else(|e| e.into_inner());
        lists.retain(|(_, c)| c.get().is_none_or(|(at, _)| at.elapsed() < cfg.down_for));
        if let Some((_, c)) = lists.iter().find(|(k, _)| *k == key) {
            c.clone()
        } else {
            let c = Arc::new(OnceLock::new());
            lists.push((key, c.clone()));
            c
        }
    };
    let (_, listing) = cell.get_or_init(|| {
        let l = match list_hf(cfg, repo, cfg.check) {
            Ok(l) => Some(Arc::new(l)),
            Err(e) => {
                eprintln!(
                    "note: {} gave no hashes for {repo} ({e:#}); its files from the mirror are checked by size only",
                    cfg.hf
                );
                None
            }
        };
        (Instant::now(), l)
    });
    listing.clone()
}

/// What file `name` of `repo`, of `size` bytes and from `src`, is checked against: the sum its
/// own listing gives, or for a file of the mirror the sum huggingface.co lists for a file of
/// that name and size, with the URL of that file there (where it is fetched when the mirror's
/// copy turns out to be another file). (None, None): nothing to check it against.
pub(super) fn check_of(cfg: &net::Cfg, repo: &str, name: &str, size: Option<u64>, src: &Source) -> (Option<Sum>, Option<String>) {
    let size = match src {
        Source::Url(_, Some(Check::Sum(s))) => return (Some(*s), None),
        Source::Url(_, Some(Check::Hub)) => size,
        Source::Inline(b) => Some(b.len() as u64),
        Source::Url(_, None) | Source::Cached => return (None, None),
    };
    // A mirror supplies URLs without hashes. For the shared pipeline
    // components ask the repository that actually publishes those files.
    use crate::qwen_image::omni;
    let repo = if repo == omni::REPO && omni::BASE_FILES.contains(&name) {
        omni::BASE
    } else {
        repo
    };
    let Some(list) = hub_listing(cfg, repo) else {
        return (None, None);
    };
    match list.get(name) {
        Some((there, Source::Url(url, Some(Check::Sum(s))))) if size.is_some() && *there == size => (Some(*s), Some(url.clone())),
        _ => (None, None),
    }
}

/// A block of a file, as [`sample`] reads it.
const BLOCK: u64 = 4096;
/// How many blocks past the first one [`sample`] reads.
const SAMPLES: u64 = 32;

/// What a look at a few blocks of a file of weights says.
#[derive(Debug, PartialEq, Eq)]
pub(super) enum Sampled {
    /// Nothing against it (or not a kind of file this looks at).
    Fine,
    /// It cannot be the model: what is wrong.
    Zeros(String),
    /// It may be damaged: what was seen.
    Doubt(String),
}

/// Looks at a GGUF or safetensors file for the zeros a damaged download leaves: its first
/// [`BLOCK`] (which holds the magic number of a GGUF file, the header length of a safetensors
/// one: never all zeros in a file a loader takes) and [`SAMPLES`] blocks spread evenly over the
/// rest, the last block of the file among them. A file with a block of zeros here and there is
/// fine (a tensor of zeros, padding); one whose every sampled block is zeros is not, and one that
/// ends in zeros is doubted. Other files, and files too small to say, are [`Sampled::Fine`].
pub(super) fn sample(path: &Path) -> std::io::Result<Sampled> {
    let lower = path.to_string_lossy().to_ascii_lowercase();
    if !(lower.ends_with(".gguf") || lower.ends_with(".safetensors")) {
        return Ok(Sampled::Fine);
    }
    let mut f = std::fs::File::open(path)?;
    let len = f.metadata()?.len();
    let mut buf = vec![0u8; BLOCK as usize];
    let mut zeros = |f: &mut std::fs::File, at: u64| -> std::io::Result<bool> {
        let n = (len - at).min(BLOCK) as usize;
        f.seek(SeekFrom::Start(at))?;
        f.read_exact(&mut buf[..n])?;
        Ok(buf[..n].iter().all(|&b| b == 0))
    };
    if len == 0 {
        return Ok(Sampled::Fine);
    }
    if zeros(&mut f, 0)? {
        return Ok(Sampled::Zeros(format!("its first {} bytes are zeros", len.min(BLOCK))));
    }
    let blocks = len / BLOCK;
    if blocks < 2 * SAMPLES {
        return Ok(Sampled::Fine);
    }
    // Block 1 to the last whole block, evenly; then the end of the file.
    let mut at: Vec<u64> = (0..SAMPLES - 1).map(|i| (1 + i * (blocks - 2) / (SAMPLES - 1)) * BLOCK).collect();
    at.push(len - BLOCK);
    let mut zero = Vec::with_capacity(at.len());
    for a in &at {
        zero.push(zeros(&mut f, *a)?);
    }
    let count = zero.iter().filter(|z| **z).count();
    if count == zero.len() {
        return Ok(Sampled::Zeros(format!(
            "all {count} blocks of {BLOCK} bytes looked at past its start are zeros"
        )));
    }
    if zero[zero.len() - 3..].iter().all(|z| *z) {
        return Ok(Sampled::Doubt(format!(
            "it ends in zeros (the last 3 of the {} blocks looked at, {count} of them in all)",
            zero.len()
        )));
    }
    Ok(Sampled::Fine)
}

/// A cache file this process took as whole without a record of its content.
struct Accepted {
    at: (u64, u64),
    /// `org/name` and the file's path in it; None for a file with a record.
    of: Option<(String, String)>,
}

static ACCEPTED: Mutex<Option<HashMap<PathBuf, Accepted>>> = Mutex::new(None);

fn forget_accepted(path: &Path) {
    if let Some(m) = ACCEPTED.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
        m.remove(path);
    }
}

/// How to check a file of the cache against the hub, for a message.
fn how_to_verify(repo: &str, name: &str) -> String {
    format!(
        "`oxinfer --model {repo}/{name} --verify` checks it against the hub's hash, `--refetch` in place of `--verify` also fetches it again when it is wrong"
    )
}

/// Takes file `name` of `repo`, in the cache folder `dir` under its final name and of the
/// right size, as whole: a file with a record ([`recorded`]) at once, any other after a look at
/// it ([`sample`]), once per process for a file that does not change. An error when it holds
/// zeros where a model must not; a note when it may be damaged.
pub(super) fn accept(repo: &str, dir: &Path, name: &str) -> Result<()> {
    let path = dir.join(name);
    let Some(at) = stamp(&path) else {
        return Ok(());
    };
    {
        let seen = ACCEPTED.lock().unwrap_or_else(|e| e.into_inner());
        if seen.as_ref().and_then(|m| m.get(&path)).is_some_and(|a| a.at == at) {
            return Ok(());
        }
    }
    let known = recorded(dir, name).is_some();
    if !known {
        // (A file that cannot be read is the loader's to report.)
        match sample(&path).unwrap_or(Sampled::Fine) {
            Sampled::Fine => {}
            Sampled::Zeros(what) => bail!(
                "{}: {what}: a download that went wrong, not the file of {repo}. {}; or delete the file and load again",
                path.display(),
                how_to_verify(repo, name)
            ),
            Sampled::Doubt(what) => eprintln!(
                "note: {}: {what}, and its content was never checked: it may be damaged. {}",
                path.display(),
                how_to_verify(repo, name)
            ),
        }
    }
    let of = (!known).then(|| (repo.to_string(), name.to_string()));
    ACCEPTED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_or_insert_with(HashMap::new)
        .insert(path, Accepted { at, of });
    Ok(())
}

/// For the error text of a load that failed: when it names a file of the cache that this process
/// took as whole without a record of its content (the repository's folder and the file's name
/// are both in the text), what to say of it: the file may be damaged, and how to check it. None
/// when the error names no such file.
pub fn damage_hint(error: &str) -> Option<String> {
    let seen = ACCEPTED.lock().unwrap_or_else(|e| e.into_inner());
    let mut hits: Vec<(&PathBuf, &(String, String))> = seen
        .as_ref()?
        .iter()
        .filter_map(|(path, a)| Some((path, a.of.as_ref()?)))
        .filter(|(path, (repo, name))| {
            let base = name.rsplit('/').next().unwrap_or(name);
            error.contains(&path.display().to_string()) || (error.contains(&repo.replace('/', "--")) && error.contains(base))
        })
        .collect();
    // The longest name: `model.gguf` is also in the text of an error about `old-model.gguf`.
    hits.sort_by_key(|(path, (_, name))| (std::cmp::Reverse(name.len()), (*path).clone()));
    let (path, (repo, name)) = hits.first()?;
    Some(format!(
        "{} is a cached download whose content was never checked against the hub's hash: it may be damaged. {}",
        path.display(),
        how_to_verify(repo, name)
    ))
}

/// A part file older than this is nobody's download in progress.
const RECENT: Duration = Duration::from_secs(60);

/// Waits while a download's part file at `part` is being written by someone who does not hold
/// the file's lock (the caller does): an `oxinfer` older than the lock, which would share the
/// part file with this download and leave a file of zeros. A part file that was last written
/// more than a minute ago is what an interrupted download left, and is not waited for at all;
/// a newer one is looked at twice, `every` apart, and waited for as long as its size or time
/// keeps changing. `waiting(first)` is called each time it has changed; it may unwind.
pub(super) fn settle(part: &Path, every: Duration, waiting: &mut dyn FnMut(bool)) {
    settle_with(part, || std::thread::sleep(every), waiting);
}

/// Let tests advance the writer between two reads of its file metadata.
pub(super) fn settle_with(part: &Path, mut pause: impl FnMut(), waiting: &mut dyn FnMut(bool)) {
    let Some(mut last) = stamp(part) else { return };
    let written = UNIX_EPOCH + Duration::from_nanos(last.1);
    // (A time in the future, as a clock that is off gives: looked at.)
    if written.elapsed().is_ok_and(|age| age > RECENT) {
        return;
    }
    let mut first = true;
    loop {
        pause();
        match stamp(part) {
            Some(now) if now != last => {
                last = now;
                waiting(first);
                first = false;
            }
            _ => return,
        }
    }
}
