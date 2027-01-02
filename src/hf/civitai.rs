//! CivitAI as a source of single files: a LoRA (or any other safetensors file) named by its
//! model and version there instead of a path in a Hugging Face repository.
//!
//! What names a file ([`parse`]):
//!
//! - `civitai:MODEL` (the newest version), `civitai:MODEL@VERSION`, `civitai:@VERSION`;
//! - an AIR, `urn:air:sdxl:lora:civitai:MODEL@VERSION`;
//! - a page or download URL: `https://civitai.com/models/MODEL[/slug][?modelVersionId=VERSION]`,
//!   `https://civitai.com/api/download/models/VERSION`.
//!
//! The version is looked up with CivitAI's public API (`/api/v1/model-versions/VERSION`, or
//! `/api/v1/models/MODEL` for the newest one), its primary safetensors file is fetched into
//! `civitai--MODEL/VERSION/` of the cache and checked against the SHA-256 the API lists. Pickle
//! files (`.pt`, `.ckpt`) are never fetched. What the API said of the version is kept beside the
//! file (`civitai.json`), so a version that is in the cache is served without asking again.
//!
//! Many files are only given to a logged-in account: an API key of the account
//! (civitai.com/user/account) is then sent to CivitAI's own host, and to no other: the download
//! is a redirect to a signed URL of a storage host, which gets no header of ours. The key is the
//! environment's (`CIVITAI_TOKEN`) when it is set, else the one a server was given by an admin
//! ([`set_stored_key`]: docs/server.md, "The CivitAI API key"), as the Hugging Face token is.

use super::{Check, Source, Sum, fetch_file, integrity, net, refuse_cache_only};
use anyhow::{Context, Result, anyhow, bail};
use std::path::{Path, PathBuf};

/// CivitAI's API and download host.
const HOST: &str = "https://civitai.com";
/// The hosts whose page URLs name a model (the same catalog under each).
const PAGE_HOSTS: [&str; 3] = ["civitai.com", "civitai.green", "civitai.red"];
/// What the API said of a version, beside its file.
const NOTE: &str = "civitai.json";
/// The variables read for the account's API key, in this order.
const TOKEN_VARS: [&str; 3] = ["CIVITAI_TOKEN", "CIVITAI_API_TOKEN", "CIVITAI_API_KEY"];

#[cfg(test)]
thread_local! {
    /// This thread's stand-in for [`HOST`] (tests: a local server), and for the API key when
    /// the test gives one (else the environment's or the stored one, as outside tests).
    static TEST: std::cell::RefCell<Option<(String, Option<Option<String>>)>> = const { std::cell::RefCell::new(None) };
}

/// Runs `f` with `host` in place of CivitAI and `token` as the account's key.
#[cfg(test)]
pub(crate) fn with_host<T>(host: &str, token: Option<&str>, f: impl FnOnce() -> T) -> T {
    with_test(Some((host.to_string(), Some(token.map(str::to_string)))), f)
}

/// Runs `f` with `host` in place of CivitAI, the key being the one this process has.
#[cfg(test)]
pub(crate) fn with_server<T>(host: &str, f: impl FnOnce() -> T) -> T {
    with_test(Some((host.to_string(), None)), f)
}

#[cfg(test)]
fn with_test<T>(to: Option<(String, Option<Option<String>>)>, f: impl FnOnce() -> T) -> T {
    let prev = TEST.with(|t| t.replace(to));
    let r = f();
    TEST.with(|t| *t.borrow_mut() = prev);
    r
}

fn host() -> String {
    #[cfg(test)]
    if let Some((h, _)) = TEST.with(|t| t.borrow().clone()) {
        return h;
    }
    HOST.to_string()
}

/// The key a server holds for this process ([`set_stored_key`]).
static STORED: std::sync::RwLock<Option<String>> = std::sync::RwLock::new(None);

/// Gives the client the API key a server stores (None: it has none), sent with every request to
/// CivitAI from then on unless the environment has one. Called by the server at its start and
/// when the setting changes; the environment is not written.
pub fn set_stored_key(key: Option<String>) {
    *STORED.write().unwrap_or_else(|p| p.into_inner()) = key.filter(|t| !t.is_empty());
}

/// The environment's API key: `CIVITAI_TOKEN`, else `CIVITAI_API_TOKEN`, else `CIVITAI_API_KEY`.
pub fn env_key() -> Option<String> {
    TOKEN_VARS
        .iter()
        .filter_map(|v| std::env::var(v).ok())
        .map(|t| t.trim().to_string())
        .find(|t| !t.is_empty())
}

/// The key sent to CivitAI: the environment's when there is one, else the stored one.
fn token() -> Option<String> {
    #[cfg(test)]
    if let Some((_, Some(t))) = TEST.with(|t| t.borrow().clone()) {
        return t;
    }
    env_key().or_else(|| STORED.read().unwrap_or_else(|p| p.into_inner()).clone())
}

/// Asks CivitAI whose `key` is (`GET /api/v1/me`, with the key and nothing else of this
/// machine), within ten seconds.
pub fn check_key(key: &str) -> super::TokenCheck {
    use super::TokenCheck;
    let cfg = net::cfg();
    if cfg.offline {
        return TokenCheck::Unknown("the hub client is offline".into());
    }
    // (A test that named no server of its own asks none.)
    #[cfg(test)]
    if !host().starts_with("http://127.0.0.1:") {
        return TokenCheck::Unknown("a test asks no server but its own".into());
    }
    let url = format!("{}/api/v1/me", host());
    // (No error below carries the request's headers; the key is taken out all the same.)
    let clean = |e: String| e.replace(key, "[key]");
    let req = match net::request(&cfg, &url, false) {
        Ok(r) => r.header("Authorization", &format!("Bearer {key}")),
        Err(e) => return TokenCheck::Unknown(clean(format!("{e:#}"))),
    };
    match net::send(req, cfg.meta.min(std::time::Duration::from_secs(10))) {
        Ok(r) if r.status == 200 => match serde_json::from_slice::<serde_json::Value>(&r.body) {
            Ok(v) if v.is_object() => {
                let name = v["username"]
                    .as_str()
                    .or_else(|| v["name"].as_str())
                    .map(str::to_string)
                    .or_else(|| v["id"].as_u64().map(|id| format!("user {id}")))
                    .unwrap_or_else(|| "a CivitAI account".into());
                TokenCheck::Account(name.chars().filter(|c| !c.is_control()).take(96).collect())
            }
            _ => TokenCheck::Unknown(format!("{url}: not CivitAI's answer")),
        },
        Ok(r) if r.status == 401 || r.status == 403 => TokenCheck::Refused(r.status),
        Ok(r) => TokenCheck::Unknown(format!("{url}: HTTP {}", r.status)),
        Err(e) => TokenCheck::Unknown(clean(format!("{e:#}"))),
    }
}

/// A file of CivitAI: a model, one of its versions, or both.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Ref {
    pub model: Option<u64>,
    pub version: Option<u64>,
}

fn id(s: &str) -> Option<u64> {
    (!s.is_empty() && s.len() <= 18 && s.bytes().all(|b| b.is_ascii_digit()))
        .then(|| s.parse().ok())
        .flatten()
}

/// `MODEL`, `MODEL@VERSION` or `@VERSION`.
fn ids(s: &str) -> Option<Ref> {
    let r = match s.split_once('@') {
        Some(("", v)) => Ref {
            model: None,
            version: Some(id(v)?),
        },
        Some((m, v)) => Ref {
            model: Some(id(m)?),
            version: Some(id(v)?),
        },
        None => Ref {
            model: Some(id(s)?),
            version: None,
        },
    };
    Some(r)
}

/// The leading digits of `s` (an id followed by a slug, a query or a file format).
fn leading_id(s: &str) -> Option<u64> {
    let n = s.bytes().take_while(u8::is_ascii_digit).count();
    id(&s[..n])
}

/// The CivitAI file `spec` names; None when it is not one of the forms of the module's note.
pub(crate) fn parse(spec: &str) -> Option<Ref> {
    let spec = spec.trim();
    let lower = spec.to_ascii_lowercase();
    if let Some(rest) = lower.strip_prefix("civitai:") {
        return ids(rest);
    }
    if lower.starts_with("urn:air:") {
        // urn:air:{ecosystem}:{type}:civitai:{model}@{version}[:layer][.format]
        let rest = &lower[lower.find(":civitai:")? + ":civitai:".len()..];
        let model = leading_id(rest)?;
        let version = rest.split_once('@').and_then(|(_, v)| leading_id(v));
        return Some(Ref {
            model: Some(model),
            version,
        });
    }
    let rest = lower.strip_prefix("https://").or_else(|| lower.strip_prefix("http://"))?;
    let (site, path) = rest.split_once('/')?;
    if !PAGE_HOSTS.contains(&site.strip_prefix("www.").unwrap_or(site)) {
        return None;
    }
    let (path, query) = path.split_once('?').unwrap_or((path, ""));
    let query = query.split('#').next().unwrap_or("");
    let path = path.strip_prefix("api/v1/").unwrap_or(path);
    if let Some(v) = path
        .strip_prefix("api/download/models/")
        .or_else(|| path.strip_prefix("model-versions/"))
    {
        return Some(Ref {
            model: None,
            version: Some(leading_id(v)?),
        });
    }
    let model = leading_id(path.strip_prefix("models/")?)?;
    let version = query
        .split('&')
        .find_map(|kv| kv.strip_prefix("modelversionid="))
        .and_then(leading_id);
    Some(Ref {
        model: Some(model),
        version,
    })
}

/// Whether `url` is one of CivitAI's own host (the only one the account's key is sent to).
fn is_civitai(url: &str) -> bool {
    url.strip_prefix(&host())
        .is_some_and(|rest| rest.starts_with('/') || rest.is_empty())
}

/// `request` with the account's key, for a URL of CivitAI's own host.
pub(super) fn authorize(request: rsurl::Request, url: &str) -> rsurl::Request {
    match token() {
        Some(t) if is_civitai(url) => request.header("Authorization", &format!("Bearer {t}")),
        _ => request,
    }
}

/// What a refused download (401, 403) of `what` says, when `url` is CivitAI's.
pub(super) fn denied(what: &str, url: &str, code: u16) -> Option<String> {
    if !is_civitai(url) {
        return None;
    }
    const WHERE: &str = "on a server, an admin sets it for every member of the cluster in the web GUI under Server > API keys \
                         (CivitAI API key; PUT /v1/settings/civitai-key); else set CIVITAI_TOKEN in the environment";
    Some(if token().is_none() {
        format!(
            "{what}: CivitAI gives this file to a logged-in account only (HTTP {code}, no API key was sent). Create a key at \
             civitai.com/user/account and give it: {WHERE}"
        )
    } else {
        format!(
            "{what}: CivitAI refused the download (HTTP {code}, an API key was sent): the key is wrong or revoked, or the \
             file is not available to its account (early access, or content the account does not show). The key: {WHERE}"
        )
    })
}

/// One version as the API describes it: what is kept in [`NOTE`].
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
struct Version {
    model: u64,
    version: u64,
    /// The model's name and kind (`LORA`, `LoCon`, `DoRA`, `Checkpoint`, `TextualInversion`, ...).
    name: String,
    kind: String,
    version_name: String,
    /// `SD 1.5`, `SDXL 1.0`, `Illustrious`, `Pony`, `Flux.1 D`, ...
    base: String,
    /// The words its author says a prompt needs.
    words: Vec<String>,
    file: String,
    /// 64 hex digits, lowercase; empty when the API lists none.
    sha256: String,
    url: String,
}

impl Version {
    /// From the API's object for a version (`model` as the caller knows it, when the object
    /// does not say: a version inside a model's answer).
    fn of(v: &serde_json::Value, model: Option<(u64, &str, &str)>) -> Result<Self> {
        let version = v["id"].as_u64().context("CivitAI: an answer without a version id")?;
        let what = format!("civitai:@{version}");
        let (model_id, name, kind) = match model {
            Some(m) => m,
            None => (
                v["modelId"].as_u64().with_context(|| format!("{what}: no model id"))?,
                v["model"]["name"].as_str().unwrap_or(""),
                v["model"]["type"].as_str().unwrap_or(""),
            ),
        };
        if let Some(how) = v["usageControl"].as_str()
            && !how.eq_ignore_ascii_case("Download")
        {
            bail!("{what} ({name}): CivitAI does not offer this version for download (its author allows {how} only)");
        }
        let files = v["files"].as_array().map(Vec::as_slice).unwrap_or(&[]);
        let safetensors = |f: &&serde_json::Value| {
            f["name"].as_str().is_some_and(|n| n.to_ascii_lowercase().ends_with(".safetensors"))
                && f["type"].as_str().is_none_or(|t| matches!(t, "Model" | "Pruned Model"))
        };
        let file = files
            .iter()
            .filter(safetensors)
            .find(|f| f["primary"] == true)
            .or_else(|| files.iter().find(safetensors))
            .with_context(|| {
                format!(
                    "{what} ({name}): no safetensors file in this version (it has {}); pickle files are not read",
                    files.iter().filter_map(|f| f["name"].as_str()).collect::<Vec<_>>().join(", ")
                )
            })?;
        let file_name = file["name"].as_str().unwrap_or_default();
        // A name of the API's, used as a file of the cache: one plain component.
        let plain = {
            let mut c = Path::new(file_name).components();
            matches!((c.next(), c.next()), (Some(std::path::Component::Normal(_)), None)) && !file_name.contains('\\')
        };
        if !plain || file_name == NOTE {
            bail!("{what}: refusing the file name {file_name:?}");
        }
        let sha256 = file["hashes"]["SHA256"].as_str().unwrap_or("").to_ascii_lowercase();
        let url = match file["downloadUrl"].as_str() {
            Some(u) if !u.is_empty() => u.to_string(),
            _ => format!("{}/api/download/models/{version}", host()),
        };
        Ok(Self {
            model: model_id,
            version,
            name: name.to_string(),
            kind: kind.to_string(),
            version_name: v["name"].as_str().unwrap_or("").to_string(),
            base: v["baseModel"].as_str().unwrap_or("").to_string(),
            words: v["trainedWords"]
                .as_array()
                .map(|w| w.iter().filter_map(|s| s.as_str()).map(str::to_string).collect())
                .unwrap_or_default(),
            file: file_name.to_string(),
            sha256: if integrity::unhex::<32>(&sha256).is_some() {
                sha256
            } else {
                String::new()
            },
            url,
        })
    }

    /// One line for the log: what the file is and the words it wants in a prompt.
    fn describe(&self) -> String {
        let mut s = format!("civitai:{}@{}: {}", self.model, self.version, self.name);
        if !self.version_name.is_empty() {
            s.push_str(&format!(" ({})", self.version_name));
        }
        match (self.kind.is_empty(), self.base.is_empty()) {
            (false, false) => s.push_str(&format!(", {} for {}", self.kind, self.base)),
            (false, true) => s.push_str(&format!(", {}", self.kind)),
            (true, false) => s.push_str(&format!(", for {}", self.base)),
            (true, true) => {}
        }
        if !self.words.is_empty() {
            s.push_str(&format!("; trigger words: {}", self.words.join(", ")));
        }
        s
    }
}

/// An API answer: the JSON of `path`, or an error that is [`net::is_unreachable`] when CivitAI
/// did not answer (as opposed to answering "no").
fn api(what: &str, path: &str) -> Result<serde_json::Value> {
    let cfg = net::cfg();
    let url = format!("{}{path}", host());
    let resp = net::send(authorize(net::request(&cfg, &url, false)?, &url), cfg.meta).with_context(|| url.clone())?;
    match resp.status {
        200 => serde_json::from_slice(&resp.body).map_err(|e| net::unreachable(format!("{url}: not CivitAI's answer ({e})"))),
        401 | 403 => bail!(
            "{}",
            denied(what, &url, resp.status).unwrap_or_else(|| format!("{url}: HTTP {}", resp.status))
        ),
        404 => bail!("{what}: not found on CivitAI"),
        s if s == 429 || s >= 500 => Err(net::unreachable(format!("{url}: HTTP {s}"))),
        s => bail!("{url}: HTTP {s}"),
    }
}

/// Asks CivitAI for the version `r` names.
fn lookup(r: Ref) -> Result<Version> {
    match r {
        Ref { version: Some(v), model } => {
            let what = format!("civitai:{}@{v}", model.map(|m| m.to_string()).unwrap_or_default());
            let got = Version::of(&api(&what, &format!("/api/v1/model-versions/{v}"))?, None)?;
            if let Some(m) = model
                && m != got.model
            {
                bail!("{what}: version {v} is of model {} ({}), not of model {m}", got.model, got.name);
            }
            Ok(got)
        }
        Ref {
            model: Some(m),
            version: None,
        } => {
            let what = format!("civitai:{m}");
            let got = api(&what, &format!("/api/v1/models/{m}"))?;
            let (name, kind) = (got["name"].as_str().unwrap_or(""), got["type"].as_str().unwrap_or(""));
            // (Newest first.)
            let newest = got["modelVersions"]
                .as_array()
                .and_then(|v| v.first())
                .with_context(|| format!("{what} ({name}): no published version"))?;
            Version::of(newest, Some((m, name, kind)))
        }
        Ref {
            model: None,
            version: None,
        } => bail!("a CivitAI file is named by its model or its version"),
    }
}

/// The folder of a model's versions in the cache.
fn model_dir(model: u64, cache_dir: Option<&Path>) -> PathBuf {
    super::repo_dir(&format!("civitai/{model}"), cache_dir)
}

/// A version whose file is whole in the cache, from the note beside it.
fn cached_version(dir: &Path, version: u64) -> Option<Version> {
    let v: Version = serde_json::from_slice(&std::fs::read(dir.join(version.to_string()).join(NOTE)).ok()?).ok()?;
    let file = dir.join(version.to_string()).join(&v.file);
    (v.version == version && std::fs::metadata(file).is_ok_and(|m| m.len() > 0)).then_some(v)
}

/// The versions of the cache that `r` may mean, newest first: the one it names, or every one of
/// its model; for a version named alone, the folders of all models are looked through.
fn cached(r: Ref, cache_dir: Option<&Path>) -> Vec<(PathBuf, Version)> {
    let versions_of = |dir: PathBuf| -> Vec<(PathBuf, Version)> {
        let mut found: Vec<Version> = match r.version {
            Some(v) => cached_version(&dir, v).into_iter().collect(),
            None => std::fs::read_dir(&dir)
                .into_iter()
                .flatten()
                .flatten()
                .filter_map(|e| id(e.file_name().to_str()?))
                .filter_map(|v| cached_version(&dir, v))
                .collect(),
        };
        found.sort_by_key(|v| std::cmp::Reverse(v.version));
        found.into_iter().map(|v| (dir.clone(), v)).collect()
    };
    match r.model {
        Some(m) => versions_of(model_dir(m, cache_dir)),
        None => {
            let root = cache_dir.map(Path::to_path_buf).unwrap_or_else(super::cache_root);
            std::fs::read_dir(root)
                .into_iter()
                .flatten()
                .flatten()
                .filter(|e| e.file_name().to_str().is_some_and(|n| n.starts_with("civitai--")))
                .flat_map(|e| versions_of(e.path()))
                .collect()
        }
    }
}

/// The file `r` names, fetched into the cache when it is not there.
pub(crate) fn resolve(spec: &str, r: Ref, cache_dir: Option<&Path>) -> Result<PathBuf> {
    let path_of = |dir: &Path, v: &Version| dir.join(v.version.to_string()).join(&v.file);
    let there = cached(r, cache_dir);
    // A version named and in the cache is that file whatever CivitAI says today; a model named
    // alone means its newest version, which only CivitAI knows.
    if let (Some(_), Some((dir, v))) = (r.version, there.first()) {
        return Ok(path_of(dir, v));
    }
    let offline = net::cfg().offline;
    let asked = if offline {
        Err(anyhow!("the client is offline"))
    } else {
        refuse_cache_only(spec).and_then(|()| lookup(r))
    };
    let v = match asked {
        Ok(v) => v,
        // No answer (or none allowed): the newest version the cache has.
        Err(e) if offline || super::is_cache_only() || net::is_unreachable(&e) => match there.first() {
            Some((dir, v)) => {
                if !offline && !super::is_cache_only() {
                    eprintln!("note: CivitAI did not answer ({e:#}); using version {} of the cache", v.version);
                }
                return Ok(path_of(dir, v));
            }
            None => return Err(e.context(format!("{spec}: not in the cache"))),
        },
        Err(e) => return Err(e),
    };
    let dir = model_dir(v.model, cache_dir);
    let label = format!("civitai/{}", v.model);
    let name = format!("{}/{}", v.version, v.file);
    let check = integrity::unhex::<32>(&v.sha256).map(|h| Check::Sum(Sum::Sha256(h)));
    eprintln!("[{}]", v.describe());
    fetch_file(&label, &dir, &name, None, &Source::Url(v.url.clone(), check), 1, 1)?;
    // (After the file: a note says its file is whole.)
    let note = serde_json::to_vec_pretty(&v)?;
    super::lock::write_atomic(&dir, &format!("{}/{NOTE}", v.version), &note)?;
    Ok(path_of(&dir, &v))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn r(model: Option<u64>, version: Option<u64>) -> Option<Ref> {
        Some(Ref { model, version })
    }

    #[test]
    fn the_forms_that_name_a_file() {
        assert_eq!(parse("civitai:1060551"), r(Some(1060551), None));
        assert_eq!(parse("CivitAI:1060551@2211883"), r(Some(1060551), Some(2211883)));
        assert_eq!(parse("civitai:@2211883"), r(None, Some(2211883)));
        assert_eq!(parse("urn:air:sdxl:lora:civitai:1060551@2211883"), r(Some(1060551), Some(2211883)));
        assert_eq!(parse("urn:air:sd1:lora:civitai:12345"), r(Some(12345), None));
        assert_eq!(
            parse("urn:air:sdxl:lora:civitai:1060551@2211883.safetensors"),
            r(Some(1060551), Some(2211883))
        );
        assert_eq!(parse("https://civitai.com/models/1060551"), r(Some(1060551), None));
        assert_eq!(
            parse("https://civitai.com/models/1060551/illustrious-style-pack"),
            r(Some(1060551), None)
        );
        assert_eq!(
            parse("https://civitai.com/models/1060551/illustrious-style-pack?modelVersionId=2211883"),
            r(Some(1060551), Some(2211883))
        );
        assert_eq!(
            parse("https://www.civitai.red/models/7?a=b&modelVersionId=9#x"),
            r(Some(7), Some(9))
        );
        assert_eq!(
            parse("https://civitai.com/api/download/models/2211883?type=Model&format=SafeTensor"),
            r(None, Some(2211883))
        );
        assert_eq!(parse("https://civitai.com/api/v1/model-versions/2211883"), r(None, Some(2211883)));
        for not in [
            "civitai",
            "civitai:",
            "civitai:abc",
            "civitai:12@",
            "civitai:1@2@3",
            "civitai/123/x.safetensors",
            "org/name/file.safetensors",
            "https://example.com/models/12",
            "https://civitai.com/user/someone",
            "urn:air:sdxl:lora:huggingface:org/name",
            "C:\\loras\\x.safetensors",
        ] {
            assert_eq!(parse(not), None, "{not}");
        }
    }

    fn version_json() -> serde_json::Value {
        serde_json::json!({
            "id": 9, "modelId": 7, "name": "v2", "baseModel": "Illustrious", "trainedWords": ["ink", "wash"],
            "usageControl": "Download", "model": {"name": "Ink", "type": "LORA"},
            "files": [
                {"name": "train.zip", "type": "Training Data", "downloadUrl": "https://civitai.com/api/download/models/9?type=Training%20Data"},
                {"name": "ink.pt", "type": "Model", "primary": false},
                {"name": "ink-full.safetensors", "type": "Model", "hashes": {"SHA256": "00"}},
                {"name": "ink.safetensors", "type": "Model", "primary": true,
                 "hashes": {"SHA256": "42BA94DF20CC0F4E6DF46E3C294587A2F8CF133BF0134185884EE1C9C5E108C4"},
                 "downloadUrl": "https://civitai.com/api/download/models/9"}
            ]
        })
    }

    #[test]
    fn the_primary_safetensors_file_of_a_version() {
        let v = Version::of(&version_json(), None).unwrap();
        assert_eq!((v.model, v.version, v.file.as_str()), (7, 9, "ink.safetensors"));
        assert_eq!(v.sha256, "42ba94df20cc0f4e6df46e3c294587a2f8cf133bf0134185884ee1c9c5e108c4");
        assert_eq!(v.url, "https://civitai.com/api/download/models/9");
        assert_eq!(
            v.describe(),
            "civitai:7@9: Ink (v2), LORA for Illustrious; trigger words: ink, wash"
        );

        // Without a primary one, the first; a sum that is not one is no sum.
        let mut j = version_json();
        j["files"].as_array_mut().unwrap().pop();
        let v = Version::of(&j, None).unwrap();
        assert_eq!((v.file.as_str(), v.sha256.as_str()), ("ink-full.safetensors", ""));
        assert_eq!(v.url, "https://civitai.com/api/download/models/9");

        // Pickle alone, a version not offered for download, a name that is a path: refused.
        j["files"].as_array_mut().unwrap().pop();
        let e = Version::of(&j, None).unwrap_err().to_string();
        assert!(e.contains("no safetensors file") && e.contains("ink.pt"), "{e}");
        let mut j = version_json();
        j["usageControl"] = "Generation".into();
        assert!(Version::of(&j, None).unwrap_err().to_string().contains("Generation"));
        for bad in ["../ink.safetensors", "a/ink.safetensors", "a\\ink.safetensors"] {
            let mut j = version_json();
            j["files"][3]["name"] = bad.into();
            assert!(Version::of(&j, None).unwrap_err().to_string().contains("refusing"), "{bad}");
        }
    }
}
