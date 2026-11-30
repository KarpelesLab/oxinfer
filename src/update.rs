//! Self-update from the project's GitHub releases (`oxinfer --check-update`, `oxinfer --update`,
//! and `--auto-update` in front of any other command).
//!
//! The latest release is read from the GitHub API, its archive for this platform downloaded
//! (the names `release-binaries.yml` gives them), unpacked in memory (gzip with `compcol`, the
//! tar or zip container with `fstool`), and the running executable replaced by the new one.
//!
//! When the latest release has no archive for this platform yet (the binaries are built and
//! attached after the release is published, some platforms later than others), the newest
//! release that has one is taken in its place ([`latest_from`]).
//!
//! What vouches for the download is GitHub over TLS and the size the API lists: the releases
//! are not signed, and the asset's SHA-256 digest is not checked.

use anyhow::{Context, Result, anyhow, bail};
use std::path::{Path, PathBuf};

/// The repository whose releases carry the binaries.
pub const REPO: &str = "KarpelesLab/oxinfer";

/// The version this binary was built from.
pub const CURRENT: &str = env!("CARGO_PKG_VERSION");

/// The suffix of this platform's release archive (`oxinfer-<tag>-<suffix>.tar.gz` / `.zip`), or
/// None where no binary is published.
pub fn platform_suffix() -> Option<&'static str> {
    if cfg!(all(target_os = "fullrust", target_arch = "x86_64")) {
        Some("linux-x86_64-static")
    } else if cfg!(all(target_os = "fullrust", target_arch = "aarch64")) {
        Some("linux-aarch64-static")
    } else if cfg!(all(target_os = "linux", target_arch = "x86_64", target_env = "gnu")) {
        Some("linux-x86_64")
    } else if cfg!(all(target_os = "linux", target_arch = "aarch64", target_env = "gnu")) {
        Some("linux-aarch64")
    } else if cfg!(all(target_os = "windows", target_arch = "x86_64")) {
        Some("windows-x86_64")
    } else if cfg!(all(target_os = "windows", target_arch = "aarch64")) {
        Some("windows-aarch64")
    } else if cfg!(target_os = "macos") {
        Some("macos-universal")
    } else {
        None
    }
}

/// One file attached to a release.
#[derive(Clone, Debug, serde::Deserialize, serde::Serialize)]
pub struct Asset {
    pub name: String,
    pub browser_download_url: String,
    pub size: u64,
    /// `sha256:<hex>`, when GitHub reports it.
    #[serde(default)]
    pub digest: Option<String>,
}

/// A release as the GitHub API describes it.
#[derive(Clone, Debug, serde::Deserialize, serde::Serialize)]
pub struct Release {
    pub tag_name: String,
    #[serde(default)]
    pub html_url: String,
    #[serde(default)]
    pub assets: Vec<Asset>,
    #[serde(default)]
    pub draft: bool,
    #[serde(default)]
    pub prerelease: bool,
    /// Set by [`latest_from`] when this is not the latest release but the newest one with a
    /// binary for this platform: the tag of the latest, whose binary is not attached (yet).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pending: Option<String>,
}

impl Release {
    /// The release's version without its `v`.
    pub fn version(&self) -> &str {
        self.tag_name.strip_prefix('v').unwrap_or(&self.tag_name)
    }
    /// Whether it is newer than the running binary.
    pub fn is_newer(&self) -> bool {
        newer(self.version(), CURRENT)
    }
    /// This platform's archive.
    pub fn asset(&self) -> Option<&Asset> {
        let suffix = platform_suffix()?;
        let stem = format!("oxinfer-{}-{suffix}", self.tag_name);
        self.assets
            .iter()
            .find(|a| a.name == format!("{stem}.tar.gz") || a.name == format!("{stem}.zip"))
    }
}

/// The numeric fields of a version (`0.0.9`, `1.2.0-rc1` -> `[1, 2, 0]`).
fn fields(v: &str) -> Vec<u64> {
    v.split(['-', '+'])
        .next()
        .unwrap_or("")
        .split('.')
        .map(|f| f.parse().unwrap_or(0))
        .collect()
}

/// Whether version `a` is newer than `b` (numeric fields compared in order; a pre-release
/// suffix is ignored).
pub fn newer(a: &str, b: &str) -> bool {
    let (a, b) = (fields(a), fields(b));
    for i in 0..a.len().max(b.len()) {
        let (x, y) = (a.get(i).copied().unwrap_or(0), b.get(i).copied().unwrap_or(0));
        if x != y {
            return x > y;
        }
    }
    false
}

/// The environment variable that replaces the GitHub API as the source of the latest release:
/// a JSON file or an `http(s)://` URL in the API's shape (`tag_name`, `html_url`, `assets`), for
/// tests and mirrors.
pub const FEED_ENV: &str = "OXINFER_UPDATE_FEED";

/// The releases looked at for a binary when the latest has none for this platform.
const HISTORY: usize = 15;

/// The release to install when `latest` has no binary for this platform: the first of `list`
/// (newest first, as GitHub lists them) that is published, has one, is older than `latest` and
/// not older than `current` (an update never goes back). Its `pending` names `latest`.
fn fallback(latest: &Release, list: Vec<Release>, current: &str) -> Option<Release> {
    let mut rel = list.into_iter().find(|r| {
        !r.draft && !r.prerelease && r.asset().is_some() && newer(latest.version(), r.version()) && !newer(current, r.version())
    })?;
    rel.pending = Some(latest.tag_name.clone());
    Some(rel)
}

/// The latest published release that has a binary for this platform (`GET
/// /repos/<repo>/releases/latest`, then the list of releases when that one has none yet;
/// unauthenticated: GitHub allows 60 such requests an hour per address), or what
/// `$OXINFER_UPDATE_FEED` names.
pub fn latest() -> Result<Release> {
    latest_from(None)
}

/// [`latest`] from `feed` (a JSON file or an `http(s)://` URL, see [`FEED_ENV`]) when given,
/// else `$OXINFER_UPDATE_FEED`, else the GitHub API. The request is an anonymous GET: no token,
/// no cookie, nothing about this machine but what any HTTP request shows.
///
/// A release is published before its binaries are attached. When the latest has no archive for
/// this platform, the newest earlier release that has one is returned in its place, its
/// [`Release::pending`] naming the latest; when there is none (or it would be older than this
/// binary), the latest is returned as it is. A feed may be a JSON array of releases, newest
/// first, to the same effect.
pub fn latest_from(feed: Option<&str>) -> Result<Release> {
    let env = std::env::var(FEED_ENV).ok().filter(|f| !f.is_empty());
    let (url, body) = match feed.filter(|f| !f.is_empty()).or(env.as_deref()) {
        Some(f) if f.starts_with("http://") || f.starts_with("https://") => (
            f.to_string(),
            crate::hf::http_get(f).with_context(|| format!("read the release feed {f}"))?,
        ),
        Some(f) => (
            f.to_string(),
            std::fs::read(f).with_context(|| format!("read the release feed {f}"))?,
        ),
        None => {
            let url = format!("https://api.github.com/repos/{REPO}/releases/latest");
            let body = crate::hf::http_get(&url).context("ask GitHub for the latest release")?;
            (url, body)
        }
    };
    let value: serde_json::Value = serde_json::from_slice(&body).with_context(|| format!("parse {url}"))?;
    let (rel, list) = if value.is_array() {
        let list: Vec<Release> = serde_json::from_value(value).with_context(|| format!("parse {url}"))?;
        let first = list.iter().find(|r| !r.draft && !r.prerelease).cloned();
        (first.with_context(|| format!("{url}: no published release"))?, Some(list))
    } else {
        (serde_json::from_value(value).with_context(|| format!("parse {url}"))?, None)
    };
    if platform_suffix().is_none() || rel.asset().is_some() {
        return Ok(rel);
    }
    // No binary for this platform in the latest: the releases before it. A failure here leaves
    // the latest, reported as having no binary.
    let list = match list {
        Some(l) => l,
        None if url.starts_with(&format!("https://api.github.com/repos/{REPO}/")) => {
            let url = format!("https://api.github.com/repos/{REPO}/releases?per_page={HISTORY}");
            crate::hf::http_get(&url)
                .ok()
                .and_then(|b| serde_json::from_slice(&b).ok())
                .unwrap_or_default()
        }
        None => Vec::new(),
    };
    Ok(fallback(&rel, list, CURRENT).unwrap_or(rel))
}

/// The `oxinfer` executable inside a release archive (`name`: the asset's file name).
pub fn unpack(name: &str, archive: Vec<u8>) -> Result<Vec<u8>> {
    let (container, member) = if name.ends_with(".zip") {
        (archive, "/oxinfer.exe")
    } else if name.ends_with(".tar.gz") {
        // A binary of a few hundred MB at most: a cap against a hostile archive.
        let tar =
            compcol::vec::decompress_to_vec_capped::<compcol::gzip::Gzip>(&archive, 2 << 30).map_err(|e| anyhow!("{name}: gzip: {e:?}"))?;
        (tar, "/oxinfer")
    } else {
        bail!("{name}: neither a .tar.gz nor a .zip");
    };
    let mut image = fstool::memconv::MemImage::open(container).map_err(|e| anyhow!("{name}: {e}"))?;
    let bin = image
        .read_file(member)
        .map_err(|e| anyhow!("{name}: no {member} in the archive ({e})"))?;
    if bin.is_empty() {
        bail!("{name}: {member} is empty");
    }
    Ok(bin)
}

/// Puts `bin` in the place of the executable at `exe`: written beside it, then swapped in by
/// renames, so an interrupted update leaves the old binary. The previous one is removed where
/// the OS allows it; on Windows, where a running program cannot be deleted, it stays as a hidden
/// `<name>.old` that the next start deletes ([`remove_previous`]).
pub fn replace_executable(exe: &Path, bin: &[u8]) -> Result<()> {
    let dir = exe.parent().context("the executable has no directory")?;
    let name = exe.file_name().context("the executable has no name")?.to_string_lossy().to_string();
    let (new, old) = (dir.join(format!(".{name}.new")), dir.join(format!("{name}.old")));
    std::fs::write(&new, bin).with_context(|| format!("write {} (is the directory writable?)", new.display()))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&new, std::fs::Permissions::from_mode(0o755))?;
    }
    // fullrust (libc-free Linux, not in the `unix` family) has no `PermissionsExt`: the mode
    // can only be copied, from the binary being replaced.
    #[cfg(target_os = "fullrust")]
    std::fs::set_permissions(&new, std::fs::metadata(exe)?.permissions())?;
    let _ = std::fs::remove_file(&old);
    let swap = std::fs::rename(exe, &old).and_then(|()| {
        std::fs::rename(&new, exe).inspect_err(|_| {
            // Put the old one back.
            let _ = std::fs::rename(&old, exe);
        })
    });
    if let Err(e) = swap {
        let _ = std::fs::remove_file(&new);
        return Err(e).with_context(|| format!("replace {}", exe.display()));
    }
    // Windows cannot delete a program that is running: the old one stays, hidden, until the
    // next start removes it ([`remove_previous`]).
    if std::fs::remove_file(&old).is_err() {
        hide(&old);
    }
    Ok(())
}

/// The name a replaced executable keeps while it cannot be deleted: `<name>.old` beside it.
fn previous(exe: &Path) -> Option<PathBuf> {
    let name = exe.file_name()?.to_string_lossy().to_string();
    Some(exe.parent()?.join(format!("{name}.old")))
}

/// Deletes the executable a previous update replaced, if it was left behind (on Windows, where
/// it was still running then). Called at every start; silent when there is nothing to do or the
/// file is still in use.
pub fn remove_previous() {
    let old = std::env::current_exe().ok().as_deref().and_then(previous);
    if let Some(old) = old.filter(|p| p.is_file()) {
        let _ = std::fs::remove_file(old);
    }
}

/// Marks a file hidden (Windows; a no-op elsewhere).
#[cfg(windows)]
fn hide(path: &Path) {
    use std::os::windows::ffi::OsStrExt;
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn SetFileAttributesW(name: *const u16, attributes: u32) -> i32;
    }
    const FILE_ATTRIBUTE_HIDDEN: u32 = 2;
    let wide: Vec<u16> = path.as_os_str().encode_wide().chain([0]).collect();
    // SAFETY: `wide` is a NUL-terminated UTF-16 path that outlives the call.
    unsafe {
        SetFileAttributesW(wide.as_ptr(), FILE_ATTRIBUTE_HIDDEN);
    }
}

#[cfg(not(windows))]
fn hide(_path: &Path) {}

/// What [`update`] did.
#[derive(Clone, Debug)]
pub enum Outcome {
    /// Already at the latest release (its version).
    UpToDate(String),
    /// Replaced the executable at the path with the version.
    Updated(PathBuf, String),
}

/// Downloads the latest release when it is newer than this binary (or `force`) and replaces the
/// running executable with it. `log` receives progress lines.
pub fn update(force: bool, log: &mut dyn FnMut(&str)) -> Result<Outcome> {
    update_from(None, force, log)
}

/// [`update`] with the release read from `feed` ([`latest_from`]).
pub fn update_from(feed: Option<&str>, force: bool, log: &mut dyn FnMut(&str)) -> Result<Outcome> {
    let rel = latest_from(feed)?;
    if !force && !rel.is_newer() {
        return Ok(Outcome::UpToDate(rel.version().to_string()));
    }
    install(&rel, log)
}

/// Installs `rel` over the running executable.
pub fn install(rel: &Release, log: &mut dyn FnMut(&str)) -> Result<Outcome> {
    let suffix = platform_suffix().context("no binary is published for this platform: build from source")?;
    let asset = rel
        .asset()
        .with_context(|| format!("release {} has no {suffix} archive ({})", rel.tag_name, rel.html_url))?;
    log(&format!("downloading {} ({:.1} MB)", asset.name, asset.size as f64 / 1e6));
    let archive = crate::hf::http_get(&asset.browser_download_url)?;
    if archive.len() as u64 != asset.size {
        bail!("{}: got {} bytes, the release lists {}", asset.name, archive.len(), asset.size);
    }
    let bin = unpack(&asset.name, archive)?;
    let exe = current_exe()?;
    replace_executable(&exe, &bin)?;
    Ok(Outcome::Updated(exe, rel.version().to_string()))
}

fn current_exe() -> Result<PathBuf> {
    std::env::current_exe()
        .and_then(std::fs::canonicalize)
        .context("find the running executable")
}

/// What [`auto_update`] found.
#[derive(Clone, Debug)]
pub enum Auto {
    /// Nothing newer (or the last check is more recent than [`AUTO_INTERVAL`]).
    UpToDate,
    /// Replaced the executable at the path with the version; the running process is the old one.
    Updated(PathBuf, String),
    /// A newer release (its version and page) that could not be installed, and why.
    Available { version: String, url: String, why: String },
}

/// The least time between two checks of [`auto_update`]: GitHub allows 60 unauthenticated
/// requests an hour per address, and a script may start oxinfer far more often.
pub const AUTO_INTERVAL: std::time::Duration = std::time::Duration::from_secs(3600);

/// `--auto-update`: installs the latest release over the running executable when it is newer and
/// the executable can be replaced; reports it otherwise. At most one check per [`AUTO_INTERVAL`]
/// (a stamp file in `stamp_dir`, the cache directory). An error is a failed check (no network,
/// GitHub's rate limit): the caller reports it and carries on.
pub fn auto_update(stamp_dir: &Path, log: &mut dyn FnMut(&str)) -> Result<Auto> {
    let stamp = stamp_dir.join("update-check");
    let recent = std::fs::metadata(&stamp)
        .and_then(|m| m.modified())
        .ok()
        .and_then(|t| t.elapsed().ok())
        .is_some_and(|d| d < AUTO_INTERVAL);
    if recent {
        return Ok(Auto::UpToDate);
    }
    let rel = latest()?;
    // The check is done whatever follows: a release that cannot be installed is reported once
    // per interval, not on every run.
    let _ = std::fs::create_dir_all(stamp_dir).and_then(|()| std::fs::write(&stamp, rel.tag_name.as_bytes()));
    if !rel.is_newer() {
        return Ok(Auto::UpToDate);
    }
    let available = |why: String| Auto::Available {
        version: rel.version().to_string(),
        url: rel.html_url.clone(),
        why,
    };
    // Before the download: is there a binary for this platform, and can this one be replaced?
    if rel.asset().is_none() {
        return Ok(available(match platform_suffix() {
            Some(s) => format!("the release has no {s} binary"),
            None => "no binary is published for this platform".to_string(),
        }));
    }
    if let Err(e) = current_exe().and_then(|exe| replaceable(&exe)) {
        return Ok(available(format!("{e:#}")));
    }
    Ok(match install(&rel, log) {
        Ok(Outcome::Updated(exe, v)) => Auto::Updated(exe, v),
        Ok(Outcome::UpToDate(_)) => Auto::UpToDate,
        Err(e) => available(format!("{e:#}")),
    })
}

/// Why this program cannot replace itself with `rel`'s binary (None: it can): no binary for this
/// platform in the release, or a directory it cannot write to.
pub fn cannot_install(rel: &Release) -> Option<String> {
    if rel.asset().is_none() {
        return Some(match platform_suffix() {
            Some(s) => format!("release {} has no {s} binary", rel.tag_name),
            None => "no binary is published for this platform".to_string(),
        });
    }
    current_exe().and_then(|exe| replaceable(&exe)).err().map(|e| format!("{e:#}"))
}

/// Whether [`replace_executable`] can work on `exe`: a file can be created beside it.
fn replaceable(exe: &Path) -> Result<()> {
    let dir = exe.parent().context("the executable has no directory")?;
    let probe = dir.join(format!(".{}.probe", exe.file_name().unwrap_or_default().to_string_lossy()));
    std::fs::write(&probe, b"").with_context(|| format!("{} is not writable", dir.display()))?;
    let _ = std::fs::remove_file(&probe);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn auto_update_checks_once_per_interval_and_probes_the_directory() {
        let dir = std::env::temp_dir().join(format!("oxinfer-auto-update-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        // A fresh stamp: no request is made.
        std::fs::write(dir.join("update-check"), b"v0").unwrap();
        assert!(matches!(auto_update(&dir, &mut |_| ()).unwrap(), Auto::UpToDate));
        assert!(replaceable(&dir.join("oxinfer")).is_ok());
        assert!(!dir.join(".oxinfer.probe").exists());
        assert!(replaceable(&dir.join("missing").join("oxinfer")).is_err());
        // The swap: the new bytes at the path, nothing left beside it (off Windows).
        let exe = dir.join("oxinfer");
        std::fs::write(&exe, b"old").unwrap();
        replace_executable(&exe, b"new").unwrap();
        assert_eq!(std::fs::read(&exe).unwrap(), b"new");
        assert_eq!(previous(&exe).unwrap(), dir.join("oxinfer.old"));
        #[cfg(not(windows))]
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 2, "the executable and the stamp");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn versions() {
        assert!(newer("0.0.9", "0.0.8"));
        assert!(newer("0.1.0", "0.0.12"));
        assert!(newer("1.0", "0.9.9"));
        assert!(!newer("0.0.8", "0.0.8"));
        assert!(!newer("0.0.8", "0.0.9"));
        assert!(!newer("0.0.9-rc1", "0.0.9"));
        let rel: Release = serde_json::from_str(
            r#"{"tag_name":"v9.0.0","html_url":"u","assets":[
                {"name":"oxinfer-v9.0.0-linux-x86_64.tar.gz","browser_download_url":"a","size":3,"digest":"sha256:00"},
                {"name":"oxinfer-v9.0.0-linux-x86_64-static.tar.gz","browser_download_url":"s","size":3},
                {"name":"oxinfer-v9.0.0-linux-aarch64.tar.gz","browser_download_url":"b","size":3},
                {"name":"oxinfer-v9.0.0-macos-universal.tar.gz","browser_download_url":"c","size":3},
                {"name":"oxinfer-v9.0.0-windows-x86_64.zip","browser_download_url":"d","size":3},
                {"name":"oxinfer-v9.0.0-windows-aarch64.zip","browser_download_url":"e","size":3}]}"#,
        )
        .unwrap();
        assert_eq!(rel.version(), "9.0.0");
        assert!(rel.is_newer());
        if let Some(s) = platform_suffix() {
            let a = rel.asset().unwrap();
            assert!(a.name.starts_with(&format!("oxinfer-v9.0.0-{s}.")), "{}", a.name);
        }
    }

    #[test]
    fn falls_back_to_the_newest_release_with_a_binary() {
        let Some(s) = platform_suffix() else { return };
        let rel = |tag: &str, binary: bool, flags: &str| -> Release {
            let assets = if binary {
                format!(r#"{{"name":"oxinfer-{tag}-{s}.tar.gz","browser_download_url":"u","size":3}}"#)
            } else {
                // Another platform's archive only.
                format!(r#"{{"name":"oxinfer-{tag}-other.tar.gz","browser_download_url":"u","size":3}}"#)
            };
            serde_json::from_str(&format!(r#"{{"tag_name":"{tag}","assets":[{assets}]{flags}}}"#)).unwrap()
        };
        let latest = rel("v9.0.3", false, "");
        let list = || {
            vec![
                rel("v9.0.3", false, ""),
                rel("v9.0.2", true, r#","prerelease":true"#),
                rel("v9.0.2-draft", true, r#","draft":true"#),
                rel("v9.0.1", false, ""),
                rel("v9.0.0", true, ""),
                rel("v8.9.9", true, ""),
            ]
        };
        let got = fallback(&latest, list(), "8.0.0").unwrap();
        assert_eq!((got.version(), got.pending.as_deref()), ("9.0.0", Some("v9.0.3")));
        assert!(got.asset().is_some());
        // The running binary is that release: still returned (up to date), never an older one.
        assert_eq!(fallback(&latest, list(), "9.0.0").unwrap().version(), "9.0.0");
        assert!(fallback(&latest, list(), "9.0.1").is_none());
        assert!(fallback(&latest, vec![], "8.0.0").is_none());

        // Through a feed: an array, newest first; and a lone release without a binary stays.
        let dir = std::env::temp_dir().join(format!("oxinfer-update-feed-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let feed = dir.join("releases.json");
        // Tags far above any real version, so the fallback is not older than this binary.
        let many = [rel("v9999.0.3", false, ""), rel("v9999.0.2", true, "")];
        std::fs::write(&feed, serde_json::to_vec(&many).unwrap()).unwrap();
        let got = latest_from(Some(feed.to_str().unwrap())).unwrap();
        assert_eq!((got.version(), got.pending.as_deref()), ("9999.0.2", Some("v9999.0.3")));
        assert!(got.is_newer() && cannot_install_binary(&got).is_none());
        std::fs::write(&feed, serde_json::to_vec(&many[0]).unwrap()).unwrap();
        let got = latest_from(Some(feed.to_str().unwrap())).unwrap();
        assert_eq!((got.version(), got.pending.as_deref()), ("9999.0.3", None));
        assert!(got.asset().is_none());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Why `rel` has no binary to install here (None: it has one).
    fn cannot_install_binary(rel: &Release) -> Option<&'static str> {
        rel.asset().is_none().then_some("no binary")
    }

    /// A ustar archive holding one file.
    fn tar(name: &str, data: &[u8]) -> Vec<u8> {
        let mut h = [0u8; 512];
        h[..name.len()].copy_from_slice(name.as_bytes());
        h[100..108].copy_from_slice(b"0000755\0");
        h[108..116].copy_from_slice(b"0000000\0");
        h[116..124].copy_from_slice(b"0000000\0");
        h[124..136].copy_from_slice(format!("{:011o}\0", data.len()).as_bytes());
        h[136..148].copy_from_slice(b"00000000000\0");
        h[148..156].copy_from_slice(b"        ");
        h[156] = b'0';
        h[257..263].copy_from_slice(b"ustar\0");
        h[263..265].copy_from_slice(b"00");
        let sum: u32 = h.iter().map(|&b| b as u32).sum();
        h[148..156].copy_from_slice(format!("{sum:06o}\0 ").as_bytes());
        let mut out = h.to_vec();
        out.extend_from_slice(data);
        out.resize(out.len().div_ceil(512) * 512 + 1024, 0);
        out
    }

    #[test]
    fn unpacks_a_tar_gz_and_replaces_a_file() {
        let payload: Vec<u8> = (0..70_000u32).map(|i| (i * 31 % 251) as u8).collect();
        let gz = compcol::vec::compress_to_vec::<compcol::gzip::Gzip>(&tar("./oxinfer", &payload)).unwrap();
        assert_eq!(unpack("oxinfer-v1-linux-x86_64.tar.gz", gz).unwrap(), payload);
        assert!(unpack("oxinfer.rar", vec![0; 8]).is_err());
        let other = compcol::vec::compress_to_vec::<compcol::gzip::Gzip>(&tar("./README.md", b"x")).unwrap();
        assert!(unpack("oxinfer-v1-linux-x86_64.tar.gz", other).is_err());

        let dir = std::env::temp_dir().join(format!("oxinfer-update-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let exe = dir.join("oxinfer");
        std::fs::write(&exe, b"old").unwrap();
        replace_executable(&exe, &payload).unwrap();
        assert_eq!(std::fs::read(&exe).unwrap(), payload);
        let left: Vec<_> = std::fs::read_dir(&dir).unwrap().map(|e| e.unwrap().file_name()).collect();
        assert_eq!(left.len(), 1, "{left:?}");
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
