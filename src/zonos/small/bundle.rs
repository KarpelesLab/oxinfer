//! The two Small quantizations share a reference compressor, a wave encoder and a decoder.
//! Mini has a different backbone, tokenizer, speaker representation and download layout.

use super::{REPO, ZonosOptions};
use anyhow::{Context, Result, ensure};
use std::path::{Path, PathBuf};

pub(crate) const BACKBONES: [(&str, &str); 2] = [("Q4_0", "gguf/backbone-q4_0.gguf"), ("Q8_0", "gguf/backbone-q8_0.gguf")];
pub(crate) const COMPANIONS: [&str; 3] = ["gguf/zac.gguf", "gguf/wave-encoder.gguf", "gguf/refcomp.gguf"];

pub(crate) fn is_repo(repo: &str) -> bool {
    repo.split('/').count() == 2 && repo.split('@').next().is_some_and(|v| v.eq_ignore_ascii_case(REPO))
}

fn spec(s: &str) -> Option<(&str, &str)> {
    let (repo, q) = s.split_once(':').unwrap_or((s, "Q4_0"));
    if is_repo(repo) {
        return Some((repo, q));
    }
    let (repo, file) = s.split_once("/gguf/")?;
    is_repo(repo).then_some((repo, BACKBONES.iter().find(|(_, f)| f.strip_prefix("gguf/") == Some(file))?.0))
}

fn folder(p: &Path) -> Option<PathBuf> {
    for (_, name) in BACKBONES {
        let fname = Path::new(name).file_name()?;
        for d in [p.to_path_buf(), p.join("gguf")] {
            let f = d.join(fname);
            if present(&f) && (d.join("refcomp.gguf").is_file() || crate::gguf::header(&f).is_ok_and(|h| h.arch() == "zonos3_small")) {
                return Some(f);
            }
        }
    }
    None
}

/// Recognizes the Small repository, its supported variants, a local folder or a backbone GGUF.
pub fn is_small(model: &Path) -> bool {
    let s = model.to_string_lossy();
    if spec(&s).is_some() {
        return true;
    }
    if model.is_dir() {
        return folder(model).is_some();
    }
    crate::gguf::is_gguf(model) && crate::gguf::header(model).is_ok_and(|h| h.arch() == "zonos3_small")
}

/// Return the cached backbone only if the requested model's complete bundle is present.
pub fn cached(dir: &Path, specification: &str) -> Option<PathBuf> {
    let (_, q) = spec(specification)?;
    let &(_, name) = BACKBONES.iter().find(|(key, _)| q.eq_ignore_ascii_case(key))?;
    std::iter::once(name)
        .chain(COMPANIONS)
        .all(|f| present(&dir.join(f)))
        .then(|| dir.join(name))
}

fn present(p: &Path) -> bool {
    p.metadata().is_ok_and(|m| m.is_file() && m.len() != 0)
}

/// Resolve all four components and return the backbone and decoder paths.
pub fn resolve(model: &str, opts: &ZonosOptions) -> Result<(PathBuf, PathBuf)> {
    let path = Path::new(model);
    let backbone = if path.is_dir() {
        folder(path).with_context(|| format!("{model}: no ZONOS3-Small backbone in this folder or gguf/"))?
    } else if path.is_file() {
        path.to_owned()
    } else {
        let (repo, q) = spec(model).with_context(|| format!("expected {REPO}, a local folder or a ZONOS3-Small GGUF"))?;
        ensure!(
            BACKBONES.iter().any(|(key, _)| q.eq_ignore_ascii_case(key)),
            "ZONOS3-Small supports Q4_0 or Q8_0"
        );
        #[cfg(feature = "hf")]
        {
            crate::hf::resolve_gguf(repo, q, opts.cache_dir.as_deref())?
        }
        #[cfg(not(feature = "hf"))]
        anyhow::bail!("fetching {repo} requires the hf feature");
    };
    let dir = backbone.parent().unwrap_or(Path::new("."));
    let decoder = match opts.decoder.as_deref() {
        None | Some("full" | "full_mr" | "zac.gguf") => dir.join("zac.gguf"),
        Some("keep2" | "keep2_plain") => dir.join("zac-keep2.gguf"),
        Some(f) => PathBuf::from(f),
    };
    for p in [&backbone, &decoder, &dir.join("wave-encoder.gguf"), &dir.join("refcomp.gguf")] {
        ensure!(
            present(p),
            "ZONOS3-Small needs {}. Keep the backbone, wave-encoder.gguf, refcomp.gguf and zac.gguf together.",
            p.display()
        );
    }
    Ok((backbone, decoder))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn small_is_not_a_mini_or_a_standalone_component() -> Result<()> {
        for suffix in ["", ":Q4_0", ":q8_0", "@main:Q4_0", "/gguf/backbone-q8_0.gguf"] {
            let spec = format!("{REPO}{suffix}");
            assert!(is_small(Path::new(&spec)));
            assert!(!crate::zonos::is_zonos(Path::new(&spec)));
        }
        assert!(!is_small(Path::new(crate::zonos::REPO)));
        assert!(!is_small(Path::new("Zyphra/ZONOS3-Small/gguf/zac.gguf")));
        assert!(!is_small(Path::new("Zyphra/ZONOS3-Small@main/gguf/zac.gguf")));
        assert_eq!(
            spec("Zyphra/ZONOS3-Small@main/gguf/backbone-q8_0.gguf"),
            Some(("Zyphra/ZONOS3-Small@main", "Q8_0"))
        );
        assert!(resolve(&format!("{REPO}:Q6_K"), &ZonosOptions::default()).is_err());
        let root = crate::testdir::path("zonos-small-bundle");
        let dir = root.join(REPO.replace('/', "--"));
        std::fs::create_dir_all(dir.join("gguf"))?;
        let [(q4, a), (q8, b)] = BACKBONES;
        for f in [a, b, "config.json", COMPANIONS[0], COMPANIONS[1]] {
            std::fs::write(dir.join(f), [0; 4])?;
        }
        let inspect = || crate::model_cache::entry_at(&dir);
        assert!(!inspect()?.usable);
        assert!(cached(&dir, REPO).is_none());
        assert!(resolve(dir.to_str().unwrap(), &ZonosOptions::default()).is_err());
        std::fs::write(dir.join(COMPANIONS[2]), [0; 5])?;
        assert!(is_small(&dir));
        assert!(!crate::zonos::is_zonos(&dir));
        assert_eq!(
            resolve(dir.to_str().unwrap(), &ZonosOptions::default())?,
            (dir.join(a), dir.join(COMPANIONS[0]))
        );
        assert_eq!(cached(&dir, REPO), Some(dir.join(a)));
        assert_eq!(cached(&dir, &format!("{REPO}:{q8}")), Some(dir.join(b)));
        assert_eq!(
            inspect()?.checkpoints(),
            [(format!("{REPO}:{q4}"), 17), (format!("{REPO}:{q8}"), 17)]
        );
        std::fs::write(dir.join(a), [])?;
        assert_eq!(inspect()?.specs(), [format!("{REPO}:{q8}")]);
        assert_eq!(resolve(dir.to_str().unwrap(), &ZonosOptions::default())?.0, dir.join(b));
        assert!(cached(&dir, REPO).is_none());
        assert_eq!(
            crate::model_cache::QuantFiles::default().find(REPO, q8, Some(&root)),
            Some((dir.join(b), 17))
        );
        Ok(())
    }
}
