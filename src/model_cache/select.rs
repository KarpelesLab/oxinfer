//! GGUF suffix matching shared by hub selection and local inventories.
use std::collections::HashMap;

/// Select the first shard by the unsplit name. Some publishers keep
/// the extension in `name.Q4_K_M.gguf-00001-of-00005.gguf`.
pub(crate) fn gguf_stem(name: &str) -> Option<&str> {
    let stem = match crate::gguf::split_name(name) {
        Some((pre, 1, _, _)) => pre,
        Some(_) => return None,
        None => name,
    };
    Some(
        stem.rsplit_once('.')
            .filter(|(_, ext)| ext.eq_ignore_ascii_case("gguf"))
            .map_or(stem, |(base, _)| base),
    )
}

fn gguf_draft_name(name: &str) -> bool {
    let base = name.rsplit('/').next().unwrap_or(name).to_ascii_lowercase();
    ["mtp-", "dflash-"].iter().any(|p| base.starts_with(p)) || crate::gguf::is_dspark_name(&base)
}

/// Match the requested suffix at a separator. Prefer models over draft
/// sidecars, then a single file nearer the root than any dated copies.
pub(crate) fn gguf_hits<'a>(files: impl Iterator<Item = (&'a str, &'a str)>, quant: &str) -> Vec<&'a str> {
    let hits: Vec<_> = files
        .filter_map(|(name, stem)| {
            let at = stem.len().checked_sub(quant.len())?;
            let (p, suffix) = stem.split_at_checked(at)?;
            (p.ends_with(['-', '.', '_', '/']) && suffix.eq_ignore_ascii_case(quant)).then_some(name)
        })
        .collect();
    prefer_gguf(hits)
}

fn prefer_gguf(mut hits: Vec<&str>) -> Vec<&str> {
    if hits.len() > 1 && hits.iter().any(|f| !gguf_draft_name(f)) {
        hits.retain(|f| !gguf_draft_name(f));
    }
    if hits.len() > 1 {
        let depth = |f: &str| f.matches('/').count();
        let top = hits.iter().map(|f| depth(f)).min().unwrap();
        let mut nearest = hits.iter().filter(|f| depth(f) == top);
        if let (Some(&one), None) = (nearest.next(), nearest.next()) {
            return vec![one];
        }
    }
    hits
}

/// Resolve all file names against the same suffix rules as a load. A
/// quant can be ambiguous on its own, e.g. AD-Q4_K_M beside UD-Q4_K_M.
/// The local inventory already has first shards, without sidecar tables.
pub(crate) fn gguf_selections<'a>(repo: &str, names: impl IntoIterator<Item = &'a String>) -> Vec<(&'a str, Option<&'a str>, bool)> {
    let files: Vec<_> = names.into_iter().filter_map(|f| Some((f.as_str(), gguf_stem(f)?))).collect();
    if files.is_empty() {
        return Vec::new();
    }
    // Index suffixes once. A repository can hold hundreds of builds.
    // Borrow each suffix from one lowercase copy of the filename.
    let folded: Vec<_> = files.iter().map(|(_, stem)| stem.to_ascii_lowercase()).collect();
    let mut suffixes: HashMap<&str, Vec<&str>> = HashMap::new();
    for (&(name, _), stem) in files.iter().zip(&folded) {
        for (at, _) in stem.rmatch_indices(['-', '.', '_', '/']) {
            suffixes.entry(&stem[at + 1..]).or_default().push(name);
        }
    }
    let selected: HashMap<_, _> = suffixes
        .into_iter()
        .filter_map(|(suffix, hits)| match prefer_gguf(hits).as_slice() {
            [one] => Some((suffix, *one)),
            _ => None,
        })
        .collect();
    let selects = |file: &str, q: &str| selected.get(q.to_ascii_lowercase().as_str()) == Some(&file);
    let curated: Vec<_> = crate::advisor::CATALOG
        .iter()
        .filter_map(|m| {
            let (r, q) = m.repo.split_once(':')?;
            r.eq_ignore_ascii_case(repo).then_some(q)
        })
        .collect();
    let mut rows = Vec::new();
    for &(name, stem) in &files {
        let base = stem.rsplit('/').next().unwrap_or(stem);
        let lower = base.to_ascii_lowercase();
        if gguf_draft_name(name) || lower.contains("engram") || lower.ends_with("-lora") || lower.starts_with("lora-") {
            continue;
        }
        // Keep published catalog IDs. Otherwise try successively longer
        // suffixes, preserving UD-/AD- when present. Only offer a selector
        // that the actual loader resolves to this exact first file.
        let known = curated.iter().copied().find(|q| selects(name, q));
        let suffixes = base
            .rmatch_indices(['-', '.'])
            .map(|(i, _)| &base[i + 1..])
            .filter(|q| !q.is_empty() && q.bytes().all(|c| c.is_ascii_alphanumeric() || b"_-.+".contains(&c)));
        let quant = known.or_else(|| {
            let mut valid = suffixes.filter(|q| selects(name, q));
            let short = valid.next()?;
            if let Some(q) = valid.next()
                && (q.starts_with("UD-") || q.starts_with("AD-"))
            {
                return Some(q);
            }
            Some(short)
        });
        rows.push((name, quant, known.is_some()));
    }
    rows
}
