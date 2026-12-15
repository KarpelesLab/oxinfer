//! The catalog's listing audit: for every entry of [`crate::advisor::CATALOG`] (and the files the
//! presets name), the repository's listing is asked of the hub and run through the file
//! resolution the server's downloads use ([`super::spec_files`]), without fetching any weights.
//! It needs the network, so it is ignored by default:
//!
//! ```text
//! cargo test --profile ci --lib hf::audit -- --ignored --nocapture
//! ```
//!
//! The listings (and the few small index files a resolution reads) are kept in
//! `$OXINFER_AUDIT_DIR` (default: `oxinfer-catalog-audit` in the system's temporary folder) and
//! reused by later runs; delete the folder to ask the hub again. `$OXINFER_AUDIT_OUT` names a
//! file the table is also written to, followed by the files each entry resolves to. One request
//! at a time, with a pause between two; `HF_TOKEN` is sent when set and not needed otherwise.
//!
//! A row's status: `ok`; `size?` when the resolved files weigh less than 0.9 or more than 1.2
//! times what the catalog says the model takes (files of another repository that the loader
//! fetches, a vision projector that comes along, a catalog figure for another precision: to be
//! looked at, not a failure); `gated` when the hub refuses the listing or a small file without a
//! token that has accepted the license (not checkable); `FAIL` when the resolution errs, names a
//! file the listing lacks or takes no weights. The test fails on `FAIL` rows alone.

use super::*;
use std::fmt::Write as _;

const PAUSE: Duration = Duration::from_millis(300);

/// A listing as the audit's folder keeps it.
fn listing_to_json(list: &Listing) -> serde_json::Value {
    let files: serde_json::Map<String, serde_json::Value> = list
        .iter()
        .map(|(name, (size, src))| {
            let v = match src {
                Source::Url(u, _) => serde_json::json!({"size": size, "url": u}),
                Source::Inline(b) => serde_json::json!({"size": size, "inline": crate::b64::encode(b)}),
                Source::Cached => serde_json::json!({"size": size}),
            };
            (name.clone(), v)
        })
        .collect();
    serde_json::json!({"files": files})
}

fn listing_from_json(v: &serde_json::Value) -> Option<Listing> {
    let mut out = Listing::new();
    for (name, f) in v["files"].as_object()? {
        let src = match (f["url"].as_str(), f["inline"].as_str()) {
            (Some(u), _) => Source::Url(u.to_string(), None),
            (None, Some(b)) => Source::Inline(crate::b64::decode(b)?),
            (None, None) => return None,
        };
        out.insert(name.clone(), (f["size"].as_u64(), src));
    }
    Some(out)
}

/// What the hub said of a repository.
enum Listed {
    Files(Listing),
    /// HTTP 401 / 403: the repository's license must be accepted, with a token.
    Gated(String),
    Error(String),
}

struct Audit {
    dir: PathBuf,
    asked: usize,
}

impl Audit {
    fn key(repo: &str) -> String {
        repo.replace('/', "--")
    }

    /// The listing of `repo`: the audit folder's copy, else the hub's (kept there).
    fn listing(&mut self, repo: &str) -> Listed {
        let path = self.dir.join(format!("{}.json", Self::key(repo)));
        if let Ok(b) = std::fs::read(&path)
            && let Ok(v) = serde_json::from_slice::<serde_json::Value>(&b)
        {
            if let Some(g) = v["gated"].as_str() {
                return Listed::Gated(g.to_string());
            }
            if let Some(l) = listing_from_json(&v) {
                return Listed::Files(l);
            }
        }
        if self.asked > 0 {
            std::thread::sleep(PAUSE);
        }
        self.asked += 1;
        let cfg = net::cfg();
        match listing(&cfg, repo, cfg.meta) {
            Ok(l) => {
                let _ = std::fs::write(&path, listing_to_json(&l).to_string());
                Listed::Files(l)
            }
            Err(e) => {
                let msg = format!("{e:#}");
                if msg.contains("access denied") {
                    let _ = std::fs::write(&path, serde_json::json!({"gated": msg}).to_string());
                    Listed::Gated(msg)
                } else {
                    Listed::Error(msg)
                }
            }
        }
    }

    /// A small file a resolution reads (a weight index, `model_index.json`), kept likewise.
    fn meta(&mut self, repo: &str, list: &Listing, name: &str) -> Result<Vec<u8>> {
        let path = self.dir.join(format!("{}--meta--{}", Self::key(repo), name.replace('/', "__")));
        if let Ok(b) = std::fs::read(&path) {
            return Ok(b);
        }
        if !matches!(list.get(name), Some((_, Source::Inline(_)))) {
            std::thread::sleep(PAUSE);
        }
        let b = peek_meta(repo, &self.dir.join("no-such-cache"), list, name)?;
        let _ = std::fs::write(&path, &b);
        Ok(b)
    }
}

/// Whether `name` is a file of weights (as opposed to a configuration or a tokenizer).
fn is_weights(name: &str) -> bool {
    let n = name.to_ascii_lowercase();
    [".safetensors", ".gguf", ".bin", ".pth", ".pt", ".onnx", ".th", ".npy"]
        .iter()
        .any(|e| n.ends_with(e))
}

/// One row of the table.
struct Row {
    spec: String,
    kind: &'static str,
    status: &'static str,
    files: usize,
    bytes: u64,
    catalog_gb: Option<f64>,
    note: String,
    names: Vec<(String, Option<u64>)>,
}

/// Splits a catalog id into the repository, the quant of `org/name:QUANT` and the path of
/// `org/name/path/file`.
fn split_spec(spec: &str) -> (String, Option<&str>, Option<String>) {
    let (repo, quant) = match spec.split_once(':') {
        Some((r, q)) if r.split('/').count() == 2 => (r, Some(q)),
        _ => (spec, None),
    };
    let parts: Vec<&str> = repo.split('/').collect();
    if parts.len() > 2 {
        return (format!("{}/{}", parts[0], parts[1]), None, Some(parts[2..].join("/")));
    }
    (repo.to_string(), quant, None)
}

fn audit_one(a: &mut Audit, spec: &str, kind: &'static str, catalog_gb: Option<f64>) -> Row {
    let (repo, quant, file) = split_spec(spec);
    // (As a fetch does: LTX-2.5 from its public mirror.)
    let repo = crate::ltx::fetch_repo(&repo).to_string();
    let mut row = Row {
        spec: spec.to_string(),
        kind,
        status: "ok",
        files: 0,
        bytes: 0,
        catalog_gb,
        note: String::new(),
        names: Vec::new(),
    };
    let list = match a.listing(&repo) {
        Listed::Files(l) => l,
        Listed::Gated(m) => {
            row.status = "gated";
            row.note = m;
            return row;
        }
        Listed::Error(m) => {
            row.status = "FAIL";
            row.note = format!("listing: {m}");
            return row;
        }
    };
    let names = match &file {
        Some(f) if list.contains_key(f) => Ok(vec![f.clone()]),
        Some(f) => Err(anyhow!("{repo}: no file {f}")),
        None => {
            let dir = a.dir.join("no-such-cache").join(Audit::key(&repo));
            let mut failed = None;
            let every = crate::dspark::Fetch::DefaultOn(crate::dspark::Decodes::DEVICE);
            let r = spec_files(&repo, quant, &dir, &list, every, &mut |name| {
                let r = a.meta(&repo, &list, name);
                if let Err(e) = &r {
                    failed = Some(format!("{e:#}"));
                }
                r
            });
            match (r, failed) {
                (Err(_), Some(m)) if m.contains("HTTP 401") || m.contains("HTTP 403") => {
                    row.status = "gated";
                    row.note = m;
                    return row;
                }
                (Err(_), Some(m)) => Err(anyhow!("reading a small file: {m}")),
                (r, _) => r,
            }
        }
    };
    let names = match names {
        Ok(n) => n,
        Err(e) => {
            row.status = "FAIL";
            row.note = format!("{e:#}");
            return row;
        }
    };
    row.names = names.iter().map(|n| (n.clone(), list.get(n).and_then(|(s, _)| *s))).collect();
    row.files = names.len();
    let missing: Vec<&String> = names.iter().filter(|n| !list.contains_key(*n)).collect();
    row.bytes = names.iter().filter_map(|n| list.get(n).and_then(|(s, _)| *s)).sum();
    let mut notes = Vec::new();
    if !missing.is_empty() {
        row.status = "FAIL";
        notes.push(format!(
            "not in the listing: {}",
            missing.iter().map(|s| s.as_str()).collect::<Vec<_>>().join(", ")
        ));
    }
    if !names.iter().any(|n| is_weights(n)) {
        row.status = "FAIL";
        notes.push("no weight file".to_string());
    }
    if let Some(gb) = catalog_gb
        && row.status == "ok"
    {
        let got = row.bytes as f64 / 1e9;
        if got < gb * 0.9 - 0.01 || got > gb * 1.2 + 0.01 {
            row.status = "size?";
            notes.push(format!("{:.2} of the catalog's size", got / gb));
        }
    }
    row.note = notes.join("; ");
    row
}

#[test]
#[ignore = "network: asks the hub for the listing of every catalog repository"]
fn catalog_listing_audit() {
    let dir = std::env::var_os("OXINFER_AUDIT_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| std::env::temp_dir().join("oxinfer-catalog-audit"));
    std::fs::create_dir_all(&dir).unwrap();
    let mut a = Audit { dir, asked: 0 };
    let mut rows = Vec::new();
    for m in crate::advisor::CATALOG {
        rows.push(audit_one(&mut a, m.repo, m.kind.as_str(), Some(m.download_gb)));
    }
    // The LoRA files the presets name (`org/name/file.safetensors:STRENGTH`).
    for p in crate::advisor::PRESETS {
        for (k, v) in p.load {
            if *k == "lora" && v.matches('/').count() >= 2 {
                let file = v.rsplit_once(':').map_or(*v, |(f, _)| f);
                if !rows.iter().any(|r: &Row| r.spec == file) {
                    rows.push(audit_one(&mut a, file, "preset LoRA", None));
                }
            }
        }
    }
    let mut out = String::from("| catalog id | kind | status | files | resolved | catalog | note |\n|---|---|---|---|---|---|---|\n");
    for r in &rows {
        let _ = writeln!(
            out,
            "| {} | {} | {} | {} | {:.2} GB | {} | {} |",
            r.spec,
            r.kind,
            r.status,
            r.files,
            r.bytes as f64 / 1e9,
            r.catalog_gb.map_or("-".to_string(), |g| format!("{g} GB")),
            r.note.replace('|', "/")
        );
    }
    let count = |s: &str| rows.iter().filter(|r| r.status == s).count();
    let _ = writeln!(
        out,
        "\n{} entries: {} ok, {} with a size unlike the catalog's, {} gated (not checkable without a token), {} failing; {} listings asked of the hub, the others from {}",
        rows.len(),
        count("ok"),
        count("size?"),
        count("gated"),
        count("FAIL"),
        a.asked,
        a.dir.display()
    );
    println!("{out}");
    if let Some(f) = std::env::var_os("OXINFER_AUDIT_OUT") {
        for r in &rows {
            let _ = writeln!(out, "\n{} ({}):", r.spec, r.status);
            for (n, size) in &r.names {
                let _ = writeln!(out, "  {:>10.3} GB  {n}", size.unwrap_or(0) as f64 / 1e9);
            }
        }
        std::fs::write(f, &out).unwrap();
    }
    let failing: Vec<&str> = rows.iter().filter(|r| r.status == "FAIL").map(|r| r.spec.as_str()).collect();
    assert!(failing.is_empty(), "the server's download cannot resolve: {}", failing.join(", "));
}

#[test]
fn listing_json_round_trip() {
    let mut l = Listing::new();
    l.insert("a/b.safetensors".into(), (Some(7), Source::Url("https://x/y".into(), None)));
    l.insert("config.json".into(), (None, Source::Inline(b"{}".to_vec())));
    let back = listing_from_json(&listing_to_json(&l)).unwrap();
    assert_eq!(back.len(), 2);
    assert_eq!(back["a/b.safetensors"].0, Some(7));
    assert!(matches!(&back["config.json"].1, Source::Inline(b) if b == b"{}"));
    assert_eq!(
        split_spec("SulphurAI/Sulphur-3/quantized/s3_w4a8.safetensors"),
        (
            "SulphurAI/Sulphur-3".to_string(),
            None,
            Some("quantized/s3_w4a8.safetensors".to_string())
        )
    );
    assert_eq!(split_spec("a/b:Q4_0"), ("a/b".to_string(), Some("Q4_0"), None));
}
