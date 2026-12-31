//! What is known of a cache file's content (the `integrity` submodule), against local servers.

use super::super::integrity::{self, Check, Sampled, Sum};
use super::*;

/// The id of `b` as a git blob, in hex.
fn git_sha1_hex(b: &[u8]) -> String {
    integrity::sum_of_bytes(b, &Sum::GitSha1([0; 20])).hex()
}

/// huggingface.co's listing of a repository with a `config.json` kept in git and a
/// `model.safetensors` kept in LFS, with the ids it gives when asked for `blobs=true`.
fn hub_listing(config: &[u8], weights: &[u8]) -> Vec<u8> {
    serde_json::json!({ "siblings": [
        {"rfilename": "config.json", "size": config.len(), "blobId": git_sha1_hex(config)},
        {"rfilename": "model.safetensors", "size": weights.len(), "blobId": "0".repeat(40),
         "lfs": {"sha256": sha256_hex(weights), "size": weights.len()}},
    ]})
    .to_string()
    .into_bytes()
}

/// Gives the file at `path` another modification time (two writes of a file within one tick of
/// the system's clock leave the same one).
fn touch(path: &Path, secs: u64) {
    let f = std::fs::File::options().write(true).open(path).unwrap();
    f.set_modified(std::time::SystemTime::UNIX_EPOCH + Duration::from_secs(secs))
        .unwrap();
}

fn weights(n: u32) -> Arc<Vec<u8>> {
    Arc::new((0..n).map(|i| (i % 251) as u8 + 1).collect())
}

#[test]
fn sums_and_hex() {
    // `git hash-object` of these.
    assert_eq!(git_sha1_hex(b""), "e69de29bb2d1d6434b8b29ae775ad8c2e48c5391");
    assert_eq!(git_sha1_hex(b"hello\n"), "ce013625030ba8dba906f756967f9e9ca394464a");
    let sha = integrity::sum_of_bytes(b"abc", &Sum::Sha256([0; 32]));
    assert_eq!(sha.hex(), sha256_hex(b"abc"));
    assert_eq!(
        integrity::unhex::<20>(&git_sha1_hex(b"")).map(Sum::GitSha1),
        Some(integrity::sum_of_bytes(b"", &Sum::GitSha1([0; 20])))
    );
    assert_eq!(integrity::unhex::<20>(&"a".repeat(64)), None);
    // A file is hashed as its bytes are, whatever the size of the reads.
    let (root, dir) = cache("sums", "org/sums");
    let body = weights(70_000);
    std::fs::write(dir.join("f"), &*body).unwrap();
    for like in [Sum::Sha256([0; 32]), Sum::GitSha1([0; 20])] {
        let mut seen = 0;
        let got = integrity::sum_of_file(&dir.join("f"), &like, &mut |done, of| {
            assert_eq!(of, 70_000);
            seen = done;
        })
        .unwrap();
        assert_eq!(got, integrity::sum_of_bytes(&body, &like));
        assert_eq!(seen, 70_000);
    }
    std::fs::remove_dir_all(&root).unwrap();
}

#[test]
fn a_file_changed_while_hashing_is_not_verified() {
    let dir = crate::testdir::TestDir::new("changed-while-hashing");
    let path = dir.join("model");
    std::fs::write(&path, b"first").unwrap();
    touch(&path, 200);
    let want = integrity::sum_of_bytes(b"first", &Sum::Sha256([0; 32]));
    let mut checks = integrity::Checks::new(&dir);
    let err = checks
        .check("model", 5, &want, &mut |_, _| {
            std::fs::write(&path, b"other").unwrap();
            touch(&path, 300);
        })
        .unwrap_err();
    assert!(format!("{err:#}").contains("changed during verification"));
    drop(checks);
    assert_eq!(integrity::recorded(&dir, "model"), None);
}

#[test]
fn verification_keeps_valid_checks_and_other_writers_records() {
    let dir = crate::testdir::TestDir::new("checked-together");
    let hash = |data| integrity::sum_of_bytes(data, &Sum::Sha256([0; 32]));
    let want = hash(b"first");
    for name in ["a", "b", "c", "d", "e"] {
        std::fs::write(dir.join(name), b"first").unwrap();
        touch(&dir.join(name), 200);
    }
    {
        let mut checks = integrity::Checks::new(&dir);
        for name in ["a", "b", "c"] {
            assert_eq!(checks.check(name, 5, &want, &mut |_, _| {}).unwrap(), want);
        }
        // A file changed before the pass finished. Another writer also
        // installed a new verified copy of b and checked d independently.
        for name in ["b", "c"] {
            std::fs::write(dir.join(name), b"other").unwrap();
            touch(&dir.join(name), 300);
        }
        integrity::record(&dir, "b", &hash(b"other")).unwrap();
        integrity::record(&dir, "d", &want).unwrap();
        assert_ne!(checks.check("e", 5, &hash(b"wrong"), &mut |_, _| {}).unwrap(), hash(b"wrong"));
        assert!(checks.check("missing", 5, &want, &mut |_, _| {}).is_err());
    }
    assert_eq!(integrity::recorded(&dir, "a"), Some(want));
    assert_eq!(integrity::recorded(&dir, "b"), Some(hash(b"other")));
    assert_eq!(integrity::recorded(&dir, "c"), None);
    assert_eq!(integrity::recorded(&dir, "d"), Some(want));
    assert_eq!(integrity::recorded(&dir, "e"), None);
}

/// A record holds for the file as it was: a file that changed (its size or its time) has none,
/// and neither has one that was removed; the record is not a file of the repository.
#[test]
fn a_record_is_of_the_file_as_it_was() {
    let (root, dir) = cache("record", "org/record");
    std::fs::create_dir_all(dir.join("sub")).unwrap();
    std::fs::write(dir.join("sub/a.bin"), b"content").unwrap();
    std::fs::write(dir.join("b.json"), b"{}").unwrap();
    let (a, b) = (Sum::Sha256([7; 32]), Sum::GitSha1([9; 20]));
    assert_eq!(integrity::recorded(&dir, "sub/a.bin"), None);
    integrity::record(&dir, "sub/a.bin", &a).unwrap();
    integrity::record(&dir, "b.json", &b).unwrap();
    assert_eq!(integrity::recorded(&dir, "sub/a.bin"), Some(a));
    assert_eq!(integrity::recorded(&dir, "b.json"), Some(b));
    assert!(integrity::record(&dir, "absent", &a).is_err());
    let mut cached: Vec<String> = cached_listing(&dir).into_keys().collect();
    cached.sort();
    assert_eq!(cached, ["b.json", "sub/a.bin"]);
    // Another time, the same size.
    touch(&dir.join("sub/a.bin"), 1_000_000);
    assert_eq!(integrity::recorded(&dir, "sub/a.bin"), None);
    // Another size.
    std::fs::write(dir.join("b.json"), b"{ }").unwrap();
    assert_eq!(integrity::recorded(&dir, "b.json"), None);
    // The next write drops what no longer holds.
    std::fs::write(dir.join("c"), b"c").unwrap();
    integrity::record(&dir, "c", &a).unwrap();
    let text = std::fs::read_to_string(dir.join(integrity::RECORDS)).unwrap();
    assert!(
        text.contains("\"c\"") && !text.contains("a.bin") && !text.contains("b.json"),
        "{text}"
    );
    integrity::forget(&dir, "c");
    assert_eq!(integrity::recorded(&dir, "c"), None);
    // Something else in its place: no records, and the next one is written.
    std::fs::write(dir.join(integrity::RECORDS), b"not json").unwrap();
    assert_eq!(integrity::recorded(&dir, "c"), None);
    integrity::record(&dir, "c", &b).unwrap();
    assert_eq!(integrity::recorded(&dir, "c"), Some(b));
    std::fs::remove_dir_all(&root).unwrap();
}

/// A file kept in git is checked against its blob id before it gets its final name, fetched
/// once more when it does not match and refused when it is wrong twice; what was checked is
/// written down, each kind of sum for its file.
#[test]
fn a_small_file_is_checked_by_its_git_id() {
    let body = weights(50_000);
    let config: &[u8] = b"{\"model_type\": \"x\"}";
    for bad in [0, 1, 2] {
        let gets = Arc::new(AtomicUsize::new(0));
        let (data, count) = (body.clone(), gets.clone());
        let (hub, _) = serve(move |head, s| match path_of(head) {
            p if p.starts_with("/api/models/") => {
                assert!(p.ends_with("?blobs=true"), "{p}");
                reply(s, "200 OK", "", &hub_listing(config, &data))
            }
            p if p.ends_with("/config.json") => {
                if count.fetch_add(1, Ordering::SeqCst) < bad {
                    reply(s, "200 OK", "", &vec![b' '; config.len()])
                } else {
                    reply(s, "200 OK", "", config)
                }
            }
            _ => reply(s, "200 OK", "Accept-Ranges: bytes\r\n", &data),
        });
        let (root, dir) = cache(&format!("gitid-{bad}"), "org/gitid");
        net::with_cfg(cfg(hub, hub, Hub::HuggingFace), || {
            let r = resolve("org/gitid", Some(&root));
            if bad < 2 {
                assert_eq!(r.unwrap(), dir);
                assert_eq!(std::fs::read(dir.join("config.json")).unwrap(), config);
                assert_eq!(
                    integrity::recorded(&dir, "config.json").map(|s| s.hex()),
                    Some(git_sha1_hex(config))
                );
                assert_eq!(
                    integrity::recorded(&dir, "model.safetensors").map(|s| s.hex()),
                    Some(sha256_hex(&body))
                );
            } else {
                let e = format!("{:#}", r.unwrap_err());
                assert!(
                    e.contains("org/gitid/config.json") && e.contains("git sha1") && e.contains(&git_sha1_hex(config)),
                    "{e}"
                );
                assert!(!dir.join("config.json").exists());
            }
        });
        assert_eq!(gets.load(Ordering::SeqCst), bad.clamp(1, 2) + usize::from(bad == 1));
        // Nothing of the download stays beside the locks.
        let left: Vec<String> = std::fs::read_dir(dir.join(lock::DIR))
            .unwrap()
            .flatten()
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .filter(|n| !n.ends_with(".lock"))
            .collect();
        assert!(left.is_empty(), "{left:?}");
        std::fs::remove_dir_all(&root).unwrap();
    }
}

/// The mirror's listing of a repository: `config.json` inline, the weights at `url`.
fn mirror_listing(config: &[u8], weights: usize, url: &str) -> Vec<u8> {
    serde_json::json!({"data": {"Files": [
        {"Filename": "config.json", "Size": config.len().to_string(),
         "Url": format!("data:application/json;base64,{}", crate::b64::encode(config))},
        {"Filename": "model.safetensors", "Size": weights.to_string(), "Url": url},
    ]}})
    .to_string()
    .into_bytes()
}

#[test]
fn independent_repositories_do_not_queue_behind_a_slow_hub_listing() {
    use std::sync::{Mutex, mpsc};
    let (announced, started) = mpsc::channel();
    let (release, wait) = mpsc::channel();
    let wait = Mutex::new(wait);
    let (hf, hits) = serve(move |head, s| {
        if path_of(head).starts_with("/api/models/org/slow?") {
            announced.send(()).unwrap();
            let _ = wait.lock().unwrap().recv_timeout(STALL);
        }
        reply(s, "200 OK", "", &hub_listing(b"{}", b"weights"));
    });
    let mut c = cfg(hf, hf, Hub::Auto);
    c.check = STALL;
    let check = |repo| {
        integrity::check_of(&c, repo, "config.json", None, &Source::Inline(b"{}".to_vec()))
            .0
            .is_some()
    };
    std::thread::scope(|scope| {
        let first = scope.spawn(|| check("org/slow"));
        started.recv_timeout(SOON).unwrap();
        let second = scope.spawn(|| check("org/slow"));
        let (ready, done) = mpsc::channel();
        scope.spawn(move || ready.send(check("org/fast")).unwrap());
        let fast = done.recv_timeout(SOON);
        release.send(()).unwrap();
        assert!(fast.unwrap());
        assert!(first.join().unwrap() && second.join().unwrap());
        assert!(check("org/fast"));
        assert_eq!(hits.load(Ordering::SeqCst), 2);
    });
}

/// The mirror lists no sums: its files are checked against huggingface.co's listing of the
/// repository, asked once. A file the mirror has in another state than huggingface.co lists is
/// fetched from huggingface.co instead; pinned to the mirror, huggingface.co is not asked.
#[test]
fn files_of_the_mirror_are_checked_against_the_hub() {
    let body = weights(80_000);
    let config: &[u8] = b"{\"a\": 1}";
    // What the mirror has: the same files, or older ones of the same sizes.
    for stale in [false, true] {
        let (data, listings, files) = (body.clone(), Arc::new(AtomicUsize::new(0)), Arc::new(AtomicUsize::new(0)));
        let (asked, fetched) = (listings.clone(), files.clone());
        let (hf, _) = serve(move |head, s| match path_of(head) {
            p if p.starts_with("/api/models/") => {
                asked.fetch_add(1, Ordering::SeqCst);
                reply(s, "200 OK", "", &hub_listing(config, &data))
            }
            p if p.ends_with("/config.json") => {
                fetched.fetch_add(1, Ordering::SeqCst);
                reply(s, "200 OK", "", config)
            }
            _ => {
                fetched.fetch_add(1, Ordering::SeqCst);
                reply(s, "200 OK", "Accept-Ranges: bytes\r\n", &data)
            }
        });
        let data = body.clone();
        let (mirror, _) = serve(move |head, s| {
            let at = head
                .lines()
                .find_map(|l| l.strip_prefix("Host: ").or_else(|| l.strip_prefix("host: ")))
                .unwrap_or("")
                .trim()
                .to_string();
            let old = vec![b' '; config.len()];
            match path_of(head) {
                p if p.starts_with("/Model:get") => {
                    let cfg = if stale { &old[..] } else { config };
                    reply(s, "200 OK", "", &mirror_listing(cfg, data.len(), &format!("http://{at}/file")))
                }
                _ if stale => reply(s, "200 OK", "Accept-Ranges: bytes\r\n", &vec![0; data.len()]),
                _ => reply(s, "200 OK", "Accept-Ranges: bytes\r\n", &data),
            }
        });
        let repo = format!("org/mirrored-{stale}");
        let (root, dir) = cache(&format!("mirrored-{stale}"), &repo);
        // Both mock servers answer. This checks the returned contents,
        // independent of how promptly a busy scheduler runs the handlers.
        let mut online = cfg(hf, mirror, Hub::Auto);
        online.check = SOON;
        online.meta = SOON;
        online.stall = SOON;
        net::with_cfg(online, || {
            assert_eq!(resolve(&repo, Some(&root)).unwrap(), dir);
            assert_eq!(std::fs::read(dir.join("config.json")).unwrap(), config);
            assert!(std::fs::read(dir.join("model.safetensors")).unwrap() == *body);
            assert_eq!(
                integrity::recorded(&dir, "config.json").map(|s| s.hex()),
                Some(git_sha1_hex(config))
            );
            assert_eq!(
                integrity::recorded(&dir, "model.safetensors").map(|s| s.hex()),
                Some(sha256_hex(&body))
            );
            // One listing of huggingface.co for the two files, and its files only when the
            // mirror's were others.
            assert_eq!(listings.load(Ordering::SeqCst), 1);
            assert_eq!(files.load(Ordering::SeqCst), if stale { 2 } else { 0 });
            // A load of what is there asks the mirror alone.
            assert_eq!(resolve(&repo, Some(&root)).unwrap(), dir);
            assert_eq!(listings.load(Ordering::SeqCst), 1);
        });
        std::fs::remove_dir_all(&root).unwrap();
        // Pinned to the mirror: nothing to check against, and nobody else asked.
        if !stale {
            let (root, dir) = cache("mirror-only", &repo);
            net::with_cfg(cfg(hf, mirror, Hub::Mirror), || {
                assert_eq!(resolve(&repo, Some(&root)).unwrap(), dir);
                assert_eq!(integrity::recorded(&dir, "model.safetensors"), None);
                assert_eq!((listings.load(Ordering::SeqCst), files.load(Ordering::SeqCst)), (1, 0));
            });
            std::fs::remove_dir_all(&root).unwrap();
        }
    }
}

/// `verify`: a file verified at its download is not read again; one without a record is hashed
/// and written down; one with other content is reported and left where it is, and removed and
/// fetched again when that is asked for. A file no hub has a sum for, and one that is not in the
/// cache, are said to be so. Offline the records are what is known.
#[test]
fn verify_checks_the_cache_against_the_hub() {
    let body = weights(120_000);
    let config: &[u8] = b"{\"b\": 2}";
    let (gets, with_ids) = (Arc::new(AtomicUsize::new(0)), Arc::new(std::sync::atomic::AtomicBool::new(true)));
    let (data, count, ids) = (body.clone(), gets.clone(), with_ids.clone());
    let (hub, _) = serve(move |head, s| match path_of(head) {
        p if p.starts_with("/api/models/") && ids.load(Ordering::SeqCst) => reply(s, "200 OK", "", &hub_listing(config, &data)),
        p if p.starts_with("/api/models/") => reply(
            s,
            "200 OK",
            "",
            &hf_listing(&[("config.json", config.len()), ("model.safetensors", data.len())]),
        ),
        p if p.ends_with("/config.json") => reply(s, "200 OK", "", config),
        _ => {
            count.fetch_add(1, Ordering::SeqCst);
            reply(s, "200 OK", "Accept-Ranges: bytes\r\n", &data)
        }
    });
    let (root, dir) = cache("verify", "org/verify");
    let model = dir.join("model.safetensors");
    let states = |v: &Verification| v.files.iter().map(|f| (f.name.clone(), f.state)).collect::<Vec<_>>();
    let both = |a, b| vec![("config.json".to_string(), a), ("model.safetensors".to_string(), b)];
    let mut c = cfg(hub, hub, Hub::HuggingFace);
    net::with_cfg(c.clone(), || {
        assert_eq!(resolve("org/verify", Some(&root)).unwrap(), dir);
        let v = verify("org/verify", Some(&root), false).unwrap();
        assert_eq!((v.repo.as_str(), v.dir.as_path()), ("org/verify", dir.as_path()));
        assert_eq!(states(&v), both(Checked::Recorded, Checked::Recorded));
        assert_eq!(v.files[1].size, Some(body.len() as u64));
        // No record (a cache from before there were any): hashed, and written down.
        std::fs::remove_file(dir.join(integrity::RECORDS)).unwrap();
        let v = verify("org/verify", Some(&root), false).unwrap();
        assert_eq!(states(&v), both(Checked::Ok, Checked::Ok));
        assert!(
            v.files[1].note.contains("sha256 checked") && v.files[0].note.contains("git sha1 checked"),
            "{v:?}"
        );
        assert_eq!(
            states(&verify("org/verify", Some(&root), false).unwrap()),
            both(Checked::Recorded, Checked::Recorded)
        );
        // One file of the plan alone.
        let v = verify("org/verify/model.safetensors", Some(&root), false).unwrap();
        assert_eq!(states(&v), vec![("model.safetensors".to_string(), Checked::Recorded)]);
        // The right size and other content, as the downloads that ran together left it: its
        // record is of another file, so it is read, found wrong, and left alone.
        let mut other = body.to_vec();
        other[60_000..].fill(0);
        std::fs::write(&model, &other).unwrap();
        touch(&model, 1_500_000_000);
        let v = verify("org/verify", Some(&root), false).unwrap();
        assert_eq!(states(&v), both(Checked::Recorded, Checked::Wrong));
        assert_eq!(v.count(Checked::Wrong), 1);
        assert!(
            v.files[1].note.contains(&sha256_hex(&body)) && v.files[1].note.contains(&sha256_hex(&other)),
            "{v:?}"
        );
        assert!(std::fs::read(&model).unwrap() == other);
        assert_eq!(gets.load(Ordering::SeqCst), 1);
        // Asked to: removed, fetched again, verified.
        let v = verify("org/verify", Some(&root), true).unwrap();
        assert_eq!(states(&v), both(Checked::Recorded, Checked::Refetched));
        assert!(std::fs::read(&model).unwrap() == *body);
        assert_eq!(gets.load(Ordering::SeqCst), 2);
        assert_eq!(
            states(&verify("org/verify", Some(&root), true).unwrap()),
            both(Checked::Recorded, Checked::Recorded)
        );
        assert_eq!(gets.load(Ordering::SeqCst), 2);
        // Another size is wrong without reading; a file that is gone is missing.
        std::fs::write(&model, &body[..1000]).unwrap();
        std::fs::remove_file(dir.join("config.json")).unwrap();
        let v = verify("org/verify", Some(&root), false).unwrap();
        assert_eq!(states(&v), both(Checked::Missing, Checked::Wrong));
        assert!(v.files[1].note.contains("1000 bytes, the hub lists 120000"), "{v:?}");
        let v = verify("org/verify", Some(&root), true).unwrap();
        assert_eq!(states(&v), both(Checked::Missing, Checked::Refetched));
        assert_eq!(resolve("org/verify", Some(&root)).unwrap(), dir);
        // A hub that lists no sums: the records are what is known, and without one, the size.
        with_ids.store(false, Ordering::SeqCst);
        assert_eq!(
            states(&verify("org/verify", Some(&root), false).unwrap()),
            both(Checked::Recorded, Checked::Recorded)
        );
        std::fs::remove_file(dir.join(integrity::RECORDS)).unwrap();
        let v = verify("org/verify", Some(&root), true).unwrap();
        assert_eq!(states(&v), both(Checked::NoHash, Checked::NoHash));
        assert_eq!(gets.load(Ordering::SeqCst), 3);
        // A local path is not a file of the cache.
        assert!(verify(&dir.to_string_lossy(), Some(&root), false).is_err());
        with_ids.store(true, Ordering::SeqCst);
        assert_eq!(
            states(&verify("org/verify", Some(&root), false).unwrap()),
            both(Checked::Ok, Checked::Ok)
        );
    });
    // Offline: no hub is asked, and the records are what is known.
    c.offline = true;
    net::with_cfg(c, || {
        assert_eq!(
            states(&verify("org/verify", Some(&root), true).unwrap()),
            both(Checked::Recorded, Checked::Recorded)
        );
        std::fs::remove_file(dir.join(integrity::RECORDS)).unwrap();
        let v = verify("org/verify", Some(&root), true).unwrap();
        assert_eq!(states(&v), both(Checked::NoHash, Checked::NoHash));
        assert!(v.files[1].note.contains("no hub was asked"), "{v:?}");
    });
    assert_eq!(gets.load(Ordering::SeqCst), 3);
    std::fs::remove_dir_all(&root).unwrap();
}

/// A file of `len` bytes that are not zeros, but for those of `zero`.
fn file_with_zeros(path: &Path, len: usize, zero: std::ops::Range<usize>) {
    let mut b: Vec<u8> = (0..len).map(|i| (i % 251) as u8 + 1).collect();
    b[zero].fill(0);
    std::fs::write(path, b).unwrap();
}

/// The look at a file without a record: zeros at its start, or in every block looked at, are
/// not a model; zeros at its end are doubted; a block of zeros here and there, a small file
/// and a file of another kind are let through.
#[test]
fn a_look_tells_a_file_of_zeros() {
    let (root, dir) = cache("sample", "org/sample");
    const LEN: usize = 600_000;
    let look = |name: &str, zero: std::ops::Range<usize>| {
        file_with_zeros(&dir.join(name), LEN, zero);
        integrity::sample(&dir.join(name)).unwrap()
    };
    assert_eq!(look("a.gguf", 0..0), Sampled::Fine);
    assert_eq!(look("a.safetensors", 100_000..300_000), Sampled::Fine);
    assert!(matches!(look("a.gguf", 0..LEN), Sampled::Zeros(w) if w.contains("first 4096 bytes")));
    assert!(matches!(look("a.safetensors", 0..5000), Sampled::Zeros(_)));
    // A header, and nothing after it.
    assert!(matches!(look("a.gguf", 4096..LEN), Sampled::Zeros(w) if w.contains("all 32 blocks")));
    assert!(matches!(look("a.gguf", 300_000..LEN), Sampled::Doubt(w) if w.contains("ends in zeros")));
    // Not its start alone, and not a file whose kind says nothing of its content.
    assert_eq!(look("a.gguf", 0..4000), Sampled::Fine);
    assert_eq!(look("a.bin", 0..LEN), Sampled::Fine);
    std::fs::write(dir.join("small.gguf"), [0u8; 100]).unwrap();
    assert!(matches!(integrity::sample(&dir.join("small.gguf")).unwrap(), Sampled::Zeros(w) if w.contains("first 100 bytes")));
    std::fs::write(dir.join("small.gguf"), b"GGUF\0\0\0\0\0\0\0\0").unwrap();
    assert_eq!(integrity::sample(&dir.join("small.gguf")).unwrap(), Sampled::Fine);
    std::fs::remove_dir_all(&root).unwrap();
}

/// A load refuses a cached file of zeros and says how to check it; a file with a record is
/// not looked at; and the error of a loader that names a cached file without a record gets the
/// same advice, while one that names a verified file, or no file of the cache, gets none.
#[test]
fn a_load_refuses_zeros_and_explains_a_file_that_does_not_parse() {
    let (hub, hits) = silent();
    let (root, dir) = cache("zeros", "org/zeros");
    let model = dir.join("model.safetensors");
    let mut c = cfg(hub, hub, Hub::HuggingFace);
    c.offline = true;
    net::with_cfg(c, || {
        std::fs::write(dir.join("config.json"), b"{}").unwrap();
        file_with_zeros(&model, 300_000, 0..300_000);
        let e = format!("{:#}", resolve("org/zeros", Some(&root)).unwrap_err());
        assert!(
            e.contains("model.safetensors")
                && e.contains("zeros")
                && e.contains("--model org/zeros/model.safetensors --verify")
                && e.contains("--refetch"),
            "{e}"
        );
        // With a record it is the file that was verified, whatever a look would say.
        integrity::record(&dir, "model.safetensors", &Sum::Sha256([1; 32])).unwrap();
        assert_eq!(resolve("org/zeros", Some(&root)).unwrap(), dir);
        assert_eq!(damage_hint(&format!("{}: header length 0 exceeds file", model.display())), None);
        // Content that a look lets through, and that no loader reads: the loader's error names
        // the file, which has no record.
        file_with_zeros(&model, 300_000, 0..0);
        touch(&model, 1_500_000_000);
        assert_eq!(resolve("org/zeros", Some(&root)).unwrap(), dir);
        let hint = damage_hint(&format!("{}: header length 72340172838076673 exceeds file", model.display())).unwrap();
        assert!(
            hint.contains("may be damaged")
                && hint.contains("--model org/zeros/model.safetensors --verify")
                && hint.contains(&model.display().to_string()),
            "{hint}"
        );
        // (However the loader spelled the path.)
        assert!(damage_hint("open cache\\org--zeros\\model.safetensors: bad").is_some());
        assert_eq!(damage_hint("out of memory"), None);
        assert_eq!(damage_hint("some/other/model.safetensors: parse header"), None);
        // Verified since: nothing to say of it.
        integrity::record(&dir, "model.safetensors", &Sum::Sha256([1; 32])).unwrap();
        assert_eq!(damage_hint(&format!("{}: parse header", model.display())), None);
    });
    assert_eq!(hits.load(Ordering::SeqCst), 0);
    std::fs::remove_dir_all(&root).unwrap();
}

/// The wait for a writer without the lock: a part file left long ago is not waited for at all,
/// one just written is looked at once more, and one that keeps growing is waited for, with
/// one first notice, until it stops.
#[test]
fn a_part_file_that_grows_is_waited_for() {
    let (root, dir) = cache("settle", "org/settle");
    let part = dir.join("model.safetensors.rsurlpart");
    let no_poll = || panic!("no second look at an absent or stale file");
    let mut no_notice = |_| panic!("nobody writes it");
    integrity::settle_with(&part, no_poll, &mut no_notice);
    std::fs::write(&part, b"half").unwrap();
    let f = std::fs::File::options().write(true).open(&part).unwrap();
    f.set_modified(std::time::SystemTime::now() - Duration::from_secs(3600)).unwrap();
    drop(f);
    integrity::settle_with(&part, no_poll, &mut no_notice);

    std::fs::write(&part, b"half").unwrap();
    let mut polls = 0;
    integrity::settle_with(&part, || polls += 1, &mut no_notice);
    assert_eq!(polls, 1);

    // Grow twice, then stop. Scheduling a real writer inside a short
    // polling interval is unreliable on a busy host.
    let mut polls = 0;
    let mut notices = Vec::new();
    integrity::settle_with(
        &part,
        || {
            polls += 1;
            match polls {
                1 => std::fs::write(&part, b"halfmore").unwrap(),
                2 => std::fs::write(&part, b"halfmoremore").unwrap(),
                3 => (),
                _ => panic!("waited after the writer stopped"),
            }
        },
        &mut |first| notices.push(first),
    );
    assert_eq!(polls, 3);
    assert_eq!(notices, [true, false]);
    std::fs::remove_dir_all(&root).unwrap();
}

/// A listing's sums: the SHA-256 of a file in LFS (whose blob id is its pointer's, not its
/// content's), the blob id of a file in git, nothing where neither is well formed.
#[test]
fn the_sums_of_a_listing() {
    let (hub, _) = serve(|_, s| {
        let v = serde_json::json!({ "siblings": [
            {"rfilename": "lfs.bin", "size": 3, "blobId": "1".repeat(40), "lfs": {"sha256": "ab".repeat(32)}},
            {"rfilename": "git.json", "size": 3, "blobId": "2".repeat(40)},
            {"rfilename": "odd.bin", "size": 3, "blobId": "3".repeat(40), "lfs": {"sha256": "short"}},
            {"rfilename": "bare.json", "size": 3},
            {"rfilename": "bad.json", "size": 3, "blobId": "xyz"},
        ]});
        reply(s, "200 OK", "", v.to_string().as_bytes())
    });
    let c = cfg(hub, hub, Hub::HuggingFace);
    let list = listing(&c, "org/sums", Duration::from_secs(5)).unwrap();
    let check = |n: &str| match &list[n].1 {
        Source::Url(_, c) => *c,
        _ => panic!("{n}"),
    };
    assert_eq!(check("lfs.bin"), Some(Check::Sum(Sum::Sha256([0xab; 32]))));
    assert_eq!(check("git.json"), Some(Check::Sum(Sum::GitSha1([0x22; 20]))));
    assert_eq!((check("odd.bin"), check("bare.json"), check("bad.json")), (None, None, None));
}
