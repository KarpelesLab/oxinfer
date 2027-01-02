//! The hub client against local servers that misbehave the way a bad link does: no external
//! network, and timeouts short enough to keep each test near a second.
//!
//! A server that stalls does so for [`STALL`], far longer than any bound the tests configure, and
//! the tests allow [`SOON`] for what should take a fraction of a second: a bound that does not
//! hold shows as a test that takes [`STALL`], and a slow machine does not fail them.

use super::net::{self, Cfg, Eyeballs};
use super::*;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

const STALL: Duration = Duration::from_secs(30);
const SOON: Duration = Duration::from_secs(10);

/// A local HTTP server: `handler(request head, connection)` writes the answer, and the
/// connection closes when it returns. The count is of the connections accepted.
fn serve(handler: impl Fn(&str, &mut TcpStream) + Send + Sync + 'static) -> (SocketAddr, Arc<AtomicUsize>) {
    let l = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = l.local_addr().unwrap();
    let hits = Arc::new(AtomicUsize::new(0));
    let (count, handler) = (hits.clone(), Arc::new(handler));
    std::thread::spawn(move || {
        for mut s in l.incoming().flatten() {
            count.fetch_add(1, Ordering::SeqCst);
            let handler = handler.clone();
            std::thread::spawn(move || {
                let mut head = Vec::new();
                let mut b = [0u8; 1];
                while !head.ends_with(b"\r\n\r\n") {
                    match s.read(&mut b) {
                        Ok(1) => head.push(b[0]),
                        _ => return,
                    }
                }
                handler(&String::from_utf8_lossy(&head), &mut s);
            });
        }
    });
    (addr, hits)
}

fn reply(s: &mut TcpStream, status: &str, headers: &str, body: &[u8]) {
    let _ = write!(
        s,
        "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n{headers}\r\n",
        body.len()
    );
    let _ = s.write_all(body);
}

/// Keeps a connection open and silent.
fn stall() {
    std::thread::sleep(STALL);
}

/// A server that accepts and never answers.
fn silent() -> (SocketAddr, Arc<AtomicUsize>) {
    serve(|_, _| stall())
}

/// The path of a request head.
fn path_of(head: &str) -> &str {
    head.split_whitespace().nth(1).unwrap_or("")
}

/// huggingface.co's listing of a repository with these files.
fn hf_listing(files: &[(&str, usize)]) -> Vec<u8> {
    let siblings: Vec<serde_json::Value> = files.iter().map(|(n, s)| serde_json::json!({"rfilename": n, "size": s})).collect();
    serde_json::json!({ "siblings": siblings }).to_string().into_bytes()
}

/// A configuration for hubs at these addresses: the deadlines of the small requests and the
/// stall timeout in the hundreds of milliseconds, a connection attempt as long as [`STALL`].
fn cfg(hf: SocketAddr, mirror: SocketAddr, hub: Hub) -> Cfg {
    Cfg {
        hf: format!("http://{hf}"),
        mirror_api: format!("http://{mirror}/Model:get"),
        hub: Some(hub),
        offline: false,
        check: Duration::from_millis(400),
        meta: Duration::from_millis(1200),
        connect: STALL,
        stall: Duration::from_millis(300),
        retries: 2,
        backoff: Duration::from_millis(10),
        down_for: Duration::from_secs(600),
        settle: Duration::from_millis(40),
        resolver: Arc::new(Eyeballs::system(STALL, STALL, Duration::from_millis(50))),
    }
}

/// [`cfg`] for one server that is not a hub (a file's host).
fn cfg_of(at: SocketAddr) -> Cfg {
    cfg(at, at, Hub::HuggingFace)
}

/// A new cache folder for one test, and the folder of `repo` in it.
fn cache(test: &str, repo: &str) -> (PathBuf, PathBuf) {
    let root = crate::testdir::path(&format!("hf-{test}"));
    let _ = std::fs::remove_dir_all(&root);
    let dir = root.join(repo.replace('/', "--"));
    std::fs::create_dir_all(&dir).unwrap();
    (root, dir)
}

/// A whole safetensors model in `dir`, as far as the hub client can tell.
fn cache_model(dir: &Path) {
    std::fs::write(dir.join("config.json"), b"{}").unwrap();
    std::fs::write(dir.join("model.safetensors"), b"weights").unwrap();
}

/// A repository whose names say nothing of its model's family (a fine-tune's): the draft's
/// kind is read from the first megabyte of the file, once, and kept in the cache folder. A
/// DeepSeek V4.1 draft is fetched by default; a draft of another kind, or one whose start the
/// hub does not give, is not.
#[test]
fn renamed_repository_draft_is_told_by_its_header() {
    use crate::deepseek4::tiny;
    use crate::dspark::{Decodes, Fetch};
    const ON_CPU: Fetch = Fetch::DefaultOn(Decodes::CPU);
    let made = crate::testdir::path("hf-head-made.gguf");
    let cfg = crate::config::DeepSeek4Config::from_json(tiny::v41_json(serde_json::json!({}))).unwrap();
    tiny::write_draft(&made, &cfg, 3, 5).unwrap();
    let ds4 = std::fs::read(&made).unwrap();
    std::fs::remove_file(&made).unwrap();
    // A `dflash` draft of another kind: its metadata whole, neither stages nor MLA layers.
    let mut other = b"GGUF".to_vec();
    other.extend(3u32.to_le_bytes());
    other.extend(0u64.to_le_bytes());
    other.extend(1u64.to_le_bytes());
    for s in ["general.architecture", "dflash"] {
        if s == "dflash" {
            other.extend(8u32.to_le_bytes());
        }
        other.extend((s.len() as u64).to_le_bytes());
        other.extend(s.as_bytes());
    }
    let (ds4_len, other_len) = (ds4.len() as u64, other.len() as u64);
    let ranges = Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
    let seen = ranges.clone();
    let (at, hits) = serve(move |head, s| {
        let range = head
            .lines()
            .find_map(|l| l.strip_prefix("Range: ").or_else(|| l.strip_prefix("range: ")))
            .unwrap_or("")
            .to_string();
        seen.lock().unwrap().push(format!("{} {range}", path_of(head)));
        match path_of(head) {
            // Its first bytes alone, as a hub answers a range: the pairs before the cut are read.
            "/ds4" => reply(s, "206 Partial Content", "", &ds4[..ds4.len() / 3]),
            "/other" => reply(s, "200 OK", "", &other),
            _ => reply(s, "404 Not Found", "", b""),
        }
    });
    let list_of = |draft: &str, size: u64| -> Listing {
        [
            (
                "Q4/Renamed-Q4-00001-of-00002.gguf".to_string(),
                (Some(8), Source::Inline(Vec::new())),
            ),
            (
                "Q4/Renamed-Q4-00002-of-00002.gguf".to_string(),
                (Some(8), Source::Inline(Vec::new())),
            ),
            (
                "dspark-renamed.gguf".to_string(),
                (Some(size), Source::Url(format!("http://{at}/{draft}"), None)),
            ),
        ]
        .into_iter()
        .collect()
    };
    let repo = "someone/Renamed-GGUF";
    let model = "Q4/Renamed-Q4-00001-of-00002.gguf";
    net::with_cfg(cfg_of(at), || {
        for (draft, size, default) in [("ds4", ds4_len, true), ("other", other_len, false), ("gone", 77, false)] {
            let (root, dir) = cache(&format!("head-{draft}"), repo);
            let list = list_of(draft, size);
            let want = default.then(|| "dspark-renamed.gguf".to_string());
            let before = hits.load(Ordering::SeqCst);
            assert_eq!(gguf_draft(repo, &list, &dir, model, ON_CPU), want, "{draft}");
            assert_eq!(hits.load(Ordering::SeqCst), before + 1, "{draft}");
            // The answer is kept; a hub that gave none is asked again.
            assert_eq!(gguf_draft(repo, &list, &dir, model, ON_CPU), want, "{draft}");
            let again = usize::from(draft == "gone");
            assert_eq!(hits.load(Ordering::SeqCst), before + 1 + again, "{draft}");
            // The notes are not a file of the repository, and never asked for when the draft
            // is not wanted or wanted whatever its kind.
            assert!(cached_listing(&dir).is_empty(), "{draft}");
            assert_eq!(gguf_draft(repo, &list, &dir, model, Fetch::None), None);
            assert_eq!(
                gguf_draft(repo, &list, &dir, model, Fetch::Any),
                Some("dspark-renamed.gguf".to_string())
            );
            assert_eq!(hits.load(Ordering::SeqCst), before + 1 + again, "{draft}");
            // Another size is another file.
            let list = list_of(draft, size + 1);
            gguf_draft(repo, &list, &dir, model, ON_CPU);
            assert_eq!(hits.load(Ordering::SeqCst), before + 2 + again, "{draft}");
            std::fs::remove_dir_all(&root).unwrap();
        }
    });
    let ranges = ranges.lock().unwrap();
    assert!(ranges.iter().all(|r| r.ends_with(" bytes=0-1048575")), "{ranges:?}");
}

#[test]
fn cached_model_loads_when_the_hub_never_answers() {
    let ((hf, hf_hits), (mirror, mirror_hits)) = (silent(), silent());
    let hits = move || (mirror_hits.load(Ordering::SeqCst), hf_hits.load(Ordering::SeqCst));
    let (root, dir) = cache("silent", "org/silent");
    cache_model(&dir);
    let mut c = cfg(hf, mirror, Hub::Auto);
    // Only the deadline of the whole listing can end the wait.
    c.stall = STALL;
    net::with_cfg(c.clone(), || {
        // The two hubs share the deadline: the mirror has half of it, huggingface.co the rest.
        let e = format!("{:#}", listing(&c, "org/silent", Duration::from_millis(400)).err().unwrap());
        assert!(e.contains("Model:get?key=org/silent: no answer within 200 ms; "), "{e}");
        assert!(e.contains("/api/models/org/silent?blobs=true: no answer within "), "{e}");
        assert_eq!(hits(), (1, 1));

        let t = Instant::now();
        assert_eq!(resolve("org/silent", Some(&root)).unwrap(), dir);
        let took = t.elapsed();
        assert_eq!(hits(), (2, 2));
        assert!(took >= Duration::from_millis(350) && took < SOON, "{took:?}");
        // While the hub is held to be down, a load the cache can serve does not ask at all.
        assert_eq!(resolve("org/silent", Some(&root)).unwrap(), dir);
        assert_eq!(plan("org/silent", Some(&root)).unwrap().missing(), 0);
        assert_eq!(resolve_files("org/silent", &["config.json"], Some(&root)).unwrap(), dir);
        assert_eq!(hits(), (2, 2));
    });
    std::fs::remove_dir_all(&root).unwrap();
}

#[test]
fn cached_model_loads_when_something_else_answers() {
    // A captive portal's page in place of the listing, and a server that is overloaded.
    let (portal, portal_hits) = serve(|_, s| reply(s, "200 OK", "Content-Type: text/html\r\n", b"<html>Sign in</html>"));
    let (busy, busy_hits) = serve(|_, s| reply(s, "503 Service Unavailable", "", b"later"));
    for (name, at, hits) in [("portal", portal, portal_hits), ("busy", busy, busy_hits)] {
        let repo = format!("org/{name}");
        let (root, dir) = cache(name, &repo);
        cache_model(&dir);
        net::with_cfg(cfg(at, at, Hub::Auto), || {
            assert_eq!(resolve(&repo, Some(&root)).unwrap(), dir);
        });
        // The mirror, then huggingface.co.
        assert_eq!(hits.load(Ordering::SeqCst), 2);
        std::fs::remove_dir_all(&root).unwrap();
    }
}

#[test]
fn offline_asks_nothing() {
    let (hub, hits) = serve(|_, s| reply(s, "200 OK", "", &hf_listing(&[("config.json", 2), ("model.safetensors", 7)])));
    let (root, dir) = cache("offline", "org/offline");
    let mut c = cfg(hub, hub, Hub::HuggingFace);
    c.offline = true;
    net::with_cfg(c, || {
        // Nothing of the repository in the cache.
        let e = format!("{:#}", resolve("org/offline", Some(&root)).unwrap_err());
        assert!(e.contains("offline") && e.contains("not in the cache"), "{e}");
        // A whole model: a folder with subfolders and a download that was interrupted beside it.
        cache_model(&dir);
        std::fs::create_dir_all(dir.join("1_Pooling")).unwrap();
        std::fs::write(dir.join("1_Pooling/config.json"), b"{}").unwrap();
        std::fs::write(dir.join("tokenizer.json.rsurlpart"), b"half").unwrap();
        std::fs::write(dir.join("empty.json"), b"").unwrap();
        let list = cached_listing(&dir);
        let mut names: Vec<&str> = list.keys().map(String::as_str).collect();
        names.sort_unstable();
        assert_eq!(names, ["1_Pooling/config.json", "config.json", "model.safetensors"]);
        assert_eq!(resolve("org/offline", Some(&root)).unwrap(), dir);
        let p = plan("org/offline", Some(&root)).unwrap();
        assert_eq!((p.missing(), p.total()), (0, 9));
        assert_eq!(
            resolve_files("org/offline", &["config.json", "absent.json"], Some(&root)).unwrap(),
            dir
        );
        assert_eq!(resolve_prefix("org/offline", "1_Pooling", Some(&root)).unwrap(), dir);
        assert_eq!(resolve_file("org/offline", Some(&root)).unwrap(), dir.join("model.safetensors"));
        // The weights gone: the load fails at once and says what the cache lacks.
        std::fs::remove_file(dir.join("model.safetensors")).unwrap();
        let e = format!("{:#}", resolve("org/offline", Some(&root)).unwrap_err());
        assert!(
            e.contains("offline")
                && e.contains("cannot serve this load")
                && e.contains("no weights found among the 2 files of it in the cache"),
            "{e}"
        );
        assert!(plan("org/offline", Some(&root)).is_err());
    });
    assert_eq!(hits.load(Ordering::SeqCst), 0);
    std::fs::remove_dir_all(&root).unwrap();
}

/// Under [`cache_only`] a thread asks no hub and fetches no file, whatever the process's
/// setting; the cache serves what it holds, and a plain GET (a request's media) still goes out.
#[test]
fn cache_only_asks_nothing() {
    let (hub, hits) = serve(|_, s| reply(s, "200 OK", "", &hf_listing(&[("config.json", 2), ("model.safetensors", 7)])));
    let (root, dir) = cache("cacheonly", "org/cacheonly");
    net::with_cfg(cfg(hub, hub, Hub::HuggingFace), || {
        assert!(!is_cache_only());
        cache_only(|| {
            assert!(is_cache_only());
            // Nothing of the repository in the cache: every way in says so, and asks nobody.
            for e in [
                resolve("org/cacheonly", Some(&root)).map(|_| ()),
                plan("org/cacheonly", Some(&root)).map(|_| ()),
                resolve_files("org/cacheonly", &["config.json"], Some(&root)).map(|_| ()),
                resolve_file("org/cacheonly", Some(&root)).map(|_| ()),
                resolve_gguf("org/cacheonly", "Q4_K_M", Some(&root)).map(|_| ()),
                resolve_diffusers("org/cacheonly", &[], Some(&root)).map(|_| ()),
                listing(&net::cfg(), "org/cacheonly", Duration::from_secs(1)).map(|_| ()),
            ] {
                let e = format!("{:#}", e.unwrap_err());
                assert!(e.contains(CACHE_ONLY_WHY), "{e}");
            }
            assert_eq!(hits.load(Ordering::SeqCst), 0);
            // A whole model in the cache loads from it.
            cache_model(&dir);
            assert_eq!(resolve("org/cacheonly", Some(&root)).unwrap(), dir);
            assert_eq!(plan("org/cacheonly", Some(&root)).unwrap().missing(), 0);
            // Its weights gone: the load fails, and still asks nobody.
            std::fs::remove_file(dir.join("model.safetensors")).unwrap();
            let e = format!("{:#}", resolve("org/cacheonly", Some(&root)).unwrap_err());
            assert!(e.contains(CACHE_ONLY_WHY) && e.contains("cannot serve this load"), "{e}");
            assert_eq!(hits.load(Ordering::SeqCst), 0);
            // Scopes nest, and the inner one's end does not end the outer one.
            cache_only(|| ());
            assert!(is_cache_only());
            // A thread started here is on its own.
            assert!(!std::thread::spawn(is_cache_only).join().unwrap());
            // Not a repository load: a URL a request names.
            assert!(http_get(&format!("http://{hub}/picture.png")).is_ok());
            assert_eq!(hits.load(Ordering::SeqCst), 1);
        });
        // Out of the scope the same load asks the hub, which is how the count above is known
        // to count: the listing, then the file the cache lacks.
        assert!(!is_cache_only());
        let _ = resolve("org/cacheonly", Some(&root));
        assert!(hits.load(Ordering::SeqCst) >= 3, "{}", hits.load(Ordering::SeqCst));
    });
    std::fs::remove_dir_all(&root).unwrap();
}

#[test]
fn offline_gguf_with_parts_and_without_projector() {
    let (hub, hits) = silent();
    let (root, dir) = cache("offline-gguf", "org/gguf");
    let mut c = cfg(hub, hub, Hub::Auto);
    c.offline = true;
    net::with_cfg(c, || {
        std::fs::create_dir_all(dir.join("Q4")).unwrap();
        std::fs::write(dir.join("Q4/x-Q4-00001-of-00002.gguf"), b"GGUF1").unwrap();
        // A part missing.
        let e = format!("{:#}", resolve_gguf("org/gguf", "Q4", Some(&root)).unwrap_err());
        assert!(e.contains("offline") && e.contains("x-Q4-00002-of-00002.gguf"), "{e}");
        assert!(plan("org/gguf:Q4", Some(&root)).is_err());
        std::fs::write(dir.join("Q4/x-Q4-00002-of-00002.gguf"), b"GGUF2").unwrap();
        // Whole, and no projector in the cache: none is asked for.
        assert_eq!(
            resolve_gguf("org/gguf", "Q4", Some(&root)).unwrap(),
            dir.join("Q4/x-Q4-00001-of-00002.gguf")
        );
        assert_eq!(plan("org/gguf:Q4", Some(&root)).unwrap().files.len(), 2);
    });
    assert_eq!(hits.load(Ordering::SeqCst), 0);
    std::fs::remove_dir_all(&root).unwrap();
}

#[test]
fn a_listing_the_load_needs_fails_within_its_bounds() {
    let (hub, _) = silent();
    let (root, _) = cache("needed", "org/needed");
    let mut c = cfg(hub, hub, Hub::HuggingFace);
    net::with_cfg(c.clone(), || {
        // The silence of the server ends the wait (300 ms).
        let t = Instant::now();
        let e = format!("{:#}", resolve("org/needed", Some(&root)).unwrap_err());
        assert!(e.contains("timed out"), "{e}");
        // Nothing cached: the error names the repository and says that no hub answered.
        assert!(
            e.starts_with("org/") && e.contains("the hub did not answer") && e.contains("is not in the cache"),
            "{e}"
        );
        assert!(t.elapsed() < SOON, "{:?}", t.elapsed());
    });
    // A server allowed to be silent for longer than the whole listing may take: the deadline of
    // the listing does (1.2 s).
    c.stall = STALL;
    net::with_cfg(c, || {
        let t = Instant::now();
        let e = format!("{:#}", resolve("org/needed", Some(&root)).unwrap_err());
        let took = t.elapsed();
        assert!(e.contains("no answer within 1.2 s"), "{e}");
        assert!(took >= Duration::from_millis(1100) && took < SOON, "{took:?}");
    });
    std::fs::remove_dir_all(&root).unwrap();
}

#[test]
fn an_incomplete_cache_and_a_silent_hub_say_both() {
    let (hub, hits) = silent();
    let (root, dir) = cache("incomplete", "org/incomplete");
    std::fs::write(dir.join("config.json"), b"{}").unwrap();
    net::with_cfg(cfg(hub, hub, Hub::HuggingFace), || {
        let t = Instant::now();
        let e = format!("{:#}", resolve("org/incomplete", Some(&root)).unwrap_err());
        // The short check, then the listing the load needs: one after the other, both bounded.
        assert!(t.elapsed() < SOON, "{:?}", t.elapsed());
        assert!(
            e.contains("the hub did not answer") && e.contains("no weights found among the 1 file of it in the cache"),
            "{e}"
        );
    });
    assert_eq!(hits.load(Ordering::SeqCst), 2);
    std::fs::remove_dir_all(&root).unwrap();
}

#[test]
fn a_body_that_stops_is_resumed() {
    let body: Arc<Vec<u8>> = Arc::new((0..200_000u32).map(|i| (i % 251) as u8).collect());
    let ranges = Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
    let (data, seen) = (body.clone(), ranges.clone());
    let (hub, _) = serve(move |head, s| {
        let n = data.len();
        match path_of(head) {
            p if p.starts_with("/api/models/") => reply(s, "200 OK", "", &hf_listing(&[("config.json", 2), ("model.safetensors", n)])),
            p if p.ends_with("/config.json") => reply(s, "200 OK", "", b"{}"),
            _ => {
                let range = head
                    .lines()
                    .find_map(|l| l.to_ascii_lowercase().strip_prefix("range: bytes=").map(str::to_string));
                seen.lock().unwrap().push(range.clone().unwrap_or_default());
                match range.and_then(|r| r.trim().trim_end_matches('-').parse::<usize>().ok()) {
                    // The first answer stops after 60 000 bytes and says nothing more.
                    None => {
                        let _ = write!(
                            s,
                            "HTTP/1.1 200 OK\r\nContent-Length: {n}\r\nAccept-Ranges: bytes\r\nETag: \"v1\"\r\n\r\n"
                        );
                        let _ = s.write_all(&data[..60_000]);
                        let _ = s.flush();
                        stall();
                    }
                    Some(from) => reply(
                        s,
                        "206 Partial Content",
                        &format!("Content-Range: bytes {from}-{}/{n}\r\nETag: \"v1\"\r\n", n - 1),
                        &data[from..],
                    ),
                }
            }
        }
    });
    let (root, dir) = cache("resume", "org/resume");
    net::with_cfg(cfg(hub, hub, Hub::HuggingFace), || {
        let t = Instant::now();
        assert_eq!(resolve("org/resume", Some(&root)).unwrap(), dir);
        // One stall timeout (300 ms), then the rest from where the first answer stopped.
        assert!(t.elapsed() < SOON, "{:?}", t.elapsed());
    });
    assert_eq!(std::fs::read(dir.join("model.safetensors")).unwrap(), *body);
    assert!(!dir.join("model.safetensors.rsurlpart").exists());
    let ranges = ranges.lock().unwrap();
    assert_eq!(ranges.len(), 2, "{ranges:?}");
    assert_eq!(ranges[0], "");
    let from: usize = ranges[1].trim().trim_end_matches('-').parse().unwrap();
    assert!(from > 0 && from <= 60_000, "{ranges:?}");
    std::fs::remove_dir_all(&root).unwrap();
}

#[test]
fn a_body_that_never_comes_gives_up() {
    let (hub, hits) = serve(|head, s| match path_of(head) {
        p if p.starts_with("/api/models/") => reply(s, "200 OK", "", &hf_listing(&[("config.json", 2), ("model.safetensors", 1000)])),
        p if p.ends_with("/config.json") => reply(s, "200 OK", "", b"{}"),
        _ => stall(),
    });
    let (root, dir) = cache("stuck", "org/stuck");
    net::with_cfg(cfg(hub, hub, Hub::HuggingFace), || {
        let t = Instant::now();
        let e = format!("{:#}", resolve("org/stuck", Some(&root)).unwrap_err());
        assert!(e.contains("download org/stuck/model.safetensors"), "{e}");
        // The first attempt and two retries, a stall timeout (300 ms) each.
        assert!(t.elapsed() < SOON, "{:?}", t.elapsed());
    });
    // The listing, config.json and three attempts at the weights.
    assert_eq!(hits.load(Ordering::SeqCst), 5);
    assert!(!dir.join("model.safetensors").exists());
    std::fs::remove_dir_all(&root).unwrap();
}

/// A resolver for a hub whose name has the addresses `addrs`, of which those in `dead` drop
/// every packet (the attempt waits out its timeout) and the others are dialled for real.
fn name_with(addrs: Vec<SocketAddr>, dead: Vec<SocketAddr>) -> Arc<Eyeballs> {
    Arc::new(Eyeballs::new(
        STALL,
        STALL,
        Duration::from_millis(50),
        Arc::new(move |_, _| Ok(addrs.clone())),
        Arc::new(move |a, t| {
            if dead.contains(&a) {
                std::thread::sleep(t);
                return Err(std::io::Error::new(std::io::ErrorKind::TimedOut, "connection timed out"));
            }
            TcpStream::connect_timeout(&a, t).map(drop)
        }),
    ))
}

#[test]
fn a_dead_first_address_costs_a_fraction_of_a_second() {
    let (live, hits) = serve(|head, s| match path_of(head) {
        p if p.starts_with("/api/models/") => reply(s, "200 OK", "", &hf_listing(&[("config.json", 2), ("model.safetensors", 7)])),
        p if p.ends_with("/config.json") => reply(s, "200 OK", "", b"{}"),
        _ => reply(s, "200 OK", "Accept-Ranges: bytes\r\n", b"weights"),
    });
    // The IPv6 address the name also has, and that the resolver gives first: its route went away.
    let dead: SocketAddr = format!("[2001:db8::1]:{}", live.port()).parse().unwrap();
    let (root, dir) = cache("eyeballs", "org/eyeballs");
    let mut c = cfg(live, live, Hub::HuggingFace);
    c.hf = format!("http://hub.test:{}", live.port());
    c.resolver = name_with(vec![dead, live], vec![dead]);
    net::with_cfg(c, || {
        let t = Instant::now();
        // The listing and two files, each on a new connection, with nothing in the cache.
        assert_eq!(resolve("org/eyeballs", Some(&root)).unwrap(), dir);
        assert!(t.elapsed() < SOON, "{:?}", t.elapsed());
    });
    assert_eq!(std::fs::read(dir.join("model.safetensors")).unwrap(), b"weights");
    // One connection of the race, then the three requests.
    assert_eq!(hits.load(Ordering::SeqCst), 4);
    std::fs::remove_dir_all(&root).unwrap();
}

#[test]
fn cached_model_loads_when_no_address_connects() {
    let (unused, hits) = silent();
    let addrs: Vec<SocketAddr> = vec![
        format!("[2001:db8::1]:{}", unused.port()).parse().unwrap(),
        format!("192.0.2.7:{}", unused.port()).parse().unwrap(),
    ];
    let (root, dir) = cache("connect", "org/connect");
    cache_model(&dir);
    let mut c = cfg(unused, unused, Hub::Auto);
    c.hf = format!("http://hub.test:{}", unused.port());
    c.mirror_api = format!("http://mirror.test:{}/Model:get", unused.port());
    // A connection attempt takes far longer than the check: the deadline of the whole listing
    // is what ends the wait.
    c.resolver = name_with(addrs.clone(), addrs);
    net::with_cfg(c, || {
        let t = Instant::now();
        assert_eq!(resolve("org/connect", Some(&root)).unwrap(), dir);
        let took = t.elapsed();
        assert!(took >= Duration::from_millis(350) && took < SOON, "{took:?}");
    });
    assert_eq!(hits.load(Ordering::SeqCst), 0);
    std::fs::remove_dir_all(&root).unwrap();
}

#[test]
fn a_projector_that_cannot_be_fetched_does_not_fail_the_load() {
    let (hub, hits) = serve(|head, s| match path_of(head) {
        p if p.starts_with("/api/models/") => reply(s, "200 OK", "", &hf_listing(&[("x-Q4.gguf", 5), ("mmproj-F16.gguf", 900)])),
        p if p.ends_with("/x-Q4.gguf") => reply(s, "200 OK", "Accept-Ranges: bytes\r\n", b"GGUF!"),
        _ => stall(),
    });
    let (root, dir) = cache("projector", "org/projector");
    net::with_cfg(cfg(hub, hub, Hub::HuggingFace), || {
        let t = Instant::now();
        assert_eq!(resolve_gguf("org/projector", "Q4", Some(&root)).unwrap(), dir.join("x-Q4.gguf"));
        assert!(t.elapsed() < SOON, "{:?}", t.elapsed());
        assert!(!dir.join("mmproj-F16.gguf").exists());
        // The listing, the model, three attempts at the projector.
        assert_eq!(hits.load(Ordering::SeqCst), 5);
        // With `mmproj none` it is not asked for: the listing alone.
        resolve_gguf_with("org/projector", "Q4", Some(&root), &crate::pixtral::Mmproj::None).unwrap();
        assert_eq!(hits.load(Ordering::SeqCst), 6);
    });
    std::fs::remove_dir_all(&root).unwrap();
}

#[test]
fn the_hub_saying_no_is_not_passed_over() {
    let (hub, _) = serve(|_, s| reply(s, "404 Not Found", "", b"{}"));
    let (root, dir) = cache("gone", "org/gone");
    cache_model(&dir);
    net::with_cfg(cfg(hub, hub, Hub::HuggingFace), || {
        let e = format!("{:#}", resolve("org/gone", Some(&root)).unwrap_err());
        assert!(e.contains("repository not found"), "{e}");
    });
    std::fs::remove_dir_all(&root).unwrap();
}

#[test]
fn the_token_goes_to_the_endpoint_only() {
    let a: SocketAddr = "127.0.0.1:8080".parse().unwrap();
    let c = cfg(a, a, Hub::Auto);
    assert!(c.is_hf("http://127.0.0.1:8080/org/x/resolve/main/config.json"));
    assert!(!c.is_hf("http://127.0.0.1:80801/org/x/resolve/main/config.json"));
    assert!(!c.is_hf("http://127.0.0.1:8080.example.com/x"));
    assert!(!c.is_hf("https://example.com/x"));
}

/// Opened once, by the test; a server's answer waits at it.
#[derive(Default)]
struct Gate(std::sync::Mutex<bool>, std::sync::Condvar);

impl Gate {
    fn open(&self) {
        *self.0.lock().unwrap() = true;
        self.1.notify_all();
    }

    fn pass(&self) {
        let mut open = self.0.lock().unwrap();
        while !*open {
            open = self.1.wait(open).unwrap();
        }
    }
}

fn sha256_hex(b: &[u8]) -> String {
    use purecrypto::hash::{Digest, Sha256};
    Sha256::digest(b).iter().map(|b| format!("{b:02x}")).collect()
}

/// huggingface.co's listing of a repository with a `config.json` and a `model.safetensors` kept
/// in LFS, whose content is `weights`.
fn lfs_listing(weights: &[u8]) -> Vec<u8> {
    serde_json::json!({ "siblings": [
        {"rfilename": "config.json", "size": 2},
        {"rfilename": "model.safetensors", "size": weights.len(), "lfs": {"sha256": sha256_hex(weights), "size": weights.len()}},
    ]})
    .to_string()
    .into_bytes()
}

/// Where a `Range: bytes=N-` request starts.
fn range_from(head: &str) -> Option<usize> {
    head.lines()
        .find_map(|l| l.to_ascii_lowercase().strip_prefix("range: bytes=").map(str::to_string))
        .and_then(|r| r.trim().trim_end_matches('-').parse().ok())
}

/// Two loads of one repository at once, as two requests of a server make them: the second
/// waits for the first one's download of the weights instead of writing the same part file
/// (which left a file of the right size and of zeros), and then finds them whole. The weights
/// are asked of the hub once.
#[test]
fn two_fetches_of_one_file_download_it_once() {
    use std::sync::mpsc;
    let body: Arc<Vec<u8>> = Arc::new((0..300_000u32).map(|i| (i % 251) as u8 + 1).collect());
    let (gets, gate) = (Arc::new(AtomicUsize::new(0)), Arc::new(Gate::default()));
    let (started, first_started) = mpsc::channel::<()>();
    let (data, count, wait, started) = (body.clone(), gets.clone(), gate.clone(), std::sync::Mutex::new(started));
    let (hub, _) = serve(move |head, s| {
        let n = data.len();
        match path_of(head) {
            p if p.starts_with("/api/models/") => reply(s, "200 OK", "", &lfs_listing(&data)),
            p if p.ends_with("/config.json") => reply(s, "200 OK", "", b"{}"),
            _ => {
                let first = count.fetch_add(1, Ordering::SeqCst) == 0;
                let from = range_from(head).unwrap_or(0);
                let _ = if from == 0 {
                    write!(
                        s,
                        "HTTP/1.1 200 OK\r\nContent-Length: {n}\r\nAccept-Ranges: bytes\r\nETag: \"v1\"\r\n\r\n"
                    )
                } else {
                    write!(
                        s,
                        "HTTP/1.1 206 Partial Content\r\nContent-Length: {}\r\nContent-Range: bytes {from}-{}/{n}\r\nETag: \"v1\"\r\n\r\n",
                        n - from,
                        n - 1
                    )
                };
                let half = from + (n - from) / 2;
                let _ = s.write_all(&data[from..half]);
                let _ = s.flush();
                // The first download stays half done until the test has seen the second wait.
                if first {
                    started.lock().unwrap().send(()).unwrap();
                    wait.pass();
                }
                let _ = s.write_all(&data[half..]);
            }
        }
    });
    let (root, dir) = cache("twice", "org/twice");
    let mut c = cfg(hub, hub, Hub::HuggingFace);
    // (The held answer is not a stalled one.)
    c.stall = STALL;
    let load = |waits: Option<mpsc::Sender<()>>| {
        let (c, root) = (c.clone(), root.clone());
        std::thread::spawn(move || {
            net::with_cfg(c, || {
                let mut hook = |p: &Progress| {
                    if let Some(w) = &waits
                        && p.file == "model.safetensors"
                    {
                        let _ = w.send(());
                    }
                    true
                };
                with_progress(&mut hook, || resolve("org/twice", Some(&root)))
            })
        })
    };
    let a = load(None);
    first_started.recv_timeout(STALL).unwrap();
    // The second load reports on the weights for the first time when it waits for them.
    let (waits, waiting) = mpsc::channel();
    let b = load(Some(waits));
    waiting.recv_timeout(STALL).unwrap();
    assert_eq!(gets.load(Ordering::SeqCst), 1);
    assert!(!dir.join("model.safetensors").exists());
    gate.open();
    assert_eq!(a.join().unwrap().unwrap(), dir);
    assert_eq!(b.join().unwrap().unwrap(), dir);
    assert_eq!(gets.load(Ordering::SeqCst), 1);
    assert!(std::fs::read(dir.join("model.safetensors")).unwrap() == *body);
    assert!(!dir.join("model.safetensors.rsurlpart").exists());
    // The lock files are not files of the repository.
    assert!(lock::path(&dir, "model.safetensors").exists());
    let mut cached: Vec<String> = cached_listing(&dir).into_keys().collect();
    cached.sort();
    assert_eq!(cached, ["config.json", "model.safetensors"]);
    std::fs::remove_dir_all(&root).unwrap();
}

/// The hub's listing gives the SHA-256 of a file kept in LFS: a download of the right size
/// and other content is not given its final name. It is fetched once more from the first
/// byte; content that is wrong again fails the load, and nothing of it stays in the cache.
#[test]
fn a_download_with_other_content_is_not_kept() {
    let body: Arc<Vec<u8>> = Arc::new((0..100_000u32).map(|i| (i % 251) as u8 + 1).collect());
    // How many of the answers have zeros for content.
    for bad in [1, 2] {
        let gets = Arc::new(AtomicUsize::new(0));
        let (data, count) = (body.clone(), gets.clone());
        let (hub, _) = serve(move |head, s| match path_of(head) {
            p if p.starts_with("/api/models/") => reply(s, "200 OK", "", &lfs_listing(&data)),
            p if p.ends_with("/config.json") => reply(s, "200 OK", "", b"{}"),
            _ => {
                assert_eq!(range_from(head), None, "a fetch from the start");
                if count.fetch_add(1, Ordering::SeqCst) < bad {
                    reply(s, "200 OK", "Accept-Ranges: bytes\r\n", &vec![0; data.len()])
                } else {
                    reply(s, "200 OK", "Accept-Ranges: bytes\r\n", &data)
                }
            }
        });
        let (root, dir) = cache(&format!("content-{bad}"), "org/content");
        let at = dir.join("model.safetensors");
        net::with_cfg(cfg(hub, hub, Hub::HuggingFace), || {
            let r = resolve("org/content", Some(&root));
            if bad == 1 {
                assert_eq!(r.unwrap(), dir);
                assert!(std::fs::read(&at).unwrap() == *body);
            } else {
                let e = format!("{:#}", r.unwrap_err());
                assert!(e.contains("org/content/model.safetensors") && e.contains(&sha256_hex(&body)), "{e}");
                assert!(!at.exists());
            }
        });
        assert_eq!(gets.load(Ordering::SeqCst), 2);
        assert!(!dir.join("model.safetensors.rsurlpart").exists());
        std::fs::remove_dir_all(&root).unwrap();
    }
}

/// A file whose publisher gives its MD5 ([`fetch_url_md5`], GigaAM's CDN checkpoints): a
/// download that does not have it is fetched once more and refused the second time, and a
/// cached file that does not have it (an earlier download damaged without a word) is removed
/// and fetched again; a cached file that has it is read once, then recorded.
#[test]
fn a_download_is_checked_against_its_md5() {
    let body: Arc<Vec<u8>> = Arc::new((0..50_000u32).map(|i| (i % 249) as u8 + 3).collect());
    let md5: String = purecrypto::hash::md5(&body).iter().map(|b| format!("{b:02x}")).collect();
    for bad in [0, 1, 2] {
        let gets = Arc::new(AtomicUsize::new(0));
        let (data, count) = (body.clone(), gets.clone());
        let (host, _) = serve(move |_, s| {
            if count.fetch_add(1, Ordering::SeqCst) < bad {
                let mut other = data.to_vec();
                other[100] ^= 1;
                reply(s, "200 OK", "Accept-Ranges: bytes\r\n", &other)
            } else {
                reply(s, "200 OK", "Accept-Ranges: bytes\r\n", &data)
            }
        });
        let (root, dir) = cache(&format!("md5-{bad}"), "gigaam--x");
        let at = dir.join("x.ckpt");
        let url = format!("http://{host}/x.ckpt");
        net::with_cfg(cfg_of(host), || {
            let r = fetch_url_md5("gigaam:x", &dir, "x.ckpt", &url, &md5);
            if bad < 2 {
                assert_eq!(r.unwrap(), at);
                assert!(std::fs::read(&at).unwrap() == *body);
                assert_eq!(integrity::recorded(&dir, "x.ckpt"), integrity::unhex::<16>(&md5).map(Sum::Md5));
            } else {
                let e = format!("{:#}", r.unwrap_err());
                assert!(e.contains("x.ckpt") && e.contains(&md5), "{e}");
                assert!(!at.exists());
            }
        });
        assert_eq!(gets.load(Ordering::SeqCst), bad.min(1) + 1);
        // A cached copy that was damaged: removed and fetched again.
        if bad == 0 {
            let mut damaged = body.to_vec();
            damaged[7] ^= 0x40;
            std::fs::write(&at, &damaged).unwrap();
            net::with_cfg(cfg_of(host), || fetch_url_md5("gigaam:x", &dir, "x.ckpt", &url, &md5).unwrap());
            assert!(std::fs::read(&at).unwrap() == *body);
            assert_eq!(gets.load(Ordering::SeqCst), 2);
            // A good cached copy without a record: checked, recorded, not fetched.
            integrity::forget(&dir, "x.ckpt");
            net::with_cfg(cfg_of(host), || fetch_url_md5("gigaam:x", &dir, "x.ckpt", &url, &md5).unwrap());
            assert_eq!(gets.load(Ordering::SeqCst), 2);
            assert!(integrity::recorded(&dir, "x.ckpt").is_some());
        }
        std::fs::remove_dir_all(&root).unwrap();
    }
}

#[test]
fn plan_distinguishes_equal_size_revisions_without_replacing_or_hashing_weights() {
    let (hub, _) = serve(move |head, s| {
        assert!(path_of(head).starts_with("/api/models/"));
        reply(s, "200 OK", "", &lfs_listing(b"weights"))
    });
    let (root, dir) = cache("plan-records", "org/revisions");
    let name = "model.safetensors";
    let path = dir.join(name);
    let part = part_file(&path);
    let inspect = || plan("org/revisions/model.safetensors", Some(&root)).unwrap();
    let check = |state, missing| {
        let result = inspect();
        assert_eq!(result.files[0].cache, state);
        assert_eq!(result.missing(), missing);
        assert_eq!(result.to_json()["changed_files"], u64::from(state == CacheState::Changed));
    };
    net::with_cfg(cfg_of(hub), || {
        check(CacheState::Missing, 7);
        std::fs::write(&part, b"part with a trailer").unwrap();
        check(CacheState::Partial, 7);
        std::fs::remove_file(part).unwrap();
        for bytes in [&b"w"[..], b"too many bytes"] {
            std::fs::write(&path, bytes).unwrap();
            check(CacheState::WrongSize, 7);
        }
        let record = |body: &[u8]| {
            std::fs::write(&path, body).unwrap();
            let hash = integrity::sum_of_bytes(body, &Sum::Sha256([0; 32]));
            integrity::record(&dir, name, &hash).unwrap();
        };
        std::fs::write(&path, b"WEIGHTS").unwrap();
        check(CacheState::Unverified, 0);
        assert_eq!(integrity::recorded(&dir, name), None);
        record(b"WEIGHTS");
        check(CacheState::Changed, 0);
        assert_eq!(inspect().to_json()["files"][0]["cache"], "changed");
        assert_eq!(std::fs::read(&path).unwrap(), b"WEIGHTS");
        cache_only(|| check(CacheState::Recorded, 0));
        record(b"weights");
        check(CacheState::Matches, 0);
        // A previously recorded file can be cancelled too, even though
        // verification does not have to read any weight bytes.
        let result = with_progress(&mut |_| false, || verify("org/revisions/model.safetensors", Some(&root), false));
        assert!(result.unwrap_err().to_string().contains("cancelled"));
        assert_eq!(std::fs::read(&path).unwrap(), b"weights");
        let modified = std::fs::metadata(&path).unwrap().modified().unwrap();
        std::fs::File::options()
            .write(true)
            .open(&path)
            .unwrap()
            .set_modified(modified - Duration::from_secs(10))
            .unwrap();
        check(CacheState::Unverified, 0);
    });
    std::fs::remove_dir_all(root).unwrap();
}

/// A repository that lists one content under several names (builds that share parts): the
/// second name is a link to the first, verified, file and is not downloaded, and the plan
/// counts it as there. A file that changed since it was verified is not linked to.
#[test]
fn the_same_content_under_another_name_is_linked() {
    let body: Arc<Vec<u8>> = Arc::new((0..100_000u32).map(|i| (i % 249) as u8 + 1).collect());
    let gets = Arc::new(AtomicUsize::new(0));
    let (data, count) = (body.clone(), gets.clone());
    let (hub, _) = serve(move |head, s| match path_of(head) {
        p if p.starts_with("/api/models/") => {
            let lfs = serde_json::json!({"sha256": sha256_hex(&data), "size": data.len()});
            let files: Vec<serde_json::Value> = ["a/part.gguf", "b/part.gguf", "c/part.gguf"]
                .iter()
                .map(|n| serde_json::json!({"rfilename": n, "size": data.len(), "lfs": lfs}))
                .collect();
            reply(s, "200 OK", "", serde_json::json!({ "siblings": files }).to_string().as_bytes())
        }
        _ => {
            count.fetch_add(1, Ordering::SeqCst);
            reply(s, "200 OK", "Accept-Ranges: bytes\r\n", &data)
        }
    });
    let (root, dir) = cache("same-content", "org/same");
    net::with_cfg(cfg(hub, hub, Hub::HuggingFace), || {
        let n = body.len() as u64;
        assert_eq!(plan("org/same/b/part.gguf", Some(&root)).unwrap().missing(), n);
        let a = resolve_file("org/same/a/part.gguf", Some(&root)).unwrap();
        assert_eq!(gets.load(Ordering::SeqCst), 1);
        let reuse = plan("org/same/b/part.gguf", Some(&root)).unwrap();
        assert_eq!(reuse.missing(), 0);
        assert_eq!(reuse.files[0].cache, CacheState::Reusable);
        let b = resolve_file("org/same/b/part.gguf", Some(&root)).unwrap();
        assert_eq!(gets.load(Ordering::SeqCst), 1, "the second name was downloaded");
        assert!(std::fs::read(&b).unwrap() == *body);
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            assert_eq!(std::fs::metadata(&a).unwrap().ino(), std::fs::metadata(&b).unwrap().ino());
        }
        assert!(integrity::recorded(&dir, "b/part.gguf").is_some());
        // Both changed (they are one file): neither is what was verified, and the third name
        // is downloaded.
        std::fs::write(&a, vec![7u8; body.len() - 1]).unwrap();
        assert_eq!(plan("org/same/c/part.gguf", Some(&root)).unwrap().missing(), n);
        let c = resolve_file("org/same/c/part.gguf", Some(&root)).unwrap();
        assert_eq!(gets.load(Ordering::SeqCst), 2);
        assert!(std::fs::read(&c).unwrap() == *body);
    });
    std::fs::remove_dir_all(&root).unwrap();
}

#[test]
fn sha256_of_a_listing() {
    let h = sha256_of_hex(&sha256_hex(b"abc")).unwrap();
    assert_eq!((h[0], h[31]), (0xba, 0xad));
    for bad in ["", "ba78", &"g".repeat(64), &format!("+{}", "a".repeat(63)), &"a".repeat(66)] {
        assert_eq!(sha256_of_hex(bad), None, "{bad}");
    }
}

/// A listing (or an index) naming a file outside the repository's folder: refused before
/// anything is written, wherever the name points.
#[test]
fn file_names_out_of_the_cache_folder_are_refused() {
    let (root, dir) = cache("traversal", "org/repo");
    for name in ["../evil.txt", "a/../../evil.txt", "/tmp/evil.txt", "./x/../../evil.txt"] {
        let e = fetch_file("org/repo", &dir, name, Some(4), &Source::Inline(b"evil".to_vec()), 1, 1).unwrap_err();
        assert!(e.to_string().contains("refusing"), "{name}: {e}");
    }
    assert!(!root.join("evil.txt").exists() && !root.join("org--repo").join("evil.txt").exists());
    // A name in a subfolder is a path inside it.
    fetch_file("org/repo", &dir, "sub/ok.txt", Some(2), &Source::Inline(b"ok".to_vec()), 1, 1).unwrap();
    assert_eq!(std::fs::read(dir.join("sub/ok.txt")).unwrap(), b"ok");
    std::fs::remove_dir_all(&root).unwrap();
}

mod integrity_tests;

#[test]
fn qwen_image_service_name_never_substitutes_a_different_model() {
    let (at, hits) = serve(|head, s| {
        assert!(path_of(head).starts_with("/api/models/Qwen/Qwen-Image-3.5?"));
        reply(s, "401 Unauthorized", "", b"{}");
    });
    let (root, dir) = cache("hosted-image", "Qwen/Qwen-Image-3.5");
    net::with_cfg(cfg_of(at), || {
        let err = resolve("qwen-image-3.5", Some(&root)).unwrap_err();
        assert!(err.to_string().contains("QwenCloud"));
        assert_eq!(hits.load(Ordering::SeqCst), 0);
        let err = resolve("Qwen/Qwen-Image-3.5", Some(&root)).unwrap_err();
        let msg = format!("{err:#}");
        assert!(msg.contains("QwenCloud") && msg.contains("401"), "{msg}");
        let local = root.join("Qwen-Image-3.5");
        std::fs::create_dir_all(&local).unwrap();
        assert_eq!(resolve(local.to_str().unwrap(), Some(&root)).unwrap(), local);
    });
    let mut offline = cfg_of(at);
    offline.offline = true;
    net::with_cfg(offline, || {
        for spec in ["Qwen/Qwen-Image-3.5", "qwen/qwen-image-3.5@main"] {
            let msg = resolve(spec, Some(&root)).unwrap_err().to_string();
            assert!(
                msg.contains("offline") && msg.contains("3.5 weights") && msg.contains("2.1-Turbo"),
                "{msg}"
            );
        }
        cache_model(&dir);
        assert_eq!(resolve("Qwen/Qwen-Image-3.5", Some(&root)).unwrap(), dir);
    });
    assert_eq!(hits.load(Ordering::SeqCst), 1);
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn jeff_router_pins_the_trained_base_and_downloads_both_adapters() {
    use crate::decide::jeff::{BASE, BASE_FILES, REPO, ROUTER_FILES};
    let (base, rev) = BASE.split_once('@').unwrap();
    assert_eq!(rev, "398768e9104be9894b48244f87faca4e120186f2");
    let (hub, hits) = serve(move |head, stream| {
        let path = path_of(head);
        if let Some(repo) = path.strip_prefix("/api/models/") {
            let names = if repo == format!("{REPO}?blobs=true") {
                ROUTER_FILES
            } else {
                assert_eq!(repo, format!("{base}/revision/{rev}?blobs=true"));
                BASE_FILES
            };
            let files: Vec<_> = names
                .iter()
                .map(|name| {
                    serde_json::json!({
                        "rfilename":name,"size":name.len(),"lfs":{"size":name.len(),"sha256":sha256_hex(name.as_bytes())}
                    })
                })
                .collect();
            reply(stream, "200 OK", "", serde_json::json!({"siblings":files}).to_string().as_bytes());
        } else {
            let name = if let Some(name) = path.strip_prefix(&format!("/{REPO}/resolve/main/")) {
                assert!(ROUTER_FILES.contains(&name), "{path}");
                name
            } else {
                let name = path.strip_prefix(&format!("/{base}/resolve/{rev}/")).unwrap();
                assert!(BASE_FILES.contains(&name), "{path}");
                name
            };
            reply(stream, "200 OK", "", name.as_bytes());
        }
    });
    let (root, dir) = cache("jeff", REPO);
    net::with_cfg(cfg_of(hub), || {
        let before = plan(REPO, Some(&root)).unwrap();
        assert_eq!(before.files.len(), BASE_FILES.len() + ROUTER_FILES.len());
        assert_eq!(resolve(REPO, Some(&root)).unwrap(), dir);
        assert_eq!(plan(REPO, Some(&root)).unwrap().missing(), 0);
        assert_eq!(crate::model_cache::entry_at(&dir).unwrap().specs(), [REPO]);
        assert!(matches_sha256(&dir, "model.safetensors", &sha256_hex(b"model.safetensors")).unwrap());
    });
    let before = hits.load(Ordering::SeqCst);
    let mut offline = cfg_of(hub);
    offline.offline = true;
    net::with_cfg(offline, || {
        assert_eq!(resolve(REPO, Some(&root)).unwrap(), dir);
        for sub in ["ajax-router", "ajax-think-router"] {
            let spec = format!("{REPO}/{sub}");
            assert_eq!(crate::engine::resolve_decision(&spec, Some(&root)).unwrap(), dir.join(sub));
        }
        std::fs::remove_file(dir.join("ajax-think-router/readout.safetensors")).unwrap();
        assert!(crate::model_cache::entry_at(&dir).unwrap().specs().is_empty());
        assert!(resolve(REPO, Some(&root)).is_err());
    });
    assert_eq!(hits.load(Ordering::SeqCst), before);
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn omni_pipeline_uses_one_gguf_and_shared_qwen_components() {
    use crate::qwen_image::omni::{BASE, BASE_FILES, REPO, TRANSFORMER};
    let shared = "text_encoder/model-00001-of-00004.safetensors";
    let (hub, hits) = serve(move |head, stream| {
        let path = path_of(head);
        if path.starts_with("/api/models/") {
            let files: Vec<_> = if path.contains(REPO) {
                vec![TRANSFORMER, "original-Q4_K_M.gguf", "omni_v0.2/unused-Q8_0.gguf"]
            } else {
                assert!(path.contains(BASE), "{path}");
                BASE_FILES
                    .iter()
                    .copied()
                    .chain(["transformer/diffusion_pytorch_model.safetensors"])
                    .collect()
            };
            let files: Vec<_> = files.into_iter().map(|name| {
                serde_json::json!({"rfilename":name,"size":name.len(),"lfs":{"size":name.len(),"sha256":sha256_hex(name.as_bytes())}})
            }).collect();
            reply(stream, "200 OK", "", serde_json::json!({"siblings":files}).to_string().as_bytes());
        } else {
            let (repo, name) = path.trim_start_matches('/').split_once("/resolve/main/").unwrap();
            assert!(
                (repo == BASE && BASE_FILES.contains(&name)) || (repo == REPO && name == TRANSFORMER),
                "{path}"
            );
            reply(stream, "200 OK", "", name.as_bytes());
        }
    });
    let (root, dir) = cache("omni", REPO);
    net::with_cfg(cfg_of(hub), || {
        let plan_before = plan(REPO, Some(&root)).unwrap();
        assert_eq!(plan_before.files.len(), BASE_FILES.len() + 1);
        assert_eq!(plan_before.total(), plan_before.missing());
        let existing = resolve_file(&format!("{BASE}/{shared}"), Some(&root)).unwrap();
        assert_eq!(
            plan(REPO, Some(&root)).unwrap().missing() + shared.len() as u64,
            plan_before.total()
        );
        assert_eq!(resolve(REPO, Some(&root)).unwrap(), dir);
        assert!(qwen21_pipeline(REPO).unwrap().ready(&dir));
        assert_eq!(plan(REPO, Some(&root)).unwrap().missing(), 0);
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            assert_eq!(existing.metadata().unwrap().ino(), dir.join(shared).metadata().unwrap().ino());
        }
        assert_eq!(std::fs::read(existing).unwrap(), shared.as_bytes());
        let report = verify(REPO, Some(&root), false).unwrap();
        assert_eq!(report.count(Checked::Recorded), BASE_FILES.len() + 1);
        // Refetch only the changed component from its proper origin.
        std::fs::write(dir.join(TRANSFORMER), b"truncated").unwrap();
        assert_eq!(verify(REPO, Some(&root), true).unwrap().count(Checked::Refetched), 1);
        assert_eq!(std::fs::read(dir.join(TRANSFORMER)).unwrap(), TRANSFORMER.as_bytes());
        assert_eq!(crate::model_cache::entry_at(&dir).unwrap().specs(), [REPO]);
    });
    let before = hits.load(Ordering::SeqCst);
    let mut offline = cfg_of(hub);
    offline.offline = true;
    net::with_cfg(offline, || {
        assert_eq!(resolve(REPO, Some(&root)).unwrap(), dir);
        std::fs::remove_file(dir.join(shared)).unwrap();
        assert!(!qwen21_pipeline(REPO).unwrap().ready(&dir));
        assert!(crate::model_cache::entry_at(&dir).unwrap().specs().is_empty());
        assert!(resolve(REPO, Some(&root)).unwrap_err().to_string().contains(shared));
    });
    assert_eq!(hits.load(Ordering::SeqCst), before);
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn heretic_pipeline_composes_gguf_pair_with_base_transformer() {
    use crate::qwen_image::heretic::{BASE_FILES, ENCODER, PROJECTOR, REPO};
    use crate::qwen_image::omni::BASE;
    const OTHER: &str = "qwen3vl_8b_heretic-Q8_0.gguf";
    let (hub, hits) = serve(|head, stream| {
        let path = path_of(head);
        if path.starts_with("/api/models/") {
            let names = if path.contains(REPO) {
                vec![ENCODER, PROJECTOR, OTHER, "unused.safetensors"]
            } else {
                assert!(path.contains(BASE));
                BASE_FILES.iter().copied().chain(["text_encoder/model.safetensors"]).collect()
            };
            let files: Vec<_> = names.into_iter().map(|name| {
                serde_json::json!({"rfilename":name,"size":name.len(),"lfs":{"size":name.len(),"sha256":sha256_hex(name.as_bytes())}})
            }).collect();
            reply(stream, "200 OK", "", serde_json::json!({"siblings":files}).to_string().as_bytes());
        } else {
            let (repo, name) = path.trim_start_matches('/').split_once("/resolve/main/").unwrap();
            assert!(
                (repo == BASE && BASE_FILES.contains(&name)) || (repo == REPO && [ENCODER, PROJECTOR, OTHER].contains(&name)),
                "{path}"
            );
            reply(stream, "200 OK", "", name.as_bytes());
        }
    });
    let (root, dir) = cache("heretic", REPO);
    net::with_cfg(cfg_of(hub), || {
        let q8 = format!("{REPO}:Q8_0");
        assert_eq!(resolve(&q8, Some(&root)).unwrap(), dir.join(OTHER));
        assert!(dir.join(PROJECTOR).is_file());
        assert!(!qwen21_pipeline(REPO).unwrap().ready(&dir));
        assert!(crate::model_cache::entry_at(&dir).unwrap().specs().is_empty());
        let before = plan(REPO, Some(&root)).unwrap();
        assert_eq!(before.files.len(), BASE_FILES.len() + 2);
        assert_eq!(before.missing() + PROJECTOR.len() as u64, before.total());
        let shared = BASE_FILES[2];
        resolve_file(&format!("{BASE}/{shared}"), Some(&root)).unwrap();
        assert_eq!(plan(REPO, Some(&root)).unwrap().missing() + shared.len() as u64, before.missing());
        assert_eq!(resolve(REPO, Some(&root)).unwrap(), dir);
        assert!(!dir.join("text_encoder").exists());
        assert!(qwen21_pipeline(REPO).unwrap().ready(&dir));
        assert_eq!(crate::model_cache::entry_at(&dir).unwrap().specs(), [REPO]);
        assert_eq!(
            verify(REPO, Some(&root), false).unwrap().count(Checked::Recorded),
            BASE_FILES.len() + 2
        );
        for name in [PROJECTOR, "vae/config.json"] {
            std::fs::write(dir.join(name), b"truncated").unwrap();
            assert_eq!(verify(REPO, Some(&root), true).unwrap().count(Checked::Refetched), 1);
            assert_eq!(std::fs::read(dir.join(name)).unwrap(), name.as_bytes());
        }
    });
    let before = hits.load(Ordering::SeqCst);
    let mut offline = cfg_of(hub);
    offline.offline = true;
    net::with_cfg(offline, || {
        assert_eq!(resolve(REPO, Some(&root)).unwrap(), dir);
        std::fs::remove_file(dir.join(PROJECTOR)).unwrap();
        assert!(!qwen21_pipeline(REPO).unwrap().ready(&dir));
        assert!(resolve(REPO, Some(&root)).unwrap_err().to_string().contains(PROJECTOR));
    });
    assert_eq!(hits.load(Ordering::SeqCst), before);
    std::fs::remove_dir_all(root).unwrap();
}

/// A CivitAI file: the version is looked up, its file fetched through the redirect to a storage
/// host and checked; the account's key goes to CivitAI's host and not to the storage host; a
/// version in the cache is served without a request, and a model named alone falls back to the
/// cache's newest version when CivitAI does not answer.
#[test]
fn a_civitai_file_is_fetched_with_the_accounts_key_and_kept() {
    let body: &'static [u8] = b"\x02\0\0\0\0\0\0\0{}a LoRA, as far as this test goes";
    let sha = integrity::sum_of_bytes(body, &Sum::Sha256([0; 32])).hex().to_uppercase();
    let keyed_blob = Arc::new(AtomicUsize::new(0));
    let down = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let (keyed, is_down) = (keyed_blob.clone(), down.clone());
    let (at, hits) = serve(move |head, s| {
        let lower = head.to_ascii_lowercase();
        let host = lower
            .lines()
            .find_map(|l| l.strip_prefix("host: "))
            .unwrap_or("")
            .trim()
            .to_string();
        let port = host.rsplit_once(':').map_or("", |(_, p)| p).to_string();
        let key = lower.contains("authorization: bearer key-1");
        let version = |id: u64| {
            serde_json::json!({
                "id": id, "modelId": 7, "name": "v2", "baseModel": "SDXL 1.0", "trainedWords": ["ink"],
                "model": {"name": "Ink", "type": "LORA"},
                "files": [{"name": "ink.safetensors", "type": "Model", "primary": true, "hashes": {"SHA256": sha},
                           "downloadUrl": format!("http://{host}/api/download/models/{id}")}]
            })
        };
        if is_down.load(Ordering::SeqCst) {
            return reply(s, "503 Service Unavailable", "", b"{}");
        }
        match path_of(head) {
            "/api/v1/models/7" => {
                let j = serde_json::json!({"name": "Ink", "type": "LORA", "modelVersions": [version(9), version(8)]});
                reply(s, "200 OK", "", j.to_string().as_bytes())
            }
            "/api/v1/model-versions/9" => reply(s, "200 OK", "", version(9).to_string().as_bytes()),
            "/api/v1/model-versions/8" => reply(s, "200 OK", "", version(8).to_string().as_bytes()),
            "/api/download/models/9" | "/api/download/models/8" if !key => reply(s, "401 Unauthorized", "", b"{}"),
            // The storage host: another name of this server.
            "/api/download/models/9" | "/api/download/models/8" => reply(
                s,
                "307 Temporary Redirect",
                &format!("Location: http://localhost:{port}/blob\r\n"),
                b"",
            ),
            "/blob" => {
                if lower.contains("authorization:") {
                    keyed.fetch_add(1, Ordering::SeqCst);
                }
                reply(s, "200 OK", "", body)
            }
            _ => reply(s, "404 Not Found", "", b"{}"),
        }
    });
    let (root, dir) = cache("civitai", "civitai/7");
    let host = format!("http://{at}");
    net::with_cfg(cfg_of(at), || {
        // Without a key: what to do about it.
        civitai::with_host(&host, None, || {
            let e = format!("{:#}", resolve_file("civitai:7@9", Some(&root)).unwrap_err());
            assert!(
                e.contains("CIVITAI_TOKEN") && e.contains("logged-in") && e.contains("civitai-key"),
                "{e}"
            );
            assert!(!dir.join("9/ink.safetensors").exists());
        });
        civitai::with_host(&host, Some("key-1"), || {
            let p = resolve_file("civitai:7@9", Some(&root)).unwrap();
            assert_eq!(p, dir.join("9/ink.safetensors"));
            assert_eq!(std::fs::read(&p).unwrap(), body);
            assert_eq!(keyed_blob.load(Ordering::SeqCst), 0, "the key went to the storage host");
            assert!(dir.join("9/civitai.json").is_file());
            // In the cache: no request, by any of its names.
            let before = hits.load(Ordering::SeqCst);
            for spec in ["civitai:7@9", "civitai:@9", "urn:air:sdxl:lora:civitai:7@9", &format!("{host}/x")] {
                if let Some(r) = civitai::parse(spec) {
                    assert_eq!(civitai::resolve(spec, r, Some(&root)).unwrap(), p, "{spec}");
                }
            }
            assert_eq!(hits.load(Ordering::SeqCst), before);
            // The model alone is its newest version, which is asked for; an older one is its own.
            assert_eq!(resolve_file("civitai:7", Some(&root)).unwrap(), p);
            assert!(hits.load(Ordering::SeqCst) > before);
            assert_eq!(resolve_file("civitai:7@8", Some(&root)).unwrap(), dir.join("8/ink.safetensors"));
            // A version of another model than the one named.
            let e = format!("{:#}", resolve_file("civitai:6@9", Some(&root)).unwrap_err());
            assert!(e.contains("of model 7"), "{e}");
            // CivitAI does not answer: the newest version of the cache; one it lacks is an error.
            down.store(true, Ordering::SeqCst);
            assert_eq!(resolve_file("civitai:7", Some(&root)).unwrap(), p);
            assert!(resolve_file("civitai:7@5", Some(&root)).is_err());
        });
        down.store(false, Ordering::SeqCst);
        std::fs::remove_dir_all(dir.join("8")).unwrap();
    });
    // Offline: the cache alone.
    let mut c = cfg_of(at);
    c.offline = true;
    net::with_cfg(c, || {
        civitai::with_host(&host, Some("key-1"), || {
            assert_eq!(resolve_file("civitai:7", Some(&root)).unwrap(), dir.join("9/ink.safetensors"));
            let e = format!("{:#}", resolve_file("civitai:7@8", Some(&root)).unwrap_err());
            assert!(e.contains("offline") && e.contains("not in the cache"), "{e}");
        });
    });
    // A model is not a file of CivitAI.
    let e = format!("{:#}", resolve("civitai:7", Some(&root)).unwrap_err());
    assert!(e.contains("--lora civitai:7"), "{e}");
}
