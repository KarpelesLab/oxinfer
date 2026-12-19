//! Every Metal dispatch of the crate is held to what its pipeline takes on the device.
//!
//! A kernel dispatched with more threads a threadgroup than its pipeline's
//! `maxTotalThreadsPerThreadgroup` computes something else without an error (docs/platforms.md,
//! "Threads a threadgroup"). `src/metal_guard.rs` is the one place that sets a pipeline on an
//! encoder and dispatches it, and it checks each dispatch against the pipeline set last. This
//! test reads the sources: no other file may name the selectors that would go around it, in
//! any family's code (text, image, audio, video). It runs on every platform.
//!
//! The other half is at run time: the Metal tests run with `OXINFER_METAL_MAX_THREADS=448`,
//! `256` and `128` and `OXINFER_METAL_THREADS_STRICT=1`, where a dispatch above the limit or
//! one the guard cannot attribute to a pipeline panics.

use std::path::{Path, PathBuf};

/// What sets a pipeline or dispatches one on a compute encoder (Objective-C selectors, and
/// what a Swift or C wrapper would call).
const SELECTORS: [&str; 4] = [
    "dispatchThreadgroups",
    "dispatchThreads:",
    "setComputePipelineState",
    "threadsPerThreadgroup:",
];
const GUARD: &str = "metal_guard.rs";

fn sources(dir: &Path, out: &mut Vec<PathBuf>) {
    for e in std::fs::read_dir(dir).unwrap() {
        let p = e.unwrap().path();
        if p.is_dir() {
            sources(&p, out);
        } else if matches!(
            p.extension().and_then(|x| x.to_str()),
            Some("rs" | "m" | "mm" | "swift" | "c" | "h")
        ) {
            out.push(p);
        }
    }
}

#[test]
fn only_the_guard_sets_pipelines_and_dispatches() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut files = Vec::new();
    sources(&root.join("src"), &mut files);
    assert!(files.len() > 100, "the crate's sources were not found under {}", root.display());
    let mut in_guard = 0;
    let mut elsewhere = Vec::new();
    for f in &files {
        let text = std::fs::read_to_string(f).unwrap();
        let is_guard = f.file_name().is_some_and(|n| n == GUARD);
        for (i, line) in text.lines().enumerate() {
            // (Doc comments may name them; code may not.)
            let code = line.trim_start();
            if code.starts_with("//") {
                continue;
            }
            for s in SELECTORS {
                if code.contains(s) {
                    if is_guard {
                        in_guard += 1;
                    } else {
                        elsewhere.push(format!("{}:{}: {s}", f.strip_prefix(root).unwrap().display(), i + 1));
                    }
                }
            }
        }
    }
    assert!(
        in_guard >= 3,
        "src/{GUARD} no longer names the dispatch selectors ({in_guard} found): this test reads the wrong file"
    );
    assert!(
        elsewhere.is_empty(),
        "Metal pipelines are set and dispatched in src/{GUARD} only, where each dispatch is held to its \
         pipeline's limit; these go around it:\n{}",
        elsewhere.join("\n")
    );
}

/// The guard's dispatch entry points check before they send: each function that sends a
/// dispatch selector asks `take` first, and sends nothing when it refuses.
#[test]
fn the_guard_checks_before_each_dispatch() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    // (A Windows checkout has CRLF line ends; the searches below are written for LF.)
    let text = std::fs::read_to_string(root.join("src").join(GUARD)).unwrap().replace("\r\n", "\n");
    let mut sends = 0;
    for (name, sel) in [
        ("fn dispatch(", "self.s_dispatch,"),
        ("fn dispatch_indirect(", "self.s_dispatch_ind,"),
    ] {
        let at = text.find(name).unwrap_or_else(|| panic!("{name} not found in src/{GUARD}"));
        let body = &text[at..];
        let end = body.find("\n    }\n").expect("the function's end");
        let body = &body[..end];
        let check = body
            .find("= take(enc, ")
            .unwrap_or_else(|| panic!("{name} does not check its threads"));
        let refuse = body[check..]
            .find("return;")
            .unwrap_or_else(|| panic!("{name} goes on when refused"))
            + check;
        let send = body.find(sel).unwrap_or_else(|| panic!("{name} does not send {sel}"));
        assert!(check < refuse && refuse < send, "{name} sends before it checks");
        sends += 1;
    }
    // And nothing else in the file sends them.
    assert_eq!(
        text.matches("self.s_dispatch,").count() + text.matches("self.s_dispatch_ind,").count(),
        sends
    );
    assert_eq!(
        text.matches("self.s_pipe,").count(),
        1,
        "one place sets a pipeline, and notes its limit"
    );
}

/// The names of the list `name` of src/metal_guard.rs (`pub(crate) const NAME: &[&str] = &[...]`).
fn list(guard: &str, name: &str) -> Vec<String> {
    let head = format!("pub(crate) const {name}: &[&str] = &[");
    let at = guard.find(&head).unwrap_or_else(|| panic!("the list {name} is not in src/{GUARD}")) + head.len();
    let body = &guard[at..at + guard[at..].find("];").unwrap()];
    body.split('"').skip(1).step_by(2).map(str::to_string).collect()
}

/// The shaders: the `.metal` files and the sources kept in Rust strings.
fn shaders(root: &Path) -> String {
    let mut all = String::new();
    for e in std::fs::read_dir(root.join("src")).unwrap() {
        let p = e.unwrap().path();
        let name = p.file_name().unwrap().to_string_lossy().to_string();
        if name.ends_with(".metal") || name == "metal.rs" {
            all.push_str(&std::fs::read_to_string(&p).unwrap());
            all.push('\n');
        }
    }
    all
}

/// The signatures (up to the body's brace) of the kernels named `name`, or starting with it
/// when it ends in `_` (those a macro instantiates: `kernel void d41_embed_##T(`).
fn signatures<'a>(src: &'a str, name: &str) -> Vec<&'a str> {
    let mut out = Vec::new();
    let mut rest = src;
    while let Some(at) = rest.find("kernel void ") {
        let s = &rest[at + 12..];
        let paren = s.find('(').unwrap();
        let kernel = &s[..paren];
        let hit = if name.ends_with('_') {
            kernel.starts_with(name)
        } else {
            kernel == name
        };
        if hit {
            out.push(&s[..s.find('{').unwrap()]);
        }
        rest = &s[paren..];
    }
    out
}

/// The kernels the guard dispatches in smaller threadgroups than asked are the ones that
/// compute the same there: a kernel of `FLAT` knows nothing of its threadgroup (a thread's
/// position in the grid alone), one of `ANY` asks how many threads its threadgroup has, and
/// the ones compiled for fewer SIMD-groups (`NARROW`, `NARROW_X`) exist.
#[test]
fn the_kernels_of_the_guard_s_lists_take_smaller_threadgroups() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let guard = std::fs::read_to_string(root.join("src").join(GUARD)).unwrap();
    let src = shaders(root);
    let of_threadgroup = [
        "thread_index_in_threadgroup",
        "thread_position_in_threadgroup",
        "threadgroup_position_in_grid",
        "simdgroup_index_in_threadgroup",
        "thread_index_in_simdgroup",
        "threads_per_threadgroup",
    ];
    let (flat, any) = (list(&guard, "FLAT"), list(&guard, "ANY"));
    assert!(flat.len() > 20 && any.len() > 20, "the lists of src/{GUARD} were not read");
    for k in &flat {
        let sigs = signatures(&src, k);
        assert!(!sigs.is_empty(), "FLAT names {k}, which is no kernel");
        for sig in sigs {
            assert!(
                sig.contains("[[thread_position_in_grid]]"),
                "{k} (FLAT) does not go by its position in the grid"
            );
            for a in of_threadgroup {
                assert!(!sig.contains(a), "{k} (FLAT) reads {a}: its threadgroups cannot be resized");
            }
        }
    }
    for k in &any {
        let sigs = signatures(&src, k);
        assert!(!sigs.is_empty(), "ANY names {k}, which is no kernel");
        for sig in sigs {
            assert!(
                sig.contains("[[threads_per_threadgroup]]"),
                "{k} (ANY) does not ask for the threads of its threadgroup: it cannot take fewer"
            );
        }
    }
    for l in ["NARROW", "NARROW_X"] {
        for k in list(&guard, l) {
            // (Most are a macro's: `ATTN(4, 2)`, `LQ_MVT(lq_mvt1, 1)`. The name, or its stem, is
            // in the shaders.)
            let stem = k.trim_end_matches('_').rsplit_once('_').map_or(k.as_str(), |(a, _)| a);
            assert!(
                src.contains(k.trim_end_matches('_')) || src.contains(stem),
                "{l} names {k}, which is no kernel"
            );
        }
    }
    assert!(
        src.contains("#define OX_NT (OX_SG * 32)"),
        "the shaders no longer name their SIMD-groups OX_SG"
    );
}
