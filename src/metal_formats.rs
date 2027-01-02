//! One compiled library per format. A model can ask for several at once
//! when it knows the set of GGUF types it is about to use.

use std::collections::HashMap;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicUsize, Ordering};

pub(super) struct Libraries {
    // The backend keeps the libraries for its lifetime. Zero records a
    // failed compilation so subsequent requests take the same fallback.
    cells: HashMap<&'static str, OnceLock<usize>>,
}

impl Libraries {
    pub(super) fn new(names: impl Iterator<Item = &'static str>) -> Self {
        Self {
            cells: names.map(|n| (n, OnceLock::new())).collect(),
        }
    }

    /// Concurrent callers wait only for their own format.
    pub(super) fn get(&self, name: &str, compile: impl FnOnce(&str) -> usize) -> Option<usize> {
        let cell = self.cells.get(name)?;
        let lib = *cell.get_or_init(|| compile(name));
        (lib != 0).then_some(lib)
    }

    /// Warm only the formats this backend recognizes and has yet to
    /// load. Leave a lone format to the usual on-demand path.
    pub(super) fn prepare(&self, names: impl Iterator<Item = &'static str>, limit: usize, compile: impl Fn(&str) -> usize + Sync) {
        if limit < 2 {
            return;
        }
        let mut todo = Vec::new();
        for name in names {
            if !todo.contains(&name) && self.cells.get(name).is_some_and(|c| c.get().is_none()) {
                todo.push(name);
            }
        }
        if todo.len() < 2 {
            return;
        }
        let i = AtomicUsize::new(0);
        let worker = || {
            while let Some(&name) = todo.get(i.fetch_add(1, Ordering::Relaxed)) {
                self.get(name, &compile);
            }
        };
        std::thread::scope(|scope| {
            for _ in 1..limit.min(todo.len()) {
                // Under thread pressure the caller can finish the work.
                if std::thread::Builder::new().spawn_scoped(scope, worker).is_err() {
                    break;
                }
            }
            worker();
        });
    }
}

/// Repeated matrix formats are likely to participate in decoding.
/// A singleton can be an embedding table used only on the host.
pub(super) fn repeated(names: impl Iterator<Item = &'static str>) -> Vec<&'static str> {
    let mut names = names.collect::<Vec<_>>();
    names.sort_unstable();
    let mut formats: Vec<_> = names.chunk_by(|a, b| a == b).filter(|g| g.len() > 1).map(|g| g[0]).collect();
    // Start the long compilations first. On M3 Ultra the four largest
    // libraries of a mixed Qwen4 GGUF take 1.1 to 1.7 s each. The
    // smaller IQ formats take around 0.5 s apiece.
    formats.sort_by_key(|&format| match format {
        "Q4_K" | "IQ4_XS" => 0,
        "Q8_0" | "Q6_K" => 1,
        "Q5_K" => 2,
        _ => 3,
    });
    formats
}

/// Allow a GiB per compiler, including the input and serialized outputs.
pub(super) fn workers(requested: usize, cpus: usize, headroom: Option<u64>) -> usize {
    let gib = (headroom.unwrap_or_default() >> 30) as usize;
    let cap = if cpus >= 16 && gib >= 16 { 8 } else { 4 };
    requested.min(cap).min(cpus).min(gib)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn automatic_warmup_skips_singletons() {
        assert!(repeated(["F32", "F16"].into_iter()).is_empty());
        assert_eq!(
            repeated(["Q6_K", "Q4_K", "IQ1_M", "Q4_K", "F32", "Q6_K", "Q4_K", "IQ1_M"].into_iter()),
            ["Q4_K", "Q6_K", "IQ1_M"]
        );
    }

    #[test]
    fn compiler_count_respects_host_limits() {
        assert_eq!(workers(3, 12, Some(10 << 30)), 3);
        assert_eq!(workers(20, 12, Some(10 << 30)), 4);
        assert_eq!(workers(8, 16, Some(16 << 30)), 8);
        assert_eq!(workers(8, 16, Some(15 << 30)), 4);
        assert_eq!(workers(8, 15, Some(16 << 30)), 4);
        assert_eq!(workers(4, 2, Some(20 << 30)), 2);
        assert_eq!(workers(4, 4, Some((2 << 30) - 1)), 1);
        assert_eq!(workers(4, 4, None), 0);
    }

    #[test]
    fn requests_share_successful_and_failed_compilations() {
        let libs = Libraries::new(["Q4_K", "Q6_K", "IQ2_S"].into_iter());
        // These leave the ordinary path in charge.
        libs.prepare(["Q4_K", "Q6_K"].into_iter(), 1, |_| panic!());
        libs.prepare(["bad", "Q4_K", "Q4_K"].into_iter(), 2, |_| panic!());
        let count = AtomicUsize::new(0);
        let compile = |name: &str| {
            count.fetch_add(1, Ordering::Relaxed);
            match name {
                "Q4_K" => 43,
                "Q6_K" => 0,
                "IQ2_S" => 12,
                _ => panic!(),
            }
        };
        std::thread::scope(|s| {
            s.spawn(|| libs.prepare(["Q4_K", "Q4_K", "Q6_K", "IQ2_S", "bad"].into_iter(), 2, compile));
            assert_eq!(libs.get("Q4_K", compile), Some(43));
            assert_eq!(libs.get("Q6_K", compile), None);
            assert_eq!(libs.get("IQ2_S", compile), Some(12));
        });
        assert_eq!(count.load(Ordering::Relaxed), 3);
        libs.prepare(["Q4_K", "Q6_K", "IQ2_S"].into_iter(), 4, |_| panic!());
        assert_eq!(libs.get("Q6_K", |_| panic!()), None);
        assert_eq!(libs.get("bad", |_| panic!()), None);
    }
}
