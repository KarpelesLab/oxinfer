//! Routed experts repacked when a pass routes to them: RadixArk's GLM-5.4-MXFP4-FP8 and
//! GLM-5.4-NVFP4 store their experts' 4-bit codes and scales apart (`.weight` and
//! `.weight_scale`), and the kernels read ggml's MXFP4 / NVFP4 blocks, which interleave them.
//! Repacked at the load, the experts were a copy of the release in anonymous memory (412 and
//! 466 GB), which no streaming can read in place: the load grew until the machine ran out.
//!
//! Here each layer's experts get a reservation of address space (no memory is committed until
//! a page is written), and the experts' matrices are views of it from the load on. A pass tells
//! the pool the experts it routes to before it reads them ([`Lease::ensure`]): those not
//! repacked are read (through the weight streamer, when the model is streamed) and repacked
//! into their place, and the least recently used experts that no pass holds give their memory
//! back (`MADV_DONTNEED`) while the pool is over its capacity. The bytes are those of the
//! loader's eager repacking (`model::Fp4Source::repack`), so the model computes the same.
//!
//! The capacity: unbounded when every expert repacked fits in half the machine's memory, else
//! the larger of two layers' experts and an eighth of the memory (`OXINFER_REPACK_CACHE_GB`
//! sets it). A pass holds the experts it routes to until it ends, whatever the capacity. The
//! experts go out least recently used first, which keeps none of them from one token to the
//! next when a token routes to more than the capacity (GLM-5.4's 76 MoE layers at 8 experts of
//! 20 MB: 12.2 GB a token): an eighth of 121 GB is 15 GB.

use crate::model::{Fp4Source, Lin};
use crate::moe::{Act, Experts, GateUp};
use crate::safetensors::ModelFiles;
use anyhow::Result;
use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Mutex};

thread_local! {
    /// Loads on this thread repack at the load, as `OXINFER_LAZY_EXPERTS=0` has every load do
    /// (the tests' reference).
    pub(crate) static EAGER: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Reservations are aligned to this (the largest page size of the targets).
const ALIGN: usize = 1 << 16;

/// Address space whose pages are committed when written and given back on request.
#[cfg(all(unix, not(target_arch = "wasm32")))]
struct Reservation(memmap2::MmapMut);

#[cfg(all(unix, not(target_arch = "wasm32")))]
impl Reservation {
    fn new(len: usize) -> Result<Self> {
        Ok(Self(memmap2::MmapOptions::new().len(len.max(1)).no_reserve_swap().map_anon()?))
    }
    fn base(&mut self) -> usize {
        self.0.as_mut_ptr() as usize
    }
    /// Gives back the pages of `at..at + len` (they read as zeros afterwards).
    ///
    /// # Safety
    /// Nothing may read them until they are written again.
    unsafe fn release(&self, at: usize, len: usize) {
        // SAFETY: as the caller promises.
        let _ = unsafe { self.0.unchecked_advise_range(memmap2::UncheckedAdvice::DontNeed, at, len) };
    }
}

/// (Targets without lazily committed memory: [`LazyPool::new`] gives no pool there.)
#[cfg(not(all(unix, not(target_arch = "wasm32"))))]
struct Reservation(Vec<u8>);

#[cfg(not(all(unix, not(target_arch = "wasm32"))))]
impl Reservation {
    fn new(len: usize) -> Result<Self> {
        Ok(Self(vec![0; len]))
    }
    fn base(&mut self) -> usize {
        self.0.as_mut_ptr() as usize
    }
    unsafe fn release(&self, _at: usize, _len: usize) {}
}

/// One layer's experts: gate, up and down of each, in a reservation of their own.
struct Group<'a> {
    map: Reservation,
    base: usize,
    /// Per expert: its matrices as stored and their offsets in the reservation.
    experts: Vec<[(Fp4Source<'a>, usize); 3]>,
    /// Per expert: its `(offset, length)` in the reservation, page-aligned.
    slots: Vec<(usize, usize)>,
}

// SAFETY: the reservation is written only under the pool's lock, into experts no pass holds.
unsafe impl Send for Group<'_> {}
unsafe impl Sync for Group<'_> {}

#[derive(Default)]
struct State {
    /// `(group, expert)` -> its last use, and the same keyed by last use.
    filled: HashMap<(usize, usize), u64>,
    by_use: BTreeMap<u64, (usize, usize)>,
    /// Passes holding each expert.
    pins: HashMap<(usize, usize), u32>,
    clock: u64,
    used: u64,
    peak: u64,
    repacked: u64,
    dropped: u64,
}

/// Counters of the routed experts a GLM model repacks when routed to (`Glm5Model::lazy_stats`).
#[derive(Clone, Copy, Debug, Default)]
pub struct LazyStats {
    /// Bytes repacked now, at most at once, and the capacity (`u64::MAX`: none).
    pub used: u64,
    pub peak: u64,
    pub cap: u64,
    /// Experts repacked and given back since the load.
    pub repacked: u64,
    pub dropped: u64,
    /// Bytes of every expert repacked.
    pub total: u64,
}

/// The lazily repacked experts of a model (all its layers, the MTP layer's too).
pub(crate) struct LazyPool<'a> {
    groups: Mutex<Vec<Arc<Group<'a>>>>,
    st: Mutex<State>,
    cap: std::sync::atomic::AtomicU64,
}

impl<'a> LazyPool<'a> {
    /// A pool, when this target can reserve memory lazily (else None: the loader repacks).
    pub fn new() -> Option<Arc<Self>> {
        if !cfg!(all(unix, not(target_arch = "wasm32")))
            || std::env::var("OXINFER_LAZY_EXPERTS").is_ok_and(|v| v.trim() == "0")
            || EAGER.with(|e| e.get())
        {
            return None;
        }
        Some(Arc::new(Self {
            groups: Mutex::new(Vec::new()),
            st: Mutex::new(State::default()),
            cap: std::sync::atomic::AtomicU64::new(u64::MAX),
        }))
    }

    /// The `n_exp` experts under `ep` (`...experts.`, one module each: `{e}.gate_proj.weight`,
    /// ...) as views of a new group, when they are MXFP4 or NVFP4 as stored (else None: the
    /// caller loads them). Returns the group's index and the experts (every matrix transient:
    /// no device keeps a copy of memory that is given back).
    #[allow(clippy::too_many_arguments)]
    pub fn load(
        &self,
        files: &'a ModelFiles,
        ep: &str,
        n_exp: usize,
        top_k: usize,
        mi: usize,
        h: usize,
        act: Act,
    ) -> Result<Option<(usize, Experts<'a>)>> {
        let name = |e: usize, p: &str| format!("{ep}{e}.{p}.weight");
        let first = name(0, "gate_proj");
        let mx = crate::model::is_mxfp4(files, &first);
        if n_exp == 0 || !(mx || crate::model::is_nvfp4(files, &first)) {
            return Ok(None);
        }
        let source = |n: &str, o: usize, i: usize| {
            if mx {
                crate::model::mxfp4_source(files, n, o, i)
            } else {
                crate::model::nvfp4_source(files, n, o, i)
            }
        };
        let mut experts = Vec::with_capacity(n_exp);
        let mut slots = Vec::with_capacity(n_exp);
        let mut off = 0usize;
        for e in 0..n_exp {
            let start = off;
            let mut m = |p: &str, o: usize, i: usize| -> Result<(Fp4Source<'a>, usize)> {
                let s = source(&name(e, p), o, i)?;
                let at = off;
                off = (off + s.repacked_bytes()).next_multiple_of(64);
                Ok((s, at))
            };
            experts.push([m("gate_proj", mi, h)?, m("up_proj", mi, h)?, m("down_proj", h, mi)?]);
            off = off.next_multiple_of(ALIGN);
            slots.push((start, off - start));
        }
        let mut map = Reservation::new(off)?;
        let base = map.base();
        let view = |s: &Fp4Source<'a>, at: usize| -> Result<Lin<'a>> {
            // SAFETY: the reservation lives in the pool, which outlives the model's layers (its
            // `Arc` is held beside the experts and dropped after them).
            let bytes = unsafe { std::slice::from_raw_parts((base + at) as *const u8, s.repacked_bytes()) };
            let l = Lin::gguf(s.over(unsafe { crate::quant::QBuf::borrowed(bytes) })?);
            l.set_transient_device(true);
            Ok(l)
        };
        let (mut gu, mut down) = (Vec::with_capacity(n_exp), Vec::with_capacity(n_exp));
        for [g, u, d] in &experts {
            gu.push(GateUp::Split(view(&g.0, g.1)?, view(&u.0, u.1)?));
            down.push(view(&d.0, d.1)?);
        }
        let mut ex = Experts::fused(Vec::new(), down, top_k, mi, act);
        ex.gate_up = gu;
        let mut groups = self.groups.lock().unwrap();
        groups.push(Arc::new(Group { map, base, experts, slots }));
        Ok(Some((groups.len() - 1, ex)))
    }

    /// Sets the capacity once every group is loaded (see the module docs).
    pub fn finish(&self) {
        let total = self.total_bytes();
        let largest = self
            .groups
            .lock()
            .unwrap()
            .iter()
            .map(|g| g.slots.iter().map(|s| s.1 as u64).sum::<u64>())
            .max()
            .unwrap_or(0);
        let mem = crate::platform::total_memory().unwrap_or(0);
        let cap = match std::env::var("OXINFER_REPACK_CACHE_GB")
            .ok()
            .and_then(|v| v.trim().parse::<f64>().ok())
        {
            Some(gb) => (gb * 1e9) as u64,
            None if mem > 0 && total <= mem / 2 => u64::MAX,
            None => (2 * largest).max(mem / 8),
        };
        self.set_cap(cap);
    }

    /// The capacity in bytes (`u64::MAX`: none); experts over it are given back as passes end.
    pub fn set_cap(&self, cap: u64) {
        self.cap.store(cap, std::sync::atomic::Ordering::Relaxed);
    }

    /// Bytes of every expert repacked.
    pub fn total_bytes(&self) -> u64 {
        self.groups
            .lock()
            .unwrap()
            .iter()
            .map(|g| g.slots.iter().map(|s| s.1 as u64).sum::<u64>())
            .sum()
    }

    pub fn stats(&self) -> LazyStats {
        let st = self.st.lock().unwrap();
        LazyStats {
            used: st.used,
            peak: st.peak,
            cap: self.cap.load(std::sync::atomic::Ordering::Relaxed),
            repacked: st.repacked,
            dropped: st.dropped,
            total: self.total_bytes(),
        }
    }

    /// The stored bytes of group `g`'s experts (codes and scales), one list per expert: what a
    /// weight streamer reads on demand for them.
    pub fn source_ranges(&self, g: usize) -> Vec<Vec<(usize, usize)>> {
        let grp = self.groups.lock().unwrap()[g].clone();
        grp.experts
            .iter()
            .map(|e| e.iter().flat_map(|(s, _)| s.mem_ranges()).collect())
            .collect()
    }

    /// A hold on the experts a pass routes to, given up when it drops.
    pub fn lease(&self) -> Lease<'_, 'a> {
        Lease {
            pool: self,
            held: Mutex::new(Vec::new()),
        }
    }

    /// Gives back the memory of expert `e` of `grp`.
    fn drop_expert(grp: &Group, e: usize) {
        let (at, len) = grp.slots[e];
        // SAFETY: no pass holds the expert (its pins are 0), and every reader of its memory goes
        // through `ensure`, which repacks it again first.
        unsafe { grp.map.release(at, len) }
    }
}

/// The experts a pass holds ([`LazyPool::lease`]).
pub(crate) struct Lease<'p, 'a> {
    pool: &'p LazyPool<'a>,
    held: Mutex<Vec<(usize, usize)>>,
}

impl Lease<'_, '_> {
    /// Makes experts `ids` of group `g` ready to read and holds them until the lease drops:
    /// `fetch` is told those that are to be repacked (to read their stored bytes) first.
    pub fn ensure(&self, g: usize, ids: &[usize], fetch: &dyn Fn(&[usize])) {
        let pool = self.pool;
        let grp = pool.groups.lock().unwrap()[g].clone();
        let mut st = pool.st.lock().unwrap();
        let mut held = self.held.lock().unwrap();
        let mut missing = Vec::new();
        for &e in ids {
            let k = (g, e);
            if !held.contains(&k) {
                held.push(k);
                *st.pins.entry(k).or_default() += 1;
            }
            st.clock += 1;
            let now = st.clock;
            match st.filled.insert(k, now) {
                Some(old) => {
                    st.by_use.remove(&old);
                }
                None => missing.push(e),
            }
            st.by_use.insert(now, k);
        }
        // Room first: the least recently used experts no pass holds give their memory back
        // while the pool would go over its capacity.
        let add: u64 = missing.iter().map(|&e| grp.slots[e].1 as u64).sum();
        let cap = pool.cap.load(std::sync::atomic::Ordering::Relaxed);
        if st.used + add > cap {
            let groups = pool.groups.lock().unwrap().clone();
            let mut keep = Vec::new();
            while st.used + add > cap {
                let Some((stamp, k)) = st.by_use.pop_first() else { break };
                if st.pins.get(&k).is_some_and(|&n| n > 0) {
                    keep.push((stamp, k));
                    continue;
                }
                st.filled.remove(&k);
                st.used -= groups[k.0].slots[k.1].1 as u64;
                st.dropped += 1;
                LazyPool::drop_expert(&groups[k.0], k.1);
            }
            for (stamp, k) in keep {
                st.by_use.insert(stamp, k);
            }
        }
        if missing.is_empty() {
            return;
        }
        fetch(&missing);
        // Matrices in rows of about 1 MB, across the pool's threads.
        let mut jobs: Vec<(usize, usize, usize, usize)> = Vec::new();
        for &e in &missing {
            for (m, (s, _)) in grp.experts[e].iter().enumerate() {
                let rb = s.repacked_bytes() / s.n_out;
                let step = ((1 << 20) / rb.max(1)).clamp(1, s.n_out);
                for r0 in (0..s.n_out).step_by(step) {
                    jobs.push((e, m, r0, (r0 + step).min(s.n_out)));
                }
            }
        }
        let base = grp.base;
        crate::pool::run(jobs.len(), &|j| {
            let (e, m, r0, r1) = jobs[j];
            let (s, at) = &grp.experts[e][m];
            let (pr, sr, rb) = (s.packed.len() / s.n_out, s.scales.len() / s.n_out, s.repacked_bytes() / s.n_out);
            let part = Fp4Source {
                nvfp4: s.nvfp4,
                packed: &s.packed[r0 * pr..r1 * pr],
                scales: &s.scales[r0 * sr..r1 * sr],
                n_out: r1 - r0,
                n_in: s.n_in,
            };
            // SAFETY: rows `r0..r1` of this matrix, written by this job alone, of an expert no
            // pass reads yet (it is being repacked under the pool's lock).
            let out = unsafe { std::slice::from_raw_parts_mut((base + at + r0 * rb) as *mut u8, (r1 - r0) * rb) };
            part.repack(out);
        });
        st.used += add;
        st.repacked += missing.len() as u64;
        st.peak = st.peak.max(st.used);
    }
}

impl Drop for Lease<'_, '_> {
    fn drop(&mut self) {
        let held = std::mem::take(self.held.get_mut().unwrap());
        if held.is_empty() {
            return;
        }
        let mut st = self.pool.st.lock().unwrap();
        for k in held {
            if let Some(n) = st.pins.get_mut(&k) {
                *n -= 1;
                if *n == 0 {
                    st.pins.remove(&k);
                }
            }
        }
    }
}
