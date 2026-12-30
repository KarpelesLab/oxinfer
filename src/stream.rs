//! Weight streaming for models larger than RAM: the weights are read in place from memory-mapped
//! checkpoint files, and a reader thread pulls the byte ranges of the next layers into the page
//! cache while the current one computes.
//!
//! The model is cut into *units* (a decoder layer, the LM head, the MTP layer, ...) listed in
//! execution order; the forward passes bracket each unit with [`StreamHook::enter`]. Every pass
//! reads the units cyclically, so a plain LRU page cache smaller than the model gets no hits at
//! all (each page is evicted before its next use). Instead, given a page-cache budget, a fixed
//! *resident* set of units is kept in memory (those used most per pass first: draft layers and
//! heads, then evenly spaced layers), and every other unit is dropped from the cache right after
//! use, so the cache holds the resident set plus the read-ahead window and nothing else. On
//! Darwin a clean file page leaves the cache only through `msync(MS_INVALIDATE)` (`madvise`
//! `MADV_DONTNEED` / `MADV_FREE` leave file pages cached), and a read-ahead with
//! `fcntl(F_RDADVISE)` or `pread` runs at full flash speed (~13 GB/s on an M5 Max) while
//! demand faults from the compute threads manage 2-3 GB/s, so the reader thread does the reads
//! and then touches the pages so that compute threads only take minor faults.
//!
//! For phone emulation on a desktop, `flash_bytes_per_sec` throttles the bytes the reader
//! actually fetches from storage (pages that were not cached, sampled with `mincore`), and
//! [`StreamStats`] reports bytes read versus cache hits and the time the forward passes waited
//! for IO.
//!
//! The streamer keeps raw addresses into the mapped files: drop it (with the models holding it)
//! before the `ModelFiles` it was built from.

use crate::clock::Instant;
use crate::safetensors::ModelFiles;
use anyhow::{Context, Result};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

/// How resident units are held.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ResidentMode {
    /// As clean file pages in the page cache (not charged as app memory on iOS; the OS may still
    /// evict them under pressure, after which they are read again on use).
    Cache,
    /// Page cache pages pinned with `mlock`.
    Lock,
    /// Copied into anonymous memory mapped over the same addresses (dirty memory: charged to the
    /// app, never evicted).
    Copy,
}

/// How the reader thread fetches a range.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum IoMethod {
    /// `fcntl(F_RDADVISE)` on Darwin, `madvise(MADV_WILLNEED)` elsewhere, then touch the pages.
    Advise,
    /// `pread` into a scratch buffer (fills the page cache), then touch the pages.
    Pread,
    /// Only touch the pages (demand faults on the reader thread).
    Touch,
}

/// Streaming settings (see the module docs).
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct StreamOptions {
    /// Page-cache bytes the model may occupy. The resident set gets this minus `prefetch_bytes`,
    /// and streamed units are evicted after use. None: no budget (the OS cache decides; units are
    /// only read ahead).
    pub cache_budget: Option<u64>,
    /// Size of the resident set, overriding the one derived from `cache_budget` (also enables
    /// eviction of the streamed units).
    pub resident_bytes: Option<u64>,
    /// Read-ahead window: units up to this many bytes past the current one are being fetched
    /// (at least the next one).
    pub prefetch_bytes: u64,
    pub resident_mode: ResidentMode,
    /// Drop streamed units from the page cache after use (only with a budget or resident size).
    pub evict: bool,
    /// Drop every cached page of the files when streaming starts (a cold cache, as after a
    /// reboot); only with a budget or resident size. Off (the default), what an earlier run left
    /// in the page cache is used: the on-demand parts found cached fill the part cache (least
    /// recently used first out like the others), and those it has no room for are dropped.
    pub cold_start: bool,
    /// Emulated storage bandwidth: the reader sleeps so that pages that were not cached arrive
    /// no faster than this. None: as fast as the device reads.
    pub flash_bytes_per_sec: Option<f64>,
    pub io: IoMethod,
    /// Reader request size.
    pub chunk_bytes: usize,
    /// Reader threads (requests in flight; default 2, or `OXINFER_STREAM_THREADS`).
    pub io_threads: usize,
    /// Reader threads of an on-demand read (the routed experts a pass waits for), when more than
    /// `io_threads`: the compute threads are idle then, and a `pread` thread fills the page
    /// cache at about 1 GB/s whatever the storage gives. `advise` on Apple requests every
    /// missing chunk at once instead, and keeps its own count.
    pub demand_threads: usize,
    /// Page-cache bytes kept for on-demand unit parts (MoE experts) between uses. Eviction
    /// follows recency, favoring repeated selections if a decode pass exceeds the cache.
    /// Defaults to what the budget leaves after the resident set and the read-ahead window
    /// (0 without a budget).
    pub part_cache_bytes: Option<u64>,
    /// MoE: after each layer, guess the next layer's experts (its router applied to the residual
    /// stream) and read them ahead. Off by default: with a part cache most experts are hits, and
    /// the guesses that miss cost bandwidth (Zawen at 6 GB / 2 GB/s: stalls 77% -> 44% of the
    /// time but 27% more bytes read, 7.3 -> 6.9 tok/s).
    pub predict_experts: bool,
}

impl Default for StreamOptions {
    fn default() -> Self {
        Self {
            cache_budget: None,
            resident_bytes: None,
            prefetch_bytes: 768 << 20,
            resident_mode: ResidentMode::Cache,
            // (`OXINFER_STREAM_KEEP=1`: streamed units stay in the page cache after use, where no
            // option sets it, as the engine's: what reading them in place costs, without storage.)
            evict: std::env::var_os("OXINFER_STREAM_KEEP").is_none_or(|v| v != "1"),
            cold_start: false,
            flash_bytes_per_sec: None,
            io: if cfg!(any(target_os = "macos", target_os = "ios")) {
                IoMethod::Advise
            } else {
                IoMethod::Pread
            },
            chunk_bytes: 8 << 20,
            // (`OXINFER_STREAM_THREADS=N`: N, where no option sets it, as the engine's.)
            io_threads: std::env::var("OXINFER_STREAM_THREADS")
                .ok()
                .and_then(|v| v.parse().ok())
                .filter(|&n: &usize| n > 0)
                .unwrap_or(2),
            demand_threads: if cfg!(any(target_os = "macos", target_os = "ios")) {
                2
            } else {
                std::thread::available_parallelism().map_or(2, |n| n.get()).clamp(2, 16)
            },
            part_cache_bytes: None,
            predict_experts: false,
        }
    }
}

impl StreamOptions {
    /// Fills `flash_bytes_per_sec` from `OXINFER_FLASH_MBPS` (MB/s) when it is set.
    pub fn with_env(mut self) -> Self {
        if let Some(v) = std::env::var("OXINFER_FLASH_MBPS").ok().and_then(|v| v.parse::<f64>().ok()) {
            self.flash_bytes_per_sec = Some(v * 1e6);
        }
        self
    }

    fn managed(&self) -> bool {
        self.cache_budget.is_some() || self.resident_bytes.is_some()
    }
}

/// The memory a device offers a model, for the streaming defaults ([`auto_stream`]).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[non_exhaustive]
pub struct DeviceMemory {
    /// Physical memory.
    pub total: Option<u64>,
    /// What this process may still allocate before the OS ends it (iOS:
    /// `os_proc_available_memory`); None where the OS does not limit apps that way.
    pub app_available: Option<u64>,
    /// The GPU's working set for this process (Metal's `recommendedMaxWorkingSetSize`), when an
    /// accelerator that decodes is active.
    pub gpu_working_set: Option<u64>,
    /// What the system can give now minus the reserve it always keeps
    /// ([`crate::platform::memory_headroom`]).
    pub headroom: Option<u64>,
}

impl DeviceMemory {
    /// Memory the app keeps for itself besides the weights' page cache when the OS limits apps
    /// (KV cache, recurrent states, activations, the app).
    pub const APP_RESERVE: u64 = 1 << 30;

    /// What this device reports. `OXINFER_DEVICE_MEM_GB`, `OXINFER_APP_MEM_GB` and
    /// `OXINFER_GPU_WORKING_SET_GB` override the values (to try a phone's defaults on a desktop).
    pub fn detect() -> Self {
        let env = |k: &str| std::env::var(k).ok().and_then(|v| v.parse::<f64>().ok()).map(|g| (g * 1e9) as u64);
        let gpu = crate::gpu::active()
            .filter(|b| b.decodes() && crate::gpu::stream_decode_enabled())
            .and_then(|b| b.working_set());
        DeviceMemory {
            total: env("OXINFER_DEVICE_MEM_GB").or_else(crate::platform::total_memory),
            app_available: env("OXINFER_APP_MEM_GB").or_else(crate::platform::process_available_memory),
            gpu_working_set: env("OXINFER_GPU_WORKING_SET_GB").or(gpu),
            headroom: env("OXINFER_DEVICE_MEM_GB")
                .map(|t| t.saturating_sub((t / 5).min(2 << 30)))
                .or_else(crate::platform::memory_headroom),
        }
    }

    /// This device's memory with the app's share capped at `limit` (the engine's
    /// `memory_limit_gb`: a phone's limit tried on a desktop, or a smaller share on purpose): the
    /// limit then decides like iOS's `os_proc_available_memory` ([`Self::budget`],
    /// [`Self::too_big`]). None leaves it as it is.
    pub fn limited(mut self, limit: Option<u64>) -> Self {
        if let Some(l) = limit {
            self.app_available = Some(self.app_available.map_or(l, |a| a.min(l)));
        }
        self
    }

    /// Whether the app's memory is limited (iOS, or [`Self::limited`]).
    pub fn limits_app(&self) -> bool {
        self.app_available.is_some()
    }

    /// Bytes of weights an accelerator may keep mapped for a model that does not stream: 85% of
    /// the GPU's working set (Metal's `recommendedMaxWorkingSetSize`, or
    /// `OXINFER_GPU_WORKING_SET_GB`), and where the app's memory is limited, at most
    /// [`Self::budget`]. None when nothing limits it.
    pub fn gpu_weight_budget(&self) -> Option<u64> {
        let ws = self
            .gpu_working_set
            .or_else(|| crate::gpu::active().and_then(|b| b.working_set()))
            .map(|w| (w as f64 * 0.85) as u64);
        let app = if self.limits_app() { self.budget() } else { None };
        match (ws, app) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        }
    }

    /// The page-cache budget for a streamed model: on a device that limits apps (iOS), what the
    /// app may still use minus [`Self::APP_RESERVE`], at most 60% of the device's memory; elsewhere
    /// 70% of the memory. With GPU decoding, at most 85% of the GPU working set (the resident
    /// layers stay wired for the GPU, and so are the streamed ones it is reading). Never more
    /// than the memory available now minus the system's reserve. None when nothing is known.
    pub fn budget(&self) -> Option<u64> {
        let b = match (self.app_available, self.total) {
            (Some(a), t) => {
                let a = a.saturating_sub(Self::APP_RESERVE);
                t.map_or(a, |t| a.min((t as f64 * 0.6) as u64))
            }
            (None, Some(t)) => (t as f64 * 0.7) as u64,
            (None, None) => return None,
        };
        let b = match self.gpu_working_set {
            Some(w) => b.min((w as f64 * 0.85) as u64),
            None => b,
        };
        let b = self.headroom.map_or(b, |h| b.min(h));
        Some(b.max(1 << 30))
    }

    /// Whether `bytes` of weights are too many to keep in memory: more than the memory available
    /// now minus the system's reserve, more than the budget where the OS limits apps, else more
    /// than 60% of the memory.
    pub fn too_big(&self, bytes: u64) -> bool {
        if self.headroom.is_some_and(|h| bytes > h) {
            return true;
        }
        match (self.app_available, self.total) {
            (Some(_), _) => self.budget().is_some_and(|b| bytes > b),
            (None, Some(t)) => bytes as f64 > 0.6 * t as f64,
            (None, None) => false,
        }
    }
}

/// Streaming for a checkpoint of `bytes` that does not fit this device ([`DeviceMemory`]): the
/// options with the device's page-cache budget (and `OXINFER_FLASH_MBPS`), or None when the
/// weights fit.
pub fn auto_stream(bytes: u64) -> Option<StreamOptions> {
    auto_stream_on(&DeviceMemory::detect(), bytes, 0)
}

/// [`auto_stream`] on the device `d` for `bytes` of weights that need `runtime` bytes beside
/// them beyond [`DeviceMemory::APP_RESERVE`] (KV caches, activations): None when both fit,
/// else the options with the budget less `runtime`.
pub fn auto_stream_on(d: &DeviceMemory, bytes: u64, runtime: u64) -> Option<StreamOptions> {
    if !d.too_big(bytes.saturating_add(runtime)) {
        return None;
    }
    let mut o = StreamOptions::default().with_env();
    o.cache_budget = d.budget().map(|b| b.saturating_sub(runtime).max(1 << 30));
    Some(o)
}

/// One unit of a model: a name, the memory its weights occupy (`(address, length)` spans inside
/// mapped files), and how many times a decoding round uses it (residency priority).
#[derive(Clone, Debug, Default)]
#[non_exhaustive]
pub struct UnitSpec {
    pub name: String,
    pub ranges: Vec<(usize, usize)>,
    pub uses: f64,
    /// Pieces of the unit read only on demand ([`StreamHook::need_parts`]) instead of with the
    /// unit: the routed experts of a MoE layer, of which a pass uses a few.
    pub parts: Vec<Vec<(usize, usize)>>,
}

/// Cumulative counters; subtract two snapshots for one step.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[non_exhaustive]
pub struct StreamStats {
    /// Bytes the reader found uncached (fetched from storage).
    pub bytes_read: u64,
    /// Bytes the reader found already cached.
    pub bytes_cached: u64,
    /// Bytes dropped from the page cache after use.
    pub bytes_evicted: u64,
    /// Time forward passes waited for a unit to arrive.
    pub stall: Duration,
    /// Times a forward pass had to wait.
    pub stalls: u64,
    /// Reader busy time (including throttling).
    pub io_busy: Duration,
    /// Time reader threads slept for the bandwidth throttle (summed over the threads).
    pub throttled: Duration,
    /// Streamed (non-resident) unit uses.
    pub units: u64,
    /// Resident unit uses.
    pub resident_uses: u64,
    /// On-demand parts (experts) requested, and how many of them were in the part cache.
    pub parts: u64,
    pub parts_cached: u64,
    /// Time spent dropping used units from the page cache.
    pub evict_time: Duration,
    /// Parts read ahead on a prediction, and how many of them a pass then used.
    pub parts_prefetched: u64,
    pub parts_prefetch_used: u64,
}

impl std::ops::Sub for StreamStats {
    type Output = StreamStats;
    fn sub(self, o: StreamStats) -> StreamStats {
        StreamStats {
            bytes_read: self.bytes_read - o.bytes_read,
            bytes_cached: self.bytes_cached - o.bytes_cached,
            bytes_evicted: self.bytes_evicted - o.bytes_evicted,
            stall: self.stall.saturating_sub(o.stall),
            stalls: self.stalls - o.stalls,
            io_busy: self.io_busy.saturating_sub(o.io_busy),
            throttled: self.throttled.saturating_sub(o.throttled),
            units: self.units - o.units,
            resident_uses: self.resident_uses - o.resident_uses,
            parts: self.parts - o.parts,
            parts_cached: self.parts_cached - o.parts_cached,
            evict_time: self.evict_time.saturating_sub(o.evict_time),
            parts_prefetched: self.parts_prefetched - o.parts_prefetched,
            parts_prefetch_used: self.parts_prefetch_used - o.parts_prefetch_used,
        }
    }
}

/// What the streamer decided at start-up.
#[derive(Clone, Debug, Default)]
#[non_exhaustive]
pub struct StreamPlan {
    /// `(name, bytes, resident)` per unit, in execution order.
    pub units: Vec<(String, u64, bool)>,
    pub resident_bytes: u64,
    /// Bytes of the units that are streamed (read once per pass that uses them all).
    pub streamed_bytes: u64,
    /// Bytes of the on-demand parts (MoE experts) of all units, and the page cache kept for them.
    pub part_bytes: u64,
    pub part_cache_bytes: u64,
    /// Resident units that could not be pinned (`ResidentMode::Lock`) or copied.
    pub resident_failures: usize,
    /// Weight bytes outside the mapped files (copies in RAM): 0 when every weight is read in place.
    pub unmapped_bytes: u64,
    /// Time spent evicting the cache and loading the resident set.
    pub setup: Duration,
    /// Bytes of on-demand parts found in the page cache at the start (without `cold_start`) and
    /// kept in the part cache.
    pub warm_part_bytes: u64,
}

/// Debug (`OXINFER_STREAM_PART_TRACE=FILE`): appends a line per request for on-demand parts, the
/// unit and the parts asked for, in order (to try cache policies on a recorded run).
fn part_trace(u: usize, ids: &[usize]) {
    use std::io::Write;
    static F: std::sync::OnceLock<Option<std::sync::Mutex<std::io::BufWriter<std::fs::File>>>> = std::sync::OnceLock::new();
    let f = F.get_or_init(|| {
        let p = std::env::var_os("OXINFER_STREAM_PART_TRACE")?;
        let f = std::fs::OpenOptions::new().create(true).append(true).open(p).ok()?;
        Some(std::sync::Mutex::new(std::io::BufWriter::new(f)))
    });
    if let Some(f) = f {
        let mut f = f.lock().unwrap();
        let _ = write!(f, "{u}");
        for p in ids {
            let _ = write!(f, " {p}");
        }
        let _ = writeln!(f);
        let _ = f.flush();
    }
}

impl StreamPlan {
    /// The share of the on-demand parts (MoE experts) the part cache can hold: 1 when there are
    /// none.
    pub fn part_cache_share(&self) -> f64 {
        if self.part_bytes == 0 {
            1.0
        } else {
            (self.part_cache_bytes as f64 / self.part_bytes as f64).min(1.0)
        }
    }
}

/// Whether a pass that used `used` of a unit's `parts` on-demand parts is a scan: half of them or
/// more, 16 at least (a prefill chunk of a MoE: nearly every expert of every layer, again at
/// the next chunk).
fn scan_pass(used: usize, parts: usize) -> bool {
    used >= 16 && 2 * used >= parts
}

/// A page-aligned piece of a unit: its address, length and place in a file.
#[derive(Clone, Copy, Debug)]
struct Span {
    file: usize,
    addr: usize,
    len: usize,
    off: u64,
}

/// A prompt can request tens of thousands of scattered n-gram rows. Sort
/// their pages once so each row only has to check its immediate neighbour.
/// Keep adjacent spans separate so a cached row cannot hide a cold one
/// from the reader's one-page probe.
fn row_spans(maps: &[(usize, usize)], ranges: &[(usize, usize)], page: usize) -> Vec<Span> {
    let mut spans = Vec::with_capacity(ranges.len());
    for &(a, len) in ranges {
        if len == 0 {
            continue;
        }
        let Some(file) = maps.iter().position(|&(b, l)| a >= b && a - b < l) else {
            continue;
        };
        let (base, mlen) = maps[file];
        let addr = a & !(page - 1);
        let end = a
            .saturating_add(len)
            .checked_next_multiple_of(page)
            .unwrap_or(usize::MAX)
            .min(base + mlen);
        spans.push(Span {
            file,
            addr,
            len: end - addr,
            off: (addr - base) as u64,
        });
    }
    spans.sort_unstable_by_key(|s| s.addr);
    spans.dedup_by(|next, prev| {
        if next.file == prev.file && next.addr < prev.addr + prev.len {
            prev.len = prev.len.max(next.addr + next.len - prev.addr);
            true
        } else {
            false
        }
    });
    spans
}

struct Unit {
    /// Page-aligned outward (what to read).
    spans: Vec<Span>,
    /// Page-aligned inward (what to evict: pages shared with neighbours stay).
    inner: Vec<Span>,
    bytes: u64,
    resident: bool,
    parts: Vec<Part>,
}

/// An on-demand piece of a unit (see `UnitSpec::parts`).
struct Part {
    spans: Vec<Span>,
    inner: Vec<Span>,
    bytes: u64,
}

/// Evict the lowest priority first, with ties in least-recently-used order.
type PartRank = (u64, u64);
type PartId = (usize, usize);

#[derive(Default)]
struct PartHistory {
    last: u64,
    /// One bit per pass through the routed layers, newest in the low bit.
    visits: u32,
    /// A demand read can be released several units later by a GPU pass.
    /// Do not use its score again for a prediction.
    active: bool,
}

/// The parts kept in the page cache between uses, and the parts of
/// the units in use. Cache entries and device mappings follow actual
/// admissions. Only small routing counters survive an eviction.
#[derive(Default)]
struct PartCache {
    cap: u64,
    used: u64,
    clock: u64,
    /// Number of units with on-demand parts, and a clock in such visits.
    layers: u64,
    visit: u64,
    /// Last sparse visit and count, bounded by the parts in the model.
    recent: std::collections::HashMap<PartId, PartHistory>,
    entries: std::collections::HashMap<PartId, (PartRank, u64)>,
    by_use: std::collections::BTreeMap<PartRank, PartId>,
    in_use: Vec<(usize, usize)>,
    /// Predicted parts waiting for the reader, the one it is reading, and those it has read and
    /// no pass has used yet.
    pending: std::collections::VecDeque<(usize, usize)>,
    loading: Option<(usize, usize)>,
    ready: Vec<(usize, usize)>,
    /// The part the evictor is dropping (`Inner::evict_loop`): not to be marked in use meanwhile.
    evicting: Option<(usize, usize)>,
    /// With a device mapping the pages itself through this process's page tables
    /// (`Inner::device_maps`): the parts whose pages are in those tables since they were last
    /// dropped (`populate`).
    mapped: std::collections::HashSet<(usize, usize)>,
    /// With an accelerator mapping the cached parts (`StreamHook::track_parts`): the parts let in
    /// (true) and out (false) since it last looked.
    log: Option<Vec<((usize, usize), bool)>>,
    /// Parts a pass over most of their unit's parts wants kept after it, the most wanted first
    /// (`StreamHook::keep_parts`).
    keep: Vec<(usize, usize)>,
}

impl PartCache {
    fn cached(&self, k: PartId) -> bool {
        self.entries.contains_key(&k) || self.in_use.contains(&k)
    }

    /// Successive batches can use quite different experts. Even when a
    /// whole step fits, a scan in layer order can evict the next step's hot
    /// experts just before they are needed. Broad prompt scans use `keep`.
    fn begin_routes(&mut self, scan: bool) -> bool {
        self.visit += 1;
        !scan && self.cap != 0 && self.layers > 1
    }

    fn route(&mut self, k: PartId) {
        let h = self.recent.entry(k).or_default();
        // Keep a rolling window so that a burst of old visits expires
        // even if the expert still appears once every few steps. A partial
        // pass (for example a short verification) counts at least once.
        let age = ((self.visit - h.last) / self.layers).clamp(1, u32::BITS as u64);
        h.visits = h.visits.checked_shl(age as u32).unwrap_or(0) | 1;
        h.last = self.visit;
        h.active = true;
    }

    fn rank(&mut self, k: PartId) -> PartRank {
        self.clock += 1;
        let score = self.recent.get(&k).filter(|h| h.active).map_or(0, |h| {
            // Each pair of previous visits buys a pass of priority.
            // Count the last three twice so a new run of hits matters
            // immediately. Capping the lead lets a changed route take over.
            let past = h.visits >> 1;
            let passes = ((past.count_ones() + (past & 7).count_ones()) / 2).min(16);
            h.last + u64::from(passes) * self.layers
        });
        (self.visit.max(score), self.clock)
    }

    /// Marks `k` used now; true if it was cached.
    fn touch(&mut self, k: PartId) -> bool {
        let rank = self.rank(k);
        match self.entries.get_mut(&k) {
            Some(e) => {
                self.by_use.remove(&e.0);
                e.0 = rank;
                self.by_use.insert(rank, k);
                true
            }
            None => false,
        }
    }

    /// Keeps `k` (`bytes`) cached; returns the parts to evict (possibly `k` itself) to stay
    /// within the capacity, never one in use. With `scan`, a full cache keeps what it holds and
    /// `k` is the one evicted.
    fn admit(&mut self, k: (usize, usize), bytes: u64, scan: bool) -> Vec<(usize, usize)> {
        if self.entries.contains_key(&k) {
            return Vec::new();
        }
        if bytes > self.cap || (scan && self.used + bytes > self.cap) {
            return vec![k];
        }
        let rank = self.rank(k);
        if self.used + bytes > self.cap && self.by_use.first_key_value().is_some_and(|(&oldest, _)| oldest > rank) {
            return vec![k];
        }
        self.entries.insert(k, (rank, bytes));
        self.by_use.insert(rank, k);
        self.used += bytes;
        if let Some(l) = &mut self.log {
            l.push((k, true));
        }
        let mut out = Vec::new();
        let mut skipped = Vec::new();
        while self.used > self.cap {
            let Some((stamp, v)) = self.by_use.pop_first() else { break };
            if self.in_use.contains(&v) {
                skipped.push((stamp, v));
                continue;
            }
            let (_, b) = self.entries.remove(&v).unwrap();
            self.used -= b;
            if let Some(l) = &mut self.log {
                l.push((v, false));
            }
            out.push(v);
        }
        for (stamp, v) in skipped {
            self.by_use.insert(stamp, v);
        }
        out
    }

    /// The parts a unit's pass `used` (no longer in use) go to the cache; returns the parts to
    /// evict. A `scan` (a pass over most of the unit's parts) only fills free room with them,
    /// except those of `keep` (the most wanted first), which enter as the most recently used
    /// parts do.
    fn settle(
        &mut self,
        used: &[(usize, usize)],
        keep: &[(usize, usize)],
        scan: bool,
        bytes: &dyn Fn((usize, usize)) -> u64,
    ) -> Vec<(usize, usize)> {
        let mut out = Vec::new();
        let kept = |k: &(usize, usize)| scan && keep.contains(k);
        for &k in used.iter().filter(|k| !kept(k)) {
            out.extend(self.admit(k, bytes(k), scan));
        }
        // The most wanted last, so that it is the most recent.
        for &k in keep.iter().rev().filter(|k| scan && used.contains(k)) {
            if !self.touch(k) {
                out.extend(self.admit(k, bytes(k), false));
            }
        }
        if !self.recent.is_empty() {
            for k in used {
                if let Some(h) = self.recent.get_mut(k) {
                    h.active = false;
                }
            }
        }
        out
    }
}

struct State {
    /// Position (in `order`) of the unit in use or expected next.
    cur: usize,
    /// Nonresident units that repeat each pass. A device plan can own
    /// the suffix, so a pass then wraps at the last host unit.
    repeat: usize,
    /// An explicit request can still read a unit outside that prefix.
    requested: bool,
    loaded: Vec<bool>,
    /// Units in use (several when a GPU pass keeps earlier units busy while it enters the next).
    in_use: Vec<usize>,
    /// Being read by the reader, and being evicted by the evictor.
    loading: Option<usize>,
    evicting: Option<usize>,
    stop: bool,
}

impl State {
    /// How many units to cycle through from `cur`. When every host unit
    /// is resident, leave the reader idle until an explicit request.
    fn read_ahead(&self) -> usize {
        if self.requested && self.cur >= self.repeat {
            self.loaded.len()
        } else {
            self.repeat
        }
    }
}

/// What the reader fetches next.
enum Job {
    /// A streamed unit, by position in `order`.
    Unit(usize),
    /// A predicted part `(unit, part)`.
    Part((usize, usize)),
}

/// Page-cache drops left to the evictor thread (`msync(MS_INVALIDATE)` costs ~50 ms per GB on
/// Darwin, which would otherwise sit between two units of a pass).
enum Evict {
    /// A streamed unit, by position in `order`.
    Unit(usize),
    /// An on-demand part `(unit, part)` the part cache let go.
    Part(usize, usize),
}

#[derive(Default)]
struct Counters {
    bytes_read: AtomicU64,
    bytes_cached: AtomicU64,
    bytes_evicted: AtomicU64,
    stall_ns: AtomicU64,
    stalls: AtomicU64,
    io_ns: AtomicU64,
    throttle_ns: AtomicU64,
    units: AtomicU64,
    resident_uses: AtomicU64,
    parts: AtomicU64,
    parts_cached: AtomicU64,
    evict_ns: AtomicU64,
    parts_prefetched: AtomicU64,
    parts_prefetch_used: AtomicU64,
}

struct Inner {
    opts: StreamOptions,
    files: Vec<std::fs::File>,
    /// `(address, length)` of each file's mapping.
    maps: Vec<(usize, usize)>,
    units: Vec<Unit>,
    /// Streamed units in execution order, and each unit's position in it.
    order: Vec<usize>,
    pos: Vec<Option<usize>>,
    managed: bool,
    page: usize,
    /// Emulated storage bandwidth in bytes/s as f64 bits, 0 for none.
    rate: AtomicU64,
    throttle: Mutex<Throttle>,
    st: Mutex<State>,
    cv: Condvar,
    c: Counters,
    parts: Mutex<PartCache>,
    /// On-demand loads in progress: the reader's read-ahead waits for them.
    demand: std::sync::atomic::AtomicUsize,
    /// The streamed units are read by an accelerator (GPU decoding wraps them per pass): the
    /// read-ahead does not touch their pages, which the device maps itself (on an M5 Max, touching
    /// cost the reader ~60 ms per GB: 0.69 -> 0.83 tok/s on Qwen3.8-27B Q2_K_P at 3 GB/s).
    device_reads: std::sync::atomic::AtomicBool,
    /// A device reads the streamed units and parts in place through this process's page tables
    /// (CUDA on a DGX Spark's GB10). Its translations of a file's large folios outlive a partial
    /// unmapping: once a `MADV_DONTNEED` dropped part of a huge (PMD) mapping or of a 64 KB
    /// contiguous run of entries (arm64 `contpte`), and the pages it dropped were reused, the
    /// device read other bytes there while the CPU read the file's (`device_blocks`). So the
    /// mappings take no huge pages and the evictor drops whole runs only ([`Self::block`]).
    /// Each unit and part is also mapped (`populate`) before the device reads it, once until it
    /// is dropped (`unit_mapped`, `PartCache::mapped`): without it a prompt whose file `cat`
    /// had cached whole met values out of range on the device (Qwen3-30B-A3B's experts: every
    /// run, with or without the whole runs; Qwen3-8B's layers: 1 of 6).
    device_maps: std::sync::atomic::AtomicBool,
    /// The streamed files would fit this device held in memory ([`StreamHook::held_fits`]).
    held_fits: bool,
    /// Per unit: its pages are in this process's page tables since it was last dropped (with
    /// [`Self::device_maps`]).
    unit_mapped: Vec<std::sync::atomic::AtomicBool>,
    /// Evictions waiting for the evictor thread, and whether it is to stop (once they are done).
    evq: Mutex<(Vec<Evict>, bool)>,
    evcv: Condvar,
}

/// The streaming engine shared by the models it serves (see the module docs).
pub struct Streamer {
    inner: Arc<Inner>,
    thread: Mutex<Option<std::thread::JoinHandle<()>>>,
    evictor: Mutex<Option<std::thread::JoinHandle<()>>>,
    plan: StreamPlan,
    /// Accelerator state tied to the streamed memory (a GPU's wraps of the cached experts),
    /// dropped with the streamer.
    device: Mutex<Option<Box<dyn std::any::Any + Send + Sync>>>,
}

/// A model's link to a streamer: unit `base + i` is the model's unit `i`.
#[derive(Clone)]
pub struct StreamHook {
    s: Arc<Streamer>,
    base: usize,
}

/// Marks a unit as in use until dropped.
pub struct UnitGuard<'a>(Option<(&'a Streamer, usize)>);

impl Drop for UnitGuard<'_> {
    fn drop(&mut self) {
        if let Some((s, u)) = self.0 {
            s.end(u);
        }
    }
}

/// A [`StreamHook`] that does not keep its streamer alive ([`StreamHook::downgrade`]).
#[derive(Clone)]
pub struct WeakHook {
    s: std::sync::Weak<Streamer>,
    base: usize,
}

impl WeakHook {
    /// The hook, while its streamer is alive.
    pub fn upgrade(&self) -> Option<StreamHook> {
        Some(StreamHook {
            s: self.s.upgrade()?,
            base: self.base,
        })
    }
}

impl StreamHook {
    pub fn new(s: Arc<Streamer>, base: usize) -> Self {
        Self { s, base }
    }
    /// This hook without keeping the streamer alive: for what may outlive the model (a GPU
    /// decode plan a session keeps for a rewind), which must not keep the reader running while
    /// the files are unmapped.
    pub fn downgrade(&self) -> WeakHook {
        WeakHook {
            s: Arc::downgrade(&self.s),
            base: self.base,
        }
    }
    /// Waits until the model's unit `i` is in memory; it stays in use until the guard drops.
    pub fn enter(&self, i: usize) -> UnitGuard<'_> {
        let u = self.base + i;
        self.s.begin(u);
        UnitGuard(Some((&self.s, u)))
    }
    /// Inside `enter(i)`: reads parts `ids` of the model's unit `i` (the MoE experts a pass
    /// routed to) and waits for them. They stay in memory until the unit's guard drops, then in
    /// the part cache while it has room.
    pub fn need_parts(&self, i: usize, ids: &[usize]) {
        self.s.need_parts(self.base + i, ids);
    }
    /// Hints that parts `ids` of the model's unit `i` will be needed soon (experts predicted
    /// for the next MoE layer): the reader fetches them ahead of its read-ahead of whole units.
    pub fn prefetch_parts(&self, i: usize, ids: &[usize]) {
        self.s.prefetch_parts(self.base + i, ids);
    }
    /// Starts reading parts `ids` of the model's unit `i` from storage without waiting (advisory
    /// reads of their pages not in memory, all in flight at once), for experts a pass is likely
    /// to route to soon: a later [`Self::need_parts`] then waits for reads under way instead of
    /// starting them. Parts in use or cached are skipped; nothing is accounted to the part
    /// cache. Returns the bytes requested (counted as read from storage).
    pub fn advise_parts(&self, i: usize, ids: &[usize]) -> u64 {
        self.s.advise_parts(self.base + i, ids)
    }
    /// Before [`Self::need_parts`] of a pass that uses most parts of the model's unit `i` (a
    /// prefill pass over a MoE layer, which the part cache otherwise only fills free room
    /// with): the parts `ids` of them, the most wanted first, are kept after the pass as the
    /// most recently used parts are, in place of the ones used longest ago, as far as two
    /// thirds of the part cache go (each unit its share). For the experts of a prompt's last
    /// tokens, which the first decode steps route to more than to another subject's.
    pub fn keep_parts(&self, i: usize, ids: &[usize]) {
        self.s.keep_parts(self.base + i, ids);
    }
    /// The streamer's settings.
    pub fn options(&self) -> &StreamOptions {
        self.s.options()
    }
    /// Bytes of on-demand parts the part cache can still take without putting any out.
    pub fn part_cache_room(&self) -> u64 {
        let (used, cap) = self.s.part_cache_usage();
        cap.saturating_sub(used)
    }
    /// [`Self::enter`] without a guard, for passes that keep several units busy at once (a GPU
    /// pass enters the next layer while the device still reads the last): waits for unit `i`,
    /// which stays in use until [`Self::leave`].
    pub fn begin(&self, i: usize) {
        self.s.begin(self.base + i);
    }
    /// Ends a [`Self::begin`].
    pub fn leave(&self, i: usize) {
        self.s.end(self.base + i);
    }
    /// Whether the model's unit `i` is in the resident set (or the streamer keeps no budget, so
    /// that nothing is dropped after use).
    pub fn is_resident(&self, i: usize) -> bool {
        self.s.inner.units.get(self.base + i).is_none_or(|u| u.resident)
    }
    /// A split's device plan has its own copies from `upto` onwards.
    /// Wrap read-ahead at the end of the host prefix. A CPU fallback can
    /// still enter any unit, including the ones kept on the device.
    pub(crate) fn prefetch_prefix(&self, upto: usize) {
        let inner = &self.s.inner;
        let mut st = inner.st.lock().unwrap();
        st.repeat = inner.order.partition_point(|&u| u < self.base + upto);
        if !st.requested && st.cur >= st.repeat {
            st.cur = 0;
        }
        inner.cv.notify_all();
    }
    /// Tells the streamer whether an accelerator reads the streamed units (see
    /// `Inner::device_reads`): then the read-ahead leaves mapping their pages to the device.
    pub fn set_device_reads(&self, on: bool) {
        self.s.inner.device_reads.store(on, Relaxed);
    }
    /// Whether the streamed files would fit this device held in memory
    /// ([`DeviceMemory::too_big`], measured when the streamer was made): where they would not,
    /// no held run gives bits a streamed prompt must match.
    pub fn held_fits(&self) -> bool {
        self.s.inner.held_fits
    }
    /// Tells the streamer that a device reads the streamed units and parts in place through
    /// this process's page tables, which must then hold their pages (`Inner::device_maps`).
    pub fn set_device_maps(&self, on: bool) {
        let inner = &self.s.inner;
        if on && !inner.device_maps.swap(true, Relaxed) {
            inner.device_blocks();
        } else if !on {
            inner.device_maps.store(false, Relaxed);
        }
    }
    /// On-demand parts (MoE experts) of the model's unit `i`.
    pub fn part_count(&self, i: usize) -> usize {
        self.s.inner.units.get(self.base + i).map_or(0, |u| u.parts.len())
    }
    /// The memory of part `p` of the model's unit `i`, as page-aligned spans.
    pub fn part_spans(&self, i: usize, p: usize) -> Vec<(usize, usize)> {
        self.s
            .inner
            .units
            .get(self.base + i)
            .and_then(|u| u.parts.get(p))
            .map_or_else(Vec::new, |q| q.spans.iter().map(|s| (s.addr, s.len)).collect())
    }
    /// Whether part `p` of the model's unit `i` is in use or in the part cache (else its pages
    /// may be dropped: an accelerator should let go of its mapping).
    pub fn part_cached(&self, i: usize, p: usize) -> bool {
        self.s.inner.parts.lock().unwrap().cached((self.base + i, p))
    }
    /// Filter a batch of accelerator mappings under one cache lock.
    /// The remaining (unit, part) pairs can be released by the device.
    pub fn retain_uncached_parts(&self, parts: &mut Vec<(usize, usize)>) {
        let pc = self.s.inner.parts.lock().unwrap();
        parts.retain(|&(u, p)| !pc.cached((self.base + u, p)));
    }
    /// Takes out of the part cache the parts the system no longer holds in memory (their first,
    /// middle or last page is gone); returns how many. For an accelerator about to map every
    /// cached part after a pass that read far more than the cache: mapping a part reads it.
    pub fn prune_parts(&self) -> usize {
        self.s.inner.prune_parts()
    }
    /// Starts recording which parts enter and leave the part cache (see [`Self::part_changes`])
    /// and returns the parts of this model cached now (`(unit, part)`, the model's unit indices).
    pub fn track_parts(&self) -> Vec<(usize, usize)> {
        let mut pc = self.s.inner.parts.lock().unwrap();
        if pc.log.is_none() {
            pc.log = Some(Vec::new());
        }
        let n = self.s.inner.units.len();
        pc.entries
            .keys()
            .filter(|k| k.0 >= self.base && k.0 < n)
            .map(|k| (k.0 - self.base, k.1))
            .collect()
    }
    /// The parts of this model that entered (true) or left (false) the part cache since the last
    /// call, in order (after [`Self::track_parts`]).
    pub fn part_changes(&self) -> Vec<(usize, usize, bool)> {
        let mut pc = self.s.inner.parts.lock().unwrap();
        let Some(l) = pc.log.as_mut() else { return Vec::new() };
        let all = std::mem::take(l);
        all.into_iter()
            .filter(|(k, _)| k.0 >= self.base)
            .map(|(k, on)| (k.0 - self.base, k.1, on))
            .collect()
    }
    /// Accelerator state kept with the streamer (see `Streamer::device`).
    pub fn device_state(&self) -> &Mutex<Option<Box<dyn std::any::Any + Send + Sync>>> {
        &self.s.device
    }
    /// The memory the model's unit `i` reads, as page-aligned `(address, length)` spans (adjacent
    /// tensors merged).
    pub fn unit_spans(&self, i: usize) -> Vec<(usize, usize)> {
        self.s
            .inner
            .units
            .get(self.base + i)
            .map_or_else(Vec::new, |u| u.spans.iter().map(|s| (s.addr, s.len)).collect())
    }
    /// Reads `ranges` (`(address, length)` inside the mapped files) now, ahead of the read-ahead:
    /// the embedding rows of the tokens a pass is about to look up, which would otherwise fault
    /// in one page at a time behind the reader's requests.
    pub fn need_ranges(&self, ranges: &[(usize, usize)]) {
        self.s.need_ranges(ranges);
    }
}

/// `hook.enter(i)` if there is a hook.
pub(crate) fn enter(hook: &Option<StreamHook>, i: usize) -> UnitGuard<'_> {
    match hook {
        Some(h) => h.enter(i),
        None => UnitGuard(None),
    }
}

impl Streamer {
    /// Starts streaming `units` (in execution order) of models whose weights borrow `files`
    /// (all of them memory-mapped).
    pub fn new(files: &[&ModelFiles], units: Vec<UnitSpec>, opts: StreamOptions) -> Result<Arc<Self>> {
        Self::with_residency(files, units, opts, false)
    }

    fn with_residency(files: &[&ModelFiles], units: Vec<UnitSpec>, opts: StreamOptions, front: bool) -> Result<Arc<Self>> {
        let t0 = Instant::now();
        let page = sys::page_size();
        let mut maps = Vec::new();
        let mut handles = Vec::new();
        for f in files {
            let ms = f
                .mappings()
                .context("streaming needs memory-mapped weights (open the files with mmap)")?;
            for m in ms {
                maps.push((m.bytes.as_ptr() as usize, m.bytes.len()));
                handles.push(m.file.try_clone().context("duplicate file handle")?);
            }
        }
        let locate = |a: usize| maps.iter().position(|&(b, l)| a >= b && a < b + l);
        let mut plan = StreamPlan::default();
        let mut built = Vec::with_capacity(units.len());
        // Page-aligned spans of `ranges`: outward (read) and inward (evict), and their bytes.
        let build = |ranges: &[(usize, usize)], plan: &mut StreamPlan| -> (Vec<Span>, Vec<Span>, u64) {
            let mut rs: Vec<(usize, usize)> = ranges.iter().copied().filter(|r| r.1 > 0).collect();
            rs.sort_unstable();
            // Bridge small gaps (e.g. norms) only within one file. A gap
            // between heap allocations is not part of the copied weights.
            let mut merged: Vec<(usize, usize)> = Vec::new();
            for (a, l) in rs {
                match merged.last_mut() {
                    Some(m)
                        if a.saturating_sub(m.0 + m.1) <= 1 << 20
                            && locate(a) == locate(m.0)
                            && (a <= m.0 + m.1 || locate(a).is_some()) =>
                    {
                        m.1 = m.1.max(a + l - m.0);
                    }
                    _ => merged.push((a, l)),
                }
            }
            let (mut spans, mut inner) = (Vec::new(), Vec::new());
            let mut bytes = 0u64;
            for (a, l) in merged {
                let Some(fi) = locate(a) else {
                    plan.unmapped_bytes += l as u64;
                    continue;
                };
                let (base, mlen) = maps[fi];
                let s = a & !(page - 1);
                let e = (a + l).next_multiple_of(page).min(base + mlen);
                spans.push(Span {
                    file: fi,
                    addr: s,
                    len: e - s,
                    off: (s - base) as u64,
                });
                let (is, ie) = (a.next_multiple_of(page), (a + l) & !(page - 1));
                if ie > is {
                    inner.push(Span {
                        file: fi,
                        addr: is,
                        len: ie - is,
                        off: (is - base) as u64,
                    });
                }
                bytes += (e - s) as u64;
            }
            (spans, inner, bytes)
        };
        for u in &units {
            let (spans, inner, bytes) = build(&u.ranges, &mut plan);
            let parts: Vec<Part> = u
                .parts
                .iter()
                .map(|r| {
                    let (spans, inner, bytes) = build(r, &mut plan);
                    Part { spans, inner, bytes }
                })
                .collect();
            plan.part_bytes += parts.iter().map(|p| p.bytes).sum::<u64>();
            built.push(Unit {
                spans,
                inner,
                bytes,
                resident: false,
                parts,
            });
        }

        let managed = opts.managed();
        let mut part_cache = 0;
        if managed {
            let budget = opts
                .resident_bytes
                .unwrap_or_else(|| opts.cache_budget.unwrap().saturating_sub(opts.prefetch_bytes));
            let mut used = 0;
            let order = if front {
                choose_front(&built, budget)
            } else {
                choose_resident(&units, &built, budget)
            };
            for i in order {
                built[i].resident = true;
                used += built[i].bytes;
            }
            // The parts get what the units leave of the budget.
            if opts.resident_bytes.is_none() {
                part_cache = budget.saturating_sub(used);
            }
        }
        let part_cache = if plan.part_bytes > 0 {
            opts.part_cache_bytes.unwrap_or(part_cache)
        } else {
            0
        };
        plan.part_cache_bytes = part_cache;
        let order: Vec<usize> = (0..built.len()).filter(|&i| !built[i].resident).collect();
        let mut pos = vec![None; built.len()];
        for (p, &u) in order.iter().enumerate() {
            pos[u] = Some(p);
        }
        for (u, b) in units.iter().zip(&built) {
            plan.units.push((u.name.clone(), b.bytes, b.resident));
            if b.resident {
                plan.resident_bytes += b.bytes;
            } else {
                plan.streamed_bytes += b.bytes;
            }
        }
        let n = order.len();
        let n_units = built.len();
        let layers = built.iter().filter(|u| !u.parts.is_empty()).count() as u64;
        let held_fits = !DeviceMemory::detect().too_big(maps.iter().map(|m| m.1 as u64).sum());
        let rate = AtomicU64::new(opts.flash_bytes_per_sec.map_or(0, f64::to_bits));
        let inner = Arc::new(Inner {
            rate,
            throttle: Mutex::new(Throttle::new()),
            opts,
            files: handles,
            maps,
            units: built,
            order,
            pos,
            managed,
            page,
            st: Mutex::new(State {
                cur: 0,
                repeat: n,
                requested: false,
                loaded: vec![false; n],
                in_use: Vec::new(),
                loading: None,
                evicting: None,
                stop: false,
            }),
            cv: Condvar::new(),
            c: Counters::default(),
            parts: Mutex::new(PartCache {
                cap: part_cache,
                layers,
                ..Default::default()
            }),
            demand: std::sync::atomic::AtomicUsize::new(0),
            device_reads: std::sync::atomic::AtomicBool::new(false),
            device_maps: std::sync::atomic::AtomicBool::new(false),
            unit_mapped: (0..n_units).map(|_| std::sync::atomic::AtomicBool::new(false)).collect(),
            held_fits,
            evq: Mutex::new((Vec::new(), false)),
            evcv: Condvar::new(),
        });
        if managed {
            plan.resident_failures = inner.setup();
            plan.warm_part_bytes = inner.seed_parts();
        }
        // Start counting from here: the set-up reads are not part of any pass.
        inner.reset_counters();
        plan.setup = t0.elapsed();
        let th = {
            let inner = inner.clone();
            std::thread::Builder::new()
                .name("oxinfer-stream".into())
                .spawn(move || inner.io_loop())
                .context("start the weight streaming thread")?
        };
        // If starting the evictor fails, Drop must still join the reader before the
        // caller can unmap the files.
        let s = Self {
            inner,
            thread: Mutex::new(Some(th)),
            evictor: Mutex::new(None),
            plan,
            device: Mutex::new(None),
        };
        let inner = s.inner.clone();
        let ev = std::thread::Builder::new()
            .name("oxinfer-evict".into())
            .spawn(move || inner.evict_loop())
            .context("start the page-cache eviction thread")?;
        *s.evictor.lock().unwrap() = Some(ev);
        Ok(Arc::new(s))
    }

    pub fn plan(&self) -> &StreamPlan {
        &self.plan
    }

    pub fn options(&self) -> &StreamOptions {
        &self.inner.opts
    }

    pub fn stats(&self) -> StreamStats {
        let c = &self.inner.c;
        StreamStats {
            bytes_read: c.bytes_read.load(Relaxed),
            bytes_cached: c.bytes_cached.load(Relaxed),
            bytes_evicted: c.bytes_evicted.load(Relaxed),
            stall: Duration::from_nanos(c.stall_ns.load(Relaxed)),
            stalls: c.stalls.load(Relaxed),
            io_busy: Duration::from_nanos(c.io_ns.load(Relaxed)),
            throttled: Duration::from_nanos(c.throttle_ns.load(Relaxed)),
            units: c.units.load(Relaxed),
            resident_uses: c.resident_uses.load(Relaxed),
            parts: c.parts.load(Relaxed),
            parts_cached: c.parts_cached.load(Relaxed),
            evict_time: Duration::from_nanos(c.evict_ns.load(Relaxed)),
            parts_prefetched: c.parts_prefetched.load(Relaxed),
            parts_prefetch_used: c.parts_prefetch_used.load(Relaxed),
        }
    }

    /// Bytes of the mapped files currently in the page cache (`mincore` over every mapping;
    /// None where the platform cannot tell).
    pub fn cached_bytes(&self) -> Option<u64> {
        let mut n = 0;
        for &(a, l) in &self.inner.maps {
            let a0 = a & !(self.inner.page - 1);
            n += sys::resident_bytes(a0, (a + l - a0).next_multiple_of(self.inner.page), self.inner.page)?;
        }
        Some(n)
    }

    /// Bytes of on-demand parts (MoE experts) the part cache holds now, and its capacity.
    pub fn part_cache_usage(&self) -> (u64, u64) {
        let pc = self.inner.parts.lock().unwrap();
        (pc.used, pc.cap)
    }

    /// Lets go of the on-demand parts the part cache keeps between uses (except those in use or
    /// read ahead for the pass to come) and drops their pages from the page cache, in the
    /// background. They are read from storage again when next needed. Returns the bytes let go.
    pub fn release_part_cache(&self) -> u64 {
        let inner = &self.inner;
        let mut out = Vec::new();
        let mut bytes = 0;
        {
            let mut pc = inner.parts.lock().unwrap();
            let busy: Vec<(usize, usize)> = pc
                .in_use
                .iter()
                .chain(pc.pending.iter())
                .chain(pc.ready.iter())
                .chain(pc.loading.iter())
                .copied()
                .collect();
            pc.recent.clear();
            let gone: Vec<(PartId, PartRank, u64)> = pc
                .entries
                .iter()
                .filter(|(k, _)| !busy.contains(k))
                .map(|(k, &(stamp, b))| (*k, stamp, b))
                .collect();
            for (k, stamp, b) in gone {
                pc.entries.remove(&k);
                pc.by_use.remove(&stamp);
                pc.used -= b;
                bytes += b;
                if let Some(l) = &mut pc.log {
                    l.push((k, false));
                }
                out.push(k);
            }
        }
        inner.queue_evictions(out.into_iter().map(|(u, p)| Evict::Part(u, p)));
        bytes
    }

    /// Changes the emulated storage bandwidth while running.
    pub fn set_flash_bytes_per_sec(&self, rate: Option<f64>) {
        self.inner.rate.store(rate.map_or(0, f64::to_bits), Relaxed);
    }

    fn begin(&self, u: usize) {
        let inner = &self.inner;
        let Some(p) = inner.pos.get(u).copied().flatten() else {
            inner.c.resident_uses.fetch_add(1, Relaxed);
            return;
        };
        inner.c.units.fetch_add(1, Relaxed);
        let mut st = inner.st.lock().unwrap();
        if st.cur != p || (!st.requested && p >= st.repeat) {
            st.cur = p;
            inner.cv.notify_all();
        }
        st.requested = true;
        if !st.loaded[p] {
            let t = Instant::now();
            inner.c.stalls.fetch_add(1, Relaxed);
            // After an explicit shutdown, let the OS fault mapped pages in on demand.
            while !st.loaded[p] && !st.stop {
                st = inner.cv.wait(st).unwrap();
            }
            inner.c.stall_ns.fetch_add(t.elapsed().as_nanos() as u64, Relaxed);
        }
        if !st.in_use.contains(&p) {
            st.in_use.push(p);
        }
        drop(st);
        // (Mapped by the reader as a rule; here when it found the unit loaded already.)
        inner.map_unit(u);
    }

    fn need_parts(&self, u: usize, ids: &[usize]) {
        let inner = &self.inner;
        let Some(unit) = inner.units.get(u) else { return };
        part_trace(u, ids);
        let mut spans = Vec::new();
        let mut marked = Vec::new();
        // A prediction can still be on its way when the real route is
        // known. Count that wait even if the subsequent probe hits.
        let mut waited = None;
        {
            // A part the reader is fetching on a prediction is waited for, not read twice; one
            // the evictor is dropping is waited for too, and the parts are marked in use under
            // the lock it looks at, so that it never drops the pages of a part in use (a device
            // reading them in place, `UnitGate::need_parts`, does not fault them back in as the
            // host does: Qwen3-30B-A3B's streamed prompts on a DGX Spark read other bytes then).
            let mut st = inner.st.lock().unwrap();
            let mut pc = loop {
                let pc = inner.parts.lock().unwrap();
                let busy = |k: Option<(usize, usize)>| k.is_some_and(|k| k.0 == u && ids.contains(&k.1));
                if st.stop || !(busy(pc.loading) || busy(pc.evicting)) {
                    break pc;
                }
                drop(pc);
                waited.get_or_insert_with(|| {
                    inner.c.stalls.fetch_add(1, Relaxed);
                    Instant::now()
                });
                st = inner.cv.wait(st).unwrap();
            };
            drop(st);
            pc.pending.retain(|k| !(k.0 == u && ids.contains(&k.1)));
            // A pass over most of the unit's parts (`release_parts`) leaves the order of the
            // cached ones as the passes before it left it: what it wants kept, it says
            // (`keep_parts`).
            let scan = scan_pass(ids.len(), unit.parts.len());
            let track = pc.begin_routes(scan) && inner.managed && inner.opts.evict;
            for &p in ids {
                let Some(part) = unit.parts.get(p) else { continue };
                if pc.in_use.contains(&(u, p)) {
                    continue;
                }
                pc.in_use.push((u, p));
                marked.push(p);
                inner.c.parts.fetch_add(1, Relaxed);
                if let Some(i) = pc.ready.iter().position(|&k| k == (u, p)) {
                    pc.ready.swap_remove(i);
                    inner.c.parts_prefetch_used.fetch_add(1, Relaxed);
                }
                if track {
                    pc.route((u, p));
                }
                if if scan { pc.entries.contains_key(&(u, p)) } else { pc.touch((u, p)) } {
                    inner.c.parts_cached.fetch_add(1, Relaxed);
                }
                // Cached parts are probed too (the OS may have dropped some of their pages).
                spans.extend_from_slice(&part.spans);
            }
        }
        if let Some(t) = waited {
            inner.c.stall_ns.fetch_add(t.elapsed().as_nanos() as u64, Relaxed);
        }
        if spans.is_empty() {
            return;
        }
        let t = Instant::now();
        inner.demand.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let missed = inner.load_spans(&spans, true, true);
        if inner.device_maps.load(Relaxed) {
            // (In use: the evictor leaves them, so they stay mapped until they are left.)
            let new: Vec<usize> = {
                let mut pc = inner.parts.lock().unwrap();
                marked.into_iter().filter(|&p| pc.mapped.insert((u, p))).collect()
            };
            for p in new {
                for sp in &unit.parts[p].spans {
                    populate(sp.addr, sp.len, inner.page);
                }
            }
        }
        inner.demand.fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
        if missed > 0 {
            if waited.is_none() {
                inner.c.stalls.fetch_add(1, Relaxed);
            }
            inner.c.stall_ns.fetch_add(t.elapsed().as_nanos() as u64, Relaxed);
        }
    }

    fn need_ranges(&self, ranges: &[(usize, usize)]) {
        let inner = &self.inner;
        let spans = row_spans(&inner.maps, ranges, inner.page);
        if spans.is_empty() {
            return;
        }
        let t = Instant::now();
        inner.demand.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let missed = inner.load_spans(&spans, true, true);
        inner.demand.fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
        if missed > 0 {
            inner.c.stalls.fetch_add(1, Relaxed);
            inner.c.stall_ns.fetch_add(t.elapsed().as_nanos() as u64, Relaxed);
        }
    }

    fn advise_parts(&self, u: usize, ids: &[usize]) -> u64 {
        let inner = &self.inner;
        let Some(unit) = inner.units.get(u) else { return 0 };
        let mut spans = Vec::new();
        {
            let pc = inner.parts.lock().unwrap();
            for &p in ids {
                let k = (u, p);
                if p >= unit.parts.len() || pc.in_use.contains(&k) || pc.entries.contains_key(&k) || pc.loading == Some(k) {
                    continue;
                }
                spans.extend_from_slice(&unit.parts[p].spans);
            }
        }
        let page = inner.page;
        let mut total = 0;
        for s in spans {
            // One page of the middle as the probe (as an on-demand request's).
            if sys::resident_bytes(s.addr + ((s.len / 2) & !(page - 1)), page, page) == Some(page as u64) {
                continue;
            }
            sys::advise(&inner.files[s.file], s);
            total += s.len as u64;
        }
        // (Counted here: a request that follows finds the pages of a read under way present.)
        inner.c.bytes_read.fetch_add(total, Relaxed);
        total
    }

    fn prefetch_parts(&self, u: usize, ids: &[usize]) {
        let inner = &self.inner;
        let Some(unit) = inner.units.get(u) else { return };
        {
            let mut pc = inner.parts.lock().unwrap();
            for &p in ids {
                let k = (u, p);
                if p >= unit.parts.len()
                    || pc.in_use.contains(&k)
                    || pc.entries.contains_key(&k)
                    || pc.pending.contains(&k)
                    || pc.loading == Some(k)
                    || pc.ready.contains(&k)
                {
                    continue;
                }
                pc.pending.push_back(k);
            }
        }
        let _st = inner.st.lock().unwrap();
        inner.cv.notify_all();
    }

    fn keep_parts(&self, u: usize, ids: &[usize]) {
        let inner = &self.inner;
        let Some(unit) = inner.units.get(u) else { return };
        let mut pc = inner.parts.lock().unwrap();
        pc.keep.retain(|k| k.0 != u);
        // Two thirds of the part cache, a unit's share of it.
        let mut room = pc.cap / 3 * 2 / pc.layers.max(1);
        for &p in ids {
            let Some(part) = unit.parts.get(p) else { continue };
            if part.bytes > room {
                break;
            }
            room -= part.bytes;
            pc.keep.push((u, p));
        }
    }

    /// After unit `u`: its parts go to the part cache, or out of the page cache when that is full.
    fn release_parts(&self, u: usize) {
        let inner = &self.inner;
        let out;
        {
            let mut pc = inner.parts.lock().unwrap();
            // Predictions for this unit that no pass asked for are dropped (or cached) too.
            pc.pending.retain(|k| k.0 != u);
            let unused: Vec<(usize, usize)> = pc.ready.iter().copied().filter(|k| k.0 == u).collect();
            pc.ready.retain(|k| k.0 != u);
            if !pc.in_use.iter().any(|k| k.0 == u) && unused.is_empty() {
                return;
            }
            let mut used: Vec<(usize, usize)> = pc.in_use.iter().copied().filter(|k| k.0 == u).collect();
            used.extend(unused);
            pc.in_use.retain(|k| k.0 != u);
            if !(inner.managed && inner.opts.evict) {
                return;
            }
            // A pass that used half of a unit's parts or more (a prefill chunk of a MoE: nearly every
            // expert of every layer, again at the next chunk) reads more experts than the cache
            // holds, in a cycle: least-recently-used would evict each one just before its next
            // use. Such a pass only fills free room, so that what the cache holds is a hit at
            // the next chunk (DeepSeek V4.1 IQ1_M, 115 GB of experts over a 90 GB cache, a 32k
            // prompt: 82% of the experts it needed were cached instead of 51%, 300 GB read
            // instead of 717, 79.4 tok/s instead of 74.6).
            // (Units of a few parts keep least-recently-used.)
            let scan = scan_pass(used.len(), inner.units[u].parts.len());
            let keep: Vec<(usize, usize)> = pc.keep.iter().copied().filter(|k| k.0 == u).collect();
            pc.keep.retain(|k| k.0 != u);
            out = pc.settle(&used, &keep, scan, &|k| inner.units[k.0].parts[k.1].bytes);
        }
        inner.queue_evictions(out.into_iter().map(|(u, p)| Evict::Part(u, p)));
    }

    fn end(&self, u: usize) {
        let inner = &self.inner;
        self.release_parts(u);
        let Some(p) = inner.pos.get(u).copied().flatten() else {
            return;
        };
        let mut st = inner.st.lock().unwrap();
        st.in_use.retain(|&q| q != p);
        st.loaded[p] = false;
        if inner.managed && inner.opts.evict {
            inner.queue_evictions([Evict::Unit(p)]);
        }
        // A later unit already entered keeps the read-ahead where it is.
        if st.in_use.is_empty() {
            st.cur = if p + 1 < st.repeat { p + 1 } else { 0 };
            st.requested = false;
        }
        inner.cv.notify_all();
    }
}

impl Streamer {
    /// Stops the reader thread (idempotent; dropping the last handle does it too). Call it before
    /// the mapped files go away when other handles may outlive them.
    pub fn shutdown(&self) {
        self.inner.st.lock().unwrap().stop = true;
        self.inner.cv.notify_all();
        if let Some(t) = self.thread.lock().unwrap().take() {
            let _ = t.join();
        }
        // The evictor finishes the queue first.
        self.inner.evq.lock().unwrap().1 = true;
        self.inner.evcv.notify_all();
        if let Some(t) = self.evictor.lock().unwrap().take() {
            let _ = t.join();
        }
    }
}

impl Drop for Streamer {
    fn drop(&mut self) {
        self.shutdown();
    }
}

/// A split on a discrete card keeps the final layers in device memory.
/// Keep the first layers in the host's file cache instead of spreading its
/// budget over weights that will only be read during the initial upload.
fn choose_front(units: &[Unit], mut left: u64) -> Vec<usize> {
    let mut chosen = Vec::new();
    for (i, u) in units.iter().enumerate() {
        if u.bytes > 0 && u.bytes <= left {
            left -= u.bytes;
            chosen.push(i);
        }
    }
    chosen
}

/// The resident set within `budget` bytes: units used several times per round first (most used
/// first), then the once-per-pass units spread evenly over the pass so the reader can work ahead
/// while they compute.
fn choose_resident(specs: &[UnitSpec], units: &[Unit], budget: u64) -> Vec<usize> {
    let mut left = budget;
    let mut chosen = Vec::new();
    let mut multi: Vec<usize> = (0..units.len()).filter(|&i| specs[i].uses > 1.0).collect();
    multi.sort_by(|&a, &b| specs[b].uses.total_cmp(&specs[a].uses));
    for i in multi {
        if units[i].bytes <= left {
            left -= units[i].bytes;
            chosen.push(i);
        }
    }
    let once: Vec<usize> = (0..units.len()).filter(|&i| specs[i].uses <= 1.0 && units[i].bytes > 0).collect();
    if once.is_empty() {
        return chosen;
    }
    let avg = once.iter().map(|&i| units[i].bytes).sum::<u64>() / once.len() as u64;
    let fit = ((left / avg.max(1)) as usize).min(once.len());
    let mut rest = Vec::new();
    for (k, &i) in once.iter().enumerate() {
        // Every (n / fit)-th unit (Bresenham), if it fits.
        let pick = (k + 1) * fit / once.len() > k * fit / once.len();
        if pick && units[i].bytes <= left {
            left -= units[i].bytes;
            chosen.push(i);
        } else {
            rest.push(i);
        }
    }
    for i in rest {
        if units[i].bytes <= left {
            left -= units[i].bytes;
            chosen.push(i);
        }
    }
    chosen.sort_unstable();
    chosen
}

impl Inner {
    fn reset_counters(&self) {
        let c = &self.c;
        for a in [
            &c.bytes_read,
            &c.bytes_cached,
            &c.bytes_evicted,
            &c.stall_ns,
            &c.stalls,
            &c.io_ns,
            &c.throttle_ns,
            &c.units,
            &c.resident_uses,
            &c.parts,
            &c.parts_cached,
            &c.evict_ns,
            &c.parts_prefetched,
            &c.parts_prefetch_used,
        ] {
            a.store(0, Relaxed);
        }
    }

    /// Optionally drops the whole files from the cache, then loads (and pins or copies) the
    /// resident units. Returns how many could not be pinned or copied.
    fn setup(&self) -> usize {
        if self.opts.cold_start {
            for (fi, &(a, l)) in self.maps.iter().enumerate() {
                let a0 = a & !(self.page - 1);
                let span = Span {
                    file: fi,
                    addr: a0,
                    len: (a + l - a0) & !(self.page - 1),
                    off: 0,
                };
                sys::evict(&self.files[fi], span);
            }
        }
        // The resident set loads at full speed (it is read once, before any pass).
        let mut failures = 0;
        for u in self.units.iter().filter(|u| u.resident) {
            match self.opts.resident_mode {
                ResidentMode::Cache => self.load(u, false),
                ResidentMode::Lock => {
                    self.load(u, false);
                    failures += u.spans.iter().filter(|s| !sys::lock(**s)).count().min(1);
                }
                ResidentMode::Copy => {
                    // Only whole pages can be remapped; the shared edge pages stay file-backed
                    // (and are loaded after: the copied pages count as resident).
                    failures += u.inner.iter().filter(|s| !sys::copy_in(&self.files[s.file], **s)).count().min(1);
                    self.load(u, false);
                }
            }
        }
        failures
    }

    /// Without `cold_start`: the parts an earlier run left in the page cache (three pages of each
    /// span resident) go to the part cache while it has room; the others found cached are
    /// dropped, as the part cache would have. Returns the bytes kept.
    fn seed_parts(&self) -> u64 {
        if self.opts.cold_start || !self.opts.evict {
            return 0;
        }
        let mut out = Vec::new();
        let mut kept = 0;
        {
            let mut pc = self.parts.lock().unwrap();
            for (u, unit) in self.units.iter().enumerate() {
                for (p, part) in unit.parts.iter().enumerate() {
                    if part.spans.is_empty() || !part.spans.iter().all(|s| self.span_cached(s)) {
                        continue;
                    }
                    let ev = pc.admit((u, p), part.bytes, true);
                    if ev.is_empty() {
                        kept += part.bytes;
                    }
                    out.extend(ev);
                }
            }
        }
        self.queue_evictions(out.into_iter().map(|(u, p)| Evict::Part(u, p)));
        kept
    }

    /// Whether `s` looks cached: its first, middle and last page are in memory.
    fn span_cached(&self, s: &Span) -> bool {
        let page = self.page;
        [s.addr, s.addr + ((s.len / 2) & !(page - 1)), s.addr + s.len - page]
            .iter()
            .all(|&a| sys::resident_bytes(a, page, page) == Some(page as u64))
    }

    /// Takes out of the part cache the parts whose pages the system took back
    /// ([`Self::span_cached`] fails for one of their spans), except those in use; returns how
    /// many. The part cache only accounts for pages it expects the page cache to hold: under
    /// memory pressure (a prefill pass reading several times the cache) the system drops them
    /// first, the cached parts being the pages used longest ago.
    fn prune_parts(&self) -> usize {
        if !self.opts.evict {
            return 0;
        }
        let gone: Vec<(usize, usize)> = {
            let mut pc = self.parts.lock().unwrap();
            let gone: Vec<(usize, usize)> = pc
                .entries
                .keys()
                .copied()
                .filter(|k| !pc.in_use.contains(k) && !self.units[k.0].parts[k.1].spans.iter().all(|s| self.span_cached(s)))
                .collect();
            for k in &gone {
                let (stamp, bytes) = pc.entries.remove(k).unwrap();
                pc.by_use.remove(&stamp);
                pc.used -= bytes;
                if let Some(l) = &mut pc.log {
                    l.push((*k, false));
                }
            }
            gone
        };
        let n = gone.len();
        // (What is left of them in memory goes too.)
        self.queue_evictions(gone.into_iter().map(|(u, p)| Evict::Part(u, p)));
        n
    }

    fn queue_evictions(&self, items: impl IntoIterator<Item = Evict>) {
        let mut q = self.evq.lock().unwrap();
        if q.1 {
            // Stopped: evict here.
            drop(q);
            for e in items {
                match e {
                    Evict::Unit(p) => self.evict(self.order[p]),
                    Evict::Part(u, p) => self.evict_part(u, p),
                };
            }
            return;
        }
        q.0.extend(items);
        self.evcv.notify_all();
    }

    /// The evictor thread: drops queued units and parts from the page cache, skipping those
    /// wanted again meanwhile (a unit back in the read-ahead, a part in use or cached again).
    /// Pages a GPU read stay wired for a while after their Metal buffer is released (50-260 ms
    /// on an M5 Max; `msync` then succeeds but leaves them cached), so what is still cached
    /// after the drop is tried again every 100 ms (each `msync` locks the file's pages, which the
    /// reader then waits for).
    fn evict_loop(&self) {
        // (last attempt, item, attempts)
        let mut retry: Vec<(Instant, Evict, u32)> = Vec::new();
        const RETRY: Duration = Duration::from_millis(100);
        const ATTEMPTS: u32 = 30;
        loop {
            let items: Vec<(Evict, u32)> = {
                let mut q = self.evq.lock().unwrap();
                loop {
                    if !q.0.is_empty() || retry.iter().any(|r| r.0.elapsed() >= RETRY) {
                        let mut v: Vec<(Evict, u32)> = std::mem::take(&mut q.0).into_iter().map(|e| (e, 0)).collect();
                        let mut i = 0;
                        while i < retry.len() {
                            if retry[i].0.elapsed() >= RETRY {
                                let (_, e, n) = retry.swap_remove(i);
                                v.push((e, n));
                            } else {
                                i += 1;
                            }
                        }
                        break v;
                    }
                    if q.1 {
                        return;
                    }
                    q = if retry.is_empty() {
                        self.evcv.wait(q).unwrap()
                    } else {
                        self.evcv.wait_timeout(q, RETRY / 4).unwrap().0
                    };
                }
            };
            for (e, n) in items {
                let done = match e {
                    Evict::Unit(p) => {
                        {
                            let mut st = self.st.lock().unwrap();
                            if st.loaded[p] || st.in_use.contains(&p) || st.loading == Some(p) {
                                continue;
                            }
                            st.evicting = Some(p);
                        }
                        let done = self.evict(self.order[p]);
                        self.st.lock().unwrap().evicting = None;
                        self.cv.notify_all();
                        done
                    }
                    Evict::Part(u, p) => {
                        {
                            let mut pc = self.parts.lock().unwrap();
                            if pc.in_use.contains(&(u, p)) || pc.entries.contains_key(&(u, p)) {
                                continue;
                            }
                            pc.evicting = Some((u, p));
                        }
                        let done = self.evict_part(u, p);
                        self.parts.lock().unwrap().evicting = None;
                        // (Under the lock `need_parts` waits with.)
                        let _st = self.st.lock().unwrap();
                        self.cv.notify_all();
                        done
                    }
                };
                if !done && n < ATTEMPTS {
                    retry.push((Instant::now(), e, n + 1));
                }
            }
        }
    }

    /// Drops spans from the page cache; true when none of them is still cached (sampled).
    /// With a device reading the mapping ([`Self::device_maps`]): its huge pages go (the files'
    /// mappings take none from here on, and the huge mappings made so far are dropped whole), so
    /// that the evictor never splits one.
    fn device_blocks(&self) {
        for &(a, l) in &self.maps {
            let a0 = a & !(self.page - 1);
            sys::no_huge_pages(a0, (a + l - a0) & !(self.page - 1));
        }
        // (The pages stay cached; their mappings come back on use.)
        self.parts.lock().unwrap().mapped.clear();
        for m in &self.unit_mapped {
            m.store(false, Relaxed);
        }
    }

    /// The run of page-table entries an unmapping must drop whole where a device reads the
    /// mapping ([`Self::device_maps`]): 64 KB with 4 KB pages (arm64's contiguous entries), 2 MB
    /// with larger ones.
    fn block(&self) -> usize {
        if self.page <= 4096 { 64 << 10 } else { 2 << 20 }
    }

    /// `s` as the evictor drops it: where a device reads the mapping, the whole runs of
    /// [`Self::block`] inside it (None if there are none; the pages around them stay cached).
    fn evict_span(&self, s: &Span) -> Option<Span> {
        if !self.device_maps.load(Relaxed) {
            return Some(*s);
        }
        let b = self.block();
        let (a, e) = (s.addr.next_multiple_of(b), (s.addr + s.len) / b * b);
        (e > a).then(|| Span {
            file: s.file,
            addr: a,
            len: e - a,
            off: s.off + (a - s.addr) as u64,
        })
    }

    fn evict_spans(&self, spans: &[Span]) -> bool {
        let t = Instant::now();
        let mut n = 0;
        let mut left = false;
        for s in spans {
            let Some(s) = &self.evict_span(s) else { continue };
            if !sys::evict(&self.files[s.file], *s) {
                continue;
            }
            // A wired page survives `msync`: look at three pages.
            let probe = [s.addr, s.addr + ((s.len / 2) & !(self.page - 1)), s.addr + s.len - self.page];
            if probe
                .iter()
                .any(|&a| sys::resident_bytes(a, self.page, self.page) == Some(self.page as u64))
            {
                left = true;
            } else {
                n += s.len as u64;
            }
        }
        self.c.bytes_evicted.fetch_add(n, Relaxed);
        self.c.evict_ns.fetch_add(t.elapsed().as_nanos() as u64, Relaxed);
        !left
    }

    fn evict_part(&self, u: usize, p: usize) -> bool {
        self.parts.lock().unwrap().mapped.remove(&(u, p));
        self.evict_spans(&self.units[u].parts[p].inner)
    }

    fn evict(&self, u: usize) -> bool {
        self.unit_mapped[u].store(false, Relaxed);
        self.evict_spans(&self.units[u].inner)
    }

    /// With a device reading the mapping ([`Self::device_maps`]): puts unit `u`'s pages in this
    /// process's page tables, once until it is dropped.
    fn map_unit(&self, u: usize) {
        if self.device_maps.load(Relaxed) && !self.unit_mapped[u].swap(true, Relaxed) {
            for sp in &self.units[u].spans {
                populate(sp.addr, sp.len, self.page);
            }
        }
    }

    /// Brings unit `u` into the page cache (and this process's page tables) with `io_threads`
    /// readers, counting what was already cached and throttling (if `throttle`) what was not.
    fn load(&self, u: &Unit, throttle: bool) {
        self.load_spans(&u.spans, throttle, false);
    }

    /// `load` for any spans; returns the bytes that were not cached. Read-ahead (`demand`
    /// false) yields to on-demand loads between chunks.
    fn load_spans(&self, spans: &[Span], throttle: bool, demand: bool) -> u64 {
        let chunk = self.opts.chunk_bytes.max(self.page).next_multiple_of(self.page);
        let mut chunks = Vec::new();
        for s in spans {
            let mut o = 0;
            while o < s.len {
                chunks.push(Span {
                    addr: s.addr + o,
                    off: s.off + o as u64,
                    len: chunk.min(s.len - o),
                    file: s.file,
                });
                o += chunk;
            }
        }
        let page = self.page;
        let probe = |c: &Span| sys::resident_bytes(c.addr + ((c.len / 2) & !(page - 1)), page, page) == Some(page as u64);
        // A single page probe fully describes an n-gram row that fits on
        // one page. Keep only the misses, even on a partly warm prompt.
        let single_pages = demand && chunks.iter().all(|c| c.len <= page);
        if single_pages {
            let mut cached = 0;
            chunks.retain(|c| {
                let hit = probe(c);
                if hit {
                    cached += c.len as u64;
                }
                !hit
            });
            self.c.bytes_cached.fetch_add(cached, Relaxed);
            if chunks.is_empty() {
                return 0;
            }
        } else if demand && chunks.iter().all(probe) {
            // The middle page of a larger chunk is a sample. Any holes
            // in a partly cached chunk fault in as the pass uses it.
            self.c.bytes_cached.fetch_add(chunks.iter().map(|c| c.len as u64).sum(), Relaxed);
            return 0;
        }
        // A full mincore costs ~15 ms per GB on Darwin. Check three
        // pages first for large chunks. The last page may be partial.
        let cached_bytes = |c: &Span| {
            if single_pages {
                return 0;
            }
            if c.len > 3 * page
                && [c.addr, c.addr + ((c.len / 2) & !(page - 1)), c.addr + ((c.len - 1) & !(page - 1))]
                    .iter()
                    .all(|&a| sys::resident_bytes(a, page, page) == Some(page as u64))
            {
                return c.len as u64;
            }
            sys::resident_bytes(c.addr, c.len, page).unwrap_or(0).min(c.len as u64)
        };
        let next = std::sync::atomic::AtomicUsize::new(0);
        let missed = AtomicU64::new(0);
        let notouch = std::env::var_os("OXINFER_STREAM_NOTOUCH").is_some() || (!demand && throttle && self.device_reads.load(Relaxed));
        let work = || {
            crate::pool::raise_qos();
            let mut scratch = Vec::new();
            while let Some(&c) = chunks.get(next.fetch_add(1, Relaxed)) {
                while !demand && self.demand.load(Relaxed) > 0 {
                    std::thread::sleep(Duration::from_micros(100));
                }
                let have = cached_bytes(&c);
                let miss = c.len as u64 - have;
                self.c.bytes_cached.fetch_add(have, Relaxed);
                self.c.bytes_read.fetch_add(miss, Relaxed);
                missed.fetch_add(miss, Relaxed);
                if miss == 0 {
                    // Cached pages map at minor-fault cost wherever they are first used; where a
                    // device reads them, here (`Self::device_maps`; the others are touched).
                    if !demand && self.device_maps.load(Relaxed) {
                        populate(c.addr, c.len, self.page);
                    }
                    continue;
                }
                match self.opts.io {
                    IoMethod::Advise => sys::advise(&self.files[c.file], c),
                    IoMethod::Pread => sys::pread(&self.files[c.file], c, &mut scratch),
                    IoMethod::Touch => {}
                }
                if !notouch {
                    touch(c.addr, c.len, self.page);
                }
                let rate = f64::from_bits(self.rate.load(Relaxed));
                if throttle && rate > 0.0 {
                    let wait = self.throttle.lock().unwrap().charge(miss, rate);
                    if !wait.is_zero() {
                        std::thread::sleep(wait);
                        self.c.throttle_ns.fetch_add(wait.as_nanos() as u64, Relaxed);
                    }
                }
            }
        };
        let rate = f64::from_bits(self.rate.load(Relaxed));
        if demand && matches!(self.opts.io, IoMethod::Advise) && !(throttle && rate > 0.0) {
            // On demand, without emulated storage: every missing chunk's read is requested first
            // (asynchronous advisory reads), then the chunks are touched, so that many small
            // spans (the engram rows of a prefill chunk: ~50k pages spread over 110 GB) are read
            // with that many requests in flight instead of one per reader thread.
            let mut missing = Vec::new();
            let mut total = 0u64;
            for c in &chunks {
                let have = cached_bytes(c);
                self.c.bytes_cached.fetch_add(have, Relaxed);
                let miss = c.len as u64 - have;
                if miss > 0 {
                    total += miss;
                    sys::advise(&self.files[c.file], *c);
                    missing.push(*c);
                }
            }
            self.c.bytes_read.fetch_add(total, Relaxed);
            if !notouch {
                let next = std::sync::atomic::AtomicUsize::new(0);
                let touch_all = || {
                    crate::pool::raise_qos();
                    while let Some(c) = missing.get(next.fetch_add(1, Relaxed)) {
                        touch(c.addr, c.len, page);
                    }
                };
                let n = self.opts.io_threads.max(missing.len() / 256).clamp(1, 8).min(missing.len().max(1));
                std::thread::scope(|sc| {
                    for _ in 1..n {
                        sc.spawn(touch_all);
                    }
                    touch_all();
                });
            }
            return total;
        }
        // On demand the pass waits: as many readers as there are chunks to read, up to
        // `demand_threads` (a chunk the probe found is skipped by whoever takes it).
        let n = if demand {
            let missing = if single_pages {
                chunks.len()
            } else {
                chunks.iter().filter(|c| !probe(c)).count()
            };
            self.opts.io_threads.max(self.opts.demand_threads).clamp(1, missing.max(1))
        } else {
            self.opts.io_threads.clamp(1, chunks.len().max(1))
        };
        if n == 1 {
            work();
        } else {
            std::thread::scope(|sc| {
                for _ in 1..n {
                    sc.spawn(work);
                }
                work();
            });
        }
        missed.load(Relaxed)
    }

    fn io_loop(&self) {
        // As urgent as the compute threads, which wait for it.
        crate::pool::raise_qos();
        // Runs even with every unit resident: predicted parts still come through here.
        let n = self.order.len();
        loop {
            let job = {
                let mut st = self.st.lock().unwrap();
                loop {
                    if st.stop {
                        return;
                    }
                    // The window: the current unit and those after it, up to `prefetch_bytes`.
                    let mut want = Vec::new();
                    let mut acc = 0u64;
                    let count = st.read_ahead();
                    for k in 0..count {
                        let p = (st.cur + k) % count;
                        let b = self.units[self.order[p]].bytes;
                        if k > 1 && acc + b > self.opts.prefetch_bytes {
                            break;
                        }
                        acc += b;
                        want.push(p);
                    }
                    if self.managed && self.opts.evict {
                        // Units read ahead but skipped (the pass took another path) leave the cache.
                        for p in 0..n {
                            if st.loaded[p] && !st.in_use.contains(&p) && !want.contains(&p) {
                                st.loaded[p] = false;
                                self.evict(self.order[p]);
                            }
                        }
                    }
                    // Predicted parts first: the pass will wait for them soonest.
                    {
                        let mut pc = self.parts.lock().unwrap();
                        if let Some(k) = pc.pending.pop_front() {
                            pc.loading = Some(k);
                            break Job::Part(k);
                        }
                    }
                    if let Some(&p) = want
                        .iter()
                        .find(|&&p| !st.loaded[p] && !st.in_use.contains(&p) && st.evicting != Some(p))
                    {
                        st.loading = Some(p);
                        break Job::Unit(p);
                    }
                    st = self.cv.wait(st).unwrap();
                }
            };
            let t = Instant::now();
            match job {
                Job::Part((u, p)) => {
                    self.load_spans(&self.units[u].parts[p].spans, true, true);
                    self.c.parts_prefetched.fetch_add(1, Relaxed);
                    self.c.io_ns.fetch_add(t.elapsed().as_nanos() as u64, Relaxed);
                    let _st = self.st.lock().unwrap();
                    let mut pc = self.parts.lock().unwrap();
                    pc.loading = None;
                    pc.ready.push((u, p));
                    self.cv.notify_all();
                    continue;
                }
                Job::Unit(_) => {}
            }
            let Job::Unit(job) = job else { unreachable!() };
            let dm = self.device_maps.load(Relaxed);
            self.load(&self.units[self.order[job]], true);
            // (Read or mapped page by page: in the page tables now, `load_spans`.)
            if dm && std::env::var_os("OXINFER_STREAM_NOTOUCH").is_none() {
                self.unit_mapped[self.order[job]].store(true, Relaxed);
            } else {
                self.map_unit(self.order[job]);
            }
            self.c.io_ns.fetch_add(t.elapsed().as_nanos() as u64, Relaxed);
            let mut st = self.st.lock().unwrap();
            st.loaded[job] = true;
            st.loading = None;
            self.cv.notify_all();
        }
    }
}

/// Emulated storage: each fetched byte occupies the device for `1 / rate` seconds.
struct Throttle {
    t0: Instant,
    /// When the emulated device becomes free, in seconds since `t0`.
    free_at: f64,
}

impl Throttle {
    fn new() -> Self {
        Self {
            t0: Instant::now(),
            free_at: 0.0,
        }
    }
    /// Accounts `bytes` fetched just now at `rate` bytes/s; returns how long to wait until the
    /// emulated device would have delivered them.
    fn charge(&mut self, bytes: u64, rate: f64) -> Duration {
        let now = self.t0.elapsed().as_secs_f64();
        self.free_at = self.free_at.max(now) + bytes as f64 / rate;
        Duration::from_secs_f64((self.free_at - now).max(0.0))
    }
}

/// Reads one byte per page so the pages are mapped into this process.
/// Puts the pages of `[addr, addr + len)` (inside a live read-only mapping) in this process's
/// page tables, reading those not cached: `MADV_POPULATE_READ` on Linux, else a touch of each.
fn populate(addr: usize, len: usize, page: usize) {
    let a = addr & !(page - 1);
    if !sys::populate(a, (addr + len).next_multiple_of(page) - a) {
        touch(addr, len, page);
    }
}

fn touch(addr: usize, len: usize, page: usize) {
    let mut s = 0u8;
    let mut a = addr;
    while a < addr + len {
        // SAFETY: the span lies inside a live read-only mapping (see `Streamer`).
        s = s.wrapping_add(unsafe { std::ptr::read_volatile(a as *const u8) });
        a += page;
    }
    std::hint::black_box(s);
}

/// Reads ranges of mapped weights into memory on background threads, in address order: what one
/// side of a model split across two machines ([`crate::split`]) does behind its load, so that
/// its layers and routed experts are in the page cache before the passes ask for them one fault
/// at a time. Dropping it stops the threads and waits for them.
pub(crate) struct Warm {
    stop: Arc<std::sync::atomic::AtomicBool>,
    left: Arc<AtomicU64>,
    threads: Vec<std::thread::JoinHandle<()>>,
}

impl Warm {
    /// Starts reading `ranges` (address, bytes) with `threads` threads; `done` is called once,
    /// when all of them were read, with their bytes and how many of those are in memory then
    /// (None where the system does not say; fewer than were read when the machine is short of
    /// memory). The ranges must stay mapped for as long as the value lives.
    pub(crate) fn start(mut ranges: Vec<(usize, usize)>, threads: usize, done: impl FnOnce(u64, Option<u64>) + Send + 'static) -> Warm {
        const STEP: usize = 8 << 20;
        ranges.sort_unstable();
        let mut chunks = Vec::new();
        for (addr, len) in ranges {
            let mut o = 0;
            while o < len {
                let n = (len - o).min(STEP);
                chunks.push((addr + o, n));
                o += n;
            }
        }
        let total: u64 = chunks.iter().map(|c| c.1 as u64).sum();
        let threads = threads.clamp(1, chunks.len().max(1));
        let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let left = Arc::new(AtomicU64::new(threads as u64));
        let (chunks, next) = (Arc::new(chunks), Arc::new(AtomicU64::new(0)));
        let done = Arc::new(Mutex::new(Some(done)));
        let page = sys::page_size();
        let handles = (0..threads)
            .filter_map(|_| {
                let (stop, chunks, next, done) = (stop.clone(), chunks.clone(), next.clone(), done.clone());
                let (left, unstarted) = (left.clone(), left.clone());
                let run = move || {
                    while !stop.load(Relaxed) {
                        let Some(&(addr, len)) = chunks.get(next.fetch_add(1, Relaxed) as usize) else {
                            break;
                        };
                        let first = addr & !(page - 1);
                        sys::willneed(first, addr + len - first);
                        touch(first, addr + len - first, page);
                    }
                    if left.fetch_sub(1, Relaxed) == 1
                        && !stop.load(Relaxed)
                        && let Some(f) = done.lock().unwrap_or_else(|e| e.into_inner()).take()
                    {
                        let resident = chunks
                            .iter()
                            .map(|&(addr, len)| {
                                let first = addr & !(page - 1);
                                sys::resident_bytes(first, addr + len - first, page).map(|b| b.min(len as u64))
                            })
                            .sum::<Option<u64>>();
                        f(total, resident);
                    }
                };
                match std::thread::Builder::new().name("oxinfer-warm".into()).spawn(run) {
                    Ok(h) => Some(h),
                    Err(_) => {
                        unstarted.fetch_sub(1, Relaxed);
                        None
                    }
                }
            })
            .collect();
        Warm {
            stop,
            left,
            threads: handles,
        }
    }

    /// Whether everything was read (or the threads were stopped).
    pub(crate) fn done(&self) -> bool {
        self.left.load(Relaxed) == 0
    }
}

impl Drop for Warm {
    fn drop(&mut self) {
        self.stop.store(true, Relaxed);
        for t in self.threads.drain(..) {
            let _ = t.join();
        }
    }
}

/// Ask Darwin for the pages of a matrix before repacking it. Workers
/// processing separate 256 KiB blocks can otherwise turn a sequential
/// read into many small reads. Copies, unmapped shards and failed hints
/// keep the ordinary page-fault path.
#[cfg(target_os = "macos")]
pub(crate) fn advise_repack(files: &ModelFiles, ranges: &[(usize, usize)]) {
    let Some(files) = files.mappings() else { return };
    let maps: Vec<_> = files.iter().map(|m| (m.bytes.as_ptr() as usize, m.bytes.len())).collect();
    let page = sys::page_size();
    for s in row_spans(&maps, ranges, page) {
        // A one-page probe, as for streamed n-grams. Counting every
        // page adds a full mincore walk to a warm load.
        let middle = s.addr + ((s.len / 2) & !(page - 1));
        if s.len >= 1 << 20 && sys::resident_bytes(middle, page, page) == Some(0) {
            sys::advise(files[s.file].file, s);
        }
    }
}

/// Preload a whole mapped file on Darwin. A read-ahead hint can
/// complete only in part. Fault those pages before the caller makes
/// a final residency check across all its files.
#[cfg(all(feature = "gpu", target_os = "macos", target_arch = "aarch64"))]
pub(crate) fn preload_mapping(file: &std::fs::File, map: &memmap2::Mmap) {
    let s = Span {
        file: 0,
        addr: map.as_ptr() as usize,
        len: map.len(),
        off: 0,
    };
    sys::advise(file, s);
    if !mapped_in_memory(map) {
        populate(s.addr, s.len, sys::page_size());
    }
}

/// Whether a whole file mapping is in the page cache. A failed query
/// keeps the demand reader. Checking residency does not read file data.
#[cfg(all(feature = "gpu", target_os = "macos", target_arch = "aarch64"))]
pub(crate) fn mapped_in_memory(map: &memmap2::Mmap) -> bool {
    let page = sys::page_size();
    let addr = map.as_ptr() as usize;
    addr.is_multiple_of(page) && sys::resident_bytes(addr, map.len(), page).is_some_and(|n| n >= map.len() as u64)
}

#[cfg(any(target_os = "macos", target_os = "ios", target_os = "linux", target_os = "android"))]
mod sys {
    use super::Span;
    use std::ffi::c_void;
    use std::os::fd::AsRawFd;

    unsafe extern "C" {
        fn getpagesize() -> i32;
        fn mincore(addr: *mut c_void, len: usize, vec: *mut u8) -> i32;
        #[cfg(any(target_os = "macos", target_os = "ios"))]
        fn msync(addr: *mut c_void, len: usize, flags: i32) -> i32;
        fn madvise(addr: *mut c_void, len: usize, advice: i32) -> i32;
        fn mlock(addr: *const c_void, len: usize) -> i32;
        fn mmap(addr: *mut c_void, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut c_void;
        fn mprotect(addr: *mut c_void, len: usize, prot: i32) -> i32;
        #[cfg(any(target_os = "macos", target_os = "ios"))]
        fn munmap(addr: *mut c_void, len: usize) -> i32;
        #[cfg(any(target_os = "macos", target_os = "ios"))]
        fn fcntl(fd: i32, cmd: i32, ...) -> i32;
        #[cfg(any(target_os = "linux", target_os = "android"))]
        fn posix_fadvise(fd: i32, off: i64, len: i64, advice: i32) -> i32;
    }
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    const MS_INVALIDATE: i32 = 2;
    const MADV_WILLNEED: i32 = 3;
    #[cfg(any(target_os = "linux", target_os = "android"))]
    const MADV_DONTNEED: i32 = 4;
    const PROT_READ: i32 = 1;
    const PROT_WRITE: i32 = 2;
    const MAP_PRIVATE: i32 = 2;
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    const MAP_SHARED: i32 = 1;
    const MAP_FIXED: i32 = 0x10;
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    const MAP_ANON: i32 = 0x1000;
    #[cfg(any(target_os = "linux", target_os = "android"))]
    const MAP_ANON: i32 = 0x20;
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    const F_RDADVISE: i32 = 44;

    pub fn page_size() -> usize {
        (unsafe { getpagesize() }).max(4096) as usize
    }

    /// Bytes of `[addr, addr + len)` (page-aligned) in memory.
    pub fn resident_bytes(addr: usize, len: usize, page: usize) -> Option<u64> {
        if len <= page {
            let mut v = 0u8;
            return (unsafe { mincore(addr as *mut c_void, len, &mut v) } == 0).then_some(if v & 1 != 0 { page as u64 } else { 0 });
        }
        let mut v = vec![0u8; len.div_ceil(page)];
        if unsafe { mincore(addr as *mut c_void, len, v.as_mut_ptr()) } != 0 {
            return None;
        }
        Some(v.iter().filter(|&&b| b & 1 != 0).count() as u64 * page as u64)
    }

    /// Drops clean pages from the page cache. On Darwin `msync(MS_INVALIDATE)` does (and
    /// `madvise` does not); on Linux the mapping is zapped and the file range advised away.
    pub fn evict(_f: &std::fs::File, s: Span) -> bool {
        let p = s.addr as *mut c_void;
        #[cfg(any(target_os = "linux", target_os = "android"))]
        unsafe {
            madvise(p, s.len, MADV_DONTNEED);
            posix_fadvise(_f.as_raw_fd(), s.off as i64, s.len as i64, 4) == 0
        }
        #[cfg(any(target_os = "macos", target_os = "ios"))]
        unsafe {
            msync(p, s.len, MS_INVALIDATE) == 0
        }
    }

    /// Asks the kernel to read a range ahead (synchronous on Darwin for `F_RDADVISE`).
    pub fn advise(_f: &std::fs::File, s: Span) {
        #[cfg(any(target_os = "macos", target_os = "ios"))]
        {
            #[repr(C)]
            struct Radvisory {
                off: i64,
                count: i32,
            }
            let mut o = 0;
            while o < s.len {
                let n = (s.len - o).min(1 << 30);
                let ra = Radvisory {
                    off: (s.off + o as u64) as i64,
                    count: n as i32,
                };
                if unsafe { fcntl(_f.as_raw_fd(), F_RDADVISE, &ra as *const Radvisory) } != 0 {
                    unsafe { madvise((s.addr + o) as *mut c_void, n, MADV_WILLNEED) };
                }
                o += n;
            }
        }
        #[cfg(any(target_os = "linux", target_os = "android"))]
        unsafe {
            madvise(s.addr as *mut c_void, s.len, MADV_WILLNEED);
        }
    }

    /// No transparent huge pages for the mapped range `[addr, addr + len)` (page-aligned), and
    /// the huge mappings in it dropped (Linux: `MADV_NOHUGEPAGE`, then `MADV_DONTNEED` of the
    /// whole range, which keeps the pages cached).
    pub fn no_huge_pages(_addr: usize, _len: usize) {
        #[cfg(any(target_os = "linux", target_os = "android"))]
        unsafe {
            const MADV_NOHUGEPAGE: i32 = 15;
            madvise(_addr as *mut c_void, _len, MADV_NOHUGEPAGE);
            madvise(_addr as *mut c_void, _len, MADV_DONTNEED);
        }
    }

    /// Asks the kernel to read the mapped range `[addr, addr + len)` (page-aligned) ahead.
    pub fn willneed(addr: usize, len: usize) {
        unsafe { madvise(addr as *mut c_void, len, MADV_WILLNEED) };
    }

    /// Maps the pages of `[addr, addr + len)` (page-aligned) into this process's page tables
    /// (`MADV_POPULATE_READ`, Linux 5.14 on); false where that is not done.
    pub fn populate(_addr: usize, _len: usize) -> bool {
        #[cfg(any(target_os = "linux", target_os = "android"))]
        {
            const MADV_POPULATE_READ: i32 = 22;
            unsafe { madvise(_addr as *mut c_void, _len, MADV_POPULATE_READ) == 0 }
        }
        #[cfg(not(any(target_os = "linux", target_os = "android")))]
        {
            false
        }
    }

    pub fn pread(f: &std::fs::File, s: Span, scratch: &mut Vec<u8>) {
        use std::os::unix::fs::FileExt;
        scratch.resize(s.len, 0);
        let _ = f.read_exact_at(&mut scratch[..s.len], s.off);
    }

    pub fn lock(s: Span) -> bool {
        unsafe { mlock(s.addr as *const c_void, s.len) == 0 }
    }

    /// Replaces the mapped pages `s` with anonymous memory holding the same bytes.
    pub fn copy_in(f: &std::fs::File, s: Span) -> bool {
        use std::os::unix::fs::FileExt;
        let p = s.addr as *mut c_void;
        unsafe {
            let m = mmap(p, s.len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_FIXED | MAP_ANON, -1, 0);
            if m != p {
                return false;
            }
            let buf = std::slice::from_raw_parts_mut(s.addr as *mut u8, s.len);
            let ok = f.read_exact_at(buf, s.off).is_ok();
            mprotect(p, s.len, PROT_READ);
            // The read cached the file pages too; the copy replaces them.
            #[cfg(any(target_os = "macos", target_os = "ios"))]
            {
                let t = mmap(std::ptr::null_mut(), s.len, PROT_READ, MAP_SHARED, f.as_raw_fd(), s.off as i64);
                if t as isize != -1 {
                    msync(t, s.len, MS_INVALIDATE);
                    munmap(t, s.len);
                }
            }
            #[cfg(any(target_os = "linux", target_os = "android"))]
            posix_fadvise(f.as_raw_fd(), s.off as i64, s.len as i64, 4);
            ok
        }
    }
}

#[cfg(not(any(target_os = "macos", target_os = "ios", target_os = "linux", target_os = "android")))]
mod sys {
    use super::Span;

    pub fn page_size() -> usize {
        4096
    }
    pub fn resident_bytes(_addr: usize, _len: usize, _page: usize) -> Option<u64> {
        None
    }
    pub fn evict(_f: &std::fs::File, _s: Span) -> bool {
        false
    }
    pub fn advise(_f: &std::fs::File, _s: Span) {}
    pub fn willneed(_addr: usize, _len: usize) {}
    pub fn no_huge_pages(_addr: usize, _len: usize) {}
    pub fn populate(_addr: usize, _len: usize) -> bool {
        false
    }
    pub fn pread(_f: &std::fs::File, _s: Span, _scratch: &mut Vec<u8>) {}
    pub fn lock(_s: Span) -> bool {
        false
    }
    pub fn copy_in(_f: &std::fs::File, _s: Span) -> bool {
        false
    }
}

/// Whether the device's prefill plans take a streamed model's prompt, entering its streamed
/// units layer by layer (each read once for a chunk's tokens) and a routed layer's experts as
/// the union of the chunk's routing: CUDA where the device reads the host's pages in place
/// (`cuda::stream_units`, a DGX Spark's GB10). Elsewhere a streamed model's prompt is the
/// host's pass (with the device's products where there is one), and so it is with
/// `OXINFER_STREAM_DEVICE_PROMPT=0`.
pub(crate) fn device_prompts() -> bool {
    #[cfg(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32"))))]
    {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        crate::cuda::stream_units() && *ON.get_or_init(|| std::env::var("OXINFER_STREAM_DEVICE_PROMPT").map_or(true, |v| v != "0"))
    }
    #[cfg(not(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32")))))]
    {
        false
    }
}

/// Streams a Qwen model and optionally its MTP layer, whose weights borrow `files` (all
/// memory-mapped; the main checkpoint and any MTP sidecar). Units run in the order of a
/// speculative round: the MTP layer (and trimmed draft head), the layers, the LM head.
/// `draft_tokens` (the most drafts per round) sets the residency priority of the draft units.
/// Detach (`set_stream(None)`) or drop the models before dropping `files`.
pub fn attach_qwen(
    model: &mut crate::qwen::QwenModel<'_>,
    mtp: Option<&mut crate::qwen_mtp::QwenMtp<'_>>,
    files: &[&ModelFiles],
    draft_tokens: usize,
    opts: StreamOptions,
) -> Result<Arc<Streamer>> {
    if model.loop_adapter().is_some() {
        anyhow::bail!("a loop adapter is not supported with weight streaming (its layers run more than once a pass)");
    }
    let mut units = Vec::new();
    let shared_head = mtp.as_ref().is_some_and(|m| m.draft_head().is_none());
    if let Some(m) = &mtp {
        units.extend(m.stream_units(draft_tokens));
    }
    let base = units.len();
    let mut mu = model.stream_units();
    if shared_head {
        // Drafts read the LM head too.
        mu.last_mut().unwrap().uses += draft_tokens as f64;
    }
    units.extend(mu);
    let s = Streamer::new(files, units, opts)?;
    let streamed: Vec<bool> = s.plan().units.iter().map(|u| !u.2).collect();
    if let Some(m) = mtp {
        m.mark_streamed(&streamed[..base]);
        m.set_stream(Some(StreamHook::new(s.clone(), 0)));
    }
    model.mark_streamed(&streamed[base..]);
    model.set_stream(Some(StreamHook::new(s.clone(), base)));
    Ok(s)
}

/// Streams a Gemma 4 / Gemma 3 model whose weights borrow `files` (memory-mapped): the PLE
/// projection (E2B / E4B), the layers (MoE experts read on demand), the LM head.
/// Detach (`set_stream(None)`) or drop the model before dropping `files`.
pub fn attach_gemma(model: &mut crate::model::Model<'_>, files: &ModelFiles, opts: StreamOptions) -> Result<Arc<Streamer>> {
    let front = model.can_copy_stream() && crate::gpu::stream_decode_enabled();
    let s = Streamer::with_residency(&[files], model.stream_units(), opts, front)?;
    let streamed: Vec<bool> = s.plan().units.iter().map(|u| !u.2).collect();
    model.mark_streamed(&streamed);
    model.set_stream(Some(StreamHook::new(s.clone(), 0)));
    Ok(s)
}

/// Streams a Mistral Large 4 model whose weights borrow `files` (memory-mapped): the layers
/// (routed experts read on demand), the LM head. Detach (`set_stream(None)`) or drop the model
/// before dropping `files`.
pub fn attach_mistral4(model: &mut crate::mistral4::Mistral4Model<'_>, files: &ModelFiles, opts: StreamOptions) -> Result<Arc<Streamer>> {
    let s = Streamer::new(&[files], model.stream_units(), opts)?;
    let streamed: Vec<bool> = s.plan().units.iter().map(|u| !u.2).collect();
    model.mark_streamed(&streamed);
    model.set_stream(Some(StreamHook::new(s.clone(), 0)));
    Ok(s)
}

/// Streams a DeepSeek V4 model whose weights borrow `files` (memory-mapped): the layers (routed
/// experts read on demand), the LM head. Detach (`set_stream(None)`) or drop the model before
/// dropping `files`.
pub fn attach_deepseek4(
    model: &mut crate::deepseek4::DeepSeek4Model<'_>,
    files: &ModelFiles,
    opts: StreamOptions,
) -> Result<Arc<Streamer>> {
    let s = Streamer::new(&[files], model.stream_units(), opts)?;
    let streamed: Vec<bool> = s.plan().units.iter().map(|u| !u.2).collect();
    model.mark_streamed(&streamed);
    model.set_stream(Some(StreamHook::new(s.clone(), 0)));
    Ok(s)
}

/// Streams a Kimi K3 model whose weights borrow `files` (memory-mapped): the layers (routed
/// experts read on demand), the LM head. Detach (`set_stream(None)`) or drop the model before
/// dropping `files`.
pub fn attach_kimi(model: &mut crate::kimi::KimiModel<'_>, files: &ModelFiles, opts: StreamOptions) -> Result<Arc<Streamer>> {
    let s = Streamer::new(&[files], model.stream_units(), opts)?;
    let streamed: Vec<bool> = s.plan().units.iter().map(|u| !u.2).collect();
    model.mark_streamed(&streamed);
    model.set_stream(Some(StreamHook::new(s.clone(), 0)));
    Ok(s)
}

/// Streams a Mistral 5 model whose weights borrow `files` (memory-mapped): the blocks (routed
/// experts read on demand), the LM head. Detach (`set_stream(None)`) or drop the model before
/// dropping `files`.
pub fn attach_mistral5(model: &mut crate::mistral5::Mistral5Model<'_>, files: &ModelFiles, opts: StreamOptions) -> Result<Arc<Streamer>> {
    let s = Streamer::new(&[files], model.stream_units(), opts)?;
    let streamed: Vec<bool> = s.plan().units.iter().map(|u| !u.2).collect();
    model.mark_streamed(&streamed);
    model.set_stream(Some(StreamHook::new(s.clone(), 0)));
    Ok(s)
}

/// Streams a Ripple model whose weights borrow `files` (memory-mapped): the layers, the LM head.
/// Detach (`set_stream(None)`) or drop the model before dropping `files`.
pub fn attach_ripple(model: &mut crate::ripple::RippleModel<'_>, files: &ModelFiles, opts: StreamOptions) -> Result<Arc<Streamer>> {
    let s = Streamer::new(&[files], model.stream_units(), opts)?;
    let streamed: Vec<bool> = s.plan().units.iter().map(|u| !u.2).collect();
    model.mark_streamed(&streamed);
    model.set_stream(Some(StreamHook::new(s.clone(), 0)));
    Ok(s)
}

/// Streams a Raon-1 model whose weights borrow `files` (memory-mapped): the per-layer embedding
/// projection, the layers, the LM head. Detach (`set_stream(None)`) or drop the model before
/// dropping `files`.
pub fn attach_raon(model: &mut crate::raon::RaonModel<'_>, files: &ModelFiles, opts: StreamOptions) -> Result<Arc<Streamer>> {
    let s = Streamer::new(&[files], model.stream_units(), opts)?;
    let streamed: Vec<bool> = s.plan().units.iter().map(|u| !u.2).collect();
    model.mark_streamed(&streamed);
    model.set_stream(Some(StreamHook::new(s.clone(), 0)));
    Ok(s)
}

/// Streams a GLM-5.3 / GLM-5.3-Flash model whose weights borrow `files` (memory-mapped): the
/// layers (routed experts read on demand), the LM head. Detach (`set_stream(None)`) or drop the
/// model before dropping `files`.
pub fn attach_glm5(model: &mut crate::glm5::Glm5Model<'_>, files: &ModelFiles, opts: StreamOptions) -> Result<Arc<Streamer>> {
    let s = Streamer::new(&[files], model.stream_units(), opts)?;
    let streamed: Vec<bool> = s.plan().units.iter().map(|u| !u.2).collect();
    model.mark_streamed(&streamed);
    model.set_stream(Some(StreamHook::new(s.clone(), 0)));
    Ok(s)
}

/// Streams an Inkling-2 model whose weights borrow `files` (memory-mapped): the layers (routed
/// experts read on demand), the LM head. Detach (`set_stream(None)`) or drop the model before
/// dropping `files`.
pub fn attach_inkling(model: &mut crate::inkling::Inkling2Model<'_>, files: &ModelFiles, opts: StreamOptions) -> Result<Arc<Streamer>> {
    let s = Streamer::new(&[files], model.stream_units(), opts)?;
    let streamed: Vec<bool> = s.plan().units.iter().map(|u| !u.2).collect();
    model.mark_streamed(&streamed);
    model.set_stream(Some(StreamHook::new(s.clone(), 0)));
    Ok(s)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn row_requests_cover_each_mapped_page_once() {
        const P: usize = 4096;
        let maps = [(9 * P, P + 5), (P, 8 * P)];
        let ranges = [
            (10 * P, 7),
            (3 * P - 3, 4),
            (P + 1, P),
            (P + 8, 9),
            (2 * P + 1, 1),
            (8 * P + 1, 2 * P),
            (9 * P, 2),
            (7 * P, 0),
            (12 * P, 1),
        ];
        let plan = |r: &[_]| {
            row_spans(&maps, r, P)
                .iter()
                .map(|s| (s.file, s.addr, s.len, s.off))
                .collect::<Vec<_>>()
        };
        let expected = [
            (1, P, 3 * P, 0),
            (1, 8 * P, P, 7 * P as u64),
            (0, 9 * P, P, 0),
            (0, 10 * P, 5, P as u64),
        ];
        assert_eq!(plan(&ranges), expected);
        let mut rev = ranges;
        rev.reverse();
        assert_eq!(plan(&rev), expected);
        assert_eq!(plan(&ranges.repeat(1024)), expected);
    }

    #[test]
    fn streamed_forks_keep_reader_until_last_session_drops() {
        use crate::engine::{Engine, EngineOptions, Flow};

        let dir = crate::testdir::path("stream-fork");
        crate::qwen::tiny::write_dense(&dir, false).unwrap();
        let mut opts = EngineOptions::default();
        opts.set("device", "cpu").unwrap();
        opts.stream = Some(StreamOptions {
            resident_bytes: Some(0),
            prefetch_bytes: 4096,
            ..Default::default()
        });
        let mut original = Engine::load(dir.to_str().unwrap(), &opts).unwrap();
        original.config_mut().max_tokens = 2;
        let stream = original.streamer().unwrap().clone();
        assert!(stream.plan().units.iter().any(|(_, _, resident)| !resident));
        let mut fork = original.fork().unwrap();
        assert!(Arc::ptr_eq(&stream, fork.streamer().unwrap()));
        drop(fork.fork().unwrap());
        assert!(!stream.inner.st.lock().unwrap().stop);
        let expected = original.complete("abc", &mut |_| Flow::Continue).unwrap();
        drop(original);
        assert!(!stream.inner.st.lock().unwrap().stop);
        let reply = fork.complete("abc", &mut |_| Flow::Continue).unwrap();
        assert_eq!(reply.tokens, expected.tokens);
        drop(fork);
        assert!(stream.inner.st.lock().unwrap().stop);
        assert!(stream.thread.lock().unwrap().is_none());
        assert!(stream.evictor.lock().unwrap().is_none());
        std::fs::remove_dir_all(&dir).ok();
    }

    fn spec(uses: f64) -> UnitSpec {
        UnitSpec {
            uses,
            ..Default::default()
        }
    }
    fn unit(bytes: u64) -> Unit {
        Unit {
            spans: Vec::new(),
            inner: Vec::new(),
            bytes,
            resident: false,
            parts: Vec::new(),
        }
    }

    /// Streams the tensors of a small mapped file as units, with a resident set, eviction and a
    /// throttle, in each resident mode: the data reads back intact and the counters add up.
    #[test]
    fn streams_units_of_a_mapped_file() {
        const N: usize = 4;
        const SZ: usize = 1 << 20;
        let dir = crate::testdir::path("stream-test");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("model.safetensors");
        let mut head = String::from("{");
        for i in 0..N {
            head += &format!(
                "\"t{i}\":{{\"dtype\":\"U8\",\"shape\":[{SZ}],\"data_offsets\":[{},{}]}},",
                i * SZ,
                (i + 1) * SZ
            );
        }
        head.pop();
        head.push('}');
        while !head.len().is_multiple_of(8) {
            head.push(' ');
        }
        let mut bytes = (head.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(head.as_bytes());
        bytes.extend((0..N * SZ).map(|i| (i * 7 + i / SZ) as u8));
        std::fs::write(&path, &bytes).unwrap();
        let want: Vec<u64> = (0..N).map(|t| (0..SZ).map(|i| ((t * SZ + i) * 7 + t) as u8 as u64).sum()).collect();

        {
            let files = ModelFiles::open(&dir, false).unwrap();
            let buf = vec![0u8; 65536];
            let b = buf.as_ptr() as usize;
            let unit = UnitSpec {
                name: "scales".to_string(),
                // The first two ranges overlap. Only the last is separate.
                ranges: vec![(b, 8), (b + 4, 8), (b + 32768, 4)],
                uses: 1.0,
                parts: Vec::new(),
            };
            let s = Streamer::new(&[&files], vec![unit], Default::default()).unwrap();
            assert_eq!(s.plan().unmapped_bytes, 16);

            // The file ends partway through its last page. Charge that
            // partial page and one other, once each, cold or cached.
            let hook = StreamHook::new(s.clone(), 0);
            let (a, n) = s.inner.maps[0];
            let page = s.inner.page;
            let rows = [(a + n - 1, 1), (a + page + 3, 7), (a + page + 5, 2)];
            for _ in 0..2 {
                let before = s.stats();
                hook.need_ranges(&rows);
                let after = s.stats();
                let fetched = after.bytes_read - before.bytes_read;
                let hit = after.bytes_cached - before.bytes_cached;
                assert_eq!(hit + fetched, (page + n % page) as u64);
            }
        }

        for mode in [ResidentMode::Cache, ResidentMode::Lock, ResidentMode::Copy] {
            let files = ModelFiles::open(&dir, false).unwrap();
            let units: Vec<UnitSpec> = (0..N)
                .map(|i| {
                    let b = files.bytes(&format!("t{i}")).unwrap();
                    UnitSpec {
                        name: format!("t{i}"),
                        ranges: vec![(b.as_ptr() as usize, b.len())],
                        // Unit 0 is reused, so it is the resident one.
                        uses: if i == 0 { 3.0 } else { 1.0 },
                        parts: Vec::new(),
                    }
                })
                .collect();
            let opts = StreamOptions {
                resident_bytes: Some(SZ as u64 + (64 << 10)),
                prefetch_bytes: SZ as u64,
                resident_mode: mode,
                flash_bytes_per_sec: Some(200e6),
                chunk_bytes: 256 << 10,
                // (The file was just written: from a cold cache, every read counts.)
                cold_start: true,
                ..Default::default()
            };
            let s = Streamer::new(&[&files], units, opts).unwrap();
            assert_eq!(s.plan().units.iter().map(|u| u.2).collect::<Vec<_>>(), [true, false, false, false]);
            assert_eq!(s.plan().unmapped_bytes, 0);
            let hook = StreamHook::new(s.clone(), 0);
            let t = Instant::now();
            for _pass in 0..2 {
                for (i, w) in want.iter().enumerate() {
                    let _g = hook.enter(i);
                    let b = files.bytes(&format!("t{i}")).unwrap();
                    assert_eq!(b.iter().map(|&v| v as u64).sum::<u64>(), *w, "{mode:?}: unit {i}");
                }
            }
            let st = s.stats();
            assert_eq!((st.units, st.resident_uses), (6, 2), "{mode:?}");
            // Three streamed units of at least 1 MiB per pass, all accounted for.
            assert!(st.bytes_read + st.bytes_cached >= 6 * SZ as u64, "{mode:?}: {st:?}");
            if cfg!(any(target_os = "macos", target_os = "ios")) {
                // Evicted after use, so every pass reads them again, at the emulated 200 MB/s.
                assert!(st.bytes_read >= 5 * SZ as u64, "{mode:?}: {st:?}");
                assert!(t.elapsed().as_secs_f64() >= 0.02, "{mode:?}");
                let cached = s.cached_bytes().unwrap();
                assert!(cached <= 3 * SZ as u64 + (256 << 10), "{mode:?}: {cached} cached");
            }
            drop(hook);
            drop(s);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The streaming defaults of a 12 GB phone (6 GB left to the app, 8 GB GPU working set) and
    /// of a desktop: Qwen3.8-27B Q2_K_P (10.7 GB) streams on the phone with a 5 GB budget, an 8 B
    /// Q4 model (5 GB) does not on the desktop.
    #[test]
    fn device_memory_defaults() {
        const G: u64 = 1_000_000_000;
        let phone = DeviceMemory {
            total: Some(12 * G),
            app_available: Some(6 * G),
            gpu_working_set: Some(8 * G),
            headroom: None,
        };
        let b = phone.budget().unwrap();
        assert_eq!(b, 6 * G - DeviceMemory::APP_RESERVE);
        assert!(phone.too_big(10_700_000_000));
        assert!(!phone.too_big(2 * G));
        // The increased-memory-limit entitlement: capped at 60% of the device, then the GPU.
        let ent = DeviceMemory {
            app_available: Some(10 * G),
            gpu_working_set: Some(10 * G),
            ..phone
        };
        let near = |a: Option<u64>, b: u64| a.is_some_and(|a| a.abs_diff(b) < 1024);
        assert!(near(ent.budget(), (12 * G) * 6 / 10));
        let gpu = DeviceMemory {
            gpu_working_set: Some(6 * G),
            ..ent
        };
        assert!(near(gpu.budget(), (6 * G) * 85 / 100));
        let mac = DeviceMemory {
            total: Some(16 * G),
            app_available: None,
            gpu_working_set: None,
            headroom: None,
        };
        assert!(!mac.too_big(5 * G));
        assert!(mac.too_big(10_700_000_000));
        assert!(near(mac.budget(), (16 * G) * 7 / 10));
        // Busy: only 4 GB can be taken now (the reserve already set aside), whatever the total.
        let busy = DeviceMemory {
            headroom: Some(4 * G),
            ..mac
        };
        assert!(busy.too_big(5 * G));
        assert_eq!(busy.budget(), Some(4 * G));
        assert_eq!(DeviceMemory::default().budget(), None);
        assert!(!DeviceMemory::default().too_big(u64::MAX));
        // A limit (`memory_limit_gb`) makes the desktop decide as a phone: 6 GB leaves 4.9 GB,
        // so Inkling-2 Mini's 8.5 GB file streams, with its runtime taken off the budget; on the
        // phone the smaller of the limit and the OS's wins.
        let lim = mac.limited(Some(6 * G));
        assert!(lim.limits_app() && !mac.limits_app());
        assert_eq!(lim.budget(), Some(6 * G - DeviceMemory::APP_RESERVE));
        assert!(auto_stream_on(&lim, 2 * G, 0).is_none());
        let o = auto_stream_on(&lim, 8_500_000_000, G / 2).unwrap();
        assert_eq!(o.cache_budget, Some(6 * G - DeviceMemory::APP_RESERVE - G / 2));
        assert!(auto_stream_on(&lim, 4 * G, G).is_some(), "the runtime counts");
        assert_eq!(phone.limited(Some(4 * G)).app_available, Some(4 * G));
        assert_eq!(phone.limited(Some(9 * G)).app_available, Some(6 * G));
        assert_eq!(phone.limited(None), phone);
        // What an accelerator may map: 85% of its working set, and the budget where apps are
        // limited.
        assert_eq!(phone.gpu_weight_budget(), phone.budget());
        assert!(near(gpu.limited(None).gpu_weight_budget(), (6 * G) * 85 / 100));
    }

    #[test]
    fn part_cache_keeps_recent_parts_within_capacity() {
        let mut pc = PartCache {
            cap: 30,
            ..Default::default()
        };
        assert!(pc.admit((0, 0), 10, false).is_empty());
        assert!(pc.admit((0, 1), 10, false).is_empty());
        assert!(pc.admit((0, 2), 10, false).is_empty());
        // (0, 0) is used again, so (0, 1) is now the oldest.
        assert!(pc.touch((0, 0)));
        assert!(!pc.touch((1, 0)));
        assert_eq!(pc.admit((1, 0), 10, false), vec![(0, 1)]);
        // A part in use is never evicted; one larger than the cache evicts itself.
        pc.in_use.push((0, 2));
        assert_eq!(pc.admit((1, 1), 10, false), vec![(0, 0)]);
        assert_eq!(pc.admit((2, 0), 40, false), vec![(2, 0)]);
        assert_eq!(pc.used, 30);
        // A scan keeps a full cache as it is.
        assert_eq!(pc.admit((3, 0), 10, true), vec![(3, 0)]);
        assert!(pc.entries.contains_key(&(1, 0)) && !pc.entries.contains_key(&(3, 0)));
        assert_eq!(pc.used, 30);
    }

    #[test]
    fn smaller_than_a_pass_keeps_frequent_routes_but_follows_a_change() {
        let mut pc = PartCache {
            cap: 20,
            layers: 4,
            ..Default::default()
        };
        for frequent in [0, 1] {
            let mut hits = 0;
            for step in 0..24 {
                for layer in 0..4 {
                    let k = (layer, if layer < 2 { frequent } else { step % 8 });
                    assert!(pc.begin_routes(false));
                    pc.route(k);
                    if pc.touch(k) && layer < 2 {
                        hits += 1;
                    }
                    pc.settle(&[k], &[], false, &|_| 10);
                    assert!(pc.used <= pc.cap);
                    assert_eq!(pc.entries.len(), pc.by_use.len());
                }
            }
            assert!(hits >= 20, "only {hits} repeated hits");
            assert!(pc.entries.contains_key(&(0, frequent)));
        }
        assert!(!pc.begin_routes(true));
        assert!(pc.begin_routes(false));
        let n = pc.recent.len();
        // An unused prediction doesn't gain priority even after repeated admissions.
        for _ in 0..50 {
            pc.admit((4, 4), 10, false);
        }
        assert_eq!(pc.recent.len(), n);
        assert!(!pc.recent.contains_key(&(4, 4)));
    }

    #[test]
    fn route_priority_forgets_an_old_burst_even_with_sparse_visits() {
        let mut pc = PartCache {
            cap: 40,
            layers: 4,
            ..Default::default()
        };
        let k = (0, 0);
        for step in 0..64 {
            for layer in 0..4 {
                assert!(pc.begin_routes(false));
                if layer == 0 && (step < 32 || step % 2 == 0) {
                    pc.route(k);
                    let (score, _) = pc.rank(k);
                    if step == 31 {
                        assert_eq!(score, pc.visit + 16 * pc.layers);
                    }
                    if step == 62 {
                        assert_eq!(score, pc.visit + 8 * pc.layers);
                    }
                }
            }
        }
        for _ in 0..32 * pc.layers {
            pc.begin_routes(false);
        }
        pc.route(k);
        assert_eq!(pc.rank(k).0, pc.visit);
    }

    #[test]
    fn delayed_releases_keep_the_score_only_for_the_demand_read() {
        let mut pc = PartCache {
            cap: 10,
            layers: 4,
            ..Default::default()
        };
        let k = (0, 0);
        for _ in 0..2 {
            assert!(pc.begin_routes(false));
            pc.route(k);
            pc.touch(k);
            pc.begin_routes(false);
            pc.settle(&[k], &[], false, &|_| 10);
        }
        let (rank, _) = pc.entries[&k];
        assert!(rank.0 > pc.visit);
        assert_eq!(pc.rank(k).0, pc.visit);
        assert_eq!(pc.admit((1, 0), 10, false), vec![(1, 0)]);
        for _ in 0..4 {
            pc.begin_routes(false);
        }
        assert_eq!(pc.admit((1, 0), 10, false), vec![k]);
        assert_eq!(pc.admit(k, 10, false), vec![(1, 0)]);
        assert_eq!(pc.entries[&k].0.0, pc.visit);
    }

    /// After a scan the parts it asked to keep are the most recent ones, the most wanted last
    /// to go; the others it used only fill free room.
    #[test]
    fn scan_keeps_the_parts_asked_for() {
        let mut pc = PartCache {
            cap: 40,
            ..Default::default()
        };
        for p in 0..4 {
            assert!(pc.admit((0, p), 10, false).is_empty());
        }
        // A scan of unit 1 used parts 0..6 and wants 5, then 4, kept; 0..4 find no room.
        let used: Vec<(usize, usize)> = (0..6).map(|p| (1, p)).collect();
        let mut out = pc.settle(&used, &[(1, 5), (1, 4)], true, &|_| 10);
        out.sort_unstable();
        assert_eq!(out, vec![(0, 0), (0, 1), (1, 0), (1, 1), (1, 2), (1, 3)]);
        assert_eq!(pc.used, 40);
        // The oldest are now unit 0's two, then (1, 4), then (1, 5).
        assert_eq!(pc.admit((2, 0), 10, false), vec![(0, 2)]);
        assert_eq!(pc.admit((2, 1), 10, false), vec![(0, 3)]);
        assert_eq!(pc.admit((2, 2), 10, false), vec![(1, 4)]);
        assert!(pc.entries.contains_key(&(1, 5)));
        // A kept part already cached is made recent; without a scan nothing is special.
        let mut out = pc.settle(&[(2, 0), (3, 0)], &[(2, 0)], true, &|_| 10);
        out.sort_unstable();
        assert_eq!(out, vec![(3, 0)]);
        assert_eq!(pc.admit((3, 1), 10, false), vec![(1, 5)]);
        assert_eq!(pc.settle(&[(4, 0)], &[(4, 0)], false, &|_| 10), vec![(2, 1)]);
    }

    /// A unit whose tensors are on-demand parts (MoE experts): the parts read back intact, are
    /// counted, and stay cached between uses while the part cache has room.
    #[test]
    fn streams_parts_on_demand() {
        const N: usize = 5;
        const SZ: usize = 256 << 10;
        let dir = crate::testdir::path("stream-parts");
        std::fs::create_dir_all(&dir).unwrap();
        let mut head = String::from("{");
        for i in 0..N {
            head += &format!(
                "\"t{i}\":{{\"dtype\":\"U8\",\"shape\":[{SZ}],\"data_offsets\":[{},{}]}},",
                i * SZ,
                (i + 1) * SZ
            );
        }
        head.pop();
        head.push('}');
        while !head.len().is_multiple_of(8) {
            head.push(' ');
        }
        let mut bytes = (head.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(head.as_bytes());
        bytes.extend((0..N * SZ).map(|i| (i * 13 + i / SZ) as u8));
        std::fs::write(dir.join("model.safetensors"), &bytes).unwrap();
        let files = ModelFiles::open(&dir, false).unwrap();
        let range = |i: usize| {
            let b = files.bytes(&format!("t{i}")).unwrap();
            (b.as_ptr() as usize, b.len())
        };
        // Unit 0: tensor 0 with tensors 1..5 as parts; the part cache holds one part (and change).
        let units = vec![UnitSpec {
            name: "moe".into(),
            ranges: vec![range(0)],
            uses: 1.0,
            parts: (1..N).map(|i| vec![range(i)]).collect(),
        }];
        let opts = StreamOptions {
            resident_bytes: Some(SZ as u64 + (64 << 10)),
            part_cache_bytes: Some(SZ as u64 + (64 << 10)),
            prefetch_bytes: SZ as u64,
            flash_bytes_per_sec: Some(500e6),
            chunk_bytes: 64 << 10,
            cold_start: true,
            ..Default::default()
        };
        let s = Streamer::new(&[&files], units, opts).unwrap();
        // Whole pages around each part.
        let pb = s.plan().part_bytes;
        assert!((4 * SZ as u64..4 * (SZ as u64 + (32 << 10))).contains(&pb), "{pb}");
        let hook = StreamHook::new(s.clone(), 0);
        let sum = |i: usize| files.bytes(&format!("t{i}")).unwrap().iter().map(|&v| v as u64).sum::<u64>();
        let want: Vec<u64> = (0..N)
            .map(|t| (0..SZ).map(|i| ((t * SZ + i) * 13 + t) as u8 as u64).sum())
            .collect();
        for parts in [vec![0, 2], vec![2], vec![1, 3]] {
            let _g = hook.enter(0);
            hook.need_parts(0, &parts);
            for p in parts {
                assert_eq!(sum(p + 1), want[p + 1]);
            }
        }
        // The previous use left part 3 in cache. Simulate a read of
        // it in flight to test the wait path even on a warm filesystem.
        {
            let _g = hook.enter(0);
            let before = s.stats();
            s.inner.parts.lock().unwrap().loading = Some((0, 3));
            std::thread::scope(|sc| {
                let h = sc.spawn(|| hook.need_parts(0, &[3]));
                let start = Instant::now();
                while s.stats().stalls == before.stalls && start.elapsed() < Duration::from_secs(5) {
                    std::thread::yield_now();
                }
                let blocked = s.stats().stalls > before.stalls;
                {
                    let _st = s.inner.st.lock().unwrap();
                    s.inner.parts.lock().unwrap().loading = None;
                    s.inner.cv.notify_all();
                }
                h.join().unwrap();
                assert!(blocked);
            });
            let after = s.stats();
            assert_eq!(after.stalls, before.stalls + 1);
            assert!(after.stall > before.stall);
        }
        // A guessed part read ahead, then needed (whether or not the reader got to it first).
        {
            let _g = hook.enter(0);
            hook.prefetch_parts(0, &[0]);
            hook.need_parts(0, &[0]);
            assert_eq!(sum(1), want[1]);
        }
        s.shutdown(); // waits for the evictions
        let st = s.stats();
        // Parts 2 and 3 were the most recent ones at their second uses.
        assert_eq!((st.parts, st.parts_cached), (7, 2), "{st:?}");
        assert!(st.parts_prefetch_used <= st.parts_prefetched && st.parts_prefetched <= 1, "{st:?}");
        if cfg!(any(target_os = "macos", target_os = "ios")) {
            assert!(st.bytes_read >= 3 * SZ as u64, "{st:?}");
            assert!(st.bytes_evicted >= SZ as u64, "{st:?}");
        }
        drop(hook);
        drop(s);
        drop(files);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Whether every page of `[addr, addr + len)` is in this process's page tables
    /// (`/proc/self/pagemap`, bit 63; readable without privileges).
    #[cfg(target_os = "linux")]
    fn mapped(addr: usize, len: usize) -> bool {
        use std::os::unix::fs::FileExt;
        let page = sys::page_size();
        let f = std::fs::File::open("/proc/self/pagemap").unwrap();
        let (a, e) = (addr / page, (addr + len).div_ceil(page));
        let mut buf = vec![0u8; 8 * (e - a)];
        f.read_exact_at(&mut buf, 8 * a as u64).unwrap();
        buf.chunks(8).all(|w| u64::from_le_bytes(w.try_into().unwrap()) >> 63 == 1)
    }

    /// A device that reads the streamed memory through this process's page tables
    /// (`set_device_maps`: CUDA on a DGX Spark, which reads other bytes from a page cached but
    /// not mapped) finds the parts it asked for mapped, though the file was cached already (just
    /// written) and nothing read it through the mapping.
    #[cfg(target_os = "linux")]
    #[test]
    fn device_maps_puts_parts_in_the_page_tables() {
        const N: usize = 6;
        const SZ: usize = 256 << 10;
        let dir = crate::testdir::path("stream-device-maps");
        std::fs::create_dir_all(&dir).unwrap();
        let mut head = String::from("{");
        for i in 0..N {
            head += &format!(
                "\"t{i}\":{{\"dtype\":\"U8\",\"shape\":[{SZ}],\"data_offsets\":[{},{}]}},",
                i * SZ,
                (i + 1) * SZ
            );
        }
        head.pop();
        head.push('}');
        while !head.len().is_multiple_of(8) {
            head.push(' ');
        }
        let mut bytes = (head.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(head.as_bytes());
        bytes.extend((0..N * SZ).map(|i| (i * 7 + i / SZ) as u8));
        std::fs::write(dir.join("model.safetensors"), &bytes).unwrap();
        let files = ModelFiles::open(&dir, false).unwrap();
        let range = |i: usize| {
            let b = files.bytes(&format!("t{i}")).unwrap();
            (b.as_ptr() as usize, b.len())
        };
        // Unit 0: tensor 0 with tensors 1..5 as parts; unit 1: tensor 5. Nothing resident.
        let units = vec![
            UnitSpec {
                name: "moe".into(),
                ranges: vec![range(0)],
                uses: 1.0,
                parts: (1..N - 1).map(|i| vec![range(i)]).collect(),
            },
            UnitSpec {
                name: "dense".into(),
                ranges: vec![range(N - 1)],
                uses: 1.0,
                parts: Vec::new(),
            },
        ];
        let opts = StreamOptions {
            resident_bytes: Some(0),
            part_cache_bytes: Some(4 * SZ as u64),
            chunk_bytes: 64 << 10,
            ..Default::default()
        };
        let s = Streamer::new(&[&files], units, opts).unwrap();
        let hook = StreamHook::new(s.clone(), 0);
        // (Inner pages: those of the tensor alone.)
        let inner = |i: usize| {
            let (a, l) = range(i);
            let page = sys::page_size();
            let a0 = a.next_multiple_of(page);
            (a0, (a + l) / page * page - a0)
        };
        // (Without a device, nothing here maps a cached part; whether the kernel maps one anyway,
        // around the pages a step faults in, is its own choice: CI's kernel maps them, others
        // not. So only what device maps promise is checked.)
        {
            let _g = hook.enter(0);
            hook.need_parts(0, &[0]);
        }
        hook.set_device_maps(true);
        {
            let _g = hook.enter(0);
            hook.need_parts(0, &[1, 3]);
            for p in [1, 3] {
                let (a, l) = inner(p + 1);
                assert!(mapped(a, l), "part {p}'s pages are not in the page tables");
            }
        }
        s.shutdown();
        drop(hook);
        drop(s);
        drop(files);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Where a device reads the mapping (`set_device_maps`: CUDA on a DGX Spark, whose
    /// translations of a large folio outlive a partial unmapping), the evictor drops whole runs
    /// of 64 KB entries only, and the mapping takes no huge pages; elsewhere it drops a span's
    /// whole pages, as before.
    #[test]
    fn device_evictions_drop_whole_blocks() {
        let dir = crate::testdir::path("stream-device-blocks");
        std::fs::create_dir_all(&dir).unwrap();
        const SZ: usize = 1 << 20;
        let mut head = format!("{{\"t\":{{\"dtype\":\"U8\",\"shape\":[{SZ}],\"data_offsets\":[0,{SZ}]}}}}");
        while !head.len().is_multiple_of(8) {
            head.push(' ');
        }
        let mut bytes = (head.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(head.as_bytes());
        bytes.extend((0..SZ).map(|i| i as u8));
        std::fs::write(dir.join("model.safetensors"), &bytes).unwrap();
        let files = ModelFiles::open(&dir, false).unwrap();
        let t = files.bytes("t").unwrap();
        let units = vec![UnitSpec {
            name: "dense".into(),
            ranges: vec![(t.as_ptr() as usize, t.len())],
            uses: 1.0,
            parts: Vec::new(),
        }];
        let opts = StreamOptions {
            resident_bytes: Some(0),
            ..Default::default()
        };
        let s = Streamer::new(&[&files], units, opts).unwrap();
        let hook = StreamHook::new(s.clone(), 0);
        let inner = &s.inner;
        let page = inner.page;
        let base = inner.maps[0].0;
        // A span from a page past a block boundary to a page short of a later one.
        let b0 = base.next_multiple_of(64 << 10) + (64 << 10);
        let span = Span {
            file: 0,
            addr: b0 + page,
            len: 3 * (64 << 10) - 2 * page,
            off: (b0 + page - base) as u64,
        };
        let small = Span { len: 4 * page, ..span };
        assert_eq!(inner.evict_span(&span).map(|x| (x.addr, x.len)), Some((span.addr, span.len)));
        hook.set_device_maps(true);
        let b = inner.block();
        assert!(b >= 64 << 10);
        let got = inner.evict_span(&span);
        if b == 64 << 10 {
            let got = got.expect("whole blocks inside the span");
            assert_eq!((got.addr, got.len), (b0 + b, b), "the one whole block of the span");
            assert_eq!(got.off, (got.addr - base) as u64);
        } else {
            assert!(got.is_none());
        }
        assert!(inner.evict_span(&small).is_none(), "a span inside one block is left cached");
        #[cfg(target_os = "linux")]
        {
            // (The mapping's flags: `nh`, no huge pages.)
            let smaps = std::fs::read_to_string("/proc/self/smaps").unwrap();
            let start = format!("{:x}-", base & !(page - 1));
            let flags = smaps
                .lines()
                .skip_while(|l| !l.starts_with(&start))
                .find(|l| l.starts_with("VmFlags"))
                .unwrap_or("");
            assert!(
                flags.split_whitespace().any(|f| f == "nh"),
                "huge pages left on the mapping: {flags}"
            );
        }
        s.shutdown();
        drop(hook);
        drop(s);
        drop(files);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Without `cold_start`, the parts already in the page cache (the file was just written and
    /// read) fill the part cache at the start, as far as it has room, and are hits then.
    #[test]
    fn warm_start_keeps_cached_parts() {
        const N: usize = 4;
        const SZ: usize = 256 << 10;
        let dir = crate::testdir::path("stream-warm");
        std::fs::create_dir_all(&dir).unwrap();
        let mut head = String::from("{");
        for i in 0..N {
            head += &format!(
                "\"t{i}\":{{\"dtype\":\"U8\",\"shape\":[{SZ}],\"data_offsets\":[{},{}]}},",
                i * SZ,
                (i + 1) * SZ
            );
        }
        head.pop();
        head.push('}');
        while !head.len().is_multiple_of(8) {
            head.push(' ');
        }
        let mut bytes = (head.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(head.as_bytes());
        bytes.extend((0..N * SZ).map(|i| (i * 11) as u8));
        std::fs::write(dir.join("model.safetensors"), &bytes).unwrap();
        let files = ModelFiles::open(&dir, false).unwrap();
        let range = |i: usize| {
            let b = files.bytes(&format!("t{i}")).unwrap();
            (b.as_ptr() as usize, b.len())
        };
        // Every page in memory, as after an earlier run.
        let mut sum = 0u64;
        for i in 0..N {
            sum += files.bytes(&format!("t{i}")).unwrap().iter().map(|&v| v as u64).sum::<u64>();
        }
        assert!(sum > 0);
        let units = vec![UnitSpec {
            name: "moe".into(),
            ranges: vec![range(0)],
            uses: 1.0,
            parts: (1..N).map(|i| vec![range(i)]).collect(),
        }];
        // Room for two of the three parts.
        let opts = StreamOptions {
            resident_bytes: Some(SZ as u64 + (64 << 10)),
            part_cache_bytes: Some(2 * SZ as u64 + (64 << 10)),
            prefetch_bytes: SZ as u64,
            chunk_bytes: 64 << 10,
            ..Default::default()
        };
        let s = Streamer::new(&[&files], units, opts).unwrap();
        if cfg!(any(
            target_os = "macos",
            target_os = "ios",
            target_os = "linux",
            target_os = "android"
        )) {
            let w = s.plan().warm_part_bytes;
            assert!((2 * SZ as u64..=2 * SZ as u64 + (64 << 10)).contains(&w), "{:?}", s.plan());
            let hook = StreamHook::new(s.clone(), 0);
            {
                let _g = hook.enter(0);
                hook.need_parts(0, &[0, 1]);
            }
            let st = s.stats();
            assert_eq!((st.parts, st.parts_cached), (2, 2), "{st:?}");
            // Pruning keeps what is in memory, and forgets a part whose pages are gone (where
            // the system lets a just-written file's pages go).
            assert_eq!(hook.prune_parts(), 0);
            assert!(hook.part_cached(0, 0) && hook.part_cached(0, 1));
            let mut check = vec![(0, 2), (0, 0), (0, 1), (0, 2)];
            hook.retain_uncached_parts(&mut check);
            assert_eq!(check, [(0, 2), (0, 2)]);
            let before = s.part_cache_usage().0;
            if s.inner.evict_part(0, 1) {
                assert_eq!(hook.track_parts().len(), 2);
                assert_eq!(hook.prune_parts(), 1);
                assert!(hook.part_cached(0, 0) && !hook.part_cached(0, 1));
                assert_eq!(hook.part_changes(), vec![(0, 1, false)]);
                let left = s.part_cache_usage().0;
                assert!(left >= SZ as u64 && left + SZ as u64 <= before, "{left} of {before}");
            }
            drop(hook);
        }
        s.shutdown();
        drop(s);
        drop(files);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn split_read_ahead_wraps_at_last_host_unit_and_allows_fallbacks() {
        let units = vec![UnitSpec::default(); 6];
        let reader = Streamer::new(&[], units, Default::default()).unwrap();
        let hook = StreamHook::new(reader.clone(), 0);
        let position = || {
            let st = reader.inner.st.lock().unwrap();
            (st.cur, st.read_ahead())
        };
        hook.prefetch_prefix(3);
        drop(hook.enter(1));
        assert_eq!(position(), (2, 3));
        drop(hook.enter(2));
        assert_eq!(position(), (0, 3));
        {
            let _fallback = hook.enter(4);
            assert_eq!(position(), (4, 6));
        }
        assert_eq!(position(), (0, 3));
        hook.prefetch_prefix(0);
        assert_eq!(position(), (0, 0));
        drop(hook.enter(0));
        drop(hook.enter(5));
        assert_eq!(position(), (0, 0));
    }

    #[test]
    fn split_model_keeps_the_first_layers_that_fit() {
        let units = [unit(8), unit(7), unit(12), unit(6)];
        assert!(choose_front(&units, 0).is_empty());
        assert_eq!(choose_front(&units, 21), [0, 1, 3]);
        assert_eq!(choose_front(&units, 27), [0, 1, 2]);
    }

    #[test]
    fn resident_set_prefers_reused_units_then_spreads() {
        // A draft layer used 4 times per round, then 8 layers of 10.
        let mut specs = vec![spec(4.0)];
        let mut units = vec![unit(5)];
        for _ in 0..8 {
            specs.push(spec(1.0));
            units.push(unit(10));
        }
        assert_eq!(choose_resident(&specs, &units, 4), Vec::<usize>::new());
        assert_eq!(choose_resident(&specs, &units, 5), vec![0]);
        // 40 left: four of the eight layers, every other one.
        assert_eq!(choose_resident(&specs, &units, 45), vec![0, 2, 4, 6, 8]);
        assert_eq!(choose_resident(&specs, &units, 1000).len(), 9);
    }

    #[test]
    fn throttle_paces_bytes() {
        let mut th = Throttle::new();
        let t = Instant::now();
        for _ in 0..4 {
            std::thread::sleep(th.charge(5_000_000, 1e9));
        }
        let e = t.elapsed().as_secs_f64();
        assert!((0.018..0.2).contains(&e), "{e}");
    }
}
