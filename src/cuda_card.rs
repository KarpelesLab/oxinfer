//! Prompt plans whose weights stream to the card ([`Graph::card`]): the host layers of a model
//! split between host and device run on the device for a long prompt, their weights sent over
//! PCIe at every step of the plan, a unit of ops at a time ([`card_units`]: a layer's routed
//! experts, its attention's matrices, a dense MLP's pair...), into one of two buffers of the
//! card ("slots", the even units in one and the odd in the other), the next unit's copy under
//! this unit's kernels.
//!
//! The plan's matrices are descriptors over the slots, fixed when it is built (unit `u`'s at
//! the same offsets of slot `u % 2` at every step), so the plan's kernels are the prompt plan's
//! own: the same launches as over device copies of the weights. A step's copies run on a
//! stream of their own from page-locked host memory (the weights' pages registered with the
//! driver, [`HostPins`]; where the driver registers no read-only pages, a mapped file's on a
//! GeForce card, through two page-locked buffers the host's threads copy each unit into
//! first); per slot an event once its copy landed (`ready`, which the kernels'
//! stream waits for before the unit's first op) and one once the kernels of the unit that
//! read it ran (`done`, which the copy into it waits for). Unit `u + 1`'s copy is queued as
//! unit `u`'s kernels are: it starts once unit `u - 1`'s kernels ran, and runs under unit
//! `u`'s.
//!
//! [`card_units`]: crate::gpu::decode::card_units
//! [`Graph::card`]: crate::gpu::decode::Graph::card

use super::super::{Cu, CudaBackend, CudaWeight};
use super::{debug, fmt};
use crate::gpu::WeightRef;
use crate::gpu::decode::Graph;
use std::ffi::c_void;
use std::sync::Arc;

/// A prompt plan's weights sent to the card at each step (see the module's docs).
pub(super) struct CardStream {
    cu: Arc<Cu>,
    /// Per unit ([`crate::gpu::decode::card_units`], in op order): the graph op its ops start
    /// at, and its copies (device address, host address, bytes).
    units: Vec<CardUnit>,
    /// The two slots and their bytes in all; whether they are allocations of their own (else
    /// the end of an [`ArenaShare`], or addresses of a plan measured, [`MEASURE_BASE`]).
    slots: [u64; 2],
    slot_bytes: usize,
    own_slots: bool,
    /// Where each host span of the weights lands in its layer's slot (while the plan is built).
    at: std::collections::HashMap<usize, u64>,
    /// The routed experts ops sent in pieces ([`crate::gpu::decode::card_pieces`]: op, experts
    /// a piece, pieces).
    pieces: Vec<(usize, usize, usize)>,
    stream: *mut c_void,
    ready: [*mut c_void; 2],
    done: [*mut c_void; 2],
    /// The host memory registered for the copies; where it could not be (a mapped file's
    /// read-only pages on a card that registers no read-only memory), page-locked buffers of
    /// the slots' sizes the units are copied into on the host's threads first (`stage`).
    pins: Option<HostPins>,
    stage: [*mut u8; 2],
}

struct CardUnit {
    /// The graph op the unit starts at (of a routed experts op in pieces, the plan op among
    /// its pieces: `sub`), and the plan op ([`CardStream::mark`], [`CardStream::mark_pieces`]).
    start: usize,
    sub: usize,
    plan: usize,
    copies: Vec<(u64, usize, usize)>,
}

// SAFETY: the stream and events are the plan's own, used under the plan's steps (one at a
// time, as the plan's other buffers); the host addresses are the model's weights, which
// outlive its plans.
unsafe impl Send for CardStream {}
unsafe impl Sync for CardStream {}

/// `OXINFER_GPU_PLAN_DEBUG`'s figures of a card plan's copies: the slots, the bytes a step
/// sends, whether they come from page-locked memory.
fn mb(b: usize) -> usize {
    b >> 20
}

impl CardStream {
    /// The copies of `g`'s layers into two slots of the card (allocated here: the plan's
    /// buffers, counted as its own), the host memory registered for them. None (with the
    /// reason under `OXINFER_GPU_PLAN_DEBUG`) for a graph with a weight it sends outside its
    /// layers, or without room for the slots.
    pub(super) fn new(be: &CudaBackend, g: &Graph, share: Option<&ArenaShare>) -> Option<Self> {
        let parts = crate::gpu::decode::card_units(g);
        let pieces = crate::gpu::decode::card_pieces(g);
        let sizes = crate::gpu::decode::card_slots(&parts);
        let mut at = std::collections::HashMap::new();
        let mut host: Vec<(usize, usize)> = Vec::new();
        let mut units = Vec::with_capacity(parts.len());
        for (k, p) in parts.into_iter().enumerate() {
            let mut off = 0usize;
            let mut copies = Vec::with_capacity(p.spans.len());
            for (a, n) in p.spans {
                // (The slot's address is added once it is allocated.)
                at.insert(a, (((k % 2) as u64) << 62) | off as u64);
                copies.push((off as u64, a, n));
                host.push((a, n));
                off += n.next_multiple_of(256);
            }
            units.push(CardUnit {
                start: p.start,
                sub: p.sub,
                plan: usize::MAX,
                copies,
            });
        }
        let sizes = sizes.map(|n| n.max(256));
        let both = sizes[0] + sizes[1];
        let measure = crate::gpu::decode::card_measuring();
        // The slots: at the end of the arena the device layers' prompt plan lends
        // ([`ArenaShare`]) where they fit it, else of their own. (Measuring the plan: no
        // memory, addresses no kernel reads.)
        let mut slots = [0u64; 2];
        let mut own = false;
        if measure {
            slots = [MEASURE_BASE, MEASURE_BASE + sizes[0] as u64];
        } else if let Some(sh) = share.filter(|sh| both <= sh.bytes) {
            let end = sh.base + sh.bytes as u64;
            slots = [end - both as u64, end - sizes[1] as u64];
        } else {
            own = true;
            for (s, &n) in slots.iter_mut().zip(&sizes) {
                match be.alloc_zeroed(n) {
                    Some(p) => *s = p,
                    None => {
                        for &p in slots.iter().filter(|&&p| p != 0) {
                            super::super::mem_free(&be.cu, p);
                        }
                        debug(&format!(
                            "card weights: no room for slots of {} and {} MB",
                            mb(sizes[0]),
                            mb(sizes[1])
                        ));
                        return None;
                    }
                }
            }
        }
        for (k, u) in units.iter_mut().enumerate() {
            for c in &mut u.copies {
                c.0 += slots[k % 2];
            }
        }
        for v in at.values_mut() {
            *v = slots[(*v >> 62) as usize] + (*v & ((1 << 62) - 1));
        }
        let mut cs = CardStream {
            cu: be.cu.clone(),
            units,
            slots,
            slot_bytes: both,
            own_slots: own,
            at,
            pieces,
            stream: std::ptr::null_mut(),
            ready: [std::ptr::null_mut(); 2],
            done: [std::ptr::null_mut(); 2],
            pins: None,
            stage: [std::ptr::null_mut(); 2],
        };
        if measure {
            return Some(cs);
        }
        // SAFETY: the backend's context is current (the plan's build); the handles are freed
        // with the stream ([`Self::free`]).
        let ok = unsafe {
            be.cu.cuStreamCreate(&mut cs.stream, 1) == 0
                && cs
                    .ready
                    .iter_mut()
                    .chain(cs.done.iter_mut())
                    .all(|e| be.cu.cuEventCreate(e, 2) == 0)
        };
        if !ok {
            debug("card weights: no stream or events for the copies");
            cs.free();
            return None;
        }
        cs.pins = HostPins::new(&be.cu, &host);
        if cs.pins.is_none() {
            for (st, &n) in cs.stage.iter_mut().zip(&sizes) {
                let mut p: *mut c_void = std::ptr::null_mut();
                // SAFETY: page-locked host memory of the context, freed with the plan.
                if unsafe { be.cu.cuMemAllocHost_v2(&mut p, n) } != 0 {
                    debug("card weights: no page-locked memory to stage the copies through");
                    cs.free();
                    return None;
                }
                *st = p as *mut u8;
            }
        }
        let sent: usize = cs.units.iter().flat_map(|u| &u.copies).map(|c| c.2).sum();
        debug(&format!(
            "card weights: {} units, {} MB sent a step into slots of {} and {} MB{}, {}",
            cs.units.len(),
            mb(sent),
            mb(sizes[0]),
            mb(sizes[1]),
            if own { "" } else { " (in the device layers' prompt plan's arena)" },
            if cs.pins.is_some() {
                "from the weights' pages, registered"
            } else {
                "through page-locked buffers (registering the weights' pages failed)"
            }
        ));
        Some(cs)
    }

    /// The device bytes of the two slots.
    pub(super) fn bytes(&self) -> usize {
        self.slot_bytes
    }

    /// Whether the slots are memory of their own (not in an [`ArenaShare`], not measuring).
    pub(super) fn owns_slots(&self) -> bool {
        self.own_slots
    }

    /// Matrix `w` as the plan's kernels take it: [`CudaBackend::upload_weight`]'s descriptor
    /// over its layer's slot. None for a matrix the graph did not give in its layers, or without
    /// device kernels.
    pub(super) fn weight(&self, be: &CudaBackend, w: &WeightRef) -> Option<CudaWeight> {
        let at = |p: *const u8| -> Option<u64> {
            let a = self.at.get(&(p as usize)).copied();
            if a.is_none() {
                debug(&format!(
                    "card weights: a {} matrix outside the graph's layers",
                    fmt(w).unwrap_or("?")
                ));
            }
            a
        };
        Some(match w {
            WeightRef::Gguf(m) => {
                let f = match &m.block_scales {
                    None => 1.0,
                    Some(bs) if !m.kind.is_float() && bs.rows >= m.n_out && bs.cols >= m.n_in => bs.s[0],
                    Some(_) => return None,
                };
                if !m.n_in.is_multiple_of(32) {
                    return None;
                }
                let k = be.gg_kernels(m.kind)?;
                CudaWeight {
                    data: at(m.data.as_ptr())?,
                    scales: 0,
                    offsets: 0,
                    gpr: 0,
                    gk: 0,
                    gg: Some((k, m.row_bytes() as u64, f)),
                }
            }
            WeightRef::Bf16(v) => CudaWeight {
                data: at(v.as_ptr() as *const u8)?,
                scales: 0,
                offsets: 0,
                gpr: 0,
                gk: 0,
                gg: None,
            },
            WeightRef::Q8(m) => CudaWeight {
                data: at(m.q.as_ptr() as *const u8)?,
                scales: at(m.scales.as_ptr() as *const u8)?,
                offsets: 0,
                gpr: 0,
                gk: 0,
                gg: None,
            },
            WeightRef::Q4(m) => {
                let (mut offsets, mut gpr, mut gk) = (0, 0, 0);
                if let Some(o) = &m.offsets {
                    offsets = at(o.v.as_ptr() as *const u8)?;
                    (gpr, gk) = ((m.n_in / o.group) as u32, (o.group / 32) as u32);
                }
                CudaWeight {
                    data: at(m.q.as_ptr())?,
                    scales: at(m.scales.as_ptr() as *const u8)?,
                    offsets,
                    gpr,
                    gk,
                    gg: None,
                }
            }
        })
    }

    /// [`Self::weight`] of each matrix of `groups` (an expert op's gate, down and up
    /// matrices), as `CudaBackend::upload_all` gives them.
    pub(super) fn weights(&self, be: &CudaBackend, groups: &[&[WeightRef]]) -> Option<Vec<Vec<CudaWeight>>> {
        groups
            .iter()
            .map(|ws| ws.iter().map(|w| self.weight(be, w)).collect::<Option<Vec<_>>>())
            .collect()
    }

    /// While the plan is built, before the plan ops of graph op `i` (`n` plan ops so far; after
    /// the last graph op, `i` past it): the layers starting there start at plan op `n`.
    pub(super) fn mark(&mut self, i: usize, n: usize) {
        for u in self.units.iter_mut().filter(|u| u.start <= i && u.sub == 0 && u.plan == usize::MAX) {
            u.plan = n;
        }
    }

    /// Of graph op `i` if its routed experts go in pieces: experts a piece, pieces.
    pub(super) fn pieces(&self, i: usize) -> Option<(usize, usize)> {
        self.pieces.iter().find(|p| p.0 == i).map(|p| (p.1, p.2))
    }

    /// Graph op `i`'s pieces are plan ops `j..` (its gate / up pieces, then its down ones): the
    /// units starting among them start there.
    pub(super) fn mark_pieces(&mut self, i: usize, j: usize) {
        for u in self.units.iter_mut().filter(|u| u.start == i && u.sub > 0 && u.plan == usize::MAX) {
            u.plan = j + u.sub;
        }
    }

    /// The plan is built: what only its build needed goes. False when a unit has no plan op
    /// to start at (a routed experts op the plan did not take in pieces).
    pub(super) fn built(&mut self) -> bool {
        self.at = Default::default();
        self.units.iter().all(|u| u.plan != usize::MAX)
    }

    /// Queues unit `k`'s copy into its slot: once the kernels that read the slot last ran.
    /// Through a page-locked buffer (`stage`): the unit's weights copied into it on the
    /// thread pool first, once the copy out of it before (unit `k - 2`'s) has landed, then one
    /// copy of the buffer.
    fn send(&self, k: usize) -> bool {
        let Some(u) = self.units.get(k) else { return true };
        let s = k % 2;
        let cu = &self.cu;
        let st = self.stage[s];
        if !st.is_null() {
            // SAFETY: the plan's event (unit `k - 2`'s copy out of the buffer, or none yet).
            if unsafe { cu.cuEventSynchronize(self.ready[s]) } != 0 {
                return false;
            }
            const PIECE: usize = 1 << 20;
            let base = self.slots[s];
            let pieces: Vec<(usize, usize, usize)> = u
                .copies
                .iter()
                .flat_map(|&(d, h, n)| {
                    (0..n)
                        .step_by(PIECE)
                        .map(move |a| (h + a, (d - base) as usize + a, PIECE.min(n - a)))
                })
                .collect();
            let at = st as usize;
            crate::pool::run(pieces.len(), &|j| {
                let (h, o, n) = pieces[j];
                // SAFETY: disjoint pieces of the page-locked buffer (the slot's layout), from
                // the model's weights.
                unsafe { std::ptr::copy_nonoverlapping(h as *const u8, (at + o) as *mut u8, n) };
            });
            let n = u.copies.iter().map(|&(d, _, n)| (d - base) as usize + n).max().unwrap_or(0);
            // SAFETY: the buffer is the slot's layout, `n` bytes of it written above.
            return unsafe {
                cu.cuStreamWaitEvent(self.stream, self.done[s], 0) == 0
                    && cu.cuMemcpyHtoDAsync_v2(base, st as *const c_void, n, self.stream) == Some(0)
                    && cu.cuEventRecord(self.ready[s], self.stream) == 0
            };
        }
        // SAFETY: the plan's stream and events; the destinations inside slot `s`, the sources
        // the model's weights' registered pages.
        unsafe {
            cu.cuStreamWaitEvent(self.stream, self.done[s], 0) == 0
                && u.copies
                    .iter()
                    .all(|&(d, h, n)| cu.cuMemcpyHtoDAsync_v2(d, h as *const c_void, n, self.stream) == Some(0))
                && cu.cuEventRecord(self.ready[s], self.stream) == 0
        }
    }

    /// The copies of a step, before its first op launches ([`CardRun`]).
    pub(super) fn run(&self) -> Option<CardRun<'_>> {
        self.send(0).then_some(CardRun { cs: self, next: 0 })
    }

    fn free(&mut self) {
        let cu = &self.cu;
        // SAFETY: the plan's own handles and buffers, nothing in flight (the plan is dropped
        // once its steps ended: the stream is synchronized first).
        unsafe {
            if !self.stream.is_null() {
                cu.cuStreamSynchronize(self.stream);
            }
            for e in self.ready.iter().chain(&self.done).filter(|e| !e.is_null()) {
                cu.cuEventDestroy_v2(*e);
            }
            if !self.stream.is_null() {
                cu.cuStreamDestroy_v2(self.stream);
            }
        }
        self.stream = std::ptr::null_mut();
        self.ready = [std::ptr::null_mut(); 2];
        self.done = [std::ptr::null_mut(); 2];
        for p in std::mem::take(&mut self.slots) {
            if p != 0 && self.own_slots {
                super::super::mem_free(cu, p);
            }
        }
        for p in std::mem::replace(&mut self.stage, [std::ptr::null_mut(); 2]) {
            if !p.is_null() {
                // SAFETY: allocated by `new`, no copy out of it in flight (the stream above).
                unsafe { cu.cuMemFreeHost(p as *mut c_void) };
            }
        }
        self.pins = None;
    }
}

impl Drop for CardStream {
    fn drop(&mut self) {
        // (With the plan, its context current; or a build that failed after it.)
        self.free();
    }
}

/// Addresses of a card plan's slots while it is measured ([`crate::gpu::decode::card_measure`]):
/// no memory, the plan is never run.
const MEASURE_BASE: u64 = 1 << 44;

/// The activation arena of a split's device layers' prompt plan, which the host layers' card
/// plan takes too: its activations at the start, its two slots at the end
/// ([`crate::gpu::decode::card_pair`]: the arena is as large as the larger of the two plans).
/// A prompt's pass runs the card plan over every chunk, then the device layers' plan, so the
/// two never run at once within a pass; two sessions' passes take turns a step at a time
/// (`owner`, the lock of both plans' steps), and a plan whose step finds the other's last in it
/// waits for the device and zeroes it first (an arena as its build left it: about a
/// millisecond for a GB).
pub(super) struct ArenaShare {
    cu: Arc<Cu>,
    pub(super) base: u64,
    pub(super) bytes: usize,
    /// The plan whose step ran in it last (`CudaPlan::id`), locked for a step.
    pub(super) owner: std::sync::Mutex<u64>,
}

impl ArenaShare {
    /// An arena of `bytes` (zeroed) whose first plan is `owner`.
    pub(super) fn new(be: &CudaBackend, bytes: usize, owner: u64) -> Option<Arc<Self>> {
        let bytes = bytes.next_multiple_of(256);
        let base = be.alloc_zeroed(bytes)?;
        Some(Arc::new(ArenaShare {
            cu: be.cu.clone(),
            base,
            bytes,
            owner: std::sync::Mutex::new(owner),
        }))
    }

    /// Plan `id`'s step takes the arena (`owner` its lock, held for the step): where another
    /// plan's step ran in it last, once the device is done with it, zeroed. False when the
    /// device failed.
    pub(super) fn take(&self, owner: &mut u64, id: u64) -> bool {
        if *owner == id {
            return true;
        }
        // (Synchronized after it too: the card plan's copies run on a stream of their own, not
        // ordered after the memset.)
        // SAFETY: the backend's context is current (the step's); the arena is this one's.
        let ok = unsafe {
            self.cu.cuCtxSynchronize() == 0 && self.cu.cuMemsetD8_v2(self.base, 0, self.bytes) == 0 && self.cu.cuCtxSynchronize() == 0
        };
        if ok {
            *owner = id;
        }
        ok
    }
}

impl Drop for ArenaShare {
    fn drop(&mut self) {
        // (With the last plan taking it, its context current.)
        super::super::mem_free(&self.cu, self.base);
    }
}

/// One step's copies ([`CardStream::run`]): before plan op `i` launches, [`Self::at`]; once
/// every op of the step launched, [`Self::finish`].
pub(super) struct CardRun<'c> {
    cs: &'c CardStream,
    /// The next layer to enter.
    next: usize,
}

impl CardRun<'_> {
    /// Before plan op `i` launches: for a layer starting there, the layer before is done with
    /// its slot (an event after its kernels), the copy of the layer after it is queued (into
    /// that slot, once those kernels ran), and the kernels wait for this layer's copy.
    pub(super) fn at(&mut self, i: usize) -> bool {
        let cs = self.cs;
        let cu = &cs.cu;
        while let Some(u) = cs.units.get(self.next)
            && u.plan <= i
        {
            let k = self.next;
            self.next += 1;
            // SAFETY: the plan's events, on the kernels' stream (the default one).
            let ok = unsafe {
                (k == 0 || cu.cuEventRecord(cs.done[(k - 1) % 2], std::ptr::null_mut()) == 0)
                    && cs.send(k + 1)
                    && cu.cuStreamWaitEvent(std::ptr::null_mut(), cs.ready[k % 2], 0) == 0
            };
            if !ok {
                return false;
            }
        }
        true
    }

    /// The step's ops are all launched: the last layer is done with its slot once they ran.
    pub(super) fn finish(mut self) -> bool {
        self.close()
    }

    fn close(&mut self) -> bool {
        let cs = self.cs;
        if self.next == 0 || self.next > cs.units.len() + 1 {
            return true;
        }
        let k = self.next - 1;
        // (Nothing after it.)
        self.next = cs.units.len() + 2;
        // SAFETY: as in `at`.
        unsafe { cs.cu.cuEventRecord(cs.done[k % 2], std::ptr::null_mut()) == 0 }
    }
}

impl Drop for CardRun<'_> {
    fn drop(&mut self) {
        // (A step that ended early: the next step's copies wait for what it launched.)
        self.close();
    }
}

/// Host memory registered with the driver (page-locked: the copy engine reads it as it is,
/// without the driver's staging through its own buffers one piece after the other), every
/// page once in the process: ranges another plan registered already are shared with it
/// (counted), only the rest registered anew. Unregistered as the last plan using a range
/// lets go of it.
struct HostPins {
    ranges: Vec<usize>,
    cu: Arc<Cu>,
}

/// The registered ranges: start -> (end, plans using it).
static PINNED: std::sync::Mutex<std::collections::BTreeMap<usize, (usize, usize)>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

/// `cuMemHostRegister`'s flags: portable (every context), read-only (the device only reads
/// it: a mapped file's pages may be read-only).
const REGISTER_PORTABLE: u32 = 1;
const REGISTER_READ_ONLY: u32 = 8;

/// `OXINFER_CUDA_CARD_PIN=0` (or [`super::super::set_card_pin`]): the copies through
/// page-locked buffers (no registration).
fn pin_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    match super::super::CARD_PIN.load(std::sync::atomic::Ordering::Relaxed) {
        1 => true,
        2 => false,
        _ => *ON.get_or_init(|| std::env::var("OXINFER_CUDA_CARD_PIN").map_or(true, |v| v != "0")),
    }
}

impl HostPins {
    /// Registers the pages of `spans` (merged where they touch). None when a range could not
    /// be registered (what was registered for them is let go of again).
    fn new(cu: &Arc<Cu>, spans: &[(usize, usize)]) -> Option<Self> {
        if !pin_on() {
            return None;
        }
        const PAGE: usize = 4096;
        let mut v: Vec<(usize, usize)> = spans
            .iter()
            .map(|&(a, n)| (a / PAGE * PAGE, (a + n).next_multiple_of(PAGE)))
            .collect();
        v.sort_unstable();
        let mut merged: Vec<(usize, usize)> = Vec::new();
        for (a, b) in v {
            match merged.last_mut() {
                Some(l) if a <= l.1 => l.1 = l.1.max(b),
                _ => merged.push((a, b)),
            }
        }
        let mut pins = HostPins {
            ranges: Vec::new(),
            cu: cu.clone(),
        };
        let mut reg = PINNED.lock().unwrap_or_else(|p| p.into_inner());
        for (a, b) in merged {
            let mut p = a;
            while p < b {
                // A registered range holding `p`, or the gap up to the next one.
                let hold = reg.range(..=p).next_back().filter(|(_, e)| e.0 > p).map(|(&s, _)| s);
                match hold {
                    Some(s) => {
                        let e = reg.get_mut(&s).unwrap();
                        e.1 += 1;
                        pins.ranges.push(s);
                        p = e.0;
                    }
                    None => {
                        let end = reg.range(p..).next().map_or(b, |(&s, _)| s.min(b));
                        // (Read-only where the device takes it, a mapped file's pages being
                        // read-only; else as any memory.)
                        // SAFETY: the model's weights' pages, which outlive its plans; registered
                        // once (the registry above).
                        let reg_with = |flags: u32| unsafe { cu.cuMemHostRegister_v2(p as *mut c_void, end - p, flags) };
                        let mut rc = reg_with(REGISTER_PORTABLE | REGISTER_READ_ONLY);
                        if rc != Some(0) {
                            rc = reg_with(REGISTER_PORTABLE);
                        }
                        if rc != Some(0) {
                            debug(&format!(
                                "card weights: registering {} kB of host memory at {p:#x} failed ({rc:?})",
                                (end - p) >> 10
                            ));
                            drop(reg);
                            return None;
                        }
                        reg.insert(p, (end, 1));
                        pins.ranges.push(p);
                        p = end;
                    }
                }
            }
        }
        Some(pins)
    }
}

impl Drop for HostPins {
    fn drop(&mut self) {
        let mut reg = PINNED.lock().unwrap_or_else(|p| p.into_inner());
        for s in self.ranges.drain(..) {
            let Some(e) = reg.get_mut(&s) else { continue };
            e.1 -= 1;
            if e.1 == 0 {
                reg.remove(&s);
                // SAFETY: registered by `HostPins::new`, no plan's copies use it any longer.
                unsafe { self.cu.cuMemHostUnregister(s as *mut c_void) };
            }
        }
    }
}
