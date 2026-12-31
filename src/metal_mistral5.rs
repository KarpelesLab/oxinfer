//! Mistral 5 steps on Metal: a one-token step, a pass of a few tokens computed as steps and a
//! step of several sessions as a few command buffers, where the host's kernels read every
//! weight matrix through the CPU.
//!
//! The model side (`mistral5_gpu.rs`) writes a step as a list of [`Op`]s over activation
//! buffers ([`Tb`], rows of one arena the host reads and writes too): the reads and writes of
//! the residual streams, the matrix products (the decode matvec kernels of
//! `metal_decode.metal`), the activation, the routing and the routed experts of a release read
//! where the file stores them (`metal_mistral5.metal`). What the host keeps (a recurrent
//! block's convolution and recurrence, an attention block's indexer and attention over the
//! session's cache, the experts of a checkpoint streamed from storage) is a [`Op::Host`] or an
//! [`Op::Fork`]: the host computes from the arena into the arena. The next command buffer
//! can be encoded while the GPU is busy, but only committed once its inputs are ready.
//!
//! A pass has up to [`RMAX`] rows (the tokens of a short pass, or one token of each of several
//! sessions). Every row is computed from its own input alone: the matvecs of several rows are
//! the exact multi-token kernels (a row's outputs are the one-token kernel's bits,
//! `decode_mvk_matches_single_token`), and the kernels of this family take a row per
//! threadgroup or per grid row. So a row of a pass has the bits of its own one-token step.

use super::decode::{Commands, Encoded, FastEnc, Fns, MvMode, MvWeight, MvkPipe, encode_mv, encode_mvk_t, mv_variant, run_concurrent_then};
use super::{Id, MetalBackend, MetalWeight, MsgNewBufLen, MsgVoid};
use crate::model::Lin;

const SRC: &str = include_str!("metal_mistral5.metal");

/// Rows of a pass at most (the sessions of a batched step; a class of the exact multi-token
/// matvecs).
pub(crate) const RMAX: usize = 8;

const NAMES: [&str; 9] = [
    "m5_read",
    "m5_wr",
    "m5_router",
    "m5_route",
    "m5_xp",
    "m5_xsum",
    "m5_gdp",
    "m5_xpg",
    "m5_gdp_nano",
];
const P_READ: usize = 0;
const P_WR: usize = 1;
const P_ROUTER: usize = 2;
const P_ROUTE: usize = 3;
const P_XP: usize = 4;
const P_XSUM: usize = 5;
const P_GDP: usize = 6;
const P_XPG: usize = 7;
const P_GDP_NANO: usize = 8;

/// What the recurrence's kernel takes at most (`M5_MAXDK`, `M5_MAXDV`, `M5_MAXR`): the key
/// and value widths of a head (a threadgroup has a thread a value or more, and no fewer than
/// 32) and the updates a token.
pub(crate) const GDP_MAX: (usize, usize, usize) = (256, 128, 4);

/// A recurrent block's sizes and constants for [`Op::Gdp`].
#[derive(Clone, Copy)]
pub(crate) struct GdpDims {
    pub(crate) nh: usize,
    pub(crate) r: usize,
    pub(crate) dk: usize,
    pub(crate) dv: usize,
    pub(crate) kn: usize,
    pub(crate) update_major: bool,
    pub(crate) decay_min: Option<f32>,
    pub(crate) eps: f32,
    /// In the constants: the convolution's kernels, the heads' `-exp(A_log)` and step biases,
    /// the norm's weights.
    pub(crate) conv_w: usize,
    pub(crate) a: usize,
    pub(crate) dt_bias: usize,
    pub(crate) norm: usize,
}

/// What a pass runs on: its rows, whether they are consecutive tokens of one session (else
/// one token of each of as many sessions), and each session's recurrent blocks' convolution
/// inputs and states as the device reads and writes them (`[session][recurrent block]`,
/// [`wrap`]; empty where no [`Op::Gdp`] runs).
pub(crate) struct Pass<'a> {
    pub(crate) rows: usize,
    pub(crate) seq: bool,
    pub(crate) states: &'a [Vec<(Wrap, Wrap)>],
}

/// An activation buffer of the arena: [`RMAX`] rows of `n` floats (a multiple of 64), row `j`
/// at byte `at + 4 n j`.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Tb {
    at: usize,
    pub(crate) n: usize,
}

impl Tb {
    fn t(self, j: usize) -> usize {
        self.at + 4 * self.n * j
    }
}

/// A matvec: the weight as the kernels address it, its one-token pipeline and variant, and the
/// exact kernels of passes of several rows.
#[derive(Clone, Copy)]
pub(crate) struct Mv {
    w: MvWeight,
    pipe: Id,
    nr: usize,
    ks: usize,
    k: MvkPipe,
}

/// A part of host memory wrapped for the device: (buffer, offset in bytes).
pub(crate) type Wrap = (Id, usize);

/// One operation of a step, on every row of the pass.
pub(crate) enum Op {
    /// `out = rms_norm(sum_s w[s] x[s]) * norm`: `w` (`ns` floats) and `norm` (`h`) in the
    /// constants.
    Read {
        x: Tb,
        w: usize,
        norm: usize,
        out: Tb,
        h: usize,
        ns: usize,
        eps: f32,
    },
    /// `xo[s] = keep[s] xi[s] + write[s] (y + y2)`, then `nr` (1 or 2) reads of `xo` to `out`
    /// as [`Op::Read`]s, as one kernel: `c` holds `keep`, `write`, then each read's weights.
    Wr {
        xi: Tb,
        y: Tb,
        y2: Option<Tb>,
        c: usize,
        xo: Tb,
        nr: usize,
        norm: [usize; 2],
        out: [Tb; 2],
        h: usize,
        ns: usize,
        eps: f32,
    },
    /// `y = W x`, or with `act` (the constants' offset of the clamp `l`) `y = (l tanh(relu(W
    /// x) / l))^2`.
    Mv {
        m: Box<Mv>,
        x: Tb,
        y: Tb,
        act: Option<usize>,
    },
    /// A router's logits: `out[e] = w[e] . x` (`w`: `[ne, h]` in the constants).
    Router {
        w: usize,
        x: Tb,
        out: Tb,
        h: usize,
        ne: usize,
    },
    /// The `k` experts of a token and their weights, from its logits, to `sel`.
    Route {
        logits: Tb,
        bias: usize,
        sel: Tb,
        ne: usize,
        k: usize,
        scale: f32,
        on_logits: bool,
    },
    /// The chosen experts' rows, MXFP4 read in place: `y[slot] = W[sel[slot]] x` (`x` one row
    /// for every slot, or with `per_slot` a row of `n_in` a slot), through the activation
    /// with `act`. `base` holds the experts (two of [`Builder::wrap`] where they are in two
    /// files, else one twice) and `tab` ([`Builder::offsets`]) where each one's codes and
    /// scales start, the top bit set for the second buffer.
    Xp {
        base: [usize; 2],
        tab: usize,
        x: Tb,
        per_slot: bool,
        y: Tb,
        sel: Tb,
        n_out: usize,
        n_in: usize,
        k: usize,
        act: Option<f32>,
    },
    /// `y = rms_norm(sum_slot weight[slot] o[slot]) * norm` over `l`.
    XSum {
        o: Tb,
        sel: Tb,
        norm: usize,
        y: Tb,
        l: usize,
        k: usize,
        eps: f32,
    },
    /// Recurrent block `ord` (among the recurrent ones) from its six projections `p` (queries,
    /// keys, values, gate, decay, strengths) to the input `z` of its output matrix, on the
    /// sessions' convolution inputs and states ([`Pass::states`]), which it moves on.
    Gdp {
        ord: usize,
        p: [Tb; 6],
        z: Tb,
        d: GdpDims,
    },
    /// The host computes island `id` from the arena, once what was encoded before it has run.
    Host(u32),
    /// The host computes island `id` while the device runs the operations up to the next
    /// [`Op::Join`] (which do not read what the island writes, nor write what it reads).
    Fork(u32),
    Join,
    /// As [`Op::Host`], only in a pass that asks for island `id` ([`Engine::run`]'s `wants`).
    Cut(u32),
}

/// An [`Op`] and whether it may run beside the one before it (it reads nothing that one
/// writes): no barrier between the two.
pub(crate) struct Step {
    pub(crate) op: Op,
    pub(crate) beside: bool,
}

/// A mixture's routed experts as a prompt's pass runs them ([`Engine::experts`]): the wraps
/// that hold them and each projection's table as in [`Op::Xp`], the norm's weights in the
/// constants, the experts' width `f`, the latent width `l`, the expert count `ne` and the
/// experts a token `k`.
#[derive(Clone, Copy)]
pub(crate) struct Mix {
    pub(crate) base: [usize; 2],
    pub(crate) tabs: [usize; 2],
    pub(crate) ne: usize,
    pub(crate) norm: usize,
    pub(crate) f: usize,
    pub(crate) l: usize,
    pub(crate) k: usize,
    pub(crate) clamp: f32,
    pub(crate) eps: f32,
}

/// Tokens of a prompt's pass [`Engine::experts`] runs in one command buffer (their experts'
/// activations are 164 KiB a token for Nano: 84 MiB).
pub(crate) const PROMPT_ROWS: usize = 512;

/// The (token, slot) pairs an item of `m5_xpg` takes, and an item's uints: its expert, the
/// number of its pairs, the pairs.
const PAIRS: usize = 8;
const ITEM: usize = 2 + 2 * PAIRS;

/// Group a chunk's (token, slot) pairs by expert, then split each
/// expert's list into items of at most PAIRS. Its pairs stay in token
/// order and its items stay adjacent, even for an uneven distribution.
fn expert_items(sel: &[u32], k: usize, next: &mut [usize], items: &mut Vec<[u32; ITEM]>) -> Option<()> {
    next.fill(0);
    for row in sel.chunks_exact(2 * k) {
        for &e in &row[..k] {
            *next.get_mut(e as usize)? += 1;
        }
    }
    // Convert counts to the first item number of each expert.
    let mut n = 0;
    for c in next.iter_mut() {
        let len = c.div_ceil(PAIRS);
        *c = n;
        n += len;
    }
    items.clear();
    items.resize(n, [0; ITEM]);
    for (token, row) in sel.chunks_exact(2 * k).enumerate() {
        for (slot, &e) in row[..k].iter().enumerate() {
            let at = &mut next[e as usize];
            let item = &mut items[*at];
            let i = item[1] as usize;
            item[0] = e;
            item[1] += 1;
            item[2 + 2 * i] = token as u32;
            item[3 + 2 * i] = slot as u32;
            *at += usize::from(i + 1 == PAIRS);
        }
    }
    Some(())
}

/// Where [`Op::Xp`]'s kernel reads and writes: (buffer, offset in bytes) of the inputs, the
/// outputs and the chosen experts, and each one's floats a row.
struct XpAt {
    x: Wrap,
    y: Wrap,
    sel: Wrap,
    xrs: usize,
    yrs: usize,
    ss: usize,
}

fn new_buf(be: &MetalBackend, bytes: usize) -> Option<Id> {
    let f: MsgNewBufLen = be.o.msg_send();
    let id = unsafe { f(be.device, be.sels.new_buffer_len, bytes.max(16), 0) };
    (!id.is_null()).then_some(id)
}

fn release(be: &MetalBackend, id: Id) {
    if !id.is_null() {
        let void: MsgVoid = be.o.msg_send();
        unsafe { void(id, be.sels.release) };
    }
}

/// The pipelines of `SRC`, in [`NAMES`] order.
fn compile(be: &MetalBackend) -> Option<Vec<Id>> {
    let o = &be.o;
    let text = format!("{}{SRC}", super::decode::mxfp4_half_pairs());
    let lib = match super::libcache::library(o, be.device, &text, false) {
        Ok(lib) => lib,
        Err(text) => {
            crate::gpu::warn(format!(
                "Mistral 5 on Metal: the kernels of its steps do not build ({text}); the steps run on the CPU"
            ));
            return None;
        }
    };
    let pipes = NAMES
        .iter()
        .map(
            |n| match super::guard::kernel_pipeline(o, be.device, &be.guard, lib, n, &|_| None) {
                Ok(p) => Some(p),
                Err(text) => {
                    crate::gpu::warn(format!(
                        "Mistral 5 on Metal: no pipeline for the kernel {n} of its steps ({text}); the steps run on the CPU"
                    ));
                    None
                }
            },
        )
        .collect::<Option<Vec<Id>>>();
    release(be, lib);
    pipes
}

/// Builds an [`Engine`]: buffers, constants, matrices and wraps, then the steps.
pub(crate) struct Builder<'a> {
    matrices: Vec<&'a MetalWeight>,
    be: &'static MetalBackend,
    pipes: Vec<Id>,
    arena: usize,
    consts: Vec<u8>,
    wraps: Vec<Held>,
}

/// Host memory wrapped for an engine: its address and bytes, and its buffer while the device
/// has it ([`Engine::give_back`]).
type Held = (usize, usize, Option<Wrap>);

impl<'a> Builder<'a> {
    pub(crate) fn new(be: &'static MetalBackend) -> Option<Self> {
        // Check the exact SIMD-group products before choosing the
        // multi-token matvecs, even if there has been no prompt yet.
        super::decode::mma_chains(be);
        Some(Builder {
            matrices: Vec::new(),
            be,
            pipes: compile(be)?,
            arena: 0,
            consts: Vec::new(),
            wraps: Vec::new(),
        })
    }

    /// A buffer of [`RMAX`] rows of `floats`.
    pub(crate) fn buf(&mut self, floats: usize) -> Tb {
        let n = floats.max(1).next_multiple_of(64);
        let at = self.arena.next_multiple_of(256);
        self.arena = at + n * 4 * RMAX;
        Tb { at, n }
    }

    /// `v` in the constants: its offset.
    pub(crate) fn consts(&mut self, v: &[f32]) -> usize {
        let at = self.consts.len().next_multiple_of(256);
        self.consts.resize(at, 0);
        self.consts.extend(v.iter().flat_map(|x| x.to_le_bytes()));
        at
    }

    /// `v` in the constants as 64-bit values: its offset.
    pub(crate) fn offsets(&mut self, v: &[u64]) -> usize {
        let at = self.consts.len().next_multiple_of(256);
        self.consts.resize(at, 0);
        self.consts.extend(v.iter().flat_map(|x| x.to_le_bytes()));
        at
    }

    /// The matvec of `lin` (`[n_out, n_in]`), its weights kept resident where the queue has a
    /// residency set. None: a matrix the kernels do not take (a LoRA on it, a folded or
    /// streamed weight, a format without a kernel or without the exact kernels of several
    /// rows).
    pub(crate) fn mat(&mut self, lin: &'a Lin, n_out: usize, n_in: usize) -> Option<Box<Mv>> {
        let m = self.mat_of(lin, n_out, n_in);
        if let Err(why) = &m
            && std::env::var_os("OXINFER_DEBUG").is_some()
        {
            eprintln!("[mistral 5 metal steps: a {n_out} x {n_in} matrix is not taken: {why}]");
        }
        m.ok()
    }

    fn mat_of(&mut self, lin: &'a Lin, n_out: usize, n_in: usize) -> Result<Box<Mv>, &'static str> {
        if lin.active_lora().is_some() {
            return Err("a LoRA is on it");
        }
        if lin.is_transient() {
            return Err("it is streamed from storage");
        }
        if lin.fold.is_some() {
            return Err("it is Hadamard-folded");
        }
        let w = lin.as_ref();
        if let crate::gpu::WeightRef::Gguf(g) = &w
            && g.x4
        {
            return Err("a GGUF format in four-row blocks");
        }
        let dw = lin.device_weight(n_out, n_in).ok_or("the device does not hold it")?;
        let mw = MvWeight::new(&w, dw, n_out, n_in).ok_or("no matvec kernel for its format")?;
        if let Some(m) = dw.downcast_ref::<MetalWeight>() {
            self.matrices.push(m);
        }
        let (nr, ks) = mv_variant(mw.fmt, n_in);
        let k = self
            .be
            .mvk_pipes(mw.fmt, n_out, n_in, ks, RMAX, false)
            .ok_or("no kernels of several rows for its format")?;
        Ok(Box::new(Mv {
            w: mw,
            pipe: self.be.mv_pipe(mw.fmt, nr, ks).ok_or("no matvec pipeline for its format")?,
            nr,
            ks,
            k,
        }))
    }

    /// Host memory the device reads in place for as long as the engine lives (the caller keeps
    /// it alive and unmoved that long), in the queue's residency set where there is one: its
    /// place among the engine's wraps, for [`Op::Xp`]. None where it cannot be wrapped
    /// without a copy.
    pub(crate) fn wrap(&mut self, ptr: *const u8, len: usize) -> Option<usize> {
        let w = wrap(self.be, ptr, len)?;
        self.wraps.push((ptr as usize, len, Some(w)));
        Some(self.wraps.len() - 1)
    }

    /// Whether the queue keeps wrapped memory resident (a residency set): without one a wrap
    /// is made resident again at every submission that binds it.
    pub(crate) fn keeps_resident(&self) -> bool {
        self.be.residency.is_some()
    }

    pub(crate) fn finish(mut self, steps: Vec<Step>) -> Option<Engine> {
        let be = self.be;
        let arena = new_buf(be, self.arena.max(16))?;
        let Some(consts) = new_buf(be, self.consts.len().max(16)) else {
            release(be, arena);
            return None;
        };
        let f = Fns::new(be);
        // SAFETY: the buffer was made for these bytes.
        unsafe { std::ptr::copy_nonoverlapping(self.consts.as_ptr(), f.contents(consts), self.consts.len()) };
        // Register the trunk and the expert spans together. The queue
        // can request their pages in parallel. The matrices own their
        // registrations, even if pressure makes us give back the experts.
        if let Some(r) = &be.residency {
            let mut ids: Vec<_> = self.wraps.iter().filter_map(|w| w.2.map(|v| v.0)).collect();
            for m in &self.matrices {
                if m.claim_residency(r) {
                    ids.extend(m.ids());
                }
            }
            if !ids.is_empty() {
                r.update(&ids, true);
            }
        }
        Some(Engine {
            be,
            f,
            pipes: std::mem::take(&mut self.pipes),
            arena,
            arena_bytes: self.arena,
            consts,
            steps,
            wraps: std::sync::RwLock::new(std::mem::take(&mut self.wraps)),
            lock: std::sync::Mutex::new(()),
            scratch: std::sync::Mutex::new(None),
        })
    }
}

impl Drop for Builder<'_> {
    fn drop(&mut self) {
        // A failed build has not registered any of its views yet.
        for (id, _) in self.wraps.iter().filter_map(|w| w.2) {
            release(self.be, id);
        }
    }
}

/// Host memory of a session (page-aligned, alive and unmoved until [`unwrap`]) for the device
/// to read and write in place.
pub(crate) fn wrap(be: &MetalBackend, ptr: *const u8, len: usize) -> Option<Wrap> {
    let (id, off) = be.wrap_raw(ptr, len)?;
    if Fns::new(be).contents(id) as usize + off != ptr as usize {
        release(be, id);
        return None;
    }
    Some((id, off))
}

/// The buffers of [`wrap`] kept resident where the queue has a residency set (or no longer),
/// as one change of the set.
pub(crate) fn resident(be: &MetalBackend, ws: &[Wrap], keep: bool) {
    if let Some(r) = &be.residency
        && !ws.is_empty()
    {
        r.update(&ws.iter().map(|w| w.0).collect::<Vec<_>>(), keep);
    }
}

/// Gives back the buffers of [`wrap`].
pub(crate) fn unwrap(be: &MetalBackend, ws: &[Wrap]) {
    resident(be, ws, false);
    for w in ws {
        release(be, w.0);
    }
}

/// The steps of a model on the device.
pub(crate) struct Engine {
    be: &'static MetalBackend,
    f: Fns,
    pipes: Vec<Id>,
    arena: Id,
    arena_bytes: usize,
    consts: Id,
    steps: Vec<Step>,
    wraps: std::sync::RwLock<Vec<Held>>,
    /// One pass at a time: the arena is the pass's.
    lock: std::sync::Mutex<()>,
    /// [`Engine::experts`]'s buffer and its size, made at its first call; one call at a time.
    scratch: std::sync::Mutex<Option<(Id, usize)>>,
}

// SAFETY: the buffers are the engine's own and a pass holds `lock`.
unsafe impl Send for Engine {}
unsafe impl Sync for Engine {}

impl Drop for Engine {
    fn drop(&mut self) {
        let ws: Vec<Wrap> = self
            .wraps
            .get_mut()
            .unwrap_or_else(|p| p.into_inner())
            .iter()
            .filter_map(|w| w.2)
            .collect();
        unwrap(self.be, &ws);
        release(self.be, self.arena);
        release(self.be, self.consts);
        if let Some((id, _)) = self.scratch.get_mut().unwrap_or_else(|p| p.into_inner()).take() {
            release(self.be, id);
        }
    }
}

/// The arena of a pass, as the host reads and writes it.
pub(crate) struct Arena<'e> {
    base: *mut u8,
    bytes: usize,
    _e: std::marker::PhantomData<&'e Engine>,
}

// SAFETY: islands read and write disjoint buffers of the arena, one at a time or beside
// device work that does not touch theirs.
unsafe impl Send for Arena<'_> {}
unsafe impl Sync for Arena<'_> {}

impl Arena<'_> {
    /// Visit arena spans and the range each occupies in a packed host
    /// buffer. Unpadded rows are a single copy, including the logits.
    fn spans(&self, tb: Tb, first: usize, rows: usize, n: usize, mut f: impl FnMut(*mut f32, std::ops::Range<usize>)) {
        assert!(first <= RMAX && rows <= RMAX - first && n <= tb.n);
        if rows == 0 || n == 0 {
            return;
        }
        assert!(tb.at <= self.bytes && first + rows <= (self.bytes - tb.at) / 4 / tb.n);
        let count = if n == tb.n { rows } else { 1 };
        for j in (0..rows).step_by(count) {
            let p = self.base.wrapping_add(tb.t(first + j)).cast::<f32>();
            f(p, j * n..(j + count) * n);
        }
    }

    /// Append a rectangular slice of the pass, skipping any padding.
    pub(crate) fn append(&self, tb: Tb, first: usize, rows: usize, n: usize, v: &mut Vec<f32>) {
        self.spans(tb, first, rows, n, |p, r| {
            // SAFETY: spans checks the bounds. The producing device work
            // has finished, and a parallel island uses disjoint buffers.
            v.extend_from_slice(unsafe { std::slice::from_raw_parts(p, r.len()) });
        });
    }

    /// `rows` of `tb` from `first`, their first `n` floats each.
    pub(crate) fn get_rows(&self, tb: Tb, first: usize, rows: usize, n: usize) -> Vec<f32> {
        let mut v = Vec::with_capacity(rows.checked_mul(n).unwrap());
        self.append(tb, first, rows, n, &mut v);
        v
    }

    pub(crate) fn get(&self, tb: Tb, rows: usize, n: usize) -> Vec<f32> {
        self.get_rows(tb, 0, rows, n)
    }

    /// Writes packed rows at a row offset, leaving any padding alone.
    pub(crate) fn put_at(&self, tb: Tb, first: usize, n: usize, v: &[f32]) {
        assert!(v.is_empty() || (n != 0 && v.len().is_multiple_of(n)));
        self.spans(tb, first, v.len() / n.max(1), n, |p, r| {
            let src = &v[r];
            // SAFETY: spans checks the bounds. The source is a host
            // buffer separate from the pass's activation arena.
            unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), p, src.len()) };
        });
    }

    pub(crate) fn put(&self, tb: Tb, n: usize, v: &[f32]) {
        self.put_at(tb, 0, n, v);
    }

    pub(crate) fn zero(&self, tb: Tb, rows: usize, n: usize) {
        self.spans(tb, 0, rows, n, |p, r| {
            // SAFETY: spans checks the bounds. All-zero bits are +0.0.
            unsafe { std::ptr::write_bytes(p, 0, r.len()) };
        });
    }
}

impl Engine {
    /// Gives the memory of [`Builder::wrap`] back to the system (its buffers out of the
    /// residency set and released: a buffer the device has read keeps its pages in memory for
    /// as long as it lives), once no pass runs. No step that binds a wrap may run until
    /// [`Engine::take_back`].
    pub(crate) fn give_back(&self) {
        let _g = self.lock.lock().unwrap_or_else(|p| p.into_inner());
        let mut wraps = self.wraps.write().unwrap_or_else(|p| p.into_inner());
        let ws: Vec<Wrap> = wraps.iter_mut().filter_map(|w| w.2.take()).collect();
        unwrap(self.be, &ws);
    }

    /// Wraps the memory of [`Builder::wrap`] again after [`Engine::give_back`]: whether the
    /// device has all of it (else none).
    pub(crate) fn take_back(&self) -> bool {
        let _g = self.lock.lock().unwrap_or_else(|p| p.into_inner());
        let mut wraps = self.wraps.write().unwrap_or_else(|p| p.into_inner());
        for i in 0..wraps.len() {
            if wraps[i].2.is_none() {
                wraps[i].2 = wrap(self.be, wraps[i].0 as *const u8, wraps[i].1);
            }
            if wraps[i].2.is_none() {
                let ws: Vec<Wrap> = wraps.iter_mut().filter_map(|w| w.2.take()).collect();
                unwrap(self.be, &ws);
                return false;
            }
        }
        let ws: Vec<Wrap> = wraps.iter().filter_map(|w| w.2).collect();
        resident(self.be, &ws, true);
        true
    }

    /// Runs steps `range` on `rows` rows: `before` fills the pass's inputs, `host` computes
    /// the islands, `wants` says which [`Op::Cut`]s the pass takes, `after` reads the results.
    /// A failed command buffer without a recurrence can be run again once. The model
    /// keeps its inputs intact. A failed recurrence or a second failure loses the pass
    /// ([`crate::gpu::pass_lost`]) as some session state may already have advanced.
    pub(crate) fn run<R>(
        &self,
        range: std::ops::Range<usize>,
        pass: &Pass,
        before: impl FnOnce(&Arena),
        host: &mut dyn FnMut(u32, &Arena),
        wants: &dyn Fn(u32) -> bool,
        after: impl FnOnce(&Arena) -> R,
    ) -> R {
        let rows = pass.rows;
        assert!((1..=RMAX).contains(&rows));
        let _g = self.lock.lock().unwrap_or_else(|p| p.into_inner());
        let arena = Arena {
            base: self.f.contents(self.arena),
            bytes: self.arena_bytes,
            _e: std::marker::PhantomData,
        };
        before(&arena);
        let steps = &self.steps[range];
        // A part is a command buffer and an optional host island to
        // run beside it (Fork), or only a host island (Host or Cut).
        let mut parts: Vec<(&[Step], Option<u32>)> = Vec::new();
        let mut i = 0;
        while i < steps.len() {
            let (fork, at) = match steps[i].op {
                Op::Host(id) => {
                    parts.push((&[], Some(id)));
                    i += 1;
                    continue;
                }
                Op::Cut(id) => {
                    if wants(id) {
                        parts.push((&[], Some(id)));
                    }
                    i += 1;
                    continue;
                }
                Op::Join => {
                    i += 1;
                    continue;
                }
                Op::Fork(id) => (Some(id), i + 1),
                _ => (None, i),
            };
            let stops = |s: &Step| match s.op {
                Op::Host(_) | Op::Fork(_) => true,
                Op::Join => fork.is_some(),
                Op::Cut(id) => wants(id),
                _ => false,
            };
            let end = steps[at..].iter().position(stops).map_or(steps.len(), |p| at + p);
            let seg = &steps[at..end];
            if seg.iter().all(|s| matches!(s.op, Op::Cut(_) | Op::Join)) {
                if fork.is_some() {
                    parts.push((&[], fork));
                }
            } else {
                parts.push((seg, fork));
            }
            i = end;
        }
        {
            let pool = Commands::new(self.be, &self.f);
            let mut ready = None;
            for (i, &(seg, id)) in parts.iter().enumerate() {
                if let ([], Some(id)) = (seg, id) {
                    host(id, &arena);
                    continue;
                }
                let mut run = |retry| {
                    let _p = crate::prof::phase(18, "steps on the device: command buffers (encoded, run and waited for)");
                    let prepared = if retry { None } else { ready.take() };
                    let cb = std::iter::once_with(|| prepared.unwrap_or_else(|| self.prepare(&pool, seg, pass)));
                    let (ok, gpu) = super::decode::run_encoded_then(&pool, cb, |done| {
                        if done.is_some() || retry {
                            return;
                        }
                        if let Some(id) = id {
                            host(id, &arena);
                        }
                        // Encoding only binds addresses and constants. Host
                        // islands may still need to fill the next part's
                        // inputs. It cannot be committed until they finish.
                        if let Some(&(next, _)) = parts[i + 1..].iter().find(|(s, _)| !s.is_empty()) {
                            ready = Some(self.prepare(&pool, next, pass));
                        }
                    });
                    crate::prof::phase_add(19, "steps on the device: the device's time in them", gpu);
                    ok
                };
                // Retry only the device work. The host island ran once.
                // A recurrence may have advanced its state before failing.
                if !run(false) && (seg.iter().any(|s| matches!(s.op, Op::Gdp { .. })) || !run(true)) {
                    crate::gpu::pass_lost(
                        "a part of a Mistral 5 step failed (a second time when run again, where it could be: the recurrent states \
                         and the caches hold the part of the step before it)",
                    );
                }
            }
        }
        after(&arena)
    }

    fn prepare<'p>(&self, pool: &'p Commands<'_>, seg: &[Step], pass: &Pass) -> Encoded<'p> {
        pool.encode(|e| {
            let mut first = true;
            for s in seg {
                if matches!(s.op, Op::Cut(_) | Op::Join) {
                    continue;
                }
                if !first && !s.beside {
                    e.barrier();
                }
                first = false;
                self.encode(e, &s.op, pass);
            }
        })
    }

    fn encode(&self, e: &FastEnc, op: &Op, pass: &Pass) {
        let a = self.arena;
        let rows = pass.rows;
        match *op {
            Op::Read {
                x,
                w,
                norm,
                out,
                h,
                ns,
                eps,
            } => {
                #[repr(C)]
                struct P {
                    h: u32,
                    ns: u32,
                    xs: u32,
                    os: u32,
                    eps: f32,
                    _p: [u32; 3],
                }
                e.pipe(self.pipes[P_READ]);
                e.buf(a, x.at, 0);
                e.buf(self.consts, w, 1);
                e.buf(self.consts, norm, 2);
                e.buf(a, out.at, 3);
                e.bytes(
                    &P {
                        h: h as u32,
                        ns: ns as u32,
                        xs: x.n as u32,
                        os: out.n as u32,
                        eps,
                        _p: [0; 3],
                    },
                    4,
                );
                e.dispatch((1, rows), e.fit(1024, 32));
            }
            Op::Wr {
                xi,
                y,
                y2,
                c,
                xo,
                nr,
                norm,
                out,
                h,
                ns,
                eps,
            } => {
                #[repr(C)]
                struct P {
                    h: u32,
                    ns: u32,
                    xs: u32,
                    ys: u32,
                    has2: u32,
                    y2s: u32,
                    os: [u32; 2],
                    eps: f32,
                    _p: [u32; 3],
                }
                let z = y2.unwrap_or(y);
                e.pipe(self.pipes[P_WR]);
                e.buf(a, xi.at, 0);
                e.buf(a, y.at, 1);
                e.buf(a, z.at, 2);
                e.buf(self.consts, c, 3);
                e.buf(a, xo.at, 4);
                e.buf(self.consts, norm[0], 5);
                e.buf(a, out[0].at, 6);
                e.buf(self.consts, norm[1], 7);
                e.buf(a, out[1].at, 8);
                e.bytes(
                    &P {
                        h: h as u32,
                        ns: ns as u32,
                        xs: xi.n as u32,
                        ys: y.n as u32,
                        has2: y2.is_some() as u32,
                        y2s: z.n as u32,
                        os: [out[0].n as u32, out[1].n as u32],
                        eps,
                        _p: [0; 3],
                    },
                    9,
                );
                e.dispatch((nr, rows), e.fit(1024, 32));
            }
            Op::Mv { ref m, x, y, act } => {
                // (The clamp: one for every token.)
                let (mode, gate) = match act {
                    Some(at) => (MvMode::SqTanhClamp, (self.consts, at)),
                    None => (MvMode::Store, (a, 0)),
                };
                if rows == 1 {
                    encode_mv(e, m.pipe, m.nr, m.ks, &m.w, None, (a, x.at), (a, y.at), mode, gate);
                } else {
                    encode_mvk_t(e, m.k.pick(rows), &m.w, None, mode, rows, (a, x.at), (a, y.at), gate, (x.n, y.n, 0));
                }
            }
            Op::Router { w, x, out, h, ne } => {
                e.pipe(self.pipes[P_ROUTER]);
                e.buf(self.consts, w, 0);
                e.buf(a, x.at, 1);
                e.buf(a, out.at, 2);
                e.bytes(&[h as u32, ne as u32, x.n as u32, out.n as u32], 3);
                e.dispatch((ne, rows), 32);
            }
            Op::Route {
                logits,
                bias,
                sel,
                ne,
                k,
                scale,
                on_logits,
            } => {
                #[repr(C)]
                struct P {
                    ne: u32,
                    k: u32,
                    ls: u32,
                    ss: u32,
                    scale: f32,
                    on_logits: u32,
                    _p: [u32; 2],
                }
                e.pipe(self.pipes[P_ROUTE]);
                e.buf(a, logits.at, 0);
                e.buf(self.consts, bias, 1);
                e.buf(a, sel.at, 2);
                e.bytes(
                    &P {
                        ne: ne as u32,
                        k: k as u32,
                        ls: logits.n as u32,
                        ss: sel.n as u32,
                        scale,
                        on_logits: on_logits as u32,
                        _p: [0; 2],
                    },
                    3,
                );
                e.dispatch((1, rows), 32);
            }
            Op::Xp {
                base,
                tab,
                x,
                per_slot,
                y,
                sel,
                n_out,
                n_in,
                k,
                act,
            } => {
                let base = {
                    let w = self.wraps.read().unwrap_or_else(|p| p.into_inner());
                    base.map(|i| w[i].2.expect("a step on experts that were given back"))
                };
                let at = XpAt {
                    x: (a, x.at),
                    y: (a, y.at),
                    sel: (a, sel.at),
                    xrs: x.n,
                    yrs: y.n,
                    ss: sel.n,
                };
                self.enc_xp(e, base, tab, &at, per_slot, (n_out, n_in, k), act, rows);
            }
            Op::XSum {
                o,
                sel,
                norm,
                y,
                l,
                k,
                eps,
            } => {
                let at = XpAt {
                    x: (a, o.at),
                    y: (a, y.at),
                    sel: (a, sel.at),
                    xrs: o.n,
                    yrs: y.n,
                    ss: sel.n,
                };
                self.enc_xsum(e, &at, norm, (l, k), eps, rows);
            }
            Op::Gdp { ord, p, z, ref d } => {
                #[repr(C)]
                struct P {
                    dims: [u32; 8],
                    at: [u32; 7],
                    stride: [u32; 7],
                    consts: [u32; 4],
                    update_major: u32,
                    has_min: u32,
                    decay_min: f32,
                    eps: f32,
                    qs: f32,
                    _p: u32,
                }
                let ch = d.nh * (d.dk + d.r * (d.dk + d.dv));
                let fl = |t: Tb| (t.at / 4) as u32;
                // The compact Nano kernel assigns one place to each
                // thread. Use the general layout wherever a thread may
                // have to handle more than one.
                let nano = (d.dk, d.dv, d.r, d.kn) == (128, 64, 3, 4) && self.be.max_threads(self.pipes[P_GDP_NANO]) >= 64 * 16;
                e.pipe(self.pipes[if nano { P_GDP_NANO } else { P_GDP }]);
                e.buf(a, 0, 2);
                e.buf(self.consts, 0, 3);
                // One run of the session's tokens, or a token of each session.
                let runs = if pass.seq { 1 } else { rows };
                for i in 0..runs {
                    let (conv, state) = pass.states[i][ord];
                    e.buf(conv.0, conv.1, 0);
                    e.buf(state.0, state.1, 1);
                    e.bytes(
                        &P {
                            dims: [d.nh, d.r, d.dk, d.dv, d.kn, ch, if pass.seq { rows } else { 1 }, i].map(|v| v as u32),
                            at: [fl(p[0]), fl(p[1]), fl(p[2]), fl(p[3]), fl(p[4]), fl(p[5]), fl(z)],
                            stride: [p[0].n, p[1].n, p[2].n, p[3].n, p[4].n, p[5].n, z.n].map(|v| v as u32),
                            consts: [d.conv_w, d.a, d.dt_bias, d.norm].map(|v| (v / 4) as u32),
                            update_major: d.update_major as u32,
                            has_min: d.decay_min.is_some() as u32,
                            decay_min: d.decay_min.unwrap_or(0.0),
                            eps: d.eps,
                            qs: (d.dk as f32).powf(-0.5),
                            _p: 0,
                        },
                        4,
                    );
                    e.dispatch((d.nh, 1), e.fit_pow2(d.dv * 16, d.dv));
                }
            }
            Op::Host(_) | Op::Fork(_) | Op::Join | Op::Cut(_) => unreachable!("an island inside a command buffer"),
        }
    }
}

impl Engine {
    /// [`Op::Xp`] on `rows` rows: `dims` is (`n_out`, `n_in`, experts a row).
    #[allow(clippy::too_many_arguments)]
    fn enc_xp(
        &self,
        e: &FastEnc,
        base: [Wrap; 2],
        tab: usize,
        at: &XpAt,
        per_slot: bool,
        dims: (usize, usize, usize),
        act: Option<f32>,
        rows: usize,
    ) {
        #[repr(C)]
        struct P {
            n_out: u32,
            n_in: u32,
            xs: u32,
            xrs: u32,
            yrs: u32,
            ss: u32,
            clamp: f32,
            inv: f32,
            act: u32,
            nr: u32,
            _p: [u32; 2],
        }
        let (n_out, n_in, k) = dims;
        let clamp = act.unwrap_or(1.0);
        // (About four blocks of 32 values a lane.)
        let nr = (4 / (n_in / 32).div_ceil(32).max(1)).clamp(1, 4);
        e.pipe(self.pipes[P_XP]);
        e.buf(base[0].0, base[0].1, 0);
        e.buf(base[1].0, base[1].1, 6);
        e.buf(self.consts, tab, 1);
        e.buf(at.x.0, at.x.1, 2);
        e.buf(at.y.0, at.y.1, 3);
        e.buf(at.sel.0, at.sel.1, 4);
        e.bytes(
            &P {
                n_out: n_out as u32,
                n_in: n_in as u32,
                xs: if per_slot { n_in as u32 } else { 0 },
                xrs: at.xrs as u32,
                yrs: at.yrs as u32,
                ss: at.ss as u32,
                clamp,
                inv: 1.0 / clamp,
                act: act.is_some() as u32,
                nr: nr as u32,
                _p: [0; 2],
            },
            5,
        );
        e.dispatch3((n_out.div_ceil(nr), k, rows), 32);
    }

    /// The experts' products of a prompt's pass (`m5_xpg`): `items` (buffer, offset, count)
    /// of [`ITEM`] uints each, `dims` (`n_out`, `n_in`), `at.ss` unused.
    #[allow(clippy::too_many_arguments)]
    fn enc_xpg(
        &self,
        e: &FastEnc,
        base: [Wrap; 2],
        tab: usize,
        at: &XpAt,
        per_slot: bool,
        dims: (usize, usize),
        act: Option<f32>,
        items: usize,
        mma: bool,
    ) {
        #[repr(C)]
        struct P {
            n_out: u32,
            n_in: u32,
            xs: u32,
            xrs: u32,
            yrs: u32,
            is: u32,
            clamp: f32,
            inv: f32,
            act: u32,
            nr: u32,
            mma: u32,
            _p: u32,
        }
        let (n_out, n_in) = dims;
        let clamp = act.unwrap_or(1.0);
        // (A thread about a thousand weights, times the pairs of its item.)
        let nr = (1024 / n_in).clamp(1, 8);
        e.pipe(self.pipes[P_XPG]);
        e.buf(base[0].0, base[0].1, 0);
        e.buf(base[1].0, base[1].1, 6);
        e.buf(self.consts, tab, 1);
        e.buf(at.x.0, at.x.1, 2);
        e.buf(at.y.0, at.y.1, 3);
        e.buf(at.sel.0, at.sel.1, 4);
        e.bytes(
            &P {
                n_out: n_out as u32,
                n_in: n_in as u32,
                xs: if per_slot { n_in as u32 } else { 0 },
                xrs: at.xrs as u32,
                yrs: at.yrs as u32,
                is: ITEM as u32,
                clamp,
                inv: 1.0 / clamp,
                act: act.is_some() as u32,
                nr: nr as u32,
                mma: mma as u32,
                _p: 0,
            },
            5,
        );
        let rows = if mma { 8 } else { 32 * nr };
        e.dispatch((n_out.div_ceil(rows), items), 32);
    }

    /// [`Op::XSum`] on `rows` rows (`at.x` the experts' outputs): `dims` is (`l`, experts a row).
    fn enc_xsum(&self, e: &FastEnc, at: &XpAt, norm: usize, dims: (usize, usize), eps: f32, rows: usize) {
        #[repr(C)]
        struct P {
            l: u32,
            k: u32,
            os: u32,
            ys: u32,
            ss: u32,
            eps: f32,
            _p: [u32; 2],
        }
        e.pipe(self.pipes[P_XSUM]);
        e.buf(at.x.0, at.x.1, 0);
        e.buf(at.sel.0, at.sel.1, 1);
        e.buf(self.consts, norm, 2);
        e.buf(at.y.0, at.y.1, 3);
        e.bytes(
            &P {
                l: dims.0 as u32,
                k: dims.1 as u32,
                os: at.xrs as u32,
                ys: at.yrs as u32,
                ss: at.ss as u32,
                eps,
                _p: [0; 2],
            },
            4,
        );
        e.dispatch((1, rows), e.fit(1024, 32));
    }

    /// A mixture's routed experts on the `t` tokens of a prompt's pass: `lat` (`[t, l]`) through each token's experts (`sel`: `[t, 2 k]`, a
    /// token's experts in the order of the file, then their weights' bits), their weighted
    /// sum RMS-normed into `y` (`[t, l]`). A token is computed alone, as in a step, so its
    /// result does not depend on the pass it is in; it is a rounding away from its step's (the
    /// products' kernel, `m5_xpg`, reads an expert once for several of the tokens that chose
    /// it and adds a row's blocks in another order). [`PROMPT_ROWS`] tokens a command buffer,
    /// run again once where the device fails it; false, with `y` not to be used, where the
    /// experts were given back or the device failed twice.
    pub(crate) fn experts(&self, mx: &Mix, lat: &[f32], sel: &[u32], t: usize, y: &mut [f32]) -> bool {
        let (f, l, k) = (mx.f, mx.l, mx.k);
        assert!(lat.len() == t * l && sel.len() == t * 2 * k && y.len() == t * l && l.is_multiple_of(64) && f.is_multiple_of(64));
        let wraps = self.wraps.read().unwrap_or_else(|p| p.into_inner());
        let (Some(b0), Some(b1)) = (wraps[mx.base[0]].2, wraps[mx.base[1]].2) else {
            return false;
        };
        let cap = t.min(PROMPT_ROWS);
        // The scratch buffer: the inputs, the chosen experts, the activations, the experts'
        // outputs, the result.
        let o_sel = 4 * cap * l;
        let o_it = (o_sel + 4 * cap * 2 * k).next_multiple_of(256);
        let o_a = (o_it + 4 * cap * k * ITEM).next_multiple_of(256);
        let o_o = o_a + 4 * cap * k * f;
        let o_y = o_o + 4 * cap * k * l;
        let bytes = o_y + 4 * cap * l;
        let mut scratch = self.scratch.lock().unwrap_or_else(|p| p.into_inner());
        if scratch.is_none_or(|s| s.1 < bytes) {
            if let Some((id, _)) = scratch.take() {
                release(self.be, id);
            }
            let Some(id) = new_buf(self.be, bytes) else { return false };
            *scratch = Some((id, bytes));
        }
        let buf = scratch.expect("made above").0;
        let base = self.f.contents(buf);
        let mut next = vec![0; mx.ne];
        let mut items = Vec::new();
        let mut r0 = 0;
        while r0 < t {
            let n = (t - r0).min(cap);
            if expert_items(&sel[r0 * 2 * k..(r0 + n) * 2 * k], k, &mut next, &mut items).is_none() {
                return false;
            }
            let ni = items.len();
            // Count the actual groups of up to eight pairs. On Nano even
            // a short prompt can fill many groups for popular experts.
            // Below three pairs per group the extra threadgroups mostly
            // sit idle (m5_xpg keeps groups of fewer than five scalar).
            let mma = n >= 5 && n * k >= 3 * ni && super::decode::mma_chains(self.be);
            // SAFETY: the buffer holds `cap` rows of each part (sized above), n <= cap, and
            // at most n k items.
            unsafe {
                std::ptr::copy_nonoverlapping(lat[r0 * l..].as_ptr(), base as *mut f32, n * l);
                std::ptr::copy_nonoverlapping(sel[r0 * 2 * k..].as_ptr(), base.add(o_sel) as *mut u32, n * 2 * k);
                std::ptr::copy_nonoverlapping(items.as_ptr(), base.add(o_it).cast(), ni);
            }
            let encode = |e: &FastEnc| {
                let a1 = XpAt {
                    x: (buf, 0),
                    y: (buf, o_a),
                    sel: (buf, o_it),
                    xrs: l,
                    yrs: k * f,
                    ss: 0,
                };
                self.enc_xpg(e, [b0, b1], mx.tabs[0], &a1, false, (f, l), Some(mx.clamp), ni, mma);
                e.barrier();
                let a2 = XpAt {
                    x: (buf, o_a),
                    y: (buf, o_o),
                    sel: (buf, o_it),
                    xrs: k * f,
                    yrs: k * l,
                    ss: 0,
                };
                self.enc_xpg(e, [b0, b1], mx.tabs[1], &a2, true, (l, f), None, ni, mma);
                e.barrier();
                let a3 = XpAt {
                    x: (buf, o_o),
                    y: (buf, o_y),
                    sel: (buf, o_sel),
                    xrs: k * l,
                    yrs: l,
                    ss: 2 * k,
                };
                self.enc_xsum(e, &a3, mx.norm, (l, k), mx.eps, n);
            };
            let run = || run_concurrent_then(self.be, &self.f, &[std::ops::Range { start: 0, end: 1 }], |e, _| encode(e), |_| {}).0;
            if !run() && !run() {
                return false;
            }
            // SAFETY: as above.
            unsafe { std::ptr::copy_nonoverlapping(base.add(o_y) as *const f32, y[r0 * l..].as_mut_ptr(), n * l) };
            r0 += n;
        }
        true
    }
}

/// A pass ran on the device and gave `rows` ([`super::decode::pass_ran`]: counted, and made
/// wrong where a fault is injected).
pub(crate) fn pass_ran(rows: &mut [f32]) {
    super::decode::pass_ran(rows);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::PageVec;

    #[test]
    fn arena_row_ranges_leave_padding_intact() {
        for n in [1, 33, 64] {
            let mut data = vec![-1f32; 64 * (RMAX + 2)];
            let a = Arena {
                base: data.as_mut_ptr().cast(),
                bytes: data.len() * 4,
                _e: std::marker::PhantomData,
            };
            let tb = Tb { at: 256, n: 64 };
            let values: Vec<_> = (0..n * RMAX).map(|i| i as f32 + 0.5).collect();
            a.put(tb, n, &values);
            for start in 0..=RMAX {
                for end in start..=RMAX {
                    assert_eq!(a.get_rows(tb, start, end - start, n), values[start * n..end * n]);
                }
            }
            // Interleaved records can append individual rows, and
            // replay can restore a subrange directly from a record.
            let mut saved = Vec::new();
            for i in (0..RMAX).rev() {
                a.append(tb, i, 1, n, &mut saved);
            }
            a.zero(tb, RMAX, n);
            a.put_at(tb, 2, n, &saved[..3 * n]);
            let got = a.get(tb, RMAX, n);
            assert_eq!(&got[2 * n..5 * n], &saved[..3 * n]);
            assert_eq!(&got[2 * n..3 * n], &values[(RMAX - 1) * n..]);
            assert!(got[..2 * n].iter().chain(&got[5 * n..]).all(|&x| x.to_bits() == 0));
            for (i, row) in data.as_chunks::<64>().0.iter().enumerate() {
                let first = if i == 0 || i > RMAX { 0 } else { n };
                assert!(row[first..].iter().all(|&x| x == -1.0));
            }
        }
    }

    #[test]
    #[should_panic]
    fn arena_rejects_incomplete_rows_before_copying() {
        let mut data = vec![0f32; 64 * RMAX];
        let a = Arena {
            base: data.as_mut_ptr().cast(),
            bytes: data.len() * 4,
            _e: std::marker::PhantomData,
        };
        a.put(Tb { at: 0, n: 64 }, 8, &[1.0; 9]);
    }

    fn lcg(s: &mut u64) -> f32 {
        *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((*s >> 40) as f32 / (1u64 << 24) as f32) - 0.5
    }

    fn rnd(n: usize, scale: f32, s: &mut u64) -> Vec<f32> {
        (0..n).map(|_| lcg(s) * scale).collect()
    }

    fn close(got: &[f32], want: &[f32], tol: f32, what: &str) {
        assert_eq!(got.len(), want.len(), "{what}");
        let scale = want.iter().fold(1e-6f32, |a, b| a.max(b.abs()));
        for (i, (g, w)) in got.iter().zip(want).enumerate() {
            assert!((g - w).abs() <= tol * scale, "{what} at {i}: {g} vs {w} (values up to {scale})");
        }
    }

    /// Runs `steps` on rows `0..rows` of `ins` and returns `out`'s rows, then checks that
    /// every row of a pass of several is the row computed alone, bit for bit.
    fn rows_alone(eng: &Engine, ins: &[(Tb, usize, &[f32])], out: (Tb, usize), what: &str) -> Vec<f32> {
        let run = |from: usize, rows: usize| {
            eng.run(
                0..eng.steps.len(),
                &Pass {
                    rows,
                    seq: false,
                    states: &[],
                },
                |a| {
                    for &(tb, n, v) in ins {
                        a.put(tb, n, &v[from * n..(from + rows) * n]);
                    }
                },
                &mut |_, _| {},
                &|_| false,
                |a| a.get(out.0, rows, out.1),
            )
        };
        let all = run(0, RMAX);
        for rows in [1usize, 2, 3, 5, 7] {
            for from in [0, RMAX - rows] {
                let part = run(from, rows);
                let want = &all[from * out.1..(from + rows) * out.1];
                assert!(
                    part.iter().zip(want).all(|(a, b)| a.to_bits() == b.to_bits()),
                    "{what}: {rows} rows from {from} are not the bits of the same rows in a pass of {RMAX}"
                );
            }
        }
        all
    }

    fn act(v: f32, clamp: f32) -> f32 {
        let r = clamp * (v.max(0.0) / clamp).tanh();
        r * r
    }

    /// The decoded values of an MXFP4 row (`n` values).
    fn mxfp4_row(codes: &[u8], scales: &[u8], n: usize) -> Vec<f32> {
        (0..n)
            .map(|i| {
                let c = (codes[i / 2] >> (4 * (i % 2))) & 15;
                crate::ggml::e8m0_half(scales[i / 32]) * crate::ggml::tables::KVALUES_MXFP4[c as usize] as f32
            })
            .collect()
    }

    /// A prepared command buffer must wait for all preceding host islands,
    /// including an optional cut, to supply its input before being committed.
    #[test]
    fn mistral5_host_islands_fill_prepared_inputs_in_order() {
        let Ok(be) = MetalBackend::new() else { return };
        let mut b = Builder::new(Box::leak(Box::new(be))).unwrap();
        let (x, y, side, out) = (b.buf(64), b.buf(64), b.buf(64), b.buf(64));
        let (w, norm) = (b.consts(&[1.0]), b.consts(&[1.0; 64]));
        let read = |x, out| Op::Read {
            x,
            out,
            w,
            norm,
            h: 64,
            ns: 1,
            eps: 0.0,
        };
        let steps = [
            read(x, y),
            Op::Host(1),
            Op::Fork(2),
            read(x, y),
            Op::Join,
            Op::Cut(3),
            read(side, out),
        ];
        let eng = b.finish(steps.into_iter().map(|op| Step { op, beside: false }).collect()).unwrap();
        for cut in [false, true] {
            let mut ids = Vec::new();
            let got = eng.run(
                0..eng.steps.len(),
                &Pass {
                    rows: 1,
                    seq: false,
                    states: &[],
                },
                |a| {
                    a.put(x, 64, &[1.0; 64]);
                    a.put(side, 64, &[1.0; 64]);
                },
                &mut |id, a| {
                    ids.push(id);
                    match id {
                        1 => {
                            assert_eq!(a.get(y, 1, 64), [1.0; 64]);
                            a.put(x, 64, &[-1.0; 64]);
                        }
                        2 => a.put(side, 64, &[-1.0; 64]),
                        3 => {
                            assert_eq!(a.get(y, 1, 64), [-1.0; 64]);
                            a.put(side, 64, &[1.0; 64]);
                        }
                        _ => unreachable!(),
                    }
                },
                &|_| cut,
                |a| a.get(out, 1, 64),
            );
            assert_eq!(ids, if cut { &[1, 2, 3][..] } else { &[1, 2][..] });
            assert_eq!(got, [if cut { 1.0 } else { -1.0 }; 64]);
        }
    }

    /// Every kernel of the family against the host's arithmetic, each row of a pass the row
    /// computed alone.
    #[test]
    fn mistral5_step_kernels_match_the_host() {
        let Ok(be) = MetalBackend::new() else { return };
        let be: &'static MetalBackend = Box::leak(Box::new(be));
        let mut seed = 11u64;
        let s = &mut seed;

        // The read and the write of the streams.
        for (h, ns) in [(64usize, 3usize), (3072, 3), (100, 1), (4096, 8)] {
            let mut b = Builder::new(be).unwrap();
            let (x, out) = (b.buf(ns * h), b.buf(h));
            let (w, norm) = (rnd(ns, 2.0, s), rnd(h, 2.0, s));
            let (wc, nc) = (b.consts(&w), b.consts(&norm));
            let eng = b
                .finish(vec![Step {
                    op: Op::Read {
                        x,
                        w: wc,
                        norm: nc,
                        out,
                        h,
                        ns,
                        eps: 1e-5,
                    },
                    beside: false,
                }])
                .unwrap();
            let xs = rnd(RMAX * ns * h, 3.0, s);
            let got = rows_alone(&eng, &[(x, ns * h, &xs)], (out, h), "read");
            let mut want = vec![0f32; RMAX * h];
            for (xr, o) in xs.chunks(ns * h).zip(want.chunks_mut(h)) {
                for (sx, &ws) in xr.chunks(h).zip(&w) {
                    for (o, x) in o.iter_mut().zip(sx) {
                        *o += ws * x;
                    }
                }
                crate::kernels::rmsnorm_f32w_inplace(o, &norm, 1e-5);
            }
            close(&got, &want, 2e-5, "read");
        }

        // A write and the reads after it as one kernel: the host's bits for the streams, and
        // for the reads the bits of the read's own kernel on them.
        for (h, ns, nr, two) in [
            (64usize, 3usize, 1usize, false),
            (3072, 3, 2, true),
            (100, 1, 2, false),
            (4096, 8, 1, true),
        ] {
            let mut b = Builder::new(be).unwrap();
            let (xi, y, y2) = (b.buf(ns * h), b.buf(h), b.buf(h));
            let (xo, o0, o1, p0, p1) = (b.buf(ns * h), b.buf(h), b.buf(h), b.buf(h), b.buf(h));
            let (kw, w0, w1) = (rnd(2 * ns, 2.0, s), rnd(ns, 2.0, s), rnd(ns, 2.0, s));
            let (n0, n1) = (rnd(h, 2.0, s), rnd(h, 2.0, s));
            let all: Vec<f32> = kw.iter().chain(&w0).chain(&w1).copied().collect();
            let (c, cw0, cw1) = (b.consts(&all), b.consts(&w0), b.consts(&w1));
            let (cn0, cn1) = (b.consts(&n0), b.consts(&n1));
            let y2 = two.then_some(y2);
            let read = |w, norm, out, beside| Step {
                op: Op::Read {
                    x: xo,
                    w,
                    norm,
                    out,
                    h,
                    ns,
                    eps: 1e-5,
                },
                beside,
            };
            let eng = b
                .finish(vec![
                    Step {
                        op: Op::Wr {
                            xi,
                            y,
                            y2,
                            c,
                            xo,
                            nr,
                            norm: [cn0, cn1],
                            out: [o0, o1],
                            h,
                            ns,
                            eps: 1e-5,
                        },
                        beside: false,
                    },
                    read(cw0, cn0, p0, false),
                    read(cw1, cn1, p1, true),
                ])
                .unwrap();
            let (xs, ys, y2s) = (rnd(RMAX * ns * h, 3.0, s), rnd(RMAX * h, 3.0, s), rnd(RMAX * h, 3.0, s));
            let mut ins: Vec<(Tb, usize, &[f32])> = vec![(xi, ns * h, &xs), (y, h, &ys)];
            if let Some(y2) = y2 {
                ins.push((y2, h, &y2s));
            }
            let same = |a: &[f32], b: &[f32]| a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits());
            let what = format!("write and {nr} reads ({h} x {ns})");
            let got = rows_alone(&eng, &ins, (xo, ns * h), &what);
            let want: Vec<f32> = (0..RMAX * ns * h)
                .map(|j| {
                    let (row, st, i) = (j / (ns * h), j / h % ns, j % h);
                    let u = ys[row * h + i] + if two { y2s[row * h + i] } else { 0.0 };
                    kw[st] * xs[j] + kw[ns + st] * u
                })
                .collect();
            assert!(same(&got, &want), "{what}: the streams are not the host's bits");
            let got = rows_alone(&eng, &ins, (o0, h), &what);
            assert!(same(&got, &rows_alone(&eng, &ins, (p0, h), &what)), "{what}: the first read");
            if nr == 2 {
                let got = rows_alone(&eng, &ins, (o1, h), &what);
                assert!(same(&got, &rows_alone(&eng, &ins, (p1, h), &what)), "{what}: the second read");
            }
        }

        // The router and the routes.
        for (h, ne, k, on_logits) in [
            (64usize, 16usize, 4usize, false),
            (3072, 512, 10, false),
            (1024, 1000, 16, true),
            (68, 33, 1, false),
        ] {
            let mut b = Builder::new(be).unwrap();
            let (x, lg, sel) = (b.buf(h), b.buf(ne), b.buf(2 * k));
            let w: Vec<f32> = (0..ne * h).map(|_| lcg(s)).collect();
            // (Biases that decide some choices, and equal scores to break by index.)
            let mut bias = rnd(ne, 0.2, s);
            // The first row has more equal winners than slots. Exercise
            // ties across lanes and between entries in the same lane.
            for b in bias.iter_mut().step_by((ne / (k + 1)).max(1)) {
                *b = 0.3;
            }
            let bc = b.consts(&bias);
            let wr = b.consts(&w);
            let eng = b
                .finish(vec![
                    Step {
                        op: Op::Router { w: wr, x, out: lg, h, ne },
                        beside: false,
                    },
                    Step {
                        op: Op::Route {
                            logits: lg,
                            bias: bc,
                            sel,
                            ne,
                            k,
                            scale: 2.5,
                            on_logits,
                        },
                        beside: false,
                    },
                ])
                .unwrap();
            let mut xs = rnd(RMAX * h, 0.5, s);
            xs[..h].fill(0.0);
            let logits = rows_alone(&eng, &[(x, h, &xs)], (lg, ne), "router");
            let mut want = vec![0f32; RMAX * ne];
            crate::moe::router_logits(&w[..ne * h], &xs, h, RMAX, &mut want);
            close(&logits, &want, 2e-5, "router");
            let got = rows_alone(&eng, &[(x, h, &xs)], (sel, 2 * k), "route");
            for (row, (g, lg)) in got.chunks(2 * k).zip(logits.chunks(ne)).enumerate() {
                // The host's routes from the device's logits, in the order of the file.
                let mut r = if on_logits {
                    let sg: Vec<f32> = lg.iter().map(|&l| 1.0 / (1.0 + (-l).exp())).collect();
                    let mut idx: Vec<usize> = (0..ne).collect();
                    idx.sort_by(|&a, &b| (lg[b] + bias[b]).total_cmp(&(lg[a] + bias[a])).then(a.cmp(&b)));
                    idx.truncate(k);
                    let sum: f32 = idx.iter().map(|&i| sg[i]).sum();
                    idx.into_iter().map(|i| (i, sg[i] / sum * 2.5)).collect::<Vec<_>>()
                } else {
                    crate::moe::route_sigmoid(lg, &bias, k, 2.5)
                };
                r.sort_by_key(|e| e.0);
                let ids: Vec<usize> = g[..k].iter().map(|v| v.to_bits() as usize).collect();
                assert_eq!(
                    ids,
                    r.iter().map(|e| e.0).collect::<Vec<_>>(),
                    "routes of row {row} ({ne} experts, {k} chosen)"
                );
                close(&g[k..], &r.iter().map(|e| e.1).collect::<Vec<_>>(), 1e-5, "route weights");
            }
        }

        // The experts in place, their sum and norm.
        for (f, l, ne, k) in [(128usize, 64usize, 6usize, 3usize), (4096, 768, 12, 10), (96, 32, 5, 5)] {
            let mut b = Builder::new(be).unwrap();
            let (lat, sel, ea, eo, y) = (b.buf(l), b.buf(2 * k), b.buf(k * f), b.buf(k * l), b.buf(l));
            let bytes = |n: usize, s: &mut u64, scale: bool| {
                let mut v = PageVec::<u8>::zeroed(n.next_multiple_of(16384));
                for x in v.iter_mut().take(n) {
                    let r = ((lcg(s) + 0.5) * 256.0) as u32;
                    *x = if scale { 118 + (r % 12) as u8 } else { r as u8 };
                }
                v
            };
            let (c1, s1) = (bytes(ne * f * l / 2, s, false), bytes(ne * f * l / 32, s, true));
            let (c2, s2) = (bytes(ne * f * l / 2, s, false), bytes(ne * f * l / 32, s, true));
            let norm = rnd(l, 2.0, s);
            let nc = b.consts(&norm);
            // (One buffer for the four tensors, each expert's parts found through the table,
            // as the tensors of a file are: here the second matrices first, experts reversed.)
            let (nc_, ns_) = (f * l / 2, f * l / 32);
            let mut all = PageVec::<u8>::zeroed((2 * ne * (nc_ + ns_) + 64).next_multiple_of(16384));
            let (mut t1, mut t2) = (vec![0u64; 2 * ne], vec![0u64; 2 * ne]);
            let mut at = 64;
            for e in (0..ne).rev() {
                for (tab, cs, ss) in [(&mut t2, &c2, &s2), (&mut t1, &c1, &s1)] {
                    all[at..at + ns_].copy_from_slice(&ss[e * ns_..(e + 1) * ns_]);
                    tab[2 * e + 1] = at as u64;
                    at += ns_;
                    all[at..at + nc_].copy_from_slice(&cs[e * nc_..(e + 1) * nc_]);
                    tab[2 * e] = at as u64;
                    at += nc_;
                }
            }
            // (And the experts of odd index in a second buffer, as a mixture over two files.)
            let mut other = PageVec::<u8>::zeroed(all.len());
            let two = f == 128;
            if two {
                for e in (1..ne).step_by(2) {
                    for (tab, n) in [(&mut t1, nc_), (&mut t2, nc_)] {
                        for (j, n) in [(2 * e, n), (2 * e + 1, ns_)] {
                            let from = tab[j] as usize;
                            other[from..from + n].copy_from_slice(&all[from..from + n]);
                            all[from..from + n].fill(0);
                            tab[j] |= 1 << 63;
                        }
                    }
                }
            }
            let first = b.wrap(all.as_ptr(), at).unwrap();
            let base = if two {
                [first, b.wrap(other.as_ptr(), at).unwrap()]
            } else {
                [first, first]
            };
            let (t1, t2) = (b.offsets(&t1), b.offsets(&t2));
            let steps = vec![
                Step {
                    op: Op::Xp {
                        base,
                        tab: t1,
                        x: lat,
                        per_slot: false,
                        y: ea,
                        sel,
                        n_out: f,
                        n_in: l,
                        k,
                        act: Some(6.0),
                    },
                    beside: false,
                },
                Step {
                    op: Op::Xp {
                        base,
                        tab: t2,
                        x: ea,
                        per_slot: true,
                        y: eo,
                        sel,
                        n_out: l,
                        n_in: f,
                        k,
                        act: None,
                    },
                    beside: false,
                },
                Step {
                    op: Op::XSum {
                        o: eo,
                        sel,
                        norm: nc,
                        y,
                        l,
                        k,
                        eps: 1e-5,
                    },
                    beside: false,
                },
            ];
            let eng = b.finish(steps).unwrap();
            let xs = rnd(RMAX * l, 2.0, s);
            // Each row's experts (ascending) and weights, as the routing kernel writes them.
            let mut routes = Vec::new();
            let mut sels = Vec::new();
            for row in 0..RMAX {
                let ids: Vec<usize> = (0..k).map(|j| (row + j * (ne / k).max(1)) % ne).collect();
                let mut ids = if k == ne { (0..ne).collect() } else { ids };
                ids.sort_unstable();
                ids.dedup();
                assert_eq!(ids.len(), k);
                let ws = rnd(k, 1.0, s);
                sels.extend(ids.iter().map(|&e| f32::from_bits(e as u32)));
                sels.extend(&ws);
                routes.push((ids, ws));
            }
            let got = rows_alone(&eng, &[(lat, l, &xs), (sel, 2 * k, &sels)], (y, l), "experts");
            let mut want = vec![0f32; RMAX * l];
            for ((ids, ws), (x, o)) in routes.iter().zip(xs.chunks(l).zip(want.chunks_mut(l))) {
                for (&e, &wt) in ids.iter().zip(ws) {
                    let a: Vec<f32> = (0..f)
                        .map(|r| {
                            let at = e * f + r;
                            let row = mxfp4_row(&c1[at * l / 2..], &s1[at * l / 32..], l);
                            act(row.iter().zip(x).map(|(a, b)| a * b).sum::<f32>(), 6.0)
                        })
                        .collect();
                    for (r, o) in o.iter_mut().enumerate() {
                        let at = e * l + r;
                        let row = mxfp4_row(&c2[at * f / 2..], &s2[at * f / 32..], f);
                        *o += wt * row.iter().zip(&a).map(|(a, b)| a * b).sum::<f32>();
                    }
                }
                crate::kernels::rmsnorm_f32w_inplace(o, &norm, 1e-5);
            }
            close(&got, &want, 1e-3, "experts");

            // A one-hot input to the second projection picks out the exact
            // MXFP4 weight. Vary the column within each packed group and
            // include the last block of Nano's long rows.
            let mut unit = vec![0f32; RMAX * k * f];
            for (i, x) in unit.chunks_mut(f).enumerate() {
                x[f - 1 - i % f] = 1.0;
            }
            let got = eng.run(
                1..2,
                &Pass {
                    rows: RMAX,
                    seq: false,
                    states: &[],
                },
                |a| {
                    a.put(ea, k * f, &unit);
                    a.put(sel, 2 * k, &sels);
                },
                &mut |_, _| {},
                &|_| false,
                |a| a.get(eo, RMAX, k * l),
            );
            for (i, out) in got.chunks(l).enumerate() {
                let expert = routes[i / k].0[i % k];
                let col = f - 1 - i % f;
                for (r, v) in out.iter().enumerate() {
                    let j = (expert * l + r) * f + col;
                    let code = (c2[j / 2] >> (4 * (j % 2))) & 15;
                    let w = crate::ggml::tables::KVALUES_MXFP4[code as usize] as f32 * crate::ggml::e8m0_half(s2[j / 32]);
                    assert_eq!(v.to_bits(), w.to_bits(), "expert {expert}, row {r}, column {col}");
                }
            }
        }
    }

    #[test]
    fn prompt_expert_items_keep_token_order_and_handle_tails() {
        let mut next = [0; 5];
        let mut items = Vec::new();
        let mut sel = Vec::new();
        for i in 0..PAIRS + 1 {
            // Expert 2 is in every row, alternating between slots.
            let ids = if i % 2 == 0 { [2, 4] } else { [0, 2] };
            sel.extend([ids[0], ids[1], u32::MAX, u32::MAX]);
        }
        expert_items(&sel, 2, &mut next, &mut items).unwrap();
        assert_eq!(items.len(), 4);
        assert_eq!(items.iter().map(|item| item[0]).collect::<Vec<_>>(), [0, 2, 2, 4]);
        assert_eq!(items[1][1], PAIRS as u32);
        assert_eq!(items[2][1], 1);
        for i in 0..=PAIRS {
            let at = 2 + 2 * (i % PAIRS);
            assert_eq!(&items[1 + i / PAIRS][at..at + 2], [i as u32, i as u32 % 2]);
        }
        // Reuse for the final, shorter chunk of a pass.
        expert_items(&sel[..4], 2, &mut next, &mut items).unwrap();
        assert_eq!(items.len(), 2);
        assert_eq!(items[0][..4], [2, 1, 0, 0]);
        assert_eq!(items[1][..4], [4, 1, 0, 1]);
        assert!(items[0][4..].iter().all(|&v| v == 0));
        assert!(expert_items(&[5, 0], 1, &mut next, &mut items).is_none());
    }

    /// The routed experts of a prompt's pass ([`Engine::experts`]: more tokens than a command
    /// buffer of it takes) are the steps' ([`Op::Xp`] and [`Op::XSum`] on the rows of the
    /// arena) within rounding, and a token's the same bits whatever the pass it is in; given
    /// back, the call says so.
    #[test]
    fn mistral5_prompt_experts_are_the_steps() {
        let Ok(be) = MetalBackend::new() else { return };
        let be: &'static MetalBackend = Box::leak(Box::new(be));
        let mut seed = 11u64;
        let s = &mut seed;
        let (f, l, ne, k) = (320usize, 128usize, 12usize, 10usize);
        let (nc, nsc) = (f * l / 2, f * l / 32);
        let mut bytes = PageVec::<u8>::zeroed(2 * ne * (nc + nsc));
        let (mut t1, mut t2) = (vec![0u64; 2 * ne], vec![0u64; 2 * ne]);
        let mut at = 0;
        for e in 0..ne {
            for tab in [&mut t1, &mut t2] {
                for (j, n, scale) in [(2 * e + 1, nsc, true), (2 * e, nc, false)] {
                    for x in &mut bytes[at..at + n] {
                        let r = ((lcg(s) + 0.5) * 256.0) as u32;
                        *x = if scale { 118 + (r % 12) as u8 } else { r as u8 };
                    }
                    tab[j] = at as u64;
                    at += n;
                }
            }
        }
        let mut b = Builder::new(be).unwrap();
        let (lat, sel, ea, eo, y) = (b.buf(l), b.buf(2 * k), b.buf(k * f), b.buf(k * l), b.buf(l));
        let norm = b.consts(&rnd(l, 2.0, s));
        let base = b.wrap(bytes.as_ptr(), bytes.len()).unwrap();
        let (c1, c2) = (b.offsets(&t1), b.offsets(&t2));
        let xp = |tab, x, per_slot, y, n_out, n_in, act| Step {
            op: Op::Xp {
                base: [base, base],
                tab,
                x,
                per_slot,
                y,
                sel,
                n_out,
                n_in,
                k,
                act,
            },
            beside: false,
        };
        let steps = vec![
            xp(c1, lat, false, ea, f, l, Some(6.0)),
            xp(c2, ea, true, eo, l, f, None),
            Step {
                op: Op::XSum {
                    o: eo,
                    sel,
                    norm,
                    y,
                    l,
                    k,
                    eps: 1e-5,
                },
                beside: false,
            },
        ];
        let eng = b.finish(steps).unwrap();
        let mx = Mix {
            base: [base, base],
            tabs: [c1, c2],
            ne,
            norm,
            f,
            l,
            k,
            clamp: 6.0,
            eps: 1e-5,
        };
        let t = PROMPT_ROWS + 43;
        let xs = rnd(t * l, 2.0, s);
        let mut sels = Vec::new();
        for row in 0..t {
            let mut ids: Vec<usize> = (0..k).map(|j| (row * 7 + j) % ne).collect();
            ids.sort_unstable();
            sels.extend(ids.iter().map(|&e| e as u32));
            sels.extend(rnd(k, 1.0, s).iter().map(|w| w.to_bits()));
        }
        // The steps: the tokens by passes of up to RMAX rows.
        let mut want = Vec::new();
        for r0 in (0..t).step_by(RMAX) {
            let n = (t - r0).min(RMAX);
            let sf: Vec<f32> = sels[r0 * 2 * k..(r0 + n) * 2 * k].iter().map(|v| f32::from_bits(*v)).collect();
            want.extend(eng.run(
                0..3,
                &Pass {
                    rows: n,
                    seq: false,
                    states: &[],
                },
                |a| {
                    a.put(lat, l, &xs[r0 * l..(r0 + n) * l]);
                    a.put(sel, 2 * k, &sf);
                },
                &mut |_, _| {},
                &|_| false,
                |a| a.get(y, n, l),
            ));
        }
        assert!(want.iter().any(|v| *v != 0.0));
        let same = |a: &[f32], b: &[f32]| a.len() == b.len() && a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits());
        let mut got = vec![0f32; t * l];
        assert!(eng.experts(&mx, &xs, &sels, t, &mut got));
        close(&got, &want, 1e-4, "a prompt's pass against its tokens' steps");
        let want = got.clone();
        // A pass of other tokens: each one's values again, bit for bit.
        let (r0, n) = (37, 100);
        let mut part = vec![0f32; n * l];
        assert!(eng.experts(&mx, &xs[r0 * l..(r0 + n) * l], &sels[r0 * 2 * k..(r0 + n) * 2 * k], n, &mut part));
        assert!(
            same(&part, &want[r0 * l..(r0 + n) * l]),
            "a token's values depend on the pass it is in"
        );
        // One full group can use matrices on devices with fused chains.
        // Compare each possible tail against passes of at most four,
        // which always use scalar products.
        let fixed = sels[..2 * k].repeat(2 * PAIRS);
        for extra in 0..PAIRS {
            let rows = PAIRS + extra;
            let mut all = vec![0f32; rows * l];
            assert!(eng.experts(&mx, &xs[..rows * l], &fixed[..rows * 2 * k], rows, &mut all));
            for (chunk, out) in all.chunks(4 * l).enumerate() {
                let count = out.len() / l;
                let start = chunk * 4 * l;
                let mut part = vec![0f32; out.len()];
                assert!(eng.experts(&mx, &xs[start..start + out.len()], &fixed[..count * 2 * k], count, &mut part));
                assert!(same(out, &part), "last group of {extra} pairs, chunk {chunk}");
            }
        }
        // Pick the same experts in each row so each kernel sees
        // exactly 1..=PAIRS pairs. Clear the reused outputs in between.
        let fixed = sels[..2 * k].repeat(PAIRS);
        let mut full = vec![0f32; PAIRS * l];
        let zero = vec![0f32; PAIRS * l];
        assert!(eng.experts(&mx, &xs[..PAIRS * l], &fixed, PAIRS, &mut full));
        assert!(full.iter().any(|&v| v != 0.0));
        for count in 1..PAIRS {
            let mut out = vec![0f32; count * l];
            let sel = &fixed[..count * 2 * k];
            assert!(eng.experts(&mx, &zero[..count * l], sel, count, &mut out));
            assert!(eng.experts(&mx, &xs[..count * l], sel, count, &mut out));
            assert!(same(&out, &full[..count * l]), "{count} pairs");
        }
        eng.give_back();
        assert!(!eng.experts(&mx, &xs, &sels, t, &mut got), "experts given back were read");
        assert!(eng.take_back());
        assert!(eng.experts(&mx, &xs, &sels, t, &mut got));
        assert!(same(&got, &want));
    }

    /// A mapped file the device reads in place, after the system has dropped its pages from
    /// memory (what streaming does to weights that were not read for a while, and what the
    /// system does by itself when memory is short): the same values as before, read from the
    /// file again. With a residency set the pages are wired and stay; without one they go and
    /// the next command buffer that binds the buffer brings them back.
    #[test]
    fn mistral5_mapped_pages_dropped_are_read_again() {
        unsafe extern "C" {
            fn msync(addr: *mut std::ffi::c_void, len: usize, flags: i32) -> i32;
            fn mincore(addr: *mut std::ffi::c_void, len: usize, vec: *mut u8) -> i32;
        }
        let Ok(be) = MetalBackend::new() else { return };
        let be: &'static MetalBackend = Box::leak(Box::new(be));
        let mut seed = 5u64;
        let s = &mut seed;
        let (f, l, ne, k) = (4096usize, 768usize, 12usize, 10usize);
        let (nc, nsc) = (f * l / 2, f * l / 32);
        // The file: each expert's scales then codes, first matrix then second, after a header
        // that is not a whole page (as a release's tensors lie).
        let page = 16384;
        let mut bytes = vec![0u8; (1000 + 2 * ne * (nc + nsc)).next_multiple_of(page)];
        let (mut t1, mut t2) = (vec![0u64; 2 * ne], vec![0u64; 2 * ne]);
        let mut at = 1000;
        for e in 0..ne {
            for tab in [&mut t1, &mut t2] {
                for (j, n, scale) in [(2 * e + 1, nsc, true), (2 * e, nc, false)] {
                    for x in &mut bytes[at..at + n] {
                        let r = ((lcg(s) + 0.5) * 256.0) as u32;
                        *x = if scale { 118 + (r % 12) as u8 } else { r as u8 };
                    }
                    tab[j] = at as u64;
                    at += n;
                }
            }
        }
        let dir = crate::testdir::TestDir::new("metal-mistral5-dropped");
        let path = dir.path().join("experts.bin");
        std::fs::write(&path, &bytes).unwrap();
        let file = std::fs::File::open(&path).unwrap();
        // SAFETY: the file is the test's own and is not written while mapped.
        let map = unsafe { memmap2::Mmap::map(&file).unwrap() };
        let run = |ptr: *const u8, s: &mut u64| {
            let mut b = Builder::new(be).unwrap();
            let (lat, sel, ea, eo, y) = (b.buf(l), b.buf(2 * k), b.buf(k * f), b.buf(k * l), b.buf(l));
            let norm = b.consts(&rnd(l, 2.0, s));
            let base = b.wrap(ptr, bytes.len()).unwrap();
            let (c1, c2) = (b.offsets(&t1), b.offsets(&t2));
            let xp = |tab, x, per_slot, y, n_out, n_in, act| Step {
                op: Op::Xp {
                    base: [base, base],
                    tab,
                    x,
                    per_slot,
                    y,
                    sel,
                    n_out,
                    n_in,
                    k,
                    act,
                },
                beside: false,
            };
            let steps = vec![
                xp(c1, lat, false, ea, f, l, Some(6.0)),
                xp(c2, ea, true, eo, l, f, None),
                Step {
                    op: Op::XSum {
                        o: eo,
                        sel,
                        norm,
                        y,
                        l,
                        k,
                        eps: 1e-5,
                    },
                    beside: false,
                },
            ];
            let eng = b.finish(steps).unwrap();
            let xs = rnd(RMAX * l, 2.0, s);
            let mut sels = Vec::new();
            for row in 0..RMAX {
                let mut ids: Vec<usize> = (0..k).map(|j| (row + j) % ne).collect();
                ids.sort_unstable();
                sels.extend(ids.iter().map(|&e| f32::from_bits(e as u32)));
                sels.extend(rnd(k, 1.0, s));
            }
            let pass = move |eng: &Engine| {
                eng.run(
                    0..3,
                    &Pass {
                        rows: RMAX,
                        seq: false,
                        states: &[],
                    },
                    |a| {
                        a.put(lat, l, &xs);
                        a.put(sel, 2 * k, &sels);
                    },
                    &mut |_, _| {},
                    &|_| false,
                    |a| a.get(y, RMAX, l),
                )
            };
            (eng, pass)
        };
        let in_memory = || {
            let mut v = vec![0u8; bytes.len() / page];
            // SAFETY: the mapping's own range, a byte a page.
            unsafe { mincore(map.as_ptr() as *mut _, bytes.len(), v.as_mut_ptr()) };
            v.iter().filter(|b| **b & 1 != 0).count()
        };
        // The values from a copy in memory, then from the mapped file.
        let mut copy = PageVec::<u8>::zeroed(bytes.len());
        copy.copy_from_slice(&bytes);
        let mut s2 = *s;
        let (eng0, pass0) = run(copy.as_ptr(), &mut s2);
        let want = pass0(&eng0);
        // (What the drop does to pages no buffer is over: read, then dropped.)
        let sum = map.iter().step_by(page).fold(0u64, |a, b| a + *b as u64);
        let read = in_memory();
        // SAFETY: the mapping's own range.
        unsafe { msync(map.as_ptr() as *mut _, bytes.len(), 2) };
        let unwrapped = in_memory();
        std::hint::black_box(sum);
        let (eng, pass) = run(map.as_ptr(), s);
        let same = |a: &[f32], b: &[f32]| a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits());
        assert!(want.iter().any(|v| *v != 0.0));
        assert!(same(&pass(&eng), &want), "the mapped file is not read as its copy in memory");
        let pages = bytes.len() / page;
        let before = in_memory();
        // (Darwin: `msync(MS_INVALIDATE)` drops a mapped file's pages, see
        // `crate::safetensors::release_copied`.)
        // SAFETY: the mapping's own range.
        unsafe { msync(map.as_ptr() as *mut _, bytes.len(), 2) };
        let after = in_memory();
        assert!(
            same(&pass(&eng), &want),
            "the device misread a mapped file whose pages were dropped"
        );
        let again = in_memory();
        eprintln!(
            "[a mapped file of {pages} pages (read: {read} in memory, {unwrapped} once dropped) read in place by the device \
             (residency set: {}): {before} pages in memory after a pass, {after} once dropped, {again} after the next pass; the \
             values are the same]",
            be.has_residency()
        );
        // Dropped while a pass runs, a few times: every pass the same values.
        let stop = std::sync::atomic::AtomicBool::new(false);
        std::thread::scope(|sc| {
            let (stop, addr) = (&stop, map.as_ptr() as usize);
            sc.spawn(move || {
                while !stop.load(std::sync::atomic::Ordering::Relaxed) {
                    // SAFETY: the mapping's own range, alive for the scope.
                    unsafe { msync(addr as *mut _, pages * page, 2) };
                    std::thread::sleep(std::time::Duration::from_micros(200));
                }
            });
            for i in 0..40 {
                assert!(
                    same(&pass(&eng), &want),
                    "pass {i} misread a mapped file whose pages are dropped as it runs"
                );
            }
            stop.store(true, std::sync::atomic::Ordering::Relaxed);
        });
    }

    /// One token of a recurrent block as the host computes it (`Mistral5Model::gdp_mix`).
    #[allow(clippy::too_many_arguments)]
    fn gdp_ref(
        d: &GdpDims,
        cw: &[f32],
        a: &[f32],
        dt: &[f32],
        norm: &[f32],
        conv: &mut [f32],
        state: &mut [f32],
        p: [&[f32]; 6],
    ) -> Vec<f32> {
        let (nh, r, dk, dv, kn) = (d.nh, d.r, d.dk, d.dv, d.kn);
        let (nq, nk) = (nh * dk, nh * r * dk);
        let ch = nh * (dk + r * (dk + dv));
        let raw: Vec<f32> = p[0].iter().chain(p[1]).chain(p[2]).copied().collect();
        let silu = |x: f32| x / (1.0 + (-x).exp());
        let mixed: Vec<f32> = (0..ch)
            .map(|c| {
                let mut o = 0f32;
                for j in 0..kn {
                    o += cw[j * ch + c] * if j + 1 < kn { conv[j * ch + c] } else { raw[c] };
                }
                silu(o)
            })
            .collect();
        if kn > 1 {
            conv.copy_within(ch.., 0);
            let keep = conv.len();
            conv[keep - ch..].copy_from_slice(&raw);
        }
        let dot = |x: &[f32], y: &[f32]| x.iter().zip(y).map(|(a, b)| a * b).sum::<f32>();
        let mut z = vec![0f32; nh * dv];
        for hh in 0..nh {
            let x = p[4][hh] + dt[hh];
            let mut lg = a[hh] * if x > 20.0 { x } else { x.exp().ln_1p() };
            if let Some(lo) = d.decay_min {
                lg = lg.max(lo);
            }
            let eg = lg.exp();
            let st = &mut state[hh * dv * dk..(hh + 1) * dv * dk];
            for j in 0..r {
                let u = if d.update_major { j * nh + hh } else { hh * r + j };
                let kj = &mixed[nq + u * dk..nq + (u + 1) * dk];
                let vj = &mixed[nq + nk + u * dv..nq + nk + (u + 1) * dv];
                let inv = 1.0 / (dot(kj, kj) + 1e-6).sqrt();
                let kn_: Vec<f32> = kj.iter().map(|x| x * inv).collect();
                let b = 1.0 / (1.0 + (-p[5][u]).exp());
                for (pi, s) in st.chunks_mut(dk).enumerate() {
                    if j == 0 {
                        s.iter_mut().for_each(|x| *x *= eg);
                    }
                    let dd = (vj[pi] - dot(s, &kn_)) * b;
                    s.iter_mut().zip(&kn_).for_each(|(x, k)| *x += dd * k);
                }
            }
            let qh = &mixed[hh * dk..(hh + 1) * dk];
            let inv = (dk as f32).powf(-0.5) / (dot(qh, qh) + 1e-6).sqrt();
            let qn: Vec<f32> = qh.iter().map(|x| x * inv).collect();
            let row = &mut z[hh * dv..(hh + 1) * dv];
            for (pi, s) in st.chunks(dk).enumerate() {
                row[pi] = dot(s, &qn) * silu(p[3][hh * dv + pi]);
            }
            let rs = 1.0 / (dot(row, row) / dv as f32 + d.eps).sqrt();
            for (x, w) in row.iter_mut().zip(&norm[hh * dv..]) {
                *x = *x * rs * w;
            }
        }
        z
    }

    /// The recurrence's kernel against the host's arithmetic; a pass of several tokens and a
    /// step of several sessions are the tokens' own steps, bit for bit, states included.
    #[test]
    fn mistral5_recurrence_kernel_matches_the_host() {
        let Ok(be) = MetalBackend::new() else { return };
        let be: &'static MetalBackend = Box::leak(Box::new(be));
        let mut seed = 23u64;
        let s = &mut seed;
        let shapes = [
            (3usize, 3usize, 128usize, 64usize, 4usize, false, None),
            (2, 2, 32, 32, 4, true, Some(-0.5f32)),
            (4, 1, 16, 8, 2, false, None),
            (2, 3, 256, 128, 3, false, None),
            (5, 4, 24, 40, 1, true, None),
        ];
        for (nh, r, dk, dv, kn, update_major, decay_min) in shapes {
            let ch = nh * (dk + r * (dk + dv));
            let sizes = [nh * dk, nh * r * dk, nh * r * dv, nh * dv, nh, nh * r];
            let mut b = Builder::new(be).unwrap();
            let p = sizes.map(|n| b.buf(n));
            let z = b.buf(nh * dv);
            let (cw, a, dt, norm) = (
                rnd(kn * ch, 1.5, s),
                rnd(nh, 1.0, s).iter().map(|x| -x.abs() - 0.01).collect::<Vec<_>>(),
                rnd(nh, 2.0, s),
                rnd(nh * dv, 2.0, s),
            );
            let d = GdpDims {
                nh,
                r,
                dk,
                dv,
                kn,
                update_major,
                decay_min,
                eps: 1e-5,
                conv_w: b.consts(&cw),
                a: b.consts(&a),
                dt_bias: b.consts(&dt),
                norm: b.consts(&norm),
            };
            let mut eng = b
                .finish(vec![Step {
                    op: Op::Gdp { ord: 0, p, z, d },
                    beside: false,
                }])
                .unwrap();
            // A session: its convolution inputs and state, as the host holds them.
            let session = |s: &mut u64| {
                let (mut conv, mut state) = (PageVec::<f32>::zeroed((kn - 1) * ch), PageVec::<f32>::zeroed(nh * dv * dk));
                conv.iter_mut().for_each(|x| *x = lcg(s));
                state.iter_mut().for_each(|x| *x = lcg(s) * 0.5);
                (conv, state)
            };
            let wraps = |c: &PageVec<f32>, st: &PageVec<f32>| {
                vec![(
                    wrap(be, c.as_ptr() as *const u8, (c.len() * 4).max(4)).unwrap(),
                    wrap(be, st.as_ptr() as *const u8, st.len() * 4).unwrap(),
                )]
            };
            let nt = 6;
            let toks: Vec<Vec<f32>> = sizes.iter().map(|&n| rnd(nt * n, 2.0, s)).collect();
            // Runs tokens `from..to` of `toks` as one pass on a session.
            let run = |eng: &Engine, st: &[Vec<(Wrap, Wrap)>], from: usize, to: usize, seq: bool| {
                eng.run(
                    0..1,
                    &Pass {
                        rows: to - from,
                        seq,
                        states: st,
                    },
                    |ar| {
                        for (tb, (v, &n)) in p.iter().zip(toks.iter().zip(&sizes)) {
                            ar.put(*tb, n, &v[from * n..to * n]);
                        }
                    },
                    &mut |_, _| {},
                    &|_| false,
                    |ar| ar.get(z, to - from, nh * dv),
                )
            };
            let (c0, s0) = session(s);
            // Token by token, against the host's arithmetic.
            let (c1, s1) = (c0.clone(), s0.clone());
            let w1 = wraps(&c1, &s1);
            let steps: Vec<f32> = (0..nt).flat_map(|i| run(&eng, std::slice::from_ref(&w1), i, i + 1, true)).collect();
            let (mut cr, mut sr) = (c0.to_vec(), s0.to_vec());
            let want: Vec<f32> = (0..nt)
                .flat_map(|i| {
                    let rows: Vec<&[f32]> = toks.iter().zip(&sizes).map(|(v, &n)| &v[i * n..(i + 1) * n]).collect();
                    gdp_ref(
                        &d,
                        &cw,
                        &a,
                        &dt,
                        &norm,
                        &mut cr,
                        &mut sr,
                        [rows[0], rows[1], rows[2], rows[3], rows[4], rows[5]],
                    )
                })
                .collect();
            let what = format!("recurrence ({nh} heads, {r} updates, {dk} x {dv}, {kn} taps)");
            close(&steps, &want, 2e-4, &what);
            close(&s1, &sr, 2e-4, &format!("{what}: the states"));
            if kn > 1 {
                assert!(
                    c1.iter().zip(&cr).all(|(x, y)| x.to_bits() == y.to_bits()),
                    "{what}: the convolution's inputs"
                );
            }
            // Passes of several tokens: the steps' bits, outputs and states.
            for cuts in [vec![0, nt], vec![0, 2, 5, nt], vec![0, 1, nt]] {
                let (c2, s2) = (c0.clone(), s0.clone());
                let w2 = wraps(&c2, &s2);
                let got: Vec<f32> = cuts
                    .windows(2)
                    .flat_map(|w| run(&eng, std::slice::from_ref(&w2), w[0], w[1], true))
                    .collect();
                let same = |x: &[f32], y: &[f32]| x.iter().zip(y).all(|(a, b)| a.to_bits() == b.to_bits());
                assert!(same(&got, &steps), "{what}: passes cut at {cuts:?} are not the steps' bits");
                assert!(same(&s2, &s1) && same(&c2, &c1), "{what}: the states after passes cut at {cuts:?}");
                unwrap(be, &[w2[0].0, w2[0].1]);
            }
            // A token of each of several sessions as one pass: each session's own step.
            let ss: Vec<_> = (0..nt).map(|_| session(s)).collect();
            let alone: Vec<(Vec<f32>, Vec<f32>)> = ss
                .iter()
                .enumerate()
                .map(|(i, (c, st))| {
                    let (c, st) = (c.clone(), st.clone());
                    let w = wraps(&c, &st);
                    let zz = run(&eng, std::slice::from_ref(&w), i, i + 1, true);
                    unwrap(be, &[w[0].0, w[0].1]);
                    (zz, st.to_vec())
                })
                .collect();
            let ws: Vec<Vec<(Wrap, Wrap)>> = ss.iter().map(|(c, st)| wraps(c, st)).collect();
            let together = run(&eng, &ws, 0, nt, false);
            for (i, (zz, st)) in alone.iter().enumerate() {
                let same = |x: &[f32], y: &[f32]| x.iter().zip(y).all(|(a, b)| a.to_bits() == b.to_bits());
                assert!(
                    same(&together[i * nh * dv..(i + 1) * nh * dv], zz),
                    "{what}: session {i} of a step of {nt}"
                );
                assert!(same(&ss[i].1, st), "{what}: session {i}'s state after a step of {nt}");
            }
            for w in ws {
                unwrap(be, &[w[0].0, w[0].1]);
            }
            if (dk, dv, r, kn) == (128, 64, 3, 4) && be.max_threads(eng.pipes[P_GDP_NANO]) >= 1024 {
                // Run the same pass on the general pipeline. Both the
                // outputs and the states must match the compact kernel.
                eng.pipes[P_GDP_NANO] = eng.pipes[P_GDP];
                let w = wraps(&c0, &s0);
                let got = run(&eng, std::slice::from_ref(&w), 0, nt, true);
                let same = |x: &[f32], y: &[f32]| x.len() == y.len() && x.iter().zip(y).all(|(a, b)| a.to_bits() == b.to_bits());
                assert!(same(&got, &steps), "{what}: compact kernel output");
                assert!(same(&s0, &s1) && same(&c0, &c1), "{what}: compact kernel states");
                unwrap(be, &[w[0].0, w[0].1]);
            }
            unwrap(be, &[w1[0].0, w1[0].1]);
        }
    }
}
