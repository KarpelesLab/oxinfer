//! Greedy decoding chained on a CUDA device ([`DecodePlan::greedy`] of the one-token plans).
//!
//! Pass k starts with `chain_embed`, which reads the token in slot (k + 1) % 2 of the plan's
//! arena and writes its row of the token table (dequantized as the host's `Table::row`, times
//! the graph's scale) into the plan's input, runs the step's ops (the step's graph when it is
//! recorded) and ends with `chain_amax_part` / `chain_amax_fin`, the argmax of its logits into
//! slot k % 2 (the host's rule, `crate::sampler::argmax`). Its position's parameters and RoPE
//! rows go up from page-locked memory before it, its token and new keys and values come down
//! into page-locked memory after it, all on the default stream behind the kernels: pass k + 1 is
//! queued before the host has read pass k's token, so the device never waits for the host
//! between two tokens. The host waits for pass k, appends its keys and values to the host caches
//! (the device copies have them already) and hands its token to the caller. A pass queued past a
//! stop is undone: its keys and values are never appended, and the recurrent states are those
//! of the kept passes: Gated DeltaNet's passes read one of two device copies of the states and
//! write the other (`dgdn_conv` / `dgdn_rule` with a state in and a state out, the same
//! arithmetic), even passes from the session's buffers, odd ones from the plan's second set, so
//! an undone pass wrote over nothing kept; Mamba-2's update in place, so each of its passes
//! after the first copies them first. The states stay on the device for the whole chain and
//! come down once at its end.
//!
//! The token table is read where the device already holds it: a tied head's matrix (Llama 3.2,
//! Qwen3.5-0.8B), the same bytes. Otherwise the plan uploads a copy of its own when it is at most
//! [`TABLE_MAX`] bytes or `OXINFER_CUDA_CHAIN_TABLE=1` (a vocabulary of 248k rows of 2560 bf16
//! values is 1.27 GB the card would keep twice). `OXINFER_GPU_CHAIN=0` (and the engine's
//! `gpu_chain=0`) turns chains off on every device.

use super::*;
use crate::model::Table;

/// Kinds of token tables `chain_embed` reads (`p.kind`).
const EK_F32: u32 = 0;
const EK_F16: u32 = 1;
const EK_BF16: u32 = 2;
const EK_Q8_0: u32 = 3;
const EK_Q4_0: u32 = 4;
const EK_Q4_1: u32 = 5;
const EK_Q5_0: u32 = 6;
const EK_Q5_1: u32 = 7;
const EK_Q2_K: u32 = 8;
const EK_Q4_K: u32 = 9;
const EK_Q5_K: u32 = 10;
const EK_Q6_K: u32 = 11;
const EK_INT8: u32 = 20;
const EK_Q4: u32 = 21;

/// Largest token table a plan uploads a copy of for its chains (one the device does not hold
/// already as a matrix of the graph).
const TABLE_MAX: usize = 64 << 20;

/// The kernels' source (compiled without `--use_fast_math`).
const CHAIN_SRC: &str = include_str!("cuda_chain.cu");

/// `EmP` of `cuda_chain.cu`.
#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub(super) struct EmbP {
    q: u64,
    s: u64,
    o: u64,
    out: u64,
    tok: u64,
    n: u32,
    rb: u32,
    group: u32,
    kind: u32,
    scale: f32,
    _pad: u32,
}

/// The chain's kernels.
#[derive(Clone, Copy)]
pub(super) struct ChainFns {
    embed: F,
    part: F,
    fin: F,
    copy: F,
    pen: F,
    mark: F,
    w: F,
    draw: F,
    tau: F,
    hist: F,
    thr: F,
    compact: F,
    cut: F,
    more: F,
    /// The candidates `samp_cut` ranks (`CCAP` of its module).
    ccap: u32,
}

/// Most candidates of a cut draw on the device at a time (`CCAP` of `cuda_chain.cu`,
/// [`ChainFns::ccap`]: this or 4096 or 2048, as the device's shared memory per block allows
/// `samp_cut`'s 12 bytes a candidate): past them without top-k `samp_more` ranks the next ones
/// round after round (at most [`more_rounds`]); with top-k, or past those rounds, the pass sets
/// its flag, the host chooses and the pass after it is queued again with its token.
const CCAP: usize = 8192;

/// What a one-token plan needs for chains: the kernels, the input rows' parameters (the
/// token table of the input, and of the second input), the two token slots (`tok`, `tok + 4`)
/// and the argmax's partials in the arena, and the logits (address, floats).
pub(super) struct ChainDev {
    f: ChainFns,
    emb: Vec<EmbP>,
    tok: u64,
    part: u64,
    logits: (u64, usize),
}

/// Arena bytes for the argmax's partials of `vocab` logits.
pub(super) fn part_bytes(vocab: usize) -> usize {
    vocab.div_ceil(1024) * 8
}

/// A chain's host side, made at a plan's first chain: page-locked memory for two passes'
/// inputs and outputs, an event after each of the two, and the recurrent states' copy.
pub(super) struct ChainRt {
    host: *mut u8,
    events: [*mut c_void; 2],
    snap: Vec<u64>,
    samp: Option<SampBufs>,
}

/// A sampled chain's device memory, for a vocabulary of `vocab`: the repetition penalty's bit
/// set (a word per 64 tokens), the weights and their sums per 1024 (`samp_w`), and per pass
/// parity the logits a pass whose host chooses leaves (`samp_cut`'s flag).
struct SampBufs {
    vocab: usize,
    seen: u64,
    w: u64,
    csum: u64,
    stash: [u64; 2],
    /// A cut draw's: the histogram of 2^16 counts (kept cleared), its scalars, its candidates
    /// (above the threshold, then at it), and past `samp_cut`'s candidates their ids and prefix
    /// sums in rank order (`samp_more`).
    hist: u64,
    sc: u64,
    cand: u64,
    gid: u64,
    gpw: u64,
}

impl SampBufs {
    fn ptrs(&self) -> [u64; 10] {
        [
            self.seen,
            self.w,
            self.csum,
            self.stash[0],
            self.stash[1],
            self.hist,
            self.sc,
            self.cand,
            self.gid,
            self.gpw,
        ]
    }
}

impl Default for ChainRt {
    fn default() -> Self {
        Self {
            host: std::ptr::null_mut(),
            events: [std::ptr::null_mut(); 2],
            snap: Vec::new(),
            samp: None,
        }
    }
}

impl ChainRt {
    /// Frees what it holds (the plan's context current).
    pub(super) fn free(&mut self, cu: &Cu) {
        unsafe {
            if !self.host.is_null() {
                cu.cuMemFreeHost(self.host as *mut c_void);
            }
            for e in self.events {
                if !e.is_null() {
                    cu.cuEventDestroy_v2(e);
                }
            }
            for &p in &self.snap {
                crate::cuda::mem_free(cu, p);
            }
            for p in self.samp.iter().flat_map(|b| b.ptrs()) {
                crate::cuda::mem_free(cu, p);
            }
        }
        *self = Self::default();
    }
}

impl CudaBackend {
    /// The chain's kernels, compiled at their first use (None where they do not compile).
    pub(super) fn chain_fns(&self) -> Option<ChainFns> {
        let v = self.chain.get_or_init(|| {
            // The most candidates whose 12 bytes each `samp_cut`'s block may have in shared memory
            // (CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES: 96 KiB at 8192, up to 99 KiB a block
            // on compute capability 8.6, 8.9 and 12.x).
            let (module, ccap) = [CCAP, 4096, 2048].into_iter().find_map(|c| {
                let src = format!("#define CCAP {c}\n{CHAIN_SRC}");
                let module = self.cached_module_as(&src, &format!("chain-{{sm}}-c{c}"), "chain.cu", false).ok()?;
                let mut f = std::ptr::null_mut();
                // SAFETY: a module of this context, a name of its source.
                let shm =
                    |f: *mut c_void| 12 * c <= 48 * 1024 || unsafe { self.cu.cuFuncSetAttribute(f, 8, (12 * c) as std::ffi::c_int) } == 0;
                let mut f2 = std::ptr::null_mut();
                (unsafe { self.cu.cuModuleGetFunction(&mut f, module, c"samp_cut".as_ptr()) } == 0
                    && shm(f)
                    && unsafe { self.cu.cuModuleGetFunction(&mut f2, module, c"samp_more".as_ptr()) } == 0
                    && shm(f2))
                .then_some((module, c))
            })?;
            let get = |name: &std::ffi::CStr| {
                let mut f = std::ptr::null_mut();
                // SAFETY: a module of this context, a name of its source.
                (unsafe { self.cu.cuModuleGetFunction(&mut f, module, name.as_ptr()) } == 0).then_some(f as usize)
            };
            Some([
                get(c"chain_embed")?,
                get(c"chain_amax_part")?,
                get(c"chain_amax_fin")?,
                get(c"chain_copy")?,
                get(c"samp_pen")?,
                get(c"samp_mark")?,
                get(c"samp_w")?,
                get(c"samp_draw")?,
                get(c"samp_tau")?,
                get(c"samp_hist")?,
                get(c"samp_thr")?,
                get(c"samp_compact")?,
                get(c"samp_cut")?,
                get(c"samp_more")?,
                ccap,
            ])
        });
        v.map(
            |[embed, part, fin, copy, pen, mark, w, draw, tau, hist, thr, compact, cut, more, ccap]| ChainFns {
                embed: embed as F,
                part: part as F,
                fin: fin as F,
                copy: copy as F,
                pen: pen as F,
                mark: mark as F,
                w: w as F,
                draw: draw as F,
                tau: tau as F,
                hist: hist as F,
                thr: thr as F,
                compact: compact as F,
                cut: cut as F,
                more: more as F,
                ccap: ccap as u32,
            },
        )
    }

    /// The parameters of `chain_embed` for token table `t` (`n` columns, times `scale`, into
    /// `out`): read from the device copy of a matrix of the graph with the same bytes (a tied
    /// head), else from a copy uploaded into `owned` (small tables, see [`TABLE_MAX`]). None
    /// for the tables it does not read (MLX, NVFP4, folded or adapted tables, repacked rows).
    pub(super) fn chain_table(&self, g: &Graph, t: &Table, n: usize, scale: f32, out: u64, owned: &mut Vec<u64>) -> Option<EmbP> {
        if n == 0 || !n.is_multiple_of(32) || n > u32::MAX as usize {
            return None;
        }
        let mut e = EmbP {
            n: n as u32,
            out,
            scale,
            ..Default::default()
        };
        let w = match t {
            Table::Bf16(w) => {
                if !w.len().is_multiple_of(n) {
                    return None;
                }
                e.kind = EK_BF16;
                e.rb = (2 * n) as u32;
                WeightRef::Bf16(w)
            }
            Table::Gguf(m) => {
                use crate::ggml::GgmlType as T;
                if m.x4 || m.block_scales.is_some() || m.n_in != n {
                    return None;
                }
                e.kind = match m.kind {
                    T::F32 => EK_F32,
                    T::F16 => EK_F16,
                    T::BF16 => EK_BF16,
                    T::Q8_0 => EK_Q8_0,
                    T::Q4_0 => EK_Q4_0,
                    T::Q4_1 => EK_Q4_1,
                    T::Q5_0 => EK_Q5_0,
                    T::Q5_1 => EK_Q5_1,
                    T::Q2_K => EK_Q2_K,
                    T::Q4_K => EK_Q4_K,
                    T::Q5_K => EK_Q5_K,
                    T::Q6_K => EK_Q6_K,
                    _ => return None,
                };
                if matches!(m.kind, T::Q2_K | T::Q4_K | T::Q5_K | T::Q6_K) && !n.is_multiple_of(256) {
                    return None;
                }
                e.rb = u32::try_from(m.row_bytes()).ok()?;
                WeightRef::Gguf(m)
            }
            Table::Q8(m) => {
                if m.n_in != n {
                    return None;
                }
                e.kind = EK_INT8;
                WeightRef::Q8(m)
            }
            Table::Q4(m) => {
                if m.n_in != n {
                    return None;
                }
                if let Some(o) = &m.offsets {
                    if o.group == 0 || !o.group.is_multiple_of(32) || !n.is_multiple_of(o.group) {
                        return None;
                    }
                    e.group = o.group as u32;
                }
                e.kind = EK_Q4;
                WeightRef::Q4(m)
            }
            _ => return None,
        };
        // The same bytes as a matrix the graph's ops read (a tied head): its device copy.
        let same = |a: &WeightRef, b: &WeightRef| match (a, b) {
            (WeightRef::Bf16(x), WeightRef::Bf16(y)) => x.as_ptr() == y.as_ptr() && x.len() == y.len(),
            (WeightRef::Gguf(x), WeightRef::Gguf(y)) => {
                x.kind == y.kind && x.data.as_ptr() == y.data.as_ptr() && x.data.len() == y.data.len() && !y.x4
            }
            (WeightRef::Q8(x), WeightRef::Q8(y)) => x.q.as_ptr() == y.q.as_ptr() && x.scales.as_ptr() == y.scales.as_ptr(),
            (WeightRef::Q4(x), WeightRef::Q4(y)) => {
                x.q.as_ptr() == y.q.as_ptr()
                    && x.scales.as_ptr() == y.scales.as_ptr()
                    && x.offsets.as_ref().map(|o| o.v.as_ptr()) == y.offsets.as_ref().map(|o| o.v.as_ptr())
            }
            _ => false,
        };
        let held = g.ops.iter().find_map(|op| match op {
            Op::Linear { w: lw, dev, .. } if same(&w, lw) => dev.downcast_ref::<CudaWeightBox>().map(|b| b.0),
            _ => None,
        });
        let cw = match held {
            Some(cw) => cw,
            None => {
                let force = std::env::var("OXINFER_CUDA_CHAIN_TABLE").is_ok_and(|v| v == "1");
                if w.bytes() > TABLE_MAX && !force {
                    debug(&format!(
                        "greedy chains: the token table ({} MB) is not on the device",
                        w.bytes() >> 20
                    ));
                    return None;
                }
                let cw = self.upload_weight(&w)?;
                owned.extend([cw.data, cw.scales, cw.offsets].into_iter().filter(|&p| p != 0));
                cw
            }
        };
        if let (WeightRef::Gguf(m), Some((_, rb, _))) = (&w, cw.gg)
            && rb != m.row_bytes() as u64
        {
            return None;
        }
        e.q = cw.data;
        e.s = cw.scales;
        e.o = cw.offsets;
        Some(e)
    }

    /// [`ChainDev`] of a one-token plan of `g` whose token slots and argmax partials are at
    /// `tok` and `part` of the arena (input rows at `input` / `input2`), or None.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn chain_dev(
        &self,
        g: &Graph,
        input: u64,
        input2: Option<u64>,
        tok: u64,
        part: u64,
        logits: (u64, usize),
        owned: &mut Vec<u64>,
    ) -> Option<ChainDev> {
        let f = self.chain_fns()?;
        let (table, scale) = g.embed?;
        let ni = if g.n_input > 0 { g.n_input } else { g.n_hidden };
        let mut emb = vec![self.chain_table(g, table, ni, scale, input, owned)?];
        match (g.input2, g.embed2, input2) {
            (Some((_, n)), Some(t2), Some(at)) => emb.push(self.chain_table(g, t2, n, 1.0, at, owned)?),
            (None, None, _) => {}
            _ => return None,
        }
        Some(ChainDev { f, emb, tok, part, logits })
    }
}

/// Device addresses of a sampled pass's choice ([`samp_launch`]): the logits (`vocab`), the
/// argmax's partials, the token's slot, the argmax's, the uniform's and the flag's, the bit set
/// of the tokens seen, the weights, their sums per 1024 and the logits left for the host.
struct SampArgs {
    logits: u64,
    vocab: usize,
    part: u64,
    tok: u64,
    amax: u64,
    uslot: u64,
    flag: u64,
    seen: u64,
    w: u64,
    csum: u64,
    stash: u64,
    hist: u64,
    sc: u64,
    cand: u64,
    gid: u64,
    gpw: u64,
    /// Most candidates of a cut draw on the device at a time (at most [`ChainFns::ccap`]).
    cap: u32,
}

/// Most candidates of a cut draw a sampled chain ranks on the device: `ccap` (the kernels'),
/// or fewer with `OXINFER_CUDA_CHAIN_CANDIDATES` (tests of the passes whose host chooses).
fn cand_cap(ccap: u32) -> usize {
    std::env::var("OXINFER_CUDA_CHAIN_CANDIDATES")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .map_or(ccap as usize, |c| c.min(ccap as usize))
}

/// Most rounds of `samp_more` (the next candidates of a cut draw past `samp_cut`'s, `cap` a
/// round, each a few passes over the vocabulary by one block) before the host chooses
/// (`OXINFER_CUDA_CHAIN_ROUNDS`; 0: none, the host chooses past `samp_cut`'s candidates).
fn more_rounds() -> u32 {
    static N: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("OXINFER_CUDA_CHAIN_ROUNDS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(16)
    })
}

/// Queues the choice of a sampled pass's token (`samp_*` of `cuda_chain.cu`) as `ds` chooses
/// from the logits at `a.logits`, which it penalizes in place: the token into `a.tok`, the
/// flag (the host must choose from `a.stash`) into `a.flag`.
fn samp_launch(be: &CudaBackend, f: &ChainFns, ds: &crate::sampler::DeviceSampling, a: &SampArgs) -> bool {
    let SampArgs {
        logits,
        vocab,
        part,
        tok,
        amax,
        uslot,
        flag,
        seen,
        w,
        csum,
        stash,
        hist,
        sc,
        cand,
        gid,
        gpw,
        cap,
    } = *a;
    let n = vocab as u32;
    let np = vocab.div_ceil(1024) as u32;
    let pen = ds.repetition_penalty;
    let nw = vocab.div_ceil(64) as u32;
    let inv_t = 1.0 / ds.temperature;
    let kk = if ds.top_k == 0 { vocab } else { ds.top_k.min(vocab) } as u32;
    let (top_p, min_p) = (ds.top_p, ds.min_p);
    (pen == 1.0 || be.launch(f.pen, (nw.div_ceil(256), 1), 256, &mut args![logits, n, seen, nw, pen]))
        && be.launch(f.part, (np, 1), 256, &mut args![logits, n, part])
        && if ds.temperature <= 0.0 {
            be.launch(f.fin, (1, 1), 1024, &mut args![part, np, tok]) && be.launch(f.mark, (1, 1), 1, &mut args![tok, seen, flag])
        } else {
            be.launch(f.fin, (1, 1), 1024, &mut args![part, np, amax])
                && ((kk as usize) < vocab || be.launch(f.w, (np, 1), 256, &mut args![logits, n, amax, inv_t, w, csum]))
                && if ds.whole(vocab) {
                    be.launch(f.draw, (1, 1), 1024, &mut args![w, n, csum, np, uslot, tok, flag, seen, pen])
                } else {
                    let (filt, sel) = if (kk as usize) < vocab { (0u32, kk) } else { (1u32, cap) };
                    // (Without top-k: past `cap` candidates with no cut, `samp_more` goes on.)
                    let rounds = more_rounds();
                    let more = (filt == 1 && rounds > 0) as u32;
                    (filt == 0 || be.launch(f.tau, (1, 1), 1024, &mut args![csum, np, n, top_p, min_p, sc]))
                        && be.launch(f.hist, (np, 1), 256, &mut args![logits, w, n, sc, filt, hist])
                        && be.launch(f.thr, (1, 1), 1024, &mut args![hist, sel, sc])
                        && be.launch(f.compact, (np, 1), 256, &mut args![logits, w, n, sc, filt, cand])
                        && be.launch_shm(
                            f.cut,
                            (1, 1, 1),
                            1024,
                            12 * f.ccap,
                            &mut args![
                                logits, n, amax, inv_t, kk, top_p, min_p, sc, cand, uslot, tok, flag, stash, seen, pen, cap, gid, gpw, more
                            ],
                        )
                        && (more == 0
                            || be.launch_shm(
                                f.more,
                                (1, 1, 1),
                                1024,
                                12 * f.ccap,
                                &mut args![
                                    logits, n, amax, inv_t, top_p, min_p, sc, w, uslot, tok, flag, stash, seen, pen, cap, gid, gpw, rounds
                                ],
                            ))
                }
        }
}

/// Room for the passes of a chain the device KV copies are made with at its start.
const CHAIN_ROOM: usize = 256;

/// A chain's passes over Gated DeltaNet states alternate between two copies of them
/// (`OXINFER_CUDA_CHAIN_SWAP=0`: in place, each pass after the first copying them first, as
/// Mamba-2's states always are).
fn swap_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("OXINFER_CUDA_CHAIN_SWAP").map_or(true, |v| v != "0"))
}

impl CudaPlan<'_> {
    /// [`DecodePlan::greedy`] (see the module's docs), or with `samp`
    /// [`DecodePlan::sampled`]: each pass's token chosen as the sampling chooses it from the
    /// uniform `draw` gives for the pass (`samp_*` of `cuda_chain.cu`).
    pub(super) fn greedy_at(
        &self,
        slot: &mut Slot,
        g: crate::gpu::decode::Greedy,
        samp: Option<(&crate::sampler::DeviceSampling, &mut dyn FnMut(usize) -> f32)>,
    ) -> Option<usize> {
        use crate::generate::Chain;
        let Some(ch) = self.chain.as_ref() else {
            debug("greedy chain declined: the plan has none");
            return None;
        };
        let crate::gpu::decode::Greedy {
            pos: pos0,
            first,
            max,
            rope_cs,
            kv,
            states,
            states_kept,
            on,
        } = g;
        let be = self.be;
        let cs_floats = 2 * self.rope_halves.iter().sum::<usize>();
        if max == 0
            || self.tokens != 1
            || self.pf.is_some()
            || kv.len() != self.kv.len()
            || states.len() != self.states.len()
            || states.iter().zip(&self.states).any(|(a, &n)| a.len() != n)
            || (self.in_place() && !self.states.is_empty())
            || wrong_injected()
            || !be.bind()
        {
            debug("greedy chain declined: inputs do not match the plan");
            return None;
        }
        self.await_kv_room(slot, pos0, 1);
        let _g = self.lock.lock().unwrap_or_else(|p| p.into_inner());
        let ms = self.slot(slot)?;
        // (Each pass's new keys and values packed as the copies hold them for host caches of
        // their formats, [`KvPack`]: the pack's launch the pass's last, and in its graph.)
        let pack = self.kv_pack_on(ms, kv.iter().map(|c| c.fmt()));
        let (pack_out, pack_tok) = self.kv_pack_out();
        let mut rt = self.chain_rt.borrow_mut();
        let cu = &be.cu;
        // Page-locked memory, per pass parity: the step parameters (16 bytes), the token (16), the
        // RoPE rows, the new keys and values.
        let kv_bytes = self.kvout.1 * 4;
        let cs_bytes = (cs_floats * 4).next_multiple_of(16);
        let per = 32 + cs_bytes + kv_bytes.next_multiple_of(16);
        if rt.host.is_null() {
            let mut p: *mut c_void = std::ptr::null_mut();
            if unsafe { cu.cuMemAllocHost_v2(&mut p, 2 * per) } != 0 {
                return None;
            }
            rt.host = p as *mut u8;
            for e in rt.events.iter_mut() {
                // CU_EVENT_DISABLE_TIMING
                if unsafe { cu.cuEventCreate(e, 2) } != 0 {
                    rt.free(cu);
                    return None;
                }
            }
        }
        if !self.states.is_empty() && rt.snap.len() != self.states.len() {
            for &p in &rt.snap {
                crate::cuda::mem_free(cu, p);
            }
            rt.snap = self.states.iter().map(|&n| be.alloc_zeroed(n * 4).unwrap_or(0)).collect();
            if rt.snap.contains(&0) {
                debug("greedy chain: no VRAM for the recurrent states' copy");
                for &p in &rt.snap {
                    if p != 0 {
                        crate::cuda::mem_free(cu, p);
                    }
                }
                rt.snap.clear();
                return None;
            }
        }
        let (lx, vocab) = ch.logits;
        // A sampled chain: the device's memory for it, the bit set of the tokens seen.
        let samp = samp.filter(|(ds, _)| !ds.plain_greedy());
        let cap = cand_cap(ch.f.ccap);
        if let Some((ds, _)) = &samp {
            let kk = if ds.top_k == 0 { vocab } else { ds.top_k.min(vocab) };
            if ds.temperature > 0.0 && kk < vocab && kk > cap {
                debug("sampled chain declined: top-k past the device's candidates");
                return None;
            }
            if rt.samp.as_ref().is_none_or(|b| b.vocab != vocab) {
                for p in rt.samp.take().iter().flat_map(|b| b.ptrs()) {
                    crate::cuda::mem_free(cu, p);
                }
                let ps = [
                    vocab.div_ceil(64) * 8,
                    vocab * 4,
                    vocab.div_ceil(1024) * 4,
                    vocab * 4,
                    vocab * 4,
                    (1 << 16) * 4,
                    64,
                    2 * CCAP * 8,
                    vocab * 4,
                    vocab * 4,
                ]
                .map(|n| be.alloc_zeroed(n).unwrap_or(0));
                if ps.contains(&0) {
                    for p in ps.into_iter().filter(|&p| p != 0) {
                        crate::cuda::mem_free(cu, p);
                    }
                    debug("sampled chain: no VRAM for its buffers");
                    return None;
                }
                rt.samp = Some(SampBufs {
                    vocab,
                    seen: ps[0],
                    w: ps[1],
                    csum: ps[2],
                    stash: [ps[3], ps[4]],
                    hist: ps[5],
                    sc: ps[6],
                    cand: ps[7],
                    gid: ps[8],
                    gpw: ps[9],
                });
            }
            let mut seen = vec![0u64; vocab.div_ceil(64)];
            for (d, &s) in seen.iter_mut().zip(&ds.seen) {
                *d = s;
            }
            if !be.htod(rt.samp.as_ref().unwrap().seen, &seen) {
                return None;
            }
        }
        if !self.sync_kv(ms, kv, pos0, max.min(CHAIN_ROOM)) {
            return None;
        }
        // The recurrent states on the device, as a step takes them.
        if ms.pend_on && !(states_kept && ms.states_valid) {
            settle_host();
            ms.pend_on = false;
        }
        if !(states_kept && ms.states_valid) {
            kept_down(ms.generation);
            for (&(p, _), st) in ms.states.iter().zip(states.iter()) {
                if !be.htod(p, st) {
                    return None;
                }
            }
        }
        if ms.pend_on {
            for &e in &ms.pend {
                if unsafe { cu.cuStreamWaitEvent(std::ptr::null_mut(), e, 0) } != 0 {
                    return None;
                }
            }
            ms.pend_on = false;
        }
        ms.states_valid = false;
        if !self.strengths.1.is_empty() {
            let v: Vec<f32> = self.strengths.1.iter().map(|s| s.get()).collect();
            if !be.htod(self.strengths.0, &v) {
                return None;
            }
        }
        let host = rt.host as usize;
        let at = |k: usize, off: usize| (host + (k % 2) * per + off) as *mut u8;
        let np = vocab.div_ceil(1024) as u32;
        // Sampled passes: the kernels' arguments, the uniforms drawn so far.
        let sb = rt
            .samp
            .as_ref()
            .map(|b| (b.seen, b.w, b.csum, b.stash, [b.hist, b.sc, b.cand, b.gid, b.gpw]));
        let (mut samp, mut us) = (samp, Vec::<f32>::new());
        // The tokens seen as the kept passes leave them (a repetition penalty's).
        let penalized = samp.as_ref().is_some_and(|s| s.0.penalized());
        let mut seen_host: Vec<u64> = vec![0; if penalized { vocab.div_ceil(64) } else { 0 }];
        if let Some((ds, _)) = &samp {
            for (d, &w) in seen_host.iter_mut().zip(&ds.seen) {
                *d = w;
            }
        }
        let end = self.ops.len();
        let tr = trace();
        let t_start = std::time::Instant::now();
        // The step's graph (as a step of one token with the logits records it, without the
        // states' copies down), recorded at the first pass when it is not there yet; None:
        // the ops launched one by one.
        // Recurrent states: pass k reads the session's buffers (`rt.snap` the other copy) and
        // writes the other ones when k is even, the other way round when odd (`swap`; two
        // graphs, and a pass queued past a stop leaves the kept passes' states where they are);
        // with Mamba-2's (whose kernel updates its state in place) each pass after the first
        // copies the states into `rt.snap` first.
        let swap = !self.states.is_empty() && swap_on() && !self.ops.iter().any(|o| matches!(o, COp::Mamba2 { .. }));
        let key_of = |ms: &CudaSlot, k: usize| -> Vec<u64> {
            let mut key = vec![ms.generation, end as u64, 1, 0];
            key.extend(ms.kv.iter().flat_map(|m| [m.k, m.v]));
            key.extend((0..ms.states.len()).map(|i| ms.state(i)));
            if swap {
                key.extend([u64::MAX, (k % 2) as u64]);
                key.extend(rt.snap.iter().copied());
            }
            if pack {
                key.push(KV_PACK_KEY);
            }
            key
        };
        let io_of = |ms: &CudaSlot, k: usize| -> (Vec<u64>, Vec<u64>) {
            let own: Vec<u64> = (0..ms.states.len()).map(|i| ms.state(i)).collect();
            if k.is_multiple_of(2) {
                (own, rt.snap.clone())
            } else {
                (rt.snap.clone(), own)
            }
        };
        let mut exec: [Option<*mut c_void>; 2] = [None; 2];
        let mut key = [key_of(ms, 0), key_of(ms, 1)];
        // Queues pass k (`u`: its uniform, a sampled chain's): false when a launch or copy failed.
        let submit = |k: usize,
                      ms: &CudaSlot,
                      exec: &mut Option<*mut c_void>,
                      key: &[u64],
                      ds: Option<&crate::sampler::DeviceSampling>,
                      u: f32|
         -> bool {
            let pos = pos0 + k;
            let cs = rope_cs(pos);
            if cs.len() != cs_floats {
                return false;
            }
            // SAFETY: page-locked memory of `2 * per` bytes; the copies that read parity k % 2
            // (pass k - 2's) are done: the host waited for pass k - 2 before it queues pass k.
            unsafe {
                let sp = at(k, 0) as *mut u32;
                *sp = pos as u32;
                *sp.add(1) = pos as u32;
                *sp.add(2) = 1;
                *sp.add(3) = 0;
                std::ptr::copy_nonoverlapping(cs.as_ptr(), at(k, 32) as *mut f32, cs.len());
            }
            let tok_in = ch.tok + 4 * ((k + 1) % 2) as u64;
            let tok_out = ch.tok + 4 * (k % 2) as u64;
            // (A sampled pass's uniform and flag, in the token slots' region after the argmax's.)
            let (amax, uslot, flag) = (ch.tok + 8, ch.tok + 16 + 4 * (k % 2) as u64, ch.tok + 24 + 4 * (k % 2) as u64);
            unsafe { *(at(k, 20) as *mut f32) = u };
            let ok = unsafe {
                cu.cuMemcpyHtoDAsync_v2(self.sp, at(k, 0) as *const c_void, 16, std::ptr::null_mut()) == Some(0)
                    && (ds.is_none_or(|d| d.temperature <= 0.0)
                        || cu.cuMemcpyHtoDAsync_v2(uslot, at(k, 20) as *const c_void, 4, std::ptr::null_mut()) == Some(0))
                    && (cs_floats == 0
                        || cu.cuMemcpyHtoDAsync_v2(self.cs, at(k, 32) as *const c_void, cs_floats * 4, std::ptr::null_mut()) == Some(0))
            };
            if !ok {
                return false;
            }
            if k == 0 {
                // The first pass's token.
                unsafe { *(at(1, 16) as *mut u32) = first };
                if unsafe { cu.cuMemcpyHtoDAsync_v2(tok_in, at(1, 16) as *const c_void, 4, std::ptr::null_mut()) } != Some(0) {
                    return false;
                }
            } else if !rt.snap.is_empty() && !swap {
                // The states before a pass that may be undone.
                for (&(p, n), &d) in ms.states.iter().zip(&rt.snap) {
                    let n64 = n as u64;
                    if !be.launch(ch.f.copy, (n.div_ceil(256) as u32, 1), 256, &mut args![p, d, n64]) {
                        return false;
                    }
                }
            }
            for e in &ch.emb {
                let mut e = *e;
                e.tok = tok_in;
                let blocks = (e.n / 32).div_ceil(64);
                if !be.launch(ch.f.embed, (blocks, 1), 64, &mut args![e]) {
                    return false;
                }
            }
            if swap {
                *self.chain_io.borrow_mut() = Some(io_of(ms, k));
            }
            if exec.is_none() && !self.graph_off.get() {
                *exec = self.graph.borrow().iter().find(|(gk, _)| gk[..] == key[..]).map(|g| g.1);
                if exec.is_none() && be.graph_begin() {
                    self.q8_last.set(Default::default());
                    self.xh_last.set(Default::default());
                    let mut ok = true;
                    for (i, op) in self.ops[..end].iter().enumerate() {
                        self.before_op(i, end);
                        if !self.launch_tokens(op, ms, 1) {
                            ok = false;
                            break;
                        }
                        self.after_op(op, 1);
                    }
                    ok = ok && (!pack || self.kv_pack_launch(1));
                    let made = be.graph_end();
                    match (ok, made) {
                        (true, Some(x)) => {
                            let mut gs = self.graph.borrow_mut();
                            if gs.len() >= self.graphs_kept() {
                                be.graph_free(gs.remove(0).1);
                            }
                            gs.push((key.to_vec(), x));
                            *exec = Some(x);
                        }
                        (_, made) => {
                            if let Some(x) = made {
                                be.graph_free(x);
                            }
                            self.graph_off.set(true);
                        }
                    }
                }
            }
            let ran = match *exec {
                Some(x) => be.graph_launch(x),
                None => {
                    self.q8_last.set(Default::default());
                    self.xh_last.set(Default::default());
                    self.ops[..end].iter().enumerate().all(|(i, op)| {
                        self.before_op(i, end);
                        let ok = self.launch_tokens(op, ms, 1);
                        self.after_op(op, 1);
                        ok
                    }) && (!pack || self.kv_pack_launch(1))
                }
            };
            *self.chain_io.borrow_mut() = None;
            let (part, n) = (ch.part, vocab as u32);
            let picked = match (ds, sb) {
                (None, _) | (_, None) => {
                    be.launch(ch.f.part, (np, 1), 256, &mut args![lx, n, part])
                        && be.launch(ch.f.fin, (1, 1), 1024, &mut args![part, np, tok_out])
                }
                (Some(ds), Some((seen, w, csum, stash, [hist, sc, cand, gid, gpw]))) => {
                    let a = SampArgs {
                        logits: lx,
                        vocab,
                        part,
                        tok: tok_out,
                        amax,
                        uslot,
                        flag,
                        seen,
                        w,
                        csum,
                        stash: stash[k % 2],
                        hist,
                        sc,
                        cand,
                        gid,
                        gpw,
                        cap: cap as u32,
                    };
                    samp_launch(be, &ch.f, ds, &a)
                        && unsafe { cu.cuMemcpyDtoHAsync_v2(at(k, 24) as *mut c_void, flag, 4, std::ptr::null_mut()) } == 0
                }
            };
            ran && picked
                && unsafe {
                    cu.cuMemcpyDtoHAsync_v2(at(k, 16) as *mut c_void, tok_out, 4, std::ptr::null_mut()) == 0
                        && (kv_bytes == 0
                            || if pack {
                                cu.cuMemcpyDtoHAsync_v2(at(k, 32 + cs_bytes) as *mut c_void, pack_out, pack_tok, std::ptr::null_mut())
                            } else {
                                cu.cuMemcpyDtoHAsync_v2(at(k, 32 + cs_bytes) as *mut c_void, self.kvout.0, kv_bytes, std::ptr::null_mut())
                            } == 0)
                        && cu.cuEventRecord(rt.events[k % 2], std::ptr::null_mut()) == 0
                }
        };
        let room = |ms: &CudaSlot, k: usize| ms.kv.iter().all(|m| m.writable(pos0 + k + 1));
        let mut q: std::collections::VecDeque<usize> = std::collections::VecDeque::new();
        let (mut sub, mut kept, mut stopped, mut last, mut ok) = (0usize, 0usize, false, false, true);
        let (mut waited, mut picks) = (0f64, 0usize);
        // Passes in flight: 2, or 1 for the 16 passes after one whose host chose (a pass queued
        // behind such a pass ran from no token of the reply's and runs again: on a DGX Spark,
        // where Llama-3.2-1B's top-p 0.95 at temperature 1 leaves many to the host, a pass lost
        // each time made the chain slower than one-token steps).
        let (mut depth, mut calm) = (2usize, 0usize);
        loop {
            while ok && !stopped && !last && sub < max && q.len() < depth && room(ms, sub) {
                let ds = samp.as_ref().map(|s| s.0);
                if let Some((ds, draw)) = samp.as_mut()
                    && ds.temperature > 0.0
                    && us.len() <= sub
                {
                    us.push(draw(sub));
                }
                ok = submit(sub, ms, &mut exec[sub % 2], &key[sub % 2], ds, us.get(sub).copied().unwrap_or(0.0));
                q.push_back(sub);
                sub += 1;
            }
            let Some(k) = q.pop_front() else {
                if ok && !stopped && !last && sub < max {
                    // The device KV copies are full: made larger with the kept passes' rows (no
                    // pass in flight), and the graph recorded again for them.
                    if !self.sync_kv(ms, kv, pos0 + kept, (max - sub).min(CHAIN_ROOM)) {
                        ok = false;
                        break;
                    }
                    for p in 0..2 {
                        let k2 = key_of(ms, p);
                        if k2 != key[p] {
                            key[p] = k2;
                            exec[p] = None;
                        }
                    }
                    continue;
                }
                break;
            };
            let t0 = std::time::Instant::now();
            ok &= unsafe { cu.cuEventSynchronize(rt.events[k % 2]) } == 0;
            waited += t0.elapsed().as_secs_f64();
            if !ok || stopped {
                continue;
            }
            // SAFETY: pass k has completed.
            let mut tok = unsafe { *(at(k, 16) as *const u32) };
            // A sampled pass with more candidates than the device ranks: the host chooses from
            // the penalized logits it left (the pass queued after it is queued again below).
            let host_pick = samp.is_some() && unsafe { *(at(k, 24) as *const u32) } != 0;
            if let (true, Some((ds, _)), Some((_, _, _, stash, _))) = (host_pick, samp.as_ref(), sb) {
                let mut l = vec![0f32; vocab];
                if !be.dtoh(&mut l, stash[k % 2]) {
                    ok = false;
                    continue;
                }
                tok = ds.pick(&l, us.get(k).copied().unwrap_or(0.0));
                picks += 1;
            }
            kept = k + 1;
            let pos = pos0 + k;
            let mut o = 0;
            for (i, (m, c)) in ms.kv.iter_mut().zip(kv.iter_mut()).enumerate() {
                let row = self.kv[i].0 * self.kv[i].1;
                if pack {
                    if i == 0 {
                        KV_PACKED.fetch_add(1, Ordering::Relaxed);
                    }
                    // SAFETY: pass k has completed: its packed keys and values are in parity k % 2.
                    unsafe { self.kv_pack_put(Some(at(k, 32 + cs_bytes) as usize), i, c, 1, 0, 1) };
                } else {
                    // SAFETY: pass k has completed: its keys and values are in parity k % 2.
                    let (kr, vr) = unsafe {
                        let base = at(k, 32 + cs_bytes) as *const f32;
                        (
                            std::slice::from_raw_parts(base.add(o), row),
                            std::slice::from_raw_parts(base.add(o + row), row),
                        )
                    };
                    c.push(kr, vr, 1);
                }
                c.kept = c.len;
                c.kept_k = c.len;
                m.synced = pos + 1;
                o += 2 * row;
            }
            PASSES.fetch_add(1, Ordering::Relaxed);
            if penalized {
                seen_host[tok as usize / 64] |= 1 << (tok % 64);
            }
            match on(tok) {
                Chain::Go => {}
                Chain::Last => last = true,
                Chain::Stop => stopped = true,
            }
            if host_pick {
                depth = 1;
                calm = 0;
            } else if depth == 1 {
                calm += 1;
                if calm >= 16 {
                    depth = 2;
                }
            }
            if host_pick && !stopped {
                if last && !q.is_empty() {
                    // (The pass queued after it ran from no token of the reply's: undone.)
                    stopped = true;
                } else if !last {
                    // A pass queued after it ran from no token of the reply's: once it is done,
                    // it is queued again (its uniform drawn already; Gated DeltaNet's passes
                    // read the states they read before, Mamba-2's are put back first). The
                    // host's token goes where the device's would have been, and into the
                    // tokens seen.
                    if let Some(k1) = q.pop_front() {
                        ok &= unsafe { cu.cuEventSynchronize(rt.events[k1 % 2]) } == 0;
                        ok = ok
                            && (rt.snap.is_empty()
                                || swap
                                || ms.states.iter().zip(&rt.snap).all(|(&(p, n), &d)| {
                                    let n64 = n as u64;
                                    be.launch(ch.f.copy, (n.div_ceil(256) as u32, 1), 256, &mut args![d, p, n64])
                                }));
                        sub = k1;
                    }
                    unsafe { *(at(k, 16) as *mut u32) = tok };
                    ok = ok
                        && unsafe { cu.cuMemcpyHtoD_v2(ch.tok + 4 * (k % 2) as u64, at(k, 16) as *const c_void, 4) } == 0
                        && (!penalized || be.htod(sb.map_or(0, |b| b.0), &seen_host));
                }
            }
        }
        ms.last = (self.id, 1);
        if kept > 0 {
            self.ran.store(true, Ordering::Relaxed);
        }
        for m in ms.kv.iter_mut() {
            m.synced = m.synced.min(pos0 + kept);
        }
        if !self.states.is_empty() {
            // The kept passes' states: in the other copy after an odd number of passes that
            // swap; before a pass that ran past them, in the copy taken before it.
            let back = if swap { kept % 2 == 1 } else { ok && sub > kept && kept > 0 };
            let mut fine = (swap || ok)
                && (!back
                    || ms.states.iter().zip(&rt.snap).all(|(&(p, n), &d)| {
                        let n64 = n as u64;
                        be.launch(ch.f.copy, (n.div_ceil(256) as u32, 1), 256, &mut args![d, p, n64])
                    }));
            fine = fine && {
                let direct = self.pinned_states(states).is_some();
                self.states_down(&ms.states, states, false, direct)
            };
            if fine {
                ms.states_valid = true;
                kept_forget(ms.generation);
            } else {
                // The host's states are those before the chain; passes were kept on the device's.
                assert!(kept == 0, "CUDA: the recurrent states of a greedy chain could not be read back");
            }
        }
        if tr {
            eprintln!(
                "[cuda chain{}: {kept} passes kept of {sub}, {:.0} us a pass, {:.0} us of it waiting{}]",
                if samp.is_some() {
                    format!(" (sampled, {cap} candidates)")
                } else {
                    String::new()
                },
                t_start.elapsed().as_secs_f64() * 1e6 / sub.max(1) as f64,
                waited * 1e6 / sub.max(1) as f64,
                if picks > 0 {
                    format!(", the host chose {picks}")
                } else {
                    String::new()
                }
            );
        }
        if !ok && kept == 0 {
            return None;
        }
        Some(kept)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ggml::{GgmlType, GgufMatrix};
    use crate::quant::PageVec;

    fn backend() -> Option<CudaBackend> {
        let plat = crate::platform::detect();
        let g = plat.gpus.iter().find(|g| g.kind == crate::platform::GpuKind::Cuda)?;
        match CudaBackend::new(g.index) {
            Ok(b) => Some(b),
            Err(e) if e.to_string().starts_with("libnvrtc") => None,
            Err(e) => panic!("{e}"),
        }
    }

    fn lcg(s: &mut u64) -> f32 {
        *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((*s >> 40) as f32 / (1u64 << 24) as f32) - 0.5
    }

    fn leak<T: Copy + Default>(v: &[T]) -> &'static [T] {
        let mut p = PageVec::<T>::zeroed(v.len());
        p.copy_from_slice(v);
        &Box::leak(Box::new(p))[..]
    }

    /// The chain's kernels against the host: `chain_embed` against `Table::row` (times a scale)
    /// for every table kind it reads, bit for bit, and `chain_amax_part` / `chain_amax_fin`
    /// against `crate::sampler::argmax` (ties, NaNs, infinities, partial blocks).
    #[test]
    fn chain_embed_and_argmax_match_host() {
        let Some(be) = backend() else { return };
        assert!(be.bind());
        let f = be.chain_fns().expect("the chain's kernels compile");
        let mut seed = 11u64;
        let (rows, n) = (9usize, 1024usize);
        let w16: Vec<u16> = (0..rows * n).map(|_| (lcg(&mut seed).to_bits() >> 16) as u16).collect();
        let mut tables: Vec<(String, Table)> = Vec::new();
        for k in [
            GgmlType::F32,
            GgmlType::F16,
            GgmlType::BF16,
            GgmlType::Q8_0,
            GgmlType::Q4_0,
            GgmlType::Q4_1,
            GgmlType::Q5_0,
            GgmlType::Q5_1,
            GgmlType::Q2_K,
            GgmlType::Q4_K,
            GgmlType::Q5_K,
            GgmlType::Q6_K,
        ] {
            let raw = crate::ggml::random_blocks(k, rows * n / k.block_size(), &mut seed);
            tables.push((format!("{k:?}"), Table::Gguf(GgufMatrix::from_bytes(k, &raw, rows, n).unwrap())));
        }
        // Every f16 bit pattern's kind: subnormals, infinities, NaNs.
        let raw16: Vec<u8> = (0..rows * n)
            .flat_map(|i| (((i as u32).wrapping_mul(2654435761) >> 16) as u16).to_le_bytes())
            .collect();
        tables.push((
            "F16 bits".into(),
            Table::Gguf(GgufMatrix::from_bytes(GgmlType::F16, &raw16, rows, n).unwrap()),
        ));
        tables.push(("bf16".into(), Table::Bf16(leak(&w16))));
        tables.push(("q8".into(), Table::Q8(crate::quant::quantize_bf16(&w16, rows, n))));
        tables.push(("q4".into(), Table::Q4(crate::quant::quantize_q4(&w16, rows, n))));
        let mut q4a = crate::quant::quantize_q4(&w16, rows, n);
        let ov: Vec<u16> = (0..rows * n / 64).map(|_| (lcg(&mut seed).to_bits() >> 16) as u16).collect();
        let mut ovp = PageVec::<u16>::zeroed(ov.len());
        ovp.copy_from_slice(&ov);
        q4a.offsets = Some(crate::quant::Offsets {
            v: crate::quant::QBuf::from(ovp),
            group: 64,
        });
        tables.push(("q4 affine".into(), Table::Q4(q4a)));
        let g = Graph::new();
        let out = be.alloc_zeroed(n * 4 + 256).unwrap();
        let tok = out + (n * 4) as u64;
        for (name, t) in &tables {
            let mut owned = Vec::new();
            let scale = if name.starts_with('Q') { 1.0 } else { 39.191835 };
            let mut p = be
                .chain_table(&g, t, n, scale, out, &mut owned)
                .unwrap_or_else(|| panic!("{name}: no device table"));
            p.tok = tok;
            for row in [0usize, 4, rows - 1] {
                assert!(be.htod(tok, &[row as u32]));
                assert!(be.launch(f.embed, ((n as u32 / 32).div_ceil(64), 1), 64, &mut args![p]));
                let mut got = vec![0f32; n];
                assert!(be.dtoh(&mut got, out));
                let mut want = vec![0f32; n];
                t.row(row, &mut want);
                if scale != 1.0 {
                    want.iter_mut().for_each(|v| *v *= scale);
                }
                for (i, (&g, &w)) in got.iter().zip(&want).enumerate() {
                    assert!(
                        g.to_bits() == w.to_bits() || (g.is_nan() && w.is_nan()),
                        "{name} row {row} [{i}]: {g} vs {w}"
                    );
                }
            }
            for p in owned {
                unsafe { be.cu.cuMemFree_v2(p) };
            }
        }
        unsafe { be.cu.cuMemFree_v2(out) };
        // The argmax.
        let lens = [1usize, 1000, 1024, 1025, 151_936, 262_144];
        let x = be.alloc_zeroed(262_144 * 4).unwrap();
        let part = be.alloc_zeroed(part_bytes(262_144) + 256).unwrap();
        let tok = part + part_bytes(262_144) as u64;
        let mut cases: Vec<Vec<f32>> = Vec::new();
        for len in lens {
            let v: Vec<f32> = (0..len).map(|_| lcg(&mut seed)).collect();
            cases.push(v.clone());
            let mut t = v.clone();
            for &i in &[len / 2, len / 3, len - 1, 7.min(len - 1)] {
                t[i] = 9.0;
            }
            cases.push(t);
            let mut nn = v.clone();
            for i in (0..len).step_by(3) {
                nn[i] = f32::NAN;
            }
            cases.push(nn);
            cases.push(vec![f32::NEG_INFINITY; len]);
            let mut inf = vec![f32::NEG_INFINITY; len];
            inf[len - 1] = -1e30;
            cases.push(inf);
            let mut pinf = v.clone();
            pinf[len / 4] = f32::INFINITY;
            pinf[len - 1] = f32::INFINITY;
            cases.push(pinf);
        }
        for (ci, v) in cases.iter().enumerate() {
            assert!(be.htod(x, v));
            let (n, np) = (v.len() as u32, v.len().div_ceil(1024) as u32);
            assert!(be.launch(f.part, (np, 1), 256, &mut args![x, n, part]));
            assert!(be.launch(f.fin, (1, 1), 1024, &mut args![part, np, tok]));
            let mut got = [0u32];
            assert!(unsafe { be.cu.cuMemcpyDtoH_v2(got.as_mut_ptr() as *mut c_void, tok, 4) } == 0);
            assert_eq!(got[0], crate::sampler::argmax(v), "case {ci} (length {})", v.len());
        }
        unsafe {
            be.cu.cuMemFree_v2(x);
            be.cu.cuMemFree_v2(part);
        }
    }

    /// The sampled chains' choice (`samp_launch`) against the host's `DeviceSampling::pick` of
    /// the penalized logits from the same uniform, token for token: temperature draws over the
    /// whole vocabulary, top-k, top-p and min-p cuts and their mixes, greedy with a repetition
    /// penalty, over logits of several spreads with ties, -inf, NaN and +inf, vocabularies
    /// that are not multiples of 1024 and uniforms at the ends of [0, 1). Past the device's
    /// candidates the flag is set and the logits left are the penalized ones, bit for bit;
    /// with a penalty the chosen token is marked as seen.
    #[test]
    fn sampled_picks_match_host() {
        use crate::sampler::DeviceSampling;
        let Some(be) = backend() else { return };
        assert!(be.bind());
        let f = be.chain_fns().expect("the chain's kernels compile");
        let vmax = 262_144usize;
        let x = be.alloc_zeroed(vmax * 4).unwrap();
        let part = be.alloc_zeroed(part_bytes(vmax)).unwrap();
        let slots = be.alloc_zeroed(256).unwrap();
        let seen_d = be.alloc_zeroed(vmax / 8).unwrap();
        let w = be.alloc_zeroed(vmax * 4).unwrap();
        let csum = be.alloc_zeroed(vmax / 256).unwrap();
        let stash = be.alloc_zeroed(vmax * 4).unwrap();
        let (thist, tsc, tcand) = (
            be.alloc_zeroed((1 << 16) * 4).unwrap(),
            be.alloc_zeroed(64).unwrap(),
            be.alloc_zeroed(2 * CCAP * 8).unwrap(),
        );
        let (tgid, tgpw) = (be.alloc_zeroed(vmax * 4).unwrap(), be.alloc_zeroed(vmax * 4).unwrap());
        let a = |vocab: usize, cap: u32| SampArgs {
            logits: x,
            vocab,
            part,
            tok: slots,
            amax: slots + 8,
            uslot: slots + 16,
            flag: slots + 24,
            seen: seen_d,
            w,
            csum,
            stash,
            hist: thist,
            sc: tsc,
            cand: tcand,
            gid: tgid,
            gpw: tgpw,
            cap,
        };
        let mut seed = 5u64;
        let mut checked = (0usize, 0usize);
        // (The kernels' candidates, and 64: most cut draws past them, `samp_more`'s rounds.)
        for (vocab, cap) in [1500usize, 32_000, 151_936, 262_144]
            .into_iter()
            .flat_map(|v| [(v, f.ccap), (v, 64)])
        {
            let mut cases: Vec<(String, Vec<f32>)> = Vec::new();
            for spread in [3.0f32, 12.0, 40.0] {
                cases.push((format!("spread {spread}"), (0..vocab).map(|_| lcg(&mut seed) * spread).collect()));
            }
            // Peaked: a few likely tokens over a long tail, values repeated (ties).
            let mut pk: Vec<f32> = (0..vocab).map(|_| (lcg(&mut seed) * 64.0).round() * 0.25 - 8.0).collect();
            for i in [3usize, vocab / 2, vocab - 1] {
                pk[i] = 9.0;
            }
            pk[vocab / 3] = 8.5;
            cases.push(("peaked, ties".into(), pk.clone()));
            let mut ni = pk.clone();
            for i in (0..vocab).step_by(7) {
                ni[i] = f32::NEG_INFINITY;
            }
            for i in (1..vocab).step_by(101) {
                ni[i] = f32::NAN;
            }
            ni[5] = -0.0;
            ni[6] = 0.0;
            cases.push(("-inf, NaN".into(), ni));
            let mut pinf = pk.clone();
            pinf[vocab / 4] = f32::INFINITY;
            cases.push(("+inf".into(), pinf));
            let mut seen = vec![0u64; vocab.div_ceil(64)];
            for _ in 0..vocab / 50 + 3 {
                let t = ((lcg(&mut seed) + 0.5) * vocab as f32) as usize % vocab;
                seen[t / 64] |= 1 << (t % 64);
            }
            seen[0] |= 1 << 3;
            let configs: &[(f32, usize, f32, f32, f32)] = &[
                (0.0, 0, 1.0, 0.0, 1.3),
                (1.0, 0, 1.0, 0.0, 1.0),
                (0.7, 0, 1.0, 0.0, 1.0),
                (1.6, 0, 1.0, 0.0, 1.2),
                (0.8, 1, 1.0, 0.0, 1.0),
                (0.8, 40, 1.0, 0.0, 1.0),
                (1.0, 20, 0.8, 0.0, 1.1),
                (1.0, 2000, 0.95, 0.0, 1.0),
                (0.6, 0, 0.9, 0.0, 1.0),
                (1.0, 0, 0.5, 0.0, 1.0),
                (1.0, 0, 1.0, 0.05, 1.0),
                (0.9, 64, 0.9, 0.02, 1.25),
                (1.0, 0, 0.999, 0.0, 1.0),
            ];
            for (name, logits) in &cases {
                for &(temperature, top_k, top_p, min_p, pen) in configs {
                    let ds = DeviceSampling {
                        temperature,
                        top_k,
                        top_p,
                        min_p,
                        repetition_penalty: pen,
                        seen: if pen != 1.0 { seen.clone() } else { Vec::new() },
                    };
                    let mut pl = logits.clone();
                    if pen != 1.0 {
                        crate::sampler::apply_repetition_penalty(&mut pl, &seen, pen);
                    }
                    let us = [
                        0.0f32,
                        0.999_999_94,
                        0.5,
                        (lcg(&mut seed) + 0.5).clamp(0.0, 0.999),
                        (lcg(&mut seed) + 0.5).clamp(0.0, 0.999),
                    ];
                    for &u in us.iter().take(if temperature > 0.0 { 5 } else { 1 }) {
                        assert!(be.htod(x, logits));
                        assert!(be.htod(seen_d, &seen));
                        assert!(be.htod(slots + 16, &[u]));
                        assert!(samp_launch(&be, &f, &ds, &a(vocab, cap)));
                        let mut got = [0u32; 8];
                        assert!(unsafe { be.cu.cuMemcpyDtoH_v2(got.as_mut_ptr() as *mut c_void, slots, 32) } == 0);
                        let want = ds.pick(&pl, u);
                        let what =
                            format!("vocab {vocab} cap {cap}, {name}, t {temperature} k {top_k} p {top_p} min-p {min_p} pen {pen}, u {u}");
                        if got[6] != 0 {
                            let mut st = vec![0f32; vocab];
                            assert!(be.dtoh(&mut st, stash));
                            assert!(
                                st.iter().zip(&pl).all(|(a, b)| a.to_bits() == b.to_bits()),
                                "{what}: the logits left"
                            );
                            checked.1 += 1;
                        } else {
                            assert_eq!(got[0], want, "{what}");
                            if pen != 1.0 {
                                let mut sd = vec![0u64; seen.len()];
                                assert!(unsafe { be.cu.cuMemcpyDtoH_v2(sd.as_mut_ptr() as *mut c_void, seen_d, sd.len() * 8) } == 0);
                                assert!(sd[want as usize / 64] & (1 << (want % 64)) != 0, "{what}: marked");
                            }
                            checked.0 += 1;
                        }
                    }
                }
            }
        }
        eprintln!("{} picks on the device, {} left to the host", checked.0, checked.1);
        // `OXINFER_SAMP_BENCH=1`: the device's time a pick (vocabulary of 128,256).
        if std::env::var("OXINFER_SAMP_BENCH").is_ok_and(|v| v == "1") {
            let vocab = 128_256usize;
            let logits: Vec<f32> = (0..vocab).map(|_| lcg(&mut seed) * 30.0).collect();
            for (name, ds) in [
                (
                    "greedy",
                    DeviceSampling {
                        temperature: 0.0,
                        top_k: 0,
                        top_p: 1.0,
                        min_p: 0.0,
                        repetition_penalty: 1.1,
                        seen: vec![0; vocab / 64],
                    },
                ),
                (
                    "whole",
                    DeviceSampling {
                        temperature: 1.0,
                        top_k: 0,
                        top_p: 1.0,
                        min_p: 0.0,
                        repetition_penalty: 1.0,
                        seen: Vec::new(),
                    },
                ),
                (
                    "top-k 64",
                    DeviceSampling {
                        temperature: 0.7,
                        top_k: 64,
                        top_p: 0.95,
                        min_p: 0.0,
                        repetition_penalty: 1.0,
                        seen: Vec::new(),
                    },
                ),
                (
                    "top-p 0.9",
                    DeviceSampling {
                        temperature: 0.6,
                        top_k: 0,
                        top_p: 0.9,
                        min_p: 0.0,
                        repetition_penalty: 1.0,
                        seen: Vec::new(),
                    },
                ),
                (
                    "T 3, top-p 0.95 (past the kernels' candidates: samp_more)",
                    DeviceSampling {
                        temperature: 3.0,
                        top_k: 0,
                        top_p: 0.95,
                        min_p: 0.0,
                        repetition_penalty: 1.0,
                        seen: Vec::new(),
                    },
                ),
            ] {
                assert!(be.htod(x, &logits));
                assert!(be.htod(slots + 16, &[0.43f32]));
                assert!(be.htod(seen_d, &vec![0u64; vocab.div_ceil(64)]));
                let reps = 200;
                assert!(samp_launch(&be, &f, &ds, &a(vocab, f.ccap)));
                assert!(unsafe { be.cu.cuCtxSynchronize() } == 0);
                let t = std::time::Instant::now();
                for _ in 0..reps {
                    assert!(samp_launch(&be, &f, &ds, &a(vocab, f.ccap)));
                }
                assert!(unsafe { be.cu.cuCtxSynchronize() } == 0);
                let mut got = [0u32; 8];
                assert!(unsafe { be.cu.cuMemcpyDtoH_v2(got.as_mut_ptr() as *mut c_void, slots, 32) } == 0);
                eprintln!(
                    "{name}: {:.1} us a pick{}",
                    t.elapsed().as_secs_f64() * 1e6 / reps as f64,
                    if got[6] != 0 { " (left to the host)" } else { "" }
                );
                // Each kernel alone (the inputs as the pick left them).
                let (n, np) = (vocab as u32, vocab.div_ceil(1024) as u32);
                let inv_t = 1.0 / ds.temperature.max(1e-3);
                let pen = 1.0f32;
                let (amax, uslot, flag, tok) = (slots + 8, slots + 16, slots + 24, slots);
                let time = |what: &str, k: &dyn Fn() -> bool| {
                    assert!(k());
                    assert!(unsafe { be.cu.cuCtxSynchronize() } == 0);
                    let t = std::time::Instant::now();
                    for _ in 0..reps {
                        assert!(k());
                    }
                    assert!(unsafe { be.cu.cuCtxSynchronize() } == 0);
                    eprintln!("  {what}: {:.1} us", t.elapsed().as_secs_f64() * 1e6 / reps as f64);
                };
                time("argmax", &|| {
                    be.launch(f.part, (np, 1), 256, &mut args![x, n, part]) && be.launch(f.fin, (1, 1), 1024, &mut args![part, np, amax])
                });
                time("weights", &|| be.launch(f.w, (np, 1), 256, &mut args![x, n, amax, inv_t, w, csum]));
                time("draw", &|| {
                    be.launch(f.draw, (1, 1), 1024, &mut args![w, n, csum, np, uslot, tok, flag, seen_d, pen])
                });
                if ds.top_k == 0 && ds.top_p < 1.0 {
                    // The cut draw's kernels, each with those before it.
                    let (top_p, min_p, cap, kk, one, rounds) = (ds.top_p, ds.min_p, f.ccap, n, 1u32, more_rounds());
                    let (sc, hist, cand) = (tsc, thist, tcand);
                    let k = |upto: usize| {
                        let steps: [&dyn Fn() -> bool; 6] = [
                            &|| be.launch(f.tau, (1, 1), 1024, &mut args![csum, np, n, top_p, min_p, sc]),
                            &|| be.launch(f.hist, (np, 1), 256, &mut args![x, w, n, sc, one, hist]),
                            &|| be.launch(f.thr, (1, 1), 1024, &mut args![hist, cap, sc]),
                            &|| be.launch(f.compact, (np, 1), 256, &mut args![x, w, n, sc, one, cand]),
                            &|| {
                                be.launch_shm(
                                    f.cut,
                                    (1, 1, 1),
                                    1024,
                                    12 * f.ccap,
                                    &mut args![
                                        x, n, amax, inv_t, kk, top_p, min_p, sc, cand, uslot, tok, flag, stash, seen_d, pen, cap, tgid,
                                        tgpw, one
                                    ],
                                )
                            },
                            &|| {
                                be.launch_shm(
                                    f.more,
                                    (1, 1, 1),
                                    1024,
                                    12 * f.ccap,
                                    &mut args![
                                        x, n, amax, inv_t, top_p, min_p, sc, w, uslot, tok, flag, stash, seen_d, pen, cap, tgid, tgpw,
                                        rounds
                                    ],
                                )
                            },
                        ];
                        steps[..upto].iter().all(|s| s())
                    };
                    for (upto, what) in [
                        (1, "tau"),
                        (2, "+ hist"),
                        (3, "+ thr"),
                        (4, "+ compact"),
                        (5, "+ cut"),
                        (6, "+ more"),
                    ] {
                        time(what, &|| k(upto));
                    }
                }
            }
        }
        assert!(checked.1 > 0 && checked.0 > checked.1);
        for p in [x, part, slots, seen_d, w, csum, stash, thist, tsc, tcand, tgid, tgpw] {
            unsafe { be.cu.cuMemFree_v2(p) };
        }
    }
}
