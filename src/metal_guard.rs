//! The one place where Metal kernels are dispatched.
//!
//! A kernel is dispatched with a number of threads a threadgroup, and its pipeline takes at
//! most `maxTotalThreadsPerThreadgroup` of them on a device, which goes by the kernel's
//! registers and threadgroup memory and by the GPU (448 for `dec_gdn_rule` on the paravirtual
//! GPU of macOS virtual machines, 1024 on an M3 Ultra). Without Metal's validation layer a
//! dispatch above it is not refused: it computes something else and reports no error (that
//! kernel's steps there: logits 1 away from the CPU's, another likeliest token).
//!
//! So every pipeline of the crate is set on its encoder through [`Guard::pipe`], which notes
//! what it takes, and every dispatch goes through [`Guard::dispatch`] or
//! [`Guard::dispatch_indirect`], which hold it to that: one above the limit is left out and
//! takes the device out of use for the process ([`crate::gpu::distrust`]), said once: slow and
//! right rather than fast and wrong. The plans ask for kernels the device takes
//! ([`Guard::limit`], [`fit`]), so this is the net under them. No other file of the crate
//! names the selectors (`tests/metal_dispatch_guard.rs` reads the sources for that).
//!
//! A kernel that computes the same in smaller threadgroups ([`ANY`], [`FLAT`]) is dispatched
//! in them instead of being left out. One written for 8 SIMD-groups (256 threads) whose
//! shader names that count `OX_SG` ([`NARROW`], [`NARROW_X`]) has a second pipeline where the
//! device takes fewer: the same source compiled with `OX_SG` 4 ([`kernel_pipeline`]), which a
//! dispatch with 256 threads is sent to on 128. Below 128 threads there is nothing but the
//! net.
//!
//! - `OXINFER_METAL_MAX_THREADS=N`: every pipeline is taken to have at most N threads a
//!   threadgroup, to run on one GPU what a device with lower limits runs;
//! - `OXINFER_METAL_THREADS_STRICT=1`: a dispatch above the limit, or one whose pipeline is
//!   not known, panics instead (the tests' way of finding one; the line is also on stderr
//!   itself). `=list`: each is listed on stderr once and dispatched as asked, to see every
//!   one of a run under an emulated limit (on a device with the lower limit itself the
//!   results would be wrong).
//! - `OXINFER_METAL_THREADS_LOG=1`: prints each kernel's name, the threads it is dispatched
//!   with and its limit, once per pair.

use super::{Id, IntoInnerUnsafe, MsgDispatch, MsgSetPipe, MsgU, MtlSize, Objc, Sel};
use std::cell::Cell;
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};

/// The encoder calls that set a pipeline and dispatch it, with their selectors.
#[derive(Clone, Copy)]
pub(crate) struct Guard {
    set_pipe: MsgSetPipe,
    dispatch: MsgDispatch,
    dispatch_ind: unsafe extern "C" fn(Id, Sel, Id, usize, *const MtlSize),
    max: MsgU,
    s_pipe: Sel,
    s_dispatch: Sel,
    s_dispatch_ind: Sel,
    s_max: Sel,
}

/// The encoders this thread is filling: (encoder, pipeline set last, its limit, the
/// SIMD-groups of its threadgroups if it is a narrow variant, else 8).
const SLOTS: usize = 8;
thread_local! {
    static CUR: Cell<[(usize, usize, usize, usize); SLOTS]> = const { Cell::new([(0, 0, 0, 8); SLOTS]) };
    static NEXT: Cell<usize> = const { Cell::new(0) };
}

/// `OXINFER_METAL_MAX_THREADS`, where set.
#[cfg(test)]
pub(crate) fn cap() -> Option<usize> {
    env_cap()
}

fn env_cap() -> Option<usize> {
    static CAP: OnceLock<Option<usize>> = OnceLock::new();
    *CAP.get_or_init(|| {
        std::env::var("OXINFER_METAL_MAX_THREADS")
            .ok()
            .and_then(|v| v.parse().ok())
            .filter(|&c| c > 0)
    })
}

fn strict() -> bool {
    static S: OnceLock<bool> = OnceLock::new();
    *S.get_or_init(|| std::env::var("OXINFER_METAL_THREADS_STRICT").is_ok_and(|v| v != "0" && v != "list"))
}

/// `OXINFER_METAL_THREADS_STRICT=list`: what would be refused is listed and dispatched.
fn listing() -> bool {
    static S: OnceLock<bool> = OnceLock::new();
    *S.get_or_init(|| std::env::var("OXINFER_METAL_THREADS_STRICT").is_ok_and(|v| v == "list"))
}

/// A line on the process's stderr itself (a test's captured output is lost when the process
/// dies of an encoder dropped by a panic).
fn say(line: &str) {
    use std::io::Write;
    let _ = writeln!(std::io::stderr().lock(), "{line}");
}

fn logging() -> bool {
    static S: OnceLock<bool> = OnceLock::new();
    *S.get_or_init(|| std::env::var_os("OXINFER_METAL_THREADS_LOG").is_some())
}

fn names() -> &'static Mutex<HashMap<usize, String>> {
    static NAMES: OnceLock<Mutex<HashMap<usize, String>>> = OnceLock::new();
    NAMES.get_or_init(Default::default)
}

/// Notes the kernel's name of a pipeline just made (for the messages).
pub(crate) fn name_pipeline(p: Id, name: &str) {
    if !p.is_null() {
        names()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(p as usize, name.to_string());
    }
}

/// The threads of the threadgroups the kernels of [`NARROW`] are written for, as every
/// library is compiled first (`OX_NT` in the shaders: 32 `OX_SG`).
pub(crate) const WIDE: usize = 256;

static NARROW_ON: AtomicBool = AtomicBool::new(false);
const GRID_X: usize = 0x100;

fn narrows() -> &'static Mutex<HashMap<usize, usize>> {
    static N: OnceLock<Mutex<HashMap<usize, usize>>> = OnceLock::new();
    N.get_or_init(Default::default)
}

/// Notes a pipeline made of a library compiled with `OX_SG` = `sg` (a narrow variant of the
/// kernel `name`: threadgroups of 32 `sg` threads where the kernel is dispatched with
/// [`WIDE`]).
pub(crate) fn name_narrow(p: Id, name: &str, sg: usize) {
    if !p.is_null() {
        name_pipeline(p, name);
        // (With `GRID_X`: its grid's first dimension counts SIMD-groups, `NARROW_X`.)
        let x = if in_list(NARROW_X, name) { GRID_X } else { 0 };
        narrows().lock().unwrap_or_else(|e| e.into_inner()).insert(p as usize, sg | x);
        NARROW_ON.store(true, Ordering::Relaxed);
    }
}

/// The SIMD-groups of `pipe`'s threadgroups: 8, or what its narrow variant was compiled with.
fn sg_of(pipe: Id) -> usize {
    if !NARROW_ON.load(Ordering::Relaxed) {
        return 8;
    }
    narrows()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&(pipe as usize))
        .copied()
        .unwrap_or(8)
}

/// The source of a library with its [`NARROW`] kernels on threadgroups of `sg` SIMD-groups.
pub(crate) fn narrow_src(src: &str, sg: usize) -> String {
    format!("#define OX_SG {sg}\n{src}")
}

/// The SIMD-groups to try for the narrow variant of the kernel `name`, widest first, where
/// its pipeline takes `limit` threads a threadgroup: none where it takes [`WIDE`], or for a
/// kernel that is not of [`NARROW`].
pub(crate) fn narrow_for(name: &str, limit: usize) -> impl Iterator<Item = usize> {
    let on = limit < WIDE && kind_of(name) == Kind::Fixed && (in_list(NARROW, name) || in_list(NARROW_X, name));
    // (4 SIMD-groups, 128 threads: what the kernels were run with against the CPU. Some
    // take a head or an expert a SIMD-group and have no fewer.)
    [4usize].into_iter().filter(move |sg| on && 32 * sg <= limit)
}

fn name_of(p: usize) -> String {
    names()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&p)
        .cloned()
        .unwrap_or_else(|| "(unnamed)".to_string())
}

/// The threads a threadgroup to dispatch a kernel with, where the kernel works with any
/// multiple of `unit` up to `want`: `want` where the pipeline takes it (`limit`), else the
/// largest multiple of `unit` it takes (`unit` itself at least: the guard then refuses it).
pub(crate) fn fit(want: usize, unit: usize, limit: usize) -> usize {
    if want <= limit { want } else { (limit / unit * unit).max(unit) }
}

/// [`fit`] among powers of two times `unit` (kernels that halve: `want` must be `unit << k`).
pub(crate) fn fit_pow2(want: usize, unit: usize, limit: usize) -> usize {
    let mut t = want;
    while t > limit && t > unit {
        t /= 2;
    }
    t
}

#[cold]
fn exceeded(pipe: usize, threads: usize, max: usize) {
    let name = name_of(pipe);
    if strict() {
        say(&format!("[metal over {name}: {threads} threads a threadgroup, limit {max}]"));
        panic!("metal: kernel {name} dispatched with {threads} threads a threadgroup, its pipeline takes {max}");
    }
    static SAID: AtomicBool = AtomicBool::new(false);
    if !SAID.swap(true, Ordering::Relaxed) {
        crate::gpu::distrust(format!(
            "metal: kernel {name} was dispatched with {threads} threads a threadgroup where this GPU takes {max} of it, \
             which computes something else: every model of this process computes on the CPU from now on, slower; \
             `oxinfer doctor --model ...` prints a report to send (docs/platforms.md, Threads a threadgroup)"
        ));
    }
}

#[cold]
fn unknown(threads: usize) {
    if strict() {
        say(&format!("[metal over (unknown pipeline): {threads} threads a threadgroup]"));
        panic!("metal: a dispatch with {threads} threads a threadgroup on an encoder whose pipeline this thread did not set");
    }
    static SAID: AtomicBool = AtomicBool::new(false);
    if !SAID.swap(true, Ordering::Relaxed) {
        crate::gpu::warn(format!(
            "metal: a dispatch with {threads} threads a threadgroup could not be held to its pipeline's limit \
             (the pipeline was set by another thread); please report it"
        ));
    }
}

#[cold]
fn log(pipe: usize, threads: usize, max: usize) {
    static SEEN: OnceLock<Mutex<HashSet<(usize, usize)>>> = OnceLock::new();
    if SEEN
        .get_or_init(Default::default)
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert((pipe, threads))
    {
        say(&format!(
            "[metal dispatch {}: {threads} threads a threadgroup, limit {max}]",
            name_of(pipe)
        ));
    }
}

/// Kernels that take their element from the thread's position in the grid alone
/// (`thread_position_in_grid`, nothing of the threadgroup) and leave what is past their
/// count alone: they compute the same in threadgroups of any size, so one dispatched with
/// more threads a threadgroup than its pipeline takes goes out in smaller threadgroups over
/// the same extent. (`tests/metal_dispatch_guard.rs` reads each one's signature.)
pub(crate) const FLAT: &[&str] = &[
    "ca_copy",
    "d41_block_max",
    "d41_hc_post",
    "dec_copy",
    "dec_embed",
    "dec_ew",
    "dec_ew_t",
    "dec_gdn_conv",
    "dec_gdn_conv_t",
    "dec_glu",
    "dec_glu_t",
    "dec_mamba_conv",
    "dec_neuron_edit",
    "idr_gate",
    "idr_jin",
    "idr_logit",
    "idr_store",
    "ink_combine",
    "ink_conv",
    "ink_copy",
    "ink_gmix",
    "ink_kv_ring",
    "ink_lora_b",
    "ink_pf",
    "ink_ring_store",
    "ink_xcombine",
    "ink_xlora_b",
    "lb_act",
    "lb_half",
    "lb_mean3",
    "lq_hca2",
    "lq_pcomb",
    "lq_xsum",
    "ltx_side_gain",
    "lu_gn_part",
    "lu_res",
    "lv_d2s",
    "lv_out",
    "lv_s2d",
    "mk_gather",
    "mma_splitk_sum",
    "ox_add",
    "ox_cat",
    "ox_conv",
    "ox_resize",
    "ox_round",
    "ox_unary",
    "pf_add_rows",
    "pf_conv",
    "pf_conv_state",
    "pf_kv_half",
    "pfx_lora_add",
    "tile_blocks",
    "un_concat",
    "un_gemm_red",
    "un_half",
    "un_im2col",
    "un_prep",
    "vi_compact",
    "vi_conv",
    "vi_copy",
    "vi_rope_kv",
    "vi_scan",
    "vi_tail",
    "xlora_act",
    "xlora_up",
];

/// Kernels of one threadgroup a row (or one in all) that share the row out by
/// `threads_per_threadgroup`: any multiple of 32 threads computes the row (a sum over the
/// row is then taken in another order: within rounding; copies, selections and maxima are
/// the same bits). One dispatched with more threads than its pipeline takes goes out with
/// the largest multiple of 32 it takes, over the same grid.
pub(crate) const ANY: &[&str] = &[
    "ca_conv_half",
    "ca_glu_half",
    "ca_qk",
    "ca_res_norm",
    "ca_sub_bias",
    "d41_amax",
    "d41_amax_fin",
    "d41_collapse",
    "d41_embed_",
    "d41_engram",
    "d41_mask",
    "d41_pool",
    "d41_topk",
    "dec_add_norm",
    "dec_add_norm_t",
    "dec_amax_fin",
    "dec_attn_combine",
    "dec_fold",
    "dec_hc_post_norm",
    "dec_loop_blend",
    "dec_loop_blend_t",
    "dec_mamba2",
    "dec_norm_add_norm",
    "dec_ple_gate",
    "dec_ple_gate_t",
    "dec_qk_rope",
    "dec_qk_rope_h",
    "dec_qk_rope_t",
    "dec_qk_rope_t_h",
    "dec_qsa_topk",
    "dec_rms_norm",
    "dec_rms_norm_rt",
    "dec_steer",
    "dec_topk_s",
    "idr_argmax",
    "idr_mix",
    "idr_norm",
    "ink_amax",
    "ink_embed_",
    "ink_gmix_norm",
    "ink_mix",
    "ink_mix5",
    "ink_mix8",
    "ink_norm",
    "ink_situ_half",
    "lq_fold",
    "lq_hca",
    "lq_hca1",
    "lq_xmid",
    "lq_xunf",
    "mk_argmax",
    "pf_topk_s",
    "pfx_lora_down",
    "silu_half",
    "x_half",
    "xlora_down",
];

/// Kernels written for threadgroups of 8 SIMD-groups ([`WIDE`] threads) whose shaders name
/// that count `OX_SG` (and `OX_NT` the threads): where a device takes fewer threads of one,
/// its pipeline is made of the same source compiled with fewer ([`narrow_for`]; the keys,
/// rows or values a SIMD-group takes are then shared out over fewer of them: the sums in
/// another order), and a dispatch with [`WIDE`] threads goes out with that variant's.
pub(crate) const NARROW: &[&str] = &[
    "d41_attn_comb",
    "d41_dots",
    "d41_norm_rope",
    "dec_attn_",
    "dec_attnr_",
    "dec_attv_",
    "dec_attvr_",
    "ink_attf_4_",
    "ink_attn_4_",
    "ink_attv_4_",
    "ink_gfg",
    "ink_softcap",
    "lora_down",
    "pf_add_norm_half",
    "pf_attn_",
    "pf_glu_half",
    "pf_moe_tail",
    "pf_norm_half",
    "pf_route",
    "pfa_",
];

/// The kernels of [`NARROW`] whose SIMD-groups each take rows (heads, outputs, queries) of
/// their own, the grid's first dimension counting 8 SIMD-groups' worth: a narrow variant's
/// grid has 8 / `OX_SG` times as many threadgroups there.
pub(crate) const NARROW_X: &[&str] = &[
    "d41_attn",
    "d41_idx_score",
    "ds4_attn",
    "ink_gsc",
    "ink_mvf",
    "lora_up",
    "lq_hcb",
    "lq_mv",
    "lq_mv2",
    "lq_mvt1",
    "lq_mvt2",
    "lq_mvt4",
    "lq_mvt8",
    "lq_pgemm",
    "lq_pnv",
    "lq_xdn",
    "lq_xgu",
    "pffs_",
];

/// Whether `name` is in `list` (a name ending in `_` there: every kernel that starts with it).
fn in_list(list: &[&str], name: &str) -> bool {
    list.iter().any(|k| *k == name || (k.ends_with('_') && name.starts_with(k)))
}

/// How a kernel takes fewer threads a threadgroup than it was dispatched with.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) enum Kind {
    /// It does not: its threadgroups are of the size it was written for.
    Fixed,
    /// [`ANY`].
    Any,
    /// [`FLAT`].
    Flat,
}

/// The [`Kind`] of the kernel `name` (a name ending in `_` in the lists: every kernel that
/// starts with it).
pub(crate) fn kind_of(name: &str) -> Kind {
    let has = |list: &[&str]| in_list(list, name);
    if has(FLAT) {
        Kind::Flat
    } else if has(ANY) {
        Kind::Any
    } else {
        Kind::Fixed
    }
}

/// What to dispatch of `groups` threadgroups of `threads` threads of a kernel of `kind` whose
/// pipeline takes `max`: the same where it takes them; smaller threadgroups for the kernels
/// that compute the same in them (`grid`: the groups can be changed too); None otherwise.
pub(crate) fn fitted(
    kind: Kind,
    groups: (usize, usize, usize),
    threads: usize,
    max: usize,
    grid: bool,
) -> Option<((usize, usize, usize), usize)> {
    if threads <= max {
        return Some((groups, threads));
    }
    let t = max / 32 * 32;
    match kind {
        Kind::Any if t > 0 => Some((groups, t)),
        Kind::Flat if t > 0 && grid => Some((((groups.0 * threads).div_ceil(t), groups.1, groups.2), t)),
        _ => None,
    }
}

/// [`fitted`] for the pipeline this thread set last on `enc` (None: the dispatch is left out
/// and the device is out of use, or strict mode panics).
fn take(enc: Id, groups: (usize, usize, usize), threads: usize, grid: bool) -> Option<((usize, usize, usize), usize)> {
    let cur = CUR.with(|c| c.get());
    let Some(&(_, pipe, max, sg)) = cur.iter().find(|s| s.0 == enc as usize && s.0 != 0) else {
        unknown(threads);
        return Some((groups, threads));
    };
    if sg != 8 {
        // A narrow variant: written for `WIDE` threads, compiled for 32 `sg` (and, with
        // `GRID_X`, for 8 / `sg` times the threadgroups along the grid's first dimension).
        let (x, sg) = (sg & GRID_X != 0, sg & 0xff);
        if threads == WIDE && max >= WIDE && (grid || !x) {
            if logging() {
                log(pipe, 32 * sg, 32 * sg);
            }
            let gx = if x { groups.0 * 8 / sg } else { groups.0 };
            return Some(((gx, groups.1, groups.2), 32 * sg));
        }
        exceeded(pipe, threads, if max >= WIDE { 32 * sg } else { 0 });
        return None;
    }
    if threads <= max {
        if logging() {
            log(pipe, threads, max);
        }
        return Some((groups, threads));
    }
    // (Rare: the kernel's name is looked up only here.)
    let got = fitted(kind_of(&name_of(pipe)), groups, threads, max, grid);
    match got {
        Some((_, t)) if logging() => log(pipe, t, max),
        Some(_) => {}
        None if listing() => {
            static SEEN: OnceLock<Mutex<HashSet<(usize, usize)>>> = OnceLock::new();
            if SEEN
                .get_or_init(Default::default)
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert((pipe, threads))
            {
                say(&format!(
                    "[metal over {}: {threads} threads a threadgroup, limit {max}]",
                    name_of(pipe)
                ));
            }
            return Some((groups, threads));
        }
        None => exceeded(pipe, threads, max),
    }
    got
}

fn note(enc: Id, pipe: Id, max: usize, sg: usize) {
    CUR.with(|c| {
        let mut cur = c.get();
        let i = match cur.iter().position(|s| s.0 == enc as usize) {
            Some(i) => i,
            None => NEXT.with(|n| {
                let i = n.get();
                n.set((i + 1) % SLOTS);
                i
            }),
        };
        cur[i] = (enc as usize, pipe as usize, max, sg);
        c.set(cur);
    });
}

/// The pipeline of the function `name` of the library `lib`, or the text of why there is none.
fn function_pipeline(o: &Objc, device: Id, lib: Id, name: &str) -> Result<Id, String> {
    use super::{Msg0, Msg1, MsgNewPipe, MsgVoid};
    let get_class: unsafe extern "C" fn(*const std::ffi::c_char) -> Id = unsafe { o.objc.get(c"objc_getClass") }
        .map_err(|e| e.to_string())?
        .into_inner_unsafe();
    let msg_str: unsafe extern "C" fn(Id, Sel, *const std::ffi::c_char) -> Id = o.msg_send();
    let cname = std::ffi::CString::new(name).map_err(|e| e.to_string())?;
    // SAFETY: the class and a C string; an autoreleased NSString.
    let ns = unsafe { msg_str(get_class(c"NSString".as_ptr()), o.sel(c"stringWithUTF8String:"), cname.as_ptr()) };
    let msg_fn: Msg1 = o.msg_send();
    // SAFETY: a live library.
    let f = unsafe { msg_fn(lib, o.sel(c"newFunctionWithName:"), ns) };
    if f.is_null() {
        return Err(format!("kernel {name} not found"));
    }
    let new_pipe: MsgNewPipe = o.msg_send();
    let mut err: Id = std::ptr::null_mut();
    // SAFETY: a live device and function.
    let p = unsafe { new_pipe(device, o.sel(c"newComputePipelineStateWithFunction:error:"), f, &mut err) };
    let void: MsgVoid = o.msg_send();
    // SAFETY: the function made above, not used after.
    unsafe { void(f, o.sel(c"release")) };
    if p.is_null() {
        let why = if err.is_null() {
            "no error given".to_string()
        } else {
            let msg0: Msg0 = o.msg_send();
            // SAFETY: `localizedDescription` returns an NSString owned by the NSError.
            unsafe { o.nsstring_to_string(msg0(err, o.sel(c"localizedDescription"))) }
        };
        return Err(format!("the pipeline of kernel {name} failed: {why}"));
    }
    // (A new pipeline at the address of a released one is not that one's narrow variant.)
    if NARROW_ON.load(Ordering::Relaxed) {
        narrows().lock().unwrap_or_else(|e| e.into_inner()).remove(&(p as usize));
    }
    name_pipeline(p, name);
    Ok(p)
}

/// The pipeline of the kernel `name` of the library `lib`, named for the guard. Where the
/// device takes fewer than [`WIDE`] threads of a kernel of [`NARROW`], the pipeline is the one
/// of the kernel's narrow variant instead: of `narrow(sg)`, the same source compiled with
/// `OX_SG` = `sg` ([`narrow_src`]; compiled once a library and `sg`, the first time a kernel
/// needs it), the widest the device takes.
pub(crate) fn kernel_pipeline(
    o: &Objc,
    device: Id,
    g: &Guard,
    lib: Id,
    name: &str,
    narrow: &dyn Fn(usize) -> Option<Id>,
) -> Result<Id, String> {
    let p = function_pipeline(o, device, lib, name)?;
    name_pipeline(p, name);
    for sg in narrow_for(name, g.limit(p)) {
        static LIBS: OnceLock<Mutex<HashMap<(usize, usize), usize>>> = OnceLock::new();
        let l = {
            let mut libs = LIBS.get_or_init(Default::default).lock().unwrap_or_else(|e| e.into_inner());
            *libs.entry((lib as usize, sg)).or_insert_with(|| {
                // (The table goes by the library's address: the library is kept, so that no
                // later one of another source takes the address and this one's variant.)
                let msg0: super::Msg0 = o.msg_send();
                // SAFETY: `retain` on a live library.
                unsafe { msg0(lib, o.sel(c"retain")) };
                narrow(sg).map_or(0, |l| l as usize)
            })
        };
        if l == 0 {
            continue;
        }
        if let Ok(q) = function_pipeline(o, device, l as Id, name)
            && g.limit(q) >= 32 * sg
        {
            name_narrow(q, name, sg);
            if std::env::var_os("OXINFER_DEBUG").is_some() || logging() {
                say(&format!(
                    "[metal: kernel {name} on threadgroups of {} threads, this device takes {} of its {WIDE}]",
                    32 * sg,
                    g.limit(p)
                ));
            }
            return Ok(q);
        }
    }
    Ok(p)
}

impl Guard {
    pub(crate) fn new(o: &Objc) -> Self {
        Guard {
            set_pipe: o.msg_send(),
            dispatch: o.msg_send(),
            dispatch_ind: o.msg_send(),
            max: o.msg_send(),
            s_pipe: o.sel(c"setComputePipelineState:"),
            s_dispatch: o.sel(c"dispatchThreadgroups:threadsPerThreadgroup:"),
            s_dispatch_ind: o.sel(c"dispatchThreadgroupsWithIndirectBuffer:indirectBufferOffset:threadsPerThreadgroup:"),
            s_max: o.sel(c"maxTotalThreadsPerThreadgroup"),
        }
    }

    /// The threads a threadgroup of `pipe` may have on this device
    /// (`maxTotalThreadsPerThreadgroup`), at most `OXINFER_METAL_MAX_THREADS` where set. A
    /// narrow variant ([`name_narrow`]) is dispatched as the kernel it stands for: [`WIDE`]
    /// where the device takes its own threadgroups, else 0.
    pub(crate) fn limit(&self, pipe: Id) -> usize {
        self.limit_sg(pipe).0
    }

    fn limit_sg(&self, pipe: Id) -> (usize, usize) {
        // SAFETY: a property read of a live pipeline state.
        let max = unsafe { (self.max)(pipe, self.s_max) } as usize;
        let max = env_cap().map_or(max, |c| max.min(c));
        match sg_of(pipe) {
            8 => (max, 8),
            sg => (if max >= 32 * (sg & 0xff) { WIDE } else { 0 }, sg),
        }
    }

    /// What the device itself takes of `pipe`, whatever `OXINFER_METAL_MAX_THREADS` says.
    #[cfg(test)]
    pub(crate) fn device_limit(&self, pipe: Id) -> usize {
        // SAFETY: a property read of a live pipeline state.
        unsafe { (self.max)(pipe, self.s_max) as usize }
    }

    /// The limit of the pipeline this thread set last on `enc` (what [`Self::pipe`] noted):
    /// for a dispatch site to size its threadgroups by ([`fit`]). Without one, no limit.
    pub(crate) fn current(&self, enc: Id) -> usize {
        let cur = CUR.with(|c| c.get());
        cur.iter().find(|s| s.0 == enc as usize && s.0 != 0).map_or(usize::MAX, |s| s.2)
    }

    /// Sets `pipe` on `enc`, the dispatches after it held to its limit.
    pub(crate) fn pipe(&self, enc: Id, pipe: Id) {
        // SAFETY: a live encoder and pipeline state.
        unsafe { (self.set_pipe)(enc, self.s_pipe, pipe) };
        let (max, sg) = self.limit_sg(pipe);
        note(enc, pipe, max, sg);
    }

    /// Dispatches `groups` threadgroups of `threads` threads of the pipeline set last on
    /// `enc`. Where the pipeline takes fewer: in smaller threadgroups for the kernels that
    /// compute the same in them ([`ANY`], [`FLAT`]); left out, and the device out of use,
    /// for the others.
    pub(crate) fn dispatch(&self, enc: Id, groups: (usize, usize, usize), threads: usize) {
        let Some((groups, threads)) = take(enc, groups, threads, true) else {
            return;
        };
        let g = MtlSize {
            w: groups.0,
            h: groups.1,
            d: groups.2,
        };
        let t = MtlSize { w: threads, h: 1, d: 1 };
        // SAFETY: a live encoder with a pipeline set.
        unsafe { (self.dispatch)(enc, self.s_dispatch, &g, &t) };
    }

    /// [`Self::dispatch`] with the threadgroup counts read by the GPU from `buf` at `offset`
    /// (three u32s, written by an earlier dispatch: they cannot be changed here).
    pub(crate) fn dispatch_indirect(&self, enc: Id, buf: Id, offset: usize, threads: usize) {
        let Some((_, threads)) = take(enc, (0, 0, 0), threads, false) else {
            return;
        };
        let t = MtlSize { w: threads, h: 1, d: 1 };
        // SAFETY: a live encoder with a pipeline set, a live buffer.
        unsafe { (self.dispatch_ind)(enc, self.s_dispatch_ind, buf, offset, &t) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fit_keeps_the_wanted_size_where_taken() {
        assert_eq!(fit(1024, 32, 1024), 1024);
        assert_eq!(fit(1024, 32, 448), 448);
        assert_eq!(fit(1024, 64, 448), 448);
        assert_eq!(fit(1024, 128, 448), 384);
        assert_eq!(fit(512, 128, 448), 384);
        assert_eq!(fit(512, 128, 100), 128);
        assert_eq!(fit_pow2(1024, 32, 448), 256);
        assert_eq!(fit_pow2(1024, 32, 128), 128);
        assert_eq!(fit_pow2(64, 32, 16), 32);
    }

    #[test]
    fn a_dispatch_is_held_to_the_pipeline_set_last_on_its_encoder() {
        let (a, b) = (0x1000 as Id, 0x2000 as Id);
        note(a, 0x10 as Id, 448, 8);
        note(b, 0x20 as Id, 1024, 8);
        let limit = |e: Id| CUR.with(|c| c.get()).iter().find(|s| s.0 == e as usize).unwrap().2;
        assert_eq!((limit(a), limit(b)), (448, 1024));
        // (Within the limits: `exceeded` would take the device out of use.)
        assert_eq!(take(b, (3, 2, 1), 1024, true), Some(((3, 2, 1), 1024)));
        assert_eq!(take(a, (3, 2, 1), 448, true), Some(((3, 2, 1), 448)));
        note(a, 0x30 as Id, 128, 8);
        assert_eq!(CUR.with(|c| c.get()).iter().filter(|s| s.0 == a as usize).count(), 1);
        assert_eq!(limit(a), 128);
        // A narrow variant: dispatched as the 256 threads of its kernel, sent with its own.
        note(a, 0x40 as Id, WIDE, 4);
        assert_eq!(take(a, (3, 2, 1), WIDE, true), Some(((3, 2, 1), 128)));
        note(a, 0x40 as Id, WIDE, 2);
        assert_eq!(take(a, (7, 1, 1), WIDE, false), Some(((7, 1, 1), 64)));
        // One whose SIMD-groups take rows of their own: 8 / 2 times the threadgroups.
        note(a, 0x40 as Id, WIDE, 2 | GRID_X);
        assert_eq!(take(a, (7, 5, 1), WIDE, true), Some(((28, 5, 1), 64)));
    }

    #[test]
    fn kernels_that_take_any_threadgroup_get_smaller_ones() {
        assert_eq!(kind_of("dec_ew_t"), Kind::Flat);
        assert_eq!(kind_of("dec_rms_norm"), Kind::Any);
        for k in ["ca_conv_half", "ca_glu_half", "ca_qk", "ca_res_norm", "ca_sub_bias"] {
            assert_eq!(fitted(kind_of(k), (7, 5, 3), 256, 128, true), Some(((7, 5, 3), 128)));
        }
        // Subsampling chooses a common dispatch width for its three steps.
        assert_eq!(kind_of("ca_sub_first"), Kind::Fixed);
        assert_eq!(kind_of("cd_self"), Kind::Fixed);
        assert_eq!(kind_of("d41_embed_Q4_K"), Kind::Any);
        assert_eq!(kind_of("dec_gdn_rule"), Kind::Fixed);
        assert_eq!(kind_of("dec_rms_norm_x"), Kind::Fixed);
        assert_eq!(kind_of("(unnamed)"), Kind::Fixed);
        for k in [Kind::Fixed, Kind::Any, Kind::Flat] {
            assert_eq!(fitted(k, (5, 3, 1), 256, 256, true), Some(((5, 3, 1), 256)));
        }
        assert_eq!(fitted(Kind::Fixed, (5, 3, 1), 256, 128, true), None);
        assert_eq!(fitted(Kind::Any, (5, 3, 1), 1024, 448, true), Some(((5, 3, 1), 448)));
        assert_eq!(fitted(Kind::Any, (5, 3, 1), 1024, 500, false), Some(((5, 3, 1), 480)));
        // The same extent in smaller threadgroups: 5 x 256 = 1280 threads, 10 x 128, 8 x 160.
        assert_eq!(fitted(Kind::Flat, (5, 3, 1), 256, 128, true), Some(((10, 3, 1), 128)));
        assert_eq!(fitted(Kind::Flat, (5, 3, 1), 256, 170, true), Some(((8, 3, 1), 160)));
        assert_eq!(fitted(Kind::Flat, (5, 3, 1), 256, 128, false), None);
        assert_eq!(fitted(Kind::Any, (1, 1, 1), 64, 16, true), None);
        let mut names: Vec<&str> = FLAT.iter().chain(ANY).chain(NARROW).chain(NARROW_X).copied().collect();
        names.sort_unstable();
        names.dedup();
        assert_eq!(
            names.len(),
            FLAT.len() + ANY.len() + NARROW.len() + NARROW_X.len(),
            "a kernel in two lists"
        );
        assert_eq!(narrow_for("dec_ew", 128).count(), 0);
        // (`dec_attn_combine` takes any threadgroup: not the attention kernels' variant.)
        assert_eq!(narrow_for("dec_attn_combine", 128).count(), 0);
        assert_eq!(narrow_for("dec_attn_4_2", 128).collect::<Vec<_>>(), [4]);
        assert_eq!(narrow_for("dec_attn_4_2", 100).count(), 0);
        assert_eq!(narrow_for("lq_mvt4", 255).collect::<Vec<_>>(), [4]);
        // Both sides of a mixed pack use the same prompt grid, four rows
        // per SIMD-group. Each needs twice the x groups at 128 threads.
        for name in ["lq_pgemm", "lq_pnv"] {
            assert!(in_list(NARROW_X, name));
            assert_eq!(narrow_for(name, 128).collect::<Vec<_>>(), [4]);
        }
        assert_eq!(narrow_for("ink_attn_merge", 128).count(), 0);
        assert_eq!(narrow_for("dec_attn_4_2", 256).count(), 0);
    }
}
