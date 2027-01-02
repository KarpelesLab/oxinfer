//! LookAtMyQuant packed checkpoints (`qwen4-packed-1` and `qwen4-packed-1-split`, the format of
//! `shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-*`), read in place: no weight is re-quantized.
//!
//! The format and its decoders follow the MIT-licensed reference runtime
//! (<https://github.com/ShinMegamiBoson/lookatmyquant>, `runtime_cuda/qwen4/codec.py`,
//! `runtime_cuda/inkling/formats.py`, `runtime_cuda/qwen4/model.py`):
//!
//! - **Weights** are rows of codes in a rotated basis: a linear computes `y = Q R_in x` with
//!   `R_in = H diag(s_in) / sqrt(n)` (the normalized Sylvester Hadamard matrix after the input's
//!   signs: [`crate::hadamard::Fold::apply`]), and for routed experts also the output rotation
//!   `diag(s_out) H y / sqrt(m)` ([`crate::hadamard::Fold::unfold`]). `Q` is a per-row scale times
//!   a table value per weight: Lloyd-Max codes (`lm4` / `lm5` / `lm6` / `lm8`, one index per
//!   weight into 16 to 256 levels) or row trellis codes (`rtr1` to `rtr4`: weight `c` of a row of
//!   `n` is the 12-bit window starting at bit `(n - 1 - c) k` of the row's little-endian bit
//!   stream, an index into 4096 values). They load as [`GgmlType::LM4`] ... [`GgmlType::RTR4`]
//!   matrices whose block scales hold the row scales then the table, with the input rotation as
//!   the weight's Hadamard fold (so they run on the CPU's f32 path). The few dense `nvfp4r`
//!   matrices (E2M1 with E4M3 scales per 16, rotated per block of 16) are decoded to f32;
//!   `nvfp4r` expert sides load as ggml NVFP4 blocks with a fold of 16. Rank-16 adapters of the distillation (`lora.*` in `steering.safetensors`) are attached
//!   as always-on LoRA updates of their linears; `stage4_row_scale.*` is folded into the row
//!   scales.
//! - **The embedding and the output head** are row buckets of different formats
//!   (`embed_packed.safetensors`, `head_packed.safetensors`), each with its own input signs.
//! - **The routed experts**: the hot ones stay in `layer_XX_packed.safetensors` (slabs per format),
//!   the cold ones (split checkpoints) are read from `layer_XX_cold.bin` with positional reads into
//!   a bounded cache that favors frequently routed experts ([`ColdStore`]).
//! - **The n-gram table** (`ple_ngram.bin`, 6.7 GB) is read a few rows per token with positional
//!   reads, its rows found through `ple_ngram_index.bin` (a bucket byte per row and per-block
//!   bucket counts), never mapped: its pages stay out of the process's memory.
//! - **The small tensors** (norms, gates, routers, hyper-connection inject weights, the final
//!   mixer, convolutions) are bf16 under transformers' names in `steering.safetensors`, which the
//!   checkpoint opens as its ordinary safetensors file; `split.routers.{stock,fast}.layer_XX` are
//!   the two router sets of a split checkpoint ([`Pack::set_router_mode`]).

use crate::ggml::{BlockScales, GgmlType, GgufMatrix};
use crate::hadamard::Fold;
use crate::model::Lin;
use crate::quant::{PageVec, QBuf, f16_to_f32};
use crate::safetensors::{ModelFiles, SafeTensors};
use anyhow::{Context, Result, bail, ensure};
use serde::Deserialize;
use std::borrow::Cow;
use std::collections::{BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

#[cfg(target_arch = "x86_64")]
#[path = "lamq_x86.rs"]
mod x86;

#[cfg(any(
    test,
    all(
        feature = "gpu",
        any(
            all(any(target_os = "macos", target_os = "ios"), target_arch = "aarch64"),
            not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32"))
        )
    )
))]
#[path = "lamq_slots.rs"]
pub(crate) mod slots;

/// Warps (CUDA) or SIMD groups (Metal) on one output row. The block
/// contains eight groups, so they must divide evenly. A partial row
/// would also be computed by the next block. Keep at least one stripe
/// of 32 lanes times eight weights per group where possible.
#[cfg(any(
    test,
    all(
        feature = "gpu",
        any(
            all(any(target_os = "macos", target_os = "ios"), target_arch = "aarch64"),
            not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32"))
        )
    )
))]
pub(crate) fn matvec_groups(n_out: usize, n_in: usize) -> usize {
    let limit = match n_out {
        0..=512 => 8,
        513..=2048 => 4,
        2049..=4096 => 2,
        _ => 1,
    };
    let stripes = (n_in / 256).clamp(1, limit);
    1 << stripes.ilog2()
}

/// Each first-pass group of the fused hyper-connection read normalizes
/// one stream and rotates 1,024 values from it. A group that straddles
/// two streams would use the wrong RMS and index beyond the update vector.
/// The second pass holds at most eight groups in registers.
#[cfg(any(
    test,
    all(
        feature = "gpu",
        any(
            all(any(target_os = "macos", target_os = "ios"), target_arch = "aarch64"),
            not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32"))
        )
    )
))]
pub(crate) fn split_hc_read(width: usize, n: usize, block: usize) -> bool {
    (1025..=8192).contains(&n)
        && width.is_multiple_of(1024)
        && n.is_multiple_of(width)
        && block.is_power_of_two()
        && n.is_multiple_of(block)
}

/// The file that marks a packed checkpoint.
pub const MANIFEST: &str = "manifest.json";

/// Default size of the cold-expert cache (the reference runtime's).
pub const DEFAULT_COLD_CACHE: usize = 256 << 20;

/// The `format` of the manifest in `dir`, if it is a LookAtMyQuant Qwen4 pack.
fn pack_format(dir: &Path) -> Option<String> {
    let b = crate::fsx::read(&dir.join(MANIFEST)).ok()?;
    let v: serde_json::Value = serde_json::from_slice(&b).ok()?;
    let f = v.get("format")?.as_str()?;
    f.starts_with("qwen4-packed").then(|| f.to_string())
}

/// Whether `dir` holds a LookAtMyQuant packed Qwen4 checkpoint.
pub fn is_pack(dir: &Path) -> bool {
    dir.is_dir() && pack_format(dir).is_some()
}

/// A Hugging Face repository listing of a packed checkpoint: every file but the model card
/// (the hub's file selection, `crate::hf`).
pub fn repo_files(names: &[&str]) -> Option<Vec<String>> {
    let has = |n: &str| names.contains(&n);
    if !(has(MANIFEST) && has("steering.safetensors") && has("luts.safetensors") && has("config.json")) {
        return None;
    }
    let mut v: Vec<String> = names
        .iter()
        .filter(|n| !matches!(**n, "README.md" | ".gitattributes") && !n.contains('/'))
        .map(|n| n.to_string())
        .collect();
    v.sort();
    Some(v)
}

/// Bytes of the files a pack keeps in memory (the hot weights; the cold experts and the n-gram
/// table are read from storage as needed).
pub fn resident_bytes(dir: &Path) -> u64 {
    let Ok(rd) = std::fs::read_dir(dir) else { return 0 };
    rd.flatten()
        .filter(|e| {
            let n = e.file_name().to_string_lossy().to_string();
            n.ends_with(".safetensors") && n != "ple_ngram_meta.safetensors"
        })
        .filter_map(|e| e.metadata().ok())
        .map(|m| m.len())
        .sum()
}

/// Metal or CUDA cache for cold experts in a split LookAtMyQuant pack.
/// Only `All` requests eager reads. On macOS a numeric budget can also
/// reuse warm files if every page fits. Otherwise it loads on demand.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpuCache {
    /// Use the backend's default. On macOS this may reuse already cached files in place.
    Auto,
    /// Target size in MiB, subject to the minimum working set.
    MiB(usize),
    /// Preload all cold experts if they fit with the session reserve.
    All,
}

impl std::str::FromStr for GpuCache {
    type Err = anyhow::Error;
    fn from_str(s: &str) -> Result<Self> {
        match s {
            "auto" => Ok(Self::Auto),
            "all" => Ok(Self::All),
            _ => {
                let mb = s
                    .parse::<usize>()
                    .ok()
                    .filter(|n| n.checked_mul(1 << 20).is_some())
                    .with_context(|| format!("gpu_cache_mb: expected auto, all or a size in MiB, got {s:?}"))?;
                Ok(Self::MiB(mb))
            }
        }
    }
}

/// Applies a router mode (else the pack keeps its manifest's default, `stock` for the published
/// split) and the cold-expert cache size (MB) to the pack `files` is, before its model loads; an
/// error for a router mode on another checkpoint.
pub fn configure(files: &mut ModelFiles, router_mode: Option<&str>, cold_cache_mb: Option<usize>) -> Result<()> {
    configure_caches(files, router_mode, cold_cache_mb, None)
}

/// Like [`configure`] with an optional per-model GPU budget. An explicit
/// setting, including `auto`, overrides `OXINFER_LAMQ_GPU_CACHE_MB`.
pub fn configure_caches(
    files: &mut ModelFiles,
    router_mode: Option<&str>,
    cold_cache_mb: Option<usize>,
    gpu_cache: Option<GpuCache>,
) -> Result<()> {
    let Some(p) = files.lamq_mut() else {
        if gpu_cache.is_some() {
            bail!("gpu_cache_mb is for LookAtMyQuant split checkpoints");
        }
        if let Some(m) = router_mode {
            bail!("router mode {m:?}: router modes are for LookAtMyQuant split checkpoints");
        }
        return Ok(());
    };
    if let Some(cache) = gpu_cache {
        let store = p.cold().context("gpu_cache_mb needs a split pack with cold experts")?;
        *store.gpu_cache.lock().unwrap() = Some(cache);
    }
    if let Some(m) = router_mode {
        p.set_router_mode(m)?;
    }
    if let Some(mb) = cold_cache_mb {
        p.set_cold_cache(mb.checked_mul(1 << 20).context("cold_cache_mb is too large")?);
    }
    Ok(())
}

// ----------------------------------------------------------------------------- formats

/// The ggml type a format name loads as.
fn kind_of(fmt: &str) -> Option<GgmlType> {
    Some(match fmt {
        "lm4" => GgmlType::LM4,
        "lm5" => GgmlType::LM5,
        "lm6" => GgmlType::LM6,
        "lm8" => GgmlType::LM8,
        "rtr1" => GgmlType::RTR1,
        "rtr2" => GgmlType::RTR2,
        "rtr3" => GgmlType::RTR3,
        "rtr4" => GgmlType::RTR4,
        _ => return None,
    })
}

/// Bits per weight of a LookAtMyQuant type (`is_lamq`).
pub(crate) fn bits(kind: GgmlType) -> usize {
    match kind {
        GgmlType::LM4 => 4,
        GgmlType::LM5 => 5,
        GgmlType::LM6 => 6,
        GgmlType::LM8 => 8,
        GgmlType::RTR1 => 1,
        GgmlType::RTR2 => 2,
        GgmlType::RTR3 => 3,
        GgmlType::RTR4 => 4,
        k => panic!("{k} is not a LookAtMyQuant type"),
    }
}

/// Whether `kind` is a row trellis type.
pub(crate) fn is_trellis(kind: GgmlType) -> bool {
    matches!(kind, GgmlType::RTR1 | GgmlType::RTR2 | GgmlType::RTR3 | GgmlType::RTR4)
}

/// Entries of a type's table.
pub(crate) fn table_len(kind: GgmlType) -> usize {
    if is_trellis(kind) { 4096 } else { 1 << bits(kind) }
}

/// The qwen4 codec's numbering of expert formats (`exp.*.fmt`).
fn fmt_of_id(id: u8) -> &'static str {
    match id {
        0 => "rtr1",
        1 => "rtr2",
        2 => "rtr3",
        3 => "rtr4",
        4 => "lm4",
        5 => "lm5",
        6 => "lm6",
        7 => "lm8",
        8 => "nvfp4r",
        9 => "fp16",
        10 => "mean",
        11 => "rtr1p5",
        12 => "rtr2p25",
        13 => "rtr2p5",
        14 => "rtr2p75",
        15 => "rtr3p5",
        16 => "rtr5",
        _ => "?",
    }
}

thread_local! {
    static WORDS: std::cell::RefCell<Vec<u32>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// The table index of every weight of a row (`out.len()` weights) of `kind` from its bytes.
#[inline(always)]
fn for_each_index(kind: GgmlType, src: &[u8], n: usize, mut f: impl FnMut(usize, usize)) {
    match kind {
        GgmlType::LM8 => {
            for (c, &b) in src[..n].iter().enumerate() {
                f(c, b as usize);
            }
        }
        GgmlType::LM4 => {
            for (j, &b) in src[..n / 2].iter().enumerate() {
                f(2 * j, (b & 15) as usize);
                f(2 * j + 1, (b >> 4) as usize);
            }
        }
        GgmlType::LM6 => {
            for (j, t) in src[..n / 4 * 3].as_chunks::<3>().0.iter().enumerate() {
                let v = t[0] as u32 | (t[1] as u32) << 8 | (t[2] as u32) << 16;
                for q in 0..4 {
                    f(4 * j + q, ((v >> (6 * q)) & 63) as usize);
                }
            }
        }
        _ => {
            // Bit streams (lm5 forward from bit 0; trellis rows from the last column at bit 0),
            // read as little-endian 32-bit words, zero past the end.
            WORDS.with(|w| {
                let mut w = w.borrow_mut();
                let nw = src.len() / 4;
                w.clear();
                w.extend(src.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)));
                w.extend([0, 0]);
                let pair = |bp: usize| -> u64 {
                    let wi = bp >> 5;
                    let v = w[wi] as u64 | (w[wi + 1] as u64) << 32;
                    v >> (bp & 31)
                };
                debug_assert!(nw * 32 >= n * bits(kind).min(5));
                if kind == GgmlType::LM5 {
                    for c in 0..n {
                        f(c, (pair(5 * c) & 31) as usize);
                    }
                } else {
                    let k = bits(kind);
                    for c in 0..n {
                        f(c, (pair((n - 1 - c) * k) & 4095) as usize);
                    }
                }
            });
        }
    }
}

thread_local! {
    static ROW: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Calls `f(c, indices)` for every group of 8 weights of a row of `kind` (`n` weights, a multiple
/// of 8; `src` the row's bytes): their table indices, [`for_each_index`]'s. A bit stream is read
/// 64 bits at a time: 8 trellis windows of up to 4 bits per weight (7 k + 12 bits) or 8 lm5
/// indices fit in one unaligned read.
#[inline(always)]
fn for_groups(kind: GgmlType, src: &[u8], n: usize, mut f: impl FnMut(usize, &[u32; 8])) {
    debug_assert!(n.is_multiple_of(8));
    let rb = src.len();
    assert!(rb >= kind.row_bytes(n));
    let p = src.as_ptr();
    // 64 bits from bit `bit` on (zero past the row's end, as the reference's zero-extended words).
    let rd = |bit: usize| -> u64 {
        let b = bit >> 3;
        let v = if b + 8 <= rb {
            // SAFETY: bytes b..b + 8 are within the row.
            u64::from_le(unsafe { (p.add(b) as *const u64).read_unaligned() })
        } else {
            let mut t = [0u8; 8];
            t[..rb - b].copy_from_slice(&src[b..rb]);
            u64::from_le_bytes(t)
        };
        v >> (bit & 7)
    };
    let mut ix = [0u32; 8];
    match kind {
        GgmlType::LM8 => {
            for (g, b) in src[..n].as_chunks::<8>().0.iter().enumerate() {
                for u in 0..8 {
                    ix[u] = b[u] as u32;
                }
                f(8 * g, &ix);
            }
        }
        GgmlType::LM4 => {
            for (g, b) in src[..n / 2].as_chunks::<4>().0.iter().enumerate() {
                for u in 0..4 {
                    ix[2 * u] = (b[u] & 15) as u32;
                    ix[2 * u + 1] = (b[u] >> 4) as u32;
                }
                f(8 * g, &ix);
            }
        }
        GgmlType::LM6 => {
            for (g, b) in src[..n / 4 * 3].as_chunks::<6>().0.iter().enumerate() {
                for h in 0..2 {
                    let v = b[3 * h] as u32 | (b[3 * h + 1] as u32) << 8 | (b[3 * h + 2] as u32) << 16;
                    for q in 0..4 {
                        ix[4 * h + q] = (v >> (6 * q)) & 63;
                    }
                }
                f(8 * g, &ix);
            }
        }
        GgmlType::LM5 => {
            for g in 0..n / 8 {
                let v = rd(40 * g);
                for u in 0..8 {
                    ix[u] = ((v >> (5 * u)) & 31) as u32;
                }
                f(8 * g, &ix);
            }
        }
        _ => {
            // Column c's window starts at bit (n - 1 - c) k: the group's last column lowest.
            let k = bits(kind);
            for g in 0..n / 8 {
                let v = rd((n - 8 - 8 * g) * k);
                for u in 0..8 {
                    ix[u] = ((v >> ((7 - u) * k)) & 4095) as u32;
                }
                f(8 * g, &ix);
            }
        }
    }
}

/// `table[index]` of every weight of a row into `w` (no scale): [`for_each_index`]'s values,
/// on the decode kernels' hot path.
fn decode_table(kind: GgmlType, src: &[u8], table: &[f32], w: &mut [f32]) {
    let n = w.len();
    assert!(table.len() >= table_len(kind));
    // SAFETY: indices are masked below the table's length (checked).
    for_groups(kind, src, n, |c, ix| {
        for u in 0..8 {
            w[c + u] = unsafe { *table.get_unchecked(ix[u] as usize) };
        }
    });
}

/// The dot product of a row (`table[index]`, no scale) with `x`, fused with its decoding.
fn dot_row(kind: GgmlType, src: &[u8], table: &[f32], x: &[f32]) -> f32 {
    let n = x.len();
    assert!(table.len() >= table_len(kind));
    let mut acc = [0f32; 8];
    // SAFETY: indices are masked below the table's length (checked); `c + 8 <= n`.
    for_groups(kind, src, n, |c, ix| {
        let xs = unsafe { x.get_unchecked(c..c + 8) };
        for u in 0..8 {
            acc[u] += unsafe { *table.get_unchecked(ix[u] as usize) } * xs[u];
        }
    });
    sum_lanes(acc)
}

fn sum_lanes(acc: [f32; 8]) -> f32 {
    (acc[0] + acc[4]) + (acc[1] + acc[5]) + ((acc[2] + acc[6]) + (acc[3] + acc[7]))
}

/// Decodes one row of a LookAtMyQuant matrix: `table[index] * scale` per weight (still in the
/// rotated basis), as the reference's `decode_trellis` / `decode_lm` compute it in f32.
pub(crate) fn decode_row(kind: GgmlType, src: &[u8], scale: f32, table: &[f32], out: &mut [f32]) {
    decode_columns(kind, &src[..kind.row_bytes(out.len())], scale, table, out)
}

/// Decode a column tile from its first byte in storage order. For
/// reverse trellises, `src` includes the rest of the row after the tile:
/// a 12-bit window may reach into the preceding columns. Only at the
/// actual end of the row should the decoders zero-extend their loads.
pub(crate) fn decode_columns(kind: GgmlType, src: &[u8], scale: f32, table: &[f32], out: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if x86::decode(kind, src, scale, table, out) {
        return;
    }
    decode_table(kind, src, table, out);
    out.iter_mut().for_each(|v| *v *= scale);
}

/// Passes of up to this many tokens take the decode kernel ([`run_jobs`]); longer ones the f32
/// path's tiled GEMM over decoded rows.
pub(crate) const DECODE_MAX_T: usize = 8;

thread_local! {
    static INDEPENDENT_ROWS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Preserve a solo step's reduction order when columns belong to
/// independent sessions. A prompt still uses its original reduction.
pub(crate) struct IndependentRows(bool);

pub(crate) fn in_independent_rows() -> bool {
    INDEPENDENT_ROWS.get()
}

pub(crate) fn independent_rows() -> IndependentRows {
    IndependentRows(INDEPENDENT_ROWS.replace(true))
}

impl Drop for IndependentRows {
    fn drop(&mut self) {
        INDEPENDENT_ROWS.set(self.0);
    }
}

/// One matmul of [`run_jobs`]: `y[j * n_out + r] = row r . x[j]` for the `t` rows of `x`.
pub(crate) struct Job<'j> {
    pub m: &'j GgufMatrix,
    pub x: &'j [f32],
    pub t: usize,
    pub independent: bool,
    pub y: *mut f32,
}
unsafe impl Send for Job<'_> {}
unsafe impl Sync for Job<'_> {}

/// Runs LookAtMyQuant matmuls of a few tokens each over the thread pool, in blocks of rows: each
/// row is decoded once (`table[index]`), dotted with every token's input in f32 (no rounding of
/// the activations), then scaled.
///
/// # Safety
/// Every job's `y` holds `t * n_out` floats, the outputs of distinct jobs do not overlap, and
/// `x` holds `t * n_in`.
pub(crate) unsafe fn run_jobs(jobs: &[Job]) {
    let rows: usize = jobs.iter().map(|j| j.m.n_out).sum();
    if rows == 0 {
        return;
    }
    // Both dense and routed table projections run here, including
    // the bucketed head. NVFP4 jobs have their own matmul timer.
    let _timer = crate::prof::start(crate::prof::Cat::Matmul);
    crate::prof::add_bytes(jobs.iter().map(|j| j.m.bytes()).sum());
    let tasks = (crate::pool::threads() * 6).max(1);
    let per = rows.div_ceil(tasks).clamp(8, 256);
    let mut blocks: Vec<(u32, u32, u32)> = Vec::new();
    for (i, j) in jobs.iter().enumerate() {
        debug_assert!(j.m.kind.is_lamq() && j.x.len() >= j.t * j.m.n_in);
        let mut r = 0;
        while r < j.m.n_out {
            let r1 = (r + per).min(j.m.n_out);
            blocks.push((i as u32, r as u32, r1 as u32));
            r = r1;
        }
    }
    let run = |b: usize| {
        let (i, r0, r1) = blocks[b];
        let j = &jobs[i as usize];
        let (m, n, no) = (j.m, j.m.n_in, j.m.n_out);
        let bs = m.block_scales.as_ref().expect("LookAtMyQuant matrix without scales");
        let (sc, table) = bs.s.split_at(no);
        // (Rows sliced here: `GgufMatrix::row` works its length out again for every row.)
        let rb = m.row_bytes();
        debug_assert!(!m.x4);
        #[cfg(target_arch = "x86_64")]
        // SAFETY: this task owns the rows of the job, as below.
        if unsafe { x86::run(j, sc, table, r0 as usize, r1 as usize) } {
            return;
        }
        ROW.with(|w| {
            let mut w = w.borrow_mut();
            w.resize(n, 0.0);
            for r in r0 as usize..r1 as usize {
                let row = &m.data[r * rb..(r + 1) * rb];
                if j.t == 1 {
                    let d = dot_row(m.kind, row, table, &j.x[..n]) * sc[r];
                    // SAFETY: row r of this job's output (the contract).
                    unsafe { *j.y.add(r) = d };
                    continue;
                }
                decode_table(m.kind, row, table, &mut w);
                for c in 0..j.t {
                    let x = &j.x[c * n..(c + 1) * n];
                    let d = if j.independent {
                        let mut acc = [0f32; 8];
                        for (w, x) in w.as_chunks::<8>().0.iter().zip(x.as_chunks::<8>().0) {
                            for u in 0..8 {
                                acc[u] += w[u] * x[u];
                            }
                        }
                        sum_lanes(acc)
                    } else {
                        crate::kernels::dot(&w, x)
                    } * sc[r];
                    // SAFETY: row r of token c of this job's output (the contract).
                    unsafe { *j.y.add(c * no + r) = d };
                }
            }
        });
    };
    if blocks.len() == 1 {
        run(0);
    } else {
        crate::pool::run(blocks.len(), &run);
    }
}

/// [`run_jobs`] for jobs over one shared input (`linear_multi`'s CPU path).
pub(crate) fn matmul_multi(jobs: &mut [(&GgufMatrix, &mut [f32])], x: &[f32], t: usize) {
    let js: Vec<Job> = jobs
        .iter_mut()
        .map(|(m, y)| {
            assert!(y.len() >= t * m.n_out && x.len() >= t * m.n_in);
            Job {
                m,
                x,
                t,
                independent: INDEPENDENT_ROWS.get(),
                y: y.as_mut_ptr(),
            }
        })
        .collect();
    // SAFETY: sizes checked above; each job writes its own output.
    unsafe { run_jobs(&js) };
}

/// The table indices of a row as values (no table: [`crate::ggml::dequantize_row`]).
pub(crate) fn codes_row(kind: GgmlType, src: &[u8], out: &mut [f32]) {
    let n = out.len();
    for_each_index(kind, src, n, |c, i| out[c] = i as f32);
}

/// A LookAtMyQuant matrix over `codes` (`n_out` rows), its row scales and its table.
pub(crate) fn matrix(kind: GgmlType, codes: QBuf<u8>, scales: &[f32], table: &[f32], n_out: usize, n_in: usize) -> Result<GgufMatrix> {
    if scales.len() != n_out || table.len() != table_len(kind) {
        bail!("{kind} [{n_out}, {n_in}]: {} scales and a table of {}", scales.len(), table.len());
    }
    let mut m = GgufMatrix::new(kind, codes, n_out, n_in)?;
    let mut s = PageVec::<f32>::zeroed(n_out + table.len());
    s[..n_out].copy_from_slice(scales);
    s[n_out..].copy_from_slice(table);
    m.block_scales = Some(BlockScales {
        s: s.into(),
        e8m0: None,
        rows: 1,
        cols: n_in,
    });
    Ok(m)
}

/// E4M3 bytes as the reference decodes them (`e4m3_table_np`: the NaN codes read as 0).
fn e4m3(b: u8) -> f32 {
    let sign = if b & 0x80 != 0 { -1.0 } else { 1.0 };
    let (e, m) = ((b >> 3) & 15, b & 7);
    if e == 15 && m == 7 {
        0.0
    } else if e == 0 {
        sign * (m as f32 / 8.0) * 2f32.powi(-6)
    } else {
        sign * (1.0 + m as f32 / 8.0) * 2f32.powi(e as i32 - 7)
    }
}

const E2M1: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

/// An `nvfp4r` matrix (`codes` `[m, n/2]` E2M1, low nibble first; `bs` `[m, n/16]` E4M3) as
/// little-endian f32 bytes: `e2m1 * e4m3 * outer`, times the row scale when there is one.
fn nvfp4r_f32(codes: &[u8], bs: &[u8], outer: f32, row_scale: Option<&[f32]>, m: usize, n: usize) -> Result<PageVec<u8>> {
    if codes.len() != m * n / 2 || bs.len() != m * n / 16 || row_scale.is_some_and(|r| r.len() != m) {
        bail!("nvfp4r [{m}, {n}]: {} code and {} scale bytes", codes.len(), bs.len());
    }
    let mut out = PageVec::<u8>::zeroed(m * n * 4);
    for (r, orow) in out.chunks_mut(n * 4).enumerate() {
        let rs = row_scale.map_or(1.0, |v| v[r]);
        for c in 0..n {
            let b = codes[r * n / 2 + c / 2];
            let q = if c % 2 == 0 { b & 15 } else { b >> 4 };
            let w = E2M1[q as usize] * e4m3(bs[r * n / 16 + c / 16]) * outer;
            let w = if row_scale.is_some() { w * rs } else { w };
            orow[4 * c..4 * c + 4].copy_from_slice(&w.to_le_bytes());
        }
    }
    Ok(out)
}

/// The input transform of a matrix with signs `signs` (`R_in = H diag(s) / sqrt(n)`).
fn fold(signs: Vec<f32>) -> Arc<Fold> {
    Arc::new(Fold {
        block: signs.len(),
        signs,
        perm: None,
        regular: false,
    })
}

/// `+1 / -1` from int8 signs.
fn signs_i8(b: &[u8]) -> Vec<f32> {
    b.iter().map(|&v| if (v as i8) < 0 { -1.0 } else { 1.0 }).collect()
}

/// `+1 / -1` from bits (little-endian bit order; a set bit is +1), `n` of them.
fn signs_bits(b: &[u8], n: usize) -> Vec<f32> {
    (0..n).map(|i| if (b[i / 8] >> (i % 8)) & 1 == 1 { 1.0 } else { -1.0 }).collect()
}

fn f16s(b: &[u8]) -> Vec<f32> {
    b.as_chunks::<2>().0.iter().map(|c| f16_to_f32(u16::from_le_bytes(*c))).collect()
}

fn i32s(b: &[u8]) -> Vec<i32> {
    b.as_chunks::<4>().0.iter().map(|c| i32::from_le_bytes(*c)).collect()
}

/// `n` bf16 values from `b` as a borrowed slice when aligned, else copied.
fn bf16_lin<'a>(b: &'a [u8], n_out: usize, n_in: usize) -> Result<Lin<'a>> {
    if b.len() != n_out * n_in * 2 {
        bail!("bf16 [{n_out}, {n_in}]: {} bytes", b.len());
    }
    if (b.as_ptr() as usize).is_multiple_of(2) {
        // SAFETY: length and alignment checked; any bit pattern is a valid u16.
        return Ok(Lin::bf16(unsafe {
            std::slice::from_raw_parts(b.as_ptr() as *const u16, n_out * n_in)
        }));
    }
    let mut v = PageVec::<u16>::zeroed(n_out * n_in);
    for (o, c) in v.iter_mut().zip(b.as_chunks::<2>().0) {
        *o = u16::from_le_bytes(*c);
    }
    Ok(Lin::bf16_owned(v))
}

/// Reads `buf.len()` bytes of `f` at `off`.
fn pread(f: &std::fs::File, buf: &mut [u8], off: u64) -> std::io::Result<()> {
    #[cfg(any(unix, target_os = "fullrust"))]
    {
        use std::os::unix::fs::FileExt;
        f.read_exact_at(buf, off)
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::FileExt;
        let mut done = 0;
        while done < buf.len() {
            let n = f.seek_read(&mut buf[done..], off + done as u64)?;
            if n == 0 {
                return Err(std::io::ErrorKind::UnexpectedEof.into());
            }
            done += n;
        }
        Ok(())
    }
    // (WASI: its positional read is unstable; a seek and a read, one at a time.)
    #[cfg(not(any(unix, windows, target_os = "fullrust")))]
    {
        use std::io::{Read, Seek, SeekFrom};
        static ONE: Mutex<()> = Mutex::new(());
        let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
        let mut f = f;
        f.seek(SeekFrom::Start(off))?;
        f.read_exact(buf)
    }
}

// ----------------------------------------------------------------------------- metadata

#[derive(Deserialize)]
struct LinMeta {
    fmt: String,
    shape: [usize; 2],
    #[serde(default)]
    out_rot: bool,
}

fn yes() -> bool {
    true
}

#[derive(Deserialize)]
struct FmtInfo {
    #[serde(default = "yes")]
    out_rot: bool,
}

#[derive(Deserialize, Clone)]
struct PartMeta {
    side: String,
    name: String,
    nbytes: usize,
}

#[derive(Deserialize, Clone)]
struct ColdEntry {
    offset: u64,
    nbytes: usize,
    gu_fmt: String,
    dn_fmt: String,
    parts: Vec<PartMeta>,
}

#[derive(Deserialize)]
struct ExpMeta {
    num_experts: usize,
    hidden_size: usize,
    intermediate_size: usize,
    #[serde(default)]
    gu_formats: HashMap<String, FmtInfo>,
    #[serde(default)]
    dn_formats: HashMap<String, FmtInfo>,
    #[serde(default)]
    cold_file: Option<String>,
    #[serde(default)]
    cold_index: HashMap<String, ColdEntry>,
}

#[derive(Deserialize)]
struct LayerMeta {
    #[serde(default)]
    is_split: bool,
    linears: HashMap<String, LinMeta>,
    experts: ExpMeta,
}

#[derive(Deserialize)]
struct BucketMeta {
    bucket: usize,
    fmt: String,
    rows: usize,
}

#[derive(Deserialize)]
struct TableMeta {
    shape: [usize; 2],
    buckets: Vec<BucketMeta>,
}

struct LayerFile {
    st: SafeTensors,
    linears: HashMap<String, LinMeta>,
    unrotated: [Vec<String>; 2],
    exp: (usize, usize, usize),
}

// ----------------------------------------------------------------------------- the pack

/// An opened packed checkpoint (kept by its [`ModelFiles`], which opens `steering.safetensors` as
/// the checkpoint's tensors).
pub struct Pack {
    /// Hash metadata as it is read. The packed weights and the tables read
    /// by range are sampled from their open handles by `snapshot_shards`.
    metadata_hashes: Vec<u64>,
    dir: PathBuf,
    format: String,

    router_modes: Vec<String>,
    default_router_mode: Option<String>,
    router_mode: Option<String>,
    tables: HashMap<GgmlType, Vec<f32>>,
    layers: Vec<LayerFile>,
    embed: (SafeTensors, TableMeta),
    head: (SafeTensors, TableMeta),
    cold: Option<Arc<ColdStore>>,
    ple: Option<Arc<PleTable>>,
}

impl Pack {
    /// Opens the pack in `dir` (the weights mapped, not read).
    pub fn open(dir: &Path) -> Result<Self> {
        let format = pack_format(dir).with_context(|| format!("{}: not a LookAtMyQuant qwen4-packed checkpoint", dir.display()))?;
        let mut metadata_hashes = Vec::new();
        let mut metadata = |name: &str| -> Result<Vec<u8>> {
            let bytes = crate::fsx::read(&dir.join(name))?;
            metadata_hashes.push(crate::snapshot::hash_fast(&bytes));
            Ok(bytes)
        };
        let manifest: serde_json::Value = serde_json::from_slice(&metadata(MANIFEST)?)?;
        let split = format.ends_with("-split");
        let strs = |k: &str| -> Vec<String> {
            manifest
                .get(k)
                .and_then(|v| v.as_array())
                .map(|a| a.iter().filter_map(|s| s.as_str().map(str::to_string)).collect())
                .unwrap_or_default()
        };
        let cfg: serde_json::Value = serde_json::from_slice(&crate::fsx::read(&dir.join("config.json"))?)?;
        let tc = cfg.get("text_config").unwrap_or(&cfg);
        let n_layers = tc
            .get("num_hidden_layers")
            .and_then(|v| v.as_u64())
            .context("config: num_hidden_layers")? as usize;
        // The shared tables.
        let luts = SafeTensors::open(&dir.join("luts.safetensors"), true)?;
        let mut tables = HashMap::new();
        for name in luts.names() {
            let (Some(kind), Some(info)) = (kind_of(name), luts.info(name)) else {
                continue;
            };
            if info.dtype != "F32" || info.shape.iter().product::<usize>() != table_len(kind) {
                bail!("luts.safetensors: {name} is {} {:?}", info.dtype, info.shape);
            }
            let b = luts.bytes(name)?;
            tables.insert(kind, b.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect());
        }
        let mut layers = Vec::with_capacity(n_layers);
        let mut cold_metas = Vec::with_capacity(n_layers);
        for l in 0..n_layers {
            let meta: LayerMeta = serde_json::from_slice(&metadata(&format!("layer_{l:02}_meta.json"))?)
                .with_context(|| format!("layer_{l:02}_meta.json"))?;
            let st = SafeTensors::open(&dir.join(format!("layer_{l:02}_packed.safetensors")), false)?;
            let unrot = |m: &HashMap<String, FmtInfo>| -> Vec<String> {
                let mut v: Vec<String> = m.iter().filter(|(_, i)| !i.out_rot).map(|(f, _)| f.clone()).collect();
                v.push("nvfp4r".into());
                v
            };
            let LayerMeta {
                is_split,
                linears,
                experts: e,
            } = meta;
            if split && !is_split && !e.cold_index.is_empty() {
                bail!("layer {l}: cold experts in a layer not marked split");
            }
            layers.push(LayerFile {
                st,
                unrotated: [unrot(&e.gu_formats), unrot(&e.dn_formats)],
                exp: (e.num_experts, e.hidden_size, e.intermediate_size),
                linears,
            });
            cold_metas.push((e.cold_file, e.cold_index));
        }
        let mut table = |stem: &str| -> Result<(SafeTensors, TableMeta)> {
            let st = SafeTensors::open(&dir.join(format!("{stem}_packed.safetensors")), false)?;
            let m: TableMeta = serde_json::from_slice(&metadata(&format!("{stem}_meta.json"))?)?;
            Ok((st, m))
        };
        let embed = table("embed")?;
        let head = table("head")?;
        metadata_hashes.push(luts.snapshot_hash()?);
        let cold = if split {
            Some(Arc::new(ColdStore::open(dir, cold_metas, &tables, &layers, DEFAULT_COLD_CACHE)?))
        } else {
            None
        };
        let ple = if crate::fsx::exists(&dir.join("ple_ngram.bin")) {
            Some(Arc::new(PleTable::open(dir, &tables, &mut metadata_hashes)?))
        } else {
            None
        };
        let router_modes = strs("router_modes");
        let default_router_mode = manifest.get("default_router_mode").and_then(|v| v.as_str()).map(str::to_string);
        // The manifest's default mode from the start (`stock`: the same router as the
        // checkpoint's `mlp.gate.weight` in the published split).
        let router_mode = default_router_mode.clone().filter(|m| router_modes.contains(m));
        Ok(Pack {
            dir: dir.to_path_buf(),
            format,
            router_modes,
            default_router_mode,
            router_mode,
            tables,
            layers,
            embed,
            head,
            metadata_hashes,
            cold,
            ple,
        })
    }

    /// The steering file alone does not identify a pack. Include the layers,
    /// embedding, output head and all optional cold and n-gram tables, in order.
    pub(crate) fn snapshot_shards(&self, shards: &mut Vec<u64>) -> Result<()> {
        shards.extend_from_slice(&self.metadata_hashes);
        shards.push(self.embed.0.snapshot_hash()?);
        shards.push(self.head.0.snapshot_hash()?);
        for layer in &self.layers {
            shards.push(layer.st.snapshot_hash()?);
        }
        let mut buf = Vec::new();
        let mut add = |file: &std::fs::File| -> Result<()> {
            shards.push(crate::safetensors::sample_shard(file.metadata()?.len(), |at, n| {
                buf.resize(n, 0);
                pread(file, &mut buf, at)?;
                Ok(crate::snapshot::hash_fast(&buf))
            })?);
            Ok(())
        };
        if let Some(c) = &self.cold {
            for file in c.files.iter().flatten() {
                add(file)?;
            }
        }
        if let Some(p) = &self.ple {
            add(&p.idx)?;
            add(&p.bin)?;
        }
        Ok(())
    }

    /// The manifest's format (`qwen4-packed-1` or `qwen4-packed-1-split`).
    pub fn format(&self) -> &str {
        &self.format
    }

    /// The router modes the pack has (split checkpoints: `stock`, `fast`).
    pub fn router_modes(&self) -> &[String] {
        &self.router_modes
    }

    /// Routes with the router set `mode` (`split.routers.{mode}.*`; a split checkpoint starts
    /// with its manifest's default, `stock`). Takes effect for models loaded afterwards.
    pub fn set_router_mode(&mut self, mode: &str) -> Result<()> {
        if !self.router_modes.iter().any(|m| m == mode) {
            if self.router_modes.is_empty() {
                bail!(
                    "router mode {mode:?}: this {} checkpoint has one router (modes are for split checkpoints)",
                    self.format
                );
            }
            bail!("router mode {mode:?}: this checkpoint has {}", self.router_modes.join(", "));
        }
        self.router_mode = Some(mode.to_string());
        Ok(())
    }

    /// The manifest's default router mode.
    pub fn default_router_mode(&self) -> Option<&str> {
        self.default_router_mode.as_deref()
    }

    /// The router mode the experts are routed with (None: the checkpoint's one router).
    pub fn router_mode(&self) -> Option<&str> {
        self.router_mode.as_deref()
    }

    /// Sets the cold-expert cache's size in bytes (default 256 MB).
    pub fn set_cold_cache(&self, bytes: usize) {
        if let Some(c) = &self.cold {
            let mut cache = c.cache.lock().unwrap();
            cache.budget = bytes.max(1 << 20);
            cache.explicit_budget = true;
        }
    }

    /// The cold-expert store (split checkpoints).
    pub fn cold(&self) -> Option<&ColdStore> {
        self.cold.as_deref()
    }

    /// A status reader must not keep the model loaded or wait for a free session.
    #[cfg(feature = "server")]
    pub(crate) fn cold_handle(&self) -> Option<std::sync::Weak<ColdStore>> {
        self.cold.as_ref().map(Arc::downgrade)
    }

    /// The n-gram table reader.
    pub fn ple(&self) -> Option<&PleTable> {
        self.ple.as_deref()
    }

    pub(crate) fn ple_arc(&self) -> Option<Arc<PleTable>> {
        self.ple.clone()
    }

    /// The directory of the pack.
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    fn table(&self, kind: GgmlType) -> Result<&[f32]> {
        self.tables
            .get(&kind)
            .map(|v| &v[..])
            .with_context(|| format!("luts.safetensors has no table for {kind}"))
    }

    /// The layer and module (`self_attn.q_proj`) of a transformers weight name.
    fn split_name(full: &str) -> Option<(usize, &str)> {
        let rest = full.strip_prefix("model.language_model.layers.")?;
        let (l, sub) = rest.split_once('.')?;
        Some((l.parse().ok()?, sub.strip_suffix(".weight")?))
    }

    /// Whether `full` (a transformers weight name) is one of the pack's packed weights.
    pub(crate) fn has(&self, full: &str) -> bool {
        if matches!(full, "model.language_model.embed_tokens.weight" | "lm_head.weight") {
            return true;
        }
        Self::split_name(full).is_some_and(|(l, sub)| self.layers.get(l).is_some_and(|lf| lf.linears.contains_key(sub)))
    }

    /// The packed linear `full` (`[n_out, n_in]`), if it is one of the pack's: its codes borrowed
    /// from the mapped layer file, the input rotation as its fold, the distillation's adapter (if
    /// any) attached as an always-on LoRA update.
    pub(crate) fn lin<'a>(&'a self, files: &'a ModelFiles, full: &str, n_out: usize, n_in: usize) -> Result<Option<Lin<'a>>> {
        let Some((l, sub)) = Self::split_name(full) else { return Ok(None) };
        let Some(lf) = self.layers.get(l) else { return Ok(None) };
        let Some(meta) = lf.linears.get(sub) else { return Ok(None) };
        if meta.shape != [n_out, n_in] {
            bail!("{full}: packed as {:?}, expected [{n_out}, {n_in}]", meta.shape);
        }
        if meta.out_rot {
            bail!("{full}: dense linears with an output rotation are not supported");
        }
        let p = format!("lin.{sub}.");
        let st = &lf.st;
        let get = |k: &str| st.bytes(&format!("{p}{k}")).with_context(|| format!("layer {l}: {p}{k}"));
        let row_scale = match files.info(&format!("stage4_row_scale.{l}.{sub}")) {
            Some(_) => Some(f16s(files.bytes(&format!("stage4_row_scale.{l}.{sub}"))?)),
            None => None,
        };
        let mut lin = match meta.fmt.as_str() {
            "fp16" => {
                let name = format!("{p}dense");
                let info = st.info(&name).with_context(|| format!("layer {l}: {name}"))?;
                if row_scale.is_some() {
                    bail!("{full}: a row scale on a dense linear");
                }
                match info.dtype.as_str() {
                    "BF16" => bf16_lin(st.bytes(&name)?, n_out, n_in)?,
                    "F16" => Lin::from_gguf(GgmlType::F16, st.bytes(&name)?, n_out, n_in)?,
                    d => bail!("{full}: dense weight of dtype {d}"),
                }
            }
            "nvfp4r" => {
                // Decoded to f32 (the reference's weight exactly, a few MB for the pack's few
                // such matrices), the row scale applied to it.
                let outer = get("outer")?;
                let outer = f32::from_le_bytes(outer[..4].try_into()?);
                let w = nvfp4r_f32(get("codes")?, get("block_scales")?, outer, row_scale.as_deref(), n_out, n_in)
                    .with_context(|| full.to_string())?;
                let mut lin = Lin::gguf(GgufMatrix::new(GgmlType::F32, w.into(), n_out, n_in)?);
                let sb = signs_i8(get("s_blk")?);
                if sb.len() != 16 || !n_in.is_multiple_of(16) {
                    bail!("{full}: {} block signs", sb.len());
                }
                lin.fold = Some(Arc::new(Fold {
                    block: 16,
                    signs: sb.iter().cycle().take(n_in).copied().collect(),
                    perm: None,
                    regular: false,
                }));
                lin
            }
            f => {
                let kind = kind_of(f).with_context(|| format!("{full}: format {f} is not supported"))?;
                let codes = get("codes")?;
                let mut sc = f16s(get("scales")?);
                if let Some(rs) = &row_scale {
                    if rs.len() != n_out {
                        bail!("{full}: {} row scales", rs.len());
                    }
                    sc.iter_mut().zip(rs).for_each(|(s, r)| *s *= r);
                }
                let table = match st.info(&format!("{p}lut")) {
                    Some(_) => get("lut")?.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect(),
                    None => self.table(kind)?.to_vec(),
                };
                // SAFETY: the codes borrow the mapped layer file, which the pack (and so `files`)
                // keeps for 'a.
                let m = matrix(kind, unsafe { QBuf::borrowed(codes) }, &sc, &table, n_out, n_in).with_context(|| full.to_string())?;
                let mut lin = Lin::gguf(m);
                let s = signs_i8(get("s_in")?);
                if s.len() != n_in {
                    bail!("{full}: {} input signs for {n_in} inputs", s.len());
                }
                lin.fold = Some(fold(s));
                lin
            }
        };
        let (a, b) = (format!("lora.{l}.{sub}.A"), format!("lora.{l}.{sub}.B"));
        if let (Some(ai), Some(bi)) = (files.info(&a), files.info(&b)) {
            let r = ai.shape[0];
            if ai.shape != [r, n_in] || bi.shape != [n_out, r] {
                bail!("{a}: adapter shapes {:?} / {:?} for [{n_out}, {n_in}]", ai.shape, bi.shape);
            }
            let (av, bv) = (files.f32(&a)?, files.f32(&b)?);
            files.note_use(&a, true, false);
            files.note_use(&b, true, false);
            lin.set_lora(Some(Box::new(crate::lora::LoraDelta::fixed(av, &bv, r, n_in, n_out))));
        }
        Ok(Some(lin))
    }

    /// The router of layer `l` (`[n_exp, h]`, f32): the mode's set, or `mlp.gate.weight`.
    pub(crate) fn router(&self, files: &ModelFiles, l: usize) -> Result<Option<Vec<f32>>> {
        let Some(m) = &self.router_mode else { return Ok(None) };
        Ok(Some(files.f32(&format!("split.routers.{m}.layer_{l:02}"))?))
    }

    /// The token embedding (row buckets).
    pub(crate) fn embed_table(&self) -> Result<crate::model::Table<'_>> {
        let (st, meta) = &self.embed;
        let [rows, cols] = meta.shape;
        let rtb = st.bytes("row_to_bucket")?;
        let rtl = st.bytes("row_to_local")?;
        if rtb.len() != rows || rtl.len() != 4 * rows {
            bail!("embed_packed: row maps of {} / {} bytes for {rows} rows", rtb.len(), rtl.len());
        }
        let mut buckets = Vec::with_capacity(meta.buckets.len());
        for (i, b) in meta.buckets.iter().enumerate() {
            if b.bucket != i {
                bail!("embed_meta: bucket {} at {i}", b.bucket);
            }
            buckets.push(self.bucket(st, b, cols)?);
        }
        Ok(crate::model::Table::Lamq(Box::new(LamqTable {
            buckets,
            row_to_bucket: rtb,
            row_to_local: rtl,
            cols,
        })))
    }

    /// One bucket of the embedding or the head: `(weights, input signs)`.
    fn bucket(&self, st: &SafeTensors, b: &BucketMeta, cols: usize) -> Result<(GgufMatrix, Option<Arc<Fold>>)> {
        let k = b.bucket;
        if b.fmt == "fp16" {
            let name = format!("b{k}.dense");
            let info = st.info(&name).with_context(|| name.clone())?;
            let kind = match info.dtype.as_str() {
                "BF16" => GgmlType::BF16,
                "F16" => GgmlType::F16,
                d => bail!("{name}: dtype {d}"),
            };
            // SAFETY: borrowed from the mapped file the pack keeps (as long as its tables).
            return Ok((unsafe { GgufMatrix::borrowed(kind, st.bytes(&name)?, b.rows, cols)? }, None));
        }
        let kind = kind_of(&b.fmt).with_context(|| format!("bucket {k}: format {} is not supported", b.fmt))?;
        let sc = f16s(st.bytes(&format!("b{k}.scales"))?);
        let table = match st.info(&format!("b{k}.lut")) {
            Some(_) => st
                .bytes(&format!("b{k}.lut"))?
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect(),
            None => self.table(kind)?.to_vec(),
        };
        // SAFETY: borrowed from the mapped file the pack keeps.
        let m = matrix(
            kind,
            unsafe { QBuf::borrowed(st.bytes(&format!("b{k}.codes"))?) },
            &sc,
            &table,
            b.rows,
            cols,
        )?;
        let s = signs_i8(st.bytes(&format!("b{k}.s_in"))?);
        if s.len() != cols {
            bail!("bucket {k}: {} signs", s.len());
        }
        Ok((m, Some(fold(s))))
    }

    /// The output head (row buckets).
    pub(crate) fn head(&self) -> Result<Head<'_>> {
        let (st, meta) = &self.head;
        let [vocab, cols] = meta.shape;
        let mut buckets = Vec::with_capacity(meta.buckets.len());
        let mut seen = vec![false; vocab];
        for b in &meta.buckets {
            let (m, f) = self.bucket(st, b, cols)?;
            let mut lin = Lin::gguf(m);
            lin.fold = f;
            let rows: Vec<u32> = i32s(st.bytes(&format!("b{}.rows", b.bucket))?)
                .into_iter()
                .map(|r| r as u32)
                .collect();
            if rows.len() != b.rows
                || rows
                    .iter()
                    .any(|&r| r as usize >= vocab || std::mem::replace(&mut seen[r as usize], true))
            {
                bail!("head bucket {}: bad row list", b.bucket);
            }
            buckets.push((lin, rows));
        }
        if seen.iter().any(|s| !s) {
            bail!("head: rows missing from every bucket");
        }
        let spans = self
            .layers
            .iter()
            .map(|l| &l.st)
            .chain([&self.embed.0, &self.head.0])
            .filter_map(|st| st.mapping().map(|m| (m.bytes.as_ptr() as usize, m.bytes.len())))
            .collect();
        Ok(Head {
            buckets,
            vocab,
            cols,
            spans,
        })
    }

    /// The routed experts of layer `l` (`top_k` per token).
    pub(crate) fn experts(&self, l: usize, top_k: usize) -> Result<Experts<'_>> {
        let lf = self.layers.get(l).with_context(|| format!("no layer {l} in the pack"))?;
        let st = &lf.st;
        let (ne, h, mi) = lf.exp;
        let byte = |n: &str| st.bytes(n).with_context(|| format!("layer {l}: {n}"));
        let gu_fmt = byte("exp.gu.fmt")?.to_vec();
        let dn_fmt = byte("exp.dn.fmt")?.to_vec();
        let (gs, ds) = if st.info("exp.gu.hot_slot").is_some() {
            (i32s(byte("exp.gu.hot_slot")?), i32s(byte("exp.dn.hot_slot")?))
        } else {
            (i32s(byte("exp.gu.slot")?), i32s(byte("exp.dn.slot")?))
        };
        if gu_fmt.len() != ne || dn_fmt.len() != ne || gs.len() != ne || ds.len() != ne {
            bail!("layer {l}: expert tables for {ne} experts");
        }
        let gu_in = signs_i8(byte("exp.gu.s_in")?);
        if gu_in.len() != h {
            bail!("layer {l}: {} gate/up input signs", gu_in.len());
        }
        let mut hot: Vec<Option<ExpertW<'_>>> = (0..ne).map(|_| None).collect();
        let mut gpu_hot: Vec<Option<XDesc>> = vec![None; ne];
        for e in 0..ne {
            match (gs[e] >= 0, ds[e] >= 0) {
                (true, true) => {}
                (false, false) => continue,
                _ => bail!("layer {l}, expert {e}: gate/up and down not both resident"),
            }
            let side = |sd: &str, fmt: &str, slot: usize, m: usize, n: usize, unrot: &[String]| -> Result<(Side<'_>, Option<XSide>)> {
                let p = format!("exp.{sd}.{fmt}.");
                if fmt == "nvfp4r" {
                    let (cb, bb) = (m * n / 2, m * n / 16);
                    let codes = byte(&format!("{p}codes"))?;
                    let bs = byte(&format!("{p}block_scales"))?;
                    let outer = byte(&format!("{p}outer"))?;
                    let sb = byte(&format!("{p}s_blk"))?;
                    if codes.len() < (slot + 1) * cb
                        || bs.len() < (slot + 1) * bb
                        || outer.len() < 4 * (slot + 1)
                        || sb.len() < 16 * (slot + 1)
                    {
                        bail!("layer {l}: {p}* too short for slot {slot}");
                    }
                    let lin = nvfp4r_lin(
                        &codes[slot * cb..(slot + 1) * cb],
                        &bs[slot * bb..(slot + 1) * bb],
                        f32::from_le_bytes(outer[4 * slot..4 * slot + 4].try_into()?),
                        &sb[16 * slot..16 * (slot + 1)],
                        m,
                        n,
                    )?;
                    let xs = XSide {
                        kind: GgmlType::NVFP4,
                        codes: codes[slot * cb..].as_ptr() as usize,
                        scales: bs[slot * bb..].as_ptr() as usize,
                        s_in: sb[16 * slot..].as_ptr() as usize,
                        s_out: outer[4 * slot..].as_ptr() as usize,
                        table: 0,
                    };
                    return Ok(((lin, None, None), Some(xs)));
                }
                let kind = kind_of(fmt).with_context(|| format!("layer {l}: expert format {fmt} is not supported"))?;
                let codes = byte(&format!("{p}codes"))?;
                let rb = kind.row_bytes(n) * m;
                if codes.len() < (slot + 1) * rb {
                    bail!("layer {l}: {p}codes too short for slot {slot}");
                }
                let scb = byte(&format!("{p}scales"))?;
                let sc = f16s(&scb[slot * m * 2..(slot + 1) * m * 2]);
                let (table, table_at): (Vec<f32>, usize) = match st.info(&format!("{p}lut")) {
                    Some(_) => {
                        let b = byte(&format!("{p}lut"))?;
                        (
                            b.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect(),
                            b.as_ptr() as usize,
                        )
                    }
                    None => {
                        let t = self.table(kind)?;
                        (t.to_vec(), t.as_ptr() as usize)
                    }
                };
                // SAFETY: borrowed from the mapped layer file the pack keeps.
                let mat = matrix(
                    kind,
                    unsafe { QBuf::borrowed(&codes[slot * rb..(slot + 1) * rb]) },
                    &sc,
                    &table,
                    m,
                    n,
                )?;
                // (With the sign bits' address, for the device descriptors.)
                let bits = |name: &str, len: usize| -> Result<Option<(Arc<Fold>, usize)>> {
                    let full = format!("{p}{name}");
                    if st.info(&full).is_none() {
                        return Ok(None);
                    }
                    let b = byte(&full)?;
                    let per = len.div_ceil(8);
                    let r = &b[slot * per..(slot + 1) * per];
                    Ok(Some((fold(signs_bits(r, len)), r.as_ptr() as usize)))
                };
                let s_in = if sd == "dn" { bits("s_in_bits", n)? } else { None };
                let s_out = if unrot.iter().any(|u| u == fmt) {
                    None
                } else {
                    bits("s_out_bits", m)?
                };
                let xs = XSide {
                    kind,
                    codes: codes[slot * rb..].as_ptr() as usize,
                    scales: scb[slot * m * 2..].as_ptr() as usize,
                    s_in: s_in.as_ref().map_or(0, |b| b.1),
                    s_out: s_out.as_ref().map_or(0, |b| b.1),
                    table: table_at,
                };
                Ok(((Lin::gguf(mat), s_in.map(|b| b.0), s_out.map(|b| b.0)), Some(xs)))
            };
            let (gf, df) = (fmt_of_id(gu_fmt[e]), fmt_of_id(dn_fmt[e]));
            let ((gu, _, gu_out), gx) = side("gu", gf, gs[e] as usize, 2 * mi, h, &lf.unrotated[0])?;
            let ((dn, dn_in, dn_out), dx) = side("dn", df, ds[e] as usize, h, mi, &lf.unrotated[1])?;
            if let (Some(gu), Some(dn)) = (gx, dx) {
                gpu_hot[e] = Some(XDesc { gu, dn });
            }
            hot[e] = Some(ExpertW::new(gu, dn, gu_out, dn_in, dn_out).with_context(|| format!("layer {l}, expert {e}"))?);
        }
        let cold = if hot.iter().any(Option::is_none) {
            Some(
                self.cold
                    .clone()
                    .with_context(|| format!("layer {l}: experts neither resident nor in a cold file"))?,
            )
        } else {
            None
        };
        Ok(Experts {
            layer: l,
            n: ne,
            h,
            inter: mi,
            top_k,
            gu_in: fold(gu_in),
            hot,
            gpu_hot,
            cold,
        })
    }
}

// ----------------------------------------------------------------------------- device decoding

/// The decode plan of a pack's model on the active backend (Metal: `crate::metal::lamq`, CUDA:
/// `crate::cuda::lamq`): its
/// one-token graph (`QwenModel::exp_gpu_graph` with the routed experts as placeholders and no
/// head) run with the table-code matvecs, the experts read in place (the hot ones) or into a
/// device cache from the cold files between layers, and the bucketed head. None where the
/// backend has none (the CPU then decodes).
pub(crate) fn gpu_plan(
    be: &'static dyn crate::gpu::Backend,
    m: &crate::qwen::QwenModel<'_>,
    g: &crate::gpu::decode::Graph<'_>,
) -> Option<Box<dyn crate::gpu::decode::DecodePlan>> {
    if std::env::var("OXINFER_LAMQ_GPU").is_ok_and(|v| v == "0") {
        return None;
    }
    #[cfg(all(feature = "gpu", any(target_os = "macos", target_os = "ios"), target_arch = "aarch64"))]
    if let Some(mb) = be.as_any().and_then(|a| a.downcast_ref::<crate::metal::MetalBackend>()) {
        return crate::metal::lamq::plan(mb, m, g);
    }
    #[cfg(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32"))))]
    if let Some(cb) = be.as_any().and_then(|a| a.downcast_ref::<crate::cuda::CudaBackend>()) {
        return crate::cuda::lamq::plan(cb, m, g);
    }
    let _ = (be, m, g);
    None
}

/// [`Experts::forward`] of a prompt pass on the device (`crate::metal::lamq`'s, `crate::cuda::lamq`'s), when the
/// model's decode plan is there; false (nothing done) otherwise.
fn gpu_experts(ex: &Experts, x: &[f32], t: usize, routes: &[Vec<(usize, f32)>], y: &mut [f32]) -> bool {
    if std::env::var("OXINFER_LAMQ_GPU_PROMPT").is_ok_and(|v| v == "0") {
        return false;
    }
    #[cfg(all(feature = "gpu", any(target_os = "macos", target_os = "ios"), target_arch = "aarch64"))]
    if crate::gpu::active().is_some() {
        let _timer = crate::prof::start(crate::prof::Cat::Matmul);
        return crate::metal::lamq::experts_prompt(ex as *const Experts as usize, x, t, routes, y);
    }
    #[cfg(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32"))))]
    if crate::gpu::active().is_some() {
        let _timer = crate::prof::start(crate::prof::Cat::Matmul);
        return crate::cuda::lamq::experts_prompt(ex as *const Experts as usize, x, t, routes, y);
    }
    let _ = (ex, x, t, routes, y);
    false
}

// ----------------------------------------------------------------------------- tables and head

/// A token embedding of row buckets (`embed_packed.safetensors`): row `r` is row
/// `row_to_local[r]` of bucket `row_to_bucket[r]`, decoded and rotated back with the bucket's
/// signs (`diag(s) H q`).
pub struct LamqTable<'a> {
    /// (Plain matrices, not `Lin`s: a table keeps no device state.)
    buckets: Vec<(GgufMatrix, Option<Arc<Fold>>)>,
    row_to_bucket: &'a [u8],
    row_to_local: &'a [u8],
    cols: usize,
}

impl LamqTable<'_> {
    /// Bytes of the codes and scales held.
    pub fn bytes(&self) -> usize {
        self.buckets.iter().map(|(m, _)| m.bytes()).sum::<usize>() + self.row_to_bucket.len() + self.row_to_local.len()
    }

    /// Row `r` into `out` (`cols` values).
    pub fn row(&self, r: usize, out: &mut [f32]) {
        let b = self.row_to_bucket[r] as usize;
        let loc = i32::from_le_bytes(self.row_to_local[4 * r..4 * r + 4].try_into().unwrap()) as usize;
        let (m, f) = &self.buckets[b];
        m.dequantize_rows(loc, loc + 1, &mut out[..self.cols]);
        if let Some(f) = f {
            f.unfold(out);
        }
    }
}

/// The output head of row buckets (`head_packed.safetensors`): bucket `b` gives the logits of
/// its rows.
pub(crate) struct Head<'a> {
    buckets: Vec<(Lin<'a>, Vec<u32>)>,
    vocab: usize,
    cols: usize,
    #[cfg_attr(
        not(all(feature = "gpu", any(target_os = "macos", target_os = "ios"), target_arch = "aarch64")),
        allow(dead_code)
    )]
    spans: Vec<(usize, usize)>,
}

impl<'a> Head<'a> {
    #[cfg_attr(
        not(all(feature = "gpu", any(target_os = "macos", target_os = "ios"), target_arch = "aarch64")),
        allow(dead_code)
    )]
    /// The buckets: each one's weights (with its input signs as the fold) and its rows.
    pub(crate) fn buckets(&self) -> &[(Lin<'a>, Vec<u32>)] {
        &self.buckets
    }

    #[cfg_attr(
        not(all(feature = "gpu", any(target_os = "macos", target_os = "ios"), target_arch = "aarch64")),
        allow(dead_code)
    )]
    /// Rows (the vocabulary) and columns.
    pub(crate) fn shape(&self) -> (usize, usize) {
        (self.vocab, self.cols)
    }

    #[cfg_attr(
        not(all(feature = "gpu", any(target_os = "macos", target_os = "ios"), target_arch = "aarch64")),
        allow(dead_code)
    )]
    /// The pack's mapped files (`(address, length)`), which the device plans wrap once.
    pub(crate) fn spans(&self) -> &[(usize, usize)] {
        &self.spans
    }

    /// Logits `[t, vocab]` of `t` rows of `x`, into `out`.
    pub(crate) fn logits(&self, x: &[f32], t: usize, out: &mut [f32]) {
        let mut ys: Vec<Vec<f32>> = self.buckets.iter().map(|(_, r)| vec![0f32; t * r.len()]).collect();
        let mut jobs: Vec<(&Lin, usize, &mut [f32])> = self
            .buckets
            .iter()
            .zip(ys.iter_mut())
            .map(|((l, r), y)| (l, r.len(), &mut y[..]))
            .collect();
        crate::model::linear_multi(&mut jobs, self.cols, x, t);
        drop(jobs);
        let v = self.vocab;
        for ((_, rows), y) in self.buckets.iter().zip(&ys) {
            let m = rows.len();
            for ti in 0..t {
                let (o, yr) = (&mut out[ti * v..(ti + 1) * v], &y[ti * m..(ti + 1) * m]);
                for (&r, &val) in rows.iter().zip(yr) {
                    o[r as usize] = val;
                }
            }
        }
    }
}

// ----------------------------------------------------------------------------- experts

/// A buffer handed to the tasks of a parallel region (each task its own buffer).
#[derive(Clone, Copy)]
struct SyncPtr(*mut f32);
unsafe impl Send for SyncPtr {}
unsafe impl Sync for SyncPtr {}

impl SyncPtr {
    fn get(self) -> *mut f32 {
        self.0
    }
}

/// One side of an expert (gate/up or down): its weights, input and output rotations.
type Side<'a> = (Lin<'a>, Option<Arc<Fold>>, Option<Arc<Fold>>);

/// One routed expert: its gate/up (`[2 inter, h]`) and down (`[h, inter]`) codes, with the
/// rotations around them.
pub(crate) struct ExpertW<'a> {
    gu: Lin<'a>,
    dn: Lin<'a>,
    gu_out: Option<Arc<Fold>>,
    /// The down projection's input rotation (none for `nvfp4r`, whose weight carries its own
    /// fold: such sides run on `crate::model::linear` over the unrotated input).
    dn_in: Option<Arc<Fold>>,
    dn_out: Option<Arc<Fold>>,
    /// Cache bytes (cold experts).
    bytes: usize,
    /// A cold expert's memory, which `gu` and `dn` borrow (handed back to the store's free
    /// buffers when the expert leaves the cache).
    backing: Option<Box<[u64]>>,
}

impl<'a> ExpertW<'a> {
    fn new(gu: Lin<'a>, dn: Lin<'a>, gu_out: Option<Arc<Fold>>, dn_in: Option<Arc<Fold>>, dn_out: Option<Arc<Fold>>) -> Result<Self> {
        if is_codes(&dn) && dn_in.is_none() {
            bail!("no down input signs");
        }
        Ok(ExpertW {
            gu,
            dn,
            gu_out,
            dn_in,
            dn_out,
            bytes: 0,
            backing: None,
        })
    }
}

/// Whether `l` is a table-code matrix (run on the decode kernel over a rotated input), else an
/// `nvfp4r` side (its own fold, `crate::model::linear`).
fn is_codes(l: &Lin) -> bool {
    matches!(&l.w, crate::model::Weight::Gguf(m) if m.kind.is_lamq())
}

/// An `nvfp4r` expert side: ggml NVFP4 blocks (the same bytes regrouped, the tensor-wide factor
/// `outer`) read through the block-of-16 rotation of `s_blk` (its fold): what the reference
/// computes from the expert's unrotated input.
fn nvfp4r_lin(codes: &[u8], bs: &[u8], outer: f32, s_blk: &[u8], m: usize, n: usize) -> Result<Lin<'static>> {
    let mut lin = Lin::gguf(crate::model::nvfp4_blocks(codes, bs, outer, m, n)?);
    let sb = signs_i8(s_blk);
    if sb.len() != 16 || !n.is_multiple_of(16) {
        bail!("nvfp4r: {} block signs", sb.len());
    }
    lin.fold = Some(Arc::new(Fold {
        block: 16,
        signs: sb.iter().cycle().take(n).copied().collect(),
        perm: None,
        regular: false,
    }));
    Ok(lin)
}

/// The routed experts of one layer: the hot ones in memory, the rest from the cold store.
pub(crate) struct Experts<'a> {
    layer: usize,
    pub(crate) n: usize,
    h: usize,
    pub(crate) inter: usize,
    pub(crate) top_k: usize,
    /// The gate/up input rotation, shared by the layer's experts.
    gu_in: Arc<Fold>,
    hot: Vec<Option<ExpertW<'a>>>,
    /// Where the hot experts' parts are in the mapped layer file (None: not resident, or an
    /// `nvfp4r` side), for the device plans.
    #[cfg_attr(
        not(all(feature = "gpu", any(target_os = "macos", target_os = "ios"), target_arch = "aarch64")),
        allow(dead_code)
    )]
    gpu_hot: Vec<Option<XDesc>>,
    cold: Option<Arc<ColdStore>>,
}

/// One side (gate/up or down) of a routed expert as the device plans read it: its table codes,
/// f16 row scales, input and output sign bits (0: none) and table (f32); for an `nvfp4r` side
/// (`kind` NVFP4) its E2M1 codes, E4M3 block scales, its 16 block signs (int8) in `s_in` and its
/// tensor-wide factor (f32) in `s_out`. In a [`XDesc`] of a hot expert these are addresses in the
/// mapped layer file (the table: in memory); in a [`ColdDesc`] the parts' byte offsets in the
/// cold entry (the table an address).
#[cfg_attr(
    not(all(feature = "gpu", any(target_os = "macos", target_os = "ios"), target_arch = "aarch64")),
    allow(dead_code)
)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct XSide {
    pub kind: GgmlType,
    pub codes: usize,
    pub scales: usize,
    pub s_in: usize,
    pub s_out: usize,
    pub table: usize,
}

/// A routed expert for the device plans (see [`XSide`]).
#[cfg_attr(
    not(all(feature = "gpu", any(target_os = "macos", target_os = "ios"), target_arch = "aarch64")),
    allow(dead_code)
)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct XDesc {
    pub gu: XSide,
    pub dn: XSide,
}

/// A cold expert for the device plans: its entry's length in the layer's cold file and its parts
/// (offsets in the entry, see [`XSide`]).
#[cfg_attr(
    not(all(feature = "gpu", any(target_os = "macos", target_os = "ios"), target_arch = "aarch64")),
    allow(dead_code)
)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct ColdDesc {
    /// File-relative address for direct views of cached files on macOS.
    #[cfg(target_os = "macos")]
    pub offset: u64,
    pub nbytes: usize,
    pub x: XDesc,
}

/// The routes of one active expert, in strictly increasing token order.
/// A contiguous run (including any single token) is already laid out for
/// the projection. Copy sparse runs just once into a right-sized buffer.
fn expert_rows<'a>(x: &'a [f32], h: usize, routes: &[(usize, f32)]) -> Cow<'a, [f32]> {
    let first = routes[0].0;
    if routes.last().unwrap().0 + 1 == first + routes.len() {
        return Cow::Borrowed(&x[first * h..(first + routes.len()) * h]);
    }
    let mut rows = Vec::with_capacity(routes.len() * h);
    for &(ti, _) in routes {
        rows.extend_from_slice(&x[ti * h..(ti + 1) * h]);
    }
    Cow::Owned(rows)
}

/// Merge a token range per task, in expert order even when several
/// experts contribute to the same row. Routes are sorted by token.
/// Unfold directly in the worker's scratch so the down projection
/// stays read-only and the sum can consume the rotated row at once.
fn merge_expert_rows(y: &mut [f32], h: usize, rows: usize, toks: &[Vec<(usize, f32)>], outputs: &[Vec<f32>], folds: &[Option<&Fold>]) {
    crate::kernels::for_chunks(y, rows * h, true, |i, dst| {
        let first = i * rows;
        let end = first + dst.len() / h;
        ROW.with(|buf| {
            let mut buf = buf.borrow_mut();
            if buf.len() < h {
                buf.resize(h, 0.0);
            }
            let tmp = &mut buf[..h];
            for ((tk, di), fold) in toks.iter().zip(outputs).zip(folds) {
                if tk[0].0 >= end || tk.last().unwrap().0 < first {
                    continue;
                }
                let skip = tk.partition_point(|&(ti, _)| ti < first);
                for (&(ti, wt), dr) in tk[skip..].iter().zip(di[skip * h..].chunks(h)) {
                    if ti >= end {
                        break;
                    }
                    let dr = if let Some(f) = fold {
                        tmp.copy_from_slice(dr);
                        f.unfold(tmp);
                        &*tmp
                    } else {
                        dr
                    };
                    let at = (ti - first) * h;
                    for (o, &v) in dst[at..at + h].iter_mut().zip(dr) {
                        *o += wt * v;
                    }
                }
            }
        });
    });
}

/// `y = W x` for each expert of a stage, all in one parallel region of the decode kernel (each
/// row decoded once for all the expert's tokens). `xs[i]` (`[n_i, n_in]`) and `ys[i]` (`[n_i,
/// n_out]`) are expert `i`'s input and output.
fn expert_stage(lins: &[&Lin], xs: &[&[f32]], ns: &[usize], ys: &mut [Vec<f32>], n_out: usize, n_in: usize) {
    let mut jobs = Vec::with_capacity(lins.len());
    for (i, l) in lins.iter().enumerate() {
        let crate::model::Weight::Gguf(m) = &l.w else { unreachable!() };
        if !m.kind.is_lamq() {
            // An nvfp4r side over its unrotated input (`xs[i]`), with its own fold.
            crate::model::linear(l, n_out, n_in, xs[i], ns[i], &mut ys[i]);
            continue;
        }
        assert!(ys[i].len() >= ns[i] * n_out && xs[i].len() >= ns[i] * n_in && m.n_out == n_out && m.n_in == n_in);
        jobs.push(Job {
            m,
            x: xs[i],
            t: ns[i],
            independent: INDEPENDENT_ROWS.get(),
            y: ys[i].as_mut_ptr(),
        });
    }
    if jobs.is_empty() {
        return;
    }
    // SAFETY: each output has `n_i * n_out` floats (checked) and is its job's alone.
    unsafe { run_jobs(&jobs) };
}

impl Experts<'_> {
    /// Adds the routed experts' outputs for `routes` (per token: `(expert, weight)`) of the `t`
    /// rows of `x` (`[t, h]`) to `y`.
    pub(crate) fn forward(&self, x: &[f32], t: usize, routes: &[Vec<(usize, f32)>], y: &mut [f32]) {
        // Prompt passes: on the device of the model's decode plan where there is one.
        if t > DECODE_MAX_T && gpu_experts(self, x, t, routes, y) {
            return;
        }
        self.forward_cpu(x, t, routes, y, FREE_BUFFERS);
    }

    fn forward_cpu(&self, x: &[f32], t: usize, routes: &[Vec<(usize, f32)>], y: &mut [f32], limit: usize) {
        // Group in one pass over the routes instead of scanning every token
        // again for each expert. Keep both sums in their original order.
        let mut by = vec![Vec::new(); self.hot.len()];
        for (ti, row) in routes.iter().enumerate() {
            for &(e, weight) in row {
                let entries = &mut by[e];
                if entries.last().is_none_or(|&(last, _)| last != ti) {
                    entries.push((ti, weight));
                }
            }
        }
        let (used, toks): (Vec<_>, Vec<_>) = by.into_iter().enumerate().filter(|(_, ts)| !ts.is_empty()).unzip();
        // Read missing weights in parallel. One cache lookup per distinct
        // expert, with the number of rows it will serve on this pass.
        let cold: Vec<_> = used
            .iter()
            .zip(&toks)
            .filter(|(e, _)| self.hot[**e].is_none())
            .map(|(&e, ts)| (e, ts.len()))
            .collect();
        if used.is_empty() {
            return;
        }

        // A long prompt can miss on hundreds of experts in one layer.
        // Project contiguous groups in expert order, keeping each group's
        // reads within the spare buffer pool. Balance the groups to avoid
        // a tiny final parallel region. Small passes stay in one group.
        let groups = if cold.len() > limit { used.len().div_ceil(limit) } else { 1 };
        let chunk = used.len().div_ceil(groups);
        let mut xr = Vec::new();
        let mut pending = None;
        let mut first = 0;
        for (used, toks) in used.chunks(chunk).zip(toks.chunks(chunk)) {
            let end = first + cold[first..].partition_point(|&(e, _)| e <= *used.last().unwrap());
            let fetched = if first < end {
                let _reads = crate::prof::phase(9, "expert reads");
                let store = self.cold.as_ref().unwrap();
                let requests = pending.get_or_insert_with(|| store.lookup(self.layer, &cold, t));
                store
                    .fetch(self.layer, &mut requests[first..end], t)
                    .unwrap_or_else(|e| panic!("layer {}: cold experts: {e:#}", self.layer))
            } else {
                Vec::new()
            };
            first = end;
            let mut cold_weights = fetched.iter();
            let ws: Vec<&ExpertW> = used
                .iter()
                .map(|&e| self.hot[e].as_ref().unwrap_or_else(|| cold_weights.next().unwrap().as_ref()))
                .collect();
            self.project(x, t, toks, &ws, &mut xr, y);
            if !fetched.is_empty() {
                self.cold.as_ref().unwrap().recycle(fetched);
            }
        }
    }

    fn project(&self, x: &[f32], t: usize, toks: &[Vec<(usize, f32)>], ws: &[&ExpertW], xr: &mut Vec<f32>, y: &mut [f32]) {
        let (h, mi) = (self.h, self.inter);
        let inputs = crate::prof::phase(21, "expert inputs");
        let ns: Vec<usize> = toks.iter().map(Vec::len).collect();
        // Table codes share a rotation. Each nvfp4r side reads the
        // original input and applies its own fold.
        if xr.is_empty() && ws.iter().any(|w| is_codes(&w.gu)) {
            xr.resize(t * h, 0.0);
            self.gu_in.apply(&x[..t * h], h, xr);
        }
        let gathered: Vec<_> = toks
            .iter()
            .zip(ws)
            .map(|(tk, w)| expert_rows(if is_codes(&w.gu) { xr } else { x }, h, tk))
            .collect();
        let xs: Vec<&[f32]> = gathered.iter().map(AsRef::as_ref).collect();
        let mut g: Vec<Vec<f32>> = ns.iter().map(|&n| vec![0f32; n * 2 * mi]).collect();
        let gu: Vec<&Lin> = ws.iter().map(|w| &w.gu).collect();
        drop(inputs);
        expert_stage(&gu, &xs, &ns, &mut g, 2 * mi, h);
        let activation = crate::prof::phase(22, "expert activation");
        // Output rotation, SiLU gate, the down projection's input rotation: a task per expert
        // when there are rows enough to share (prompts), else on this thread.
        let par = ns.iter().sum::<usize>() > 32;
        let mut ar: Vec<Vec<f32>> = ns.iter().map(|&n| vec![0f32; n * mi]).collect();
        {
            let gp: Vec<SyncPtr> = g.iter_mut().map(|v| SyncPtr(v.as_mut_ptr())).collect();
            let ap: Vec<SyncPtr> = ar.iter_mut().map(|v| SyncPtr(v.as_mut_ptr())).collect();
            let run = |i: usize| {
                let (w, n) = (ws[i], ns[i]);
                // SAFETY: task i alone touches expert i's buffers, which outlive the region.
                let gi = unsafe { std::slice::from_raw_parts_mut(gp[i].get(), n * 2 * mi) };
                let ai = unsafe { std::slice::from_raw_parts_mut(ap[i].get(), n * mi) };
                if let Some(f) = &w.gu_out {
                    gi.chunks_mut(2 * mi).for_each(|r| f.unfold(r));
                }
                // The gate row is dead after SiLU. Use it for the
                // intermediate product, then fold directly into ai.
                for (out, row) in ai.chunks_mut(mi).zip(gi.chunks_mut(2 * mi)) {
                    let (gate, up) = row.split_at_mut(mi);
                    for (gv, &uv) in gate.iter_mut().zip(up.iter()) {
                        *gv = *gv / (1.0 + (-*gv).exp()) * uv;
                    }
                    match &w.dn_in {
                        Some(f) => f.apply(gate, mi, out),
                        None => out.copy_from_slice(gate),
                    }
                }
            };
            if par {
                crate::pool::run(ws.len(), &run);
            } else {
                (0..ws.len()).for_each(run);
            }
        }
        drop(g);
        // Down overwrites a full hidden row per token. Reuse any
        // buffers we allocated for sparse gate/up inputs of that shape.
        let mut d: Vec<Vec<f32>> = gathered
            .into_iter()
            .map(|rows| match rows {
                Cow::Owned(v) => v,
                Cow::Borrowed(v) => vec![0f32; v.len()],
            })
            .collect();
        let dn: Vec<&Lin> = ws.iter().map(|w| &w.dn).collect();
        let xs: Vec<&[f32]> = ar.iter().map(|v| &v[..]).collect();
        drop(activation);
        expert_stage(&dn, &xs, &ns, &mut d, h, mi);
        let _merge = crate::prof::phase(23, "expert merge");
        let folds: Vec<_> = ws.iter().map(|w| w.dn_out.as_deref()).collect();
        let rows = if par { t.div_ceil(2 * crate::pool::threads()) } else { t };
        merge_expert_rows(&mut y[..t * h], h, rows.max(1), toks, &d, &folds);
    }

    #[cfg_attr(
        not(all(feature = "gpu", any(target_os = "macos", target_os = "ios"), target_arch = "aarch64")),
        allow(dead_code)
    )]
    /// The layer's index in the pack.
    pub(crate) fn layer(&self) -> usize {
        self.layer
    }

    #[cfg_attr(
        not(all(feature = "gpu", any(target_os = "macos", target_os = "ios"), target_arch = "aarch64")),
        allow(dead_code)
    )]
    /// The hidden size the experts read and write.
    pub(crate) fn hidden(&self) -> usize {
        self.h
    }

    #[cfg_attr(
        not(all(feature = "gpu", any(target_os = "macos", target_os = "ios"), target_arch = "aarch64")),
        allow(dead_code)
    )]
    /// The gate/up input signs (`+1 / -1`, `hidden` of them).
    pub(crate) fn gu_in_signs(&self) -> &[f32] {
        &self.gu_in.signs
    }

    #[cfg_attr(
        not(all(feature = "gpu", any(target_os = "macos", target_os = "ios"), target_arch = "aarch64")),
        allow(dead_code)
    )]
    /// Expert `e`'s device descriptor if it is resident (None: cold, or a side the device plans
    /// do not take).
    pub(crate) fn gpu_hot(&self, e: usize) -> Option<XDesc> {
        self.gpu_hot[e]
    }

    #[cfg_attr(
        not(all(feature = "gpu", any(target_os = "macos", target_os = "ios"), target_arch = "aarch64")),
        allow(dead_code)
    )]
    /// Whether expert `e` is resident.
    pub(crate) fn is_hot(&self, e: usize) -> bool {
        self.hot[e].is_some()
    }

    #[cfg_attr(
        not(all(feature = "gpu", any(target_os = "macos", target_os = "ios"), target_arch = "aarch64")),
        allow(dead_code)
    )]
    /// The cold store the non-resident experts come from.
    pub(crate) fn cold_store(&self) -> Option<&Arc<ColdStore>> {
        self.cold.as_ref()
    }

    /// Experts kept in memory.
    pub(crate) fn hot_count(&self) -> usize {
        self.hot.iter().filter(|e| e.is_some()).count()
    }

    /// Bytes of the resident experts' codes.
    pub(crate) fn hot_bytes(&self) -> usize {
        self.hot.iter().flatten().map(|e| e.gu.bytes() + e.dn.bytes()).sum()
    }
}

/// Cold experts (`layer_XX_cold.bin`), read with positional reads into a cache of bounded size
/// shared by the layers. The host keeps the weights of frequently routed experts longer.
pub struct ColdStore {
    files: Vec<Option<std::fs::File>>,
    index: Vec<HashMap<u32, ColdEntry>>,
    tables: HashMap<GgmlType, Vec<f32>>,
    unrotated: Vec<[Vec<String>; 2]>,
    dims: Vec<(usize, usize)>,
    cache: Mutex<HostCache>,
    gpu_cache: Mutex<Option<GpuCache>>,
    device: Mutex<DeviceCacheStats>,
    /// Memory of experts that left the cache, reused for the next ones read (no new pages to
    /// fault in and zero for each read).
    free: Mutex<Vec<Box<[u64]>>>,
    pub(crate) prompt: ColdCounters,
    pub(crate) decode: ColdCounters,
    pub(crate) preload: ColdCounters,
    pub(crate) prefetch: ColdCounters,
}

#[derive(Default)]
pub(crate) struct ColdCounters {
    hits: std::sync::atomic::AtomicU64,
    misses: std::sync::atomic::AtomicU64,
    read: std::sync::atomic::AtomicU64,
}

type ExpertKey = (u32, u32);

/// The raw file entry. Table-only weights also keep their f32 scales
/// and lookup tables in this buffer, after the on-disk bytes.
struct ColdRead<'a> {
    expert: usize,
    entry: &'a ColdEntry,
    gu: Option<GgmlType>,
    dn: Option<GgmlType>,
    /// Number of f32 scale and table entries for gate/up and down.
    floats: (usize, usize),
    buf: Box<[u64]>,
}

impl ColdRead<'_> {
    fn raw(&mut self) -> &mut [u8] {
        &mut words_as_bytes(&mut self.buf)[..self.entry.nbytes]
    }
}

fn words_as_bytes(words: &mut [u64]) -> &mut [u8] {
    // SAFETY: the whole slice is initialized, with no padding.
    // Every byte pattern is valid and the borrow remains exclusive.
    unsafe { std::slice::from_raw_parts_mut(words.as_mut_ptr().cast(), std::mem::size_of_val(words)) }
}

struct ColdLookup {
    expert: usize,
    priority: u64,
    weight: Option<Arc<ExpertW<'static>>>,
}

struct HostCache {
    map: HashMap<ExpertKey, (Arc<ExpertW<'static>>, u64)>,
    /// The smallest priority leaves first. A prompt may evict hundreds of
    /// entries per layer, so avoid scanning the entire map for each one.
    by_priority: BTreeSet<(u64, ExpertKey)>,
    /// A bounded count and its last visit, retained even after eviction.
    /// There is at most one entry per cold expert in the pack.
    recent: HashMap<ExpertKey, (u64, u8)>,
    bytes: usize,
    budget: usize,
    explicit_budget: bool,
    clock: u64,
}

impl HostCache {
    /// Time is measured in layers with cold routes. A layer usually
    /// reappears after a pass through the model. Reward repeated visits
    /// for up to `limit` passes and halve counts every four passes absent.
    /// On a prompt, use the fraction of rows routed to this expert. A
    /// single scan over the cold file should not displace every other layer.
    fn priority(&mut self, key: ExpertKey, layers: usize, rows: usize, tokens: usize, limit: u8) -> u64 {
        let pass = layers as u64;
        let (last, count) = self.recent.entry(key).or_default();
        let elapsed = self.clock - *last;
        *last = self.clock;
        // Independent decode rows are one visit per selected expert.
        // Counting them as a short prompt gives even a one-off selection
        // the maximum bonus at width two, degenerating into plain LRU.
        let bonus = if tokens > 1 && !INDEPENDENT_ROWS.get() {
            let uses = (16 * rows as u64 * pass / tokens as u64).min(8 * pass);
            *count = (uses / pass) as u8;
            uses
        } else {
            let repeats = *count >> (elapsed / (4 * pass)).min(7);
            *count = (repeats + 1).min(limit);
            u64::from(repeats) * pass
        };
        self.clock + bonus
    }

    fn hit(&mut self, key: ExpertKey, priority: u64) -> Option<Arc<ExpertW<'static>>> {
        let (w, old) = self.map.get_mut(&key)?;
        self.by_priority.remove(&(*old, key));
        *old = priority;
        self.by_priority.insert((priority, key));
        Some(w.clone())
    }

    fn insert(&mut self, key: ExpertKey, priority: u64, w: Arc<ExpertW<'static>>) {
        // Another session may have completed the same read while the lock
        // was released. Keep its allocation and its more recent priority.
        if let std::collections::hash_map::Entry::Vacant(e) = self.map.entry(key) {
            self.bytes += w.bytes;
            self.by_priority.insert((priority, key));
            e.insert((w, priority));
        }
    }

    fn evict(&mut self) -> Option<Arc<ExpertW<'static>>> {
        if self.bytes <= self.budget || self.map.len() <= 1 {
            return None;
        }
        let (_, key) = self.by_priority.pop_first().unwrap();
        let (w, _) = self.map.remove(&key).unwrap();
        self.bytes -= w.bytes;
        Some(w)
    }
}

/// Storage allocated for cold experts by live CUDA or Metal plans.
/// Counts include padding, exclude staging buffers and describe capacity
/// even before demand-loaded slots receive their first expert.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct DeviceCacheStats {
    /// Bytes reserved by the device cache.
    pub bytes: u64,
    /// Slots in the active plans, including preloaded experts.
    pub slots: u64,
    /// Slots holding experts permanently for the lifetime of a plan.
    pub preloaded: u64,
}

/// Cold expert traffic for one phase, summed over host and device plans.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ColdTraffic {
    pub hits: u64,
    pub misses: u64,
    /// File bytes, before any conversion to device formats.
    pub bytes_read: u64,
}

impl ColdCounters {
    pub(crate) fn note(&self, hits: u64, misses: u64, bytes: u64) {
        use std::sync::atomic::Ordering::Relaxed;
        if hits != 0 {
            self.hits.fetch_add(hits, Relaxed);
        }
        if misses != 0 {
            self.misses.fetch_add(misses, Relaxed);
        }
        if bytes != 0 {
            self.read.fetch_add(bytes, Relaxed);
        }
    }

    fn snapshot(&self) -> ColdTraffic {
        use std::sync::atomic::Ordering::Relaxed;
        ColdTraffic {
            hits: self.hits.load(Relaxed),
            misses: self.misses.load(Relaxed),
            bytes_read: self.read.load(Relaxed),
        }
    }
}

/// Cold expert reads across the host and device plans since load. Resident
/// experts bypass this store and do not contribute to the counts.
#[derive(Clone, Copy, Debug, Default)]
#[non_exhaustive]
pub struct ColdStats {
    pub hits: u64,
    pub misses: u64,
    /// Bytes read from cold expert files. Excludes unpacked matrices and buffer padding.
    pub bytes_read: u64,
    /// Bytes in the host cache. Device caches have their own buffers.
    pub cached_bytes: u64,
    /// Configured host cache budget in bytes.
    pub budget: u64,
    /// Live device allocations, separate from the host cache.
    pub device: DeviceCacheStats,
    /// Multi-token prompt passes. Each distinct expert in a layer counts once per pass.
    pub prompt: ColdTraffic,
    /// Single-token passes, including batches of independent sessions.
    pub decode: ColdTraffic,
    /// Reads to populate a resident device cache before the first step.
    pub preload: ColdTraffic,
    /// Speculative reads ahead of demand, currently on Metal.
    pub prefetch: ColdTraffic,
}

impl ColdStats {
    /// Fraction of cold expert lookups served from cache, from 0 to 1.
    /// Before the first lookup there is no measured hit ratio.
    pub fn hit_ratio(&self) -> Option<f64> {
        let lookups = self.hits as f64 + self.misses as f64;
        if lookups == 0. { None } else { Some(self.hits as f64 / lookups) }
    }
}

/// Free buffers the cold store keeps for reuse.
const FREE_BUFFERS: usize = 64;

impl ColdStore {
    /// GPU cache policy for a new plan, resolving the environment
    /// fallback only if this model has no explicit setting.
    pub fn gpu_cache(&self) -> GpuCache {
        (*self.gpu_cache.lock().unwrap())
            .or_else(|| std::env::var("OXINFER_LAMQ_GPU_CACHE_MB").ok()?.parse().ok())
            .unwrap_or(GpuCache::Auto)
    }

    /// A numeric host budget excludes direct mappings. Otherwise
    /// a Mac with spare memory may use the files directly.
    #[cfg(all(feature = "gpu", target_os = "macos", target_arch = "aarch64"))]
    pub(crate) fn cold_mapping(&self, layer: usize) -> Option<(memmap2::Mmap, &std::fs::File)> {
        if self.cache.lock().unwrap().explicit_budget {
            return None;
        }
        let file = self.files.get(layer)?.as_ref()?;
        // SAFETY: as with the mapped layer weights, the checkpoint files must
        // stay unchanged while loaded. The plan owns this read-only mapping.
        Some((unsafe { memmap2::Mmap::map(file).ok()? }, file))
    }

    fn open(
        dir: &Path,
        metas: Vec<(Option<String>, HashMap<String, ColdEntry>)>,
        tables: &HashMap<GgmlType, Vec<f32>>,
        layers: &[LayerFile],
        budget: usize,
    ) -> Result<Self> {
        let mut files = Vec::with_capacity(metas.len());
        let mut index = Vec::with_capacity(metas.len());
        for (l, (file, idx)) in metas.into_iter().enumerate() {
            let f = match &file {
                Some(name) if !idx.is_empty() => {
                    if name.contains(['/', '\\']) {
                        bail!("layer {l}: cold file {name:?}");
                    }
                    Some(std::fs::File::open(dir.join(name)).with_context(|| format!("layer {l}: {name}"))?)
                }
                _ => None,
            };
            let mut m = HashMap::with_capacity(idx.len());
            for (k, v) in idx {
                m.insert(k.parse::<u32>().with_context(|| format!("layer {l}: cold expert {k:?}"))?, v);
            }
            files.push(f);
            index.push(m);
        }
        Ok(ColdStore {
            files,
            index,
            tables: tables.clone(),
            unrotated: layers.iter().map(|l| l.unrotated.clone()).collect(),
            dims: layers.iter().map(|l| (l.exp.1, l.exp.2)).collect(),
            gpu_cache: Mutex::new(None),
            device: Mutex::default(),
            cache: Mutex::new(HostCache {
                recent: HashMap::new(),
                by_priority: BTreeSet::new(),
                map: HashMap::new(),
                bytes: 0,
                budget,
                explicit_budget: false,
                clock: 0,
            }),
            free: Mutex::new(Vec::new()),
            prompt: Default::default(),
            decode: Default::default(),
            preload: Default::default(),
            prefetch: Default::default(),
        })
    }

    #[cfg_attr(
        not(all(feature = "gpu", any(target_os = "macos", target_os = "ios"), target_arch = "aarch64")),
        allow(dead_code)
    )]
    /// Cold expert `e` of layer `l` for the device plans: its entry and its parts (None: not in
    /// the cold file, or a format they do not take).
    pub(crate) fn gpu_desc(&self, l: usize, e: usize) -> Option<ColdDesc> {
        let ent = self.index.get(l)?.get(&(e as u32))?;
        let (h, mi) = self.dims[l];
        let mut at: HashMap<(&str, &str), (usize, usize)> = HashMap::new();
        let mut pos = 0;
        for p in &ent.parts {
            at.insert((p.side.as_str(), p.name.as_str()), (pos, p.nbytes));
            pos += p.nbytes;
        }
        if pos > ent.nbytes {
            return None;
        }
        let side = |sd: &str, fmt: &str, m: usize, n: usize, unrot: &[String]| -> Option<XSide> {
            if fmt == "nvfp4r" {
                let (codes, cl) = *at.get(&(sd, "codes"))?;
                let (scales, sl) = *at.get(&(sd, "block_scales"))?;
                let (s_in, il) = *at.get(&(sd, "s_blk"))?;
                let (s_out, ol) = *at.get(&(sd, "outer"))?;
                if cl != m * n / 2 || sl != m * n / 16 || il != 16 || ol < 4 {
                    return None;
                }
                return Some(XSide {
                    kind: GgmlType::NVFP4,
                    codes,
                    scales,
                    s_in,
                    s_out,
                    table: 0,
                });
            }
            let kind = kind_of(fmt)?;
            let (codes, cl) = *at.get(&(sd, "codes"))?;
            let (scales, sl) = *at.get(&(sd, "scales"))?;
            if cl != m * kind.row_bytes(n) || sl != 2 * m {
                return None;
            }
            let s_in = at.get(&(sd, "s_in_bits")).map_or(0, |v| v.0);
            let s_out = match at.get(&(sd, "s_out_bits")) {
                Some(v) if !unrot.iter().any(|u| u == fmt) => v.0,
                _ => 0,
            };
            Some(XSide {
                kind,
                codes,
                scales,
                s_in,
                s_out,
                table: self.tables.get(&kind)?.as_ptr() as usize,
            })
        };
        let gu = side("gu", &ent.gu_fmt, 2 * mi, h, &self.unrotated[l][0])?;
        let dn = side("dn", &ent.dn_fmt, h, mi, &self.unrotated[l][1])?;
        // (Every table-code down projection has its input signs.)
        if dn.kind != GgmlType::NVFP4 && !at.contains_key(&("dn", "s_in_bits")) {
            return None;
        }
        Some(ColdDesc {
            #[cfg(target_os = "macos")]
            offset: ent.offset,
            nbytes: ent.nbytes,
            x: XDesc { gu, dn },
        })
    }

    #[cfg_attr(
        not(all(feature = "gpu", any(target_os = "macos", target_os = "ios"), target_arch = "aarch64")),
        allow(dead_code)
    )]
    /// Bytes `at..at + buf.len()` of cold expert `e` of layer `l`'s entry into `buf` (parts of
    /// one entry read in parallel).
    pub(crate) fn read_entry_at(&self, l: usize, e: usize, at: usize, buf: &mut [u8]) -> Result<()> {
        let ent = self.index[l]
            .get(&(e as u32))
            .with_context(|| format!("layer {l}: expert {e} is not in the cold file"))?;
        let f = self.files[l].as_ref().context("no cold file")?;
        let n = buf.len().min(ent.nbytes.saturating_sub(at));
        pread(f, &mut buf[..n], ent.offset + at as u64).with_context(|| format!("layer {l}: reading cold expert {e}"))
    }

    #[cfg_attr(
        not(all(feature = "gpu", any(target_os = "macos", target_os = "ios"), target_arch = "aarch64")),
        allow(dead_code)
    )]
    /// Release host cache entries and spare read buffers, returning their byte count.
    /// Active requests may still hold entries. Device slots have a separate lifetime.
    pub(crate) fn trim(&self) -> u64 {
        let (old, bytes) = {
            let mut cache = self.cache.lock().unwrap();
            cache.recent.clear();
            cache.by_priority.clear();
            (std::mem::take(&mut cache.map), std::mem::take(&mut cache.bytes))
        };
        drop(old);
        let buffers = std::mem::take(&mut *self.free.lock().unwrap());
        bytes as u64 + buffers.iter().map(|buf| std::mem::size_of_val(&**buf) as u64).sum::<u64>()
    }

    #[cfg(feature = "server")]
    pub(crate) fn spare_bytes(&self) -> u64 {
        self.free
            .lock()
            .unwrap()
            .iter()
            .map(|buf| std::mem::size_of_val(&**buf) as u64)
            .sum()
    }

    #[cfg_attr(
        not(all(feature = "gpu", any(target_os = "macos", target_os = "ios"), target_arch = "aarch64")),
        allow(dead_code)
    )]
    /// Bytes the cache holds now and may hold.
    pub(crate) fn cached(&self) -> (usize, usize) {
        let cache = self.cache.lock().unwrap();
        (cache.bytes, cache.budget)
    }

    /// Counts since load.
    pub fn stats(&self) -> ColdStats {
        let cache = self.cache.lock().unwrap();
        // Derive totals from these same samples, even during concurrent reads.
        let prompt = self.prompt.snapshot();
        let decode = self.decode.snapshot();
        let preload = self.preload.snapshot();
        let prefetch = self.prefetch.snapshot();
        let phases = [prompt, decode, preload, prefetch];
        ColdStats {
            hits: phases.iter().map(|t| t.hits).sum(),
            misses: phases.iter().map(|t| t.misses).sum(),
            bytes_read: phases.iter().map(|t| t.bytes_read).sum(),
            prompt,
            decode,
            preload,
            prefetch,
            cached_bytes: cache.bytes as u64,
            budget: cache.budget as u64,
            device: *self.device.lock().unwrap(),
        }
    }

    /// Look up all distinct cold experts once per layer, in expert order.
    /// Keep references to hits even if an earlier group of misses evicts
    /// them before their turn. Grouping must not advance the cache clock.
    fn lookup(&self, l: usize, es: &[(usize, usize)], tokens: usize) -> Vec<ColdLookup> {
        let mut cache = self.cache.lock().unwrap();
        cache.clock += 1;
        // A small cache can fill entirely with routes at the eight-pass
        // limit. They then evict one another in layer order every step.
        // Allow longer runs when even the first eviction candidate has
        // more than six passes of priority left.
        let saturated = cache
            .by_priority
            .first()
            .is_some_and(|&(p, _)| p > cache.clock + 6 * self.files.len() as u64);
        let limit = if saturated { 32 } else { 8 };
        es.iter()
            .map(|&(expert, rows)| {
                let key = (l as u32, expert as u32);
                let priority = cache.priority(key, self.files.len(), rows, tokens, limit);
                let weight = cache.hit(key, priority);
                ColdLookup { expert, priority, weight }
            })
            .collect()
    }

    #[cfg(test)]
    fn get_many(&self, l: usize, es: &[(usize, usize)], tokens: usize) -> Result<Vec<Arc<ExpertW<'static>>>> {
        self.fetch(l, &mut self.lookup(l, es, tokens), tokens)
    }

    /// Read a group's misses in parallel and take its saved hits.
    fn fetch(&self, l: usize, items: &mut [ColdLookup], tokens: usize) -> Result<Vec<Arc<ExpertW<'static>>>> {
        let counters = if tokens > 1 && !INDEPENDENT_ROWS.get() {
            &self.prompt
        } else {
            &self.decode
        };
        let miss: Vec<_> = items
            .iter()
            .enumerate()
            .filter_map(|(i, item)| item.weight.is_none().then_some(i))
            .collect();
        counters.note((items.len() - miss.len()) as u64, miss.len() as u64, 0);
        let take = |item: &mut ColdLookup| item.weight.take().unwrap();
        if miss.is_empty() {
            return Ok(items.iter_mut().map(take).collect());
        }
        let expert = |j: usize| items[miss[j]].expert;
        // During decode a layer can have fewer misses than workers. Read
        // large entries in pieces so the idle workers can help. For wide
        // prompts each worker can already read and convert a whole entry.
        const PIECE: usize = 128 << 10;
        let split = miss.len() < crate::pool::threads()
            && miss
                .iter()
                .all(|&i| self.index[l].get(&(items[i].expert as u32)).is_some_and(|e| e.nbytes >= 2 * PIECE));
        let ready = if split {
            let mut reads = (0..miss.len()).map(|j| self.prepare(l, expert(j))).collect::<Result<Vec<_>>>()?;
            self.read_parts(l, &mut reads, counters, PIECE)?;
            reads.into_iter().map(|read| Mutex::new(Some(read))).collect::<Vec<_>>()
        } else {
            Vec::new()
        };
        let loaded: Vec<Mutex<Option<Result<ExpertW<'static>>>>> = miss.iter().map(|_| Mutex::new(None)).collect();
        let run = |j: usize| {
            let input = if let Some(slot) = ready.get(j) {
                Ok(slot.lock().unwrap().take().unwrap())
            } else {
                self.read_one(l, expert(j), counters)
            };
            *loaded[j].lock().unwrap() = Some(input.and_then(|read| self.convert(l, read)));
        };
        if miss.len() == 1 {
            run(0);
        } else {
            crate::pool::run(miss.len(), &run);
        }
        // Keep I/O errors outside the lock. Inserting part of a failed
        // batch could leave the cache over budget until the next miss.
        let weights = loaded
            .into_iter()
            .map(|w| w.into_inner().unwrap().unwrap().map(Arc::new))
            .collect::<Result<Vec<_>>>()?;
        let mut evicted = Vec::new();
        {
            let mut cache = self.cache.lock().unwrap();
            for (i, w) in miss.into_iter().zip(weights) {
                let item = &mut items[i];
                cache.insert((l as u32, item.expert as u32), item.priority, w.clone());
                item.weight = Some(w);
            }
            while let Some(w) = cache.evict() {
                evicted.push(w);
            }
        }
        self.recycle(evicted);
        Ok(items.iter_mut().map(take).collect())
    }

    /// A low-priority read may be evicted before its first use. Recycle
    /// its backing allocation on the last release, by either the cache or
    /// the pass. No active expert can borrow a returned buffer.
    fn recycle(&self, experts: Vec<Arc<ExpertW<'static>>>) {
        let buffers = experts.into_iter().filter_map(Arc::into_inner).filter_map(|mut w| w.backing.take());
        self.save_buffers(buffers);
    }

    fn save_buffers(&self, mut buffers: impl Iterator<Item = Box<[u64]>>) {
        if let Some(buf) = buffers.next() {
            let mut free = self.free.lock().unwrap();
            if free.len() < FREE_BUFFERS {
                free.push(buf);
                let space = FREE_BUFFERS - free.len();
                free.extend(buffers.take(space));
            }
        }
    }

    /// A buffer of at least `words` 64-bit words: a free one if one is large enough.
    fn buffer(&self, words: usize) -> Box<[u64]> {
        let mut free = self.free.lock().unwrap();
        if let Some(i) = free
            .iter()
            .enumerate()
            .filter(|(_, b)| b.len() >= words && b.len() <= words + words / 4)
            .min_by_key(|(_, b)| b.len())
            .map(|(i, _)| i)
        {
            return free.swap_remove(i);
        }
        drop(free);
        vec![0u64; words].into_boxed_slice()
    }

    fn read_one(&self, l: usize, e: usize, counters: &ColdCounters) -> Result<ColdRead<'_>> {
        let mut read = self.prepare(l, e)?;
        self.read_entry_at(l, e, 0, read.raw())?;
        counters.note(0, 0, read.entry.nbytes as u64);
        Ok(read)
    }

    /// Split the reads into disjoint, independently scheduled pieces. A
    /// failed read leaves the whole group out of the cache.
    fn read_parts(&self, l: usize, reads: &mut [ColdRead], counters: &ColdCounters, size: usize) -> Result<()> {
        let mut tasks = Vec::new();
        for input in reads {
            let e = input.expert;
            for (j, part) in input.raw().chunks_mut(size).enumerate() {
                tasks.push((e, j * size, Mutex::new(part)));
            }
        }
        let error = std::sync::OnceLock::new();
        crate::pool::run(tasks.len(), &|i| {
            let (e, start, dst) = &tasks[i];
            let mut dst = dst.lock().unwrap();
            if let Err(err) = self.read_entry_at(l, *e, *start, &mut dst) {
                let _ = error.set(err);
            } else {
                counters.note(0, 0, dst.len() as u64);
            }
        });
        error.into_inner().map_or(Ok(()), Err)
    }

    fn prepare(&self, l: usize, e: usize) -> Result<ColdRead<'_>> {
        let ent = self.index[l]
            .get(&(e as u32))
            .with_context(|| format!("layer {l}: expert {e} is not in the cold file"))?;
        let (h, mi) = self.dims[l];
        // (None: nvfp4r, decoded on its own, no scales or table in the buffer.)
        let kd = |f: &str| -> Result<Option<GgmlType>> {
            match f {
                "nvfp4r" => Ok(None),
                f => Ok(Some(
                    kind_of(f).with_context(|| format!("layer {l}: cold expert format {f} is not supported"))?,
                )),
            }
        };
        let (gk, dk) = (kd(&ent.gu_fmt)?, kd(&ent.dn_fmt)?);
        let (gf, df) = (gk.map_or(0, |k| 2 * mi + table_len(k)), dk.map_or(0, |k| h + table_len(k)));
        let extra = if gk.is_some() && dk.is_some() { (gf + df).div_ceil(2) } else { 0 };
        let buf = self.buffer(ent.nbytes.div_ceil(8) + extra);
        Ok(ColdRead {
            expert: e,
            entry: ent,
            gu: gk,
            dn: dk,
            floats: (gf, df),
            buf,
        })
    }

    fn convert(&self, l: usize, input: ColdRead) -> Result<ExpertW<'static>> {
        let ColdRead {
            expert: e,
            entry: ent,
            gu: gk,
            dn: dk,
            floats: (gf, df),
            buf,
        } = input;
        let (h, mi) = self.dims[l];
        // Both matrices can borrow a single read buffer on a table-only
        // expert. An NVFP4 side owns repacked blocks instead. Keep only
        // the *other* side's codes in that case, and return the original
        // buffer to the reader as soon as both conversions finish.
        let keep = match (gk, dk) {
            (Some(_), Some(_)) => None,
            (Some(k), None) => Some(2 * mi * k.row_bytes(h)),
            (None, Some(k)) => Some(h * k.row_bytes(mi)),
            (None, None) => Some(0),
        };
        let code_bytes = keep.unwrap_or(ent.nbytes);
        ensure!(code_bytes <= ent.nbytes, "layer {l}, expert {e}: codes past the entry");
        let words = code_bytes.div_ceil(8);
        let (mut staging, mut buf) = if keep.is_some() {
            (Some(buf), self.buffer(words + (gf + df).div_ceil(2)))
        } else {
            (None, buf)
        };
        let (code_w, fl_w) = buf.split_at_mut(words);
        // SAFETY: fl_w holds at least ceil((gf + df) / 2) u64s, aligned
        // for f32 and disjoint from code_w. Every f32 bit pattern is valid.
        let fl = unsafe { std::slice::from_raw_parts_mut(fl_w.as_mut_ptr().cast::<f32>(), gf + df) };
        let (raw, mut compact) = if let Some(temp) = &mut staging {
            (
                &mut words_as_bytes(temp)[..ent.nbytes],
                Some(&mut words_as_bytes(code_w)[..code_bytes]),
            )
        } else {
            (&mut words_as_bytes(code_w)[..ent.nbytes], None)
        };
        let mut parts: HashMap<(&str, &str), (usize, usize)> = HashMap::new();
        let mut pos = 0;
        for p in &ent.parts {
            if pos + p.nbytes > raw.len() {
                bail!("layer {l}, expert {e}: parts past the entry");
            }
            parts.insert((p.side.as_str(), p.name.as_str()), (pos, p.nbytes));
            pos += p.nbytes;
        }
        let (fg, fd) = fl.split_at_mut(gf);
        let raw: &[u8] = raw;
        let mut side =
            |sd: &str, kind: Option<GgmlType>, fmt: &str, m: usize, n: usize, unrot: &[String], fl: &mut [f32]| -> Result<Side<'static>> {
                let get = |nm: &str| -> Result<&[u8]> {
                    let (o, len) = parts
                        .get(&(sd, nm))
                        .copied()
                        .with_context(|| format!("layer {l}, expert {e}: no {sd}.{nm}"))?;
                    Ok(&raw[o..o + len])
                };
                let Some(kind) = kind else {
                    let outer = get("outer")?;
                    let lin = nvfp4r_lin(
                        get("codes")?,
                        get("block_scales")?,
                        f32::from_le_bytes(outer.get(..4).context("nvfp4r outer")?.try_into()?),
                        get("s_blk")?,
                        m,
                        n,
                    )?;
                    return Ok((lin, None, None));
                };
                let codes = get("codes")?;
                let sc = get("scales")?;
                let table = self.tables.get(&kind).with_context(|| format!("no table for {kind}"))?;
                if sc.len() != 2 * m || codes.len() != m * kind.row_bytes(n) {
                    bail!(
                        "layer {l}, expert {e}: {sd} parts of {} / {} bytes for [{m}, {n}] {kind}",
                        codes.len(),
                        sc.len()
                    );
                }
                for (o, c) in fl[..m].iter_mut().zip(sc.as_chunks::<2>().0) {
                    *o = f16_to_f32(u16::from_le_bytes(*c));
                }
                fl[m..].copy_from_slice(table);
                // With separate staging only one projection at most has
                // table codes. Copy those before the staging buffer returns.
                let codes: &[u8] = if let Some(kept) = compact.take() {
                    kept.copy_from_slice(codes);
                    kept
                } else {
                    codes
                };
                // SAFETY: the codes and floats live in the expert's buffer, which the expert keeps
                // (and does not move: a boxed slice) for as long as its matrices exist.
                let mut mat = GgufMatrix::new(
                    kind,
                    unsafe { QBuf::borrowed(std::slice::from_raw_parts(codes.as_ptr(), codes.len())) },
                    m,
                    n,
                )?;
                mat.block_scales = Some(BlockScales {
                    s: unsafe { QBuf::borrowed(std::slice::from_raw_parts(fl.as_ptr(), fl.len())) },
                    e8m0: None,
                    rows: 1,
                    cols: n,
                });
                let s_in = parts.get(&(sd, "s_in_bits")).map(|&(o, len)| fold(signs_bits(&raw[o..o + len], n)));
                let s_out = match parts.get(&(sd, "s_out_bits")) {
                    Some(&(o, len)) if !unrot.iter().any(|u| u == fmt) => Some(fold(signs_bits(&raw[o..o + len], m))),
                    _ => None,
                };
                Ok((Lin::gguf(mat), s_in, s_out))
            };
        let (gu, _, gu_out) = side("gu", gk, &ent.gu_fmt, 2 * mi, h, &self.unrotated[l][0], fg)?;
        let (dn, dn_in, dn_out) = side("dn", dk, &ent.dn_fmt, h, mi, &self.unrotated[l][1], fd)?;
        // Code matrices borrow the backing buffer. Each NVFP4 side owns its
        // repacked blocks, including when both projections use that format.
        let bytes = buf.len() * 8 + if gk.is_none() { gu.bytes() } else { 0 } + if dk.is_none() { dn.bytes() } else { 0 };
        let mut w = ExpertW::new(gu, dn, gu_out, dn_in, dn_out).with_context(|| format!("layer {l}, expert {e}"))?;
        w.bytes = bytes;
        if !buf.is_empty() {
            w.backing = Some(buf);
        }
        if let Some(input) = staging {
            self.save_buffers(std::iter::once(input));
        }
        Ok(w)
    }
}

// ----------------------------------------------------------------------------- n-gram table

#[derive(Deserialize)]
struct PleBucketMeta {
    bucket: usize,
    fmt: String,
    #[serde(default)]
    row_bytes: usize,
    #[serde(default)]
    byte_offset: u64,
}

#[derive(Deserialize)]
struct PleMeta {
    num_rows: usize,
    dim: usize,
    block_rows: usize,
    n_buckets: usize,
    buckets: Vec<PleBucketMeta>,
}

enum PleFmt {
    Codes(GgmlType),
    /// bf16 values (the reference's `fp16` here).
    Bf16,
    Mean,
    Zero,
}

struct PleBucket {
    fmt: PleFmt,
    row_bytes: usize,
    offset: u64,
    fold: Option<Arc<Fold>>,
    mean: Vec<f32>,
}

/// The n-gram embedding table of a pack (`ple_ngram.bin`, `ple_ngram_index.bin`), read a row
/// at a time with positional reads.
pub struct PleTable {
    bin: std::fs::File,
    idx: std::fs::File,
    num_rows: usize,
    dim: usize,
    block_rows: usize,
    n_buckets: usize,
    buckets: Vec<PleBucket>,
    tables: HashMap<GgmlType, Vec<f32>>,
    /// The index's per-block counts (`[blocks, buckets]`: the rows of each bucket before the
    /// block), in memory (3.3 MB for the published table); the per-row bucket bytes stay in the
    /// file.
    prefix: Vec<u32>,
    reads: std::sync::atomic::AtomicU64,
}

impl PleTable {
    fn open(dir: &Path, tables: &HashMap<GgmlType, Vec<f32>>, metadata_hashes: &mut Vec<u64>) -> Result<Self> {
        let bytes = crate::fsx::read(&dir.join("ple_ngram_meta.json"))?;
        metadata_hashes.push(crate::snapshot::hash_fast(&bytes));
        let meta: PleMeta = serde_json::from_slice(&bytes)?;
        let st = SafeTensors::open(&dir.join("ple_ngram_meta.safetensors"), true)?;
        metadata_hashes.push(st.snapshot_hash()?);
        if meta.buckets.len() != meta.n_buckets || meta.n_buckets > 256 || meta.block_rows == 0 {
            bail!("ple_ngram_meta.json: {} buckets of {}", meta.buckets.len(), meta.n_buckets);
        }
        let mut buckets = Vec::with_capacity(meta.n_buckets);
        for (i, b) in meta.buckets.iter().enumerate() {
            if b.bucket != i {
                bail!("ple_ngram_meta.json: bucket {} at {i}", b.bucket);
            }
            let fmt = match b.fmt.as_str() {
                "fp16" => PleFmt::Bf16,
                "mean" => PleFmt::Mean,
                "zero" => PleFmt::Zero,
                f => PleFmt::Codes(kind_of(f).with_context(|| format!("n-gram bucket {i}: format {f} is not supported"))?),
            };
            let fold = match st.info(&format!("b{i}.s_in")) {
                Some(_) => Some(fold(signs_i8(st.bytes(&format!("b{i}.s_in"))?))),
                None => None,
            };
            let mean = match st.info(&format!("b{i}.mean")) {
                Some(info) => match info.dtype.as_str() {
                    "BF16" => st
                        .bytes(&format!("b{i}.mean"))?
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .map(|c| crate::kernels::bf16_to_f32(u16::from_le_bytes(*c)))
                        .collect(),
                    "F32" => st
                        .bytes(&format!("b{i}.mean"))?
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|c| f32::from_le_bytes(*c))
                        .collect(),
                    "F16" => f16s(st.bytes(&format!("b{i}.mean"))?),
                    d => bail!("n-gram bucket {i}: mean of dtype {d}"),
                },
                None => Vec::new(),
            };
            match &fmt {
                PleFmt::Codes(k) => {
                    if b.row_bytes != k.row_bytes(meta.dim) + 2 || fold.as_ref().is_none_or(|f| f.signs.len() != meta.dim) {
                        bail!("n-gram bucket {i}: rows of {} bytes for {k}", b.row_bytes);
                    }
                }
                PleFmt::Bf16 if b.row_bytes != 2 * meta.dim => bail!("n-gram bucket {i}: rows of {} bytes", b.row_bytes),
                PleFmt::Mean if mean.len() != meta.dim => bail!("n-gram bucket {i}: no mean"),
                _ => {}
            }
            buckets.push(PleBucket {
                fmt,
                row_bytes: b.row_bytes,
                offset: b.byte_offset,
                fold,
                mean,
            });
        }
        let idx = std::fs::File::open(dir.join("ple_ngram_index.bin"))?;
        let n_blk = meta.num_rows.div_ceil(meta.block_rows);
        let want = (meta.num_rows + 4 * n_blk * meta.n_buckets) as u64;
        if idx.metadata()?.len() < want {
            bail!("ple_ngram_index.bin: {} bytes, {want} expected", idx.metadata()?.len());
        }
        let mut pb = vec![0u8; 4 * n_blk * meta.n_buckets];
        pread(&idx, &mut pb, meta.num_rows as u64)?;
        let prefix = pb.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect();
        Ok(PleTable {
            bin: std::fs::File::open(dir.join("ple_ngram.bin"))?,
            idx,
            num_rows: meta.num_rows,
            dim: meta.dim,
            block_rows: meta.block_rows,
            n_buckets: meta.n_buckets,
            buckets,
            tables: tables.clone(),
            prefix,
            reads: Default::default(),
        })
    }

    /// Rows of the table.
    pub fn rows(&self) -> usize {
        self.num_rows
    }

    /// Values per row.
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Row reads from storage since load.
    pub fn reads(&self) -> u64 {
        self.reads.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Reuse repeated n-grams within one prompt or group of requests. A
    /// direct-mapped slot names the output row of a real read, never a
    /// copy. Collisions can only cause an extra read. No cache survives
    /// the pass or holds decoded embeddings beyond the output itself.
    pub(crate) fn gather(&self, rows: &[usize], out: &mut [f32]) {
        let d = self.dim;
        assert_eq!(out.len(), rows.len() * d);
        let mask = rows.len().next_power_of_two() - 1;
        let mut first = vec![usize::MAX; mask + 1];
        let mut source = Vec::with_capacity(rows.len());
        for (i, &r) in rows.iter().enumerate() {
            let slot = &mut first[r & mask];
            if *slot == usize::MAX || rows[*slot] != r {
                *slot = i;
            }
            source.push(*slot);
        }
        crate::kernels::for_chunks(out, d, true, |i, dst| {
            if source[i] == i {
                let r = rows[i];
                if let Err(e) = self.row(r, dst) {
                    panic!("n-gram table row {r}: {e:#}");
                }
            }
        });
        for (i, &j) in source.iter().enumerate() {
            if i != j {
                out.copy_within(j * d..(j + 1) * d, i * d);
            }
        }
    }

    /// Row `r` into `out` (`dim` values).
    pub fn row(&self, r: usize, out: &mut [f32]) -> Result<()> {
        if r >= self.num_rows || out.len() != self.dim {
            bail!("n-gram row {r} of {} ({} values)", self.num_rows, out.len());
        }
        let bi = r / self.block_rows;
        let start = bi * self.block_rows;
        // The bucket of `r` and how many rows of that bucket come before it in its block.
        let mut blk = [0u8; 4096];
        let blk = match blk.get_mut(..r - start + 1) {
            Some(b) => b,
            None => &mut vec![0u8; r - start + 1][..],
        };
        pread(&self.idx, blk, start as u64)?;
        let kb = blk[r - start] as usize;
        if kb >= self.n_buckets {
            bail!("n-gram row {r}: bucket {kb}");
        }
        let prev = blk[..r - start].iter().filter(|&&b| b as usize == kb).count();
        let loc = self.prefix[bi * self.n_buckets + kb] as usize + prev;
        let b = &self.buckets[kb];
        match &b.fmt {
            PleFmt::Zero => out.fill(0.0),
            PleFmt::Mean => out.copy_from_slice(&b.mean),
            PleFmt::Bf16 => {
                let mut raw = vec![0u8; b.row_bytes];
                pread(&self.bin, &mut raw, b.offset + (loc * b.row_bytes) as u64)?;
                for (o, c) in out.iter_mut().zip(raw.as_chunks::<2>().0) {
                    *o = crate::kernels::bf16_to_f32(u16::from_le_bytes(*c));
                }
            }
            PleFmt::Codes(k) => {
                let mut raw = vec![0u8; b.row_bytes];
                pread(&self.bin, &mut raw, b.offset + (loc * b.row_bytes) as u64)?;
                let (codes, sc) = raw.split_at(b.row_bytes - 2);
                let scale = f16_to_f32(u16::from_le_bytes([sc[0], sc[1]]));
                let table = self.tables.get(k).with_context(|| format!("no table for {k}"))?;
                decode_row(*k, codes, scale, table, out);
                if let Some(f) = &b.fold {
                    f.unfold(out);
                }
            }
        }
        self.reads.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Ok(())
    }
}

#[cfg(test)]
#[path = "lamq_tests.rs"]
mod tests;
