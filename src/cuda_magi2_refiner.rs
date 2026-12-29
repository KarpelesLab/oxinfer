//! MAGI-2-preview's refiner on CUDA ([`Session`], `crate::magi2::refiner`): a whole forward on
//! the card. The weights stay resident as bf16 (13.5 GB for the release's 6.7B), the residual
//! rows in an f32 device buffer from the embedders to the output heads; only the pass's inputs
//! (the latent and text rows, the rotary tables, the window's tiles) go up and the velocities
//! come down.
//!
//! The rows are reordered for the block window: the video tokens block by block (the reference's
//! `_build_block_order`: blocks of `8 x 4 x 4` latent positions in block raster order, raster
//! order inside each), then the audio rows, then the text rows. A video block's queries then read
//! a few contiguous key ranges (per time and height offset of its neighbourhood, the 5 width
//! neighbours are one run; runs that touch merge) plus the non-video rows; a non-video row reads
//! every row. The attention is a flash kernel over those ranges (`rf_attn_half` in
//! `cuda_magi2_refiner.cu`: `flash_body` of `minimax_h3/cuda.cu`, its tensor-core steps unchanged,
//! with the key loop walking a tile's ranges and the grouped-query key head): f16 operands, the
//! scores and the softmax in f32, no score matrix (`OXINFER_MAGI2_REFINER_SPLIT=1`: queries, keys
//! and values as pairs of halves, about float32). Its output, times the head's gate, is f16
//! rows the output projection reads as they are.
//!
//! The projections are the fast prefill GEMM (`gemmh*_K`: f16 rows after a power of two per row
//! against the bf16 weights' values as f16, f32 sums) over chunks of rows (per modality in the
//! multi-modality layers); RMS norms, the q / k norms and the rotary embedding, the clamped
//! SwiGLU and the residual additions are kernels of `cuda_magi2_refiner.cu`; the embedders and
//! the output heads an f32 tiled product (their 48 / 64-wide sides). The MLP's 10920 values a row
//! are padded to 10944 (zero columns in the down projection's device copy) for the GEMM's
//! 32-wide steps.
//!
//! Declined (the caller runs the CPU path, after one line saying why): weights other than bf16,
//! heads other than 128 wide or more than 64 of them, rows wider than 4096, a sequence that is
//! not the video grid followed by its other rows, not enough device memory, a pass whose rows
//! are not finite.

use super::{CudaBackend, GemmH, GgKernels, Wg};
use crate::magi2::config::RefinerConfig;
use crate::magi2::dit::Packed;
use crate::magi2::nn::{self, Coord, Rope};
use crate::safetensors::ModelFiles;
use std::ffi::{CString, c_int, c_void};
use std::time::Instant;

macro_rules! args {
    ($($v:expr),* $(,)?) => { [$( &$v as *const _ as *mut c_void ),*] };
}

type F = *mut c_void;

/// `CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES`.
const MAX_DYNAMIC_SHARED: c_int = 8;

/// Rows per chunk of the projections and the MLP.
const CHUNK: usize = 1 << 15;

/// The shared memory of a flash block of `fq` queries over heads of `hd` (`flash_smem` of
/// `cuda_flux.rs`); `planes`: 2 with the operands' second halves.
fn flash_smem(hd: usize, fq: usize, planes: usize) -> u32 {
    let (q, b, p) = (fq * (hd / 2 + 4), (64 * (hd / 2 + 4)).max(hd * 36), fq * 36);
    ((planes * (q + b + p) + 8 * fq) * 4) as u32
}

/// `RfHp` of `cuda_magi2_refiner.cu`.
#[repr(C)]
#[derive(Clone, Copy)]
struct RfHp {
    hq: u32,
    hkv: u32,
    n: u32,
    half: u32,
    r0: u32,
    eps: f32,
}

/// `RfAtt` of `cuda_magi2_refiner.cu`.
#[repr(C)]
#[derive(Clone, Copy)]
struct RfAtt {
    qh: u64,
    ql: u64,
    kh: u64,
    kl: u64,
    vh: u64,
    vl: u64,
    vs: u64,
    gate: u64,
    out: u64,
    tiles: u64,
    ranges: u64,
    n: u32,
    nk: u32,
    hq: u32,
    rep: u32,
    scale: f32,
    pad: u32,
}

struct Funcs {
    rms_half: F,
    rms: F,
    heads: F,
    vs_fin: F,
    v_planes: F,
    swiglu: F,
    add: F,
    sgemm: F,
    /// (kernel, queries per block, planes).
    attn: (F, usize, usize),
    /// `m2hg_store`, `m2hg_add`, `m2hg_swiglu` (`cuda_magi2_gemm.cu`; null: the device does not
    /// give them their shared memory).
    hg: [F; 3],
    /// `rf_fa` (f16 operands; null as above, or with `OXINFER_MAGI2_REFINER_FA=0`) and
    /// `rf_fa2h` (two query heads of a key head a block; null also with
    /// `OXINFER_MAGI2_REFINER_FA=1`).
    fa: F,
    fa2h: F,
}

/// `RF_FA_SMEM` / `RF_FA2H_SMEM`: the shared memory of a block of `rf_fa` / `rf_fa2h`.
const FA_SMEM: u32 = 128 * 256 + 2 * 64 * 256 + 2 * 128 * 64 * 2;
const FA2H_SMEM: u32 = 256 * 256 + 2 * 32 * 256 + 2 * 128 * 32 * 2;

/// `M2Hg` of `cuda_magi2_gemm.cu`.
#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct M2Hg {
    pub(super) xh: u64,
    pub(super) w: u64,
    pub(super) y: u64,
    pub(super) rs: u64,
    pub(super) rows: u32,
    pub(super) n_out: u32,
    pub(super) n_in: u32,
    pub(super) lda: u32,
    pub(super) ldy: u32,
    pub(super) f: f32,
}

/// `M2HG_SMEM`: the shared memory of a block of `m2hg_*`.
pub(super) const HG_SMEM: u32 = 3 * (128 + 256) * 64;

/// The grid of an `m2hg_*` GEMM (1D, in groups of row tiles).
pub(super) fn hg_grid(n_out: u32, rows: u32) -> (u32, u32, u32) {
    (n_out.div_ceil(256) * rows.div_ceil(128), 1, 1)
}

/// What an `m2hg_*` GEMM does with its sums.
#[derive(Clone, Copy)]
enum Epi {
    /// `y[r][c] = acc`.
    Store = 0,
    /// `y[r][c] += acc rs[r]`.
    Add = 1,
    /// The clamped SwiGLU of interleaved pairs, f16 times 2^8.
    Swiglu = 2,
}

/// A bf16 matrix on the device as the GEMMs take it.
#[derive(Clone, Copy)]
struct L {
    w: Wg,
    n_out: u32,
    n_in: u32,
}

/// One layer's weights: per modality set (1, or 3 in the multi-modality layers).
struct Layer {
    qkv: Vec<L>,
    gate: Vec<L>,
    proj: Vec<L>,
    up: Vec<L>,
    down: Vec<L>,
    /// Float offsets into the constants: per modality set.
    attn_norm: Vec<usize>,
    q_norm: Vec<usize>,
    k_norm: Vec<usize>,
    mlp_norm: Vec<usize>,
}

/// The embedders and output heads (f32 on the device; offsets into the constants).
struct Adapt {
    /// (weight, bias, n_in) per modality: video, audio, text.
    embed: [(usize, usize, usize); 3],
    /// (final norm, weight, n_out) for video and audio.
    head: [(usize, usize, usize); 2],
}

#[derive(Clone, Copy)]
enum B {
    H,
    Xh,
    Rs,
    T,
    Gl,
    U,
    Gh,
    GRs,
    P,
    Q,
    K,
    Ql,
    Kl,
    Vf,
    Vp,
    Vpl,
    Vmax,
    Vs,
    Gate,
    Att,
    Sin,
    Cos,
    Tiles,
    Ranges,
    In,
    Out,
    Fix,
    Flag,
    N,
}

/// The refiner's whole forward on the card (see the module docs).
pub(crate) struct Session {
    be: &'static CudaBackend,
    f: Funcs,
    gemm_k: GgKernels,
    /// Whether the projections run on `m2hg_*` (`OXINFER_MAGI2_REFINER_HGEMM=0`: the backend's
    /// `gemmh*_K`).
    hg: bool,
    /// Every weight's device memory, freed on drop.
    allocs: Vec<u64>,
    weight_bytes: usize,
    consts: u64,
    layers: Vec<Layer>,
    adapt: Adapt,
    hidden: usize,
    hq: usize,
    hkv: usize,
    hd: usize,
    ffn: usize,
    ffn_pad: usize,
    block: [usize; 3],
    radius: [usize; 3],
    window: bool,
    bands: Vec<f32>,
    bufs: [(u64, usize); B::N as usize],
}

// SAFETY: the raw pointers are driver handles; every use binds the context, and the session is
// used behind its owner's lock.
unsafe impl Send for Session {}

impl Drop for Session {
    fn drop(&mut self) {
        if !self.be.bind() {
            return;
        }
        unsafe { self.be.cu.cuCtxSynchronize() };
        for b in &self.bufs {
            if b.0 != 0 {
                unsafe { self.be.cu.cuMemFree_v2(b.0) };
            }
        }
        for &a in &self.allocs {
            unsafe { self.be.cu.cuMemFree_v2(a) };
        }
    }
}

/// Whether `MAGI2_TRACE` asks for the timings of each pass.
fn trace() -> bool {
    nn::trace()
}

/// The kernels (`minimax_h3/cuda.cu`'s helpers and flash steps, `cuda_magi2_refiner.cu`).
fn funcs(be: &CudaBackend, split: bool) -> Result<Funcs, String> {
    let src = format!(
        "{}\n{}\n{}",
        include_str!("minimax_h3/cuda.cu"),
        include_str!("cuda_magi2_refiner.cu"),
        include_str!("cuda_magi2_gemm.cu")
    );
    let module = be
        .cached_module(&src, "magi2rf-{sm}", "magi2_refiner.cu")
        .map_err(|e| format!("its kernels did not compile: {e}"))?;
    let get = |name: &str| -> Result<F, String> {
        let c = CString::new(name).map_err(|e| e.to_string())?;
        let mut f = std::ptr::null_mut();
        if unsafe { be.cu.cuModuleGetFunction(&mut f, module, c.as_ptr()) } == 0 {
            Ok(f)
        } else {
            Err(format!("no kernel {name}"))
        }
    };
    let (name, fq, planes) = if split {
        ("rf_attn_split", 64, 2)
    } else {
        ("rf_attn_half", 128, 1)
    };
    let fa = get(name)?;
    if unsafe {
        be.cu
            .cuFuncSetAttribute(fa, MAX_DYNAMIC_SHARED, flash_smem(128, fq, planes) as c_int)
    } != 0
    {
        return Err("the device does not give the attention its shared memory".into());
    }
    Ok(Funcs {
        rms_half: get("rf_rms_half")?,
        rms: get("rf_rms")?,
        heads: get("rf_heads")?,
        vs_fin: get("rf_vs_fin")?,
        v_planes: get("v_planes")?,
        swiglu: get("rf_swiglu")?,
        add: get("rf_add")?,
        sgemm: get("rf_sgemm")?,
        attn: (fa, fq, planes),
        fa: (!split && std::env::var("OXINFER_MAGI2_REFINER_FA").map_or(true, |v| v != "0"))
            .then(|| get("rf_fa").ok())
            .flatten()
            .filter(|&f| unsafe { be.cu.cuFuncSetAttribute(f, MAX_DYNAMIC_SHARED, FA_SMEM as c_int) } == 0)
            .unwrap_or(std::ptr::null_mut()),
        fa2h: (!split && std::env::var("OXINFER_MAGI2_REFINER_FA").map_or(true, |v| v != "0" && v != "1"))
            .then(|| get("rf_fa2h").ok())
            .flatten()
            .filter(|&f| unsafe { be.cu.cuFuncSetAttribute(f, MAX_DYNAMIC_SHARED, FA2H_SMEM as c_int) } == 0)
            .unwrap_or(std::ptr::null_mut()),
        hg: ["m2hg_store", "m2hg_add", "m2hg_swiglu"].map(|n| {
            get(n)
                .ok()
                .filter(|&f| unsafe { be.cu.cuFuncSetAttribute(f, MAX_DYNAMIC_SHARED, HG_SMEM as c_int) } == 0)
                .unwrap_or(std::ptr::null_mut())
        }),
    })
}

/// Tensor `name` as bf16 bits (rounded to nearest even from other float dtypes).
fn bf16_of<'a>(files: &'a ModelFiles, name: &str) -> Result<std::borrow::Cow<'a, [u16]>, String> {
    let info = files.info(name).ok_or_else(|| format!("missing tensor {name}"))?;
    if info.dtype == "BF16" {
        return files.bf16(name).map(std::borrow::Cow::Borrowed).map_err(|e| format!("{e:#}"));
    }
    let v = files.f32(name).map_err(|e| format!("{e:#}"))?;
    Ok(std::borrow::Cow::Owned(
        v.iter().map(|&x| half::bf16::from_f32(x).to_bits()).collect(),
    ))
}

fn f32_of(files: &ModelFiles, name: &str, n: usize) -> Result<Vec<f32>, String> {
    let v = files.f32(name).map_err(|e| format!("{e:#}"))?;
    if v.len() != n {
        return Err(format!("tensor {name}: {} values, expected {n}", v.len()));
    }
    Ok(v)
}

/// The constants (f32, each padded to 64 floats).
#[derive(Default)]
struct Consts(Vec<f32>);

impl Consts {
    fn put(&mut self, v: &[f32]) -> usize {
        let o = self.0.len();
        self.0.extend_from_slice(v);
        self.0.resize(self.0.len().next_multiple_of(64), 0.0);
        o
    }
}

/// A sequence's layout on the device.
struct Layout {
    /// `perm[i]`: the token at device row `i`.
    perm: Vec<usize>,
    nv: usize,
    na: usize,
    nt: usize,
    /// (q0, q1, r0, r1) per query tile; key ranges as pairs.
    tiles: Vec<[u32; 4]>,
    ranges: Vec<u32>,
}

/// The device order and the window's tiles of a sequence: `grid` video tokens first (raster
/// order), then the others (audio, then text and time rows); `fq` queries a tile at most.
fn layout(p: &Packed, grid: [usize; 3], block: [usize; 3], radius: [usize; 3], window: bool, fq: usize) -> Result<Layout, &'static str> {
    let n = p.len();
    let nv: usize = grid.iter().product();
    if nv == 0 || nv > n || p.modality[..nv].iter().any(|&m| m != nn::VIDEO) || p.modality[nv..].contains(&nn::VIDEO) {
        return Err("a sequence that is not the video grid followed by its other rows");
    }
    if block.contains(&0) {
        return Err("an empty block");
    }
    let [gt, gh, gw] = grid;
    // The window off: one block of the whole grid.
    let block = if window { block } else { grid };
    let nb = [0, 1, 2].map(|d| grid[d].div_ceil(block[d]));
    let size = |d: usize, b: usize| block[d].min(grid[d] - b * block[d]);
    let mut perm = Vec::with_capacity(n);
    // Each block's first device row.
    let mut start = Vec::with_capacity(nb[0] * nb[1] * nb[2] + 1);
    for bt in 0..nb[0] {
        for bh in 0..nb[1] {
            for bw in 0..nb[2] {
                start.push(perm.len());
                for t in bt * block[0]..bt * block[0] + size(0, bt) {
                    for h in bh * block[1]..bh * block[1] + size(1, bh) {
                        for w in bw * block[2]..bw * block[2] + size(2, bw) {
                            perm.push((t * gh + h) * gw + w);
                        }
                    }
                }
            }
        }
    }
    start.push(perm.len());
    debug_assert_eq!(perm.len(), gt * gh * gw);
    let audio: Vec<usize> = (nv..n).filter(|&i| p.modality[i] == nn::AUDIO).collect();
    let na = audio.len();
    perm.extend(audio);
    perm.extend((nv..n).filter(|&i| p.modality[i] != nn::AUDIO));
    let nt = n - nv - na;
    let mut tiles = Vec::new();
    let mut ranges: Vec<u32> = Vec::new();
    // The non-video rows first (they read every row: the longest tiles start first).
    if n > nv {
        let r0 = ranges.len() / 2;
        ranges.extend([0, n as u32]);
        for q in (nv..n).step_by(fq) {
            tiles.push([q as u32, (q + fq).min(n) as u32, r0 as u32, r0 as u32 + 1]);
        }
    }
    let rng = |c: usize, d: usize| c.saturating_sub(radius[d])..(c + radius[d] + 1).min(nb[d]);
    let bi = |t: usize, h: usize, w: usize| (t * nb[1] + h) * nb[2] + w;
    for bt in 0..nb[0] {
        for bh in 0..nb[1] {
            for bw in 0..nb[2] {
                let r0 = ranges.len() / 2;
                let mut push = |a: usize, b: usize| {
                    let k = ranges.len();
                    if k >= 2 && k / 2 > r0 && ranges[k - 1] as usize == a {
                        ranges[k - 1] = b as u32;
                    } else {
                        ranges.extend([a as u32, b as u32]);
                    }
                };
                if window {
                    let ws = rng(bw, 2);
                    for kt in rng(bt, 0) {
                        for kh in rng(bh, 1) {
                            push(start[bi(kt, kh, ws.start)], start[bi(kt, kh, ws.end - 1) + 1]);
                        }
                    }
                } else {
                    push(0, nv);
                }
                if n > nv {
                    push(nv, n);
                }
                let r1 = ranges.len() / 2;
                let (a, b) = (start[bi(bt, bh, bw)], start[bi(bt, bh, bw) + 1]);
                for q in (a..b).step_by(fq) {
                    tiles.push([q as u32, (q + fq).min(b) as u32, r0 as u32, r1 as u32]);
                }
            }
        }
    }
    Ok(Layout {
        perm,
        nv,
        na,
        nt,
        tiles,
        ranges,
    })
}

impl Session {
    /// The session for the refiner in `files` (its weights sent up now). `bands`: the rotary
    /// bands.
    pub(crate) fn new(be: &'static CudaBackend, files: &ModelFiles, cfg: &RefinerConfig, bands: &[f32]) -> Result<Self, String> {
        let split = std::env::var("OXINFER_MAGI2_REFINER_SPLIT").is_ok_and(|v| v != "0");
        Self::new_with(be, files, cfg, bands, split)
    }

    /// [`Self::new`] with the attention's operands as pairs of halves (`split`) or f16.
    pub(crate) fn new_with(
        be: &'static CudaBackend,
        files: &ModelFiles,
        cfg: &RefinerConfig,
        bands: &[f32],
        split: bool,
    ) -> Result<Self, String> {
        if !be.bind() {
            return Err("the device context".into());
        }
        let (hidden, hd, hkv) = (cfg.hidden, cfg.head_dim, cfg.kv_heads);
        let hq = cfg.heads();
        if hd != 128 || hq > 64 || hkv == 0 || !hq.is_multiple_of(hkv) || hidden > 4096 || !hidden.is_multiple_of(64) || !cfg.gating {
            return Err(format!(
                "heads of {hd} ({hq} over {hkv}), rows of {hidden}{}",
                if cfg.gating { "" } else { ", no gate" }
            ));
        }
        if bands.len() * 6 > hd || !(bands.len() * 3).is_multiple_of(4) {
            return Err(format!("{} rotary bands", bands.len()));
        }
        let f = funcs(be, split)?;
        let gemm_k = be.gg_kernels(crate::ggml::GgmlType::BF16).ok_or("no bf16 GEMM")?;
        let ffn = cfg.ffn;
        let ffn_pad = ffn.next_multiple_of(32);
        let mut s = Self {
            be,
            f,
            gemm_k,
            hg: false,
            allocs: Vec::new(),
            weight_bytes: 0,
            consts: 0,
            layers: Vec::new(),
            adapt: Adapt {
                embed: [(0, 0, 0); 3],
                head: [(0, 0, 0); 2],
            },
            hidden,
            hq,
            hkv,
            hd,
            ffn,
            ffn_pad,
            block: cfg.block,
            radius: cfg.radius,
            window: cfg.window,
            bands: bands.to_vec(),
            bufs: [(0, 0); B::N as usize],
        };
        s.hg = s.f.hg.iter().all(|f| !f.is_null()) && std::env::var("OXINFER_MAGI2_REFINER_HGEMM").map_or(true, |v| v != "0");
        let t0 = Instant::now();
        let mut c = Consts::default();
        // The embedders and heads.
        let ins = [("video", cfg.video_in), ("audio", cfg.audio_in), ("text", cfg.text_in)];
        for (i, (m, nin)) in ins.iter().enumerate() {
            let p = format!("pre_adapter.{m}_embedder");
            let w = c.put(&f32_of(files, &format!("{p}.weight"), hidden * nin)?);
            let b = c.put(&f32_of(files, &format!("{p}.bias"), hidden)?);
            s.adapt.embed[i] = (w, b, *nin);
        }
        for (i, (m, nout)) in ins[..2].iter().enumerate() {
            let nw = format!("post_adapter.final_norm_{m}.weight");
            let norm = if files.has(&nw) {
                c.put(&f32_of(files, &nw, hidden)?)
            } else {
                c.put(&vec![0.0; hidden])
            };
            let w = c.put(&f32_of(files, &format!("post_adapter.final_linear_{m}.weight"), nout * hidden)?);
            s.adapt.head[i] = (norm, w, *nout);
        }
        let qkv_out = (hq + 2 * hkv) * hd;
        for l in 0..cfg.layers {
            let p = format!("block.layers.{l}");
            let nm = cfg.modalities(l);
            let a = format!("{p}.attention");
            let sets = |c: &mut Consts, name: &str, n: usize| -> Result<Vec<usize>, String> {
                let v = f32_of(files, name, nm * n)?;
                Ok(v.chunks(n).map(|x| c.put(x)).collect())
            };
            let layer = Layer {
                attn_norm: sets(&mut c, &format!("{a}.pre_norm.weight"), hidden)?,
                q_norm: sets(&mut c, &format!("{a}.q_norm.weight"), hd)?,
                k_norm: sets(&mut c, &format!("{a}.k_norm.weight"), hd)?,
                mlp_norm: sets(&mut c, &format!("{p}.mlp.pre_norm.weight"), hidden)?,
                qkv: s.mats(files, &format!("{a}.linear_qkv.weight"), nm, qkv_out, hidden, qkv_out, hidden)?,
                gate: s.mats(files, &format!("{a}.linear_g.weight"), nm, hq, hidden, 64, hidden)?,
                proj: s.mats(files, &format!("{a}.linear_proj.weight"), nm, hidden, hq * hd, hidden, hq * hd)?,
                up: s.mats(files, &format!("{p}.mlp.up_gate_proj.weight"), nm, 2 * ffn, hidden, 2 * ffn, hidden)?,
                down: s.mats(files, &format!("{p}.mlp.down_proj.weight"), nm, hidden, ffn, hidden, ffn_pad)?,
            };
            s.layers.push(layer);
        }
        let cst = s.alloc(c.0.len() * 4)?;
        if !be.htod(cst, &c.0) {
            return Err("an upload failed".into());
        }
        s.consts = cst;
        if trace() {
            eprintln!(
                "[magi2 refiner cuda: {} layers, {:.2} GB of weights sent up in {:.1}s]",
                s.layers.len(),
                s.weight_bytes as f64 / 1e9,
                t0.elapsed().as_secs_f64()
            );
        }
        Ok(s)
    }

    fn alloc(&mut self, bytes: usize) -> Result<u64, String> {
        let mut d = 0u64;
        if unsafe { self.be.cu.cuMemAlloc_v2(&mut d, bytes.max(256)) } != 0 {
            return Err(format!("no device memory for {:.2} GB more weights", bytes as f64 / 1e9));
        }
        self.allocs.push(d);
        self.weight_bytes += bytes;
        Ok(d)
    }

    /// The `nm` modality sets of `[n_out, n_in]` stored in `name`, as device rows of `pin` values
    /// (zeros past `n_in`), `pout` rows (zeros past `n_out`).
    #[allow(clippy::too_many_arguments)]
    fn mats(
        &mut self,
        files: &ModelFiles,
        name: &str,
        nm: usize,
        n_out: usize,
        n_in: usize,
        pout: usize,
        pin: usize,
    ) -> Result<Vec<L>, String> {
        let v = bf16_of(files, name)?;
        if v.len() != nm * n_out * n_in {
            return Err(format!("tensor {name}: {} values, expected {nm} x [{n_out}, {n_in}]", v.len()));
        }
        let mut out = Vec::with_capacity(nm);
        for m in 0..nm {
            let src = &v[m * n_out * n_in..(m + 1) * n_out * n_in];
            let d = self.alloc(pout * pin * 2)?;
            let ok = if pout == n_out && pin == n_in {
                self.be.htod(d, src)
            } else {
                let mut p = vec![0u16; pout * pin];
                for r in 0..n_out {
                    p[r * pin..r * pin + n_in].copy_from_slice(&src[r * n_in..(r + 1) * n_in]);
                }
                self.be.htod(d, &p)
            };
            if !ok {
                return Err("an upload failed".into());
            }
            out.push(L {
                w: Wg {
                    q: d,
                    rb: 2 * pin as u64,
                    f: 1.0,
                    sr: 1,
                    sc: 1,
                    ncb: 1,
                    ..Wg::default()
                },
                n_out: pout as u32,
                n_in: pin as u32,
            });
        }
        Ok(out)
    }

    /// The weights' device memory.
    pub(crate) fn weight_bytes(&self) -> usize {
        self.weight_bytes
    }

    fn at(&self, b: B) -> u64 {
        self.bufs[b as usize].0
    }

    /// Makes buffer `b` at least `bytes` long (its contents are not kept).
    fn ensure(&mut self, b: B, bytes: usize) -> bool {
        let cu = &self.be.cu;
        let e = &mut self.bufs[b as usize];
        if e.0 != 0 && e.1 >= bytes {
            return true;
        }
        if e.0 != 0 {
            unsafe { cu.cuMemFree_v2(e.0) };
            *e = (0, 0);
        }
        let cap = bytes.max(256).next_multiple_of(1 << 16);
        if unsafe { cu.cuMemAlloc_v2(&mut e.0, cap) } != 0 {
            e.0 = 0;
            return false;
        }
        e.1 = cap;
        true
    }

    /// The activation buffers' device memory.
    pub(crate) fn buffer_bytes(&self) -> usize {
        self.bufs.iter().map(|b| b.1).sum()
    }

    /// Frees the activation buffers (the next pass makes them again).
    pub(crate) fn release(&mut self) {
        if !self.be.bind() {
            return;
        }
        unsafe { self.be.cu.cuCtxSynchronize() };
        for b in self.bufs.iter_mut() {
            if b.0 != 0 {
                unsafe { self.be.cu.cuMemFree_v2(b.0) };
                *b = (0, 0);
            }
        }
    }

    fn cf(&self, off: usize) -> u64 {
        self.consts + 4 * off as u64
    }

    fn launch(&self, f: F, grid: (u32, u32), threads: u32, a: &mut [*mut c_void]) -> bool {
        self.be.launch(f, (grid.0.max(1), grid.1.max(1)), threads, a)
    }

    /// `y[rows][n_out] = xh[rows][n_in] W^T` (f16 rows, the input's row scale not applied).
    fn gemm(&self, l: &L, xh: u64, rows: usize, y: u64) -> bool {
        if self.hg {
            return self.hgemm(Epi::Store, l, xh, rows, y, l.n_out as usize, 0, 1.0);
        }
        let be = self.be;
        let rows = rows as u32;
        let p = GemmH {
            xh,
            y,
            n_in: l.n_in,
            n_out: l.n_out,
            rows,
            xs: l.n_in,
            ys: l.n_out,
            mode: 0,
        };
        let (k, w) = (&self.gemm_k, l.w);
        let fix = self.at(B::Fix);
        if let Some((f, g, threads, bm, bn, shm)) = super::gemmh_stream_k(k, l.n_out, rows, l.n_in, w.rb) {
            be.launch_shm(f, (g, 1, 1), threads, shm, &mut args![w, p, fix])
                && be.launch(k.gemmhk_fix, (g, bm * bn / 1024), 256, &mut args![p, fix, bm, bn])
        } else {
            let (f, bm, bn) = super::gemmh_tile(k, l.n_out, rows);
            be.launch(f, (l.n_out.div_ceil(bn), rows.div_ceil(bm)), 256, &mut args![w, p])
        }
    }

    /// `m2hg_*` over `rows` f16 rows `xh` (rows of `l.n_in`): `epi` into `y` (rows of `ldy`),
    /// the sums times `f` (and `rs[r]`: Add, Swiglu; 0: none).
    #[allow(clippy::too_many_arguments)]
    fn hgemm(&self, epi: Epi, l: &L, xh: u64, rows: usize, y: u64, ldy: usize, rs: u64, f: f32) -> bool {
        if rows == 0 {
            return true;
        }
        let p = M2Hg {
            xh,
            w: l.w.q,
            y,
            rs,
            rows: rows as u32,
            n_out: l.n_out,
            n_in: l.n_in,
            lda: l.n_in,
            ldy: ldy as u32,
            f: f * l.w.f,
        };
        self.be
            .launch_shm(self.f.hg[epi as usize], hg_grid(l.n_out, rows as u32), 256, HG_SMEM, &mut args![p])
    }

    /// `y = x W^T + b` in f32 (`x` rows `ldx` floats apart, `y` rows `ldy` apart).
    #[allow(clippy::too_many_arguments)]
    fn sgemm(&self, x: u64, ldx: usize, w: u64, b: u64, n_out: usize, n_in: usize, rows: usize, y: u64, ldy: usize) -> bool {
        let (ldx, n_out_u, n_in, rows_u, ldy) = (ldx as u32, n_out as u32, n_in as u32, rows as u32, ldy as u32);
        self.launch(
            self.f.sgemm,
            (n_out.div_ceil(64) as u32, rows.div_ceil(64) as u32),
            256,
            &mut args![x, ldx, w, b, n_out_u, n_in, rows_u, y, ldy],
        )
    }

    /// One forward: the velocities of every token of `p` (`[tokens, max(video_in, audio_in)]`,
    /// token order, text rows zero), `grid` the video tokens' `(t, h, w)`.
    pub(crate) fn forward(&mut self, p: &Packed, grid: [usize; 3]) -> Result<Vec<f32>, String> {
        if !self.be.bind() {
            return Err("the device context".into());
        }
        let t0 = Instant::now();
        let (fq, planes) = (self.f.attn.1, self.f.attn.2);
        let lay = layout(p, grid, self.block, self.radius, self.window, fq)?;
        let (n, nv, na, nt) = (p.len(), lay.nv, lay.na, lay.nt);
        let (hidden, hq, hkv, hd) = (self.hidden, self.hq, self.hkv, self.hd);
        let ins = self.adapt.embed;
        if !p.rows_ok() {
            return Err("the packed rows' sizes".into());
        }
        if ins.iter().any(|e| e.2 > p.cin) {
            return Err(format!("{} input channels for embedders of {:?}", p.cin, ins.map(|e| e.2)));
        }
        let half = 3 * self.bands.len();
        // The rotary tables in device order (sin, cos), computed in pieces in parallel.
        let coords: Vec<Coord> = lay.perm.iter().map(|&i| p.coords[i]).collect();
        let (sin, cos) = rope_tables(&coords, &self.bands).map_err(|e| format!("{e:#}"))?;
        // The inputs: per modality its rows' first n_in values, one after another.
        let seg = [(0, nv), (nv, na), (nv + na, nt)];
        let mut inp: Vec<f32> = Vec::new();
        let mut in_off = [0usize; 3];
        for (m, &(s0, len)) in seg.iter().enumerate() {
            in_off[m] = inp.len();
            let nin = ins[m].2;
            for &tok in &lay.perm[s0..s0 + len] {
                p.row_into(tok, nin, &mut inp);
            }
        }
        let tiles: Vec<u32> = lay.tiles.iter().flatten().copied().collect();
        let ch = CHUNK.min(n);
        let qkv_w = (hq + 2 * hkv) * hd;
        let inner = hq * hd;
        let nkp = n.next_multiple_of(64);
        let cout = self.adapt.head.iter().map(|h| h.2).max().unwrap_or(0);
        let lo = planes == 2;
        let ok = self.ensure(B::H, n * hidden * 4)
            && self.ensure(B::Xh, ch * hidden.max(inner) * 2)
            && self.ensure(B::Rs, ch * 4)
            && self.ensure(B::T, ch * qkv_w.max(hidden) * 4)
            && self.ensure(B::Gl, ch * 64 * 4)
            && (self.hg || self.ensure(B::U, ch * 2 * self.ffn * 4))
            && self.ensure(B::Gh, ch * self.ffn_pad * 2)
            && self.ensure(B::GRs, ch * 4)
            && (self.hg || self.ensure(B::P, ch * hidden * 4))
            && self.ensure(B::Q, n * inner * 2)
            && self.ensure(B::K, n * hkv * hd * 2)
            && (!lo
                || (self.ensure(B::Ql, n * inner * 2) && self.ensure(B::Kl, n * hkv * hd * 2) && self.ensure(B::Vpl, nkp * hkv * hd * 2)))
            && self.ensure(B::Vf, n * hkv * hd * 4)
            && self.ensure(B::Vp, nkp * hkv * hd * 2)
            && self.ensure(B::Vmax, 64 * 4)
            && self.ensure(B::Vs, 64 * 4)
            && self.ensure(B::Gate, n * hq * 4)
            && self.ensure(B::Att, n * inner * 2)
            && self.ensure(B::Sin, sin.len() * 4)
            && self.ensure(B::Cos, cos.len() * 4)
            && self.ensure(B::Tiles, tiles.len() * 4)
            && self.ensure(B::Ranges, lay.ranges.len() * 4)
            && self.ensure(B::In, inp.len() * 4)
            && self.ensure(B::Out, n * cout * 4)
            && self.ensure(B::Fix, super::gemmh_fix_floats() * 4)
            && self.ensure(B::Flag, 256);
        if !ok {
            self.release();
            return Err(format!(
                "no device memory for the rows of {n} tokens ({:.1} GB of weights held)",
                self.weight_bytes as f64 / 1e9
            ));
        }
        let cu = &self.be.cu;
        let up = self.be.htod(self.at(B::Sin), &sin)
            && self.be.htod(self.at(B::Cos), &cos)
            && self.be.htod(self.at(B::Tiles), &tiles)
            && self.be.htod(self.at(B::Ranges), &lay.ranges)
            && self.be.htod(self.at(B::In), &inp)
            && unsafe { cu.cuMemsetD8_v2(self.at(B::Vmax), 0, 256) } == 0
            && unsafe { cu.cuMemsetD8_v2(self.at(B::Flag), 0, 256) } == 0
            // (`m2hg_swiglu` leaves the columns past ffn as they are: zeros.)
            && (!self.hg || unsafe { cu.cuMemsetD8_v2(self.at(B::Gh), 0, ch * self.ffn_pad * 2) } == 0);
        if !up {
            return Err("an upload failed".into());
        }
        let t_up = t0.elapsed();
        let h = self.at(B::H);
        let row = |b: B, r: usize, w: usize| self.at(b) + (r * w) as u64;
        // The embedders.
        let mut ok = true;
        for (m, &(s0, len)) in seg.iter().enumerate() {
            if len > 0 {
                let (w, b, nin) = ins[m];
                ok = ok
                    && self.sgemm(
                        self.at(B::In) + 4 * in_off[m] as u64,
                        nin,
                        self.cf(w),
                        self.cf(b),
                        hidden,
                        nin,
                        len,
                        h + (s0 * hidden * 4) as u64,
                        hidden,
                    );
            }
        }
        if !ok {
            return Err("the embedders failed".into());
        }
        let prof = trace();
        let mut stage = [0f64; 4];
        let mut tl = Instant::now();
        let mut mark = |i: usize, be: &CudaBackend| {
            if prof {
                unsafe { be.cu.cuCtxSynchronize() };
                stage[i] += tl.elapsed().as_secs_f64();
                tl = Instant::now();
            }
        };
        let (eps, flag) = (nn::EPS, self.at(B::Flag));
        let hidden_u = hidden as u32;
        for (li, l) in self.layers.iter().enumerate() {
            // The row runs a modality set covers: one run in the single-set layers.
            let runs: Vec<(usize, usize, usize)> = if l.qkv.len() == 1 {
                vec![(0, 0, n)]
            } else {
                seg.iter()
                    .enumerate()
                    .filter(|s| s.1.1 > 0)
                    .map(|(m, &(s0, len))| (m, s0, len))
                    .collect()
            };
            let chunks = |f: &mut dyn FnMut(usize, usize, usize) -> bool| {
                runs.iter()
                    .all(|&(m, s0, len)| (s0..s0 + len).step_by(ch).all(|r0| f(m, r0, ch.min(s0 + len - r0))))
            };
            // Attention: q / k / v and the gates.
            let hp = |r0: usize| RfHp {
                hq: hq as u32,
                hkv: hkv as u32,
                n: n as u32,
                half: half as u32,
                r0: r0 as u32,
                eps,
            };
            let ok = chunks(&mut |m, r0, rows| {
                let (xh, rs, t, gl) = (self.at(B::Xh), self.at(B::Rs), self.at(B::T), self.at(B::Gl));
                let wn = self.cf(l.attn_norm[m]);
                let (qn, kn) = (self.cf(l.q_norm[m]), self.cf(l.k_norm[m]));
                let (sn, cs, qp, kp, vf, vm, gate) = (
                    self.at(B::Sin),
                    self.at(B::Cos),
                    self.at(B::Q),
                    self.at(B::K),
                    self.at(B::Vf),
                    self.at(B::Vmax),
                    self.at(B::Gate),
                );
                let (ql, kl) = if lo { (self.at(B::Ql), self.at(B::Kl)) } else { (0, 0) };
                let x = h + (r0 * hidden * 4) as u64;
                let hpr = hp(r0);
                self.launch(
                    self.f.rms_half,
                    (rows as u32, 1),
                    256,
                    &mut args![x, hidden_u, wn, eps, xh, rs, flag],
                ) && self.gemm(&l.qkv[m], xh, rows, t)
                    && self.gemm(&l.gate[m], xh, rows, gl)
                    && self.launch(
                        self.f.heads,
                        (rows as u32, 1),
                        256,
                        &mut args![t, rs, gl, hpr, qn, kn, sn, cs, qp, kp, ql, kl, vf, vm, gate],
                    )
            });
            if !ok {
                return Err(format!("layer {li}: the q / k / v projection failed"));
            }
            mark(0, self.be);
            let (vm, vs, hkv_u) = (self.at(B::Vmax), self.at(B::Vs), hkv as u32);
            let (vf, xs, z, hdu, nu, nkpu, vh, vl) = (
                self.at(B::Vf),
                (hkv * hd) as u64,
                0u32,
                hd as u32,
                n as u32,
                nkp as u32,
                self.at(B::Vp),
                if lo { self.at(B::Vpl) } else { 0 },
            );
            let ap = RfAtt {
                qh: self.at(B::Q),
                ql: if lo { self.at(B::Ql) } else { 0 },
                kh: self.at(B::K),
                kl: if lo { self.at(B::Kl) } else { 0 },
                vh,
                vl,
                vs,
                gate: self.at(B::Gate),
                out: self.at(B::Att),
                tiles: self.at(B::Tiles),
                ranges: self.at(B::Ranges),
                n: n as u32,
                nk: nkp as u32,
                hq: hq as u32,
                rep: (hq / hkv) as u32,
                scale: 1.0 / (hd as f32).sqrt(),
                pad: 0,
            };
            let ok = self.launch(self.f.vs_fin, (1, 1), 64, &mut args![vm, hkv_u, vs])
                && self.launch(
                    self.f.v_planes,
                    (nkp.div_ceil(2).div_ceil(256) as u32, (hkv * hd) as u32),
                    256,
                    &mut args![vf, xs, z, hdu, hdu, nu, nkpu, vs, vh, vl],
                )
                && if !self.f.fa2h.is_null() && (hq / hkv).is_multiple_of(2) {
                    let g = (lay.tiles.len() as u32, (hq / 2) as u32, 1);
                    self.be.launch_shm(self.f.fa2h, g, 256, FA2H_SMEM, &mut args![ap])
                } else if self.f.fa.is_null() {
                    self.be.launch_shm(
                        self.f.attn.0,
                        (lay.tiles.len() as u32, hq as u32, 1),
                        4 * fq as u32,
                        flash_smem(hd, fq, planes),
                        &mut args![ap],
                    )
                } else {
                    self.be
                        .launch_shm(self.f.fa, (lay.tiles.len() as u32, hq as u32, 1), 256, FA_SMEM, &mut args![ap])
                };
            if !ok {
                return Err(format!("layer {li}: the attention failed"));
            }
            mark(1, self.be);
            let ok = chunks(&mut |m, r0, rows| {
                let pb = self.at(B::P);
                if self.hg {
                    return self.hgemm(
                        Epi::Add,
                        &l.proj[m],
                        row(B::Att, r0, inner * 2),
                        rows,
                        row(B::H, r0, hidden * 4),
                        hidden,
                        0,
                        1.0,
                    );
                }
                self.gemm(&l.proj[m], row(B::Att, r0, inner * 2), rows, pb)
                    && self.launch(
                        self.f.add,
                        (rows as u32, 1),
                        256,
                        &mut args![row(B::H, r0, hidden * 4), pb, 0u64, hidden_u],
                    )
            });
            if !ok {
                return Err(format!("layer {li}: the output projection failed"));
            }
            // The MLP.
            let (f, fp) = (self.ffn as u32, self.ffn_pad as u32);
            let ok = chunks(&mut |m, r0, rows| {
                let (xh, rs, u, gh, grs, pb) = (
                    self.at(B::Xh),
                    self.at(B::Rs),
                    self.at(B::U),
                    self.at(B::Gh),
                    self.at(B::GRs),
                    self.at(B::P),
                );
                let x = row(B::H, r0, hidden * 4);
                let wn = self.cf(l.mlp_norm[m]);
                if self.hg {
                    // The SwiGLU in the up projection's epilogue (f16 times 2^8), the residual
                    // add in the down projection's.
                    return self.launch(
                        self.f.rms_half,
                        (rows as u32, 1),
                        256,
                        &mut args![x, hidden_u, wn, eps, xh, rs, flag],
                    ) && self.hgemm(Epi::Swiglu, &l.up[m], xh, rows, gh, self.ffn_pad, rs, 1.0)
                        && self.hgemm(Epi::Add, &l.down[m], gh, rows, x, hidden, 0, 1.0 / 256.0);
                }
                self.launch(
                    self.f.rms_half,
                    (rows as u32, 1),
                    256,
                    &mut args![x, hidden_u, wn, eps, xh, rs, flag],
                ) && self.gemm(&l.up[m], xh, rows, u)
                    && self.launch(self.f.swiglu, (rows as u32, 1), 256, &mut args![u, f, fp, rs, gh, grs, flag])
                    && self.gemm(&l.down[m], gh, rows, pb)
                    && self.launch(self.f.add, (rows as u32, 1), 256, &mut args![x, pb, grs, hidden_u])
            });
            if !ok {
                return Err(format!("layer {li}: the MLP failed"));
            }
            mark(2, self.be);
        }
        // The output heads, then the velocities down.
        let out = self.at(B::Out);
        let mut ok = true;
        for (m, &(s0, len)) in seg[..2].iter().enumerate() {
            let (norm, w, nout) = self.adapt.head[m];
            for r0 in (s0..s0 + len).step_by(ch) {
                let rows = ch.min(s0 + len - r0);
                let (x, t, wn) = (row(B::H, r0, hidden * 4), self.at(B::T), self.cf(norm));
                ok = ok
                    && self.launch(self.f.rms, (rows as u32, 1), 256, &mut args![x, hidden_u, wn, eps, t])
                    && self.sgemm(t, hidden, self.cf(w), 0, nout, hidden, rows, out + (r0 * cout * 4) as u64, cout);
            }
        }
        if !ok {
            return Err("the output heads failed".into());
        }
        let mut dev = vec![0f32; n * cout];
        let mut fl = [0f32; 1];
        if !self.be.dtoh(&mut dev, out) || !self.be.dtoh(&mut fl, flag) {
            return Err("a download failed".into());
        }
        mark(3, self.be);
        if fl[0].to_bits() != 0 {
            return Err("rows that are not finite".into());
        }
        let mut y = vec![0f32; n * cout];
        for (m, &(s0, len)) in seg[..2].iter().enumerate() {
            let nout = self.adapt.head[m].2;
            for i in s0..s0 + len {
                let tok = lay.perm[i];
                y[tok * cout..tok * cout + nout].copy_from_slice(&dev[i * cout..i * cout + nout]);
            }
        }
        if y.iter().any(|v| !v.is_finite()) {
            return Err("velocities that are not finite".into());
        }
        if trace() {
            eprintln!(
                "[magi2 refiner cuda: {n} tokens ({} tiles, {} key ranges), {:.2}s: inputs {:.2}s, q/k/v {:.2}s, attention {:.2}s, out + MLP {:.2}s, heads {:.2}s; {:.1} GB weights + {:.1} GB rows]",
                lay.tiles.len(),
                lay.ranges.len() / 2,
                t0.elapsed().as_secs_f64(),
                t_up.as_secs_f64(),
                stage[0],
                stage[1],
                stage[2],
                stage[3],
                self.weight_bytes as f64 / 1e9,
                self.buffer_bytes() as f64 / 1e9,
            );
        }
        Ok(y)
    }
}

/// [`Rope`]'s tables of `coords` (sin, cos: `3 bands` per row), in pieces on the pool.
fn rope_tables(coords: &[Coord], bands: &[f32]) -> anyhow::Result<(Vec<f32>, Vec<f32>)> {
    let half = 3 * bands.len();
    let piece = 1 << 14;
    let parts: Vec<anyhow::Result<Rope>> = std::thread::scope(|s| {
        let hs: Vec<_> = coords.chunks(piece).map(|c| s.spawn(move || Rope::new(c, bands))).collect();
        hs.into_iter().map(|h| h.join().expect("rotary tables")).collect()
    });
    let mut sin = Vec::with_capacity(coords.len() * half);
    let mut cos = Vec::with_capacity(coords.len() * half);
    for r in parts {
        let r = r?;
        sin.extend_from_slice(&r.sin);
        cos.extend_from_slice(&r.cos);
    }
    Ok((sin, cos))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn packed(grid: [usize; 3], tail: usize) -> Packed {
        let nv: usize = grid.iter().product();
        let mut p = Packed {
            cin: 1,
            ..Default::default()
        };
        p.modality = (0..nv + tail).map(|i| if i < nv { nn::VIDEO } else { nn::TEXT }).collect();
        p.x = vec![0.0; nv + tail];
        p.coords = vec![[0.0; 9]; nv + tail];
        p
    }

    /// The tiles' key ranges are exactly the window's keys ([`nn::Window::groups`]).
    #[test]
    fn layout_reads_the_window() {
        for (grid, block, radius, tail, fq) in [
            ([5, 6, 7], [2, 2, 2], [1, 1, 1], 3, 128),
            ([9, 10, 12], [4, 4, 8], [1, 1, 1], 0, 64),
            ([17, 9, 13], [8, 4, 4], [2, 2, 2], 7, 128),
        ] {
            let p = packed(grid, tail);
            let lay = layout(&p, grid, block, radius, true, fq).unwrap();
            let n = p.len();
            let win = nn::Window { grid, block, radius, tail };
            let mut want: Vec<Vec<usize>> = vec![Vec::new(); n];
            for (qs, ks) in win.groups() {
                for &q in &qs {
                    let mut k = ks.clone();
                    k.sort_unstable();
                    want[q] = k;
                }
            }
            let mut seen = vec![false; n];
            for t in &lay.tiles {
                assert!(t[1] - t[0] <= fq as u32);
                let mut k: Vec<usize> = (t[2]..t[3])
                    .flat_map(|r| lay.ranges[2 * r as usize] as usize..lay.ranges[2 * r as usize + 1] as usize)
                    .map(|i| lay.perm[i])
                    .collect();
                k.sort_unstable();
                for q in t[0]..t[1] {
                    let tok = lay.perm[q as usize];
                    assert!(!seen[tok]);
                    seen[tok] = true;
                    assert_eq!(k, want[tok], "grid {grid:?} token {tok}");
                }
            }
            assert!(seen.iter().all(|&s| s));
        }
    }

    struct Lcg(u64);
    impl Lcg {
        fn v(&mut self, n: usize, s: f32) -> Vec<f32> {
            (0..n)
                .map(|_| {
                    self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    ((self.0 >> 40) as f32 / (1u64 << 23) as f32 - 1.0) * s
                })
                .collect()
        }
    }

    /// (max |d| / max |want|, |d| / |want|).
    fn errs(a: &[f32], b: &[f32]) -> (f64, f64) {
        assert_eq!(a.len(), b.len());
        let m = b.iter().fold(0f64, |m, v| m.max(v.abs() as f64));
        let e = a.iter().zip(b).fold(0f64, |e, (x, y)| e.max((x - y).abs() as f64));
        let num: f64 = a.iter().zip(b).map(|(x, y)| ((x - y) as f64).powi(2)).sum();
        let den: f64 = b.iter().map(|y| (*y as f64).powi(2)).sum();
        (e / m.max(1e-30), (num / den.max(1e-30)).sqrt())
    }

    /// The device forward against the CPU's on a small random refiner with 128-wide heads (4
    /// query heads over 2 key heads, a multi-modality first and last layer, an MLP of 680 values a
    /// row: padded to 704 on the device), with video, audio and text rows; skipped without an
    /// NVIDIA GPU unless `OXINFER_REQUIRE_CUDA=1`.
    #[test]
    fn device_matches_host() {
        use crate::magi2::data::{Dims, pack_refiner};
        use crate::magi2::refiner::Refiner;
        let be = match CudaBackend::new(0) {
            Ok(b) => &*Box::leak(Box::new(b)),
            Err(e) => {
                assert!(!std::env::var("OXINFER_REQUIRE_CUDA").is_ok_and(|v| v == "1"), "no CUDA: {e}");
                return;
            }
        };
        let mut c = crate::magi2::tiny::refiner_config();
        c.hidden = 512;
        c.head_dim = 128;
        c.kv_heads = 2;
        c.ffn = 680;
        let dir = crate::snapshot::test_dir().join("magi2-refiner-cuda");
        crate::magi2::tiny::refiner_tensors(&c, 11)
            .write(&dir.join("model.safetensors"))
            .unwrap();
        let files = ModelFiles::open(&dir, false).unwrap();
        for (grid, block, radius, na, nt) in [
            ([5, 6, 7], [2, 2, 2], [1, 1, 1], 4, 9),
            ([9, 10, 12], [4, 4, 8], [1, 1, 1], 0, 5),
            ([3, 4, 6], [8, 4, 4], [2, 2, 2], 0, 0),
        ] {
            let mut c = c.clone();
            c.block = block;
            c.radius = radius;
            let rf = Refiner::load(c.clone(), &files, crate::model::Quant::Bf16).unwrap();
            let mut r = Lcg(5);
            let d = Dims {
                c: c.video_in,
                t: grid[0],
                h: grid[1],
                w: grid[2],
                audio_c: c.audio_in,
                text_dim: c.text_in,
                time_channels: 0,
            };
            let nv: usize = grid.iter().product();
            let p = pack_refiner(
                &r.v(nv * c.video_in, 1.0),
                &r.v(na * c.audio_in, 1.0),
                &r.v(nt * c.text_in, 1.0),
                &d,
            );
            let want = rf.forward_host(&p, grid).unwrap();
            let bands = crate::magi2::nn::freq_bands(c.head_dim / 8);
            for split in [false, true] {
                let mut s = Session::new_with(be, &files, &c, &bands, split).unwrap();
                let got = s.forward(&p, grid).unwrap();
                let (e, l2) = errs(&got, &want);
                eprintln!(
                    "magi2 refiner cuda {grid:?} (block {block:?}, {na} audio, {nt} text, split {split}): max {e:.2e}, rel L2 {l2:.2e}"
                );
                let tol = if split { 2e-3 } else { 1e-2 };
                assert!(l2 < tol && e < 5.0 * tol, "{grid:?} split {split}: max {e}, rel L2 {l2}");
            }
        }
        drop(files);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
