//! Stable Diffusion 1.x / 2.x / XL UNet passes on CUDA ([`crate::gpu::unet::Session`]): the
//! pass graph of [`crate::sd::unet`] (convolutions, concatenations, spatial transformers) runs
//! with every activation in device buffers, and only the latents, the text contexts and the
//! constants of a pass (norm gains, biases, the ResNets' time-embedding biases: a few megabytes)
//! go up and the prediction comes down. Before, each convolution, linear layer and attention went
//! to the device on its own, a round trip through host memory.
//!
//! Aligned bf16 matrices use `u_bf16`, a specialization of the split GEMM of
//! `inkling_cuda.cu` (`gemmi_K`). Weights and float32 activations are split into
//! halves `hi + lo 2^-11` and the three leading products accumulated in float32.
//! When every weight fits exactly in a half, its second plane is zero and
//! `u_bf16_h` skips one product without rounding the activations. Other layouts
//! and `OXINFER_CUDA_SD_BF16=0` use the general kernel.
//! A convolution is that GEMM over rows of its taps
//! (`u_im2col`, which folds the group norm, the SiLU and the 2x nearest upsampling in front of it
//! into the rows it writes). The attention is FLUX.1's flash kernel over pairs of halves, heads
//! padded with zeros to 48, 64, 80, 96, 128 or 160 channels; its queries and keys as pairs of halves, its
//! values scaled per head into float16's range. What sits between (`cuda_unet.cu`): layer norms, GEGLU,
//! biases and residuals, concatenations. Group-norm statistics are summed in float64.
//!
//! The same pre-LayerNorm transformer used for ViT also runs CLIP text encoders. Their
//! 64-channel causal attention uses f32 scores over at most 128 tokens, and SDXL can
//! request the residual stream before the last block alongside the normalized output.
//!
//! Declined (the caller runs its per-operation path): a layer without a device copy in a format
//! the GEMM takes, a VAE attention op, heads wider than 160, an activation of 32768 or more (the halves'
//! range), not enough device memory; `gpu::exact` and `OXINFER_GPU_CHECK`; and
//! `OXINFER_SD_UNET_GPU=0` for UNet / ViT or `OXINFER_CLIP_DEVICE_PASS=0` for CLIP.

use super::{AttP, F, MAX_DYNAMIC_SHARED, flash_smem, weight_kernels};
use crate::cuda::{CudaBackend, GemmP, Wg};
use crate::gpu::dit;
use crate::gpu::unet::{Attn, Graph, Item, Lin, Norm, Op, Session, Vit, VitLayer};
use std::collections::HashMap;
use std::ffi::{CString, c_int, c_void};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Instant;

macro_rules! args {
    ($($v:expr),* $(,)?) => { [$( &$v as *const _ as *mut c_void ),*] };
}

static PASSES: AtomicU64 = AtomicU64::new(0);
static PASS_NS: AtomicU64 = AtomicU64::new(0);
/// The ViT encoder passes ([`Session::vit`]).
static VIT_PASSES: AtomicU64 = AtomicU64::new(0);
static VIT_NS: AtomicU64 = AtomicU64::new(0);
static CLIP_PASSES: AtomicU64 = AtomicU64::new(0);
static CLIP_NS: AtomicU64 = AtomicU64::new(0);

/// The stages of a pass's profile.
const STAGES: [&str; 5] = ["upload / download", "gemm", "attention", "norms / taps", "bias / residual / glu"];
static STAGE_NS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// The passes run so far for `--profile`: their count and time, and with
/// [`crate::gpu::profiling`] the device time per stage (each stage then waits for the device).
pub(in crate::cuda) fn report() -> Option<String> {
    let (n, nv) = (PASSES.load(Relaxed), VIT_PASSES.load(Relaxed));
    let nc = CLIP_PASSES.load(Relaxed);
    if n + nv + nc == 0 {
        return None;
    }
    let ms = |a: &AtomicU64| a.load(Relaxed) as f64 / 1e6;
    let mut lines = Vec::new();
    if n > 0 {
        lines.push(format!("unet: {n} whole passes, {:.1} ms each", ms(&PASS_NS) / n as f64));
    }
    if nv > 0 {
        lines.push(format!("vit encoder: {nv} whole passes, {:.1} ms each", ms(&VIT_NS) / nv as f64));
    }
    if nc > 0 {
        lines.push(format!("clip text: {nc} whole passes, {:.1} ms each", ms(&CLIP_NS) / nc as f64));
    }
    let mut s = lines.join("\n");
    let n = n + nv + nc;
    if STAGE_NS.iter().any(|a| a.load(Relaxed) != 0) {
        for (name, a) in STAGES.iter().zip(&STAGE_NS) {
            s.push_str(&format!("\n    {name:22} {:9.1} ms a pass", ms(a) / n as f64));
        }
    }
    Some(s)
}

/// Stage timing: with [`crate::gpu::profiling`] each mark waits for the device and adds the time
/// since the last one to its stage.
struct Prof<'a> {
    be: &'a CudaBackend,
    on: bool,
    t: std::cell::Cell<Instant>,
}

impl Prof<'_> {
    fn mark(&self, stage: usize) {
        if self.on {
            unsafe { self.be.cu.cuCtxSynchronize() };
            STAGE_NS[stage].fetch_add(self.t.get().elapsed().as_nanos() as u64, Relaxed);
            self.t.set(Instant::now());
        }
    }
}

/// Says once per reason why whole passes are not taken.
fn note(why: &str) {
    static SEEN: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());
    let mut s = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if !s.iter().any(|x| x == why) {
        eprintln!("[unet cuda: no whole-pass plan ({why}); running operation by operation]");
        s.push(why.to_string());
    }
}

#[derive(Clone, Copy)]
pub(in crate::cuda) struct Funcs {
    bf16: F,
    bf16_h: F,
    gn_stats: F,
    im2col: F,
    epi: F,
    concat: F,
    ln: F,
    geglu: F,
    gelu: F,
    clip_attn: F,
    qk: F,
    vscale: F,
    v: F,
    attn: [F; HEADS.len()],
    unpad: F,
}

/// Scratch buffers.
#[derive(Clone, Copy)]
enum S {
    Const,
    Xc,
    Yg,
    H,
    Hn,
    Q,
    K,
    V,
    A,
    Au,
    G,
    Gi,
    Ctx,
    Kc,
    Vc,
    Qp,
    QpL,
    Kp,
    KpL,
    Vp,
    VpL,
    Vs,
    St,
    Flag,
    Tensors,
    N,
}

/// `u_im2col`'s parameters (`ColP` in `cuda_unet.cu`).
#[repr(C)]
#[derive(Clone, Copy)]
struct ColP {
    x: u64,
    out: u64,
    st: u64,
    gamma: u64,
    beta: u64,
    flag: u64,
    c: u32,
    h: u32,
    w: u32,
    k: u32,
    stride: u32,
    pad: u32,
    up: u32,
    oh: u32,
    ow: u32,
    n_in: u32,
    groups: u32,
    silu: u32,
}

/// All bf16 values with exponents -17..=15 fit the f16 range and
/// significand. Check that common case in blocks so the compiler can
/// vectorize the scan. Smaller values may fit as subnormals.
fn exact_in_half(weights: &[u16]) -> bool {
    fn common(w: u16) -> bool {
        ((127 - 17) << 7..(127 + 16) << 7).contains(&(w & 0x7fff))
    }
    fn fits(weights: &[u16]) -> bool {
        weights.chunks(64).all(|block| {
            let mut check = false;
            for &w in block {
                check |= !common(w);
            }
            !check
                || block.iter().all(|&w| {
                    let x = crate::kernels::bf16_to_f32(w);
                    common(w) || (x.is_finite() && half::f16::from_f32(x).to_f32() == x)
                })
        })
    }

    const CHUNK: usize = 256 * 1024;
    if weights.len() <= CHUNK {
        return fits(weights);
    }
    let ok = std::sync::atomic::AtomicBool::new(true);
    crate::pool::run(weights.len().div_ceil(CHUNK), &|i| {
        let end = ((i + 1) * CHUNK).min(weights.len());
        if ok.load(Relaxed) && !fits(&weights[i * CHUNK..end]) {
            ok.store(false, Relaxed);
        }
    });
    ok.into_inner()
}

#[derive(Clone, Copy)]
enum Kernel {
    General(F),
    Bf16(F),
}

/// A layer as the GEMM takes it.
#[derive(Clone, Copy)]
struct WL {
    k: Kernel,
    w: Wg,
    n_out: usize,
    n_in: usize,
}

/// The constants of a pass, uploaded in one copy: offsets by host address.
#[derive(Default)]
struct Consts {
    v: Vec<f32>,
    at: HashMap<usize, usize>,
}

impl Consts {
    fn put(&mut self, s: &[f32]) -> usize {
        *self.at.entry(s.as_ptr() as usize).or_insert_with(|| {
            let o = self.v.len();
            self.v.extend_from_slice(s);
            self.v.resize(self.v.len().next_multiple_of(4), 0.0);
            o
        })
    }
    /// A copy that is not shared (per-pass values).
    fn own(&mut self, s: &[f32]) -> usize {
        let o = self.v.len();
        self.v.extend_from_slice(s);
        self.v.resize(self.v.len().next_multiple_of(4), 0.0);
        o
    }
}

/// Padded widths supported by the split flash kernels, smallest first.
const HEADS: [usize; 6] = [48, 64, 80, 96, 128, 160];

/// At 160 channels a full 64-query block would take 107 KiB of shared
/// memory. A 32-query block uses 76 KiB and keeps the same score arithmetic.
fn flash_queries(hd: usize) -> usize {
    if hd == 160 { 32 } else { 64 }
}

/// Plan the tensors in one reusable allocation. A slot's last consumer must
/// finish before another tensor can overwrite it, including residual and skip
/// connections. Size each slot for its largest occupant. A session then keeps
/// at most the largest layout it has seen, even across many image sizes.
fn tensor_layout(g: &Graph, batch: usize) -> Option<(usize, Vec<u64>)> {
    let mut last = vec![None; g.tensors.len()];
    *last.get_mut(g.input)? = Some(0);
    let mut order = Vec::with_capacity(g.ops.len() + 1);
    order.push((0, g.input));
    for (i, op) in g.ops.iter().enumerate() {
        let (x, other, out) = match op {
            Op::Conv { x, add, out, .. } => (*x, *add, *out),
            Op::Concat { a, b, out } => (*a, Some(*b), *out),
            Op::Transformer { x, out, .. } | Op::Attention { x, out, .. } => (*x, None, *out),
        };
        // Decline reads before a tensor is defined or a second writer.
        for t in [Some(x), other].into_iter().flatten() {
            *last.get_mut(t)?.as_mut()? = i;
        }
        if last.get_mut(out)?.replace(i).is_some() {
            return None;
        }
        order.push((i, out));
    }
    *last.get_mut(g.output)?.as_mut()? = usize::MAX;

    let mut slots: Vec<(usize, usize)> = Vec::new(); // (capacity, last use)
    let mut slot_for = vec![None; g.tensors.len()];
    for (i, t) in order {
        let bytes = g.tensors[t]
            .into_iter()
            .try_fold(batch.checked_mul(4)?, usize::checked_mul)?
            .checked_next_multiple_of(256)?;
        if bytes == 0 {
            return None;
        }
        // Prefer the smallest slot that fits. Otherwise enlarge the largest free slot.
        let slot = slots
            .iter()
            .enumerate()
            .filter(|(_, (_, end))| *end < i)
            .min_by_key(|&(_, &(cap, _))| if cap >= bytes { (false, cap) } else { (true, usize::MAX - cap) })
            .map(|(slot, _)| slot)
            .unwrap_or_else(|| {
                slots.push((0, 0));
                slots.len() - 1
            });
        slots[slot] = (slots[slot].0.max(bytes), last[t]?);
        slot_for[t] = Some(slot);
    }
    let mut total = 0usize;
    let mut base = Vec::with_capacity(slots.len());
    for (cap, _) in slots {
        base.push(total as u64);
        total = total.checked_add(cap)?;
    }
    let offsets = slot_for.into_iter().map(|slot| slot.map_or(0, |s| base[s])).collect();
    Some((total, offsets))
}

pub(in crate::cuda) struct CudaUnet {
    be: &'static CudaBackend,
    f: Funcs,
    dense_bf16: bool,
    scratch: [(u64, usize); S::N as usize],
    /// Heads of 65 to 80 padded to 96, not 80 (the tests' comparison).
    no80: bool,
}

// SAFETY: the raw pointers are driver handles; every use binds the context, and the session is
// used behind its owner's lock.
unsafe impl Send for CudaUnet {}

impl Drop for CudaUnet {
    fn drop(&mut self) {
        if !self.be.bind() {
            return;
        }
        for &(p, _) in &self.scratch {
            if p != 0 {
                unsafe { self.be.cu.cuMemFree_v2(p) };
            }
        }
    }
}

impl CudaUnet {
    pub(in crate::cuda) fn new(be: &'static CudaBackend) -> Option<Self> {
        if !be.bind() {
            return None;
        }
        let f = (*be.unet.get_or_init(|| Self::kernels(be)))?;
        Some(Self {
            be,
            f,
            dense_bf16: std::env::var("OXINFER_CUDA_SD_BF16").map_or(true, |v| v != "0"),
            scratch: [(0, 0); S::N as usize],
            no80: false,
        })
    }

    fn kernels(be: &CudaBackend) -> Option<Funcs> {
        let src = format!(
            "#define FLASH_BIAS 1\n{}\n{}\n{}",
            include_str!("minimax_h3/cuda.cu"),
            include_str!("cuda_flux.cu"),
            include_str!("cuda_unet.cu")
        );
        let module = match be.cached_module(&src, "unet-{sm}", "unet.cu") {
            Ok(m) => m,
            Err(e) => {
                note(&format!("its kernels did not compile: {e}"));
                return None;
            }
        };
        let get = |name: &str| -> Option<F> {
            let c = CString::new(name).ok()?;
            let mut f = std::ptr::null_mut();
            (unsafe { be.cu.cuModuleGetFunction(&mut f, module, c.as_ptr()) } == 0).then_some(f)
        };
        let attn = |hd: usize| {
            let smem = flash_smem(hd, flash_queries(hd), 2);
            get(&format!("u_attn{hd}"))
                .filter(|&f| unsafe { be.cu.cuFuncSetAttribute(f, MAX_DYNAMIC_SHARED, smem as c_int) } == 0)
                .unwrap_or(std::ptr::null_mut())
        };
        Some(Funcs {
            bf16: get("u_bf16")?,
            bf16_h: get("u_bf16_h")?,
            gn_stats: get("u_gn_stats")?,
            im2col: get("u_im2col")?,
            epi: get("u_epi")?,
            concat: get("u_concat")?,
            ln: get("u_ln")?,
            geglu: get("u_geglu")?,
            gelu: get("u_gelu")?,
            clip_attn: get("u_clip_attn")?,
            qk: get("u_qk")?,
            vscale: get("u_vscale")?,
            v: get("u_v")?,
            attn: HEADS.map(attn),
            unpad: get("u_unpad")?,
        })
    }

    // Decline at planning time if no suitable kernel fits the device's
    // shared-memory limit. Avoid running half a UNet before falling back.
    fn head_pad(&self, dh: usize) -> Option<usize> {
        HEADS
            .into_iter()
            .zip(self.f.attn)
            .find_map(|(hd, f)| (dh > 0 && dh <= hd && !(self.no80 && hd == 80) && !f.is_null()).then_some(hd))
    }

    fn sc(&self, s: S) -> u64 {
        self.scratch[s as usize].0
    }

    /// Makes scratch buffer `i` at least `bytes` long (its contents are not kept).
    fn ensure(&mut self, i: usize, bytes: usize) -> bool {
        let cu = &self.be.cu;
        let e = &mut self.scratch[i];
        if bytes == 0 || (e.0 != 0 && e.1 >= bytes) {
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

    fn wl(&self, l: &Lin) -> Option<WL> {
        if !l.n_in.is_multiple_of(32) || l.bias.is_some_and(|b| b.len() != l.n_out) {
            return None;
        }
        // Skip loading the general BF16 module for dense SD layers. The
        // specialized kernel reads the same bytes in aligned uint4 loads.
        if self.dense_bf16
            && let crate::gpu::WeightRef::Bf16(v) = l.w
            && v.len() == l.n_out * l.n_in
            && let Some(dev) = l.dev.downcast_ref::<crate::cuda::CudaWeightBox>()
            && dev.0.data.is_multiple_of(16)
        {
            let f = if *dev.5.get_or_init(|| exact_in_half(v)) {
                self.f.bf16_h
            } else {
                self.f.bf16
            };
            return Some(WL {
                k: Kernel::Bf16(f),
                w: Wg {
                    q: dev.0.data,
                    ..Wg::default()
                },
                n_out: l.n_out,
                n_in: l.n_in,
            });
        }
        let (k, w) = weight_kernels(self.be, &l.w, l.dev, l.n_out, l.n_in)?;
        Some(WL {
            k: Kernel::General(k.gemmi),
            w,
            n_out: l.n_out,
            n_in: l.n_in,
        })
    }

    /// `y[rows][n_out] (+)= x[rows][n_in] W^T` (rows of x `xs` floats apart, of y `ys`).
    #[allow(clippy::too_many_arguments)]
    fn gemm(&self, l: &WL, x: u64, xs: usize, rows: usize, y: u64, ys: usize, add: bool) -> bool {
        let p = GemmP {
            x,
            y,
            n_in: l.n_in as u32,
            n_out: l.n_out as u32,
            rows: rows as u32,
            xs: xs as u32,
            ys: ys as u32,
            mode: add as u32,
            ..GemmP::default()
        };
        let grid = (p.n_out.div_ceil(64), p.rows.div_ceil(64));
        match l.k {
            Kernel::General(f) => self.be.launch(f, grid, 128, &mut args![l.w, p]),
            Kernel::Bf16(f) => self.be.launch(
                f,
                grid,
                128,
                &mut args![p.x, l.w.q, p.y, p.n_in, p.n_out, p.rows, p.xs, p.ys, p.mode],
            ),
        }
    }

    fn run(&mut self, g: &Graph, items: &[Item], out: &mut [Vec<f32>]) -> Result<(), String> {
        let be = self.be;
        let nb = items.len();
        if crate::gpu::exact() || crate::sd::ops::gpu_check::on() {
            return Err(String::new());
        }
        if nb == 0 || out.len() != nb {
            return Err("an empty batch".into());
        }
        let [ih, iw, ic] = g.tensors[g.input];
        if items
            .iter()
            .any(|it| it.latent.len() != ih * iw * ic || it.ctx.len() != it.ctx_len * g.ctx_dim)
        {
            return Err("unexpected input sizes".into());
        }
        let m = items[0].ctx_len;
        let cross = g.ops.iter().any(|op| matches!(op, Op::Transformer { .. }));
        let cd = g.ctx_dim;
        if cross && (items.iter().any(|it| it.ctx_len != m) || m == 0 || !cd.is_multiple_of(32)) {
            return Err("text contexts of different lengths".into());
        }
        if !be.bind() {
            return Err("no device context".into());
        }

        // Validate every op, gather its constants and size the scratch buffers.
        let mut c = Consts::default();
        let mut need = [0usize; S::N as usize];
        let mut at_least = |s: S, bytes: usize| need[s as usize] = need[s as usize].max(bytes);
        let shape = "unexpected layer shapes".to_string();
        let no = "a layer has no device copy in bf16".to_string();
        let norm_ok = |n: &Norm, ch: usize| n.gamma.len() == ch && n.beta.len() == ch;
        // Per op: its layers as the GEMM takes them, its constants' offsets. (One per op of a
        // pass, short-lived: the size of a convolution's entry does not matter.)
        #[allow(clippy::large_enum_variant)]
        enum Pre {
            Conv {
                w: WL,
                bias: Option<usize>,
                norm: Option<(usize, usize)>,
            },
            Concat,
            Tr(Box<Tr>),
        }
        struct Tr {
            proj_in: WL,
            proj_out: WL,
            pib: Option<usize>,
            pob: Option<usize>,
            norm: (usize, usize),
            blocks: Vec<Blk>,
        }
        struct At {
            q: WL,
            k: WL,
            v: WL,
            o: WL,
            bias: [Option<usize>; 4],
            heads: usize,
            dh: usize,
            hd: usize,
        }
        struct Blk {
            n: [(usize, usize, f32); 3],
            a: [At; 2],
            ff1: WL,
            ff2: WL,
            fb: [Option<usize>; 2],
        }
        let mut pre = Vec::with_capacity(g.ops.len());
        let mut nb_groups = 0usize;
        for op in &g.ops {
            match op {
                Op::Conv {
                    x,
                    out,
                    w,
                    k,
                    stride,
                    pad,
                    up,
                    pre: pn,
                    bias,
                    bias_per_image,
                    add,
                } => {
                    let [h, wd, ch] = g.tensors[*x];
                    let [oh, ow, oc] = g.tensors[*out];
                    let wl = self.wl(w).ok_or_else(|| no.clone())?;
                    let (sh, sw) = if *up { (2 * h, 2 * wd) } else { (h, wd) };
                    if oc > wl.n_out || wl.n_in < k * k * ch || *pad >= *k || *stride == 0 {
                        return Err(shape);
                    }
                    if (oh, ow) != ((sh - 1) / stride + 1, (sw - 1) / stride + 1) {
                        return Err(shape);
                    }
                    if add.is_some_and(|a| g.tensors[a] != [oh, ow, oc]) {
                        return Err(shape);
                    }
                    let norm = match pn {
                        Some((n, _)) => {
                            if n.groups == 0 || !ch.is_multiple_of(n.groups) || !norm_ok(n, ch) {
                                return Err(shape);
                            }
                            nb_groups = nb_groups.max(nb * n.groups);
                            Some((c.put(n.gamma), c.put(n.beta)))
                        }
                        None => None,
                    };
                    let bias = match bias {
                        Some(b) => {
                            if b.len() != if *bias_per_image { nb * oc } else { oc } {
                                return Err(shape);
                            }
                            Some(c.own(b))
                        }
                        None => w.bias.map(|b| c.put(&b[..oc])),
                    };
                    let rows = nb * oh * ow;
                    let direct = *k == 1 && *stride == 1 && !*up && pn.is_none() && ch == wl.n_in;
                    if !direct {
                        at_least(S::Xc, rows * wl.n_in * 4);
                    }
                    if wl.n_out != oc {
                        at_least(S::Yg, rows * wl.n_out * 4);
                    }
                    pre.push(Pre::Conv { w: wl, bias, norm });
                }
                Op::Concat { a, b, out } => {
                    let [h, wd, ca] = g.tensors[*a];
                    let [h2, w2, cb] = g.tensors[*b];
                    if (h, wd) != (h2, w2) || g.tensors[*out] != [h, wd, ca + cb] {
                        return Err(shape);
                    }
                    pre.push(Pre::Concat);
                }
                Op::Attention { .. } => return Err("a VAE attention op".into()),
                Op::Transformer { x, out, t } => {
                    let [h, wd, ch] = g.tensors[*x];
                    if g.tensors[*out] != [h, wd, ch] || t.norm.groups == 0 || !ch.is_multiple_of(t.norm.groups) || !norm_ok(&t.norm, ch) {
                        return Err(shape);
                    }
                    let (pi, po) = (
                        self.wl(&t.proj_in).ok_or_else(|| no.clone())?,
                        self.wl(&t.proj_out).ok_or_else(|| no.clone())?,
                    );
                    if (pi.n_in, pi.n_out, po.n_in, po.n_out) != (ch, ch, ch, ch) {
                        return Err(shape);
                    }
                    nb_groups = nb_groups.max(nb * t.norm.groups);
                    let n = h * wd;
                    let rows = nb * n;
                    at_least(S::Xc, rows * ch * 4);
                    for s in [S::H, S::Hn, S::Q, S::K, S::V, S::Au] {
                        at_least(s, rows * ch * 4);
                    }
                    let mut blocks = Vec::with_capacity(t.blocks.len());
                    for b in &t.blocks {
                        let mut ns = [(0, 0, 0f32); 3];
                        for (o, nm) in ns.iter_mut().zip([&b.n1, &b.n2, &b.n3]) {
                            if !norm_ok(nm, ch) {
                                return Err(shape);
                            }
                            *o = (c.put(nm.gamma), c.put(nm.beta), nm.eps);
                        }
                        let mut attn = |a: &Attn, kv_in: usize, kv_rows: usize| -> Result<At, String> {
                            let dh = ch / a.heads.max(1);
                            let hd = self.head_pad(dh).ok_or_else(|| format!("heads of {dh}"))?;
                            let ws = [&a.q, &a.k, &a.v, &a.o].map(|l| self.wl(l));
                            let [Some(q), Some(k), Some(v), Some(o)] = ws else {
                                return Err(no.clone());
                            };
                            if a.heads * dh != ch
                                || (q.n_in, q.n_out, k.n_in, k.n_out, v.n_in, v.n_out, o.n_in, o.n_out)
                                    != (ch, ch, kv_in, ch, kv_in, ch, ch, ch)
                            {
                                return Err(shape.clone());
                            }
                            let nk = kv_rows.next_multiple_of(64);
                            let plane = nb * a.heads * n.max(kv_rows) * hd / 2 * 4;
                            at_least(S::A, rows * a.heads * hd * 4);
                            for s in [S::Qp, S::QpL, S::Kp, S::KpL] {
                                at_least(s, plane);
                            }
                            at_least(S::Vp, nb * a.heads * hd * nk / 2 * 4);
                            at_least(S::VpL, nb * a.heads * hd * nk / 2 * 4);
                            at_least(S::Vs, nb * a.heads * 4);
                            Ok(At {
                                q,
                                k,
                                v,
                                o,
                                bias: [&a.q, &a.k, &a.v, &a.o].map(|l| l.bias.map(|b| c.put(b))),
                                heads: a.heads,
                                dh,
                                hd,
                            })
                        };
                        let a1 = attn(&b.a1, ch, n)?;
                        let a2 = attn(&b.a2, cd, m)?;
                        let (ff1, ff2) = (
                            self.wl(&b.ff1).ok_or_else(|| no.clone())?,
                            self.wl(&b.ff2).ok_or_else(|| no.clone())?,
                        );
                        let inner = ff2.n_in;
                        if ff1.n_in != ch || ff1.n_out != 2 * inner || ff2.n_out != ch {
                            return Err(shape);
                        }
                        at_least(S::G, rows * 2 * inner * 4);
                        at_least(S::Gi, rows * inner * 4);
                        blocks.push(Blk {
                            n: ns,
                            a: [a1, a2],
                            ff1,
                            ff2,
                            fb: [b.ff1.bias.map(|b| c.put(b)), b.ff2.bias.map(|b| c.put(b))],
                        });
                    }
                    pre.push(Pre::Tr(Box::new(Tr {
                        proj_in: pi,
                        proj_out: po,
                        pib: t.proj_in.bias.map(|b| c.put(b)),
                        pob: t.proj_out.bias.map(|b| c.put(b)),
                        norm: (c.put(t.norm.gamma), c.put(t.norm.beta)),
                        blocks,
                    })));
                }
            }
        }
        if cross {
            let kc = nb * m * 4 * g.tensors.iter().map(|t| t[2]).max().unwrap_or(0);
            at_least(S::Ctx, nb * m * cd * 4);
            at_least(S::Kc, kc);
            at_least(S::Vc, kc);
        }
        at_least(S::St, nb_groups.max(1) * 8);
        at_least(S::Flag, 4);
        at_least(S::Const, c.v.len() * 4);
        let (tensor_bytes, mut tb) = tensor_layout(g, nb).ok_or_else(|| "invalid activation layout".to_string())?;
        at_least(S::Tensors, tensor_bytes);
        let total: usize = need.iter().sum();
        for (i, &bytes) in need.iter().enumerate() {
            if !self.ensure(i, bytes) {
                return Err(format!("no device memory for the scratch buffers ({} MB)", total >> 20));
            }
        }

        for p in &mut tb {
            *p += self.sc(S::Tensors);
        }

        let t0 = Instant::now();
        let prof = Prof {
            be,
            on: crate::gpu::profiling(),
            t: std::cell::Cell::new(t0),
        };
        let flag = self.sc(S::Flag);
        let cst = self.sc(S::Const);
        let cf = |o: usize| cst + 4 * o as u64;
        // Inputs.
        let mut lat = Vec::with_capacity(nb * ih * iw * ic);
        let mut ctx = Vec::with_capacity(if cross { nb * m * cd } else { 0 });
        for it in items {
            lat.extend_from_slice(it.latent);
            if cross {
                ctx.extend_from_slice(it.ctx);
            }
        }
        let fail = || "a kernel launch or a copy failed".to_string();
        if !(be.htod(cst, &c.v) && be.htod(tb[g.input], &lat) && be.htod(flag, &[0u32]) && (!cross || be.htod(self.sc(S::Ctx), &ctx))) {
            return Err(fail());
        }
        prof.mark(0);
        let f = self.f;
        let ew = |n: usize| n.div_ceil(256) as u32;

        for (op, p) in g.ops.iter().zip(&pre) {
            let out_t = match op {
                Op::Conv { out, .. } | Op::Concat { out, .. } | Op::Transformer { out, .. } | Op::Attention { out, .. } => *out,
            };
            let y = tb[out_t];
            let ok = match (op, p) {
                (
                    Op::Conv {
                        x,
                        out,
                        k,
                        stride,
                        pad,
                        up,
                        pre: pn,
                        bias_per_image,
                        add,
                        ..
                    },
                    Pre::Conv { w, bias, norm },
                ) => {
                    let [h, wd, ch] = g.tensors[*x];
                    let [oh, ow, oc] = g.tensors[*out];
                    let rows = nb * oh * ow;
                    let xb = tb[*x];
                    let mut ok = true;
                    let st = self.sc(S::St);
                    if let (Some((n, _)), Some(_)) = (pn, norm) {
                        let (cu, np, gr) = (ch as u32, (h * wd) as u32, n.groups as u32);
                        ok &= be.launch(f.gn_stats, (gr, nb as u32), 256, &mut args![xb, cu, np, gr, n.eps, st]);
                    }
                    let direct = *k == 1 && *stride == 1 && !*up && pn.is_none() && ch == w.n_in;
                    let (xin, xs) = if direct {
                        (xb, ch)
                    } else {
                        let cp = ColP {
                            x: xb,
                            out: self.sc(S::Xc),
                            st: if norm.is_some() { st } else { 0 },
                            gamma: norm.map_or(0, |n| cf(n.0)),
                            beta: norm.map_or(0, |n| cf(n.1)),
                            flag,
                            c: ch as u32,
                            h: h as u32,
                            w: wd as u32,
                            k: *k as u32,
                            stride: *stride as u32,
                            pad: *pad as u32,
                            up: *up as u32,
                            oh: oh as u32,
                            ow: ow as u32,
                            n_in: w.n_in as u32,
                            groups: pn.as_ref().map_or(1, |(n, _)| n.groups) as u32,
                            silu: pn.as_ref().is_some_and(|(_, s)| *s) as u32,
                        };
                        ok &= be.launch(f.im2col, (ew(w.n_in), rows as u32), 256, &mut args![cp]);
                        (self.sc(S::Xc), w.n_in)
                    };
                    prof.mark(3);
                    let (yg, ys) = if w.n_out == oc { (y, oc) } else { (self.sc(S::Yg), w.n_out) };
                    ok &= self.gemm(w, xin, xs, rows, yg, ys, false);
                    prof.mark(1);
                    if bias.is_some() || add.is_some() || yg != y {
                        let (ysu, ocu, npu, pi) = (ys as u32, oc as u32, (oh * ow) as u32, *bias_per_image as u32);
                        let (bp, ap) = (bias.map_or(0, cf), add.map_or(0, |a| tb[a]));
                        ok &= be.launch(f.epi, (ew(oc), rows as u32), 256, &mut args![yg, ysu, ocu, npu, bp, pi, ap, y]);
                    }
                    prof.mark(4);
                    ok
                }
                (Op::Concat { a, b, .. }, Pre::Concat) => {
                    let [h, wd, ca] = g.tensors[*a];
                    let cb = g.tensors[*b][2];
                    let (cau, cbu) = (ca as u32, cb as u32);
                    let ok = be.launch(
                        f.concat,
                        (ew(ca + cb), (nb * h * wd) as u32),
                        256,
                        &mut args![tb[*a], cau, tb[*b], cbu, y],
                    );
                    prof.mark(4);
                    ok
                }
                (Op::Transformer { x, t, .. }, Pre::Tr(tr)) => {
                    let Tr {
                        proj_in,
                        proj_out,
                        pib,
                        pob,
                        norm,
                        blocks,
                    } = &**tr;
                    let [h, wd, ch] = g.tensors[*x];
                    let n = h * wd;
                    let rows = nb * n;
                    let xb = tb[*x];
                    let st = self.sc(S::St);
                    let (cu, np, gr) = (ch as u32, n as u32, t.norm.groups as u32);
                    let mut ok = be.launch(f.gn_stats, (gr, nb as u32), 256, &mut args![xb, cu, np, gr, t.norm.eps, st]);
                    let cp = ColP {
                        x: xb,
                        out: self.sc(S::Xc),
                        st,
                        gamma: cf(norm.0),
                        beta: cf(norm.1),
                        flag,
                        c: cu,
                        h: h as u32,
                        w: wd as u32,
                        k: 1,
                        stride: 1,
                        pad: 0,
                        up: 0,
                        oh: h as u32,
                        ow: wd as u32,
                        n_in: cu,
                        groups: gr,
                        silu: 0,
                    };
                    ok &= be.launch(f.im2col, (ew(ch), rows as u32), 256, &mut args![cp]);
                    prof.mark(3);
                    let (hb, hn) = (self.sc(S::H), self.sc(S::Hn));
                    ok &= self.gemm(proj_in, self.sc(S::Xc), ch, rows, hb, ch, false);
                    prof.mark(1);
                    // y += bias over `rows` rows of `ch`, in place.
                    let bias_add = |yy: u64, b: Option<usize>, rows: usize, w: usize| {
                        let Some(b) = b else { return true };
                        let (wu, ru) = (w as u32, 0u32);
                        let ok = be.launch(f.epi, (ew(w), rows as u32), 256, &mut args![yy, wu, wu, ru, cf(b), ru, 0u64, yy]);
                        prof.mark(4);
                        ok
                    };
                    ok &= bias_add(hb, *pib, rows, ch);
                    let ln = |nm: &(usize, usize, f32)| {
                        let ok = be.launch(f.ln, (rows as u32, 1), 256, &mut args![hb, cu, cf(nm.0), cf(nm.1), nm.2, hn, flag]);
                        prof.mark(3);
                        ok
                    };
                    for b in blocks {
                        // Self-attention, cross-attention.
                        for (j, a) in b.a.iter().enumerate() {
                            ok &= ln(&b.n[j]);
                            let (qb, kb, vb) = (self.sc(S::Q), self.sc(S::K), self.sc(S::V));
                            ok &= self.gemm(&a.q, hn, ch, rows, qb, ch, false);
                            let (kv, kr) = if j == 0 {
                                ok &= self.gemm(&a.k, hn, ch, rows, kb, ch, false) && self.gemm(&a.v, hn, ch, rows, vb, ch, false);
                                ((kb, vb), n)
                            } else {
                                let (kc, vc) = (self.sc(S::Kc), self.sc(S::Vc));
                                let ctx = self.sc(S::Ctx);
                                ok &= self.gemm(&a.k, ctx, cd, nb * m, kc, ch, false) && self.gemm(&a.v, ctx, cd, nb * m, vc, ch, false);
                                ((kc, vc), m)
                            };
                            prof.mark(1);
                            let a2 = At2 {
                                heads: a.heads,
                                dh: a.dh,
                                hd: a.hd,
                                bq: a.bias[0].map_or(0, cf),
                                bk: a.bias[1].map_or(0, cf),
                                bv: a.bias[2].map_or(0, cf),
                            };
                            ok &= self.attend(&a2, qb, kv.0, kv.1, nb, n, kr, ch);
                            prof.mark(2);
                            let (src, _) = if a.dh != a.hd {
                                let (hu, du, hdu) = (a.heads as u32, a.dh as u32, a.hd as u32);
                                ok &= be.launch(
                                    f.unpad,
                                    (ew(ch), rows as u32),
                                    256,
                                    &mut args![self.sc(S::A), hu, du, hdu, self.sc(S::Au)],
                                );
                                (self.sc(S::Au), ch)
                            } else {
                                (self.sc(S::A), ch)
                            };
                            prof.mark(4);
                            ok &= self.gemm(&a.o, src, ch, rows, hb, ch, true);
                            prof.mark(1);
                            ok &= bias_add(hb, a.bias[3], rows, ch);
                        }
                        // GEGLU feed-forward.
                        ok &= ln(&b.n[2]);
                        let inner = b.ff2.n_in;
                        let (gb, gi) = (self.sc(S::G), self.sc(S::Gi));
                        ok &= self.gemm(&b.ff1, hn, ch, rows, gb, 2 * inner, false);
                        prof.mark(1);
                        let iu = inner as u32;
                        ok &= be.launch(
                            f.geglu,
                            (ew(inner), rows as u32),
                            256,
                            &mut args![gb, b.fb[0].map_or(0, cf), iu, gi, flag],
                        );
                        prof.mark(4);
                        ok &= self.gemm(&b.ff2, gi, inner, rows, hb, ch, true);
                        prof.mark(1);
                        ok &= bias_add(hb, b.fb[1], rows, ch);
                    }
                    // proj_out, its bias and the input.
                    ok &= self.gemm(proj_out, hb, ch, rows, y, ch, false);
                    prof.mark(1);
                    let (z, b) = (0u32, pob.map_or(0, cf));
                    ok &= be.launch(f.epi, (ew(ch), rows as u32), 256, &mut args![y, cu, cu, z, b, z, xb, y]);
                    prof.mark(4);
                    ok
                }
                _ => return Err("an op the plan does not take".into()),
            };
            if !ok {
                unsafe { be.cu.cuCtxSynchronize() };
                return Err(fail());
            }
        }
        // The prediction.
        let [oh, ow, oc] = g.tensors[g.output];
        let mut all = vec![0f32; nb * oh * ow * oc];
        let mut over = [0u32];
        if !be.dtoh(&mut all, tb[g.output]) || unsafe { be.cu.cuMemcpyDtoH_v2(over.as_mut_ptr() as *mut c_void, flag, 4) } != 0 {
            return Err(fail());
        }
        prof.mark(0);
        if over[0] != 0 {
            return Err("an activation is outside float16's range".into());
        }
        for (o, chunk) in out.iter_mut().zip(all.chunks(oh * ow * oc)) {
            o.clear();
            o.extend_from_slice(chunk);
        }
        PASSES.fetch_add(1, Relaxed);
        PASS_NS.fetch_add(t0.elapsed().as_nanos() as u64, Relaxed);
        Ok(())
    }

    /// Pre-LN encoders use the same projections, residuals, norms and bias handling.
    /// SigLIP attends over every patch of each image. CLIP attends only to tokens
    /// up to and including the query, and can also return the penultimate layer.
    fn run_encoder(
        &mut self,
        m: &Vit,
        xs: &[&[f32]],
        out: &mut [Vec<f32>],
        clip_gelu: Option<bool>,
        mut penultimate: Option<&mut Vec<f32>>,
    ) -> Result<(), String> {
        let be = self.be;
        let (nb, ch) = (xs.len(), m.dim);
        if crate::gpu::exact() || crate::sd::ops::gpu_check::on() {
            return Err(String::new());
        }
        if nb == 0 || out.len() != nb || ch == 0 || !ch.is_multiple_of(32) || !xs[0].len().is_multiple_of(ch) {
            return Err("unexpected input sizes".into());
        }
        let n = xs[0].len() / ch;
        if n == 0 || xs.iter().any(|x| x.len() != n * ch) {
            return Err("images of different sizes".into());
        }
        if !be.bind() {
            return Err("no device context".into());
        }
        let rows = nb * n;
        let mut c = Consts::default();
        let mut need = [0usize; S::N as usize];
        let mut at_least = |s: S, bytes: usize| need[s as usize] = need[s as usize].max(bytes);
        let shape = || "unexpected layer shapes".to_string();
        let no = || "a layer has no device copy in a format the GEMM takes".to_string();
        let norm = |nm: &Norm, c: &mut Consts| -> Result<(usize, usize, f32), String> {
            if nm.groups != 0 || nm.gamma.len() != ch || nm.beta.len() != ch {
                return Err(shape());
            }
            Ok((c.put(nm.gamma), c.put(nm.beta), nm.eps))
        };
        struct Layer {
            n: [(usize, usize, f32); 2],
            a: At2,
            w: [WL; 4],
            ob: Option<usize>,
            fc1: WL,
            fc2: WL,
            fb: [Option<usize>; 2],
        }
        let mut layers = Vec::with_capacity(m.layers.len());
        for l in &m.layers {
            let a = &l.attn;
            let dh = ch / a.heads.max(1);
            let hd = self.head_pad(dh).ok_or_else(|| format!("heads of {dh}"))?;
            let [Some(q), Some(k), Some(v), Some(o), Some(fc1), Some(fc2)] = [&a.q, &a.k, &a.v, &a.o, &l.fc1, &l.fc2].map(|l| self.wl(l))
            else {
                return Err(no());
            };
            if a.heads * dh != ch
                || [q, k, v, o].iter().any(|w| (w.n_in, w.n_out) != (ch, ch))
                || (fc1.n_in, fc2.n_out, fc2.n_in) != (ch, ch, fc1.n_out)
            {
                return Err(shape());
            }
            let inner = fc1.n_out;
            if clip_gelu.is_none() {
                let plane = nb * a.heads * n * hd / 2 * 4;
                for s in [S::Qp, S::QpL, S::Kp, S::KpL] {
                    at_least(s, plane);
                }
                let nk = n.next_multiple_of(64);
                at_least(S::Vp, nb * a.heads * hd * nk / 2 * 4);
                at_least(S::VpL, nb * a.heads * hd * nk / 2 * 4);
                at_least(S::Vs, nb * a.heads * 4);
            }
            at_least(S::A, rows * a.heads * hd * 4);
            at_least(S::G, rows * inner * 4);
            at_least(S::Gi, rows * inner * 4);
            let bias = |l: &Lin, c: &mut Consts| l.bias.map(|b| c.put(b));
            let at = |b: Option<usize>| b.map_or(0, |o| o as u64);
            layers.push(Layer {
                n: [norm(&l.ln1, &mut c)?, norm(&l.ln2, &mut c)?],
                // (Offsets for now: addresses once the constants have their buffer.)
                a: At2 {
                    heads: a.heads,
                    dh,
                    hd,
                    bq: at(bias(&a.q, &mut c)),
                    bk: at(bias(&a.k, &mut c)),
                    bv: at(bias(&a.v, &mut c)),
                },
                w: [q, k, v, o],
                ob: bias(&a.o, &mut c),
                fc1,
                fc2,
                fb: [bias(&l.fc1, &mut c), bias(&l.fc2, &mut c)],
            });
            if [&a.q, &a.k, &a.v].iter().any(|l| l.bias.is_none()) {
                return Err("an attention without biases".into());
            }
        }
        let fin = norm(&m.final_norm, &mut c)?;
        for s in [S::H, S::Hn, S::Q, S::K, S::V, S::Au] {
            at_least(s, rows * ch * 4);
        }
        at_least(S::Flag, 4);
        at_least(S::Const, c.v.len() * 4);
        let total: usize = need.iter().sum();
        for (i, &bytes) in need.iter().enumerate() {
            if !self.ensure(i, bytes) {
                return Err(format!("no device memory for the activations of {nb} images ({} MB)", total >> 20));
            }
        }
        let t0 = Instant::now();
        let prof = Prof {
            be,
            on: crate::gpu::profiling(),
            t: std::cell::Cell::new(t0),
        };
        let (flag, cst) = (self.sc(S::Flag), self.sc(S::Const));
        let cf = |o: usize| cst + 4 * o as u64;
        let (hb, hn) = (self.sc(S::H), self.sc(S::Hn));
        let x: Vec<f32> = xs.iter().flat_map(|x| x.iter().copied()).collect();
        let fail = || "a kernel launch or a copy failed".to_string();
        if !(be.htod(cst, &c.v) && be.htod(hb, &x) && be.htod(flag, &[0u32])) {
            return Err(fail());
        }
        prof.mark(0);
        let f = self.f;
        let ew = |n: usize| n.div_ceil(256) as u32;
        let (cu, ru) = (ch as u32, rows as u32);
        let ln = |src: u64, nm: &(usize, usize, f32), dst: u64| {
            let ok = be.launch(f.ln, (ru, 1), 256, &mut args![src, cu, cf(nm.0), cf(nm.1), nm.2, dst, flag]);
            prof.mark(3);
            ok
        };
        // y += bias over the rows of `w`, in place.
        let bias_add = |y: u64, b: Option<usize>, w: usize| {
            let Some(b) = b else { return true };
            let (wu, z) = (w as u32, 0u32);
            let ok = be.launch(f.epi, (ew(w), ru), 256, &mut args![y, wu, wu, z, cf(b), z, 0u64, y]);
            prof.mark(4);
            ok
        };
        // u_gelu: tanh for SigLIP, QuickGELU or erf for CLIP.
        let kind = clip_gelu.map_or(0u32, |gelu| if gelu { 2 } else { 1 });
        let mut ok = true;
        for (i, l) in layers.iter().enumerate() {
            if !ok {
                break;
            }
            if i + 1 == layers.len()
                && let Some(p) = penultimate.take()
            {
                p.resize(rows * ch, 0.0);
                if !be.dtoh(p, hb) {
                    return Err(fail());
                }
                prof.mark(0);
            }
            let [q, k, v, o] = &l.w;
            ok &= ln(hb, &l.n[0], hn);
            let (qb, kb, vb) = (self.sc(S::Q), self.sc(S::K), self.sc(S::V));
            ok &= self.gemm(q, hn, ch, rows, qb, ch, false)
                && self.gemm(k, hn, ch, rows, kb, ch, false)
                && self.gemm(v, hn, ch, rows, vb, ch, false);
            prof.mark(1);
            let a = At2 {
                bq: cf(l.a.bq as usize),
                bk: cf(l.a.bk as usize),
                bv: cf(l.a.bv as usize),
                ..l.a
            };
            ok &= if clip_gelu.is_some() {
                be.launch(
                    f.clip_attn,
                    (ru, a.heads as u32),
                    256,
                    &mut args![qb, kb, vb, a.bq, a.bk, a.bv, cu, self.sc(S::A), flag],
                )
            } else {
                self.attend(&a, qb, kb, vb, nb, n, n, ch)
            };
            prof.mark(2);
            let src = if a.dh != a.hd {
                let (hu, du, hdu) = (a.heads as u32, a.dh as u32, a.hd as u32);
                ok &= be.launch(f.unpad, (ew(ch), ru), 256, &mut args![self.sc(S::A), hu, du, hdu, self.sc(S::Au)]);
                prof.mark(4);
                self.sc(S::Au)
            } else {
                self.sc(S::A)
            };
            ok &= self.gemm(o, src, ch, rows, hb, ch, true);
            prof.mark(1);
            ok &= bias_add(hb, l.ob, ch);
            ok &= ln(hb, &l.n[1], hn);
            let inner = l.fc1.n_out;
            let (gb, gi) = (self.sc(S::G), self.sc(S::Gi));
            ok &= self.gemm(&l.fc1, hn, ch, rows, gb, inner, false);
            prof.mark(1);
            let (iu, b1) = (inner as u32, l.fb[0].map_or(0, cf));
            ok &= be.launch(f.gelu, (ew(inner), ru), 256, &mut args![gb, b1, iu, gi, flag, kind]);
            prof.mark(4);
            ok &= self.gemm(&l.fc2, gi, inner, rows, hb, ch, true);
            prof.mark(1);
            ok &= bias_add(hb, l.fb[1], ch);
        }
        ok &= ln(hb, &fin, hn);
        if !ok {
            unsafe { be.cu.cuCtxSynchronize() };
            return Err(fail());
        }
        let mut all = vec![0f32; rows * ch];
        let mut over = [0u32];
        if !be.dtoh(&mut all, hn) || unsafe { be.cu.cuMemcpyDtoH_v2(over.as_mut_ptr() as *mut c_void, flag, 4) } != 0 {
            return Err(fail());
        }
        prof.mark(0);
        if over[0] != 0 {
            return Err("an activation is outside float16's range".into());
        }
        for (o, chunk) in out.iter_mut().zip(all.chunks(n * ch)) {
            o.clear();
            o.extend_from_slice(chunk);
        }
        let (passes, ns) = if clip_gelu.is_some() {
            (&CLIP_PASSES, &CLIP_NS)
        } else {
            (&VIT_PASSES, &VIT_NS)
        };
        passes.fetch_add(1, Relaxed);
        ns.fetch_add(t0.elapsed().as_nanos() as u64, Relaxed);
        Ok(())
    }

    /// The attention of `a` over the f32 rows `q` (`n` per image), `k` and `v` (`kr` per image),
    /// all `ch` wide, into S::A (rows of `heads * hd`).
    #[allow(clippy::too_many_arguments)]
    fn attend(&self, a: &At2, q: u64, k: u64, v: u64, nb: usize, n: usize, kr: usize, ch: usize) -> bool {
        let be = self.be;
        let f = &self.f;
        let (heads, dh, hd) = (a.heads, a.dh, a.hd);
        let Some(index) = HEADS.iter().position(|&w| w == hd) else {
            return false;
        };
        let fa = f.attn[index];
        let fq = flash_queries(hd);
        if fa.is_null() {
            return false;
        }
        let nk = kr.next_multiple_of(64);
        // Rows per head of the query and key planes: enough for both.
        let ps = n.max(kr);
        let (chu, hu, du, hdu, nu, kru, nku, psu) = (
            ch as u32,
            heads as u32,
            dh as u32,
            hd as u32,
            n as u32,
            kr as u32,
            nk as u32,
            ps as u32,
        );
        let flag = self.sc(S::Flag);
        let (qp, ql, kp, kl, vp, vl, vs) = (
            self.sc(S::Qp),
            self.sc(S::QpL),
            self.sc(S::Kp),
            self.sc(S::KpL),
            self.sc(S::Vp),
            self.sc(S::VpL),
            self.sc(S::Vs),
        );
        let (bq, bk, bv) = (a.bq, a.bk, a.bv);
        let mut ok = be.launch(
            f.qk,
            ((nb * n) as u32, hu),
            32,
            &mut args![q, chu, bq, nu, hu, du, hdu, psu, qp, ql, flag],
        ) && be.launch(
            f.qk,
            ((nb * kr) as u32, hu),
            32,
            &mut args![k, chu, bk, kru, hu, du, hdu, psu, kp, kl, flag],
        ) && be.launch(f.vscale, (hu, nb as u32), 256, &mut args![v, chu, bv, kru, hu, du, vs])
            && be.launch(
                f.v,
                ((nk / 2).div_ceil(256) as u32, (nb * heads * hd) as u32),
                256,
                &mut args![v, chu, bv, kru, hu, du, hdu, nku, vs, vp, vl],
            );
        let words = |x: usize| (x * 4) as u64;
        for b in 0..nb {
            let qo = words(b * heads * ps * hd / 2);
            let vo = words(b * heads * hd * nk / 2);
            let p = AttP {
                qh: qp + qo,
                ql: ql + qo,
                kh: kp + qo,
                kl: kl + qo,
                vh: vp + vo,
                vl: vl + vo,
                vs: vs + words(b * heads),
                out: self.sc(S::A) + words(b * n * heads * hd),
                os: (heads * hd) as u64,
                n: psu,
                nk: nku,
                scale: 1.0 / (dh as f32).sqrt(),
                pad: 0,
                qb: 0,
                kb: 0,
            };
            ok = ok
                && be.launch_shm(
                    fa,
                    (n.div_ceil(fq) as u32, hu, 1),
                    4 * fq as u32,
                    flash_smem(hd, fq, 2),
                    &mut args![p, nu, kru],
                );
        }
        ok
    }
}

/// What [`CudaUnet::attend`] reads of an attention: its heads and the biases of q, k, v.
#[derive(Clone, Copy)]
struct At2 {
    heads: usize,
    dh: usize,
    hd: usize,
    bq: u64,
    bk: u64,
    bv: u64,
}

/// Borrow a CLIP pre-LN stack as a ViT. The SD loader supplies bf16 weights
/// with any adapters already merged. Decline layers with extra transformations.
fn clip_layers<'a>(m: &'a dit::ClipModel) -> Option<Vit<'a>> {
    let norm = |[gamma, beta]: [&'a [f32]; 2]| Norm {
        gamma,
        beta,
        eps: m.eps,
        groups: 0,
    };
    fn lin<'a>(l: &'a dit::Lin) -> Option<Lin<'a>> {
        let crate::gpu::WeightRef::Bf16(w) = l.w else { return None };
        if l.side.is_some() || l.rot.is_some() {
            return None;
        }
        Some(Lin {
            w: crate::gpu::WeightRef::Bf16(w),
            dev: l.dev,
            n_out: l.n_out,
            n_in: l.n_in,
            bias: l.bias,
        })
    }
    let mut layers = Vec::with_capacity(m.blocks.len());
    for b in &m.blocks {
        layers.push(VitLayer {
            ln1: norm(b.ln1),
            attn: Attn {
                q: lin(&b.q)?,
                k: lin(&b.k)?,
                v: lin(&b.v)?,
                o: lin(&b.o)?,
                heads: m.heads,
            },
            ln2: norm(b.ln2),
            fc1: lin(&b.fc1)?,
            fc2: lin(&b.fc2)?,
        });
    }
    Some(Vit {
        dim: m.dim,
        layers,
        final_norm: norm(m.final_ln),
    })
}

impl dit::ClipSession for CudaUnet {
    fn forward(&mut self, m: &dit::ClipModel, x: &[f32], t: usize, penultimate: Option<&mut Vec<f32>>, out: &mut Vec<f32>) -> bool {
        if !(1..=128).contains(&t) || m.heads.checked_mul(64) != Some(m.dim) || m.dim.checked_mul(t) != Some(x.len()) || m.blocks.is_empty()
        {
            return false;
        }
        let Some(layers) = clip_layers(m) else { return false };
        match self.run_encoder(&layers, &[x], std::slice::from_mut(out), Some(m.gelu), penultimate) {
            Ok(()) => true,
            Err(why) => {
                if !why.is_empty() {
                    note(&format!("CLIP: {why}"));
                }
                false
            }
        }
    }
}

impl Session for CudaUnet {
    fn forward(&mut self, g: &Graph, items: &[Item], out: &mut [Vec<f32>]) -> bool {
        match self.run(g, items, out) {
            Ok(()) => true,
            Err(why) => {
                if !why.is_empty() {
                    note(&why);
                }
                false
            }
        }
    }

    fn vit(&mut self, m: &Vit, xs: &[&[f32]], out: &mut [Vec<f32>]) -> bool {
        match self.run_encoder(m, xs, out, None, None) {
            Ok(()) => true,
            Err(why) => {
                if !why.is_empty() {
                    note(&why);
                }
                false
            }
        }
    }
}

#[cfg(test)]
#[path = "cuda_unet_tests.rs"]
mod tests;
