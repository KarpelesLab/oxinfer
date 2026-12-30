//! FLUX.1 / Chroma whole transformer passes on CUDA ([`crate::gpu::dit::FluxSession`]): the
//! joint `[text; image]` sequence stays in device buffers for every double and single block,
//! and only the inputs of a pass (latent tokens, text states, modulation vectors, rotary tables,
//! Chroma's token mask, the layers' biases and norm weights: a few megabytes) go up and the
//! prediction comes down.
//!
//! The weights are the layers' own device copies ([`crate::gpu::Backend::upload`]), in the
//! format they are stored in: bf16, any GGUF block format with device kernels, `--quant q8|q4`.
//! Every product runs on the tensor cores (f16 operands, f32 accumulation), in one of two forms
//! ([`InputPrecision`]):
//!
//! - `Split` (the default): the linear layers are the split GEMM of `inkling_cuda.cu`
//!   (`gemmi_K`: the weights' values as stored, each f32 input row as a pair of halves
//!   `hi + lo 2^-11`, the kernel the per-operation path launches), and the attention takes its
//!   queries, keys, probabilities and values as pairs of halves too: float32 results to
//!   rounding.
//! - `Half`: the fast prefill GEMM of the language models' plans (`gemmh*_K`, by stream-K: f16
//!   rows against the weights' values rounded to f16) and single-half attention operands: about
//!   twice as fast, a pass about 5e-4 from the float32 result.
//!
//! The attention is MiniMax-H3's flash kernel (`minimax_h3/cuda.cu`, no score matrix) with an
//! optional rank-one score bias (Chroma's mask). What sits between the products
//! (`cuda_flux.cu`) writes the next GEMM's input rows or the attention's half planes directly:
//! layer norm with the modulation, QK RMS norm with RoPE, GELU, the single blocks'
//! `[attention | MLP]` rows, the gated residuals.
//!
//! A fixed LoRA on any projection adds two GEMMs, keeping the intermediate rows on device.
//! Declined (the caller runs its per-operation path, after one line saying why): a layer without
//! a device copy (VRAM short, a format without kernels), dynamic LoRA gains, rotated weights, heads
//! that are not 128 wide, an activation of 32768 or more (the halves' range), not enough device
//! memory for the activations; and without a line `gpu::exact` and `OXINFER_GPU_CHECK`.
//!
//! Qwen-Image's MMDiT is the same plan with double blocks only: its text tokens come in already
//! embedded (no `ctx_emb`: they are uploaded as the text rows), any number of them, and with
//! Edit's `zero_cond_t` the image rows from `img_split` on (the references) take the second
//! modulation set `mods2` in the layer norms and the gated residuals.

use super::{CudaBackend, CudaWeightBox, GemmH, GemmP, GgKernels, Wg};
use crate::gpu::WeightRef;
use crate::gpu::dit::{FluxInput, FluxModel, FluxSession, InputPrecision, Lin};
use std::ffi::{CString, c_int, c_void};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Instant;

macro_rules! args {
    ($($v:expr),* $(,)?) => { [$( &$v as *const _ as *mut c_void ),*] };
}

type F = *mut c_void;

/// `CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES`.
const MAX_DYNAMIC_SHARED: c_int = 8;

/// `AttP` of `minimax_h3/cuda.cu` compiled with `FLASH_BIAS`.
#[repr(C)]
#[derive(Clone, Copy)]
struct AttP {
    qh: u64,
    ql: u64,
    kh: u64,
    kl: u64,
    vh: u64,
    vl: u64,
    vs: u64,
    out: u64,
    os: u64,
    n: u32,
    nk: u32,
    scale: f32,
    pad: u32,
    qb: u64,
    kb: u64,
}

/// The shared memory of a flash-attention block of `fq` queries over heads of `hd` (`flash_body`
/// of `minimax_h3/cuda.cu`); `planes`: 2 with the operands' second halves.
fn flash_smem(hd: usize, fq: usize, planes: usize) -> u32 {
    let (q, b, p) = (fq * (hd / 2 + 4), (64 * (hd / 2 + 4)).max(hd * 36), fq * 36);
    ((planes * (q + b + p) + 8 * fq) * 4) as u32
}

/// How the attention's operands go in.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Attn {
    /// f16 operands, blocks of 128 queries (at 4608 tokens 245 ms a pass on an RTX 5080,
    /// against 271 in blocks of 64).
    Half,
    /// Operands as pairs of halves (`hi + lo 2^-11`), blocks of 64 queries.
    Split,
}

impl Attn {
    /// (kernel name, queries per block, planes).
    fn kernel(self) -> (&'static str, usize, usize) {
        match self {
            Attn::Half => ("fx_attn_half", 128, 1),
            Attn::Split => ("fx_attn_split", 64, 2),
        }
    }
}

struct Funcs {
    /// `fx_half`, `fx_ln_mod` and `fx_gelu` write a GEMM's input rows: as f16 (the fast GEMM),
    /// or as f32 (`*_w`: the split GEMM).
    half: [F; 2],
    add_bias: F,
    ln_mod: [F; 2],
    resid: F,
    gelu: [F; 2],
    /// FLUX.2's SwiGLU (`fx_swiglu`, `fx_swiglu_w`): the same rows from gate and value halves.
    swiglu: [F; 2],
    qk: F,
    v_scale: F,
    v_planes: F,
    /// By [`Attn`]; null when the device does not give a block its shared memory.
    attn: [F; 2],
    /// The same over heads of 64 (Stable Diffusion 3).
    attn64: [F; 2],
}

/// The session's device buffers.
#[derive(Clone, Copy)]
enum B {
    Const,
    Img,
    Txt,
    H,
    Q,
    K,
    V,
    M,
    Xh,
    A,
    /// The second attention's output (SD 3.5 medium).
    A2,
    Y,
    Qp,
    Kp,
    Vp,
    QpL,
    KpL,
    VpL,
    Vs,
    /// Low-rank rows between a LoRA's down and up projections, and their half inputs.
    Low,
    LowH,
    Fix,
    Flag,
    Out,
    N,
}

/// The stages of a pass's profile.
const STAGES: [&str; 8] = [
    "upload",
    "gemm",
    "attention",
    "qk / v planes",
    "norm + modulation",
    "gelu / halves",
    "residual + bias",
    "download",
];
static STAGE_NS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
static PASSES: AtomicU64 = AtomicU64::new(0);
static PASS_NS: AtomicU64 = AtomicU64::new(0);

/// The passes run so far for `--profile`: their count and time, and with
/// [`crate::gpu::profiling`] the device time per stage (each stage then waits for the device).
pub(super) fn report() -> Option<String> {
    let n = PASSES.load(Relaxed);
    if n == 0 {
        return None;
    }
    let ms = |a: &AtomicU64| a.load(Relaxed) as f64 / 1e6;
    let mut s = format!("flux: {n} whole passes, {:.1} ms each", ms(&PASS_NS) / n as f64);
    if STAGE_NS.iter().any(|a| a.load(Relaxed) != 0) {
        for (name, a) in STAGES.iter().zip(&STAGE_NS) {
            s.push_str(&format!("\n    {name:18} {:9.1} ms a pass", ms(a) / n as f64));
        }
    }
    Some(s)
}

/// Says once per reason why whole passes are not taken.
fn note(why: &str) {
    static SEEN: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());
    let mut s = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if !s.iter().any(|x| x == why) {
        eprintln!("[flux cuda: no whole-pass plan ({why}); running operation by operation]");
        s.push(why.to_string());
    }
}

/// A linear layer of a pass: its kernels, its weights and its bias (an offset into the constants).
#[derive(Clone, Copy)]
struct L {
    k: GgKernels,
    w: Wg,
    n_out: u32,
    n_in: u32,
    bias: usize,
    /// Index in the pass's low-rank pairs, if any.
    side: Option<usize>,
    /// The up projection of a side path adds into the base layer's output.
    add: bool,
}

/// The floats a pass uploads in one copy.
#[derive(Default)]
struct Consts {
    v: Vec<f32>,
    /// The widest layer without a bias (a run of zeros stands in).
    zeros: usize,
    sides: Vec<(L, L)>,
}

impl Consts {
    /// Appends `s` at an even offset.
    fn push(&mut self, s: &[f32]) -> usize {
        let o = self.v.len();
        self.v.extend_from_slice(s);
        if !self.v.len().is_multiple_of(2) {
            self.v.push(0.0);
        }
        o
    }
}

/// A weight's device copy as the GEMM kernels take it: bf16, a ggml block format with device
/// kernels, or `--quant q8|q4`.
fn weight_kernels(be: &CudaBackend, w: &WeightRef, dev: &crate::gpu::DeviceWeight, n_out: usize, n_in: usize) -> Option<(GgKernels, Wg)> {
    let cw = &dev.downcast_ref::<CudaWeightBox>()?.0;
    Some(match w {
        WeightRef::Gguf(_) => Wg::of(cw)?,
        WeightRef::Bf16(v) if v.len() == n_out * n_in => (
            be.gg_kernels(crate::ggml::GgmlType::BF16)?,
            Wg {
                q: cw.data,
                rb: 2 * n_in as u64,
                f: 1.0,
                sr: 1,
                sc: 1,
                ncb: 1,
                ..Wg::default()
            },
        ),
        WeightRef::Q8(_) | WeightRef::Q4(_) => be.quant_wg(w, cw, n_in)?,
        _ => return None,
    })
}

pub(super) struct CudaFlux {
    be: &'static CudaBackend,
    f: Funcs,
    bufs: [(u64, usize); B::N as usize],
}

// SAFETY: the raw pointers are driver handles; every use binds the context, and the session is
// used behind its owner's lock.
unsafe impl Send for CudaFlux {}

impl Drop for CudaFlux {
    fn drop(&mut self) {
        if !self.be.bind() {
            return;
        }
        for b in &self.bufs {
            if b.0 != 0 {
                unsafe { self.be.cu.cuMemFree_v2(b.0) };
            }
        }
    }
}

impl CudaFlux {
    pub(super) fn new(be: &'static CudaBackend) -> Option<Self> {
        if !be.bind() {
            return None;
        }
        let src = format!(
            "#define FLASH_BIAS 1\n{}\n{}",
            include_str!("minimax_h3/cuda.cu"),
            include_str!("cuda_flux.cu")
        );
        let module = match be.cached_module(&src, "flux-{sm}", "flux.cu") {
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
        let flash = |hd: usize| {
            [Attn::Half, Attn::Split].map(|a| {
                let (name, fq, planes) = a.kernel();
                let name = if hd == 64 { format!("{name}64") } else { name.to_string() };
                get(&name)
                    .filter(|&f| unsafe { be.cu.cuFuncSetAttribute(f, MAX_DYNAMIC_SHARED, flash_smem(hd, fq, planes) as c_int) } == 0)
                    .unwrap_or(std::ptr::null_mut())
            })
        };
        let (attn, attn64) = (flash(128), flash(64));
        let f = Funcs {
            half: [get("fx_half")?, get("fx_half_w")?],
            add_bias: get("fx_add_bias")?,
            ln_mod: [get("fx_ln_mod")?, get("fx_ln_mod_w")?],
            resid: get("fx_resid")?,
            gelu: [get("fx_gelu")?, get("fx_gelu_w")?],
            swiglu: [get("fx_swiglu")?, get("fx_swiglu_w")?],
            qk: get("fx_qk")?,
            v_scale: get("v_scale")?,
            v_planes: get("v_planes")?,
            attn,
            attn64,
        };
        Some(Self {
            be,
            f,
            bufs: [(0, 0); B::N as usize],
        })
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

    /// The layer as the GEMM kernels take it; its bias goes into `c`.
    fn lin(&self, l: &Lin, c: &mut Consts) -> Option<L> {
        if l.side.is_some() {
            return None;
        }
        self.base_lin(l, c)
    }

    fn base_lin(&self, l: &Lin, c: &mut Consts) -> Option<L> {
        if l.rot.is_some() || !l.n_in.is_multiple_of(32) || !l.side_gains.is_empty() {
            return None;
        }
        let (k, w) = weight_kernels(self.be, &l.w, l.dev, l.n_out, l.n_in)?;
        let bias = match l.bias {
            Some(b) if b.len() == l.n_out => c.push(b),
            Some(_) => return None,
            None => {
                c.zeros = c.zeros.max(l.n_out);
                usize::MAX
            }
        };
        Some(L {
            k,
            w,
            n_out: l.n_out as u32,
            n_in: l.n_in as u32,
            bias,
            side: None,
            add: false,
        })
    }

    fn flux_lin(&self, l: &Lin, c: &mut Consts) -> Option<L> {
        let mut base = self.base_lin(l, c)?;
        if let Some((down, up)) = &l.side {
            if down.n_in != l.n_in
                || up.n_out != l.n_out
                || down.n_out == 0
                || down.n_out != up.n_in
                || down.bias.is_some()
                || up.bias.is_some()
            {
                return None;
            }
            let down = self.lin(down, c)?;
            let mut up = self.lin(up, c)?;
            up.add = true;
            base.side = Some(c.sides.len());
            c.sides.push((down, up));
        }
        Some(base)
    }

    /// Queues `y[rows][n_out] (+)= x[rows][n_in] W^T`: `x` as input rows `xs` values apart (f32 with
    /// `split`: the split GEMM; else f16: the fast one), rows of
    /// `y` `ys` floats apart.
    #[allow(clippy::too_many_arguments)]
    fn gemm(&self, l: &L, split: bool, xh: u64, xs: usize, rows: usize, y: u64, ys: usize) -> bool {
        let be = self.be;
        let rows = rows as u32;
        if split {
            // f32 rows as pairs of halves against the weights' exact values (`gemmi_K`).
            let p = GemmP {
                x: xh,
                y,
                n_in: l.n_in,
                n_out: l.n_out,
                rows,
                xs: xs as u32,
                ys: ys as u32,
                mode: l.add as u32,
                ..GemmP::default()
            };
            return be.gemm_gg_p(l.k, l.w, p);
        }
        let p = GemmH {
            xh,
            y,
            n_in: l.n_in,
            n_out: l.n_out,
            rows,
            xs: xs as u32,
            ys: ys as u32,
            mode: l.add as u32,
        };
        let (w, fix) = (l.w, self.at(B::Fix));
        if let Some((f, g, threads, bm, bn, shm)) = super::gemmh_stream_k(&l.k, l.n_out, rows, l.n_in, w.rb) {
            be.launch_shm(f, (g, 1, 1), threads, shm, &mut args![w, p, fix])
                && be.launch(l.k.gemmhk_fix, (g, bm * bn / 1024), 256, &mut args![p, fix, bm, bn])
        } else {
            let (f, bm, bn) = super::gemmh_tile(&l.k, l.n_out, rows);
            be.launch(f, (l.n_out.div_ceil(bn), rows.div_ceil(bm)), 256, &mut args![w, p])
        }
    }

    fn run(&mut self, m: &FluxModel, inp: &FluxInput, out: &mut Vec<f32>) -> Result<(), String> {
        let be = self.be;
        let (d, heads, hd) = (m.dim, m.heads, m.head_dim);
        let (ni, nx) = (inp.n_img, inp.n_txt);
        let nt = ni + nx;
        let (nd, ns) = (m.doubles.len(), m.singles.len());
        // The per-operation path was asked for (`gpu::exact`: its GEMMs take the weights' exact
        // values): nothing to say.
        let ctx_emb = m.ctx_emb.as_ref();
        // (`OXINFER_GPU_CHECK=1` compares each device operation with the CPU's: that path too.)
        if crate::gpu::exact() || crate::sd::ops::gpu_check::on() {
            return Err(String::new());
        }
        if hd != 128 || heads * hd != d || ni == 0 || nx == 0 || inp.n_out == 0 || inp.n_out > ni {
            return Err(format!("{heads} heads of {hd} over {ni} + {nx} tokens"));
        }
        // Image rows from `img_split` on take the second modulation set (Qwen-Image-Edit's
        // references).
        let second = inp.img_split < ni;
        if inp.img_split > ni || inp.mods2.len() != if second { 6 * nd * d } else { 0 } {
            return Err("unexpected sizes of the second image modulation".into());
        }
        let (cin, cj, co) = (m.x_emb.n_in, ctx_emb.map_or(d, |l| l.n_in), m.proj_out.n_out);
        if inp.img.len() != ni * cin
            || inp.txt.len() != nx * cj
            || inp.mods.len() != (12 * nd + 3 * ns + 2) * d
            || inp.cos.len() != nt * hd / 2
            || inp.sin.len() != nt * hd / 2
            || inp.mask.is_some_and(|k| k.len() != nt)
        {
            return Err("unexpected input sizes".into());
        }
        // The products' operands: pairs of halves unless half precision was asked for.
        let split = match m.inputs {
            Some(InputPrecision::Half) => false,
            Some(InputPrecision::Split) => true,
            None => !std::env::var("OXINFER_FLUX_INPUTS").is_ok_and(|v| v == "half"),
        };
        let attn = if m.half_attention && !split { Attn::Half } else { Attn::Split };
        let f_attn = self.f.attn[attn as usize];
        if f_attn.is_null() || !be.bind() {
            return Err("the device gives the attention kernel no shared memory".into());
        }
        let (_, fq, planes) = attn.kernel();
        // Bytes per value of a GEMM's input rows.
        let esz = if split { 4 } else { 2 };

        // The constants: modulations, rotary tables, the mask, norm weights and biases.
        let mut c = Consts::default();
        let mods = c.push(inp.mods);
        let mods2 = c.push(inp.mods2);
        let (cos, sin) = (c.push(inp.cos), c.push(inp.sin));
        let mask = inp.mask.map(|k| c.push(k));
        let no = "a layer has no device kernels (its format, a LoRA or a rotation)".to_string();
        let lin = |l: &Lin, c: &mut Consts| self.flux_lin(l, c).ok_or_else(|| no.clone());
        let x_emb = lin(&m.x_emb, &mut c)?;
        let c_emb = match ctx_emb {
            Some(l) => Some(lin(l, &mut c)?),
            None => None,
        };
        let proj = lin(&m.proj_out, &mut c)?;
        struct Dbl {
            // image, text
            qkv: [[L; 3]; 2],
            norms: [[usize; 2]; 2],
            out: [L; 2],
            mlp: [[L; 2]; 2],
        }
        struct Sgl {
            qkv: [L; 3],
            mlp: L,
            norms: [usize; 2],
            out: L,
        }
        let mut doubles = Vec::with_capacity(nd);
        for b in &m.doubles {
            if b.norms.iter().any(|w| w.len() != hd) {
                return Err("QK norm weights that are not one head wide".into());
            }
            let three = |l: &[Lin; 3], c: &mut Consts| -> Result<[L; 3], String> { Ok([lin(&l[0], c)?, lin(&l[1], c)?, lin(&l[2], c)?]) };
            let qkv = [three(&b.img_qkv, &mut c)?, three(&b.txt_qkv, &mut c)?];
            doubles.push(Dbl {
                qkv,
                norms: [[c.push(b.norms[0]), c.push(b.norms[1])], [c.push(b.norms[2]), c.push(b.norms[3])]],
                out: [lin(&b.img_out, &mut c)?, lin(&b.txt_out, &mut c)?],
                mlp: [
                    [lin(&b.img_mlp[0], &mut c)?, lin(&b.img_mlp[1], &mut c)?],
                    [lin(&b.txt_mlp[0], &mut c)?, lin(&b.txt_mlp[1], &mut c)?],
                ],
            });
        }
        let mut singles = Vec::with_capacity(ns);
        for b in &m.singles {
            if b.norms.iter().any(|w| w.len() != hd) {
                return Err("QK norm weights that are not one head wide".into());
            }
            singles.push(Sgl {
                qkv: [lin(&b.qkv[0], &mut c)?, lin(&b.qkv[1], &mut c)?, lin(&b.qkv[2], &mut c)?],
                mlp: lin(&b.mlp, &mut c)?,
                norms: [c.push(b.norms[0]), c.push(b.norms[1])],
                out: lin(&b.out, &mut c)?,
            });
        }
        let zeros = c.v.len();
        c.v.resize(zeros + c.zeros.next_multiple_of(2), 0.0);
        // The layers' shapes as the blocks use them.
        let du = d as u32;
        let wide = |l: &L, n_in: usize, n_out: usize| l.n_in as usize == n_in && l.n_out as usize == n_out;
        // The width an MLP's activation leaves of its first layer's `n` outputs (SwiGLU: half).
        let swiglu = m.swiglu;
        let act_w = |n: u32| if swiglu { n / 2 } else { n };
        let mut dm = 0usize;
        let mut ok = x_emb.n_out == du && c_emb.is_none_or(|l| l.n_out == du) && proj.n_in == du;
        for b in &doubles {
            for s in 0..2 {
                ok &= b.qkv[s].iter().all(|l| wide(l, d, d)) && wide(&b.out[s], d, d);
                ok &= b.mlp[s][0].n_in == du && b.mlp[s][1].n_out == du && act_w(b.mlp[s][0].n_out) == b.mlp[s][1].n_in;
                ok &= !swiglu || b.mlp[s][0].n_out.is_multiple_of(4);
                dm = dm.max(b.mlp[s][0].n_out as usize);
            }
        }
        for b in &singles {
            ok &= b.qkv.iter().all(|l| wide(l, d, d)) && b.mlp.n_in == du && wide(&b.out, d + act_w(b.mlp.n_out) as usize, d);
            ok &= !swiglu || b.mlp.n_out.is_multiple_of(4);
            dm = dm.max(b.mlp.n_out as usize);
        }
        if !ok || !dm.is_multiple_of(2) {
            return Err("unexpected layer shapes".into());
        }

        // Buffers.
        let nk = nt.next_multiple_of(64);
        let xw = (d + dm).max(cin).max(cj);
        let plane = heads * nt * (hd / 2) * 4;
        let vplane = heads * hd * (nk / 2) * 4;
        let low = nt * c.sides.iter().map(|(dn, _)| dn.n_out as usize).max().unwrap_or(0);
        let need = [
            (B::Const, c.v.len() * 4),
            (B::Img, ni * cin * 4),
            (B::Txt, if c_emb.is_some() { nx * cj * 4 } else { 0 }),
            (B::H, nt * d * 4),
            (B::Q, nt * d * 4),
            (B::K, nt * d * 4),
            (B::V, nt * d * 4),
            (B::M, nt * dm * 4),
            (B::Xh, nt * xw * esz),
            (B::A, nt * d * 4),
            (B::Y, nt * d * 4),
            (B::Qp, plane),
            (B::Kp, plane),
            (B::Vp, vplane),
            (B::QpL, if planes == 2 { plane } else { 0 }),
            (B::KpL, if planes == 2 { plane } else { 0 }),
            (B::VpL, if planes == 2 { vplane } else { 0 }),
            (B::Vs, heads * 4),
            (B::Low, low * 4),
            (B::LowH, if split { 0 } else { low * 2 }),
            (B::Fix, super::gemmh_fix_floats() * 4),
            (B::Flag, 4),
            (B::Out, inp.n_out * co * 4),
        ];
        for (b, bytes) in need {
            if bytes != 0 && !self.ensure(b, bytes) {
                return Err(format!(
                    "no device memory for the activations of {nt} tokens ({} MB)",
                    need.iter().map(|n| n.1).sum::<usize>() >> 20
                ));
            }
        }
        let f = &self.f;
        let at = |b: B| self.at(b);
        let cst = at(B::Const);
        let cf = |off: usize| cst + 4 * off as u64;
        let bias = |l: &L| cf(if l.bias == usize::MAX { zeros } else { l.bias });
        let fail = || "a kernel launch or a copy failed".to_string();

        // The profile: with it on, each stage waits for the device.
        let prof = crate::gpu::profiling();
        let mut tl = Instant::now();
        let mut mark = |stage: usize| {
            if prof {
                unsafe { be.cu.cuCtxSynchronize() };
                STAGE_NS[stage].fetch_add(tl.elapsed().as_nanos() as u64, Relaxed);
                tl = Instant::now();
            }
        };
        let t0 = Instant::now();
        // Text tokens without an embedder are the text rows as they come.
        let txt_at = if c_emb.is_some() { at(B::Txt) } else { at(B::H) };
        if !(be.htod(cst, &c.v) && be.htod(at(B::Img), inp.img) && be.htod(txt_at, inp.txt) && be.htod(at(B::Flag), &[0u32])) {
            return Err(fail());
        }
        mark(0);

        let flag = at(B::Flag);
        let (h, xh, y) = (at(B::H), at(B::Xh), at(B::Y));
        let row = |r: usize, w: usize| (r * w * 4) as u64;
        let hrow = |r: usize, w: usize| (r * w * esz) as u64;
        let ew = |n: usize| (n.div_ceil(256)) as u32;
        // rows of floats -> f16 rows
        let half = |x: u64, xs: usize, n: usize, rows: usize, to: u64, hs: usize| {
            be.launch(
                f.half[split as usize],
                (ew(n / 2), rows as u32),
                256,
                &mut args![x, xs as u64, n as u32, to, hs as u64, flag],
            )
        };
        let gemm = |l: &L, x: u64, xs: usize, rows: usize, y: u64, ys: usize| {
            if !self.gemm(l, split, x, xs, rows, y, ys) {
                return false;
            }
            let Some(i) = l.side else { return true };
            let (down, up) = &c.sides[i];
            let rank = down.n_out as usize;
            // Keep the same input strides as the main GEMM (single blocks concatenate
            // attention and MLP). Check the low-rank activations' range in both modes.
            let u = at(B::Low);
            let uh = if split { u } else { at(B::LowH) };
            self.gemm(down, split, x, xs, rows, u, rank)
                && half(u, rank, rank, rows, uh, rank)
                && self.gemm(up, split, uh, rank, rows, y, ys)
        };
        let add_bias = |yy: u64, ys: usize, b: u64, n: usize, rows: usize| {
            be.launch(f.add_bias, (ew(n), rows as u32), 256, &mut args![yy, ys as u64, b, n as u32])
        };
        // layer norm of `rows` rows of H from `r0`, modulated, into the f16 rows from `r0`
        let ln_mod = |r0: usize, rows: usize, scale: u64, shift: u64| {
            let (x, to) = (h + row(r0, d), xh + hrow(r0, d));
            be.launch(
                f.ln_mod[split as usize],
                (rows as u32, 1),
                256,
                &mut args![x, du, scale, shift, 1e-6f32, to, d as u64, flag],
            )
        };
        let resid = |r0: usize, rows: usize, b: u64, gate: u64| {
            let (x, yy) = (h + row(r0, d), y + row(r0, d));
            be.launch(f.resid, (ew(d), rows as u32), 256, &mut args![x, yy, b, gate, du])
        };
        // The MLP's activation of `rows` rows of `n` floats at `x` (the first layer's outputs,
        // `b` its bias) as input rows `hs` values apart; SwiGLU writes `n / 2` values a row.
        let gelu = |x: u64, n: usize, b: u64, rows: usize, to: u64, hs: usize| {
            let (k, w) = if swiglu {
                (f.swiglu[split as usize], n / 2)
            } else {
                (f.gelu[split as usize], n)
            };
            be.launch(
                k,
                (ew(w / 2), rows as u32),
                256,
                &mut args![x, n as u64, b, w as u32, to, hs as u64, flag],
            )
        };
        let lo = |b: B| if planes == 2 { at(b) } else { 0u64 };
        // queries or keys of `rows` rows from `r0` of `src` into the planes
        let qk = |src: u64, r0: usize, rows: usize, b: u64, w: u64, hi: u64, lo: u64| {
            let s = src + row(r0, d);
            be.launch(
                f.qk,
                (rows as u32, heads as u32),
                32,
                &mut args![
                    s,
                    d as u64,
                    b,
                    w,
                    cf(cos),
                    cf(sin),
                    hd as u32,
                    nt as u32,
                    r0 as u32,
                    1e-6f32,
                    hi,
                    lo
                ],
            )
        };
        // the attention over the planes into A, after the values' planes
        let attend = || {
            let v = at(B::V);
            let p = AttP {
                qh: at(B::Qp),
                ql: lo(B::QpL),
                kh: at(B::Kp),
                kl: lo(B::KpL),
                vh: at(B::Vp),
                vl: lo(B::VpL),
                vs: at(B::Vs),
                out: at(B::A),
                os: d as u64,
                n: nt as u32,
                nk: nk as u32,
                scale: 1.0 / (hd as f32).sqrt(),
                pad: 0,
                qb: mask.map_or(0, cf),
                kb: mask.map_or(0, cf),
            };
            be.launch(
                f.v_scale,
                (heads as u32, 1),
                256,
                &mut args![v, d as u64, 0u32, hd as u32, hd as u32, nt as u32, p.vs],
            ) && be.launch(
                f.v_planes,
                (ew(nk / 2), (heads * hd) as u32),
                256,
                &mut args![v, d as u64, 0u32, hd as u32, hd as u32, nt as u32, nk as u32, p.vs, p.vh, p.vl],
            ) && be.launch_shm(
                f_attn,
                (nt.div_ceil(fq) as u32, heads as u32, 1),
                4 * fq as u32,
                flash_smem(hd, fq, planes),
                &mut args![p],
            )
        };

        // The embeddings: image rows after the text rows.
        let mut ok = half(at(B::Img), cin, cin, ni, xh, cin)
            && gemm(&x_emb, xh, cin, ni, h + row(nx, d), d)
            && add_bias(h + row(nx, d), d, bias(&x_emb), d, ni);
        if let Some(c_emb) = &c_emb {
            ok = ok && half(at(B::Txt), cj, cj, nx, xh, cj) && gemm(c_emb, xh, cj, nx, h, d) && add_bias(h, d, bias(c_emb), d, nx);
        }
        mark(1);
        // (first row, rows) of the image and of the text stream
        let streams = [(nx, ni), (0, nx)];
        // The same in runs of rows under one modulation set (first row, rows, the second set).
        let img_runs = [(nx, inp.img_split, false), (nx + inp.img_split, ni - inp.img_split, true)];
        let runs: [&[(usize, usize, bool)]; 2] = [
            if second {
                &img_runs[(inp.img_split == 0) as usize..]
            } else {
                &img_runs[..1]
            },
            &[(0, nx, false)],
        ];
        let (qb, kb, vb, mb, ab) = (at(B::Q), at(B::K), at(B::V), at(B::M), at(B::A));
        for (i, b) in doubles.iter().enumerate() {
            if !ok {
                break;
            }
            // Per stream: shift, scale, gate of the attention, then of the MLP.
            let mo = |s: usize, j: usize, second: bool| {
                cf(if second {
                    mods2 + (i * 6 + j) * d
                } else {
                    mods + (i * 12 + s * 6 + j) * d
                })
            };
            for (s, rs) in runs.iter().enumerate() {
                for &(r0, rows, sec) in rs.iter() {
                    ok &= ln_mod(r0, rows, mo(s, 1, sec), mo(s, 0, sec));
                }
            }
            mark(4);
            for (s, &(r0, rows)) in streams.iter().enumerate() {
                for (j, to) in [qb, kb, vb].into_iter().enumerate() {
                    ok &= gemm(&b.qkv[s][j], xh + hrow(r0, d), d, rows, to + row(r0, d), d);
                }
            }
            mark(1);
            for (s, &(r0, rows)) in streams.iter().enumerate() {
                ok &= qk(qb, r0, rows, bias(&b.qkv[s][0]), cf(b.norms[s][0]), at(B::Qp), lo(B::QpL))
                    && qk(kb, r0, rows, bias(&b.qkv[s][1]), cf(b.norms[s][1]), at(B::Kp), lo(B::KpL))
                    && add_bias(vb + row(r0, d), d, bias(&b.qkv[s][2]), d, rows);
            }
            mark(3);
            ok &= attend();
            mark(2);
            ok &= half(ab, d, d, nt, xh, d);
            mark(5);
            for (s, &(r0, rows)) in streams.iter().enumerate() {
                ok &= gemm(&b.out[s], xh + hrow(r0, d), d, rows, y + row(r0, d), d);
            }
            mark(1);
            for (s, rs) in runs.iter().enumerate() {
                for &(r0, rows, sec) in rs.iter() {
                    ok &= resid(r0, rows, bias(&b.out[s]), mo(s, 2, sec));
                }
            }
            mark(6);
            // The MLPs: each stream's rows from the buffers' start.
            for (s, &(r0, rows)) in streams.iter().enumerate() {
                let (up, down) = (&b.mlp[s][0], &b.mlp[s][1]);
                let w = up.n_out as usize;
                for &(p0, pr, sec) in runs[s].iter() {
                    ok &= ln_mod(p0, pr, mo(s, 4, sec), mo(s, 3, sec));
                }
                mark(4);
                ok &= gemm(up, xh + hrow(r0, d), d, rows, mb, w);
                mark(1);
                ok &= gelu(mb, w, bias(up), rows, xh, act_w(up.n_out) as usize);
                mark(5);
                ok &= gemm(down, xh, act_w(up.n_out) as usize, rows, y + row(r0, d), d);
                mark(1);
                for &(p0, pr, sec) in runs[s].iter() {
                    ok &= resid(p0, pr, bias(down), mo(s, 5, sec));
                }
                mark(6);
            }
        }
        for (i, b) in singles.iter().enumerate() {
            if !ok {
                break;
            }
            let mo = |j: usize| cf(mods + (12 * nd + 3 * i + j) * d);
            let (w, wa) = (b.mlp.n_out as usize, act_w(b.mlp.n_out) as usize);
            ok &= ln_mod(0, nt, mo(1), mo(0));
            mark(4);
            for (j, to) in [qb, kb, vb].into_iter().enumerate() {
                ok &= gemm(&b.qkv[j], xh, d, nt, to, d);
            }
            ok &= gemm(&b.mlp, xh, d, nt, mb, w);
            mark(1);
            ok &= qk(qb, 0, nt, bias(&b.qkv[0]), cf(b.norms[0]), at(B::Qp), lo(B::QpL))
                && qk(kb, 0, nt, bias(&b.qkv[1]), cf(b.norms[1]), at(B::Kp), lo(B::KpL))
                && add_bias(vb, d, bias(&b.qkv[2]), d, nt);
            mark(3);
            ok &= attend();
            mark(2);
            // [attention | gelu(mlp)] rows.
            ok &= half(ab, d, d, nt, xh, d + wa) && gelu(mb, w, bias(&b.mlp), nt, xh + hrow(1, d), d + wa);
            mark(5);
            ok &= gemm(&b.out, xh, d + wa, nt, y, d);
            mark(1);
            ok &= resid(0, nt, bias(&b.out), mo(2));
            mark(6);
        }
        // The head over the leading image tokens: (scale, shift).
        let mh = mods + (12 * nd + 3 * ns) * d;
        let ob = at(B::Out);
        ok = ok
            && ln_mod(nx, inp.n_out, cf(mh), cf(mh + d))
            && gemm(&proj, xh + hrow(nx, d), d, inp.n_out, ob, co)
            && add_bias(ob, co, bias(&proj), co, inp.n_out);
        mark(1);
        if !ok {
            unsafe { be.cu.cuCtxSynchronize() };
            return Err(fail());
        }
        out.clear();
        out.resize(inp.n_out * co, 0.0);
        let mut over = [0u32];
        if !be.dtoh(out, ob) || unsafe { be.cu.cuMemcpyDtoH_v2(over.as_mut_ptr() as *mut c_void, flag, 4) } != 0 {
            return Err(fail());
        }
        mark(7);
        if over[0] != 0 {
            return Err("an activation is outside float16's range".into());
        }
        PASSES.fetch_add(1, Relaxed);
        PASS_NS.fetch_add(t0.elapsed().as_nanos() as u64, Relaxed);
        Ok(())
    }
}

#[path = "cuda_sd3.rs"]
mod sd3;

#[path = "cuda_unet.rs"]
pub(super) mod unet;

#[path = "cuda_cohere.rs"]
pub(super) mod cohere;

#[path = "cuda_ltx.rs"]
pub(super) mod ltx;

#[path = "cuda_magi2.rs"]
pub(super) mod magi2;

#[cfg(test)]
#[path = "cuda_flux_tests.rs"]
mod tests;

impl FluxSession for CudaFlux {
    fn forward(&mut self, m: &FluxModel, inp: &FluxInput, out: &mut Vec<f32>) -> bool {
        match self.run(m, inp, out) {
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
