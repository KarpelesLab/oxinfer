//! LoRA training of the dense Qwen3.5 / 3.6 / 3.8 models on CUDA, and of the dense Qwen3 and
//! Llama 3 models (layers of attention and MLP only): the passes of
//! [`crate::lora_train::qwen35::Hybrid`] (and [`crate::lora_train::Trainer`]) with every
//! activation in device memory, kernels in
//! `lora_train_cuda.cu` (compiled by NVRTC on first use, cached as the backend's other modules).
//!
//! What runs on the device, per episode: the forward pass (RMSNorm, the frozen projections, the
//! adapters' `B (A x)`, the causal convolution and SiLU, the L2-normalized queries and keys,
//! `beta` and the decay, the gated delta rule, the gated norm, gated attention with partial RoPE
//! and per-head norms, the SiLU MLP), the head's loss and its gradient over the completion
//! tokens, and the backward through all of it down to the lowest adapted layer: the frozen
//! projections transposed (`W^T g` read from the weights as stored, no transposed copy), the
//! adapters' products, the norms, SwiGLU, the attention (FlashAttention-2's two passes: per
//! query, then per key), and the delta rule (its states kept every [`CHUNK`] tokens and rebuilt
//! a chunk at a time, as on the CPU). The host looks up the token embeddings and sums the loss.
//! [`DeviceAdapter`] keeps an adapter, its gradients and AdamW's moments on the device, so a
//! training step (gradient-norm clipping and the update) runs there too.
//!
//! Memory, as on the CPU: the forward keeps the residual entering each layer from the lowest
//! adapted one and, when they fit in device memory, each layer's records for the backward; else
//! the backward runs each layer again from its input (`OXINFER_TRAIN_RECORD_GB` sets the budget).
//!
//! Precision. The frozen products run on the tensor cores with bf16 weights (as stored for a bf16
//! checkpoint; for `--quant q8` / `q4` and GGUF the dequantized values rounded to bf16, in a
//! device copy of their own: the CPU trainer's transposed copy, so the gradient is the same
//! straight-through estimate, and the forward uses those values too) and the f32 activations
//! split into two bf16 halves (`hi + lo`, about 16 bits), each 32-wide step's products summed in
//! f32. Everything else is f32 (the head's softmax sums in f64). Each reduction runs in a fixed
//! order, so a pass gives the same bits every time on a given GPU; how far they are from the CPU
//! trainer's is in docs/learning.md.

use super::{CudaBackend, CudaWeightBox};
use crate::lora_train::{Adapter, Episode, Grads, KeptOptimizer, Objective, Passes};
use crate::model::{Lin, Weight};
use crate::qwen::{Ffn, Mixer, QwenModel};
use anyhow::{Result, bail};
use std::cell::RefCell;
use std::ffi::{CString, c_void};

macro_rules! args {
    ($($v:expr),* $(,)?) => { [$( &$v as *const _ as *mut c_void ),*] };
}

type F = *mut c_void;

// The targets' slots, as `lora_train::QWEN35_TARGETS` orders them.
const Q: usize = 0;
const K: usize = 1;
const V: usize = 2;
const O: usize = 3;
const GATE: usize = 4;
const UP: usize = 5;
const DOWN: usize = 6;
const GDN_QKV: usize = 7;
const GDN_Z: usize = 8;
const GDN_B: usize = 9;
const GDN_A: usize = 10;
const GDN_OUT: usize = 11;
const SLOTS: usize = 12;

/// Tokens between the delta rule states the forward keeps for the backward.
const CHUNK: usize = 64;
/// Rows of logits the head computes at a time.
const HEAD_ROWS: usize = 128;
/// The delta rule's head size the kernels are written for.
const GD: usize = 128;
/// Blocks a head's state is split into, by columns (`GG` in `lora_train_cuda.cu`).
const GG: usize = 4;

/// `GemmB` of `lora_train_cuda.cu`.
#[repr(C)]
#[derive(Clone, Copy)]
struct GemmB {
    x: u64,
    w: u64,
    y: u64,
    m: u32,
    n: u32,
    k: u32,
    ldx: u32,
    ldw: u32,
    ldy: u32,
    add: u32,
    kchunk: u32,
}

/// `SgP`.
#[repr(C)]
#[derive(Clone, Copy)]
struct SgP {
    a: u64,
    b: u64,
    c: u64,
    m: u32,
    n: u32,
    k: u32,
    lda: u32,
    ldb: u32,
    ldc: u32,
    ta: u32,
    tb: u32,
    add: u32,
    alpha: f32,
}

/// `GdnP`.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct GdnP {
    qn: u64,
    kn: u64,
    c: u64,
    beta: u64,
    decay: u64,
    out: u64,
    states: u64,
    go: u64,
    scr: u64,
    gqn: u64,
    gkn: u64,
    gc: u64,
    gbp: u64,
    gdp: u64,
    t: u32,
    nk: u32,
    nv: u32,
    cd: u32,
    ch: u32,
}

/// `HeadP`.
#[repr(C)]
#[derive(Clone, Copy)]
struct HeadP {
    src: u64,
    dst: u64,
    w: u64,
    cs: u64,
    sn: u64,
    nh: u32,
    hd: u32,
    ss: u32,
    hs: u32,
    half: u32,
    il: u32,
    eps: f32,
    scale: f32,
}

/// `AttP`.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct AttP {
    q: u64,
    k: u64,
    v: u64,
    out: u64,
    stats: u64,
    ga: u64,
    gq: u64,
    dd: u64,
    gk: u64,
    gv: u64,
    t: u32,
    nh: u32,
    nkv: u32,
    hd: u32,
}

#[derive(Clone, Copy)]
struct Kern {
    gemm_nt: F,
    gemm_nn: F,
    gemm_red: F,
    sgemm: F,
    rms_fwd: F,
    rms_back: F,
    silu_mul: F,
    swiglu_back: F,
    conv_fwd: F,
    silu_back: F,
    conv_back: F,
    prep_qk: F,
    prep_ab: F,
    gdn_fwd: F,
    gdn_back: F,
    ab_back: F,
    prep_back: F,
    gnorm_fwd: F,
    gnorm_back: F,
    head_fwd: F,
    head_back: F,
    attn_fwd: F,
    attn_back_q: F,
    attn_back_kv: F,
    attn_fwd_t: F,
    attn_dd: F,
    attn_back_q_t: F,
    attn_back_kv_t: F,
    gate_fwd: F,
    gate_back: F,
    tok_loss: F,
    sumsq: F,
    adamw: F,
}

impl Kern {
    fn load(be: &CudaBackend) -> Result<Self> {
        let module = be.cached_module(include_str!("lora_train_cuda.cu"), "lora-train-{sm}", "lora_train.cu")?;
        let get = |name: &str| -> Result<F> {
            let c = CString::new(name)?;
            let mut f = std::ptr::null_mut();
            if unsafe { be.cu.cuModuleGetFunction(&mut f, module, c.as_ptr()) } != 0 {
                bail!("lora_train_cuda.cu: no kernel {name}");
            }
            prof::name(f, name);
            Ok(f)
        };
        Ok(Self {
            gemm_nt: get("gemm_nt")?,
            gemm_nn: get("gemm_nn")?,
            gemm_red: get("gemm_red")?,
            sgemm: get("sgemm")?,
            rms_fwd: get("rms_fwd")?,
            rms_back: get("rms_back")?,
            silu_mul: get("silu_mul")?,
            swiglu_back: get("swiglu_back")?,
            conv_fwd: get("conv_fwd")?,
            silu_back: get("silu_back")?,
            conv_back: get("conv_back")?,
            prep_qk: get("gdn_prep_qk")?,
            prep_ab: get("gdn_prep_ab")?,
            gdn_fwd: get("gdn_fwd")?,
            gdn_back: get("gdn_back")?,
            ab_back: get("gdn_ab_back")?,
            prep_back: get("gdn_prep_back")?,
            gnorm_fwd: get("gnorm_fwd")?,
            gnorm_back: get("gnorm_back")?,
            head_fwd: get("head_fwd")?,
            head_back: get("head_back")?,
            attn_fwd: get("attn_fwd")?,
            attn_back_q: get("attn_back_q")?,
            attn_back_kv: get("attn_back_kv")?,
            attn_fwd_t: get("attn_fwd_t")?,
            attn_dd: get("attn_dd")?,
            attn_back_q_t: get("attn_back_q_t")?,
            attn_back_kv_t: get("attn_back_kv_t")?,
            gate_fwd: get("gate_fwd")?,
            gate_back: get("gate_back")?,
            tok_loss: get("tok_loss")?,
            sumsq: get("sumsq")?,
            adamw: get("adamw")?,
        })
    }
}

/// Device memory handed out in stack order within an episode ([`Arena::mark`] /
/// [`Arena::release`]), from blocks kept between episodes.
#[derive(Default)]
struct Arena {
    blocks: Vec<(u64, usize)>,
    cur: usize,
    off: usize,
}

impl Arena {
    const BLOCK: usize = 256 << 20;

    fn alloc(&mut self, be: &CudaBackend, bytes: usize) -> Result<u64> {
        let bytes = bytes.max(1).next_multiple_of(256);
        loop {
            if let Some(&(p, cap)) = self.blocks.get(self.cur) {
                if self.off + bytes <= cap {
                    let at = p + self.off as u64;
                    self.off += bytes;
                    return Ok(at);
                }
                if self.cur + 1 < self.blocks.len() {
                    self.cur += 1;
                    self.off = 0;
                    continue;
                }
            }
            let cap = bytes.max(Self::BLOCK);
            let mut p = 0u64;
            if unsafe { be.cu.cuMemAlloc_v2(&mut p, cap) } != 0 {
                bail!(
                    "CUDA training: out of device memory ({:.2} GB more asked for, {:.2} GB held)",
                    cap as f64 / 1e9,
                    self.held() as f64 / 1e9
                );
            }
            self.blocks.push((p, cap));
            self.cur = self.blocks.len() - 1;
            self.off = 0;
        }
    }

    fn mark(&self) -> (usize, usize) {
        (self.cur, self.off)
    }

    fn release(&mut self, m: (usize, usize)) {
        (self.cur, self.off) = m;
    }

    fn held(&self) -> usize {
        self.blocks.iter().map(|b| b.1).sum()
    }

    fn free(&mut self, be: &CudaBackend) {
        for (p, _) in self.blocks.drain(..) {
            unsafe { be.cu.cuMemFree_v2(p) };
        }
        (self.cur, self.off) = (0, 0);
    }
}

/// A frozen weight on the device: bf16 `[n_out, n_in]`.
#[derive(Clone, Copy)]
struct W {
    p: u64,
    n_out: usize,
    n_in: usize,
}

enum DMix {
    Attn {
        q: W,
        k: W,
        v: W,
        o: W,
        /// Per-head norm weights (0: none).
        q_norm: u64,
        k_norm: u64,
    },
    Gdn {
        qkv: W,
        z: W,
        b: W,
        a: W,
        out: W,
        conv_w: u64,
        coef: u64,
        dtb: u64,
        norm_w: u64,
    },
}

struct DLayer {
    ln_in: u64,
    ln_post: u64,
    mix: DMix,
    gate: W,
    up: W,
    down: W,
}

/// What the backward of a layer reads (device buffers; 0 where the layer has none).
#[derive(Default)]
struct Rec {
    /// The arena's mark before this record.
    mark: (usize, usize),
    hn: u64,
    x_mid: u64,
    hn2: u64,
    g: u64,
    u: u64,
    act: u64,
    lora_u: [u64; SLOTS],
    // Attention.
    qg: u64,
    kraw: u64,
    q: u64,
    kn: u64,
    v: u64,
    att_pre: u64,
    att: u64,
    stats: u64,
    // Gated DeltaNet.
    qkv: u64,
    pre: u64,
    c: u64,
    z: u64,
    b: u64,
    a: u64,
    qn: u64,
    kq: u64,
    beta: u64,
    decay: u64,
    o: u64,
    o_n: u64,
    states: u64,
}

/// One module of a [`DeviceAdapter`]: offsets (in floats) of `A` and `B^T` in its buffers.
#[derive(Clone, Copy)]
struct DMod {
    a: usize,
    bt: usize,
    n_in: usize,
    n_out: usize,
}

/// An adapter on the device, with its gradients and AdamW's moments: the parameters of every
/// module in one buffer (each module's `A`, then its `B^T`), the gradients and the moments in
/// buffers of the same layout. Made by [`CudaHybrid::upload`].
pub struct DeviceAdapter {
    be: &'static CudaBackend,
    k: Kern,
    /// Parameters, gradients, first and second moments (`4 n` floats).
    buf: u64,
    n: usize,
    rank: usize,
    scale: f32,
    first: usize,
    mods: Vec<DMod>,
    index: Vec<[Option<usize>; SLOTS]>,
    step: u32,
}

impl Drop for DeviceAdapter {
    fn drop(&mut self) {
        if self.be.bind() {
            unsafe { self.be.cu.cuMemFree_v2(self.buf) };
        }
    }
}

impl DeviceAdapter {
    fn par(&self) -> u64 {
        self.buf
    }
    fn grad(&self) -> u64 {
        self.buf + 4 * self.n as u64
    }
    fn module(&self, l: usize, slot: usize) -> Option<DMod> {
        self.index.get(l).and_then(|i| i[slot]).map(|i| self.mods[i])
    }

    /// Trainable parameters.
    pub fn params(&self) -> usize {
        self.n
    }

    /// The lowest adapted layer.
    pub fn first_layer(&self) -> usize {
        self.first
    }

    fn same_layout(&self, ad: &Adapter) -> bool {
        self.rank == ad.rank
            && self.mods.len() == ad.mods.len()
            && self.mods.iter().zip(&ad.mods).all(|(d, m)| d.n_in == m.n_in && d.n_out == m.n_out)
            && ad.mods.iter().enumerate().all(|(i, m)| self.index[m.layer][m.slot] == Some(i))
    }

    /// Writes `ad`'s matrices (of this layout) into the parameters.
    fn put(&mut self, ad: &Adapter) -> Result<()> {
        let mut flat = Vec::with_capacity(self.n);
        for m in &ad.mods {
            flat.extend_from_slice(&m.a);
            flat.extend_from_slice(&m.bt);
        }
        if !self.be.bind() || !self.be.htod(self.par(), &flat) {
            bail!("CUDA training: the adapter's upload failed");
        }
        self.scale = ad.scale();
        Ok(())
    }

    fn zero_grads(&self) -> Result<()> {
        if unsafe { self.be.cu.cuMemsetD8_v2(self.grad(), 0, 4 * self.n) } != 0 {
            bail!("CUDA training: cuMemset failed");
        }
        Ok(())
    }

    fn read(&self, at: u64) -> Result<Vec<f32>> {
        let mut v = vec![0f32; self.n];
        if !self.be.bind() || !self.be.dtoh(&mut v, at) {
            bail!("CUDA training: a copy from the device failed");
        }
        Ok(v)
    }

    /// The gradients accumulated since the last step, in [`Adapter::zero_grads`]' layout.
    pub fn grads(&self) -> Result<Grads> {
        let v = self.read(self.grad())?;
        Ok(self
            .mods
            .iter()
            .map(|m| (v[m.a..m.bt].to_vec(), v[m.bt..m.bt + self.rank * m.n_out].to_vec()))
            .collect())
    }

    /// Copies the parameters into `ad` (an adapter of this layout, as given to
    /// [`CudaHybrid::upload`]).
    pub fn download(&self, ad: &mut Adapter) -> Result<()> {
        if !self.same_layout(ad) {
            bail!("the adapter is not of the device adapter's layout");
        }
        let v = self.read(self.par())?;
        for (d, m) in self.mods.iter().zip(ad.mods.iter_mut()) {
            m.a.copy_from_slice(&v[d.a..d.bt]);
            m.bt.copy_from_slice(&v[d.bt..d.bt + self.rank * d.n_out]);
        }
        Ok(())
    }

    /// One optimizer step on the device, as [`crate::lora_train::clip_grads`] then
    /// [`crate::lora_train::AdamW::step`] do on the host: the gradients scaled down to norm
    /// `clip` when larger (0: no clipping), then AdamW with learning rate `lr` and weight decay
    /// `weight_decay`; the gradients are zeroed after. Returns their norm before clipping.
    pub fn step(&mut self, lr: f32, weight_decay: f32, clip: f32) -> Result<f32> {
        let be = self.be;
        if !be.bind() {
            bail!("cuCtxSetCurrent failed");
        }
        const PARTS: usize = 256;
        let mut part = 0u64;
        if unsafe { be.cu.cuMemAlloc_v2(&mut part, PARTS * 8) } != 0 {
            bail!("CUDA training: out of device memory");
        }
        let (g, n) = (self.grad(), self.n as u64);
        let ok = be.launch(self.k.sumsq, (PARTS as u32, 1), 256, &mut args![g, n, part]);
        let mut sums = [0f64; PARTS];
        let copied = ok && unsafe { be.cu.cuMemcpyDtoH_v2(sums.as_mut_ptr() as *mut c_void, part, PARTS * 8) } == 0;
        unsafe { be.cu.cuMemFree_v2(part) };
        if !copied {
            bail!("CUDA training: the gradient norm failed");
        }
        let norm = sums.iter().sum::<f64>().sqrt() as f32;
        let gs = if clip > 0.0 && norm > clip { clip / (norm + 1e-6) } else { 1.0 };
        self.step += 1;
        let c1 = 1.0 - 0.9f32.powi(self.step as i32);
        let c2 = (1.0 - 0.999f32.powi(self.step as i32)).sqrt();
        let (p, m, v) = (self.par(), self.buf + 8 * n, self.buf + 12 * n);
        let blocks = n.div_ceil(256) as u32;
        if !be.launch(
            self.k.adamw,
            (blocks, 1),
            256,
            &mut args![p, g, m, v, n, lr, weight_decay, c1, c2, gs],
        ) {
            bail!("CUDA training: the optimizer step failed");
        }
        self.zero_grads()?;
        Ok(norm)
    }
}

/// The forward and backward passes of a dense Qwen3.5 / 3.6 / 3.8 model for LoRA training on
/// CUDA ([`Passes`]: `oxinfer lora-train --device cuda`). Needs the CUDA backend active
/// ([`crate::gpu::ensure`]) before the model loads.
pub struct CudaHybrid<'m, 'a> {
    model: &'m QwenModel<'a>,
    be: &'static CudaBackend,
    k: Kern,
    layers: Vec<DLayer>,
    final_norm: u64,
    head: W,
    /// Device buffers made here (constants, dequantized weights).
    owned: Vec<u64>,
    /// Bytes of the weights' device copies made for training (the quantized formats' bf16).
    pub dequantized_bytes: usize,
    arena: RefCell<Arena>,
    /// The adapter [`Passes::episode`] was given last, on the device.
    stage: RefCell<Option<DeviceAdapter>>,
    sms: u32,
    /// bf16 weights through the model's device copies (the active backend's).
    shared: bool,
    /// The record budget in bytes, over [`Self::record_budget`]'s (tests).
    record_limit: std::cell::Cell<Option<usize>>,
    /// The attention kernels of a warp per query (tests: against the tiled ones).
    warp_attn: std::cell::Cell<bool>,
}

/// Device time per kernel, with `OXINFER_TRAIN_PROF` set (each launch then waits for the device),
/// printed when a trainer is dropped.
mod prof {
    use std::collections::HashMap;
    use std::sync::Mutex;
    /// By kernel: its name, seconds, launches.
    type Times = HashMap<usize, (&'static str, f64, u64)>;
    static T: Mutex<Option<Times>> = Mutex::new(None);
    pub(super) fn on() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("OXINFER_TRAIN_PROF").is_some())
    }
    pub(super) fn name(f: super::F, name: &str) {
        if on() {
            let n: &'static str = Box::leak(name.to_string().into_boxed_str());
            T.lock().unwrap().get_or_insert_with(HashMap::new).insert(f as usize, (n, 0.0, 0));
        }
    }
    pub(super) fn add(f: super::F, d: std::time::Duration) {
        if let Some(e) = T.lock().unwrap().as_mut().and_then(|m| m.get_mut(&(f as usize))) {
            e.1 += d.as_secs_f64();
            e.2 += 1;
        }
    }
    pub(super) fn report() {
        let g = T.lock().unwrap();
        let Some(m) = g.as_ref() else { return };
        let mut v: Vec<_> = m.values().filter(|e| e.2 > 0).collect();
        v.sort_by(|a, b| b.1.total_cmp(&a.1));
        let total: f64 = v.iter().map(|e| e.1).sum();
        for (n, s, c) in v {
            eprintln!(
                "[train prof] {n:<14} {s:>8.3} s {:>5.1}% {c:>8} launches",
                100.0 * s / total.max(1e-12)
            );
        }
    }
}

impl Drop for CudaHybrid<'_, '_> {
    fn drop(&mut self) {
        if prof::on() {
            prof::report();
        }
        self.stage.borrow_mut().take();
        if !self.be.bind() {
            return;
        }
        self.arena.borrow_mut().free(self.be);
        for &p in &self.owned {
            unsafe { self.be.cu.cuMemFree_v2(p) };
        }
    }
}

impl Passes for CudaHybrid<'_, '_> {
    fn episode(&self, ad: Option<&Adapter>, ep: &Episode, obj: Objective, grads: Option<(&mut Grads, f32)>) -> Result<f64> {
        let Some(ad) = ad else {
            return self.run(None, ep, obj, None);
        };
        let mut stage = self.stage.borrow_mut();
        match stage.as_mut() {
            Some(d) if d.same_layout(ad) => d.put(ad)?,
            _ => {
                stage.take();
                *stage = Some(self.upload(ad)?);
            }
        }
        let d = stage.as_ref().unwrap();
        match grads {
            None => self.run(Some(d), ep, obj, None),
            Some((g, f)) => {
                d.zero_grads()?;
                let loss = self.run(Some(d), ep, obj, Some(f))?;
                for ((ga, gb), (da, db)) in g.iter_mut().zip(d.grads()?) {
                    ga.iter_mut().zip(&da).for_each(|(x, y)| *x += y);
                    gb.iter_mut().zip(&db).for_each(|(x, y)| *x += y);
                }
                Ok(loss)
            }
        }
    }
    fn describe(&self) -> String {
        format!(
            "CUDA passes ({}){}",
            self.be.name,
            if self.dequantized_bytes > 0 {
                format!(
                    ", bf16 copies of the quantized weights: {:.2} GB",
                    self.dequantized_bytes as f64 / 1e9
                )
            } else {
                String::new()
            }
        )
    }
    fn transposed_bytes(&self) -> usize {
        self.dequantized_bytes
    }
    fn optimizer(&self, ad: &Adapter, lr: f32, weight_decay: f32) -> Result<Option<Box<dyn KeptOptimizer + '_>>> {
        // The staged copy of `Passes::episode` is not needed while the run keeps its own.
        self.stage.borrow_mut().take();
        let d = self.upload(ad)?;
        Ok(Some(Box::new(Kept {
            tr: self,
            d,
            lr,
            weight_decay,
        })))
    }
}

/// [`CudaHybrid`]'s [`KeptOptimizer`]: a [`DeviceAdapter`] stepped on the device.
struct Kept<'p, 'm, 'a> {
    tr: &'p CudaHybrid<'m, 'a>,
    d: DeviceAdapter,
    lr: f32,
    weight_decay: f32,
}

impl KeptOptimizer for Kept<'_, '_, '_> {
    fn accumulate(&mut self, ep: &Episode, obj: Objective, factor: f32) -> Result<f64> {
        self.tr.accumulate(&self.d, ep, obj, factor)
    }
    fn step(&mut self, clip: f32) -> Result<f32> {
        self.d.step(self.lr, self.weight_decay, clip)
    }
    fn download(&self, ad: &mut Adapter) -> Result<()> {
        self.d.download(ad)
    }
}

/// Why `model` cannot train here, if it cannot (the CPU trainer's conditions, and the kernels'
/// shapes).
fn unsupported(model: &QwenModel) -> Option<String> {
    let c = &model.cfg;
    let checks = [
        (c.is_exp(), "Qwen4-Exp hyper-connections"),
        (c.lfm3.is_some(), "LFM3 layers"),
        (c.gdn_sigmoid_gate(), "a sigmoid Gated DeltaNet gate"),
        (c.v_heads_tiled, "Gated DeltaNet value heads in GGUF's order"),
        (c.attention_bias, "attention biases"),
        (c.bidirectional, "bidirectional attention"),
        (c.granite_scales().is_some(), "Granite's multipliers"),
        (c.attention_multiplier.is_some(), "an attention multiplier"),
        (c.qk_norm_full(), "per-layer query / key norms"),
        (c.lightning, "lightning attention"),
        (c.num_experts.is_some(), "mixture-of-experts MLPs"),
        (!matches!(c.mlp_act(), crate::moe::Act::Silu), "an MLP activation other than SiLU"),
        (!c.suppress_tokens.is_empty(), "suppressed tokens"),
        (
            !c.head_dim.is_multiple_of(32) || c.head_dim > 256,
            "attention heads not a multiple of 32 wide or wider than 256",
        ),
        (
            c.num_key_value_heads == 0 || !c.num_attention_heads.is_multiple_of(c.num_key_value_heads),
            "query heads not a multiple of the key / value heads",
        ),
        (!c.hidden_size.is_multiple_of(8), "a hidden size not a multiple of 8"),
    ];
    if let Some((_, what)) = checks.iter().find(|(on, _)| *on) {
        return Some(what.to_string());
    }
    let gdn = model.layers.iter().any(|l| matches!(l.mixer, Mixer::Gdn(_)));
    if gdn
        && (c.linear_key_head_dim != GD
            || c.linear_value_head_dim != GD
            || c.linear_num_key_heads == 0
            || !c.linear_num_value_heads.is_multiple_of(c.linear_num_key_heads))
    {
        return Some("Gated DeltaNet heads other than 128 wide, or value heads not a multiple of key heads".into());
    }
    for (l, layer) in model.layers.iter().enumerate() {
        let Ffn::Dense(mlp) = &layer.ffn else {
            return Some(format!("layer {l} has a mixture-of-experts MLP"));
        };
        if layer.post.is_some() || c.postnorm_scales(l).is_some() {
            return Some(format!("layer {l} has post norms"));
        }
        let lins: Vec<&Lin> = match &layer.mixer {
            Mixer::Attn(at) => {
                if at.indexer.is_some() || at.head_gate.is_some() || at.window.is_some() || at.bias.is_some() {
                    return Some(format!("layer {l} has sparse, windowed or biased attention"));
                }
                at.lins()
            }
            Mixer::Gdn(g) => vec![&g.qkv, &g.z, &g.b, &g.a, &g.out],
            _ => return Some(format!("layer {l} is lightning attention or a convolution")),
        };
        if lins.iter().chain(&[&mlp.gate, &mlp.up, &mlp.down]).any(|w| w.has_lora()) {
            return Some("the model has LoRA adapters attached: train on the base model".into());
        }
        if mlp.inter % 8 != 0 {
            return Some("an MLP width not a multiple of 8".into());
        }
    }
    model
        .lm_head
        .has_lora()
        .then(|| "the model has LoRA adapters attached: train on the base model".into())
}

impl<'m, 'a> CudaHybrid<'m, 'a> {
    /// Uploads what the passes need of `model` (loaded with the CUDA backend active): the
    /// weights (bf16 ones through the model's own device copies, others dequantized to bf16),
    /// norms and the delta rule's constants. Errors for the models the CPU trainer refuses,
    /// without the CUDA backend, and when the weights do not fit in device memory.
    pub fn new(model: &'m QwenModel<'a>) -> Result<Self> {
        let Some(be) = crate::gpu::active()
            .and_then(|b| b.as_any())
            .and_then(|a| a.downcast_ref::<CudaBackend>())
        else {
            bail!("LoRA training on CUDA needs the CUDA backend (none is active)");
        };
        Self::build(model, be, true)
    }

    /// [`Self::new`] on `be`, which need not be the active backend: bf16 weights get copies of
    /// their own (tests: no process-wide backend changing the CPU paths of other tests).
    #[cfg(test)]
    fn with_backend(model: &'m QwenModel<'a>, be: &'static CudaBackend) -> Result<Self> {
        Self::build(model, be, false)
    }

    fn build(model: &'m QwenModel<'a>, be: &'static CudaBackend, shared: bool) -> Result<Self> {
        if let Some(why) = unsupported(model) {
            bail!("LoRA training on CUDA does not cover this model: {why}");
        }
        if !be.bind() {
            bail!("cuCtxSetCurrent failed");
        }
        let k = Kern::load(be)?;
        let mut me = Self {
            model,
            be,
            k,
            layers: Vec::new(),
            final_norm: 0,
            head: W { p: 0, n_out: 0, n_in: 0 },
            owned: Vec::new(),
            dequantized_bytes: 0,
            arena: RefCell::new(Arena::default()),
            stage: RefCell::new(None),
            sms: super::sms().max(1),
            shared,
            record_limit: std::cell::Cell::new(None),
            warp_attn: std::cell::Cell::new(false),
        };
        let c = &model.cfg;
        let h = c.hidden_size;
        let (qw, kvw) = (c.num_attention_heads * c.head_dim, c.num_key_value_heads * c.head_dim);
        let qwg = if c.attn_output_gate { 2 * qw } else { qw };
        let (nk, nv) = (c.linear_num_key_heads, c.linear_num_value_heads);
        let (cd, vd) = (2 * nk * GD + nv * GD, nv * GD);
        for layer in &model.layers {
            let Ffn::Dense(mlp) = &layer.ffn else { unreachable!("checked") };
            let mix = match &layer.mixer {
                Mixer::Attn(at) => DMix::Attn {
                    q: me.weight(&at.q, qwg, h)?,
                    k: me.weight(&at.k, kvw, h)?,
                    v: me.weight(&at.v, kvw, h)?,
                    o: me.weight(&at.o, h, qw)?,
                    q_norm: match &at.q_norm {
                        Some(w) => me.constant(w)?,
                        None => 0,
                    },
                    k_norm: match &at.k_norm {
                        Some(w) => me.constant(w)?,
                        None => 0,
                    },
                },
                Mixer::Gdn(g) => DMix::Gdn {
                    qkv: me.weight(&g.qkv, cd, h)?,
                    z: me.weight(&g.z, vd, h)?,
                    b: me.weight(&g.b, nv, h)?,
                    a: me.weight(&g.a, nv, h)?,
                    out: me.weight(&g.out, h, vd)?,
                    conv_w: me.constant(&g.conv_w)?,
                    coef: me.constant(&g.decay_coef)?,
                    dtb: me.constant(&g.dt_bias)?,
                    norm_w: me.constant(&g.norm_w)?,
                },
                _ => unreachable!("checked"),
            };
            let l = DLayer {
                ln_in: me.constant(&layer.ln_in)?,
                ln_post: me.constant(&layer.ln_post)?,
                mix,
                gate: me.weight(&mlp.gate, mlp.inter, h)?,
                up: me.weight(&mlp.up, mlp.inter, h)?,
                down: me.weight(&mlp.down, h, mlp.inter)?,
            };
            me.layers.push(l);
        }
        me.final_norm = me.constant(&model.final_norm)?;
        me.head = me.weight(&model.lm_head, c.vocab_size, h)?;
        Ok(me)
    }

    fn constant(&mut self, v: &[f32]) -> Result<u64> {
        let mut p = 0u64;
        if unsafe { self.be.cu.cuMemAlloc_v2(&mut p, (v.len() * 4).max(4)) } != 0 {
            bail!("CUDA training: out of device memory for the constants");
        }
        self.owned.push(p);
        if !self.be.htod(p, v) {
            bail!("CUDA training: a copy to the device failed");
        }
        Ok(p)
    }

    /// The device copy of `l` (`[n_out, n_in]`) in bf16: the model's own for a bf16 weight,
    /// else its dequantized values rounded to bf16 (as `lora_train::transpose` makes them).
    fn weight(&mut self, l: &Lin, n_out: usize, n_in: usize) -> Result<W> {
        if l.fold.is_some() {
            bail!("Hadamard-folded weights cannot be trained on (their rows are in another basis)");
        }
        if !n_in.is_multiple_of(8) {
            bail!("CUDA training: a {n_out} x {n_in} weight (its rows must be a multiple of 8 long)");
        }
        if let (Weight::Bf16(w, _), false) = (&l.w, self.shared) {
            let mut p = 0u64;
            if unsafe { self.be.cu.cuMemAlloc_v2(&mut p, w.len() * 2) } != 0 {
                bail!("CUDA training: the weights do not fit in device memory");
            }
            self.owned.push(p);
            if !self.be.htod(p, &w[..]) {
                bail!("CUDA training: a copy to the device failed");
            }
            return Ok(W { p, n_out, n_in });
        }
        if let Weight::Bf16(..) = &l.w {
            let dev = l.device_weight(n_out, n_in);
            let Some(cw) = dev.and_then(|d| d.downcast_ref::<CudaWeightBox>()) else {
                bail!("CUDA training: the weights do not fit in device memory");
            };
            return Ok(W { p: cw.0.data, n_out, n_in });
        }
        let bytes = n_out * n_in * 2;
        let mut p = 0u64;
        if unsafe { self.be.cu.cuMemAlloc_v2(&mut p, bytes) } != 0 {
            bail!("CUDA training: the weights' bf16 copies do not fit in device memory");
        }
        self.owned.push(p);
        self.dequantized_bytes += bytes;
        let rows = (4096usize).min(n_out);
        let (mut f, mut b) = (vec![0f32; rows * n_in], vec![0u16; rows * n_in]);
        for r0 in (0..n_out).step_by(rows) {
            let n = rows.min(n_out - r0);
            let ids: Vec<u32> = (r0 as u32..(r0 + n) as u32).collect();
            l.rows(&ids, n_in, &mut f[..n * n_in]);
            for (o, &x) in b.iter_mut().zip(&f[..n * n_in]) {
                *o = half::bf16::from_f32(x).to_bits();
            }
            if !self.be.htod(p + (r0 * n_in * 2) as u64, &b[..n * n_in]) {
                bail!("CUDA training: a copy to the device failed");
            }
        }
        Ok(W { p, n_out, n_in })
    }

    /// An adapter's copy on the device, for [`Self::accumulate`] and [`DeviceAdapter::step`].
    pub fn upload(&self, ad: &Adapter) -> Result<DeviceAdapter> {
        let nl = self.model.layers.len();
        let mut mods = Vec::with_capacity(ad.mods.len());
        let mut index = vec![[None; SLOTS]; nl];
        let mut n = 0;
        for (i, m) in ad.mods.iter().enumerate() {
            if m.layer >= nl || m.slot >= SLOTS {
                bail!("the adapter is not of this model");
            }
            index[m.layer][m.slot] = Some(i);
            mods.push(DMod {
                a: n,
                bt: n + ad.rank * m.n_in,
                n_in: m.n_in,
                n_out: m.n_out,
            });
            n += ad.rank * (m.n_in + m.n_out);
        }
        if !self.be.bind() {
            bail!("cuCtxSetCurrent failed");
        }
        let mut buf = 0u64;
        if unsafe { self.be.cu.cuMemAlloc_v2(&mut buf, 16 * n.max(1)) } != 0 {
            bail!("CUDA training: out of device memory for the adapter");
        }
        let mut d = DeviceAdapter {
            be: self.be,
            k: self.k,
            buf,
            n,
            rank: ad.rank,
            scale: ad.scale(),
            first: ad.first_layer(),
            mods,
            index,
            step: 0,
        };
        if unsafe { self.be.cu.cuMemsetD8_v2(buf, 0, 16 * n) } != 0 {
            bail!("CUDA training: cuMemset failed");
        }
        d.put(ad)?;
        Ok(d)
    }

    /// The mean loss of `ep`'s completion tokens under `ad`, adding `factor` times its gradient
    /// to `ad`'s gradients on the device.
    pub fn accumulate(&self, ad: &DeviceAdapter, ep: &Episode, obj: Objective, factor: f32) -> Result<f64> {
        self.run(Some(ad), ep, obj, Some(factor))
    }

    /// The mean loss of `ep`'s completion tokens under `ad` (None: the base model).
    pub fn loss(&self, ad: Option<&DeviceAdapter>, ep: &Episode, obj: Objective) -> Result<f64> {
        self.run(ad, ep, obj, None)
    }

    /// The logits `[t, vocab]` of `tokens` under `ad` (None: the base model).
    pub fn logits(&self, ad: Option<&DeviceAdapter>, tokens: &[u32]) -> Result<Vec<f32>> {
        let c = &self.model.cfg;
        let (t, h, vocab) = (tokens.len(), c.hidden_size, c.vocab_size);
        let mut ar = self.arena.borrow_mut();
        ar.release((0, 0));
        let be = self.be;
        if !be.bind() {
            bail!("cuCtxSetCurrent failed");
        }
        let rope = self.rope(&mut ar, t)?;
        let x = self.embed(&mut ar, tokens)?;
        for l in 0..self.layers.len() {
            self.layer(&mut ar, l, ad, x, t, rope, false)?;
        }
        let xf = self.buf(&mut ar, t * h)?;
        self.rms(x, self.final_norm, xf, t, h)?;
        let lg = self.buf(&mut ar, t * vocab)?;
        self.gemm(&mut ar, false, xf, h, &self.head, lg, vocab, t, false)?;
        let mut out = vec![0f32; t * vocab];
        self.sync()?;
        if !be.dtoh(&mut out, lg) {
            bail!("CUDA training: a copy from the device failed");
        }
        Ok(out)
    }

    fn buf(&self, ar: &mut Arena, floats: usize) -> Result<u64> {
        ar.alloc(self.be, 4 * floats)
    }

    fn sync(&self) -> Result<()> {
        let rc = unsafe { self.be.cu.cuCtxSynchronize() };
        self.be.check(rc, "CUDA training")
    }

    fn launch(&self, f: F, grid: (u32, u32, u32), block: u32, params: &mut [*mut c_void]) -> Result<()> {
        let t0 = prof::on().then(|| {
            unsafe { self.be.cu.cuCtxSynchronize() };
            std::time::Instant::now()
        });
        if !self.be.launch_shm(f, grid, block, 0, params) {
            bail!("CUDA training: a kernel launch failed");
        }
        if let Some(t0) = t0 {
            unsafe { self.be.cu.cuCtxSynchronize() };
            prof::add(f, t0.elapsed());
        }
        Ok(())
    }

    /// An element-wise kernel over `n` items, 256 threads a block.
    fn ew(&self, f: F, n: usize, params: &mut [*mut c_void]) -> Result<()> {
        self.launch(f, (n.div_ceil(256) as u32, 1, 1), 256, params)
    }

    /// `y[m][n_out] (+)= x[m][n_in] W^T` (`nn` false), or `y[m][n_in] (+)= x[m][n_out] W`
    /// (`nn`: the transposed product of the backward); rows of `x` `ldx` floats apart, of `y`
    /// `ldy`. Long sums over few tiles are split across blocks and added in order.
    #[allow(clippy::too_many_arguments)]
    fn gemm(&self, ar: &mut Arena, nn: bool, x: u64, ldx: usize, w: &W, y: u64, ldy: usize, m: usize, add: bool) -> Result<()> {
        let (n, k) = if nn { (w.n_in, w.n_out) } else { (w.n_out, w.n_in) };
        let f = if nn { self.k.gemm_nn } else { self.k.gemm_nt };
        let tiles = (n.div_ceil(128) * m.div_ceil(64)) as u32;
        let splits = if tiles < self.sms && k >= 4096 {
            (2 * self.sms).div_ceil(tiles).min((k / 1024) as u32).max(1)
        } else {
            1
        };
        let kchunk = (k as u32).div_ceil(splits).next_multiple_of(32);
        let splits = (k as u32).div_ceil(kchunk);
        let grid = (n.div_ceil(128) as u32, m.div_ceil(64) as u32, splits);
        if splits == 1 {
            let p = GemmB {
                x,
                w: w.p,
                y,
                m: m as u32,
                n: n as u32,
                k: k as u32,
                ldx: ldx as u32,
                ldw: w.n_in as u32,
                ldy: ldy as u32,
                add: add as u32,
                kchunk,
            };
            return self.launch(f, grid, 256, &mut args![p]);
        }
        let mk = ar.mark();
        let part = self.buf(ar, splits as usize * m * n)?;
        let p = GemmB {
            x,
            w: w.p,
            y: part,
            m: m as u32,
            n: n as u32,
            k: k as u32,
            ldx: ldx as u32,
            ldw: w.n_in as u32,
            ldy: n as u32,
            add: 0,
            kchunk,
        };
        self.launch(f, grid, 256, &mut args![p])?;
        let (mu, nu, ld, addu) = (m as u32, n as u32, ldy as u32, add as u32);
        self.ew(self.k.gemm_red, m * n, &mut args![part, splits, mu, nu, y, ld, addu])?;
        ar.release(mk);
        Ok(())
    }

    /// `c[m][n] (+)= alpha op(a) op(b)` in f32 (the adapters' products).
    #[allow(clippy::too_many_arguments)]
    fn sg(
        &self,
        a: u64,
        ta: bool,
        lda: usize,
        b: u64,
        tb: bool,
        ldb: usize,
        c: u64,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        add: bool,
    ) -> Result<()> {
        let p = SgP {
            a,
            b,
            c,
            m: m as u32,
            n: n as u32,
            k: k as u32,
            lda: lda as u32,
            ldb: ldb as u32,
            ldc: n as u32,
            ta: ta as u32,
            tb: tb as u32,
            add: add as u32,
            alpha,
        };
        self.launch(self.k.sgemm, (n.div_ceil(64) as u32, m.div_ceil(64) as u32, 1), 256, &mut args![p])
    }

    fn rms(&self, x: u64, w: u64, y: u64, rows: usize, n: usize) -> Result<()> {
        let (nu, eps) = (n as u32, self.model.cfg.rms_norm_eps as f32);
        self.launch(self.k.rms_fwd, (rows as u32, 1, 1), 256, &mut args![x, w, y, nu, eps])
    }

    #[allow(clippy::too_many_arguments)]
    fn rms_back(&self, x: u64, w: u64, gy: u64, gx: u64, rows: usize, n: usize, add: bool) -> Result<()> {
        let (nu, eps, addu) = (n as u32, self.model.cfg.rms_norm_eps as f32, add as u32);
        self.launch(self.k.rms_back, (rows as u32, 1, 1), 256, &mut args![x, w, gy, gx, nu, eps, addu])
    }

    /// `y += scale B (A x)` of `ad`'s module on target `slot` of layer `l` (if any) for `t` rows
    /// of `x`; returns `A x` (`[t, r]`, in the arena), or 0.
    #[allow(clippy::too_many_arguments)]
    fn lora_fwd(&self, ar: &mut Arena, ad: Option<&DeviceAdapter>, l: usize, slot: usize, x: u64, t: usize, y: u64) -> Result<u64> {
        let Some(ad) = ad else { return Ok(0) };
        let Some(m) = ad.module(l, slot) else { return Ok(0) };
        let r = ad.rank;
        let u = self.buf(ar, t * r)?;
        let (a, bt) = (ad.par() + 4 * m.a as u64, ad.par() + 4 * m.bt as u64);
        self.sg(x, false, m.n_in, a, true, m.n_in, u, t, r, m.n_in, 1.0, false)?;
        self.sg(u, false, r, bt, false, m.n_out, y, t, m.n_out, r, ad.scale, true)?;
        Ok(u)
    }

    /// The backward of [`Self::lora_fwd`]: adds the gradients of `A` and `B^T`, and with `gx`
    /// (not 0) the update's part of `d loss / d x`.
    #[allow(clippy::too_many_arguments)]
    fn lora_back(
        &self,
        ar: &mut Arena,
        ad: &DeviceAdapter,
        l: usize,
        slot: usize,
        x: u64,
        u: u64,
        gy: u64,
        t: usize,
        gx: u64,
    ) -> Result<()> {
        let Some(m) = ad.module(l, slot) else { return Ok(()) };
        if u == 0 {
            bail!("CUDA training: no record of layer {l}'s adapter input");
        }
        let (r, s) = (ad.rank, ad.scale);
        let mk = ar.mark();
        let z = self.buf(ar, t * r)?;
        let (a, bt) = (ad.par() + 4 * m.a as u64, ad.par() + 4 * m.bt as u64);
        let (ga, gbt) = (ad.grad() + 4 * m.a as u64, ad.grad() + 4 * m.bt as u64);
        self.sg(gy, false, m.n_out, bt, true, m.n_out, z, t, r, m.n_out, 1.0, false)?;
        self.sg(u, true, r, gy, false, m.n_out, gbt, r, m.n_out, t, s, true)?;
        self.sg(z, true, r, x, false, m.n_in, ga, r, m.n_in, t, s, true)?;
        if gx != 0 {
            self.sg(z, false, r, a, false, m.n_in, gx, t, m.n_in, r, s, true)?;
        }
        ar.release(mk);
        Ok(())
    }

    /// The RoPE tables of positions `0..t` on the device: (cos, sin), `[t, half]` each.
    fn rope(&self, ar: &mut Arena, t: usize) -> Result<(u64, u64)> {
        let positions: Vec<usize> = (0..t).collect();
        let (cos, sin) = crate::kernels::rope_tables(&positions, &self.model.inv_freq);
        let (c, s) = (self.buf(ar, cos.len().max(1))?, self.buf(ar, sin.len().max(1))?);
        if !self.be.htod(c, &cos) || !self.be.htod(s, &sin) {
            bail!("CUDA training: a copy to the device failed");
        }
        Ok((c, s))
    }

    /// The token embeddings of `tokens`, `[t, hidden]`, on the device.
    fn embed(&self, ar: &mut Arena, tokens: &[u32]) -> Result<u64> {
        let h = self.model.cfg.hidden_size;
        let mut host = vec![0f32; tokens.len() * h];
        crate::kernels::for_chunks(&mut host, h, tokens.len() > 1, |i, row| {
            self.model.embed.row(tokens[i] as usize, row)
        });
        let x = self.buf(ar, host.len())?;
        if !self.be.htod(x, &host) {
            bail!("CUDA training: a copy to the device failed");
        }
        Ok(x)
    }

    /// Bytes of the records of layers `from..` for `t` tokens.
    fn record_bytes(&self, from: usize, t: usize) -> usize {
        let c = &self.model.cfg;
        let (h, inter) = (c.hidden_size, c.intermediate_size);
        let (nh, qw, kvw) = (
            c.num_attention_heads,
            c.num_attention_heads * c.head_dim,
            c.num_key_value_heads * c.head_dim,
        );
        let (nk, nv) = (c.linear_num_key_heads, c.linear_num_value_heads);
        let (cd, vd) = (2 * nk * GD + nv * GD, nv * GD);
        let attn = 2 * qw + 3 * kvw + 3 * qw + 2 * nh;
        let gdn = 3 * cd + 3 * vd + 4 * nv + 2 * nk * GD + (nv * GD * GD).div_ceil(CHUNK);
        let per_layer = 3 * h + 3 * inter + attn.max(gdn) + 64;
        4 * t * per_layer * (self.layers.len() - from)
    }

    /// The most bytes of records an episode keeps: `OXINFER_TRAIN_RECORD_GB`, else the device's
    /// free memory (with what the arena holds) less what the backward of a layer and the head need,
    /// and a reserve.
    fn record_budget(&self, ar: &Arena, t: usize) -> usize {
        if let Some(b) = self.record_limit.get() {
            return b;
        }
        if let Some(gb) = std::env::var("OXINFER_TRAIN_RECORD_GB").ok().and_then(|v| v.parse::<f64>().ok()) {
            return (gb.max(0.0) * 1e9) as usize;
        }
        let (mut free, mut total) = (0usize, 0usize);
        unsafe { self.be.cu.cuMemGetInfo_v2(&mut free, &mut total) };
        let c = &self.model.cfg;
        let layer = self.record_bytes(self.layers.len() - 1, t);
        let scr = 4 * c.linear_num_value_heads * CHUNK * GD * GD;
        let head = 8 * HEAD_ROWS * c.vocab_size;
        let keep = 3 * layer + scr + head + (1 << 30);
        (super::usable_free(free, total) + ar.held()).saturating_sub(keep)
    }

    fn run(&self, ad: Option<&DeviceAdapter>, ep: &Episode, obj: Objective, factor: Option<f32>) -> Result<f64> {
        let model = self.model;
        let c = &model.cfg;
        let (tokens, first) = crate::lora_train::episode_tokens(ep, c.vocab_size)?;
        let t = tokens.len() - 1;
        let h = c.hidden_size;
        let backward = match (factor, ad) {
            (Some(_), Some(a)) => Some(a.first),
            (Some(_), None) => bail!("a gradient needs an adapter"),
            _ => None,
        };
        let be = self.be;
        if !be.bind() {
            bail!("cuCtxSetCurrent failed");
        }
        let mut ar = self.arena.borrow_mut();
        let ar = &mut *ar;
        ar.release((0, 0));
        let record = backward.is_some_and(|low| self.record_bytes(low, t) <= self.record_budget(ar, t));
        let rope = self.rope(ar, t)?;
        let gx = if backward.is_some() { self.buf(ar, t * h)? } else { 0 };
        let x = self.embed(ar, &tokens[..t])?;
        // The residual entering each layer from the lowest adapted one.
        let mut kept = Vec::new();
        let mut recs = Vec::new();
        for l in 0..self.layers.len() {
            let keep = backward.is_some_and(|low| l >= low);
            if keep {
                let k = self.buf(ar, t * h)?;
                self.copy(k, x, t * h)?;
                kept.push(k);
            }
            if let Some(r) = self.layer(ar, l, ad, x, t, rope, keep && record)? {
                recs.push(r);
            }
        }
        let xf = self.buf(ar, t * h)?;
        self.rms(x, self.final_norm, xf, t, h)?;

        // The head over the completion's rows, a chunk at a time.
        let n = t - first;
        let vocab = c.vocab_size;
        let head_mark = ar.mark();
        let targets: Vec<u32> = tokens[first + 1..].to_vec();
        let tg = ar.alloc(be, 4 * n)?;
        let losses = ar.alloc(be, 8 * n)?;
        if !be.htod(tg, &targets) {
            bail!("CUDA training: a copy to the device failed");
        }
        let g_xf = if backward.is_some() {
            let g = self.buf(ar, t * h)?;
            if unsafe { be.cu.cuMemsetD8_v2(g, 0, 4 * t * h) } != 0 {
                bail!("CUDA training: cuMemset failed");
            }
            g
        } else {
            0
        };
        let kscale = factor.map_or(0.0, |f| f / n as f32);
        let lg = self.buf(ar, HEAD_ROWS.min(n) * vocab)?;
        for r0 in (first..t).step_by(HEAD_ROWS) {
            let rows = HEAD_ROWS.min(t - r0);
            self.gemm(ar, false, xf + (4 * r0 * h) as u64, h, &self.head, lg, vocab, rows, false)?;
            let (tgr, lr) = (tg + (4 * (r0 - first)) as u64, losses + (8 * (r0 - first)) as u64);
            let (vu, pos, nc) = (vocab as u32, (ep.weight > 0.0) as u32, obj.neg_clip);
            self.launch(
                self.k.tok_loss,
                (rows as u32, 1, 1),
                1024,
                &mut args![lg, tgr, vu, pos, nc, kscale, lr],
            )?;
            if backward.is_some() {
                self.gemm(ar, true, lg, vocab, &self.head, g_xf + (4 * r0 * h) as u64, h, rows, false)?;
            }
        }
        let mut lv = vec![0f64; n];
        self.sync()?;
        if unsafe { be.cu.cuMemcpyDtoH_v2(lv.as_mut_ptr() as *mut c_void, losses, 8 * n) } != 0 {
            bail!("CUDA training: a copy from the device failed");
        }
        let loss = lv.iter().sum::<f64>() / n as f64;

        if let (Some(ad), Some(low)) = (ad, backward) {
            self.rms_back(x, self.final_norm, g_xf, gx, t, h, false)?;
            ar.release(head_mark);
            for l in (low..self.layers.len()).rev() {
                let x_in = kept[l - low];
                let rec = match recs.pop() {
                    Some(r) => r,
                    None => {
                        let mark = ar.mark();
                        let x2 = self.buf(ar, t * h)?;
                        self.copy(x2, x_in, t * h)?;
                        let mut r = self.layer(ar, l, Some(ad), x2, t, rope, true)?.expect("recorded");
                        // The copy of the input goes with the record.
                        r.mark = mark;
                        r
                    }
                };
                self.layer_back(ar, l, ad, &rec, x_in, rope, t, l == low, gx)?;
                ar.release(rec.mark);
            }
            self.sync()?;
        }
        Ok(loss)
    }

    /// The attention kernels of a warp per query (`OXINFER_TRAIN_ATTN=warp`, or the tests'
    /// [`Self::warp_attn`]) instead of the tiled ones.
    fn warp_attention(&self) -> bool {
        static ENV: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        self.warp_attn.get() || *ENV.get_or_init(|| std::env::var("OXINFER_TRAIN_ATTN").is_ok_and(|v| v == "warp"))
    }

    fn copy(&self, dst: u64, src: u64, floats: usize) -> Result<()> {
        if unsafe { self.be.cu.cuMemcpyDtoD_v2(dst, src, 4 * floats) } != 0 {
            bail!("CUDA training: a device copy failed");
        }
        Ok(())
    }

    /// Layer `l` over the residual `x` (`[t, hidden]`, updated in place) with adapter `ad`;
    /// with `record`, what its backward reads (its buffers stay in the arena, from the returned
    /// mark), else its scratch is released.
    #[allow(clippy::too_many_arguments)]
    fn layer(
        &self,
        ar: &mut Arena,
        l: usize,
        ad: Option<&DeviceAdapter>,
        x: u64,
        t: usize,
        rope: (u64, u64),
        record: bool,
    ) -> Result<Option<Rec>> {
        let c = &self.model.cfg;
        let h = c.hidden_size;
        let dl = &self.layers[l];
        let mut r = Rec {
            mark: ar.mark(),
            ..Rec::default()
        };
        r.hn = self.buf(ar, t * h)?;
        self.rms(x, dl.ln_in, r.hn, t, h)?;
        match &dl.mix {
            DMix::Attn {
                q,
                k,
                v,
                o,
                q_norm,
                k_norm,
            } => {
                let (nh, nkv, hd) = (c.num_attention_heads, c.num_key_value_heads, c.head_dim);
                let gated = c.attn_output_gate;
                let (qw, kvw, qwg) = (q.n_out / if gated { 2 } else { 1 }, k.n_out, q.n_out);
                r.qg = self.buf(ar, t * qwg)?;
                r.kraw = self.buf(ar, t * kvw)?;
                r.v = self.buf(ar, t * kvw)?;
                for (w, y, slot) in [(q, r.qg, Q), (k, r.kraw, K), (v, r.v, V)] {
                    self.gemm(ar, false, r.hn, h, w, y, w.n_out, t, false)?;
                    r.lora_u[slot] = self.lora_fwd(ar, ad, l, slot, r.hn, t, y)?;
                }
                r.q = self.buf(ar, t * qw)?;
                r.kn = self.buf(ar, t * kvw)?;
                let (hq, hk) = self.head_ps(&r, *q_norm, *k_norm, rope);
                self.launch(self.k.head_fwd, ((t * nh) as u32, 1, 1), 128, &mut args![hq])?;
                self.launch(self.k.head_fwd, ((t * nkv) as u32, 1, 1), 128, &mut args![hk])?;
                r.att_pre = self.buf(ar, t * qw)?;
                r.stats = self.buf(ar, 2 * t * nh)?;
                let ap = AttP {
                    q: r.q,
                    k: r.kn,
                    v: r.v,
                    out: r.att_pre,
                    stats: r.stats,
                    t: t as u32,
                    nh: nh as u32,
                    nkv: nkv as u32,
                    hd: hd as u32,
                    ..AttP::default()
                };
                if self.warp_attention() {
                    self.launch(self.k.attn_fwd, ((t * nh).div_ceil(8) as u32, 1, 1), 256, &mut args![ap])?;
                } else {
                    self.launch(self.k.attn_fwd_t, (t.div_ceil(64) as u32, nh as u32, 1), 256, &mut args![ap])?;
                }
                r.att = if gated {
                    let att = self.buf(ar, t * qw)?;
                    let (tu, nhu, hdu) = (t as u32, nh as u32, hd as u32);
                    self.ew(self.k.gate_fwd, t * qw, &mut args![r.att_pre, r.qg, att, tu, nhu, hdu])?;
                    att
                } else {
                    r.att_pre
                };
                self.gemm(ar, false, r.att, qw, o, x, h, t, true)?;
                r.lora_u[O] = self.lora_fwd(ar, ad, l, O, r.att, t, x)?;
            }
            DMix::Gdn {
                qkv,
                z,
                b,
                a,
                out,
                conv_w,
                coef,
                dtb,
                norm_w,
            } => {
                let (nk, nv) = (c.linear_num_key_heads, c.linear_num_value_heads);
                let (cd, vd) = (qkv.n_out, z.n_out);
                let kc = c.linear_conv_kernel_dim;
                r.qkv = self.buf(ar, t * cd)?;
                r.z = self.buf(ar, t * vd)?;
                r.b = self.buf(ar, t * nv)?;
                r.a = self.buf(ar, t * nv)?;
                for (w, y, slot) in [(qkv, r.qkv, GDN_QKV), (z, r.z, GDN_Z), (b, r.b, GDN_B), (a, r.a, GDN_A)] {
                    self.gemm(ar, false, r.hn, h, w, y, w.n_out, t, false)?;
                    r.lora_u[slot] = self.lora_fwd(ar, ad, l, slot, r.hn, t, y)?;
                }
                r.pre = self.buf(ar, t * cd)?;
                r.c = self.buf(ar, t * cd)?;
                let (tu, cdu, kcu) = (t as u32, cd as u32, kc as u32);
                self.ew(self.k.conv_fwd, t * cd, &mut args![r.qkv, *conv_w, r.pre, r.c, tu, cdu, kcu])?;
                r.qn = self.buf(ar, t * nk * GD)?;
                r.kq = self.buf(ar, t * nk * GD)?;
                r.beta = self.buf(ar, t * nv)?;
                r.decay = self.buf(ar, t * nv)?;
                let (nku, nvu, gdu, qs) = (nk as u32, nv as u32, GD as u32, (GD as f32).powf(-0.5));
                self.ew(self.k.prep_qk, t * nk * 2 * 32, &mut args![r.c, r.qn, r.kq, tu, nku, gdu, cdu, qs])?;
                self.ew(self.k.prep_ab, t * nv, &mut args![r.b, r.a, *coef, *dtb, r.beta, r.decay, tu, nvu])?;
                r.o = self.buf(ar, t * vd)?;
                if record {
                    r.states = self.buf(ar, t.div_ceil(CHUNK) * nv * GD * GD)?;
                }
                let gp = GdnP {
                    qn: r.qn,
                    kn: r.kq,
                    c: r.c,
                    beta: r.beta,
                    decay: r.decay,
                    out: r.o,
                    states: r.states,
                    t: tu,
                    nk: nku,
                    nv: nvu,
                    cd: cdu,
                    ch: CHUNK as u32,
                    ..GdnP::default()
                };
                self.launch(self.k.gdn_fwd, (nv as u32, GG as u32, 1), 256, &mut args![gp])?;
                r.o_n = self.buf(ar, t * vd)?;
                let (rows, eps) = ((t * nv) as u32, c.rms_norm_eps as f32);
                self.ew(self.k.gnorm_fwd, t * nv * 32, &mut args![r.o, r.z, *norm_w, r.o_n, rows, gdu, eps])?;
                self.gemm(ar, false, r.o_n, vd, out, x, h, t, true)?;
                r.lora_u[GDN_OUT] = self.lora_fwd(ar, ad, l, GDN_OUT, r.o_n, t, x)?;
            }
        }
        // The MLP: x += down(silu(gate(hn2)) * up(hn2)).
        let inter = dl.gate.n_out;
        if record {
            r.x_mid = self.buf(ar, t * h)?;
            self.copy(r.x_mid, x, t * h)?;
        }
        r.hn2 = self.buf(ar, t * h)?;
        self.rms(x, dl.ln_post, r.hn2, t, h)?;
        r.g = self.buf(ar, t * inter)?;
        r.u = self.buf(ar, t * inter)?;
        for (w, y, slot) in [(&dl.gate, r.g, GATE), (&dl.up, r.u, UP)] {
            self.gemm(ar, false, r.hn2, h, w, y, inter, t, false)?;
            r.lora_u[slot] = self.lora_fwd(ar, ad, l, slot, r.hn2, t, y)?;
        }
        r.act = self.buf(ar, t * inter)?;
        let nn = (t * inter) as u64;
        self.ew(self.k.silu_mul, t * inter, &mut args![r.g, r.u, r.act, nn])?;
        self.gemm(ar, false, r.act, inter, &dl.down, x, h, t, true)?;
        r.lora_u[DOWN] = self.lora_fwd(ar, ad, l, DOWN, r.act, t, x)?;
        if record {
            Ok(Some(r))
        } else {
            ar.release(r.mark);
            Ok(None)
        }
    }

    /// The per-head steps of the queries and keys of an attention record: (queries, keys).
    fn head_ps(&self, r: &Rec, q_norm: u64, k_norm: u64, rope: (u64, u64)) -> (HeadP, HeadP) {
        let c = &self.model.cfg;
        let (nh, nkv, hd) = (c.num_attention_heads, c.num_key_value_heads, c.head_dim);
        let gated = c.attn_output_gate;
        let qwg = if gated { 2 * nh * hd } else { nh * hd };
        let half = self.model.inv_freq.len() as u32;
        let (eps, il) = (c.rms_norm_eps as f32, c.rope_interleaved as u32);
        let hq = HeadP {
            src: r.qg,
            dst: r.q,
            w: q_norm,
            cs: rope.0,
            sn: rope.1,
            nh: nh as u32,
            hd: hd as u32,
            ss: qwg as u32,
            hs: (if gated { 2 * hd } else { hd }) as u32,
            half,
            il,
            eps,
            scale: c.attn_scale(),
        };
        let hk = HeadP {
            src: r.kraw,
            dst: r.kn,
            w: k_norm,
            nh: nkv as u32,
            ss: (nkv * hd) as u32,
            hs: hd as u32,
            scale: 1.0,
            ..hq
        };
        (hq, hk)
    }

    /// The backward of layer `l` (see `lora_train::qwen35::Hybrid::layer_back`): `gx` holds the
    /// gradient with respect to the layer's output and becomes that with respect to its input
    /// `x_in` (unless `lowest`: then only the adapter's gradients are added).
    #[allow(clippy::too_many_arguments)]
    fn layer_back(
        &self,
        ar: &mut Arena,
        l: usize,
        ad: &DeviceAdapter,
        r: &Rec,
        x_in: u64,
        rope: (u64, u64),
        t: usize,
        lowest: bool,
        gx: u64,
    ) -> Result<()> {
        let c = &self.model.cfg;
        let h = c.hidden_size;
        let dl = &self.layers[l];
        let inter = dl.gate.n_out;
        let back = |ar: &mut Arena, slot: usize, x: u64, gy: u64, gin: u64| self.lora_back(ar, ad, l, slot, x, r.lora_u[slot], gy, t, gin);

        // The MLP.
        let g_act = self.buf(ar, t * inter)?;
        self.gemm(ar, true, gx, h, &dl.down, g_act, inter, t, false)?;
        back(ar, DOWN, r.act, gx, g_act)?;
        let g_g = self.buf(ar, t * inter)?;
        let nn = (t * inter) as u64;
        self.ew(self.k.swiglu_back, t * inter, &mut args![r.g, r.u, g_act, g_g, nn])?;
        let g_u = g_act;
        let g_hn = self.buf(ar, t * h)?;
        self.gemm(ar, true, g_g, inter, &dl.gate, g_hn, h, t, false)?;
        self.gemm(ar, true, g_u, inter, &dl.up, g_hn, h, t, true)?;
        back(ar, GATE, r.hn2, g_g, g_hn)?;
        back(ar, UP, r.hn2, g_u, g_hn)?;
        self.rms_back(r.x_mid, dl.ln_post, g_hn, gx, t, h, true)?;

        // The mixer.
        let gin = if lowest { 0 } else { g_hn };
        match &dl.mix {
            DMix::Attn {
                q,
                k,
                v,
                o,
                q_norm,
                k_norm,
            } => {
                let (nh, nkv, hd) = (c.num_attention_heads, c.num_key_value_heads, c.head_dim);
                let gated = c.attn_output_gate;
                let (qw, kvw, qwg) = (q.n_out / if gated { 2 } else { 1 }, k.n_out, q.n_out);
                let g_att = self.buf(ar, t * qw)?;
                self.gemm(ar, true, gx, h, o, g_att, qw, t, false)?;
                back(ar, O, r.att, gx, g_att)?;
                let g_qg = self.buf(ar, t * qwg)?;
                let (tu, nhu, hdu) = (t as u32, nh as u32, hd as u32);
                if gated {
                    self.ew(self.k.gate_back, t * qw, &mut args![g_att, r.att_pre, r.qg, g_qg, tu, nhu, hdu])?;
                }
                let (g_q, g_k, g_v) = (self.buf(ar, t * qw)?, self.buf(ar, t * kvw)?, self.buf(ar, t * kvw)?);
                let dd = self.buf(ar, t * nh)?;
                let ap = AttP {
                    q: r.q,
                    k: r.kn,
                    v: r.v,
                    out: r.att_pre,
                    stats: r.stats,
                    ga: g_att,
                    gq: g_q,
                    dd,
                    gk: g_k,
                    gv: g_v,
                    t: tu,
                    nh: nhu,
                    nkv: nkv as u32,
                    hd: hdu,
                };
                if self.warp_attention() {
                    self.launch(self.k.attn_back_q, ((t * nh).div_ceil(8) as u32, 1, 1), 256, &mut args![ap])?;
                    self.launch(self.k.attn_back_kv, ((t * nkv) as u32, 1, 1), 256, &mut args![ap])?;
                } else {
                    self.launch(self.k.attn_dd, ((t * nh).div_ceil(8) as u32, 1, 1), 256, &mut args![ap])?;
                    let qt = t.div_ceil(64) as u32;
                    self.launch(self.k.attn_back_q_t, (qt, nh as u32, 1), 256, &mut args![ap])?;
                    self.launch(self.k.attn_back_kv_t, (t.div_ceil(32) as u32, nkv as u32, 1), 256, &mut args![ap])?;
                }
                let g_kraw = self.buf(ar, t * kvw)?;
                let (hq, hk) = self.head_ps(r, *q_norm, *k_norm, rope);
                self.launch(self.k.head_back, ((t * nh) as u32, 1, 1), 128, &mut args![hq, g_q, g_qg])?;
                self.launch(self.k.head_back, ((t * nkv) as u32, 1, 1), 128, &mut args![hk, g_k, g_kraw])?;
                if !lowest {
                    self.gemm(ar, true, g_qg, qwg, q, g_hn, h, t, false)?;
                    self.gemm(ar, true, g_kraw, kvw, k, g_hn, h, t, true)?;
                    self.gemm(ar, true, g_v, kvw, v, g_hn, h, t, true)?;
                }
                back(ar, Q, r.hn, g_qg, gin)?;
                back(ar, K, r.hn, g_kraw, gin)?;
                back(ar, V, r.hn, g_v, gin)?;
            }
            DMix::Gdn {
                qkv,
                z,
                b,
                a,
                out,
                conv_w,
                coef,
                dtb,
                norm_w,
            } => {
                let (nk, nv) = (c.linear_num_key_heads, c.linear_num_value_heads);
                let (cd, vd) = (qkv.n_out, z.n_out);
                let kc = c.linear_conv_kernel_dim;
                let g_on = self.buf(ar, t * vd)?;
                self.gemm(ar, true, gx, h, out, g_on, vd, t, false)?;
                back(ar, GDN_OUT, r.o_n, gx, g_on)?;
                let (g_o, g_z) = (self.buf(ar, t * vd)?, self.buf(ar, t * vd)?);
                let (rows, gdu, eps) = ((t * nv) as u32, GD as u32, c.rms_norm_eps as f32);
                self.ew(
                    self.k.gnorm_back,
                    t * nv * 32,
                    &mut args![r.o, r.z, *norm_w, g_on, g_o, g_z, rows, gdu, eps],
                )?;
                let g_c = self.buf(ar, t * cd)?;
                let (g_qn, g_kn) = (self.buf(ar, GG * nv * t * GD)?, self.buf(ar, GG * nv * t * GD)?);
                let (g_b, g_a) = (self.buf(ar, t * nv)?, self.buf(ar, t * nv)?);
                let (g_bp, g_dp) = (self.buf(ar, GG * t * nv)?, self.buf(ar, GG * t * nv)?);
                let scr = self.buf(ar, nv * CHUNK * GD * GD)?;
                let (tu, nku, nvu, cdu) = (t as u32, nk as u32, nv as u32, cd as u32);
                let gp = GdnP {
                    qn: r.qn,
                    kn: r.kq,
                    c: r.c,
                    beta: r.beta,
                    decay: r.decay,
                    states: r.states,
                    go: g_o,
                    scr,
                    gqn: g_qn,
                    gkn: g_kn,
                    gc: g_c,
                    gbp: g_bp,
                    gdp: g_dp,
                    t: tu,
                    nk: nku,
                    nv: nvu,
                    cd: cdu,
                    ch: CHUNK as u32,
                    ..GdnP::default()
                };
                self.launch(self.k.gdn_back, (nv as u32, GG as u32, 1), 256, &mut args![gp])?;
                self.ew(
                    self.k.ab_back,
                    t * nv,
                    &mut args![g_bp, g_dp, r.beta, r.decay, r.a, *coef, *dtb, g_b, g_a, tu, nvu],
                )?;
                let qs = (GD as f32).powf(-0.5);
                self.ew(
                    self.k.prep_back,
                    t * nk * 2 * 32,
                    &mut args![r.c, g_qn, g_kn, g_c, tu, nku, nvu, gdu, cdu, qs],
                )?;
                let ncd = (t * cd) as u64;
                self.ew(self.k.silu_back, t * cd, &mut args![g_c, r.pre, ncd])?;
                let g_qkv = self.buf(ar, t * cd)?;
                let kcu = kc as u32;
                self.ew(self.k.conv_back, t * cd, &mut args![g_c, *conv_w, g_qkv, tu, cdu, kcu])?;
                if !lowest {
                    self.gemm(ar, true, g_qkv, cd, qkv, g_hn, h, t, false)?;
                    self.gemm(ar, true, g_z, vd, z, g_hn, h, t, true)?;
                    self.gemm(ar, true, g_b, nv, b, g_hn, h, t, true)?;
                    self.gemm(ar, true, g_a, nv, a, g_hn, h, t, true)?;
                }
                back(ar, GDN_QKV, r.hn, g_qkv, gin)?;
                back(ar, GDN_Z, r.hn, g_z, gin)?;
                back(ar, GDN_B, r.hn, g_b, gin)?;
                back(ar, GDN_A, r.hn, g_a, gin)?;
            }
        }
        if !lowest {
            self.rms_back(x_in, dl.ln_in, g_hn, gx, t, h, true)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::QwenConfig;
    use crate::lora_train::QWEN35_TARGETS;
    use crate::lora_train::qwen35::Hybrid;
    use crate::model::Quant;
    use crate::safetensors::ModelFiles;

    /// A backend of the tests' own (None without an NVIDIA device).
    fn backend() -> Option<&'static CudaBackend> {
        static BE: std::sync::OnceLock<Option<&'static CudaBackend>> = std::sync::OnceLock::new();
        *BE.get_or_init(|| {
            let plat = crate::platform::detect();
            let g = plat.gpus.iter().find(|g| g.kind == crate::platform::GpuKind::Cuda)?;
            match CudaBackend::new(g.index) {
                Ok(b) => Some(&*Box::leak(Box::new(b))),
                Err(e) if e.to_string().starts_with("libnvrtc") => None,
                Err(e) => panic!("{e}"),
            }
        })
    }

    /// The tiny Qwen3.5 checkpoint with heads of 128 (`qwen::tiny::write`): three Gated DeltaNet
    /// layers and a gated attention layer.
    fn tiny(tag: &str) -> QwenModel<'static> {
        let dir = std::env::temp_dir().join(format!("oxinfer-lora-cuda-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        crate::qwen::tiny::write(&dir, false, false).unwrap();
        let files: &'static ModelFiles = Box::leak(Box::new(ModelFiles::open(&dir, true).unwrap()));
        QwenModel::load(QwenConfig::load(&dir).unwrap(), files, Quant::Bf16).unwrap()
    }

    fn toks(n: usize, seed: u32) -> Vec<u32> {
        (0..n as u32).map(|i| (i * 37 + seed * 101 + i * i * 7 + 5) % 256).collect()
    }

    /// A rank-4 adapter on every target of `layers` (None: all), `B` nonzero.
    fn adapter(m: &QwenModel, seed: u64, layers: Option<&[usize]>) -> Adapter {
        let targets: Vec<String> = QWEN35_TARGETS.iter().map(|s| s.to_string()).collect();
        let mut ad = Adapter::new(m, 4, 8.0, &targets, layers, seed).unwrap();
        let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        for md in &mut ad.mods {
            for v in md.bt.iter_mut() {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                *v = ((s >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 0.2;
            }
        }
        ad
    }

    fn rel(a: &[f32], b: &[f32]) -> f64 {
        let d: f64 = a.iter().zip(b).map(|(x, y)| ((x - y) as f64).powi(2)).sum();
        let n: f64 = b.iter().map(|y| (*y as f64).powi(2)).sum();
        (d / n.max(1e-30)).sqrt()
    }

    fn worst(a: &Grads, b: &Grads) -> f64 {
        a.iter()
            .zip(b)
            .map(|(x, y)| rel(&x.0, &y.0).max(rel(&x.1, &y.1)))
            .fold(0.0, f64::max)
    }

    fn bits(g: &Grads) -> Vec<u32> {
        g.iter().flat_map(|(a, b)| a.iter().chain(b)).map(|v| v.to_bits()).collect()
    }

    /// The CUDA passes against the CPU trainer's: loss, logits and every gradient tensor, for a
    /// rewarded and a penalized episode over several of the delta rule's chunks; the same bits
    /// again, and from records kept or rebuilt per layer.
    #[test]
    fn lora_cuda_matches_cpu_trainer() {
        let Some(be) = backend() else {
            eprintln!("no CUDA device: skipped");
            return;
        };
        let m = tiny("grads");
        let ad = adapter(&m, 7, None);
        let cpu = Hybrid::new(&m, 0).unwrap();
        let gpu = CudaHybrid::with_backend(&m, be).unwrap();
        let obj = Objective::new(4.0);
        for (w, p, c) in [(1.0f32, 70, 130), (-0.5, 40, 60)] {
            let ep = Episode::new("e", toks(p, 1), toks(c, 2), w);
            let (mut gc, mut gg) = (ad.zero_grads(), ad.zero_grads());
            let lc = cpu.episode(Some(&ad), &ep, obj, Some((&mut gc, 0.7))).unwrap();
            let lg = gpu.episode(Some(&ad), &ep, obj, Some((&mut gg, 0.7))).unwrap();
            let e = worst(&gg, &gc);
            eprintln!("weight {w}: loss {lc:.6} / {lg:.6}, worst gradient tensor {e:.2e}");
            assert!((lc - lg).abs() <= 1e-4 * lc.abs().max(1e-3), "loss {lc} {lg}");
            assert!(e < 2e-3, "worst gradient tensor {e:.3e} from the CPU's");
            let mut again = ad.zero_grads();
            let l2 = gpu.episode(Some(&ad), &ep, obj, Some((&mut again, 0.7))).unwrap();
            assert_eq!((l2.to_bits(), bits(&again)), (lg.to_bits(), bits(&gg)), "a second run");
            gpu.record_limit.set(Some(0));
            let mut rebuilt = ad.zero_grads();
            let l3 = gpu.episode(Some(&ad), &ep, obj, Some((&mut rebuilt, 0.7))).unwrap();
            gpu.record_limit.set(None);
            assert_eq!((l3.to_bits(), bits(&rebuilt)), (lg.to_bits(), bits(&gg)), "records rebuilt");
        }
        let t = toks(150, 3);
        let lc = cpu.logits(Some(&ad), &t);
        let lg = gpu.logits(Some(&gpu.upload(&ad).unwrap()), &t).unwrap();
        let d = lc.iter().zip(&lg).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        eprintln!("logits within {d:.2e}");
        assert!(d < 2e-3, "logits within {d}");
    }

    /// The tiled attention kernels against those of a warp per query: episodes shorter than a
    /// tile, of whole tiles and not, logits and every gradient tensor.
    #[test]
    fn lora_cuda_tiled_attention_matches_warp_kernels() {
        let Some(be) = backend() else { return };
        let m = tiny("tiles");
        let ad = adapter(&m, 11, None);
        let gpu = CudaHybrid::with_backend(&m, be).unwrap();
        let obj = Objective::new(4.0);
        for (w, p, c) in [(1.0f32, 9, 20), (1.0, 64, 64), (-0.7, 100, 157), (1.0, 31, 290)] {
            let ep = Episode::new("e", toks(p, 8), toks(c, 9), w);
            let (mut gt, mut gw) = (ad.zero_grads(), ad.zero_grads());
            let lt = gpu.episode(Some(&ad), &ep, obj, Some((&mut gt, 1.0))).unwrap();
            gpu.warp_attn.set(true);
            let lw = gpu.episode(Some(&ad), &ep, obj, Some((&mut gw, 1.0))).unwrap();
            gpu.warp_attn.set(false);
            let e = worst(&gt, &gw);
            eprintln!("{} tokens: loss tiled {lt:.7} warp {lw:.7}, worst gradient tensor {e:.2e}", p + c);
            assert!((lt - lw).abs() <= 1e-5 * lw.abs().max(1e-3), "loss {lt} {lw}");
            assert!(e < 1e-4, "worst gradient tensor {e:.3e}");
        }
        let t = toks(333, 3);
        let d = gpu.upload(&ad).unwrap();
        let lt = gpu.logits(Some(&d), &t).unwrap();
        gpu.warp_attn.set(true);
        let lw = gpu.logits(Some(&d), &t).unwrap();
        let diff = lt.iter().zip(&lw).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        eprintln!("logits within {diff:.2e}");
        assert!(diff < 1e-4, "logits within {diff}");
    }

    /// An adapter from layer 2 up: the backward stops there, with the CPU trainer's gradients.
    #[test]
    fn lora_cuda_stops_at_the_lowest_layer() {
        let Some(be) = backend() else { return };
        let m = tiny("low");
        let ad = adapter(&m, 5, Some(&[2, 3]));
        let cpu = Hybrid::new(&m, 2).unwrap();
        let gpu = CudaHybrid::with_backend(&m, be).unwrap();
        let ep = Episode::new("e", toks(30, 4), toks(50, 5), 1.0);
        let obj = Objective::new(4.0);
        let (mut gc, mut gg) = (ad.zero_grads(), ad.zero_grads());
        cpu.episode(Some(&ad), &ep, obj, Some((&mut gc, 1.0))).unwrap();
        gpu.episode(Some(&ad), &ep, obj, Some((&mut gg, 1.0))).unwrap();
        let e = worst(&gg, &gc);
        assert!(e < 2e-3, "worst gradient tensor {e:.3e}");
    }

    /// Steps of the device's optimizer against the host's AdamW (with clipping) on the same
    /// gradients.
    #[test]
    fn lora_cuda_optimizer_matches_host() {
        let Some(be) = backend() else { return };
        let m = tiny("opt");
        let ad = adapter(&m, 9, None);
        let gpu = CudaHybrid::with_backend(&m, be).unwrap();
        let ep = Episode::new("e", toks(20, 6), toks(30, 7), 1.0);
        let obj = Objective::new(4.0);
        let mut host = ad.clone();
        let mut opt = crate::lora_train::AdamW::new(&host, 1e-2, 0.1);
        let mut dev = gpu.upload(&ad).unwrap();
        for _ in 0..3 {
            let mut g = host.zero_grads();
            gpu.episode(Some(&host), &ep, obj, Some((&mut g, 1.0))).unwrap();
            let nh = crate::lora_train::clip_grads(&mut g, 0.05);
            opt.step(&mut host, &g);
            gpu.accumulate(&dev, &ep, obj, 1.0).unwrap();
            let nd = dev.step(1e-2, 0.1, 0.05).unwrap();
            assert!((nh - nd).abs() <= 1e-3 * nh, "norms {nh} {nd}");
        }
        let mut back = ad.clone();
        dev.download(&mut back).unwrap();
        for ((_, _, a, b), (_, _, a2, b2)) in host.modules().zip(back.modules()) {
            assert!(rel(a2, a) < 1e-4 && rel(b2, b) < 1e-4, "{} {}", rel(a2, a), rel(b2, b));
        }
    }

    /// The training loop with the optimizer kept on the device ([`Passes::optimizer`]) against
    /// the same run with the host's: the same step losses and gradient norms as logged, both adapters
    /// written, their matrices within 1e-3 of each other.
    #[test]
    fn lora_cuda_loop_keeps_the_optimizer_on_the_device() {
        let Some(be) = backend() else { return };
        let m = tiny("loop");
        let dir = std::env::temp_dir().join(format!("oxinfer-lora-cuda-loop-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let (mut el, mut ol) = (String::new(), String::new());
        for i in 0..10u32 {
            let reward = if i % 3 == 2 { -1.0 } else { 1.0 };
            let id = format!("e{i}");
            el += &format!(
                "{}\n",
                serde_json::json!({"id": id, "prompt_tokens": toks(12 + i as usize, i), "completion_tokens": toks(20, 50 + i % 2)})
            );
            ol += &format!("{}\n", serde_json::json!({"id": id, "reward": reward, "kind": "tests"}));
        }
        std::fs::write(dir.join("episodes.jsonl"), el).unwrap();
        std::fs::write(dir.join("outcomes.jsonl"), ol).unwrap();
        let targets: Vec<String> = QWEN35_TARGETS.iter().map(|s| s.to_string()).collect();
        let mut runs = Vec::new();
        for host in [false, true] {
            let out = dir.join(if host { "host" } else { "device" });
            let paths = crate::lora_train::Paths::new(dir.join("episodes.jsonl"), dir.join("outcomes.jsonl"), &out);
            let opts = crate::lora_train::TrainOptions {
                targets: targets.clone(),
                rank: 4,
                alpha: 8.0,
                lr: 3e-3,
                steps: 6,
                batch: 3,
                weight_decay: 0.01,
                force: true,
                host_optimizer: host,
                ..Default::default()
            };
            let mut steps = Vec::new();
            let rep = crate::lora_train::run_with(
                &m,
                &|_| Ok(Box::new(CudaHybrid::with_backend(&m, be)?) as Box<dyn Passes + '_>),
                "tiny",
                &paths,
                &[],
                &opts,
                &mut |l| {
                    if l.starts_with("step ") {
                        let f: Vec<f64> = l.split([' ', ',']).filter_map(|w| w.parse::<f64>().ok()).collect();
                        steps.push((f[0], f[1]));
                    }
                },
            )
            .unwrap();
            assert_eq!(rep.device_optimizer, !host);
            assert!(rep.written);
            runs.push((steps, Adapter::load(&m, &out).unwrap(), rep.train_loss_after));
        }
        let ((sd, ad_d, ld), (sh, ad_h, lh)) = (&runs[0], &runs[1]);
        assert_eq!(sd.len(), 6);
        for ((l1, n1), (l2, n2)) in sd.iter().zip(sh) {
            eprintln!("step loss {l1} / {l2}, norm {n1} / {n2}");
            // (As logged: the loss to 5 decimals, the norm to 4.)
            assert!((l1 - l2).abs() <= 2e-5 + 1e-4 * l2.abs() && (n1 - n2).abs() <= 2e-4 + 1e-4 * n2.abs());
        }
        for ((_, _, a, b), (_, _, a2, b2)) in ad_h.modules().zip(ad_d.modules()) {
            assert!(rel(a2, a) < 1e-3 && rel(b2, b) < 1e-3, "{} {}", rel(a2, a), rel(b2, b));
        }
        eprintln!("training loss after: device {ld:.6} host {lh:.6}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
