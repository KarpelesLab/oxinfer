//! Convolutional VAEs on CUDA with the activations kept on the device: float32 frames
//! (`[pixels][channels]`) in device buffers, one launch per convolution or norm instead of a
//! round trip through host memory per layer (`gpu::Backend::conv2d`). A model walks its own
//! layers over a [`Pass`]: [`Pass::conv`] (a 2D convolution, or a causal 3D one reading its up
//! to three input frames where they are; the 2x nearest upsampling in front of a convolution is
//! part of its input addressing, the bias and a residual part of its output), [`Pass::linear`]
//! (a 1x1 one from a linear layer), [`Pass::rms`] (channel RMS norm, then SiLU) and
//! [`Pass::group_norm`] (statistics in float64, then SiLU). The middle block's attention runs
//! on the device for MAGI-2 and for aligned SD frames. Other shapes go through the host with
//! [`Pass::download`] / [`Pass::upload`].
//!
//! The products run on the tensor cores: the weights as float16 (times a power of two per layer:
//! exact for the bf16-rounded kernels these VAEs run with, but for weights 2^30 times smaller
//! than their layer's largest, which the upload checks), an
//! activation as two halves `hi + lo 2^-11` after a power of two per frame, two products per
//! step accumulated in float32 (about 1e-6 of the float32 result; `OXINFER_VAE_GPU_HALF=1`: the
//! activation as one half, one product a step). A layer whose weights are not
//! exact in float16, and every layer with `OXINFER_VAE_GPU_F32=1`, runs the float32 FMA kernel
//! on float32 weights instead, which differs from the host only by the order of the sums.
//! Frame allocations and releases are queued on the engine stream. Older drivers and
//! `OXINFER_VAE_GPU_ASYNC=0` reuse buffers of each size until the pass ends. On discrete
//! cards a pass also releases the weights. A pass that cannot run (out
//! of device memory, a kernel error) returns `None`: the caller's host path runs.
//!
//! Used by [`crate::longcat_avatar::vae`] (the Wan 2.1 video VAE), [`crate::qwen_image::vae`]
//! (the same network on one frame) and [`crate::sd::vae`] (`AutoencoderKL`: Stable Diffusion's,
//! SD 3's and FLUX.1's).

use crate::cuda::CudaBackend;

#[path = "cuda_ltx_vae.rs"]
pub(crate) mod ltx;
use crate::sd::ops::Conv;
use anyhow::{Result, anyhow, bail};
use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::{CString, c_char, c_int, c_void};
use std::rc::Rc;
use std::sync::Mutex;

dlsym::library! {
    /// The driver entry points this engine calls.
    struct Cuh {
        unsafe extern "C" {
            fn cuMemAlloc_v2(ptr: *mut u64, bytes: usize) -> c_int;
            fn cuMemFree_v2(ptr: u64) -> c_int;
            #[optional]
            fn cuMemAllocAsync(ptr: *mut u64, bytes: usize, stream: *mut c_void) -> c_int;
            #[optional]
            fn cuMemFreeAsync(ptr: u64, stream: *mut c_void) -> c_int;
            fn cuMemcpyHtoD_v2(dst: u64, src: *const c_void, bytes: usize) -> c_int;
            fn cuMemcpyDtoH_v2(dst: *mut c_void, src: u64, bytes: usize) -> c_int;
            fn cuStreamCreate(stream: *mut *mut c_void, flags: u32) -> c_int;
            fn cuStreamSynchronize(stream: *mut c_void) -> c_int;
            fn cuStreamDestroy_v2(stream: *mut c_void) -> c_int;
            fn cuModuleGetFunction(f: *mut *mut c_void, module: *mut c_void, name: *const c_char) -> c_int;
            fn cuModuleUnload(module: *mut c_void) -> c_int;
            fn cuCtxSetCurrent(ctx: *mut c_void) -> c_int;
            fn cuLaunchKernel(
                f: *mut c_void, gx: u32, gy: u32, gz: u32, bx: u32, by: u32, bz: u32,
                shmem: u32, stream: *mut c_void, params: *mut *mut c_void, extra: *mut *mut c_void,
            ) -> c_int;
        }
    }
}

type F = *mut c_void;

fn debug(why: &str) {
    if std::env::var("OXINFER_GPU_PLAN_DEBUG").is_ok_and(|v| v != "0") {
        eprintln!("[vae cuda: {why}]");
    }
}

fn bytes_of(v: &[f32]) -> &[u8] {
    // SAFETY: plain numeric slices.
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
}

/// `VConvP` of `cuda_vae.cu`.
#[repr(C)]
struct VConvP {
    x: [u64; 3],
    w: u64,
    bias: u64,
    add: u64,
    y: u64,
    h: u32,
    wd: u32,
    cin: u32,
    xstride: u32,
    xoff: u32,
    k: u32,
    kt: u32,
    stride: u32,
    pad: u32,
    up: u32,
    ow: u32,
    npix: u32,
    cout: u32,
    pad2: u32,
}

/// `VConvHP` of `cuda_vae.cu`.
#[repr(C)]
struct VConvHP {
    x: [u64; 3],
    m: [u64; 3],
    w: u64,
    bias: u64,
    add: u64,
    y: u64,
    winv: f32,
    h: u32,
    wd: u32,
    cin: u32,
    xstride: u32,
    xoff: u32,
    k: u32,
    kt: u32,
    stride: u32,
    pad: u32,
    up: u32,
    ow: u32,
    npix: u32,
    cout: u32,
    wl: u64,
}

/// A convolution's weights on the device: rows of `taps * cin` values (`cin`: the layer's
/// channels per frame rounded up to a multiple of 32), a multiple of 64 of them (zero rows after
/// the real ones, and between the two halves of a layer whose outputs are read as two frames),
/// and a bias per row. The values are float16 times `1 / winv`, or float32 (`half` false).
#[derive(Clone, Copy)]
struct DConv {
    w: u64,
    /// The second halves of float32 weights as two (`vconv_h3`; 0: none).
    wl: u64,
    half: bool,
    winv: f32,
    bias: u64,
    cin: usize,
    /// Floats per pixel of the output: the outputs rounded up to a multiple of 32 (each half).
    cout: usize,
}

#[derive(Default)]
struct State {
    convs: HashMap<usize, DConv>,
    gains: HashMap<usize, u64>,
    owned: Vec<u64>,
}

pub(crate) struct Engine {
    x: Cuh,
    ctx: *mut c_void,
    module: F,
    stream: F,
    conv: F,
    conv_h: F,
    /// `vconv_h1`: the activations as one half each.
    conv_h1: F,
    /// `vconv_h3`: float32 weights as two halves (passes with [`Pass::split_rows`]).
    conv_h3: F,
    max: F,
    rms: F,
    gn_part: F,
    gn_fin: F,
    gn: F,
    /// `magi2::wan_vae`'s: frame sums, `AvgDown3D` / `DupUp3D`, the attention's pieces.
    add: F,
    relu: F,
    fold_down: F,
    fold_up: F,
    qkv_part: F,
    softmax: F,
    /// SD uses the same kernels as the backend's per-operation attention.
    transpose: F,
    dense_attention: [F; 2],
    /// Float32 products only.
    f32_only: bool,
    /// One product a step (`OXINFER_VAE_GPU_HALF=1`): the activations rounded to half instead
    /// of split into two.
    one_product: bool,
    /// Try the stream-ordered allocator for temporary frames.
    ordered: bool,
    state: Mutex<State>,
}

// SAFETY: the raw pointers are driver handles; every use binds the context and goes through
// `state`'s lock.
unsafe impl Send for Engine {}
unsafe impl Sync for Engine {}

impl Drop for Engine {
    fn drop(&mut self) {
        unsafe {
            if self.x.cuCtxSetCurrent(self.ctx) != 0 {
                return;
            }
            self.x.cuStreamSynchronize(self.stream);
            for p in self.state.get_mut().unwrap().owned.drain(..) {
                self.x.cuMemFree_v2(p);
            }
            self.x.cuStreamDestroy_v2(self.stream);
            self.x.cuModuleUnload(self.module);
        }
    }
}

/// The device buffers of one pass. Only synchronous allocations need
/// explicit reuse by size and release at the end of the pass.
#[derive(Default)]
struct Pool {
    free: RefCell<Vec<(usize, u64)>>,
    all: RefCell<Vec<u64>>,
    /// Bytes in live stream-ordered allocations and the synchronous pool.
    bytes: std::cell::Cell<usize>,
    peak: std::cell::Cell<usize>,
    synchronous: std::cell::Cell<bool>,
}

struct Buf<'p> {
    p: u64,
    bytes: usize,
    /// The floats written.
    floats: usize,
    /// Where the largest |value| is, once a convolution asked.
    max: RefCell<Option<Rc<Buf<'p>>>>,
    pool: &'p Pool,
    ordered: Option<&'p Engine>,
}

impl Drop for Buf<'_> {
    fn drop(&mut self) {
        if let Some(e) = self.ordered {
            // All uses, including kernels launched before the last Rc was
            // dropped, precede this free on the same stream. Host transfers
            // synchronize before touching frame data.
            if unsafe { e.x.cuMemFreeAsync(self.p, e.stream) } == Some(0) {
                self.pool.bytes.set(self.pool.bytes.get() - self.bytes);
            } else {
                // Defer to cuMemFree after the final stream synchronization.
                self.pool.all.borrow_mut().push(self.p);
                self.pool.synchronous.set(true);
            }
            return;
        }
        // Launches run in order on one stream: a kernel queued later may take the buffer.
        self.pool.free.borrow_mut().push((self.bytes, self.p));
    }
}

/// A frame on the device: `stride` floats per pixel, its channels from `off` on (zeros after
/// them up to a multiple of 32).
#[derive(Clone)]
pub(crate) struct DFrame<'p> {
    buf: Rc<Buf<'p>>,
    off: usize,
    stride: usize,
}

impl DFrame<'_> {
    /// Half `i` of the channels of an [`Out::Halves`] output as a frame (in the same buffer).
    pub(crate) fn half(&self, i: usize) -> Self {
        DFrame {
            buf: self.buf.clone(),
            off: i * self.stride / 2,
            stride: self.stride,
        }
    }
}

/// A convolution as the engine reads it: its shape, the key its device copy is kept under (the
/// backing weight allocation's address) and its rows `[cout][ky][kx][cin]` with the bias.
struct Kern<'a> {
    key: usize,
    k: usize,
    cin: usize,
    cout: usize,
    pads: (usize, usize),
    rows: &'a dyn Fn() -> Option<Rows<'a>>,
}

/// A layer's float32 rows and its bias.
type Rows<'a> = (Vec<f32>, Option<&'a [f32]>);

/// What a convolution's output is.
#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Out {
    /// A frame for the next layer (zero channels up to a multiple of 32).
    Frame,
    /// Two frames' channels, each half as [`Out::Frame`].
    Halves,
    /// The convolution's channels alone.
    Dense,
}

impl Engine {
    /// The engine on the active backend when that is CUDA, unless the variable `off` is `0`.
    pub(crate) fn new(off: &str) -> Option<Engine> {
        if std::env::var(off).is_ok_and(|v| v == "0") {
            return None;
        }
        let be = crate::gpu::active()?.as_any()?.downcast_ref::<CudaBackend>()?;
        match Self::build(be) {
            Ok(e) => Some(e),
            Err(e) => {
                debug(&format!("{e:#}"));
                None
            }
        }
    }

    pub(crate) fn build(be: &CudaBackend) -> Result<Engine> {
        let x: Cuh = {
            use dlsym::Bindings;
            // SAFETY: libcuda is already initialised by the backend.
            unsafe { Cuh::open_first(crate::platform::gpu::cuda::CANDIDATES.iter().copied()) }.map_err(|e| anyhow!("libcuda: {e}"))?
        };
        let ctx = be.context().ok_or_else(|| anyhow!("no context"))?;
        let module = be.cached_module(include_str!("cuda_vae.cu"), "vae-{sm}", "cuda_vae.cu")?;
        let get = |name: &str| -> Result<F> {
            let cn = CString::new(name)?;
            let mut f = std::ptr::null_mut();
            if unsafe { x.cuModuleGetFunction(&mut f, module, cn.as_ptr()) } != 0 {
                bail!("kernel {name} missing");
            }
            Ok(f)
        };
        let (conv, conv_h, conv_h1, max, rms) = (get("vconv")?, get("vconv_h")?, get("vconv_h1")?, get("vmax")?, get("vrms")?);
        let conv_h3 = get("vconv_h3")?;
        let (gn_part, gn_fin, gn) = (get("vgn_part")?, get("vgn_fin")?, get("vgn")?);
        let relu = get("vrelu")?;
        let (add, fold_down, fold_up) = (get("vadd")?, get("vfold_down")?, get("vfold_up")?);
        let (qkv_part, softmax, transpose) = (get("vqkv_part")?, get("vsoftmax")?, get("vtranspose")?);
        let mut stream = std::ptr::null_mut();
        if unsafe { x.cuStreamCreate(&mut stream, 1) } != 0 {
            bail!("cuStreamCreate failed");
        }
        Ok(Engine {
            x,
            ctx,
            module,
            stream,
            conv,
            conv_h,
            conv_h1,
            conv_h3,
            max,
            rms,
            gn_part,
            gn_fin,
            gn,
            add,
            relu,
            fold_down,
            fold_up,
            qkv_part,
            softmax,
            transpose,
            dense_attention: be.vae_attention_kernels(),
            f32_only: std::env::var("OXINFER_VAE_GPU_F32").is_ok_and(|v| v != "0"),
            one_product: std::env::var("OXINFER_VAE_GPU_HALF").is_ok_and(|v| v != "0"),
            ordered: std::env::var("OXINFER_VAE_GPU_ASYNC").map_or(true, |v| v != "0"),
            state: Mutex::new(State::default()),
        })
    }

    fn htod(&self, dst: u64, src: &[u8]) -> Result<()> {
        crate::cuda::touch_before_upload(src);
        let ok = src.is_empty()
            || unsafe {
                self.x.cuMemcpyHtoD_v2(dst, src.as_ptr() as *const c_void, src.len()) == 0
                    && self.x.cuStreamSynchronize(std::ptr::null_mut()) == 0
            };
        if !ok {
            bail!("a copy to the device failed");
        }
        Ok(())
    }

    /// `v` in a buffer of its own that the engine keeps.
    fn keep(&self, st: &mut State, v: &[f32]) -> Result<u64> {
        self.keep_bytes(st, bytes_of(v))
    }

    fn keep_bytes(&self, st: &mut State, v: &[u8]) -> Result<u64> {
        let mut d = 0u64;
        if unsafe { self.x.cuMemAlloc_v2(&mut d, v.len().max(256)) } != 0 {
            bail!("out of device memory for the weights");
        }
        st.owned.push(d);
        self.htod(d, v)?;
        Ok(d)
    }

    fn free_weights(&self, st: &mut State) {
        unsafe { self.x.cuStreamSynchronize(self.stream) };
        for p in st.owned.drain(..) {
            unsafe { self.x.cuMemFree_v2(p) };
        }
        st.convs.clear();
        st.gains.clear();
    }

    /// `f` over a pass's buffers and the weights on the device.
    pub(crate) fn pass<T>(&self, f: impl FnOnce(&mut Pass) -> Result<T>) -> Option<T> {
        self.run(crate::cuda::integrated(), f)
    }

    /// Small, fixed VAEs such as TAEH3 can keep their filters between
    /// passes. The engine still releases the activations on every return.
    pub(crate) fn run<T>(&self, keep_weights: bool, f: impl FnOnce(&mut Pass) -> Result<T>) -> Option<T> {
        let mut st = self.state.lock().unwrap();
        if unsafe { self.x.cuCtxSetCurrent(self.ctx) } != 0 {
            return None;
        }
        let pool = Pool::default();
        let out = {
            let mut p = Pass {
                e: self,
                pool: &pool,
                st: &mut st,
                split_rows: false,
            };
            f(&mut p)
        };
        unsafe { self.x.cuStreamSynchronize(self.stream) };
        for p in pool.all.borrow_mut().drain(..) {
            unsafe { self.x.cuMemFree_v2(p) };
        }
        debug(&format!("a pass took {:.2} GB of buffers", pool.peak.get() as f64 / 1e9));
        if !keep_weights || out.is_err() {
            self.free_weights(&mut st);
        }
        match out {
            Ok(v) => Some(v),
            Err(e) => {
                debug(&format!("{e:#}; the host path runs"));
                None
            }
        }
    }
}

pub(crate) struct Pass<'p, 's> {
    e: &'p Engine,
    pool: &'p Pool,
    st: &'s mut State,
    /// [`Pass::conv`] takes a split float32 layer's float32 rows ([`Self::split_rows`]).
    split_rows: bool,
}

impl<'p> Pass<'p, '_> {
    /// On drivers with memory pools, releases can satisfy allocations of
    /// different sizes later on the same stream. If a driver declines, use
    /// the synchronous pool for the rest of this pass.
    fn alloc(&self, floats: usize, stride: usize) -> Result<DFrame<'p>> {
        let bytes = (floats * 4).next_multiple_of(256);
        let mut p = 0u64;
        let ordered =
            self.e.ordered && !self.pool.synchronous.get() && unsafe { self.e.x.cuMemAllocAsync(&mut p, bytes, self.e.stream) } == Some(0);
        if !ordered {
            self.pool.synchronous.set(true);
            p = self.cached(bytes)?;
        } else {
            self.pool.bytes.set(self.pool.bytes.get() + bytes);
        }
        self.pool.peak.set(self.pool.bytes.get().max(self.pool.peak.get()));
        Ok(DFrame {
            buf: Rc::new(Buf {
                p,
                bytes,
                floats,
                max: RefCell::new(None),
                pool: self.pool,
                ordered: ordered.then_some(self.e),
            }),
            off: 0,
            stride,
        })
    }

    fn cached(&self, bytes: usize) -> Result<u64> {
        let mut free = self.pool.free.borrow_mut();
        let p = match free.iter().position(|&(b, _)| b == bytes) {
            Some(i) => free.swap_remove(i).1,
            None => {
                let mut d = 0u64;
                if unsafe { self.e.x.cuMemAlloc_v2(&mut d, bytes) } != 0 {
                    // The idle buffers of other sizes go back to the device (once the kernels
                    // queued on them are done), then once more.
                    unsafe { self.e.x.cuStreamSynchronize(self.e.stream) };
                    let mut all = self.pool.all.borrow_mut();
                    for (b, p) in free.drain(..) {
                        unsafe { self.e.x.cuMemFree_v2(p) };
                        all.retain(|&q| q != p);
                        self.pool.bytes.set(self.pool.bytes.get() - b);
                    }
                    drop(all);
                    if unsafe { self.e.x.cuMemAlloc_v2(&mut d, bytes) } != 0 {
                        bail!("out of device memory for the frames");
                    }
                }
                self.pool.all.borrow_mut().push(d);
                self.pool.bytes.set(self.pool.bytes.get() + bytes);
                d
            }
        };
        Ok(p)
    }

    /// A host frame `[pixels][c]` on the device, with zero channels up to a multiple of 32.
    pub(crate) fn upload(&self, x: &[f32], c: usize) -> Result<DFrame<'p>> {
        let cp = c.next_multiple_of(32);
        let npix = x.len() / c;
        let f = self.alloc(npix * cp, cp)?;
        // The buffer may be one a queued kernel still reads: the copy is not in the stream's order.
        if unsafe { self.e.x.cuStreamSynchronize(self.e.stream) } != 0 {
            bail!("a kernel failed");
        }
        if cp == c {
            self.e.htod(f.buf.p, bytes_of(x))?;
        } else {
            let mut v = vec![0f32; npix * cp];
            for (o, s) in v.chunks_mut(cp).zip(x.chunks(c)) {
                o[..c].copy_from_slice(s);
            }
            self.e.htod(f.buf.p, bytes_of(&v))?;
        }
        Ok(f)
    }

    /// The first `c` channels of a frame's `npix` pixels.
    pub(crate) fn download(&self, f: &DFrame, npix: usize, c: usize) -> Result<Vec<f32>> {
        let mut v = vec![0f32; npix * f.stride];
        let ok = f.off == 0
            && unsafe {
                self.e.x.cuStreamSynchronize(self.e.stream) == 0
                    && self.e.x.cuMemcpyDtoH_v2(v.as_mut_ptr() as *mut c_void, f.buf.p, v.len() * 4) == 0
            };
        if !ok {
            bail!("a kernel or a copy from the device failed");
        }
        if f.stride != c {
            v = v.chunks(f.stride).flat_map(|p| p[..c].iter().copied()).collect();
        }
        Ok(v)
    }

    fn go(&self, f: F, grid: (u32, u32), threads: u32, args: &mut [*mut c_void]) -> Result<()> {
        let rc = unsafe {
            self.e.x.cuLaunchKernel(
                f,
                grid.0.max(1),
                grid.1.max(1),
                1,
                threads,
                1,
                1,
                0,
                self.e.stream,
                args.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        };
        if rc != 0 {
            bail!("a kernel launch failed ({rc})");
        }
        Ok(())
    }

    /// The weights of `c` (whose input is `kt` frames side by side) on the device; `halves`: its
    /// outputs are two frames' channels.
    fn weights(&mut self, c: &Kern, kt: usize, halves: bool) -> Result<DConv> {
        let key = c.key;
        if let Some(d) = self.st.convs.get(&key) {
            return Ok(*d);
        }
        let (rows, bias) = (c.rows)().ok_or_else(|| anyhow!("a kernel's rows cannot be read"))?;
        let cin = c.cin / kt;
        let (taps, cp) = (c.k * c.k * kt, cin.next_multiple_of(32));
        let n_in = taps * cin;
        // Where output `o` goes.
        let half = c.cout / 2;
        let row = |o: usize| {
            if halves && o >= half {
                half.next_multiple_of(32) + o - half
            } else {
                o
            }
        };
        let cout = if halves {
            2 * half.next_multiple_of(32)
        } else {
            c.cout.next_multiple_of(32)
        };
        let n_rows = cout.next_multiple_of(64);
        // (The rows, their largest weight and their halves a row at a time across the threads:
        // the same values as one pass over them, in a tenth of the time on 20 cores.)
        let row_len = taps * cp;
        let mut w = vec![0f32; n_rows * row_len];
        let mut b = vec![0f32; n_rows];
        let mut src = vec![usize::MAX; n_rows];
        for o in 0..rows.len() / n_in.max(1) {
            src[row(o)] = o;
            b[row(o)] = bias.map_or(0.0, |b| b[o]);
        }
        let max_bits = std::sync::atomic::AtomicU32::new(0);
        crate::kernels::for_chunks(&mut w, row_len, n_rows > 16, |dr, dst| {
            let o = src[dr];
            if o == usize::MAX {
                return;
            }
            for (t, g) in rows[o * n_in..(o + 1) * n_in].chunks(cin).enumerate() {
                dst[t * cp..t * cp + cin].copy_from_slice(g);
            }
            let m = dst.iter().fold(0f32, |m, v| m.max(v.abs()));
            // (`f32::max` passes NaNs over, as the one pass did; magnitudes order as their bits.)
            max_bits.fetch_max(m.to_bits(), std::sync::atomic::Ordering::Relaxed);
        });
        // Float16 after a power of two that brings the largest weight into [2^13, 2^14), when
        // that is every weight exactly, or within half of float16's smallest step (2^-25 against
        // a largest weight of 2^13: a weight 2^30 times smaller than the layer's largest, which
        // bf16-rounded float32 checkpoints do hold).
        let max = f32::from_bits(max_bits.into_inner());
        let (f, winv) = if max > 0.0 && max.is_finite() {
            let s = (13 - max.log2().floor() as i32).clamp(-100, 100);
            (2f32.powi(s), 2f32.powi(-s))
        } else {
            (1.0, 1.0)
        };
        let mut halves = vec![0u16; w.len()];
        let exact = std::sync::atomic::AtomicBool::new(true);
        {
            // (An address, so the closure is Sync; each task writes its own rows.)
            let out = halves.as_mut_ptr() as usize;
            let w = &w;
            crate::pool::run(n_rows, &|r| {
                let src = &w[r * row_len..(r + 1) * row_len];
                // SAFETY: row r of `halves` belongs to this task alone.
                let dst = unsafe { std::slice::from_raw_parts_mut((out as *mut u16).add(r * row_len), row_len) };
                let mut ok = true;
                for (h, &v) in dst.iter_mut().zip(src) {
                    *h = half::f16::from_f32(v * f).to_bits();
                    ok &= (half::f16::from_bits(*h).to_f32() - v * f).abs() <= 2f32.powi(-25);
                }
                if !ok {
                    exact.store(false, std::sync::atomic::Ordering::Relaxed);
                }
            });
        }
        let mut half = !self.e.f32_only && exact.into_inner();
        // A pass of float32 layers ([`Self::split_rows`]): their weights as two halves each,
        // `hi + lo 2^-11` (22 bits; three products a step).
        let mut wl = 0;
        if !half && !self.e.f32_only && self.split_rows {
            let mut lo = vec![0u16; w.len()];
            {
                let out = lo.as_mut_ptr() as usize;
                let (w, hs) = (&w, &halves);
                crate::pool::run(n_rows, &|r| {
                    // SAFETY: row r of `lo` belongs to this task alone.
                    let dst = unsafe { std::slice::from_raw_parts_mut((out as *mut u16).add(r * row_len), row_len) };
                    for ((l, &v), &h) in dst
                        .iter_mut()
                        .zip(&w[r * row_len..(r + 1) * row_len])
                        .zip(&hs[r * row_len..(r + 1) * row_len])
                    {
                        *l = half::f16::from_f32((v * f - half::f16::from_bits(h).to_f32()) * 2048.0).to_bits();
                    }
                });
            }
            // SAFETY: plain numeric slices.
            let bytes = unsafe { std::slice::from_raw_parts(lo.as_ptr() as *const u8, lo.len() * 2) };
            wl = self.e.keep_bytes(self.st, bytes)?;
            half = true;
        } else if !half && !self.e.f32_only {
            debug(&format!(
                "a {}x{} kernel of {} -> {} channels is not float16: float32 products",
                c.k, c.k, cin, c.cout
            ));
        }
        let d = DConv {
            wl,
            w: if half {
                // SAFETY: plain numeric slices.
                let bytes = unsafe { std::slice::from_raw_parts(halves.as_ptr() as *const u8, halves.len() * 2) };
                self.e.keep_bytes(self.st, bytes)?
            } else {
                self.e.keep(self.st, &w)?
            },
            half,
            winv,
            bias: self.e.keep(self.st, &b)?,
            cin: cp,
            cout,
        };
        self.st.convs.insert(key, d);
        Ok(d)
    }

    /// The convolution `c` of the frames `taps` (`None`: a zero frame) of `h` x `w`, upsampled
    /// 2x first with `up`; `add` is added to the output. `out`: the output as a frame for the
    /// next layer, as two frames' channels, or as the convolution's channels alone (to download).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn conv(
        &mut self,
        c: &Conv,
        taps: &[Option<&DFrame<'p>>],
        h: usize,
        w: usize,
        stride: usize,
        up: bool,
        add: Option<&DFrame<'p>>,
        out: Out,
    ) -> Result<(DFrame<'p>, usize, usize)> {
        self.conv_padded(c, c.pads(), taps, h, w, stride, up, add, out)
    }

    /// [`Self::conv`] with the zero padding given: `pads.0` rows / columns above and left of the
    /// input, `pads.1` below and right.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn conv_padded(
        &mut self,
        c: &Conv,
        pads: (usize, usize),
        taps: &[Option<&DFrame<'p>>],
        h: usize,
        w: usize,
        stride: usize,
        up: bool,
        add: Option<&DFrame<'p>>,
        out: Out,
    ) -> Result<(DFrame<'p>, usize, usize)> {
        let split = self.split_rows;
        let k = Kern {
            key: c.cuda_weight_key(),
            k: c.k,
            cin: c.cin,
            cout: c.cout,
            pads,
            rows: &|| if split { c.rows_f32_exact() } else { c.rows_f32() },
        };
        self.conv_kern(&k, taps, h, w, stride, up, add, out)
    }

    /// The linear layer `l` over every pixel of `x` (a 1x1 convolution: a ResNet's shortcut, an
    /// attention's projections), plus `add`.
    pub(crate) fn linear(
        &mut self,
        l: &crate::sd::ops::Linear,
        x: &DFrame<'p>,
        h: usize,
        w: usize,
        add: Option<&DFrame<'p>>,
        out: Out,
    ) -> Result<DFrame<'p>> {
        let k = Kern {
            key: l.cuda_weight_key(),
            k: 1,
            cin: l.n_in,
            cout: l.n_out,
            pads: (0, 0),
            rows: &|| l.rows_f32(),
        };
        Ok(self.conv_kern(&k, &[Some(x)], h, w, 1, false, add, out)?.0)
    }

    #[allow(clippy::too_many_arguments)]
    fn conv_kern(
        &mut self,
        c: &Kern,
        taps: &[Option<&DFrame<'p>>],
        h: usize,
        w: usize,
        stride: usize,
        up: bool,
        add: Option<&DFrame<'p>>,
        out: Out,
    ) -> Result<(DFrame<'p>, usize, usize)> {
        let kt = taps.len();
        if kt == 0 || kt > 3 {
            bail!("a convolution over {kt} frames");
        }
        let d = self.weights(c, kt, out == Out::Halves)?;
        let ys = if out == Out::Dense { c.cout } else { d.cout };
        let Some(first) = taps.iter().flatten().next() else {
            bail!("a convolution without an input frame");
        };
        let (xstride, xoff) = (first.stride, first.off);
        if taps.iter().flatten().any(|f| f.stride != xstride || f.off != xoff) || xstride < xoff + d.cin {
            bail!("a convolution's frames differ in layout");
        }
        let (before, after) = c.pads;
        let (ih, iw) = if up { (2 * h, 2 * w) } else { (h, w) };
        let (oh, ow) = ((ih + before + after - c.k) / stride + 1, (iw + before + after - c.k) / stride + 1);
        let y = self.alloc(oh * ow * ys, ys)?;
        let x = |i: usize| taps.get(i).copied().flatten().map_or(0, |f| f.buf.p);
        let p = VConvP {
            x: [x(0), x(1), x(2)],
            w: d.w,
            bias: d.bias,
            add: add.map_or(0, |a| a.buf.p),
            y: y.buf.p,
            h: h as u32,
            wd: w as u32,
            cin: d.cin as u32,
            xstride: xstride as u32,
            xoff: xoff as u32,
            k: c.k as u32,
            kt: kt as u32,
            stride: stride as u32,
            pad: before as u32,
            up: up as u32,
            ow: ow as u32,
            npix: (oh * ow) as u32,
            cout: ys as u32,
            pad2: 0,
        };
        if add.is_some_and(|a| a.off != 0 || a.stride != ys) {
            bail!("a residual of another layout");
        }
        let grid = ((oh * ow).div_ceil(64) as u32, ys.div_ceil(64) as u32);
        if !d.half {
            self.go(self.e.conv, grid, 256, &mut [&p as *const _ as *mut c_void])?;
            return Ok((y, oh, ow));
        }
        let mut m = [0u64; 3];
        for (m, f) in m.iter_mut().zip(taps) {
            if let Some(f) = f {
                *m = self.max_of(f)?;
            }
        }
        let p = VConvHP {
            x: p.x,
            m,
            w: p.w,
            bias: p.bias,
            add: p.add,
            y: p.y,
            winv: d.winv,
            h: p.h,
            wd: p.wd,
            cin: p.cin,
            xstride: p.xstride,
            xoff: p.xoff,
            k: p.k,
            kt: p.kt,
            stride: p.stride,
            pad: p.pad,
            up: p.up,
            ow: p.ow,
            npix: p.npix,
            cout: p.cout,
            wl: d.wl,
        };
        let f = if d.wl != 0 {
            self.e.conv_h3
        } else if self.e.one_product {
            self.e.conv_h1
        } else {
            self.e.conv_h
        };
        self.go(f, grid, 128, &mut [&p as *const _ as *mut c_void])?;
        Ok((y, oh, ow))
    }

    /// Where the largest |value| of `f`'s buffer is (computed at the first call).
    fn max_of(&mut self, f: &DFrame<'p>) -> Result<u64> {
        if let Some(m) = f.buf.max.borrow().as_ref() {
            return Ok(m.p);
        }
        let m = self.reduce_max(f.buf.p, f.buf.floats)?;
        let addr = m.p;
        *f.buf.max.borrow_mut() = Some(m);
        Ok(addr)
    }

    /// Largest magnitude of the frame, or of the per-pixel maxima from group norm.
    fn reduce_max(&self, x: u64, n: usize) -> Result<Rc<Buf<'p>>> {
        const CHUNK: usize = 1 << 16;
        let out = self.alloc(1, 1)?;
        let launch = |x: u64, n: usize, chunk: usize, to: u64, blocks: usize| {
            let (n, chunk) = (n as u64, chunk as u64);
            let mut args = [
                &x as *const _ as *mut c_void,
                &n as *const _ as *mut c_void,
                &chunk as *const _ as *mut c_void,
                &to as *const _ as *mut c_void,
            ];
            self.go(self.e.max, (blocks as u32, 1), 256, &mut args)
        };
        if n <= CHUNK {
            launch(x, n, n, out.buf.p, 1)?;
        } else {
            let nb = n.div_ceil(CHUNK);
            let part = self.alloc(nb, 1)?;
            launch(x, n, CHUNK, part.buf.p, nb)?;
            launch(part.buf.p, nb, nb, out.buf.p, 1)?;
        }
        Ok(out.buf)
    }

    /// Group norm of `x` over its `npix` pixels (`groups` groups of the `gamma.len()` channels,
    /// the statistics in float64), then SiLU with `silu`.
    pub(crate) fn group_norm(&mut self, n: &crate::gpu::unet::Norm, x: &DFrame<'p>, npix: usize, silu: bool) -> Result<DFrame<'p>> {
        let c = n.gamma.len();
        let stride = c.next_multiple_of(32);
        if x.off != 0 || x.stride != stride || n.groups == 0 || !c.is_multiple_of(n.groups) || n.beta.len() != c {
            bail!("a group norm over a frame of another layout");
        }
        let key = n.gamma.as_ptr() as usize;
        let gb = match self.st.gains.get(&key) {
            Some(g) => *g,
            None => {
                let mut v = vec![0f32; 2 * stride];
                v[..c].copy_from_slice(n.gamma);
                v[stride..stride + c].copy_from_slice(n.beta);
                let g = self.e.keep(self.st, &v)?;
                self.st.gains.insert(key, g);
                g
            }
        };
        const CHUNK: usize = 4096;
        let nchunk = npix.div_ceil(CHUNK).max(1);
        // Doubles: two floats each.
        let (part, st) = (self.alloc(nchunk * n.groups * 4, 1)?, self.alloc(n.groups * 2, 1)?);
        let y = self.alloc(npix * stride, stride)?;
        let (su, cu, cpg, nu, ch) = (stride as u32, c as u32, (c / n.groups) as u32, npix as u32, CHUNK as u32);
        let (nc, gr, count, eps, sl) = (nchunk as u32, n.groups as u32, (npix * (c / n.groups)) as f64, n.eps, silu as u32);
        self.go(
            self.e.gn_part,
            (gr, nc),
            256,
            &mut [
                &x.buf.p as *const _ as *mut c_void,
                &su as *const _ as *mut c_void,
                &cpg as *const _ as *mut c_void,
                &nu as *const _ as *mut c_void,
                &ch as *const _ as *mut c_void,
                &part.buf.p as *const _ as *mut c_void,
            ],
        )?;
        self.go(
            self.e.gn_fin,
            (gr, 1),
            32,
            &mut [
                &part.buf.p as *const _ as *mut c_void,
                &nc as *const _ as *mut c_void,
                &gr as *const _ as *mut c_void,
                &count as *const _ as *mut c_void,
                &eps as *const _ as *mut c_void,
                &st.buf.p as *const _ as *mut c_void,
            ],
        )?;
        // Every normalized SD frame feeds one or more convolutions. Have the norm
        // record a maximum per pixel while its output is still in registers.
        let peak = (!self.e.f32_only).then(|| self.alloc(npix, 1)).transpose()?;
        let peak_addr = peak.as_ref().map_or(0, |p| p.buf.p);
        self.go(
            self.e.gn,
            (npix.div_ceil(8) as u32, 1),
            256,
            &mut [
                &x.buf.p as *const _ as *mut c_void,
                &st.buf.p as *const _ as *mut c_void,
                &gb as *const _ as *mut c_void,
                &y.buf.p as *const _ as *mut c_void,
                &su as *const _ as *mut c_void,
                &cu as *const _ as *mut c_void,
                &cpg as *const _ as *mut c_void,
                &nu as *const _ as *mut c_void,
                &sl as *const _ as *mut c_void,
                &peak_addr as *const _ as *mut c_void,
            ],
        )?;
        if let Some(peak) = peak {
            *y.buf.max.borrow_mut() = Some(self.reduce_max(peak.buf.p, npix)?);
        }
        Ok(y)
    }

    /// `x / max(|x|, 1e-12) * g` per pixel (`g`: a gain per channel), then SiLU with `silu`.
    pub(crate) fn rms(&mut self, g: &[f32], x: &DFrame<'p>, npix: usize, silu: bool) -> Result<DFrame<'p>> {
        self.rms_eps(g, x, npix, 0.0, silu as u32)
    }

    /// `x / max(sqrt(|x|^2 + eps2), 1e-12) * g` per pixel, then `act` (0 none, 1 SiLU, 2 ReLU).
    pub(crate) fn rms_eps(&mut self, g: &[f32], x: &DFrame<'p>, npix: usize, eps2: f32, act: u32) -> Result<DFrame<'p>> {
        let gains = g;
        let c = gains.len().next_multiple_of(32);
        if x.off != 0 || x.stride != c {
            bail!("a norm over a frame of another layout");
        }
        let key = gains.as_ptr() as usize;
        let g = match self.st.gains.get(&key) {
            Some(g) => *g,
            None => {
                let mut g = gains.to_vec();
                g.resize(c, 0.0);
                let g = self.e.keep(self.st, &g)?;
                self.st.gains.insert(key, g);
                g
            }
        };
        let y = self.alloc(npix * c, c)?;
        let (cu, nu, su) = (c as u32, npix as u32, act);
        let mut args = [
            &x.buf.p as *const _ as *mut c_void,
            &g as *const _ as *mut c_void,
            &y.buf.p as *const _ as *mut c_void,
            &cu as *const _ as *mut c_void,
            &nu as *const _ as *mut c_void,
            &su as *const _ as *mut c_void,
            &eps2 as *const _ as *mut c_void,
        ];
        self.go(self.e.rms, (npix.div_ceil(8) as u32, 1), 256, &mut args)?;
        Ok(y)
    }
    /// From now on in this pass, a split float32 layer's convolutions take its float32 rows (the
    /// float32 kernel, for weights that are not float16 exactly) instead of declining the pass.
    pub(crate) fn split_rows(&mut self) {
        self.split_rows = true;
    }

    fn launch_flat(&self, f: F, n: usize, args: &mut [*mut c_void]) -> Result<()> {
        self.go(f, (n.div_ceil(256) as u32, 1), 256, args)
    }

    /// ReLU of one whole, unshared output frame. Modification invalidates
    /// the maximum used to scale it for subsequent tensor-core products.
    pub(crate) fn relu(&self, x: &mut DFrame<'p>, npix: usize) -> Result<()> {
        let n = npix.checked_mul(x.stride).ok_or_else(|| anyhow!("ReLU frame is too large"))?;
        let buf = Rc::get_mut(&mut x.buf).ok_or_else(|| anyhow!("shared ReLU input"))?;
        if x.off != 0 || n != buf.floats {
            bail!("partial ReLU frame");
        }
        *buf.max.get_mut() = None;
        let count = n as u64;
        let mut args = [&buf.p as *const _ as *mut c_void, &count as *const _ as *mut c_void];
        self.launch_flat(self.e.relu, n, &mut args)
    }

    /// `a + b`, two frames of one layout.
    pub(crate) fn add(&mut self, a: &DFrame<'p>, b: &DFrame<'p>, npix: usize) -> Result<DFrame<'p>> {
        if a.off != 0 || b.off != 0 || a.stride != b.stride {
            bail!("a sum of frames of different layouts");
        }
        let n = (npix * a.stride) as u64;
        let y = self.alloc(n as usize, a.stride)?;
        let mut args = [
            &a.buf.p as *const _ as *mut c_void,
            &b.buf.p as *const _ as *mut c_void,
            &y.buf.p as *const _ as *mut c_void,
            &n as *const _ as *mut c_void,
        ];
        self.launch_flat(self.e.add, n as usize, &mut args)?;
        Ok(y)
    }

    /// `AvgDown3D` of one output frame (`magi2::wan_vae`): `x` the `ft` input frames folded in
    /// (`None`: a zero frame), each `h` x `w` of `cin` channels, folded `fs` x `fs` in space into
    /// `cout` channels.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn fold_down(
        &mut self,
        x: [Option<&DFrame<'p>>; 2],
        h: usize,
        w: usize,
        cin: usize,
        cout: usize,
        ft: usize,
        fs: usize,
    ) -> Result<DFrame<'p>> {
        let xs = cin.next_multiple_of(32);
        if x.iter().flatten().any(|f| f.off != 0 || f.stride != xs) || ft > 2 || ft == 0 || fs == 0 {
            bail!("an AvgDown3D of another layout");
        }
        let (oh, ow, ys) = (h / fs, w / fs, cout.next_multiple_of(32));
        let y = self.alloc(oh * ow * ys, ys)?;
        let p = |i: usize| x[i].map_or(0u64, |f| f.buf.p);
        let (x0, x1) = (p(0), p(1));
        let v: [u32; 9] = [
            w as u32,
            xs as u32,
            cin as u32,
            cout as u32,
            ys as u32,
            ft as u32,
            fs as u32,
            ow as u32,
            (oh * ow) as u32,
        ];
        let mut args: Vec<*mut c_void> = vec![
            &x0 as *const _ as *mut c_void,
            &x1 as *const _ as *mut c_void,
            &y.buf.p as *const _ as *mut c_void,
        ];
        args.extend(v.iter().map(|a| a as *const _ as *mut c_void));
        self.launch_flat(self.e.fold_down, oh * ow * ys, &mut args)?;
        Ok(y)
    }

    /// `DupUp3D` (`magi2::wan_vae`): output frame `a` of the `ft` that input frame `x` (`h` x
    /// `w`, `cin` channels) unfolds to, `fs` x `fs` times larger, `cout` channels.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn fold_up(
        &mut self,
        x: &DFrame<'p>,
        h: usize,
        w: usize,
        cin: usize,
        cout: usize,
        ft: usize,
        fs: usize,
        a: usize,
    ) -> Result<DFrame<'p>> {
        let xs = cin.next_multiple_of(32);
        if x.off != 0 || x.stride != xs || a >= ft || fs == 0 {
            bail!("a DupUp3D of another layout");
        }
        let (oh, ow, ys) = (h * fs, w * fs, cout.next_multiple_of(32));
        let rep = cout * ft * fs * fs / cin;
        let y = self.alloc(oh * ow * ys, ys)?;
        let v: [u32; 10] = [
            w as u32,
            xs as u32,
            cout as u32,
            ys as u32,
            ft as u32,
            fs as u32,
            rep as u32,
            a as u32,
            ow as u32,
            (oh * ow) as u32,
        ];
        let mut args: Vec<*mut c_void> = vec![&x.buf.p as *const _ as *mut c_void, &y.buf.p as *const _ as *mut c_void];
        args.extend(v.iter().map(|a| a as *const _ as *mut c_void));
        self.launch_flat(self.e.fold_up, oh * ow * ys, &mut args)?;
        Ok(y)
    }

    /// `[n][cols]` float32 product `y = x w^T` on the float32 kernel: `x` `[n][cin]` (`cin` a
    /// multiple of 32), `w` `[rows][cin]` (`rows` a multiple of 64 covering `cols`), `zeros` a
    /// bias of at least `cols` zeros.
    fn gemm(&mut self, x: &DFrame<'p>, n: usize, cin: usize, w: u64, cols: usize, zeros: u64) -> Result<DFrame<'p>> {
        let y = self.alloc(n * cols, cols)?;
        let p = VConvP {
            x: [x.buf.p, 0, 0],
            w,
            bias: zeros,
            add: 0,
            y: y.buf.p,
            h: 1,
            wd: n as u32,
            cin: cin as u32,
            xstride: cin as u32,
            xoff: 0,
            k: 1,
            kt: 1,
            stride: 1,
            pad: 0,
            up: 0,
            ow: n as u32,
            npix: n as u32,
            cout: cols as u32,
            pad2: 0,
        };
        let grid = (n.div_ceil(64) as u32, cols.div_ceil(64) as u32);
        self.go(self.e.conv, grid, 256, &mut [&p as *const _ as *mut c_void])?;
        Ok(y)
    }

    /// Single-head, non-causal attention over three separate SD frames. With complete
    /// 64x64 tiles, Q and K already have the backend's exact GEMM layout. Transpose V
    /// once, then feed a bounded scratch buffer of query rows through the same kernels
    /// as `CudaBackend::attention_with`. No scores or projections cross the host.
    pub(crate) fn image_attention(&self, q: &DFrame<'p>, k: &DFrame<'p>, v: &DFrame<'p>, n: usize, c: usize) -> Result<DFrame<'p>> {
        if n == 0
            || c == 0
            || !n.is_multiple_of(64)
            || !c.is_multiple_of(64)
            || [q, k, v].iter().any(|f| f.off != 0 || f.stride != c || f.buf.floats != n * c)
        {
            bail!("unaligned VAE attention");
        }
        let vt = self.alloc(n * c, n)?;
        let nu = u32::try_from(n)?;
        let cu = u32::try_from(c)?;
        self.go(
            self.e.transpose,
            (nu / 32, cu / 32),
            256,
            &mut [
                &v.buf.p as *const _ as *mut c_void,
                &vt.buf.p as *const _ as *mut c_void,
                &nu as *const _ as *mut c_void,
                &cu as *const _ as *mut c_void,
            ],
        )?;
        let [gemm_f32, softmax_rows] = self.e.dense_attention;
        let gemm = |x: u64, w: u64, y: u64, rows: u32, ni: u32, no: u32| {
            self.go(
                gemm_f32,
                (no / 64, rows / 64),
                256,
                &mut [
                    &w as *const _ as *mut c_void,
                    &0u64 as *const _ as *mut c_void,
                    &x as *const _ as *mut c_void,
                    &y as *const _ as *mut c_void,
                    &no as *const _ as *mut c_void,
                    &ni as *const _ as *mut c_void,
                ],
            )
        };
        // Up to 16 MiB of scores, or one 64-row tile for very large images.
        let chunk = ((1usize << 22) / n / 64 * 64).clamp(64, n);
        let scores = self.alloc(chunk * n, n)?;
        let out = self.alloc(n * c, c)?;
        let scale = 1.0 / (c as f32).sqrt();
        for start in (0..n).step_by(chunk) {
            let rows = chunk.min(n - start) as u32;
            let off = (start * c * 4) as u64;
            gemm(q.buf.p + off, k.buf.p, scores.buf.p, rows, cu, nu)?;
            self.go(
                softmax_rows,
                (rows, 1),
                32,
                &mut [
                    &scores.buf.p as *const _ as *mut c_void,
                    &nu as *const _ as *mut c_void,
                    &nu as *const _ as *mut c_void,
                    &scale as *const _ as *mut c_void,
                    &0u32 as *const _ as *mut c_void,
                ],
            )?;
            gemm(scores.buf.p, vt.buf.p, out.buf.p + off, rows, nu, cu)?;
        }
        Ok(out)
    }

    /// One head of attention over a frame's `n` pixels (`magi2::wan_vae`'s middle block):
    /// `softmax(q k^T / sqrt(c)) v` from `qkv` (`[n][3c]`, q, k and v side by side), in float32;
    /// a frame of `c` channels.
    pub(crate) fn attention(&mut self, qkv: &DFrame<'p>, n: usize, c: usize) -> Result<DFrame<'p>> {
        if qkv.off != 0 || qkv.stride < 3 * c {
            bail!("an attention over projections of another layout");
        }
        let (cp, n32, n64, c64) = (
            c.next_multiple_of(32),
            n.next_multiple_of(32),
            n.next_multiple_of(64),
            c.next_multiple_of(64),
        );
        let zeros = self.upload(&vec![0f32; n64.max(c64)], 32)?;
        let part = |p: &mut Self, which: u32, rows: usize, cols: usize| -> Result<DFrame<'p>> {
            let y = p.alloc(rows * cols, cols)?;
            let v: [u32; 6] = [which, rows as u32, cols as u32, n as u32, c as u32, qkv.stride as u32];
            let mut args: Vec<*mut c_void> = vec![&qkv.buf.p as *const _ as *mut c_void, &y.buf.p as *const _ as *mut c_void];
            args.extend(v.iter().map(|a| a as *const _ as *mut c_void));
            p.launch_flat(p.e.qkv_part, rows * cols, &mut args)?;
            Ok(y)
        };
        let q = part(self, 0, n, cp)?;
        let k = part(self, 1, n64, cp)?;
        let vt = part(self, 2, c64, n32)?;
        let s = self.gemm(&q, n, cp, k.buf.p, n32, zeros.buf.p)?;
        drop((q, k));
        let (nu, su, scale) = (n as u32, n32 as u32, 1.0 / (c as f32).sqrt());
        let mut args = [
            &s.buf.p as *const _ as *mut c_void,
            &nu as *const _ as *mut c_void,
            &su as *const _ as *mut c_void,
            &scale as *const _ as *mut c_void,
        ];
        self.go(self.e.softmax, (n as u32, 1), 256, &mut args)?;
        self.gemm(&s, n, n32, vt.buf.p, cp, zeros.buf.p)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn live_frames_survive_switching_allocators() {
        let Ok(be) = CudaBackend::new(0) else { return };
        let mut engine = Engine::build(&be).unwrap();
        for ordered in [true, false] {
            engine.ordered = ordered;
            engine
                .pass(|p| {
                    let x = p.upload(&[5.0; 128], 32)?;
                    let copy = x.clone();
                    let stream = x.buf.ordered.is_some();
                    drop(x);
                    let bytes = p.pool.bytes.get();
                    assert_eq!(bytes, 512);
                    // Mimic an unsupported allocation partway through a pass.
                    p.pool.synchronous.set(true);
                    let y = p.upload(&[3.0; 128], 32)?;
                    let ptr = y.buf.p;
                    assert_ne!(ptr, copy.buf.p);
                    assert!(y.buf.ordered.is_none());
                    drop(y);
                    let z = p.upload(&[7.0; 128], 32)?;
                    assert_eq!(z.buf.p, ptr);
                    assert_eq!(p.download(&copy, 4, 32)?, [5.0; 128]);
                    drop(copy);
                    assert_eq!(p.download(&z, 4, 32)?, [7.0; 128]);
                    assert_eq!(p.pool.bytes.get(), if stream { bytes } else { 2 * bytes });
                    assert_eq!(p.pool.peak.get(), 2 * bytes);
                    Ok(())
                })
                .unwrap();
        }
    }
}
