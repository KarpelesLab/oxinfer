//! Building blocks for the diffusion models. Activations are channels-last (`[pixels, channels]`,
//! pixel = `y * width + x`). CPU convolutions read row panels directly or unfold bounded chunks
//! for the shared matrix multiplication kernels. Weights come from fp16 / bf16 / f32
//! safetensors and normally use bf16 storage. Biases and normalization parameters stay f32.

use crate::kernels::{QMat, for_chunks};
use crate::model::{Lin, linear};
use crate::pool;
use crate::quant::{PageVec, QAct};
use crate::safetensors::SafeTensors;
use anyhow::{Context, Result, bail};
use std::path::Path;
use std::sync::Arc;

#[cfg(has_simd)]
mod conv;

// ---- profiling ---------------------------------------------------------------------------------

/// Wall time per operation kind, reported by `--profile` in image mode.
pub mod timing {
    use crate::clock::Instant;
    use std::sync::atomic::{AtomicU64, Ordering};
    pub const NAMES: [&str; 8] = [
        "conv unfold",
        "conv matmul",
        "linear",
        "attention",
        "group norm",
        "layer norm",
        "other",
        "device pass",
    ];
    static NS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
    pub struct T(usize, Instant);
    pub fn start(k: usize) -> T {
        T(k, Instant::now())
    }
    impl Drop for T {
        fn drop(&mut self) {
            NS[self.0].fetch_add(self.1.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
    }
    pub fn report() -> String {
        let mut s = String::new();
        for (i, n) in NAMES.iter().enumerate() {
            let ms = NS[i].load(Ordering::Relaxed) as f64 / 1e6;
            if ms > 0.5 {
                s.push_str(&format!("  {n:12} {ms:9.1} ms\n"));
            }
        }
        s
    }
    pub const UNFOLD: usize = 0;
    pub const CONV: usize = 1;
    pub const LINEAR: usize = 2;
    pub const ATTN: usize = 3;
    pub const GN: usize = 4;
    pub const LN: usize = 5;
    /// Whole UNet passes on the accelerator (`crate::gpu::unet`).
    pub const PASS: usize = 7;
}

/// One safetensors file of a diffusers component (`unet/`, `vae/`, `text_encoder/`), with the
/// LoRA updates to merge into its weights as they are read.
pub struct Tensors {
    st: Arc<SafeTensors>,
    lora: Option<Arc<super::lora::Patches>>,
    /// Only switchable SD pipelines keep an index of unchanged layers and a second,
    /// request-specific set of patches. Apply both before the single bf16 rounding.
    pub(super) shared: Option<Arc<super::adapters::Layers>>,
    pub(super) request: Option<super::lora::Patches>,
    /// Index the changed matrices separately for CUDA residency management.
    pub(super) changed: Option<Arc<super::adapters::Layers>>,
    /// Names the loaders ask for -> names stored in the file (checkpoints in another layout).
    alias: Option<std::collections::HashMap<String, String>>,
    /// Weights stored as F32 load as two bf16 parts (`w = hi + lo`, ~16 significant bits
    /// instead of 8) for layers whose output is sensitive to weight rounding (see
    /// [`Tensors::set_split_f32`]).
    split_f32: bool,
}

impl Tensors {
    pub fn open(path: &Path) -> Result<Self> {
        // Mapped where the platform can: every weight is converted on load anyway.
        Ok(Self {
            st: Arc::new(SafeTensors::open(path, cfg!(target_arch = "wasm32"))?),
            shared: None,
            request: None,
            changed: None,
            lora: None,
            alias: None,
            split_f32: false,
        })
    }

    /// Opens a checkpoint stored under other names: `rename` maps each stored name to the name
    /// the loaders use (None: keep it).
    pub fn open_renamed(path: &Path, rename: impl Fn(&str) -> Option<String>) -> Result<Self> {
        let mut t = Self::open(path)?;
        let alias = t.st.names().filter_map(|n| rename(n).map(|a| (a, n.clone()))).collect();
        t.alias = Some(alias);
        Ok(t)
    }

    /// The stored name of `name`.
    fn real<'n>(&'n self, name: &'n str) -> &'n str {
        self.alias.as_ref().and_then(|a| a.get(name)).map_or(name, |s| s.as_str())
    }

    /// Linear and convolution weights stored as F32 are then kept as a bf16 pair (`hi + lo`,
    /// run as two matmuls) instead of rounded to bf16: e.g. Step1X-Edit's f32 FLUX VAE, whose
    /// encoder moves its latents by 1.5% when its weights are rounded.
    pub fn set_split_f32(&mut self, on: bool) {
        self.split_f32 = on;
    }

    fn split(&self, name: &str) -> bool {
        self.split_f32 && self.st.info(self.real(name)).is_some_and(|i| i.dtype == "F32")
    }

    /// Merges these LoRA updates into the weights read from now on.
    pub fn set_lora(&mut self, p: Option<super::lora::Patches>) {
        self.lora = p.map(Arc::new);
    }

    /// The same mapped SD checkpoint and fixed adapters for a new blend.
    pub(super) fn for_request(&self, request: Option<super::lora::Patches>) -> Self {
        debug_assert!(self.alias.is_none() && !self.split_f32 && self.shared.is_some());
        Self {
            st: self.st.clone(),
            lora: self.lora.clone(),
            shared: self.shared.clone(),
            changed: request.as_ref().map(|_| Arc::default()),
            request,
            alias: None,
            split_f32: false,
        }
    }

    pub fn names(&self) -> impl Iterator<Item = &String> {
        self.st.names()
    }

    pub fn metadata(&self, key: &str) -> Option<&str> {
        self.st.metadata(key)
    }

    pub fn has(&self, name: &str) -> bool {
        self.st.info(self.real(name)).is_some()
    }

    pub fn shape(&self, name: &str) -> Result<Vec<usize>> {
        Ok(self
            .st
            .info(self.real(name))
            .with_context(|| format!("missing tensor {name}"))?
            .shape
            .clone())
    }

    /// A tensor as f32, whatever its stored float type, with any LoRA updates merged in.
    pub fn f32(&self, name: &str) -> Result<Vec<f32>> {
        let info = self.st.info(self.real(name)).with_context(|| format!("missing tensor {name}"))?;
        let b = self.st.bytes_cow(self.real(name))?;
        let size = match info.dtype.as_str() {
            "F16" | "BF16" => 2,
            "F32" => 4,
            other => bail!("tensor {name}: unsupported dtype {other}"),
        };
        // Large tensors are read (and their pages faulted in) by several threads at once.
        let mut v = vec![0f32; b.len() / size];
        let dtype = info.dtype.as_str();
        par_chunks(&mut v, LOAD_CHUNK, &|i, out| {
            let b = &b[i * LOAD_CHUNK * size..][..out.len() * size];
            read_weights(dtype, b, out);
        });
        for p in self.lora.as_deref().into_iter().chain(&self.request) {
            p.apply(name, info.shape.first().copied().unwrap_or(1), &mut v)?;
        }
        Ok(v)
    }

    fn patched(&self, name: &str) -> bool {
        self.lora.as_ref().is_some_and(|p| p.targets(name)) || self.request.as_ref().is_some_and(|p| p.targets(name))
    }

    /// Write weights straight into their final layout. Keep only a tile of
    /// f32 values for half conversion and LoRA arithmetic. Split layers still
    /// need a full matrix to calculate their rounding residual.
    fn direct_bf16(&self, name: &str, cout: usize, cin: usize, k: usize) -> Result<Option<Lin<'static>>> {
        if self.split(name) {
            return Ok(None);
        }
        let key = self.real(name);
        let info = self.st.info(key).with_context(|| format!("missing tensor {name}"))?;
        let bytes_per_value = match info.dtype.as_str() {
            "BF16" | "F16" => 2,
            "F32" => 4,
            _ => return Ok(None),
        };
        let bytes = self.st.bytes_cow(key)?;
        let shape = [cout, cin, k, k, bytes_per_value];
        if shape.into_iter().try_fold(1usize, usize::checked_mul) != Some(bytes.len()) || bytes.is_empty() {
            bail!("{name}: invalid weight size for {cout}x{cin}x{k}x{k}");
        }
        let pages = if self.patched(name) || info.dtype == "F16" {
            let row = cin * k * k;
            let mut updates = Vec::new();
            for p in self.lora.as_deref().into_iter().chain(&self.request) {
                updates.extend(p.updates(name, cout, row)?);
            }
            let mut out = PageVec::<u16>::zeroed(cout * row);
            let rows = if updates.is_empty() {
                (16384 / row).max(1)
            } else {
                super::lora::ROWS
            };
            let chunk = rows.min(cout) * row;
            par_chunks(&mut out, chunk, &|i, dst| {
                let mut tile = crate::kernels::scratch_local(dst.len());
                let b = &bytes[i * chunk * bytes_per_value..][..dst.len() * bytes_per_value];
                read_weights(&info.dtype, b, &mut tile);
                for u in &updates {
                    u.add_rows(i * rows, &mut tile);
                }
                write_rows(dst, &tile, cin, k * k, f32_to_bf16);
                crate::kernels::recycle_local(tile);
            });
            for u in updates {
                u.applied()?;
            }
            out
        } else if bytes_per_value == 2 {
            direct_rows(bytes.as_chunks::<2>().0, cin, k, |bits| {
                // Quiet signaling NaNs just like the f32 round-trip.
                let b = u16::from_le_bytes(bits);
                if b & 0x7fff > 0x7f80 { b | 0x40 } else { b }
            })
        } else {
            direct_rows(bytes.as_chunks::<4>().0, cin, k, |bits| f32_to_bf16(f32::from_le_bytes(bits)))
        };
        Ok(Some(Lin::bf16_owned(pages)))
    }

    /// Raw fp16 bits when the tensor is stored as F16 (lookup tables keep them exact).
    pub fn f16_bits(&self, name: &str) -> Result<Option<Vec<u16>>> {
        let info = self.st.info(self.real(name)).with_context(|| format!("missing tensor {name}"))?;
        if info.dtype != "F16" || self.patched(name) {
            return Ok(None);
        }
        Ok(Some(
            self.st
                .bytes_cow(self.real(name))?
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| u16::from_le_bytes(*c))
                .collect(),
        ))
    }
}

fn read_weights(dtype: &str, b: &[u8], out: &mut [f32]) {
    match dtype {
        "F16" => read_f16(b, out),
        "BF16" => {
            for (o, c) in out.iter_mut().zip(b.as_chunks::<2>().0) {
                *o = f32::from_bits((u16::from_le_bytes(*c) as u32) << 16);
            }
        }
        _ => {
            for (o, c) in out.iter_mut().zip(b.as_chunks::<4>().0) {
                *o = f32::from_le_bytes(*c);
            }
        }
    }
}

/// Widen little-endian F16 weights in batches, so `half` selects a conversion kernel
/// once per slice. A safetensors offset can be odd, even in a page-aligned mapping.
fn read_f16(bytes: &[u8], out: &mut [f32]) {
    use half::slice::HalfFloatSliceExt;
    #[cfg(target_endian = "little")]
    {
        // SAFETY: half::f16 is transparent over u16 and every bit pattern is valid.
        // align_to supplies the alignment and limits the view to complete elements.
        let (before, values, after) = unsafe { bytes.align_to::<half::f16>() };
        if before.is_empty() && after.is_empty() {
            values.convert_to_f32_slice(out);
            return;
        }
    }
    // Unaligned or big-endian: stage one small batch in native order.
    const N: usize = 512;
    let mut tmp = [half::f16::ZERO; N];
    for (src, dst) in bytes.chunks(2 * N).zip(out.chunks_mut(N)) {
        let block = &mut tmp[..dst.len()];
        for (v, b) in block.iter_mut().zip(src.as_chunks::<2>().0) {
            *v = half::f16::from_le_bytes(*b);
        }
        block.convert_to_f32_slice(dst);
    }
}

/// Values a thread converts at a time while weights load.
const LOAD_CHUNK: usize = 1 << 18;

/// `f(i, chunk)` over the consecutive chunks of `size` values of `out` (chunk `i` from `i size`
/// on), on the thread pool when there are several (loading: format conversions of large
/// tensors).
pub(crate) fn par_chunks<T: Send>(out: &mut [T], size: usize, f: &(dyn Fn(usize, &mut [T]) + Sync)) {
    struct P<T>(*mut T);
    // SAFETY: the chunks handed out are disjoint and `out` outlives the call.
    unsafe impl<T> Sync for P<T> {}
    impl<T> P<T> {
        fn at(&self, i: usize) -> *mut T {
            // SAFETY: within `out` (the caller's offsets).
            unsafe { self.0.add(i) }
        }
    }
    let n = out.len();
    let chunks = n.div_ceil(size.max(1));
    if chunks <= 1 {
        f(0, out);
        return;
    }
    let p = P(out.as_mut_ptr());
    pool::run(chunks, &|i| {
        let start = i * size;
        // SAFETY: chunk `i` is in `out` and no other call gets it.
        let c = unsafe { std::slice::from_raw_parts_mut(p.at(start), size.min(n - start)) };
        f(i, c);
    });
}

/// Convert a [cout, cin, k, k] kernel while transposing each row to channels last.
/// A 1x1 kernel is also the layout of a linear projection. Byte arrays allow unaligned
/// tensors and give the compiler a fixed input stride in both branches.
fn direct_rows<const N: usize>(src: &[[u8; N]], cin: usize, k: usize, read: impl Fn([u8; N]) -> u16 + Sync) -> PageVec<u16> {
    let mut out = PageVec::zeroed(src.len());
    let taps = k * k;
    let row = cin * taps;
    let chunk = if taps == 1 { LOAD_CHUNK } else { (LOAD_CHUNK / row).max(1) * row };
    par_chunks(&mut out, chunk, &|i, dst| {
        let src = &src[i * chunk..][..dst.len()];
        write_rows(dst, src, cin, taps, &read);
    });
    out
}

fn write_rows<T: Copy>(dst: &mut [u16], src: &[T], cin: usize, taps: usize, read: impl Fn(T) -> u16) {
    let row = cin * taps;
    if taps == 1 {
        for (d, &x) in dst.iter_mut().zip(src) {
            *d = read(x);
        }
    } else {
        for (d, s) in dst.chunks_exact_mut(row).zip(src.chunks_exact(row)) {
            for (tap, channel) in d.chunks_exact_mut(cin).enumerate() {
                for (v, c) in channel.iter_mut().zip(s.chunks_exact(taps)) {
                    *v = read(c[tap]);
                }
            }
        }
    }
}

/// `y += x`.
fn add_into(y: &mut [f32], x: &[f32]) {
    for_chunks(y, 1 << 16, y.len() > 1 << 16, |c, r| {
        for (a, &b) in r.iter_mut().zip(&x[c << 16..]) {
            *a += b;
        }
    });
}

/// A PyTorch `[out][in][ky][kx]` kernel as `[out][ky][kx][in]` rows, the order of the unfolded
/// pixel rows.
fn kernel_rows(w: &[f32], cout: usize, cin: usize, k: usize) -> Vec<f32> {
    let mut r = vec![0f32; w.len()];
    let row = k * k * cin;
    debug_assert_eq!(w.len(), cout * row);
    // Whole output rows per chunk, about LOAD_CHUNK values.
    let per = (LOAD_CHUNK / row.max(1)).max(1);
    par_chunks(&mut r, per * row, &|j, rows| {
        for (oo, r) in rows.chunks_mut(row).enumerate() {
            let o = j * per + oo;
            for i in 0..cin {
                for ky in 0..k {
                    for kx in 0..k {
                        r[(ky * k + kx) * cin + i] = w[((o * cin + i) * k + ky) * k + kx];
                    }
                }
            }
        }
    });
    r
}

/// f32 -> bf16 with round-to-nearest-even.
#[inline]
pub fn f32_to_bf16(f: f32) -> u16 {
    let b = f.to_bits();
    if f.is_nan() {
        return ((b >> 16) | 0x40) as u16;
    }
    ((b + 0x7FFF + ((b >> 16) & 1)) >> 16) as u16
}

/// `w` (`[n_out, n_in]`) as a float32 "GGUF" weight.
fn f32_lin(w: &[f32], n_out: usize, n_in: usize) -> Lin<'static> {
    let mut v = PageVec::<u8>::zeroed(w.len() * 4);
    for (o, x) in v.as_chunks_mut::<4>().0.iter_mut().zip(w) {
        *o = x.to_le_bytes();
    }
    Lin::gguf(crate::ggml::GgufMatrix {
        kind: crate::ggml::GgmlType::F32,
        data: v.into(),
        n_out,
        n_in,
        block_scales: None,
        x4: false,
    })
}

fn to_bf16_pages(v: &[f32]) -> PageVec<u16> {
    let mut out = PageVec::<u16>::zeroed(v.len());
    par_chunks(&mut out, LOAD_CHUNK, &|i, o| {
        for (o, &x) in o.iter_mut().zip(&v[i * LOAD_CHUNK..]) {
            *o = f32_to_bf16(x);
        }
    });
    out
}

/// A linear layer (or 1x1 convolution) with an optional bias.
pub struct Linear {
    w: Lin<'static>,
    b: Option<Vec<f32>>,
    pub n_out: usize,
    pub n_in: usize,
    /// The rounding residual of `w` (f32 checkpoints with [`Tensors::set_split_f32`]).
    lo: Option<Box<Linear>>,
    /// For a device whose kernels take whole tiles of 64 outputs: this layer with zero rows up
    /// to the next multiple of 64 (made on first use; None when the rows cannot be read).
    padded: std::sync::OnceLock<Option<Box<Linear>>>,
    /// The float32 weights of a split layer (`lo`) as one float32 matrix, for an accelerator that
    /// convolves with float32 weights directly (one convolution instead of the bf16 pair).
    exact: Option<Lin<'static>>,
}

impl Linear {
    /// An error unless the layer maps `n_in` inputs to `n_out` outputs (the widths a config
    /// gives, against the weights').
    pub fn expect(&self, name: &str, n_in: usize, n_out: usize) -> Result<()> {
        if (self.n_in, self.n_out) != (n_in, n_out) {
            bail!(
                "{name}: {} x {} weights where the config gives {n_out} x {n_in}",
                self.n_out,
                self.n_in
            );
        }
        Ok(())
    }

    /// `{prefix}.weight` (`[out, in]` or `[out, in, 1, 1]`) and `{prefix}.bias` if present.
    pub fn load(t: &Tensors, prefix: &str) -> Result<Self> {
        let wn = format!("{prefix}.weight");
        let shape = t.shape(&wn)?;
        let (n_out, n_in) = match shape.as_slice() {
            [o, i] | [o, i, 1, 1] => (*o, *i),
            s => bail!("{wn}: expected a matrix or 1x1 kernel, got {s:?}"),
        };
        let bias = Self::bias(t, prefix, n_out)?;
        if let Some(w) = t.direct_bf16(&wn, n_out, n_in, 1)? {
            return Ok(Self::new(w, n_out, n_in, bias));
        }
        let w = t.f32(&wn)?;
        let l = Self::from_parts(&w, n_out, n_in, bias)?;
        Ok(if t.split(&wn) { l.with_residual(&w)? } else { l })
    }

    /// Adds the bf16 rounding residual of `w` (the weights `self` was built from) as a second
    /// part.
    fn with_residual(mut self, w: &[f32]) -> Result<Self> {
        let r: Vec<f32> = w.iter().map(|&v| v - f32::from_bits((f32_to_bf16(v) as u32) << 16)).collect();
        self.lo = Some(Box::new(Self::from_parts(&r, self.n_out, self.n_in, None)?));
        if crate::gpu::active().is_some() {
            self.exact = Some(f32_lin(w, self.n_out, self.n_in));
        }
        Ok(self)
    }

    fn bias(t: &Tensors, prefix: &str, n_out: usize) -> Result<Option<Vec<f32>>> {
        let bn = format!("{prefix}.bias");
        if !t.has(&bn) {
            return Ok(None);
        }
        let b = t.f32(&bn)?;
        if b.len() != n_out {
            bail!("{bn}: {} values for {n_out} outputs", b.len());
        }
        Ok(Some(b))
    }

    fn from_parts(w: &[f32], n_out: usize, n_in: usize, b: Option<Vec<f32>>) -> Result<Self> {
        if w.len() != n_out * n_in {
            bail!("weight has {} values, expected {n_out}x{n_in}", w.len());
        }
        Ok(Self::new(Lin::bf16_owned(to_bf16_pages(w)), n_out, n_in, b))
    }

    /// Keep all 24 bits of a float32 significand in a single matrix.
    pub(crate) fn from_f32(w: &[f32], n_out: usize, n_in: usize, b: Option<Vec<f32>>) -> Result<Self> {
        if w.len() != n_out * n_in || b.as_ref().is_some_and(|v| v.len() != n_out) {
            bail!("expected a {n_out}x{n_in} matrix with an optional bias of {n_out} values");
        }
        Ok(Self::new(f32_lin(w, n_out, n_in), n_out, n_in, b))
    }

    fn new(w: Lin<'static>, n_out: usize, n_in: usize, b: Option<Vec<f32>>) -> Self {
        Self {
            w,
            b,
            n_out,
            n_in,
            lo: None,
            padded: std::sync::OnceLock::new(),
            exact: None,
        }
    }

    /// `x` is `[rows, n_in]`; returns `[rows, n_out]`.
    pub fn forward(&self, x: &[f32], rows: usize) -> Vec<f32> {
        let _t = timing::start(timing::LINEAR);
        self.forward_untimed(x, rows)
    }

    /// Attention projects the same rows two or three times. Pack them once
    /// on CPU and apply any biases in the matmul jobs. Leave large images
    /// on the pointwise path, which can avoid packing the frame entirely.
    pub(super) fn projections<const N: usize>(layers: [&Self; N], x: &[f32], rows: usize) -> [Vec<f32>; N] {
        let n_in = layers[0].n_in;
        if rows >= 4096
            || crate::gpu::active().is_some()
            || layers
                .iter()
                .any(|l| l.n_in != n_in || l.lo.is_some() || l.b.as_ref().is_some_and(|b| b.len() != l.n_out))
        {
            return layers.map(|l| l.forward(x, rows));
        }
        let _t = timing::start(timing::LINEAR);
        let mut out = layers.map(|l| vec![0.; rows * l.n_out]);
        let mut jobs: Vec<_> = layers
            .iter()
            .zip(&mut out)
            .map(|(l, y)| (&l.w, l.n_out, y.as_mut_slice()))
            .collect();
        if layers.iter().all(|l| l.b.is_none()) {
            crate::model::linear_multi(&mut jobs, n_in, x, rows);
        } else {
            crate::model::linear_multi_post(&mut jobs, n_in, x, rows, &|j, _, start, values| {
                if let Some(bias) = &layers[j].b {
                    for (o, &add) in values.iter_mut().zip(&bias[start..]) {
                        *o += add;
                    }
                }
            });
        }
        out
    }

    fn forward_untimed(&self, x: &[f32], rows: usize) -> Vec<f32> {
        let mut y = vec![0f32; rows * self.n_out];
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        if conv::pointwise(self, x, rows, &mut y) {
            return y;
        }
        linear(&self.w, self.n_out, self.n_in, x, rows, &mut y);
        if let Some(lo) = &self.lo {
            add_into(&mut y, &lo.forward_untimed(x, rows));
        }
        if let Some(b) = &self.b {
            for_chunks(&mut y, self.n_out, rows > 1, |_, r| {
                for (v, &bb) in r.iter_mut().zip(b) {
                    *v += bb;
                }
            });
        }
        y
    }
}

/// A k x k convolution (zero padding k/2 on every side unless loaded with
/// [`Conv::load_padded`]), held as a `[out, k*k*in]` matmul over unfolded pixels.
pub struct Conv {
    lin: Linear,
    pub k: usize,
    pub cin: usize,
    pub cout: usize,
    /// Zero padding before (top / left) and after (bottom / right) the input.
    pad: (usize, usize),
    /// For whole-pass device plans: the matrix with zero columns up to a multiple of 64 inputs
    /// and zero rows up to a multiple of 64 outputs (made on first use; None when the rows cannot
    /// be read).
    plan_lin: std::sync::OnceLock<Option<Box<Linear>>>,
}

/// Upper bound on the unfold buffer of one convolution chunk.
const UNFOLD_BYTES: usize = 64 << 20;

impl Conv {
    pub fn load(t: &Tensors, prefix: &str) -> Result<Self> {
        let wn = format!("{prefix}.weight");
        let shape = t.shape(&wn)?;
        let [cout, cin, kh, kw] = shape[..] else {
            bail!("{wn}: expected a 4-D kernel, got {shape:?}")
        };
        if kh != kw || kh % 2 == 0 {
            bail!("{wn}: only square odd kernels are supported, got {kh}x{kw}");
        }
        let bias = Linear::bias(t, prefix, cout)?;
        if let Some(w) = t.direct_bf16(&wn, cout, cin, kh)? {
            return Ok(Self::new(Linear::new(w, cout, kh * kw * cin, bias), cout, cin, kh));
        }
        let w = t.f32(&wn)?;
        let mut c = Self::from_kernel(&w, cout, cin, kh, bias)?;
        if t.split(&wn) {
            c.lin = c.lin.with_residual(&kernel_rows(&w, cout, cin, kh))?;
        }
        Ok(c)
    }

    /// A k x k convolution (padding k/2) from a kernel in PyTorch layout `[cout, cin, k, k]`
    /// and its bias.
    pub fn from_kernel(w: &[f32], cout: usize, cin: usize, k: usize, bias: Option<Vec<f32>>) -> Result<Self> {
        if w.len() != cout * cin * k * k || k.is_multiple_of(2) {
            bail!("convolution kernel: {} values for {cout}x{cin}x{k}x{k}", w.len());
        }
        let lin = Linear::from_parts(&kernel_rows(w, cout, cin, k), cout, k * k * cin, bias)?;
        Ok(Self::new(lin, cout, cin, k))
    }

    /// A full-precision kernel, also accepting even-sized patches with explicit padding.
    pub(crate) fn from_f32(w: &[f32], cout: usize, cin: usize, k: usize, bias: Option<Vec<f32>>) -> Result<Self> {
        if w.len() != cout * cin * k * k || k == 0 {
            bail!("convolution kernel: {} values for {cout}x{cin}x{k}x{k}", w.len());
        }
        let lin = Linear::from_f32(&kernel_rows(w, cout, cin, k), cout, k * k * cin, bias)?;
        Ok(Self::new(lin, cout, cin, k))
    }

    fn new(lin: Linear, cout: usize, cin: usize, k: usize) -> Self {
        Self {
            lin,
            k,
            cin,
            cout,
            pad: (k / 2, k / 2),
            plan_lin: std::sync::OnceLock::new(),
        }
    }

    /// [`Conv::from_kernel`], exact in float32 when `exact` (the bf16 weights plus their rounding
    /// residual on the CPU, the float32 weights on an accelerator).
    pub fn from_kernel_exact(w: &[f32], cout: usize, cin: usize, k: usize, bias: Option<Vec<f32>>, exact: bool) -> Result<Self> {
        let mut c = Self::from_kernel(w, cout, cin, k, bias)?;
        if exact {
            c.lin = c.lin.with_residual(&kernel_rows(w, cout, cin, k))?;
        }
        Ok(c)
    }

    /// A convolution with asymmetric zero padding: `before` rows / columns above and left of the
    /// input, `after` below and right (diffusers' `Downsample2D` with `padding=0` pads (0, 1)).
    pub fn load_padded(t: &Tensors, prefix: &str, before: usize, after: usize) -> Result<Self> {
        let mut c = Self::load(t, prefix)?;
        c.pad = (before, after);
        Ok(c)
    }

    /// This convolution with zero padding `before` (top / left) and `after` (bottom / right).
    pub fn with_padding(mut self, before: usize, after: usize) -> Self {
        self.pad = (before, after);
        self
    }

    /// `x` is `[h*w, cin]`; returns `([oh*ow, cout], oh, ow)` for the given stride.
    pub fn forward(&self, x: &[f32], h: usize, w: usize, stride: usize) -> (Vec<f32>, usize, usize) {
        debug_assert_eq!(x.len(), h * w * self.cin);
        let g = self.geom(h, w, stride);
        if self.k == 1 && stride == 1 && self.pad == (0, 0) {
            let _t = timing::start(timing::CONV);
            return (self.lin.forward_untimed(x, h * w), h, w);
        }
        if let Some(y) = self.lin.device_conv(x, g, None) {
            check_gpu("conv", &y, || self.forward_cpu(x, h, w, stride));
            return (y, g.oh, g.ow);
        }
        (self.forward_cpu(x, h, w, stride), g.oh, g.ow)
    }

    fn geom(&self, h: usize, w: usize, stride: usize) -> crate::gpu::ConvGeom {
        let (before, after) = self.pad;
        let oh = (h + before + after - self.k) / stride + 1;
        let ow = (w + before + after - self.k) / stride + 1;
        crate::gpu::ConvGeom {
            h,
            w,
            cin: self.cin,
            k: self.k,
            stride,
            pad: before,
            oh,
            ow,
        }
    }

    /// The convolution of `pre(x)`: on the device with the normalization fused into the input
    /// loads when possible, otherwise normalized once on the CPU.
    pub fn forward_pre(&self, x: &[f32], h: usize, w: usize, stride: usize, pre: Pre) -> (Vec<f32>, usize, usize) {
        let g = self.geom(h, w, stride);
        if let Some(y) = self.lin.device_conv(x, g, Some(pre)) {
            check_gpu("conv+norm", &y, || {
                let xn = pre.apply(x, h * w);
                self.forward_cpu(&xn, h, w, stride)
            });
            return (y, g.oh, g.ow);
        }
        let xn = pre.apply(x, h * w);
        self.forward(&xn, h, w, stride)
    }

    /// GroupNorm + SiLU followed by a stride-one convolution when this is
    /// the input's last use. Reuse the frame for normalization on CPU and
    /// retain fused normalization in device kernels.
    pub(super) fn forward_group_silu(&self, mut x: Vec<f32>, h: usize, w: usize, norm: &GroupNorm) -> Vec<f32> {
        if crate::gpu::active().is_some() {
            return self.forward_pre(&x, h, w, 1, Pre::Group(norm, true)).0;
        }
        norm.apply(&mut x, h * w, true);
        self.forward(&x, h, w, 1).0
    }

    /// A stride-one convolution after 2x nearest-neighbor upsampling.
    /// CPU kernels can read the original frame, repeating pixels only
    /// within their row panels or unfold chunks.
    pub(super) fn forward_upsampled(&self, x: &[f32], h: usize, w: usize) -> Vec<f32> {
        debug_assert_eq!(x.len(), h * w * self.cin);
        if self.k == 3 && self.pad == (1, 1) && crate::gpu::active().is_none() {
            self.convolve_cpu(x, self.geom(2 * h, 2 * w, 1), true)
        } else {
            self.forward(&upsample2x(x, h, w, self.cin), 2 * h, 2 * w, 1).0
        }
    }

    /// Direct 3x3 convolution where available, otherwise unfold into the shared matmul.
    fn forward_cpu(&self, x: &[f32], h: usize, w: usize, stride: usize) -> Vec<f32> {
        let g = self.geom(h, w, stride);
        if g.k == 1 && stride == 1 && g.pad == 0 {
            return self.lin.forward_untimed(x, h * w);
        }
        self.convolve_cpu(x, g, false)
    }

    fn convolve_cpu(&self, x: &[f32], g: crate::gpu::ConvGeom, upsample: bool) -> Vec<f32> {
        let row = g.k * g.k * g.cin;
        let pixels = g.oh * g.ow;
        let chunk = (UNFOLD_BYTES / (row * 4)).max(g.ow).min(pixels);
        let mut out = vec![0f32; pixels * self.cout];
        #[cfg(has_simd)]
        if conv::forward(self, x, g, chunk, &mut out, upsample) {
            return out;
        }
        self.unfold_into(x, g, chunk, 0, &mut out, upsample);
        out
    }

    fn unfold_into(&self, x: &[f32], g: crate::gpu::ConvGeom, chunk: usize, mut p0: usize, out: &mut [f32], upsample: bool) {
        let (k, cin, cout) = (g.k, g.cin, self.cout);
        let (h, w, stride, pad, oh, ow) = (g.h, g.w, g.stride, g.pad, g.oh, g.ow);
        let row = k * k * cin;
        let mut cols = vec![0f32; chunk * row];
        while p0 < oh * ow {
            let n = chunk.min(oh * ow - p0);
            let tu = timing::start(timing::UNFOLD);
            for_chunks(&mut cols[..n * row], row, true, |i, r| {
                let p = p0 + i;
                let (oy, ox) = (p / ow, p % ow);
                for ky in 0..k {
                    let iy = (oy * stride + ky) as isize - pad as isize;
                    for kx in 0..k {
                        let ix = (ox * stride + kx) as isize - pad as isize;
                        let dst = &mut r[(ky * k + kx) * cin..(ky * k + kx + 1) * cin];
                        if iy < 0 || ix < 0 || iy >= h as isize || ix >= w as isize {
                            dst.fill(0.0);
                        } else {
                            let pixel = if upsample {
                                (iy as usize / 2) * (w / 2) + ix as usize / 2
                            } else {
                                iy as usize * w + ix as usize
                            };
                            let s = pixel * cin;
                            dst.copy_from_slice(&x[s..s + cin]);
                        }
                    }
                }
            });
            drop(tu);
            let _t = timing::start(timing::CONV);
            let y = self.lin.forward_untimed(&cols[..n * row], n);
            out[p0 * cout..(p0 + n) * cout].copy_from_slice(&y);
            p0 += n;
        }
    }
}

/// The normalization in front of an op: group norm (with SiLU or not) or layer norm.
#[derive(Clone, Copy)]
#[non_exhaustive]
pub enum Pre<'a> {
    Group(&'a GroupNorm, bool),
    Layer(&'a LayerNorm),
}

impl Pre<'_> {
    fn spec(&self) -> crate::gpu::NormSpec<'_> {
        match *self {
            Pre::Group(g, silu) => crate::gpu::NormSpec {
                kind: crate::gpu::NormKind::Group(g.groups),
                eps: g.eps,
                gamma: &g.w,
                beta: &g.b,
                silu,
            },
            Pre::Layer(l) => crate::gpu::NormSpec {
                kind: crate::gpu::NormKind::Layer,
                eps: l.eps,
                gamma: &l.w,
                beta: &l.b,
                silu: false,
            },
        }
    }

    /// The normalized copy of `x` (`rows` pixels or rows), on the CPU.
    pub fn apply(&self, x: &[f32], rows: usize) -> Vec<f32> {
        match *self {
            Pre::Group(g, silu) => {
                let mut y = vec![0f32; x.len()];
                g.normalize(&mut y, Some(x), rows, silu);
                y
            }
            Pre::Layer(l) => l.forward(x, rows),
        }
    }
}

/// Device-vs-CPU checking (`OXINFER_GPU_CHECK=1`, or `gpu_check::enable()`): every device op is
/// recomputed on the CPU; the worst relative error per op kind is kept for `gpu_check::summary()`.
pub mod gpu_check {
    use std::collections::BTreeMap;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicU8, Ordering};

    static ON: AtomicU8 = AtomicU8::new(0); // 0 unknown, 1 off, 2 on
    static WORST: Mutex<BTreeMap<&'static str, (usize, f64)>> = Mutex::new(BTreeMap::new());

    pub fn enable() {
        ON.store(2, Ordering::Relaxed);
    }

    pub fn on() -> bool {
        match ON.load(Ordering::Relaxed) {
            0 => {
                let v = std::env::var_os("OXINFER_GPU_CHECK").is_some();
                ON.store(if v { 2 } else { 1 }, Ordering::Relaxed);
                v
            }
            v => v == 2,
        }
    }

    pub(super) fn record(what: &'static str, rel: f64) {
        let mut w = WORST.lock().unwrap();
        let e = w.entry(what).or_insert((0, 0.0));
        e.0 += 1;
        e.1 = e.1.max(rel);
    }

    /// "attention: 31 ops, worst rel L2 4.2e-6; ..." (empty when nothing was checked).
    pub fn summary() -> String {
        WORST
            .lock()
            .unwrap()
            .iter()
            .map(|(k, (n, r))| format!("{k}: {n} ops, worst rel L2 {r:.1e}"))
            .collect::<Vec<_>>()
            .join("; ")
    }
}

fn check_gpu(what: &'static str, y: &[f32], cpu: impl FnOnce() -> Vec<f32>) {
    if !gpu_check::on() {
        return;
    }
    let r = cpu();
    let (mut num, mut den) = (0f64, 0f64);
    for (a, b) in y.iter().zip(&r) {
        num += ((a - b) as f64).powi(2);
        den += (*b as f64).powi(2);
    }
    gpu_check::record(what, (num / den.max(1e-30)).sqrt());
}

impl Linear {
    /// True when the active accelerator takes this layer for `rows` inputs.
    pub fn on_device(&self, rows: usize) -> bool {
        crate::gpu::active().is_some_and(|be| be.wants(self.n_out, self.n_in, rows))
    }

    /// The layer as a convolution with geometry `g` on the active accelerator (a 1x1 convolution
    /// over `rows` pixels is a linear layer), optionally normalizing the input on the way in.
    fn device_conv(&self, x: &[f32], g: crate::gpu::ConvGeom, pre: Option<Pre>) -> Option<Vec<f32>> {
        let be = crate::gpu::active()?;
        let t = g.oh * g.ow;
        if !self.n_out.is_multiple_of(64) && g.cin.is_multiple_of(32) && be.wants(self.n_out.next_multiple_of(64), self.n_in, t) {
            // Through the zero-padded layer, then the real outputs of each row.
            let p = self.padded.get_or_init(|| self.padded_copy().map(Box::new)).as_ref()?;
            let yp = p.device_conv(x, g, pre)?;
            let (n, np) = (self.n_out, p.n_out);
            let mut y = vec![0f32; t * n];
            for_chunks(&mut y, n * 256, t > 1024, |c, out| {
                for (j, o) in out.chunks_mut(n).enumerate() {
                    let r = c * 256 + j;
                    o.copy_from_slice(&yp[r * np..r * np + n]);
                }
            });
            return Some(y);
        }
        if !g.cin.is_multiple_of(32) || !be.wants(self.n_out, self.n_in, t) {
            return None;
        }
        let _t = timing::start(timing::CONV);
        let mut y = vec![0f32; t * self.n_out];
        let spec = pre.as_ref().map(|p| p.spec());
        // A split layer as one float32 convolution where the backend has one.
        if let Some(ex) = &self.exact
            && let Some(dev) = ex.device_weight(self.n_out, self.n_in)
        {
            let mut job = crate::gpu::Job {
                w: ex.as_ref(),
                dev,
                n_out: self.n_out,
                y: &mut y,
            };
            if be.conv2d(x, &g, spec.as_ref(), &mut job) {
                if let Some(b) = &self.b {
                    for_chunks(&mut y, self.n_out, true, |_, r| {
                        for (v, &bb) in r.iter_mut().zip(b) {
                            *v += bb;
                        }
                    });
                }
                return Some(y);
            }
        }
        let dev = self.w.device_weight(self.n_out, self.n_in)?;
        let mut job = crate::gpu::Job {
            w: self.w.as_ref(),
            dev,
            n_out: self.n_out,
            y: &mut y,
        };
        if !be.conv2d(x, &g, spec.as_ref(), &mut job) {
            return None;
        }
        if let Some(lo) = &self.lo {
            add_into(&mut y, &lo.device_conv(x, g, pre)?);
        }
        if let Some(b) = &self.b {
            for_chunks(&mut y, self.n_out, true, |_, r| {
                for (v, &bb) in r.iter_mut().zip(b) {
                    *v += bb;
                }
            });
        }
        Some(y)
    }

    /// This layer (and its residual part) with zero rows up to a multiple of 64 outputs.
    fn padded_copy(&self) -> Option<Linear> {
        let np = self.n_out.next_multiple_of(64);
        let mut w = vec![0f32; np * self.n_in];
        let idx: Vec<u32> = (0..self.n_out as u32).collect();
        if !self.w.rows(&idx, self.n_in, &mut w[..self.n_out * self.n_in]) {
            return None;
        }
        let b = self.b.as_ref().map(|b| {
            let mut v = b.clone();
            v.resize(np, 0.0);
            v
        });
        let mut l = Self::from_parts(&w, np, self.n_in, b).ok()?;
        if let Some(lo) = &self.lo {
            l.lo = Some(Box::new(lo.padded_copy()?));
        }
        if let Some(ex) = &self.exact {
            let mut we = vec![0f32; np * self.n_in];
            if !ex.rows(&idx, self.n_in, &mut we[..self.n_out * self.n_in]) {
                return None;
            }
            l.exact = Some(f32_lin(&we, np, self.n_in));
        }
        Some(l)
    }

    /// The layer applied to `pre(x)` (`rows` rows): normalization fused on the device when the
    /// accelerator takes it, otherwise normalized on the CPU first.
    pub fn forward_pre(&self, x: &[f32], rows: usize, pre: Pre) -> Vec<f32> {
        let g = crate::gpu::ConvGeom {
            h: rows,
            w: 1,
            cin: self.n_in,
            k: 1,
            stride: 1,
            pad: 0,
            oh: rows,
            ow: 1,
        };
        if let Some(y) = self.device_conv(x, g, Some(pre)) {
            check_gpu("linear+norm", &y, || self.forward(&pre.apply(x, rows), rows));
            return y;
        }
        self.forward(&pre.apply(x, rows), rows)
    }
}

// Only the adapter loader's ordinary bf16 weights reach this index.
// A whole-device plan may use a padded matrix instead of the original.
impl Linear {
    pub(super) fn upload_bytes(&self) -> u64 {
        if self.w.resident_bytes() != 0
            || self
                .padded
                .get()
                .and_then(Option::as_ref)
                .is_some_and(|p| p.w.resident_bytes() != 0)
        {
            0
        } else {
            self.w.bytes() as u64
        }
    }

    /// # Safety
    /// Neither this layer nor its padded matrix may have outstanding
    /// device references. Only release between passes on an idle layer.
    pub(super) unsafe fn release_cuda(&self) {
        // SAFETY: the caller owns all the layer's device uses.
        unsafe {
            self.w.release_device();
            if let Some(Some(p)) = self.padded.get() {
                p.w.release_device();
            }
        }
    }
}

impl Conv {
    pub(super) fn upload_bytes(&self) -> u64 {
        match self.plan_lin.get() {
            Some(Some(p)) => self.lin.upload_bytes().min(p.upload_bytes()),
            _ => self.lin.upload_bytes(),
        }
    }

    /// # Safety
    /// As for Linear::release_cuda, including the whole-pass weights.
    pub(super) unsafe fn release_cuda(&self) {
        // SAFETY: the caller owns all the convolution's device uses.
        unsafe {
            self.lin.release_cuda();
            if let Some(Some(p)) = self.plan_lin.get() {
                p.release_cuda();
            }
        }
    }
}

// ---- whole-pass device plans (crate::gpu::unet) ---------------------------------------------------

impl Linear {
    /// This layer as a whole-pass plan sees it (bf16 weights on the active accelerator; None for
    /// split float32 layers).
    pub fn plan_lin(&self) -> Option<crate::gpu::unet::Lin<'_>> {
        if self.lo.is_some() || !matches!(self.w.as_ref(), crate::gpu::WeightRef::Bf16(_)) {
            return None;
        }
        Some(crate::gpu::unet::Lin {
            w: self.w.as_ref(),
            dev: self.w.device_weight(self.n_out, self.n_in)?,
            n_out: self.n_out,
            n_in: self.n_in,
            bias: self.b.as_deref(),
        })
    }

    /// This layer with zero rows up to `n_out` outputs and `n_in` inputs per row: each row's
    /// `taps` groups of `cin` inputs spread `cin_p` apart, zeros after them.
    fn zero_padded(&self, n_out: usize, n_in: usize, taps: usize, cin: usize, cin_p: usize) -> Option<Linear> {
        let mut w = vec![0f32; self.n_out * self.n_in];
        let idx: Vec<u32> = (0..self.n_out as u32).collect();
        if self.lo.is_some() || !self.w.rows(&idx, self.n_in, &mut w) {
            return None;
        }
        let mut wp = vec![0f32; n_out * n_in];
        for (o, r) in w.chunks(self.n_in).enumerate() {
            for (t, g) in r.chunks(cin).take(taps).enumerate() {
                wp[o * n_in + t * cin_p..o * n_in + t * cin_p + cin].copy_from_slice(g);
            }
        }
        let b = self.b.as_ref().map(|b| {
            let mut v = b.clone();
            v.resize(n_out, 0.0);
            v
        });
        Self::from_parts(&wp, n_out, n_in, b).ok()
    }
}

impl Conv {
    /// The convolution's matrix for a whole-pass plan: as loaded when its sizes suit the device
    /// GEMMs, else a zero-padded copy (inputs to a multiple of 64 when `cin` is not a multiple of
    /// 32, outputs to a multiple of 64: the first `cout` are the real ones).
    pub fn plan_lin(&self) -> Option<crate::gpu::unet::Lin<'_>> {
        let l = &self.lin;
        if self.cin.is_multiple_of(32) && l.n_out.is_multiple_of(64) {
            return l.plan_lin();
        }
        let taps = self.k * self.k;
        let cin_p = self.plan_cin();
        let n_in = if self.cin.is_multiple_of(32) {
            l.n_in
        } else {
            (taps * cin_p).next_multiple_of(64)
        };
        let p = self
            .plan_lin
            .get_or_init(|| {
                l.zero_padded(l.n_out.next_multiple_of(64), n_in, taps, self.cin, cin_p)
                    .map(Box::new)
            })
            .as_ref()?;
        p.plan_lin()
    }

    /// The input channels a whole-pass plan feeds this convolution: `cin` rounded up to a
    /// multiple of 4 (zero channels after the real ones; [`Conv::plan_lin`] spreads its taps to
    /// match).
    pub fn plan_cin(&self) -> usize {
        self.cin.next_multiple_of(4)
    }

    /// Zero padding before the input (top / left).
    pub fn pad_before(&self) -> usize {
        self.pad.0
    }

    /// Zero padding before and after the input.
    #[cfg_attr(
        not(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32")))),
        allow(dead_code)
    )]
    pub(crate) fn pads(&self) -> (usize, usize) {
        self.pad
    }

    #[cfg(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32"))))]
    pub(crate) fn cuda_weight_key(&self) -> usize {
        self.lin.cuda_weight_key()
    }

    /// The kernel as float32 rows `[cout][ky][kx][cin]` and the bias, for an engine that keeps
    /// its own copy on a device (None for split float32 layers and rows that cannot be read).
    #[cfg_attr(
        not(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32")))),
        allow(dead_code)
    )]
    pub(crate) fn rows_f32(&self) -> Option<(Vec<f32>, Option<&[f32]>)> {
        self.lin.rows_f32()
    }

    /// [`Self::rows_f32`], and for a split float32 layer its float32 rows (kept when an
    /// accelerator was active at load).
    #[cfg_attr(
        not(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32")))),
        allow(dead_code)
    )]
    pub(crate) fn rows_f32_exact(&self) -> Option<(Vec<f32>, Option<&[f32]>)> {
        self.lin.rows_f32_exact()
    }
}

impl Linear {
    /// Stable for this layer's lifetime, even when its enclosing model moves. Each
    /// layer owns its weight allocation and the VAE drops its cache with the model.
    #[cfg(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32"))))]
    pub(crate) fn cuda_weight_key(&self) -> usize {
        use crate::gpu::WeightRef;
        match self.w.as_ref() {
            WeightRef::Bf16(w) => w.as_ptr().addr(),
            WeightRef::Gguf(w) => w.data.as_ptr().addr(),
            WeightRef::Q8(w) => w.q.as_ptr().addr(),
            WeightRef::Q4(w) => w.q.as_ptr().addr(),
        }
    }

    /// The weights as float32 rows `[n_out][n_in]` and the bias, for an engine that keeps its
    /// own copy on a device (None for split float32 layers and rows that cannot be read).
    #[cfg_attr(
        not(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32")))),
        allow(dead_code)
    )]
    pub(crate) fn rows_f32(&self) -> Option<(Vec<f32>, Option<&[f32]>)> {
        let mut w = vec![0f32; self.n_out * self.n_in];
        let idx: Vec<u32> = (0..self.n_out as u32).collect();
        if self.lo.is_some() || !self.w.rows(&idx, self.n_in, &mut w) {
            return None;
        }
        Some((w, self.b.as_deref()))
    }

    /// [`Self::rows_f32`], and for a split float32 layer its float32 rows: those it keeps for an
    /// accelerator, else the sum of its bfloat16 pair (what the CPU multiplies with).
    #[cfg_attr(
        not(all(feature = "gpu", not(any(target_os = "macos", target_os = "ios", target_arch = "wasm32")))),
        allow(dead_code)
    )]
    pub(crate) fn rows_f32_exact(&self) -> Option<(Vec<f32>, Option<&[f32]>)> {
        let Some(lo) = &self.lo else { return self.rows_f32() };
        let mut w = vec![0f32; self.n_out * self.n_in];
        let idx: Vec<u32> = (0..self.n_out as u32).collect();
        match &self.exact {
            Some(ex) => {
                if !ex.rows(&idx, self.n_in, &mut w) {
                    return None;
                }
            }
            None => {
                let mut r = vec![0f32; w.len()];
                if !self.w.rows(&idx, self.n_in, &mut w) || !lo.w.rows(&idx, self.n_in, &mut r) {
                    return None;
                }
                crate::kernels::add_inplace(&mut w, &r);
            }
        }
        Some((w, self.b.as_deref()))
    }
}

impl GroupNorm {
    pub fn plan_norm(&self) -> crate::gpu::unet::Norm<'_> {
        crate::gpu::unet::Norm {
            gamma: &self.w,
            beta: &self.b,
            eps: self.eps,
            groups: self.groups,
        }
    }
}

impl LayerNorm {
    pub fn plan_norm(&self) -> crate::gpu::unet::Norm<'_> {
        crate::gpu::unet::Norm {
            gamma: &self.w,
            beta: &self.b,
            eps: self.eps,
            groups: 0,
        }
    }
}

/// Group normalization over channels-last activations, optionally fused with SiLU.
pub struct GroupNorm {
    w: Vec<f32>,
    b: Vec<f32>,
    groups: usize,
    eps: f32,
}

/// Pixels in one chunk of [`GroupNorm::apply`]'s sums (a 64 x 64 latent is 16 chunks, a
/// 1024 x 1024 image 4096).
const GN_CHUNK: usize = 256;

impl GroupNorm {
    pub fn load(t: &Tensors, prefix: &str, groups: usize, eps: f32) -> Result<Self> {
        let w = t.f32(&format!("{prefix}.weight"))?;
        let b = t.f32(&format!("{prefix}.bias"))?;
        Self::from_parts(prefix, w, b, groups, eps)
    }

    pub(crate) fn from_parts(prefix: &str, w: Vec<f32>, b: Vec<f32>, groups: usize, eps: f32) -> Result<Self> {
        if w.is_empty() || !w.len().is_multiple_of(groups) || b.len() != w.len() {
            bail!("{prefix}: {} channels do not split into {groups} groups", w.len());
        }
        Ok(Self { w, b, groups, eps })
    }

    /// The channels it normalizes.
    pub fn channels(&self) -> usize {
        self.w.len()
    }

    pub fn apply(&self, x: &mut [f32], n: usize, silu_after: bool) {
        self.normalize(x, None, n, silu_after);
    }

    /// Normalize in place or read from `src` when the caller needs a new frame.
    /// In the latter case the first pass reads the original input and workers
    /// write normalized pixels directly, avoiding a serial full-frame copy.
    fn normalize(&self, x: &mut [f32], src: Option<&[f32]>, n: usize, silu_after: bool) {
        let _t = timing::start(timing::GN);
        let c = self.w.len();
        let g = self.groups;
        let cpg = c / g;
        debug_assert_eq!(x.len(), n * c);
        // One pass: each pixel chunk accumulates per-group sums (f64), then reduce. The
        // chunks are `GN_CHUNK` pixels whatever the pool: the order of the sums, and with it
        // the last bits of the mean and variance, is the image size's alone. (Until December
        // 2026 there were four chunks per thread of the pool, and an image's last bits went
        // by `--threads`.)
        let chunks = n.div_ceil(GN_CHUNK).max(1);
        let per = n.div_ceil(chunks);
        let mut part = vec![0f64; chunks * g * 2];
        let pp = SyncPtr(part.as_mut_ptr());
        let xs = src.unwrap_or(x);
        pool::run(chunks, &|ci| {
            let (p0, p1) = (ci * per, ((ci + 1) * per).min(n));
            let mut acc = vec![0f64; g * 2];
            for p in p0..p1 {
                let px = &xs[p * c..(p + 1) * c];
                for gi in 0..g {
                    let (mut s, mut s2) = (0f32, 0f32);
                    for &v in &px[gi * cpg..(gi + 1) * cpg] {
                        s += v;
                        s2 += v * v;
                    }
                    acc[gi * 2] += s as f64;
                    acc[gi * 2 + 1] += s2 as f64;
                }
            }
            // SAFETY: each chunk writes its own disjoint slot range.
            unsafe { std::ptr::copy_nonoverlapping(acc.as_ptr(), pp.get().add(ci * g * 2), g * 2) };
        });
        let cnt = (n * cpg) as f64;
        // Expand once per channel to avoid a division by cpg per activation.
        let mut mean = vec![0f32; c];
        let mut inv = vec![0f32; c];
        for gi in 0..g {
            let (mut s, mut s2) = (0f64, 0f64);
            for ci in 0..chunks {
                s += part[(ci * g + gi) * 2];
                s2 += part[(ci * g + gi) * 2 + 1];
            }
            let m = s / cnt;
            let var = (s2 / cnt - m * m).max(0.0);
            mean[gi * cpg..(gi + 1) * cpg].fill(m as f32);
            inv[gi * cpg..(gi + 1) * cpg].fill((1.0 / (var + self.eps as f64).sqrt()) as f32);
        }
        let (w, b) = (&self.w, &self.b);
        // Claim up to 32 KiB of whole pixels per job instead of one pixel.
        let block = (8192 / c).min(n.div_ceil(pool::threads())).max(1) * c;
        for_chunks(x, block, n > 1, |i, dst| {
            for (p, px) in dst.chunks_exact_mut(c).enumerate() {
                let input = src.map(|xs| &xs[i * block + p * c..][..c]);
                for ch in 0..c {
                    let a = input.map_or(px[ch], |r| r[ch]);
                    let v = (a - mean[ch]) * inv[ch] * w[ch] + b[ch];
                    px[ch] = if silu_after { silu(v) } else { v };
                }
            }
        });
    }
}

struct SyncPtr<T>(*mut T);
unsafe impl<T> Sync for SyncPtr<T> {}
unsafe impl<T> Send for SyncPtr<T> {}
impl<T> SyncPtr<T> {
    fn get(&self) -> *mut T {
        self.0
    }
}

/// Layer normalization over each row, with weight and bias.
pub struct LayerNorm {
    w: Vec<f32>,
    b: Vec<f32>,
    eps: f32,
}

impl LayerNorm {
    /// The width it normalizes.
    pub fn width(&self) -> usize {
        self.w.len()
    }

    /// Weight, bias and epsilon.
    pub(crate) fn params(&self) -> (&[f32], &[f32], f32) {
        (&self.w, &self.b, self.eps)
    }

    pub fn load(t: &Tensors, prefix: &str, eps: f32) -> Result<Self> {
        let (w, b) = (t.f32(&format!("{prefix}.weight"))?, t.f32(&format!("{prefix}.bias"))?);
        Self::from_parts(prefix, w, b, eps)
    }

    pub(crate) fn from_parts(prefix: &str, w: Vec<f32>, b: Vec<f32>, eps: f32) -> Result<Self> {
        if w.len() != b.len() {
            bail!("{prefix}: a weight of {} and a bias of {}", w.len(), b.len());
        }
        Ok(Self { w, b, eps })
    }

    pub fn forward(&self, x: &[f32], rows: usize) -> Vec<f32> {
        let _t = timing::start(timing::LN);
        let c = self.w.len();
        let mut y = crate::kernels::zeros(x.len());
        let block = if rows >= 4 && rows >= 4 * pool::threads() { 4 * c } else { c };
        for_chunks(&mut y, block, rows > 1, |i, r| {
            let src = &x[i * block..][..r.len()];
            if r.len() == 4 * c {
                self.normalize_rows::<4>(src, r);
            } else {
                for (x, y) in src.chunks(c).zip(r.chunks_mut(c)) {
                    self.normalize_rows::<1>(x, y);
                }
            }
        });
        y
    }

    /// Interleave independent rows so the CPU can overlap the f64 sums.
    /// Keep each row's addition order, including for the last short job.
    #[inline]
    fn normalize_rows<const N: usize>(&self, x: &[f32], y: &mut [f32]) {
        let width = x.len() / N;
        let c = self.w.len() as f64;
        let mut mean = [0.; N];
        let mut var = [0.; N];
        for i in 0..width {
            for j in 0..N {
                mean[j] += x[j * width + i] as f64;
            }
        }
        for m in &mut mean {
            *m /= c;
        }
        for i in 0..width {
            for j in 0..N {
                var[j] += (x[j * width + i] as f64 - mean[j]).powi(2);
            }
        }
        for j in 0..N {
            let inv = 1.0 / (var[j] / c + self.eps as f64).sqrt();
            let src = &x[j * width..][..width];
            let dst = &mut y[j * width..][..width];
            for (((o, &v), &w), &b) in dst.iter_mut().zip(src).zip(&self.w).zip(&self.b) {
                *o = ((v as f64 - mean[j]) * inv) as f32 * w + b;
            }
        }
    }
}

#[inline]
pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// GELU with the exact erf (PyTorch's default `F.gelu`).
#[inline]
pub fn gelu_erf(x: f32) -> f32 {
    0.5 * x * (1.0 + erf(x * std::f32::consts::FRAC_1_SQRT_2))
}

/// [`gelu_erf`] in f32, branch-free so that a loop over it vectorizes (16 values per step under
/// `crate::kernels::wide`): erfc by the same Numerical Recipes Chebyshev fit, with
/// [`crate::kernels::fast_exp`]. [`erf`] evaluates the fit in f64, one value at a time; the two
/// agree within 3e-7 of the result's scale (see the tests of `demucs` and `voice_isolator`).
#[inline(always)]
pub fn gelu_erf_f32(x: f32) -> f32 {
    let z = x.abs() * std::f32::consts::FRAC_1_SQRT_2;
    let t = 1.0 / (1.0 + 0.5 * z);
    let p = -z * z - 1.265_512_2
        + t * (1.000_023_7
            + t * (0.374_091_96
                + t * (0.096_784_18
                    + t * (-0.186_288_06
                        + t * (0.278_868_08 + t * (-1.135_204 + t * (1.488_515_9 + t * (-0.822_152_25 + t * 0.170_872_77))))))));
    // erfc(|x| / sqrt 2); below fast_exp's range it is 0 to f32 anyway.
    let y = if p < -87.0 { 0.0 } else { t * crate::kernels::fast_exp(p) };
    0.5 * x * if x >= 0.0 { 2.0 - y } else { y }
}

/// OpenAI CLIP's `quick_gelu`: x * sigmoid(1.702 x).
#[inline]
pub fn quick_gelu(x: f32) -> f32 {
    x / (1.0 + (-1.702 * x).exp())
}

/// erf from the Numerical Recipes Chebyshev fit of erfc (fractional error below 1.2e-7),
/// evaluated in f64.
pub fn erf(x: f32) -> f32 {
    let (t, p) = erf_terms(x);
    erf_value(x, t * p.exp())
}

#[inline(always)]
fn erf_terms(x: f32) -> (f64, f64) {
    let x = x as f64;
    let t = 1.0 / (1.0 + 0.5 * x.abs());
    let p = -x * x - 1.26551223
        + t * (1.00002368
            + t * (0.37409196
                + t * (0.09678418
                    + t * (-0.18628806 + t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277))))))));
    (t, p)
}

#[inline(always)]
fn erf_value(x: f32, y: f64) -> f32 {
    (if x >= 0.0 { 1.0 - y } else { y - 1.0 }) as f32
}

crate::kernels::wide_fn!(pub(super) fn gelu_slice(x: &mut [f32]) = gelu_slice_body);

/// Separate the scalar f64 exponentials so the Chebyshev polynomial and
/// final multiply can run across lanes, with the same rounding as gelu_erf.
#[inline(always)]
fn gelu_slice_body(x: &mut [f32]) {
    const N: usize = if cfg!(target_arch = "aarch64") { 64 } else { 32 };
    let (blocks, tail) = x.as_chunks_mut::<N>();
    for v in blocks {
        let mut t = [0.; N];
        let mut p = [0.; N];
        for i in 0..N {
            (t[i], p[i]) = erf_terms(v[i] * std::f32::consts::FRAC_1_SQRT_2);
        }
        for e in &mut p {
            *e = e.exp();
        }
        for i in 0..N {
            let erf = erf_value(v[i], t[i] * p[i]);
            v[i] = 0.5 * v[i] * (1.0 + erf);
        }
    }
    for v in tail {
        *v = gelu_erf(*v);
    }
}

pub fn silu_inplace(x: &mut [f32]) {
    for_chunks(x, 4096, x.len() > 65536, |_, c| c.iter_mut().for_each(|v| *v = silu(*v)));
}

pub fn add_inplace(a: &mut [f32], b: &[f32]) {
    crate::kernels::add_inplace(a, b);
}

/// Nearest-neighbour 2x upsampling of `[h*w, c]`.
pub fn upsample2x(x: &[f32], h: usize, w: usize, c: usize) -> Vec<f32> {
    let (oh, ow) = (h * 2, w * 2);
    let mut y = vec![0f32; oh * ow * c];
    for_chunks(&mut y, ow * c, true, |oy, row| {
        let sy = oy / 2;
        for ox in 0..ow {
            let s = (sy * w + ox / 2) * c;
            row[ox * c..(ox + 1) * c].copy_from_slice(&x[s..s + c]);
        }
    });
    y
}

/// Per-pixel channel concatenation `[n, ca] ++ [n, cb] -> [n, ca + cb]`.
pub fn concat_channels(a: &[f32], ca: usize, b: &[f32], cb: usize, n: usize) -> Vec<f32> {
    let c = ca + cb;
    let mut y = vec![0f32; n * c];
    for_chunks(&mut y, c, n > 1, |p, r| {
        r[..ca].copy_from_slice(&a[p * ca..(p + 1) * ca]);
        r[ca..].copy_from_slice(&b[p * cb..(p + 1) * cb]);
    });
    y
}

/// Sinusoidal timestep embedding (diffusers `get_timestep_embedding`).
pub fn timestep_embedding(t: f32, dim: usize, flip_sin_to_cos: bool, freq_shift: f32) -> Vec<f32> {
    let half = dim / 2;
    let mut e = vec![0f32; dim];
    for i in 0..half {
        let exponent = -(10000f64.ln()) * i as f64 / (half as f64 - freq_shift as f64);
        let a = t as f64 * exponent.exp();
        let (s, c) = (a.sin() as f32, a.cos() as f32);
        if flip_sin_to_cos {
            e[i] = c;
            e[half + i] = s;
        } else {
            e[i] = s;
            e[half + i] = c;
        }
    }
    e
}

// ---- attention -----------------------------------------------------------------------------------

/// A plain f32 matrix used as the "weights" side of the quantized-matmul driver, which then runs
/// its f32 GEMM tiles (attention scores and the probability-times-value product).
struct F32Mat<'a> {
    m: &'a [f32],
    n_out: usize,
    n_in: usize,
}

impl QMat for F32Mat<'_> {
    fn n_out(&self) -> usize {
        self.n_out
    }
    fn n_in(&self) -> usize {
        self.n_in
    }
    fn bytes(&self) -> usize {
        self.m.len() * 4
    }
    // Float-stored: the driver takes the f32 GEMM at any row count, never the int8 decode
    // kernels (whose row limit, `kernels::decode_max_tokens`, speculative decoding raises).
    fn dense(&self) -> bool {
        true
    }
    fn dequantize_rows(&self, r0: usize, r1: usize, out: &mut [f32]) {
        out[..(r1 - r0) * self.n_in].copy_from_slice(&self.m[r0 * self.n_in..r1 * self.n_in]);
    }
    unsafe fn rows_t1(&self, _: &QAct, _: usize, _: *mut f32, _: usize, _: usize) {
        unreachable!("f32 matmuls run on the GEMM (dense)")
    }
    unsafe fn rows_tc(&self, _: &QAct, _: usize, _: usize, _: *mut f32, _: usize, _: usize) {
        unreachable!("f32 matmuls run on the GEMM (dense)")
    }
}

/// `y[t][n_out] = x[t][n_in] * m[n_out][n_in]^T` in f32 (pads `t` up to 8).
pub(crate) fn matmul_f32(m: &[f32], n_out: usize, n_in: usize, x: &[f32], t: usize) -> Vec<f32> {
    let tp = t.max(8);
    let mut xp;
    let xs = if tp != t {
        xp = vec![0f32; tp * n_in];
        xp[..t * n_in].copy_from_slice(x);
        &xp[..]
    } else {
        x
    };
    let mut y = vec![0f32; tp * n_out];
    let mat = F32Mat { m, n_out, n_in };
    crate::kernels::matmul_quant_multi(&mut [(&mat, &mut y[..])], xs, tp);
    y.truncate(t * n_out);
    y
}

/// Multi-head attention. `q` is `[tq, heads*dh]`, `k` and `v` are `[tk, heads*dh]`; returns
/// `[tq, heads*dh]`. `causal` masks keys after each query (CLIP's text encoder).
#[allow(clippy::too_many_arguments)]
pub fn attention(q: &[f32], k: &[f32], v: &[f32], tq: usize, tk: usize, heads: usize, dh: usize, causal: bool) -> Vec<f32> {
    let _t = timing::start(timing::ATTN);
    // Big enough to beat a device round trip: on the accelerator.
    if let Some(be) = crate::gpu::active()
        && 4.0 * (tq * tk * heads * dh) as f64 >= 1e8
    {
        let mut out = vec![0f32; tq * heads * dh];
        if be.attention(q, k, v, tq, tk, heads, dh, causal, &mut out) {
            check_gpu("attention", &out, || attention_cpu(q, k, v, tq, tk, heads, dh, causal, None));
            return out;
        }
    }
    attention_cpu(q, k, v, tq, tk, heads, dh, causal, None)
}

/// [`attention`] (not causal) whose softmax takes its exponentials 16 at a time on the CPU
/// ([`crate::kernels::fast_exp`], relative error about 1e-7) instead of one libm call per score,
/// which is half of the blocked attention's time at 64-wide heads. For the audio models
/// (Whisper's encoder, the voice isolator); the image models keep [`attention`], whose outputs
/// their references were compared with. Small inputs and the accelerators' paths are
/// [`attention`]'s own.
pub fn attention_fast(q: &[f32], k: &[f32], v: &[f32], tq: usize, tk: usize, heads: usize, dh: usize) -> Vec<f32> {
    if crate::gpu::active().is_some() && 4.0 * (tq * tk * heads * dh) as f64 >= 1e8 {
        return attention(q, k, v, tq, tk, heads, dh, false);
    }
    attention_fast_cpu(q, k, v, tq, tk, heads, dh)
}

/// [`attention_fast`] on the CPU whatever accelerator is loaded (Demucs, whose passes stay on
/// the CPU between its matmuls).
pub fn attention_fast_cpu(q: &[f32], k: &[f32], v: &[f32], tq: usize, tk: usize, heads: usize, dh: usize) -> Vec<f32> {
    let _t = timing::start(timing::ATTN);
    #[cfg(has_simd)]
    if tq * tk >= ATT_BLOCKED_MIN {
        return attention_blocked::<0>(q, k, v, tq, tk, heads, dh, false, None, true);
    }
    attention_two_pass(q, k, v, tq, tk, heads, dh, false, None)
}

/// Each query sees all keys through the end of its chunk, including
/// later rows of that chunk. On the CPU, pack K and V just once for the
/// full chunks that use blocked attention. Small prefixes and a partial
/// last chunk use the same algorithm as separate calls to [`attention_fast`].
pub(crate) fn attention_fast_chunks<const CHUNK: usize>(q: &[f32], k: &[f32], v: &[f32], heads: usize, dh: usize) -> Vec<f32> {
    let d = heads * dh;
    let chunk = CHUNK * d;
    assert!(chunk > 0 && q.len().is_multiple_of(d));
    let mut out = Vec::with_capacity(q.len());
    #[cfg(has_simd)]
    let full = q.len() / chunk * chunk;
    while out.len() < q.len() {
        let start = out.len();
        let end = (start + chunk).min(q.len());
        #[cfg(has_simd)]
        if full >= start + 2 * chunk && CHUNK * (end / d) >= ATT_BLOCKED_MIN && crate::gpu::active().is_none() {
            let _t = timing::start(timing::ATTN);
            out.extend(attention_blocked::<CHUNK>(
                &q[start..full],
                &k[..full],
                &v[..full],
                (full - start) / d,
                full / d,
                heads,
                dh,
                false,
                None,
                true,
            ));
            continue;
        }
        out.extend(attention_fast(
            &q[start..end],
            &k[..end],
            &v[..end],
            (end - start) / d,
            end / d,
            heads,
            dh,
        ));
    }
    out
}

/// [`attention`] (not causal) with a rank-one bias added to the scaled scores: `qb[i] * kb[j]`
/// for query `i` and key `j` (`qb` has `tq` values, `kb` `tk`). Chroma's token mask is one: as
/// diffusers passes it, a float `mask[i] * mask[j]` that PyTorch adds to the scores.
#[allow(clippy::too_many_arguments)]
pub fn attention_bias(q: &[f32], k: &[f32], v: &[f32], tq: usize, tk: usize, heads: usize, dh: usize, qb: &[f32], kb: &[f32]) -> Vec<f32> {
    assert!(qb.len() == tq && kb.len() == tk, "attention bias: one value per query and per key");
    let _t = timing::start(timing::ATTN);
    if let Some(be) = crate::gpu::active()
        && 4.0 * (tq * tk * heads * dh) as f64 >= 1e8
    {
        let mut out = vec![0f32; tq * heads * dh];
        if be.attention_bias(q, k, v, tq, tk, heads, dh, qb, kb, &mut out) {
            check_gpu("attention", &out, || {
                attention_cpu(q, k, v, tq, tk, heads, dh, false, Some((qb, kb)))
            });
            return out;
        }
    }
    attention_cpu(q, k, v, tq, tk, heads, dh, false, Some((qb, kb)))
}

/// Causal self-attention over `t` tokens on the CPU with `key_bias[j]` added to every score of
/// key `j` (a key mask: 0 to attend, a large negative value to hide the key), as the CLIP text
/// encoders take transformers' `attention_mask`.
pub fn attention_key_bias(q: &[f32], k: &[f32], v: &[f32], t: usize, heads: usize, dh: usize, key_bias: &[f32]) -> Vec<f32> {
    assert_eq!(key_bias.len(), t, "attention key bias: one value per key");
    let _t = timing::start(timing::ATTN);
    let ones = vec![1f32; t];
    attention_cpu(q, k, v, t, t, heads, dh, true, Some((&ones, key_bias)))
}

/// A rank-one score bias: one factor per query, one per key.
type Bias<'a> = Option<(&'a [f32], &'a [f32])>;

#[allow(clippy::too_many_arguments)]
fn attention_cpu(q: &[f32], k: &[f32], v: &[f32], tq: usize, tk: usize, heads: usize, dh: usize, causal: bool, bias: Bias) -> Vec<f32> {
    #[cfg(has_simd)]
    if tq * tk >= ATT_BLOCKED_MIN && std::env::var_os("OXINFER_ATTN_TWO_PASS").is_none() {
        return attention_blocked::<0>(q, k, v, tq, tk, heads, dh, causal, bias, false);
    }
    attention_two_pass(q, k, v, tq, tk, heads, dh, causal, bias)
}

/// Minimum query-key pairs for blocked attention.
#[cfg(has_simd)]
const ATT_BLOCKED_MIN: usize = 64 * 64;
/// Query rows per task of [`attention_blocked`] (a multiple of the GEMM tile's 8).
const ATT_QB: usize = 32;
/// Keys per block of [`attention_blocked`] (a multiple of 8).
const ATT_KB: usize = 64;

/// [`attention_two_pass`] as one task per (head, block of 32 queries), each streaming blocks of 64
/// keys with an online softmax ("flash" attention) on the f32 GEMM micro-kernel: no `[tq, tk]`
/// score matrix, and every core busy on its own tiles rather than all of them on one head's
/// small products (which spends most of the time in the pool at a few thousand rows). The
/// softmax is the same up to rounding (running maxima instead of one maximum per row). `fast`:
/// the exponentials of a block's scores vectorized (see [`attention_fast`]).
/// With nonzero `CHUNK`, queries cover the last `tq` of `tk` rows in whole
/// chunks. Reset the query tiling at each boundary to preserve rounding.
#[cfg(has_simd)]
#[allow(clippy::too_many_arguments)]
fn attention_blocked<const CHUNK: usize>(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    tq: usize,
    tk: usize,
    heads: usize,
    dh: usize,
    causal: bool,
    bias: Bias,
    fast: bool,
) -> Vec<f32> {
    use crate::kernels::simd::gemm_8x8;
    let d = heads * dh;
    let scale = 1.0 / (dh as f32).sqrt();
    let nkb = tk.div_ceil(ATT_KB);
    let tkp = nkb * ATT_KB;
    let dhp = dh.next_multiple_of(8);
    // Keys per head, row-major `[tkp, dh]` (zero rows past `tk`); values per head and key block,
    // transposed: `[nkb][dhp][KB]` (the PV product's "weights" are the value columns).
    let mut kp = vec![0f32; heads * tkp * dh];
    for_chunks(&mut kp, tkp * dh, true, |h, kh| {
        for j in 0..tk {
            kh[j * dh..(j + 1) * dh].copy_from_slice(&k[j * d + h * dh..j * d + (h + 1) * dh]);
        }
    });
    let mut vt = vec![0f32; heads * nkb * dhp * ATT_KB];
    for_chunks(&mut vt, nkb * dhp * ATT_KB, true, |h, vh| {
        for j in 0..tk {
            let (b, jj) = (j / ATT_KB, j % ATT_KB);
            let row = &v[j * d + h * dh..j * d + (h + 1) * dh];
            for (c, &x) in row.iter().enumerate() {
                vh[(b * dhp + c) * ATT_KB + jj] = x;
            }
        }
    });
    let nqb = if CHUNK == 0 {
        tq.div_ceil(ATT_QB)
    } else {
        debug_assert!(tk >= tq && tq.is_multiple_of(CHUNK) && !causal && bias.is_none());
        (tq / CHUNK) * CHUNK.div_ceil(ATT_QB)
    };
    let mut out = vec![0f32; tq * d];
    let op = SendPtr(out.as_mut_ptr());
    // With AVX-512 the two products take 16 rows by 16 queries a step
    // (`gemm_tiles_avx512`, whose sums are the 8 x 8 kernel's: the same bits).
    #[cfg(target_arch = "x86_64")]
    let wide16 = crate::kernels::simd::avx512();
    #[cfg(not(target_arch = "x86_64"))]
    let wide16 = false;
    crate::pool::run(heads * nqb, &|task| {
        let (h, q0, nq, tk) = if CHUNK == 0 {
            let q0 = (task % nqb) * ATT_QB;
            (task / nqb, q0, (tq - q0).min(ATT_QB), tk)
        } else {
            // Schedule long prefixes first. Each tile uses the original
            // packed head strides, but only the keys of its own prefix.
            let qb = nqb - 1 - task / heads;
            let per = CHUNK.div_ceil(ATT_QB);
            let start = (qb / per) * CHUNK;
            let offset = (qb % per) * ATT_QB;
            (task % heads, start + offset, (CHUNK - offset).min(ATT_QB), tk - tq + start + CHUNK)
        };
        let tiles = nq.div_ceil(8);
        // The queries as GEMM panels `[tile][dh][8]`, scaled.
        let mut qt = vec![0f32; tiles * dh * 8];
        for i in 0..nq {
            let src = &q[(q0 + i) * d + h * dh..(q0 + i) * d + (h + 1) * dh];
            let (t, l) = (i / 8, i % 8);
            for (c, &x) in src.iter().enumerate() {
                qt[(t * dh + c) * 8 + l] = x * scale;
            }
        }
        let mut s = vec![0f32; tiles * 8 * ATT_KB];
        let mut pt = vec![0f32; tiles * ATT_KB * 8];
        let mut tmp = vec![0f32; tiles * 8 * dhp];
        let mut acc = vec![0f32; nq * dhp];
        let mut m = vec![f32::NEG_INFINITY; nq];
        let mut l = vec![0f32; nq];
        let kh = &kp[h * tkp * dh..(h + 1) * tkp * dh];
        let vh = &vt[h * nkb * dhp * ATT_KB..(h + 1) * nkb * dhp * ATT_KB];
        // Causal: the blocks up to the last query's key.
        let last_kb = if causal {
            ((q0 + nq - 1) / ATT_KB + 1).min(nkb)
        } else {
            tk.div_ceil(ATT_KB)
        };
        for b in 0..last_kb {
            let j0 = b * ATT_KB;
            // Scores `[tiles * 8, KB]`.
            if wide16 {
                // SAFETY: AVX-512F was detected; 64 key rows of `dh`, `tiles` query panels.
                #[cfg(target_arch = "x86_64")]
                unsafe {
                    crate::kernels::simd::gemm_tiles_avx512::<f32>(
                        kh.as_ptr().add(j0 * dh),
                        ATT_KB,
                        dh,
                        qt.as_ptr(),
                        0,
                        tiles,
                        tiles * 8,
                        s.as_mut_ptr(),
                        ATT_KB,
                        0,
                    );
                }
            } else {
                for g in 0..ATT_KB / 8 {
                    for t in 0..tiles {
                        unsafe {
                            gemm_8x8::<f32>(
                                kh.as_ptr().add((j0 + g * 8) * dh),
                                dh,
                                qt.as_ptr().add(t * dh * 8),
                                s.as_mut_ptr(),
                                ATT_KB,
                                g * 8,
                                t * 8,
                                8,
                            );
                        }
                    }
                }
            }
            // Online softmax: rescale what was accumulated to the new maximum.
            for i in 0..nq {
                let row = &mut s[i * ATT_KB..(i + 1) * ATT_KB];
                let lim = if causal {
                    (q0 + i + 1).saturating_sub(j0).min(ATT_KB)
                } else {
                    ATT_KB
                };
                let lim = lim.min(tk.saturating_sub(j0));
                if let Some((qb, kb)) = bias {
                    let a = qb[q0 + i];
                    for (x, &b) in row[..lim].iter_mut().zip(&kb[j0..]) {
                        *x += a * b;
                    }
                }
                let mut mx = m[i];
                for &x in &row[..lim] {
                    mx = mx.max(x);
                }
                let (t, ln) = (i / 8, i % 8);
                if mx == f32::NEG_INFINITY {
                    for jj in 0..ATT_KB {
                        pt[(t * ATT_KB + jj) * 8 + ln] = 0.0;
                    }
                    continue;
                }
                let corr = (m[i] - mx).exp();
                let mut sum = 0f32;
                if fast {
                    sum = exp_sub_sum(&mut row[..lim], mx);
                    for (jj, &e) in row.iter().enumerate() {
                        pt[(t * ATT_KB + jj) * 8 + ln] = if jj < lim { e } else { 0.0 };
                    }
                } else {
                    for (jj, &x) in row.iter().enumerate() {
                        let e = if jj < lim { (x - mx).exp() } else { 0.0 };
                        pt[(t * ATT_KB + jj) * 8 + ln] = e;
                        sum += e;
                    }
                }
                l[i] = l[i] * corr + sum;
                m[i] = mx;
                if corr != 1.0 {
                    acc[i * dhp..(i + 1) * dhp].iter_mut().for_each(|a| *a *= corr);
                }
            }
            // Rows of a partial last tile have zero probabilities: their products are zero.
            for i in nq..tiles * 8 {
                let (t, ln) = (i / 8, i % 8);
                for jj in 0..ATT_KB {
                    pt[(t * ATT_KB + jj) * 8 + ln] = 0.0;
                }
            }
            // `tmp = P V` for this block, `[tiles * 8, dhp]`, then accumulated.
            let vb = &vh[b * dhp * ATT_KB..(b + 1) * dhp * ATT_KB];
            if wide16 {
                // SAFETY: AVX-512F was detected; `dhp` value rows of 64, `tiles` panels.
                #[cfg(target_arch = "x86_64")]
                unsafe {
                    crate::kernels::simd::gemm_tiles_avx512::<f32>(
                        vb.as_ptr(),
                        dhp,
                        ATT_KB,
                        pt.as_ptr(),
                        0,
                        tiles,
                        tiles * 8,
                        tmp.as_mut_ptr(),
                        dhp,
                        0,
                    );
                }
            } else {
                for g in 0..dhp / 8 {
                    for t in 0..tiles {
                        unsafe {
                            gemm_8x8::<f32>(
                                vb.as_ptr().add(g * 8 * ATT_KB),
                                ATT_KB,
                                pt.as_ptr().add(t * ATT_KB * 8),
                                tmp.as_mut_ptr(),
                                dhp,
                                g * 8,
                                t * 8,
                                8,
                            );
                        }
                    }
                }
            }
            for (a, &x) in acc.iter_mut().zip(&tmp[..nq * dhp]) {
                *a += x;
            }
        }
        for i in 0..nq {
            let inv = if l[i] > 0.0 { 1.0 / l[i] } else { 0.0 };
            // SAFETY: each task writes its own (rows, head) slices of `out`.
            let o = unsafe { std::slice::from_raw_parts_mut(op.get().add((q0 + i) * d + h * dh), dh) };
            for (o, &a) in o.iter_mut().zip(&acc[i * dhp..i * dhp + dh]) {
                *o = a * inv;
            }
        }
    });
    out
}

/// `row[j] = exp(row[j] - mx)` in place and the sum of the results: the exponentials 16 a
/// step where the CPU has AVX-512, the sum on 16 running sums.
#[cfg(has_simd)]
#[inline(always)]
fn exp_sub_sum_body(row: &mut [f32], mx: f32) -> f32 {
    let mut acc = [0f32; 16];
    let (c16, tail) = row.as_chunks_mut::<16>();
    for c in c16 {
        for (x, a) in c.iter_mut().zip(&mut acc) {
            *x = crate::kernels::fast_exp(*x - mx);
            *a += *x;
        }
    }
    let mut s = 0f32;
    for h in acc.chunks(8) {
        s += ((h[0] + h[4]) + (h[2] + h[6])) + ((h[1] + h[5]) + (h[3] + h[7]));
    }
    for x in tail {
        *x = crate::kernels::fast_exp(*x - mx);
        s += *x;
    }
    s
}

#[cfg(has_simd)]
crate::kernels::wide_fn!(fn exp_sub_sum(row: &mut [f32], mx: f32) -> f32 = exp_sub_sum_body);

#[cfg(has_simd)]
#[derive(Clone, Copy)]
struct SendPtr(*mut f32);
#[cfg(has_simd)]
unsafe impl Send for SendPtr {}
#[cfg(has_simd)]
unsafe impl Sync for SendPtr {}
#[cfg(has_simd)]
impl SendPtr {
    #[inline(always)]
    fn get(self) -> *mut f32 {
        self.0
    }
}

/// One head at a time: the scores of all queries against all keys, softmax, then the product with
/// the values, each product on the (parallel) f32 GEMM.
#[allow(clippy::too_many_arguments)]
fn attention_two_pass(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    tq: usize,
    tk: usize,
    heads: usize,
    dh: usize,
    causal: bool,
    bias: Bias,
) -> Vec<f32> {
    let d = heads * dh;
    // Zero padding to multiples of 32 keeps the SIMD GEMM tiles on (and changes no dot product).
    let dhp = dh.next_multiple_of(32);
    let tkp = tk.next_multiple_of(32);
    let scale = 1.0 / (dh as f32).sqrt();
    let mut out = vec![0f32; tq * d];
    let mut qh = vec![0f32; tq * dhp];
    let mut kh = vec![0f32; tk * dhp];
    let mut vt = vec![0f32; dh * tkp];
    for h in 0..heads {
        for_chunks(&mut qh, dhp, tq > 64, |i, r| {
            r[..dh].copy_from_slice(&q[i * d + h * dh..i * d + (h + 1) * dh])
        });
        for_chunks(&mut kh, dhp, tk > 64, |j, r| {
            r[..dh].copy_from_slice(&k[j * d + h * dh..j * d + (h + 1) * dh])
        });
        for_chunks(&mut vt, tkp, true, |c, r| {
            for j in 0..tk {
                r[j] = v[j * d + h * dh + c];
            }
        });
        // Scores [tq, tk], then softmax into probabilities padded to [tq, tkp].
        let s = matmul_f32(&kh, tk, dhp, &qh, tq);
        let mut p = vec![0f32; tq * tkp];
        for_chunks(&mut p, tkp, tq > 1, |i, r| {
            let row = &s[i * tk..(i + 1) * tk];
            let lim = if causal { i + 1 } else { tk };
            // The bias of key `j` for this query.
            let bj = |j: usize| bias.map_or(0.0, |(qb, kb)| qb[i] * kb[j]);
            let mut mx = f32::NEG_INFINITY;
            for (j, &x) in row[..lim].iter().enumerate() {
                mx = mx.max(x * scale + bj(j));
            }
            let mut sum = 0f32;
            for j in 0..lim {
                let e = (row[j] * scale + bj(j) - mx).exp();
                r[j] = e;
                sum += e;
            }
            let inv = 1.0 / sum;
            for x in &mut r[..lim] {
                *x *= inv;
            }
        });
        let o = matmul_f32(&vt, dh, tkp, &p, tq);
        for_chunks(&mut out, d, tq > 64, |i, r| {
            r[h * dh..(h + 1) * dh].copy_from_slice(&o[i * dh..(i + 1) * dh])
        });
    }
    out
}

// ---- random numbers ------------------------------------------------------------------------------

/// xoshiro256** seeded through splitmix64, with Box-Muller normals.
pub struct Rng {
    s: [u64; 4],
    spare: Option<f32>,
}

impl Rng {
    pub fn new(seed: u64) -> Self {
        let mut z = seed;
        let mut next = || {
            z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut x = z;
            x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            x ^ (x >> 31)
        };
        Self {
            s: [next(), next(), next(), next()],
            spare: None,
        }
    }

    fn next_u64(&mut self) -> u64 {
        let r = self.s[1].wrapping_mul(5).rotate_left(7).wrapping_mul(9);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        r
    }

    /// Uniform in (0, 1].
    fn uniform(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64 + 1.0) / (1u64 << 53) as f64
    }

    pub fn normal(&mut self) -> f32 {
        if let Some(v) = self.spare.take() {
            return v;
        }
        let (u1, u2) = (self.uniform(), self.uniform());
        let r = (-2.0 * u1.ln()).sqrt();
        let a = 2.0 * std::f64::consts::PI * u2;
        self.spare = Some((r * a.sin()) as f32);
        (r * a.cos()) as f32
    }

    pub fn normals(&mut self, n: usize) -> Vec<f32> {
        (0..n).map(|_| self.normal()).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn direct_pages_match_full_precision_reordering() -> Result<()> {
        // Odd channel counts and final partial chunks. All bf16 patterns, including
        // NaNs, subnormals and both signed zeros, plus both f32 rounding ties.
        for (rows, channels, k) in [(257, 1025, 1), (79, 383, 3), (11, 31, 5)] {
            let count = rows * channels * k * k;
            for (dtype, size) in [("BF16", 2), ("F16", 2), ("F32", 4)] {
                let path = crate::testdir::path(&format!("sd-direct-{dtype}-{k}"));
                let header =
                    serde_json::json!({"m.weight":{"dtype":dtype, "shape":[rows,channels,k,k],"data_offsets":[0,count*size]}}).to_string();
                let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
                bytes.extend(header.as_bytes());
                for n in 0..count {
                    let top = (n as u16).wrapping_mul(53);
                    if size == 4 {
                        bytes.extend([0x8000u16, 0x7fff, 0x8001][n % 3].to_le_bytes());
                    }
                    bytes.extend(top.to_le_bytes());
                }
                std::fs::write(&path, bytes)?;
                let mut t = Tensors::open(&path)?;
                let expected = kernel_rows(&t.f32("m.weight")?, rows, channels, k);
                let lin = t.direct_bf16("m.weight", rows, channels, k)?.unwrap();
                let crate::model::Weight::Bf16(b, _) = lin.w else {
                    panic!("expected bf16")
                };
                assert_eq!(b.len(), expected.len());
                assert!(b.iter().zip(expected).all(|(&v, e)| v == f32_to_bf16(e)));
                t.set_split_f32(true);
                assert_eq!(t.direct_bf16("m.weight", rows, channels, k)?.is_none(), size == 4);
            }
        }
        Ok(())
    }

    #[test]
    fn tiled_merges_round_after_both_stacks_and_transpose() -> Result<()> {
        use crate::sd::lora::{LoraSpec, Loras, Part};
        for (rows, cin, k) in [(25, 1281, 1), (23, 161, 3), (3, 5, 5)] {
            let path = crate::testdir::path("sd-tiled-kernel.safetensors");
            let mut writer = crate::flux::tiny::Tensors::new(21);
            writer.add("m.weight", &[rows, cin, k, k], 0.1, 0.);
            writer.write(&path)?;
            let mut t = Tensors::open(&path)?;
            // Both adapters stay mapped during the merge. Rewriting the first file
            // would change its contents on Unix and fail on Windows.
            let adapter = |role: &str, seed, rank, scale| -> Result<_> {
                let file = crate::testdir::path(&format!("sd-tiled-{role}.safetensors"));
                let mut writer = crate::flux::tiny::Tensors::new(seed);
                writer.add("unet.m.lora_A.weight", &[rank, cin, k, k], 0.1, 0.);
                writer.add("unet.m.lora_B.weight", &[rows, rank, 1, 1], 0.1, 0.);
                writer.write(&file)?;
                Ok(Arc::new(Loras::open(&[LoraSpec::new(file, scale)])?))
            };
            let fixed = adapter("fixed", 3, 4, 0.7)?;
            let selected = adapter("selected", 5, 7, -0.4)?;
            t.set_lora(fixed.resolve(Part::Unet, &t)?);
            t.request = selected.resolve(Part::Unet, &t)?;
            let lin = t.direct_bf16("m.weight", rows, cin, k)?.unwrap();
            fixed.report()?;
            selected.report()?;
            let expected = kernel_rows(&t.f32("m.weight")?, rows, cin, k);
            let crate::model::Weight::Bf16(b, _) = lin.w else {
                panic!("expected bf16")
            };
            assert_eq!(b.len(), expected.len());
            assert!(b.iter().zip(expected).all(|(&v, e)| v == f32_to_bf16(e)));
        }
        Ok(())
    }

    #[test]
    fn f16_weight_slices_match_single_conversions_at_either_alignment() {
        // Every encoding (including subnormals, signed zeros and NaNs), plus a tail.
        let mut bytes: Vec<u8> = (0..=u16::MAX).flat_map(u16::to_le_bytes).collect();
        bytes.extend([1, 2, 3]);
        let n = bytes.len() / 2;
        for offset in [0, 1] {
            bytes.copy_within(..2 * n, offset);
            let src = &bytes[offset..][..2 * n];
            let mut out = vec![f32::NAN; n];
            read_f16(src, &mut out);
            for (&v, &b) in out.iter().zip(src.as_chunks::<2>().0) {
                assert_eq!(v.to_bits(), half::f16::from_le_bytes(b).to_f32().to_bits());
            }
        }
    }

    #[test]
    fn gelu_blocks_preserve_scalar_rounding_and_special_values() {
        let mut x: Vec<_> = (0..=u16::MAX).map(|b| half::f16::from_bits(b).to_f32()).collect();
        x.extend([f32::MIN_POSITIVE, f32::MAX, f32::MIN, f32::from_bits(1), -f32::from_bits(1)]);
        let mut out = x.clone();
        gelu_slice(&mut out);
        for (got, v) in out.into_iter().zip(x) {
            let expected = gelu_erf(v);
            if expected.is_nan() {
                assert!(got.is_nan());
            } else {
                assert_eq!(got.to_bits(), expected.to_bits(), "input {v}");
            }
        }
    }

    #[test]
    fn consuming_group_norm_convolution_matches_the_borrowed_input() {
        crate::gpu::on_cpu(|| {
            let mut rng = Rng::new(409);
            let (h, w, c) = (32, 35, 32);
            let x = rng.normals(h * w * c);
            let norm = GroupNorm {
                w: rng.normals(c),
                b: rng.normals(c),
                groups: 8,
                eps: 1e-6,
            };
            let conv = Conv::from_kernel(&rng.normals(c * 9 * c), c, c, 3, Some(rng.normals(c))).unwrap();
            let expected = conv.forward_pre(&x, h, w, 1, Pre::Group(&norm, true)).0;
            assert_eq!(conv.forward_group_silu(x, h, w, &norm), expected);
        });
    }

    #[test]
    fn upsampling_inside_convolution_matches_a_materialized_frame() {
        crate::gpu::on_cpu(|| {
            let mut rng = Rng::new(402);
            for (h, w, cin, cout, split) in [
                (5, 9, 7, 13, false),
                (16, 17, 32, 48, false),
                (17, 21, 32, 32, true),
                (8, 173, 256, 16, false),
            ] {
                let x = rng.normals(h * w * cin);
                let conv = Conv::from_kernel_exact(&rng.normals(cout * 9 * cin), cout, cin, 3, Some(rng.normals(cout)), split).unwrap();
                let expected = conv.forward(&upsample2x(&x, h, w, cin), 2 * h, 2 * w, 1).0;
                let got = conv.forward_upsampled(&x, h, w);
                assert_eq!(got.len(), expected.len());
                for (a, b) in got.into_iter().zip(expected) {
                    assert_eq!(a.to_bits(), b.to_bits());
                }
            }
        });
    }

    #[test]
    fn layer_norm_keeps_row_order_for_groups_and_tails() {
        let mut rng = Rng::new(487);
        for (n, c) in [(1, 511), (77, 1024), (1027, 320), (1025, 91)] {
            let ln = LayerNorm {
                w: rng.normals(c),
                b: rng.normals(c),
                eps: 1e-5,
            };
            let mut x = rng.normals(n * c);
            x[..c].fill(-0.);
            let y = ln.forward(&x, n);
            for (r, got) in x.chunks_exact(c).zip(y.chunks_exact(c)) {
                let mean = r.iter().map(|&v| v as f64).sum::<f64>() / c as f64;
                let var = r.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / c as f64;
                let inv = 1.0 / (var + ln.eps as f64).sqrt();
                for (i, &v) in r.iter().enumerate() {
                    let expected = ((v as f64 - mean) * inv) as f32 * ln.w[i] + ln.b[i];
                    assert_eq!(got[i].to_bits(), expected.to_bits());
                }
            }
        }
    }

    /// Group normalization: the same bits whatever the pool's threads (the sums are taken
    /// in chunks of `GN_CHUNK` pixels, then added in the chunks' order).
    #[test]
    fn group_norm_does_not_depend_on_the_thread_count() {
        let mut rng = Rng::new(11);
        for &(n, c, groups) in &[(4096usize, 64usize, 32usize), (1000, 96, 32), (7, 32, 8), (300, 320, 32)] {
            let gn = GroupNorm {
                w: rng.normals(c),
                b: rng.normals(c),
                groups,
                eps: 1e-6,
            };
            let x: Vec<f32> = rng.normals(n * c).iter().map(|v| v * 3.0 + 0.7).collect();
            let bits = |silu: bool| {
                let mut y = x.clone();
                gn.apply(&mut y, n, silu);
                y.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            };
            pool::init(1);
            let want = [bits(false), bits(true)];
            for (i, silu) in [false, true].into_iter().enumerate() {
                let y = Pre::Group(&gn, silu).apply(&x, n);
                assert_eq!(y.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), want[i]);
            }
            for threads in [1usize, 2, 3, 7, 16, 40] {
                pool::init(threads);
                assert_eq!(bits(false), want[0], "{n} pixels of {c} channels, {threads} threads");
                assert_eq!(bits(true), want[1], "{n} pixels of {c} channels, {threads} threads, SiLU");
            }
        }
    }

    /// The blocked attention against the two-pass one: partial query tiles and key blocks, head
    /// widths that are not multiples of 8, causal masks, fewer keys than queries.
    #[cfg(has_simd)]
    #[test]
    fn blocked_attention_matches_two_pass() {
        let mut rng = Rng::new(7);
        for &(tq, tk, heads, dh, causal) in &[
            (100usize, 100usize, 3usize, 64usize, false),
            (77, 130, 2, 80, false),
            (64, 64, 1, 128, true),
            (129, 129, 2, 72, true),
            (40, 300, 4, 36, false),
            (300, 40, 2, 64, false),
        ] {
            let d = heads * dh;
            let q: Vec<f32> = rng.normals(tq * d).iter().map(|x| x * 2.0).collect();
            let k: Vec<f32> = rng.normals(tk * d).iter().map(|x| x * 2.0).collect();
            let v = rng.normals(tk * d);
            let a = attention_blocked::<0>(&q, &k, &v, tq, tk, heads, dh, causal, None, false);
            let b = attention_two_pass(&q, &k, &v, tq, tk, heads, dh, causal, None);
            let max = a.iter().zip(&b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
            assert!(max < 2e-5, "tq {tq} tk {tk} heads {heads} dh {dh} causal {causal}: max diff {max}");
            if !causal {
                // The vectorized exponentials (`attention_fast`): the same within their error.
                let f = attention_fast(&q, &k, &v, tq, tk, heads, dh);
                let max = f.iter().zip(&b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
                assert!(max < 2e-5, "fast, tq {tq} tk {tk} heads {heads} dh {dh}: max diff {max}");
            }
            if !causal {
                // A rank-one bias: the same in both, and not a no-op.
                let qb: Vec<f32> = (0..tq).map(|i| (i % 3) as f32).collect();
                let kb: Vec<f32> = (0..tk).map(|j| (j % 5) as f32 - 1.5).collect();
                let ab = attention_blocked::<0>(&q, &k, &v, tq, tk, heads, dh, false, Some((&qb, &kb)), false);
                let bb = attention_two_pass(&q, &k, &v, tq, tk, heads, dh, false, Some((&qb, &kb)));
                let max = ab.iter().zip(&bb).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
                assert!(max < 2e-5, "biased, tq {tq} tk {tk} heads {heads} dh {dh}: max diff {max}");
                assert!(ab.iter().zip(&a).any(|(x, y)| (x - y).abs() > 1e-3));
            }
        }
    }

    /// The biased attention against its definition, softmax(q k^T / sqrt(dh) + qb kb^T) v, and
    /// a bias that is constant over the keys of a query changes nothing.
    #[test]
    fn biased_attention_matches_definition() {
        let mut rng = Rng::new(11);
        let (tq, tk, heads, dh) = (9usize, 13usize, 2usize, 8usize);
        let d = heads * dh;
        let (q, k, v) = (rng.normals(tq * d), rng.normals(tk * d), rng.normals(tk * d));
        let qb: Vec<f32> = (0..tq).map(|i| (i % 2) as f32).collect();
        let kb: Vec<f32> = (0..tk).map(|j| if j < 5 { 1.0 } else { 0.0 }).collect();
        let got = attention_two_pass(&q, &k, &v, tq, tk, heads, dh, false, Some((&qb, &kb)));
        for h in 0..heads {
            for i in 0..tq {
                let s: Vec<f64> = (0..tk)
                    .map(|j| {
                        let dot: f64 = (0..dh).map(|c| q[i * d + h * dh + c] as f64 * k[j * d + h * dh + c] as f64).sum();
                        dot / (dh as f64).sqrt() + (qb[i] * kb[j]) as f64
                    })
                    .collect();
                let z: f64 = s.iter().map(|x| x.exp()).sum();
                for c in 0..dh {
                    let want: f64 = (0..tk).map(|j| s[j].exp() / z * v[j * d + h * dh + c] as f64).sum();
                    assert!((got[i * d + h * dh + c] as f64 - want).abs() < 1e-5);
                }
            }
        }
        let ones = vec![1f32; tk];
        let a = attention_two_pass(&q, &k, &v, tq, tk, heads, dh, false, Some((&qb, &ones)));
        let b = attention_two_pass(&q, &k, &v, tq, tk, heads, dh, false, None);
        assert!(a.iter().zip(&b).all(|(x, y)| (x - y).abs() < 1e-5));
    }

    #[test]
    fn attention_projections_match_separate_jobs_with_bias_and_split_weights() {
        crate::gpu::on_cpu(|| {
            let mut rng = Rng::new(734);
            let (cin, cout) = (128, 96);
            let q = Linear::from_parts(&rng.normals(cin * cout), cout, cin, Some(rng.normals(cout))).unwrap();
            let kw = rng.normals(cin * cout);
            let k = Linear::from_parts(&kw, cout, cin, None).unwrap();
            let v = Linear::from_parts(&rng.normals(cin * cout), cout, cin, Some(rng.normals(cout))).unwrap();
            let x = rng.normals(1024 * cin);
            let check = |k: &Linear, t| {
                let input = &x[..t * cin];
                let [a, b, c] = Linear::projections([&q, k, &v], input, t);
                for (l, got) in [(&q, a), (k, b), (&v, c)] {
                    for (actual, expected) in got.iter().zip(l.forward(input, t)) {
                        assert_eq!(actual.to_bits(), expected.to_bits());
                    }
                }
            };
            check(&k, 1);
            check(&k, 77);
            check(&k, 1024);
            let u = Linear::from_parts(&rng.normals(cin * 64), 64, cin, None).unwrap();
            let input = &x[..77 * cin];
            let [keys, values] = Linear::projections([&k, &u], input, 77);
            assert_eq!(keys, k.forward(input, 77));
            assert_eq!(values, u.forward(input, 77));
            check(&k.with_residual(&kw).unwrap(), 77);
        });
    }

    /// f32 matmuls stay on the GEMM even when speculative decoding has raised the decode-kernel
    /// row limit above their (padded) row count.
    #[test]
    fn f32_matmul_ignores_decode_row_limit() {
        let (n_out, n_in, t) = (24, 64, 9);
        let m: Vec<f32> = (0..n_out * n_in).map(|i| ((i * 7 % 13) as f32 - 6.0) / 8.0).collect();
        let x: Vec<f32> = (0..t * n_in).map(|i| ((i * 5 % 11) as f32 - 5.0) / 4.0).collect();
        let mat = F32Mat { m: &m, n_out, n_in };
        let mut y = vec![0f32; t * n_out];
        crate::kernels::matmul_quant_multi_at(&mut [(&mat, &mut y[..])], &x, t, 16);
        for r in 0..t {
            for o in 0..n_out {
                let want: f64 = (0..n_in).map(|k| m[o * n_in + k] as f64 * x[r * n_in + k] as f64).sum();
                assert!((y[r * n_out + o] as f64 - want).abs() < 1e-3, "row {r} out {o}");
            }
        }
    }
}
