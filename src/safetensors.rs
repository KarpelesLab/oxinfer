//! Minimal zero-copy safetensors reader (single file or sharded directory).

#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
pub mod dfloat;
mod gptq;

use crate::pool;
use crate::quant::PageVec;
use crate::quant::{Q4Matrix, QBuf, QKind, QMatrix};
use anyhow::{Context, Result, bail};
#[cfg(not(target_arch = "wasm32"))]
use memmap2::Mmap;
use std::collections::{BTreeMap, HashMap};
#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

#[derive(Debug, Clone, Default)]
#[non_exhaustive]
pub struct TensorInfo {
    pub dtype: String,
    pub shape: Vec<usize>,
    /// Absolute byte range inside the file.
    pub start: usize,
    pub end: usize,
    /// An MLX affine-quantized matrix: `dtype`/`shape` then describe the logical bf16 matrix,
    /// while the packed values sit at `start..end` (scales and biases are sibling tensors).
    pub mlx: Option<MlxQuant>,
    /// A ggml-quantized tensor (GGUF): its ggml type id; `dtype` is then "GGML".
    pub ggml: Option<u32>,
}

#[derive(Debug, Clone, Copy, Default)]
#[non_exhaustive]
pub struct MlxQuant {
    pub bits: usize,
    pub group: usize,
    /// Scale and bias respectively, true for F16 and false for BF16.
    pub(crate) half: [bool; 2],
}

impl MlxQuant {
    // The byte decoder handles individual bytes and paired nibbles.
    // Other widths need a whole number of eight-code chunks.
    pub(crate) fn byte_groups(self) -> bool {
        self.bits == 8 || (self.bits == 4 && self.group.is_multiple_of(2)) || self.group.is_multiple_of(8)
    }
}

/// MLX checkpoints (mlx-lm / mlx-vlm) name multimodal weights `language_model.model.*`,
/// `vision_tower.*`, ...; the loaders use the transformers names `model.language_model.*`, ...
fn mlx_canonical(n: &str) -> String {
    if let Some(r) = n.strip_prefix("language_model.model.") {
        // MoE experts (Gemma 4 26B-A4B): `experts.switch_glu.gate_proj.weight` is the 3D
        // `experts.gate_proj` of transformers' unfused layout.
        if let Some((pre, rest)) = r.split_once(".experts.switch_glu.") {
            let rest = rest.strip_suffix(".weight").unwrap_or(rest);
            return format!("model.language_model.{pre}.experts.{rest}");
        }
        return format!("model.language_model.{r}");
    }
    // Per-module overrides name the head without its tensor suffix.
    if n == "language_model.lm_head" {
        return "lm_head".into();
    }
    if let Some(r) = n.strip_prefix("language_model.lm_head.") {
        return format!("lm_head.{r}");
    }
    for p in [
        "vision_tower.",
        "embed_vision.",
        "audio_tower.",
        "embed_audio.",
        "multi_modal_projector.",
    ] {
        if n.starts_with(p) {
            return format!("model.{n}");
        }
    }
    n.to_string()
}

/// Float checkpoints pass through BF16 on load. Share the rounding
/// step with the quantized writer, including unaligned input tensors.
fn floats_to_bf16(data: &[u8], f32_values: bool, dst: &mut [u16]) {
    if f32_values {
        for (o, c) in dst.iter_mut().zip(data.as_chunks::<4>().0) {
            *o = half::bf16::from_f32(f32::from_le_bytes(*c)).to_bits();
        }
    } else {
        for (o, c) in dst.iter_mut().zip(data.as_chunks::<2>().0) {
            *o = half::bf16::from_f32(half::f16::from_le_bytes(*c).to_f32()).to_bits();
        }
    }
}

/// Unpack MLX affine bytes straight into a matrix's BF16 storage. Large
/// projections (especially the output head) split into independent groups
/// of rows with no intermediate float matrix or per-row allocation.
fn mlx_dense_bf16(w: &[u8], scales: &[u16], biases: &[u16], q: MlxQuant, out: &mut [u16]) {
    let group = q.group;
    let bytes = group * q.bits / 8;
    assert!(q.byte_groups());
    assert_eq!(w.len(), scales.len() * bytes);
    assert_eq!(out.len(), scales.len() * group);
    assert_eq!(biases.len(), scales.len());
    let groups_per_job = (128 * 1024 / group).max(1);
    let fill = |first: usize, dst: &mut [u16]| {
        for (g, y) in dst.chunks_exact_mut(group).enumerate() {
            let index = first + g;
            let s = crate::quant::mlx_f32(scales[index], q.half[0]);
            let b = crate::quant::mlx_f32(biases[index], q.half[1]);
            let src = &w[index * bytes..(index + 1) * bytes];
            crate::quant::mlx_group(src, q.bits, s, b, y, |x| half::bf16::from_f32(x).to_bits());
        }
    };
    if scales.len() <= groups_per_job {
        return fill(0, out);
    }
    let p = out.as_mut_ptr() as usize;
    pool::run(scales.len().div_ceil(groups_per_job), &|i| {
        let first = i * groups_per_job;
        let n = groups_per_job.min(scales.len() - first) * group;
        // SAFETY: the input lengths were checked above. Each job owns
        // disjoint complete groups and all finish before the borrow ends.
        let dst = unsafe { std::slice::from_raw_parts_mut((p as *mut u16).add(first * group), n) };
        fill(first, dst);
    });
}

/// Repack MLX's consecutive 5-bit codes into ggml's high-bit plane
/// followed by paired nibbles (values j and j+16 in byte j).
fn mlx_q5_blocks(w: &[u8], s: &[u16], b: &[u16], half: [bool; 2], per_group: usize, out: &mut [u8]) {
    let fp16 = |x: u16, already_half: bool| {
        if already_half {
            x
        } else {
            half::f16::from_f32(crate::kernels::bf16_to_f32(x)).to_bits()
        }
        .to_le_bytes()
    };
    let unpack = |p: &[u8]| {
        let lo = u32::from_le_bytes(p[..4].try_into().unwrap()) as u64;
        lo | (p[4] as u64) << 32
    };
    for (i, (src, dst)) in w.as_chunks::<20>().0.iter().zip(out.as_chunks_mut::<24>().0).enumerate() {
        let g = i / per_group;
        dst[..2].copy_from_slice(&fp16(s[g], half[0]));
        dst[2..4].copy_from_slice(&fp16(b[g], half[1]));
        let mut high = 0u32;
        for k in 0..2 {
            let a = unpack(&src[k * 5..]);
            let b = unpack(&src[k * 5 + 10..]);
            for j in 0..8 {
                let (lo, hi) = ((a >> (5 * j)) as u8, (b >> (5 * j)) as u8);
                let n = 8 * k + j;
                dst[8 + n] = (lo & 15) | (hi << 4);
                high |= ((lo as u32 >> 4) & 1) << n;
                high |= ((hi as u32 >> 4) & 1) << (16 + n);
            }
        }
        dst[4..8].copy_from_slice(&high.to_le_bytes());
    }
}

/// Reinterprets little-endian bytes as `T` words, borrowing when aligned.
fn words<T: Copy>(b: &[u8]) -> std::borrow::Cow<'_, [T]>
where
    [T]: ToOwned<Owned = Vec<T>>,
{
    let n = b.len() / std::mem::size_of::<T>();
    if (b.as_ptr() as usize).is_multiple_of(std::mem::align_of::<T>()) {
        std::borrow::Cow::Borrowed(unsafe { std::slice::from_raw_parts(b.as_ptr() as *const T, n) })
    } else {
        let mut v = Vec::<T>::with_capacity(n);
        unsafe {
            std::ptr::copy_nonoverlapping(b.as_ptr(), v.as_mut_ptr() as *mut u8, n * std::mem::size_of::<T>());
            v.set_len(n);
        }
        std::borrow::Cow::Owned(v)
    }
}

/// The length of a safetensors header from its first 8 bytes `n8`, in a file of `file_len`
/// bytes: an error when the header would not fit in the file.
fn header_len(n8: [u8; 8], file_len: usize) -> Result<usize> {
    let n = u64::from_le_bytes(n8);
    match usize::try_from(n) {
        Ok(n) if n <= file_len.saturating_sub(8) => Ok(n),
        _ => bail!("header length {n} exceeds file"),
    }
}

/// Bytes per element of a safetensors dtype, for those of a whole number of bytes.
fn dtype_size(dtype: &str) -> Option<usize> {
    Some(match dtype {
        "BOOL" | "U8" | "I8" | "F8_E4M3" | "F8_E5M2" | "F8_E8M0" => 1,
        "U16" | "I16" | "F16" | "BF16" => 2,
        "U32" | "I32" | "F32" => 4,
        "U64" | "I64" | "F64" | "C64" => 8,
        _ => return None,
    })
}

/// A safetensors header stores one object per tensor. Read those directly
/// into the tensor table. Only the optional metadata can contain arbitrary
/// JSON values.
struct TensorHeader {
    dtype: String,
    shape: Vec<usize>,
    offsets: [usize; 2],
}

impl<'de> serde::Deserialize<'de> for TensorHeader {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        use serde::de::{Error, MapAccess, Visitor};

        #[derive(serde::Deserialize)]
        #[serde(field_identifier, rename_all = "snake_case")]
        enum Field {
            Dtype,
            Shape,
            DataOffsets,
            #[serde(other)]
            Other,
        }
        struct ReadTensor;
        impl<'de> Visitor<'de> for ReadTensor {
            type Value = TensorHeader;
            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("an object with dtype, shape and data_offsets")
            }
            fn visit_map<M: MapAccess<'de>>(self, mut m: M) -> std::result::Result<Self::Value, M::Error> {
                let (mut dtype, mut shape, mut offsets) = (None, None, None);
                while let Some(field) = m.next_key()? {
                    match field {
                        Field::Dtype => dtype = Some(m.next_value().map_err(|e| M::Error::custom(format!("bad dtype: {e}")))?),
                        Field::Shape => shape = Some(m.next_value().map_err(|e| M::Error::custom(format!("bad shape: {e}")))?),
                        Field::DataOffsets => {
                            offsets = Some(m.next_value().map_err(|e| M::Error::custom(format!("bad data_offsets: {e}")))?)
                        }
                        Field::Other => {
                            m.next_value::<serde_json::Value>()?;
                        }
                    }
                }
                Ok(TensorHeader {
                    dtype: dtype.ok_or_else(|| M::Error::missing_field("dtype"))?,
                    shape: shape.ok_or_else(|| M::Error::missing_field("shape"))?,
                    offsets: offsets.ok_or_else(|| M::Error::missing_field("data_offsets"))?,
                })
            }
        }
        d.deserialize_map(ReadTensor)
    }
}

struct ParsedHeader {
    tensors: HashMap<String, TensorInfo>,
    metadata: HashMap<String, String>,
}

fn read_tensors(head: &[u8], data_start: usize, file_len: usize) -> Result<ParsedHeader> {
    use serde::de::{Deserializer, Error, MapAccess, Visitor};
    struct ReadHeader {
        data_start: usize,
        file_len: usize,
    }
    impl<'de> Visitor<'de> for ReadHeader {
        type Value = ParsedHeader;
        fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
            f.write_str("a safetensors header object")
        }
        fn visit_map<M: MapAccess<'de>>(self, mut m: M) -> std::result::Result<Self::Value, M::Error> {
            // About 100 bytes per tensor in native Mistral 5 headers. Cap
            // this initial reservation for files with large metadata.
            let mut h = ParsedHeader {
                tensors: HashMap::with_capacity((self.data_start / 100).min(65_536)),
                metadata: HashMap::new(),
            };
            while let Some(name) = m.next_key::<String>()? {
                if name == "__metadata__" {
                    let value: serde_json::Value = m.next_value()?;
                    h.metadata.clear();
                    if let serde_json::Value::Object(fields) = value {
                        for (k, v) in fields {
                            if let serde_json::Value::String(s) = v {
                                h.metadata.insert(k, s);
                            }
                        }
                    }
                    continue;
                }
                let entry: TensorHeader = m.next_value().map_err(|e| M::Error::custom(format!("tensor {name}: {e}")))?;
                let info = entry.checked(&name, self.data_start, self.file_len).map_err(M::Error::custom)?;
                h.tensors.insert(name, info);
            }
            Ok(h)
        }
    }
    let mut de = serde_json::Deserializer::from_slice(head);
    let h = de.deserialize_map(ReadHeader { data_start, file_len })?;
    de.end()?;
    Ok(h)
}

impl TensorHeader {
    fn checked(self, name: &str, data_start: usize, file_len: usize) -> Result<TensorInfo> {
        let TensorHeader {
            dtype,
            shape,
            offsets: offs,
        } = self;
        let (Some(start), Some(end)) = (data_start.checked_add(offs[0]), data_start.checked_add(offs[1])) else {
            bail!("tensor {name} out of bounds");
        };
        if end > file_len || start > end {
            bail!("tensor {name} out of bounds");
        }
        // The readers size their outputs by the shape: it must be the bytes' (for the dtypes
        // whose size is known; others are refused by whoever reads them).
        if let Some(size) = dtype_size(&dtype) {
            let numel = shape.iter().try_fold(1usize, |n, &d| n.checked_mul(d));
            if numel.and_then(|n| n.checked_mul(size)) != Some(end - start) {
                bail!("tensor {name}: shape {shape:?} of {dtype} does not match its {} bytes", end - start);
            }
        }
        Ok(TensorInfo {
            dtype,
            shape,
            start,
            end,
            mlx: None,
            ggml: None,
        })
    }
}

enum Storage {
    /// A mapped file, kept open for streaming reads (`crate::stream`).
    #[cfg(not(target_arch = "wasm32"))]
    Mmap(Mmap, File),
    /// Heap copy in a page-aligned, page-multiple allocation (so accelerators can map it in place):
    /// (buffer, file length, padding before the file's first byte). The padding puts the tensor
    /// data on a 16-byte boundary when the header length leaves it unaligned (as MLX writes it).
    Heap(PageVec<u64>, usize, usize),
    /// Kept by the host (browser), read by range; tensors in it are only usable as row tables.
    Host(crate::fsx::HostFile),
}

/// Sample the same regions of large shards whether mapped, held by the host or
/// read a range at a time. A checkpoint's end and midpoint are always included.
pub(crate) fn sample_shard(len: u64, mut hash: impl FnMut(u64, usize) -> Result<u64>) -> Result<u64> {
    if len <= 8 << 20 {
        return hash(0, len as usize);
    }
    const PAGE: usize = 4096;
    let mut samples = len.to_le_bytes().to_vec();
    for i in 0..=16 {
        let start = ((len - PAGE as u64) as u128 * i / 16) as u64;
        samples.extend_from_slice(&hash(start, PAGE)?.to_le_bytes());
    }
    Ok(crate::snapshot::hash_fast(&samples))
}

impl Storage {
    fn snapshot_hash(&self) -> Result<u64> {
        use crate::snapshot::hash_fast;
        let len = match self {
            Storage::Host(h) => h.len,
            other => other.bytes().len(),
        };
        sample_shard(len as u64, |offset, count| {
            if let Storage::Host(h) = self {
                let mut buf = vec![0; count];
                crate::fsx::read_host(*h, offset, &mut buf)?;
                Ok(hash_fast(&buf))
            } else {
                let start = offset as usize;
                Ok(hash_fast(&self.bytes()[start..start + count]))
            }
        })
    }

    fn bytes(&self) -> &[u8] {
        match self {
            #[cfg(not(target_arch = "wasm32"))]
            Storage::Mmap(m, _) => &m[..],
            Storage::Heap(v, n, pad) => unsafe { std::slice::from_raw_parts((v.as_ptr() as *const u8).add(*pad), *n) },
            Storage::Host(_) => &[],
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl Drop for Storage {
    fn drop(&mut self) {
        let a = match self {
            Storage::Mmap(m, _) => m.as_ptr() as usize,
            Storage::Heap(v, _, pad) => v.as_ptr() as usize + *pad,
            Storage::Host(_) => return,
        };
        FILES.write().unwrap().retain(|r| r.addr != a);
        #[cfg(all(unix, target_os = "linux"))]
        if let Storage::Mmap(m, _) = self {
            release_mapping(m);
        }
    }
}

/// Drops the page tables of a large mapping across threads before it is unmapped: a mapped
/// checkpoint whose pages were all read (35 GB of Qwen4-35B-A3B, its experts uploaded to a GPU)
/// took 0.7 s to unmap on one thread at exit (an RTX PRO 6000 machine). `MADV_DONTNEED` on a
/// read-only file mapping only drops the process's references to the page cache (a later read
/// would fault the same bytes back), and ranges of it run in parallel, unlike `munmap`'s.
#[cfg(all(unix, target_os = "linux"))]
fn release_mapping(m: &Mmap) {
    const MIN: usize = 1 << 30;
    const CHUNK: usize = 256 << 20;
    let len = m.len();
    if len < MIN {
        return;
    }
    let chunks = len.div_ceil(CHUNK);
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get()).min(16).min(chunks);
    let next = std::sync::atomic::AtomicUsize::new(0);
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| {
                loop {
                    let c = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if c >= chunks {
                        break;
                    }
                    let off = c * CHUNK;
                    // SAFETY: the mapping is being dropped (no reference into it is left) and is a
                    // read-only map of a file: dropping its pages loses nothing.
                    let _ = unsafe { m.unchecked_advise_range(memmap2::UncheckedAdvice::DontNeed, off, CHUNK.min(len - off)) };
                }
            });
        }
    });
}

/// A checkpoint file's bytes in memory (`FILES`): mapped, or read into memory (with the file
/// open again, to map its pages back in place: [`release_copied`]).
#[cfg(not(target_arch = "wasm32"))]
#[cfg_attr(not(unix), allow(dead_code))] // `len` / `heap`: pages are given back on unix only
struct FileBytes {
    addr: usize,
    len: usize,
    heap: Option<File>,
}

/// The checkpoint files in memory.
#[cfg(not(target_arch = "wasm32"))]
static FILES: std::sync::RwLock<Vec<FileBytes>> = std::sync::RwLock::new(Vec::new());

/// The page size the system maps files in.
#[cfg(unix)]
fn page_size() -> usize {
    unsafe extern "C" {
        fn getpagesize() -> i32;
    }
    (unsafe { getpagesize() }).max(4096) as usize
}

/// Whether [`release_copied`] can give `[addr, addr + len)` back: it lies in a checkpoint file
/// that is mapped, or read into memory at a page-aligned place (GGUF files: their bytes at the
/// allocation's start).
pub fn releasable(addr: usize, len: usize) -> bool {
    #[cfg(unix)]
    {
        let page = page_size();
        FILES
            .read()
            .unwrap()
            .iter()
            .any(|f| addr >= f.addr && addr + len <= f.addr + f.len && f.addr.is_multiple_of(page))
    }
    #[cfg(not(unix))]
    {
        let _ = (addr, len);
        false
    }
}

/// Gives the memory of `[addr, addr + len)` (its whole pages) back to the system when the range
/// lies in a checkpoint file ([`releasable`]) and is not read for a while: weights an accelerator
/// keeps copies of. The bytes stay the same for any reader, who finds them in the file again: a
/// mapped file's pages are dropped from the page cache (Darwin: `msync(MS_INVALIDATE)`, which
/// `madvise` does not do, see `crate::stream`; elsewhere `madvise(MADV_DONTNEED)`), and the pages of
/// a file read into memory become the file's own again (mapped over in place, copy-on-write,
/// read on use; their memory freed). Nothing else may hold the pages (no accelerator buffer
/// wrapping them). False when the range is not releasable.
pub fn release_copied(addr: usize, len: usize) -> bool {
    #[cfg(unix)]
    {
        unsafe extern "C" {
            fn mmap(addr: *mut std::ffi::c_void, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut std::ffi::c_void;
            #[cfg(any(target_os = "macos", target_os = "ios"))]
            fn msync(addr: *mut std::ffi::c_void, len: usize, flags: i32) -> i32;
            #[cfg(not(any(target_os = "macos", target_os = "ios")))]
            fn madvise(addr: *mut std::ffi::c_void, len: usize, advice: i32) -> i32;
        }
        use std::os::fd::AsRawFd;
        let page = page_size();
        let files = FILES.read().unwrap();
        let Some(f) = files
            .iter()
            .find(|f| addr >= f.addr && addr + len <= f.addr + f.len && f.addr.is_multiple_of(page))
        else {
            return false;
        };
        let (lo, hi) = (addr.next_multiple_of(page), (addr + len) / page * page);
        if hi <= lo {
            return true;
        }
        let p = lo as *mut std::ffi::c_void;
        match &f.heap {
            Some(file) => {
                const PROT_READ_WRITE: i32 = 3;
                const MAP_PRIVATE: i32 = 2;
                const MAP_FIXED: i32 = 0x10;
                // SAFETY: whole pages of the file's heap copy, which holds the file's bytes from
                // `f.addr` on, so the mapping replaces them with the same bytes (private: the
                // allocation stays writable, as its allocator expects when it is freed).
                let r = unsafe {
                    mmap(
                        p,
                        hi - lo,
                        PROT_READ_WRITE,
                        MAP_PRIVATE | MAP_FIXED,
                        file.as_raw_fd(),
                        (lo - f.addr) as i64,
                    )
                };
                r == p
            }
            None => {
                // SAFETY: whole pages of a live read-only file mapping.
                #[cfg(any(target_os = "macos", target_os = "ios"))]
                unsafe {
                    msync(p, hi - lo, 2)
                };
                #[cfg(not(any(target_os = "macos", target_os = "ios")))]
                unsafe {
                    madvise(p, hi - lo, 4)
                };
                true
            }
        }
    }
    #[cfg(not(unix))]
    {
        let _ = (addr, len);
        false
    }
}

/// [`release_copied`] of the `(start, end)` address ranges `spans`, held until
/// [`release_queued`] (a plan build that makes tiled copies of the experts gives the
/// checkpoint's experts back once it is done, not layer by layer while it builds) or until the
/// held ranges pass an eighth of the machine's memory. Giving pages back takes the system CPU
/// time (~0.2 s a GB of pages a GPU buffer wrapped) under its memory map's lock: while each MoE
/// layer gave its experts back on a thread of its own as soon as it had its copies, the wraps,
/// copies and releases of the next layers waited on that lock (Nemotron-3.5 Lightning Q4_0:
/// 1.57 s to build its prefill plan, 0.6 s with the pages given back after it). Meanwhile the
/// experts take their memory twice, hence the bound.
///
/// [`crate::gpu::set_defer_expert_release`] decides whether they are held at all: off, or
/// automatic while the system's free memory would drop below a quarter of the machine's, the
/// ranges are given back at once (on a thread of their own, with any held before).
pub fn release_copied_later(spans: Vec<(usize, usize)>) {
    let defer = crate::gpu::defer_expert_release().unwrap_or_else(|| {
        let bytes: usize = spans.iter().map(|(s, e)| e - s).sum();
        match (crate::platform::free_memory(), crate::platform::total_memory()) {
            (Some(free), Some(total)) => free >= total / 4 + bytes as u64,
            _ => false,
        }
    });
    if !defer {
        release_queued();
        std::thread::spawn(move || {
            for (s, e) in spans {
                release_copied(s, e - s);
            }
        });
        return;
    }
    let cap = (crate::platform::total_memory().unwrap_or(0) / 8).max(1 << 30) as usize;
    let mut q = RELEASES.lock().unwrap_or_else(|e| e.into_inner());
    q.1 += spans.iter().map(|(s, e)| e - s).sum::<usize>();
    q.0.push(spans);
    let full = q.1 > cap;
    drop(q);
    if full {
        release_queued();
    }
}

/// Gives back the ranges [`release_copied_later`] holds, on background threads (one per call
/// that queued them: together, they take a fraction of the time one thread takes for all).
pub fn release_queued() {
    let all = std::mem::take(&mut *RELEASES.lock().unwrap_or_else(|e| e.into_inner()));
    for spans in all.0 {
        std::thread::spawn(move || {
            for (s, e) in spans {
                release_copied(s, e - s);
            }
        });
    }
}

/// Address ranges, `(start, end)`.
type Spans = Vec<(usize, usize)>;

/// The ranges [`release_copied_later`] holds, and their bytes.
static RELEASES: Mutex<(Vec<Spans>, usize)> = Mutex::new((Vec::new(), 0));

impl std::ops::Deref for Storage {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        self.bytes()
    }
}

pub struct SafeTensors {
    mmap: Storage,
    tensors: HashMap<String, TensorInfo>,
    metadata: HashMap<String, String>,
    /// Hadamard-folded tensors of a GGUF file (`prism.hadamard.*`), under their loader names.
    folds: Option<Folds>,
}

/// The folded tensors of a file (see [`crate::hadamard`]) and which of them a loader has taken.
struct Folds {
    weights: HashMap<String, std::sync::Arc<crate::hadamard::Fold>>,
    tables: HashMap<String, std::sync::Arc<crate::hadamard::Fold>>,
    /// (name, as a table) of every fold handed to a loader.
    claimed: Mutex<Vec<(String, bool)>>,
}

/// Lets the system take back the pages `[addr, addr + len)` (page-aligned) of a heap allocation that
/// will not be read again (they stay allocated: the allocation is freed as a whole later).
#[allow(unused_variables)]
fn release_pages(addr: usize, len: usize) {
    #[cfg(any(target_os = "macos", target_os = "ios", target_os = "linux", target_os = "android"))]
    {
        unsafe extern "C" {
            fn madvise(addr: *mut std::ffi::c_void, len: usize, advice: i32) -> i32;
        }
        // (Darwin: MADV_FREE_REUSABLE, which also takes the pages out of the footprint; Linux:
        // MADV_DONTNEED.)
        #[cfg(any(target_os = "macos", target_os = "ios"))]
        const ADVICE: i32 = 7;
        #[cfg(any(target_os = "linux", target_os = "android"))]
        const ADVICE: i32 = 4;
        // SAFETY: the range is whole pages of a live allocation that nothing reads any more.
        unsafe { madvise(addr as *mut std::ffi::c_void, len, ADVICE) };
    }
}

/// Reads a whole file into memory using parallel positional reads (sequential where the
/// platform has no positional read).
#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
pub(crate) fn read_file_parallel(file: &File, len: usize, pad: usize) -> Result<PageVec<u64>> {
    let mut buf = PageVec::<u64>::zeroed_weight((pad + len).div_ceil(8));
    let bytes = unsafe { std::slice::from_raw_parts_mut((buf.as_mut_ptr() as *mut u8).add(pad), len) };
    #[cfg(any(unix, target_os = "fullrust"))]
    const CHUNK: usize = 32 << 20;
    #[cfg(any(unix, target_os = "fullrust"))]
    {
        use std::os::unix::fs::FileExt;
        use std::sync::Mutex;
        let err: Mutex<Option<std::io::Error>> = Mutex::new(None);
        let p = SendBytes(bytes.as_mut_ptr());
        let n = len.div_ceil(CHUNK);
        pool::run(n, &|i| {
            let start = i * CHUNK;
            let end = (start + CHUNK).min(len);
            // SAFETY: chunks are disjoint.
            let chunk = unsafe { std::slice::from_raw_parts_mut(p.get().add(start), end - start) };
            if let Err(e) = file.read_exact_at(chunk, start as u64) {
                *err.lock().unwrap() = Some(e);
            }
        });
        if let Some(e) = err.into_inner().unwrap() {
            return Err(e).context("read weights");
        }
    }
    #[cfg(not(any(unix, target_os = "fullrust")))]
    {
        use std::io::{Read, Seek, SeekFrom};
        let mut f = file;
        f.seek(SeekFrom::Start(0))?;
        f.read_exact(bytes).context("read weights")?;
    }
    Ok(buf)
}

#[cfg(any(unix, target_os = "fullrust"))]
#[derive(Clone, Copy)]
struct SendBytes(*mut u8);
#[cfg(any(unix, target_os = "fullrust"))]
unsafe impl Send for SendBytes {}
#[cfg(any(unix, target_os = "fullrust"))]
unsafe impl Sync for SendBytes {}
#[cfg(any(unix, target_os = "fullrust"))]
impl SendBytes {
    fn get(self) -> *mut u8 {
        self.0
    }
}

impl SafeTensors {
    pub(crate) fn snapshot_hash(&self) -> Result<u64> {
        self.mmap.snapshot_hash()
    }

    pub fn open(path: &Path, in_memory: bool) -> Result<Self> {
        Self::open_part(path, in_memory, None)
    }

    /// [`SafeTensors::open`] for a later file of a split GGUF model, whose tensors are named
    /// (and, merged ones, split) by the first file's header (`gguf`).
    fn open_part(path: &Path, in_memory: bool, gguf: Option<&crate::gguf::Header>) -> Result<Self> {
        if let Some(hf) = crate::fsx::host_file(path) {
            let mut n8 = [0u8; 8];
            crate::fsx::read_host(hf, 0, &mut n8)?;
            let n = header_len(n8, hf.len).with_context(|| path.display().to_string())?;
            let mut head = vec![0u8; n];
            crate::fsx::read_host(hf, 8, &mut head)?;
            return Self::from_header(path, Storage::Host(hf), Some(&head), 8 + n, hf.len);
        }
        #[cfg(not(target_arch = "wasm32"))]
        let mmap = if in_memory {
            use std::io::Read;
            let mut file = File::open(path).with_context(|| format!("open {}", path.display()))?;
            let len = file.metadata()?.len() as usize;
            let mut n8 = [0u8; 8];
            file.read_exact(&mut n8)
                .with_context(|| format!("{}: file too small", path.display()))?;
            let data_start = 8usize.saturating_add(u64::from_le_bytes(n8) as usize);
            // GGUF data is aligned within the file already (and its offsets are absolute).
            let pad = if &n8[..4] == b"GGUF" { 0 } else { (16 - data_start % 16) % 16 };
            let v = read_file_parallel(&file, len, pad)?;
            FILES.write().unwrap().push(FileBytes {
                addr: v.as_ptr() as usize + pad,
                len,
                heap: Some(file),
            });
            Storage::Heap(v, len, pad)
        } else {
            let file = File::open(path).with_context(|| format!("open {}", path.display()))?;
            let map = unsafe { Mmap::map(&file) }.with_context(|| format!("mmap {}", path.display()))?;
            FILES.write().unwrap().push(FileBytes {
                addr: map.as_ptr() as usize,
                len: map.len(),
                heap: None,
            });
            Storage::Mmap(map, file)
        };
        #[cfg(target_arch = "wasm32")]
        let mmap = {
            let _ = in_memory;
            let (v, len) = crate::fsx::read_pages(path)?;
            Storage::Heap(v, len, 0)
        };
        if mmap.len() < 8 {
            bail!("{}: file too small", path.display());
        }
        if mmap.len() >= 4 && &mmap[..4] == b"GGUF" {
            return Self::from_gguf(path, mmap, gguf);
        }
        if crate::torch::is_torch_zip(&mmap) {
            let tensors = crate::torch::read_tensors(&mmap)
                .with_context(|| format!("{}: read PyTorch checkpoint", path.display()))?
                .into_iter()
                .map(|(name, t)| {
                    let info = TensorInfo {
                        dtype: t.dtype.to_string(),
                        shape: t.shape,
                        start: t.start,
                        end: t.end,
                        mlx: None,
                        ggml: None,
                    };
                    (name, info)
                })
                .collect();
            return Ok(Self {
                mmap,
                tensors,
                metadata: HashMap::new(),
                folds: None,
            });
        }
        let n = header_len(mmap[..8].try_into().unwrap(), mmap.len()).with_context(|| path.display().to_string())?;
        let len = mmap.len();
        Self::from_header(path, mmap, None, 8 + n, len)
    }

    fn from_gguf(path: &Path, mmap: Storage, part: Option<&crate::gguf::Header>) -> Result<Self> {
        let h = crate::gguf::parse_weight_header(&mmap).with_context(|| format!("{}", path.display()))?;
        let mut tensors = HashMap::new();
        let named = match part {
            Some(first) => crate::gguf::hf_tensors_of(&h, first),
            None => crate::gguf::hf_tensors(&h)?,
        };
        // The tensors the loader does not read: said once, an error inside a layer's namespace.
        let meta = part.unwrap_or(&h);
        if part.is_some() || !crate::gguf::own_names(&h) {
            crate::gguf::check_unnamed(path, &h, meta.arch(), meta.n_layers())?;
        }
        for crate::gguf::HfTensor {
            name,
            shape,
            ggml_type: t,
            start,
            end,
        } in named
        {
            let dtype = match t {
                0 => "F32",
                1 => "F16",
                30 => "BF16",
                26 => "I32",
                _ => "GGML",
            };
            let info = TensorInfo {
                dtype: dtype.to_string(),
                shape,
                start,
                end,
                mlx: None,
                ggml: (dtype == "GGML").then_some(t),
            };
            tensors.insert(name, info);
        }
        // Hadamard-folded weights, renamed like the tensors (the first file of a split model
        // carries the metadata and, as llama.cpp's splitter orders them, the folded tensors' names).
        let folds = match crate::hadamard::parse(&h).with_context(|| format!("{}", path.display()))? {
            Some(spec) => {
                let (arch, n_layers) = (h.arch(), h.n_layers());
                let rename = |m: HashMap<String, std::sync::Arc<crate::hadamard::Fold>>| -> Result<HashMap<_, _>> {
                    m.into_iter()
                        .map(|(n, f)| {
                            let t = h.tensors.iter().find(|t| t.name == n).unwrap();
                            let (hf, _) = crate::gguf::hf_tensor(arch, t, n_layers)
                                .with_context(|| format!("prism.hadamard weight {n} is not a tensor the loader reads"))?;
                            Ok((hf, f))
                        })
                        .collect()
                };
                Some(Folds {
                    weights: rename(spec.weights)?,
                    tables: rename(spec.tables)?,
                    claimed: Mutex::new(Vec::new()),
                })
            }
            None => None,
        };
        Ok(Self {
            mmap,
            tensors,
            metadata: crate::gguf::scalar_metadata(&h).into_iter().collect(),
            folds,
        })
    }

    fn from_header(path: &Path, mmap: Storage, host_head: Option<&[u8]>, data_start: usize, file_len: usize) -> Result<Self> {
        // A browser host supplies just the header. For a locally available
        // file, deserialize in place before moving the storage into Self.
        let head = host_head.unwrap_or_else(|| &mmap[8..data_start]);
        let ParsedHeader { mut tensors, metadata } =
            read_tensors(head, data_start, file_len).with_context(|| format!("{}: parse header", path.display()))?;
        if metadata.get("format").map(String::as_str) == Some("mlx") {
            tensors = tensors.into_iter().map(|(k, v)| (mlx_canonical(&k), v)).collect();
        }
        Ok(Self {
            mmap,
            tensors,
            metadata,
            folds: None,
        })
    }

    pub fn info(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.get(name)
    }

    pub fn names(&self) -> impl Iterator<Item = &String> {
        self.tensors.keys()
    }

    /// A `__metadata__` value of the header.
    pub fn metadata(&self, key: &str) -> Option<&str> {
        self.metadata.get(key).map(String::as_str)
    }

    /// Raw bytes of a tensor.
    pub fn bytes(&self, name: &str) -> Result<&[u8]> {
        let t = self.tensors.get(name).with_context(|| format!("missing tensor {name}"))?;
        if let Storage::Host(_) = self.mmap {
            bail!("tensor {name} is kept by the host and can only be read by rows");
        }
        Ok(&self.mmap[t.start..t.end])
    }

    /// Raw bytes of a tensor; from a host-kept file they are copied out (loaders that convert every
    /// weight anyway, like the diffusion models, can then leave whole files outside module memory).
    pub fn bytes_cow(&self, name: &str) -> Result<std::borrow::Cow<'_, [u8]>> {
        let t = self.tensors.get(name).with_context(|| format!("missing tensor {name}"))?;
        match &self.mmap {
            Storage::Host(h) => {
                let mut buf = vec![0u8; t.end - t.start];
                crate::fsx::read_host(*h, t.start as u64, &mut buf)?;
                Ok(std::borrow::Cow::Owned(buf))
            }
            m => Ok(std::borrow::Cow::Borrowed(&m[t.start..t.end])),
        }
    }

    /// Returns a bf16 tensor as a slice of raw u16 bit patterns.
    pub fn bf16(&self, name: &str) -> Result<&[u16]> {
        let t = self.tensors.get(name).with_context(|| format!("missing tensor {name}"))?;
        if let Storage::Host(_) = self.mmap {
            bail!("tensor {name} is kept by the host and can only be read by rows");
        }
        if t.dtype != "BF16" {
            bail!("tensor {name} has dtype {}, expected BF16", t.dtype);
        }
        let b = &self.mmap[t.start..t.end];
        if !(b.as_ptr() as usize).is_multiple_of(2) {
            bail!("tensor {name} is not 2-byte aligned");
        }
        Ok(unsafe { std::slice::from_raw_parts(b.as_ptr() as *const u16, b.len() / 2) })
    }

    pub fn len(&self) -> usize {
        match &self.mmap {
            Storage::Host(h) => h.len,
            m => m.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The mapped file and its bytes, when this file is memory-mapped (`--mmap`).
    pub fn mapping(&self) -> Option<MappedFile<'_>> {
        match &self.mmap {
            #[cfg(not(target_arch = "wasm32"))]
            Storage::Mmap(m, f) => Some(MappedFile { bytes: &m[..], file: f }),
            _ => None,
        }
    }

    /// Touch every page so the weights are resident before the first forward pass.
    pub fn preload(&self) {
        #[cfg(unix)]
        if let Storage::Mmap(m, _) = &self.mmap {
            let _ = m.advise(memmap2::Advice::WillNeed);
        }
        const CHUNK: usize = 64 << 20;
        let bytes: &[u8] = &self.mmap;
        let n = bytes.len().div_ceil(CHUNK);
        let total = std::sync::atomic::AtomicU64::new(0);
        pool::run(n, &|i| {
            let c = &bytes[i * CHUNK..((i + 1) * CHUNK).min(bytes.len())];
            let s: u64 = c.iter().step_by(4096).map(|&b| b as u64).sum();
            total.fetch_add(s, std::sync::atomic::Ordering::Relaxed);
        });
        std::hint::black_box(total);
    }
}

/// A memory-mapped checkpoint file: its bytes as mapped, and the open file (for positional
/// reads and read-ahead hints on the same pages; see `crate::stream`).
#[derive(Clone, Copy)]
pub struct MappedFile<'a> {
    pub bytes: &'a [u8],
    pub file: &'a std::fs::File,
}

/// A model directory: either `model.safetensors` or an index plus shards.
pub struct ModelFiles {
    shards: Vec<SafeTensors>,
    index: HashMap<String, usize>,
    /// Tensors the model loader read, and the format it quantized each to (None: used as stored).
    /// `write_quantized` replays this to produce a pre-quantized checkpoint.
    touched: Mutex<BTreeMap<String, Option<QKind>>>,
    /// Planning a floating-point conversion. The loader records the output
    /// precision while borrowing the unconverted weights.
    pub(crate) defer_quantization: bool,
    /// How each tensor was used: (as a matmul weight, as a lookup table).
    uses: Mutex<HashMap<String, (bool, bool)>>,
    /// bf16 copies of MLX-quantized tensors that were read as plain bf16 (never freed).
    dequantized: Mutex<HashMap<String, PageVec<u16>>>,
    /// Names in `dequantized` that a loader keeps a slice of ([`Self::keep_converted`]).
    kept_converted: Mutex<std::collections::HashSet<String>>,
    /// Aligned copies of tensors from host-kept shards or unaligned mapped ones (never freed).
    copies: Mutex<HashMap<String, (PageVec<u64>, usize)>>,
    /// Tensors whose memory [`ModelFiles::discard`] gave back (reading them again is an error).
    discarded: Mutex<std::collections::HashSet<String>>,
    /// GGUF tensors interleaved in place for the CPU decode kernels ([`ModelFiles::ggml_cpu`]);
    /// reading their bytes otherwise is an error.
    interleaved: Mutex<std::collections::HashSet<String>>,
    /// A LookAtMyQuant pack ([`crate::lamq`]): its packed weights, beside the steering file's
    /// tensors (this checkpoint's own).
    lamq: Option<Box<crate::lamq::Pack>>,
    /// Symmetric W4A16, with one scale per group of input channels.
    gptq_group: Option<usize>,
}

/// Maximum shard size written by `write_quantized`.
#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
const SHARD: usize = 1 << 30;

/// One tensor of a checkpoint being written.
#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
struct Planned {
    name: String,
    dtype: &'static str,
    shape: Vec<usize>,
    bytes: usize,
    src: Source,
}

#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
enum Source {
    Pad,
    Copy,
    Quantize {
        name: String,
        kind: QKind,
        scales: bool,
    },
    /// ModelOpt's separate codes and block scales, interleaved once on disk.
    Nvfp4,
    Mlx(mlx_save::Part),
}

#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
#[path = "safetensors_mlx_save.rs"]
mod mlx_save;

#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
#[derive(Default)]
struct SaveScratch {
    // A scales tensor always follows its codes, sometimes in the next
    // shard. Keep only those scales, never another copy of the codes.
    scales: Vec<u8>,
    rounded: Vec<u16>,
    mlx: mlx_save::Writer,
    blocks: Vec<u8>,
}

#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
impl SaveScratch {
    fn quantize(&mut self, f: &mut impl std::io::Write, data: &[u8], dtype: &str, width: usize, kind: QKind) -> Result<()> {
        use crate::quant::{QBLOCK, quantize_bf16, quantize_q4};
        // Every block is independent. Split even a giant expert stack
        // into at most 8 MiB of BF16 per pass. Use complete rows when
        // possible to match the regular loader's vectorized paths.
        const VALUES: usize = 4 << 20;
        let cols = if (1..=VALUES).contains(&width) && width.is_multiple_of(QBLOCK) {
            width
        } else {
            QBLOCK
        };
        let size = match dtype {
            "BF16" | "F16" => 2,
            "F32" => 4,
            _ => bail!("unsupported matrix type {dtype} for quantization"),
        };
        let bytes = (VALUES / cols) * cols * size;
        if !data.len().is_multiple_of(size * cols) {
            bail!("invalid {dtype} matrix size for quantization");
        }
        self.scales.clear();
        for b in data.chunks(bytes) {
            // A valid safetensors data offset need not be word aligned.
            let w = if dtype == "BF16" {
                words::<u16>(b)
            } else {
                let n = b.len() / size;
                if self.rounded.len() < n {
                    self.rounded.resize(n, 0);
                }
                floats_to_bf16(b, dtype == "F32", &mut self.rounded[..n]);
                std::borrow::Cow::Borrowed(&self.rounded[..n])
            };
            let rows = w.len() / cols;
            match kind {
                QKind::Q8 => {
                    let m = quantize_bf16(&w, rows, cols);
                    f.write_all(as_bytes(&m.q))?;
                    self.scales.extend_from_slice(as_bytes(&m.scales));
                }
                QKind::Q4 => {
                    let m = quantize_q4(&w, rows, cols);
                    f.write_all(&m.q)?;
                    self.scales.extend_from_slice(as_bytes(&m.scales));
                }
            }
        }
        Ok(())
    }
}

#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
impl Planned {
    fn copy(name: &str, info: &TensorInfo) -> Result<Self> {
        let dtype = match info.dtype.as_str() {
            "BF16" => "BF16",
            "F32" => "F32",
            "F16" => "F16",
            "I8" => "I8",
            "I64" => "I64",
            "I32" => "I32",
            "U8" => "U8",
            "F8_E4M3" => "F8_E4M3",
            other => bail!("tensor {name}: dtype {other} not supported by the writer"),
        };
        Ok(Self {
            name: name.to_owned(),
            dtype,
            shape: info.shape.clone(),
            bytes: info.end - info.start,
            src: Source::Copy,
        })
    }
}

/// Where a row table's bytes live: in module memory, or in a host-kept file at an offset.
#[derive(Clone, Copy)]
#[non_exhaustive]
pub enum TablePart<'a> {
    Mem(&'a [u8]),
    Host(crate::fsx::HostFile, u64),
}

impl TablePart<'_> {
    /// Copies `out.len()` bytes starting at byte `off` of the tensor.
    pub fn read(&self, off: usize, out: &mut [u8]) -> Result<()> {
        match *self {
            TablePart::Mem(b) => {
                out.copy_from_slice(&b[off..off + out.len()]);
                Ok(())
            }
            TablePart::Host(h, start) => crate::fsx::read_host(h, start + off as u64, out),
        }
    }
}

/// The size of the checkpoint at `path` from the file system: a GGUF file with the other parts of
/// a split model, or the weight files of a folder (0 when nothing is found).
pub fn checkpoint_bytes(path: &Path) -> u64 {
    let size = |p: &Path| std::fs::metadata(p).map(|m| m.len()).unwrap_or(0);
    if crate::gguf::is_gguf(path) {
        return crate::gguf::split_files(path).map_or(0, |v| v.iter().map(|p| size(p)).sum());
    }
    // A LookAtMyQuant pack: what stays in memory (cold experts and the n-gram table are read
    // from storage as needed).
    if crate::lamq::is_pack(path) {
        return crate::lamq::resident_bytes(path);
    }
    std::fs::read_dir(path).map_or(0, |rd| {
        rd.flatten()
            .map(|e| e.path())
            .filter(|p| p.extension().is_some_and(|x| x == "safetensors" || x == "bin"))
            .map(|p| size(&p))
            .sum()
    })
}

/// Whether `name` is a shard of a transformers checkpoint (`model-00001-of-00128.safetensors`).
pub(crate) fn is_shard_name(name: &str) -> bool {
    let digits = |s: &str| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit());
    name.strip_prefix("model-")
        .and_then(|r| r.strip_suffix(".safetensors"))
        .and_then(|r| r.split_once("-of-"))
        .is_some_and(|(a, b)| digits(a) && digits(b))
}

/// The index repeats the shard name for each tensor (60,861 names for
/// four shards in NemoChonk Nano). Keep only the distinct names, in order.
pub(crate) fn indexed_shards(dir: &Path, idx: &Path) -> Result<Vec<PathBuf>> {
    use serde::de::{MapAccess, Visitor};
    use std::collections::BTreeSet;

    #[derive(serde::Deserialize)]
    struct Index {
        #[serde(deserialize_with = "names")]
        weight_map: BTreeSet<String>,
    }

    #[derive(serde::Deserialize)]
    struct Name<'a>(#[serde(borrow)] std::borrow::Cow<'a, str>);

    fn names<'de, D: serde::Deserializer<'de>>(d: D) -> std::result::Result<BTreeSet<String>, D::Error> {
        struct Names;
        impl<'de> Visitor<'de> for Names {
            type Value = BTreeSet<String>;
            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("a map of tensor names to shard names")
            }
            fn visit_map<M: MapAccess<'de>>(self, mut m: M) -> std::result::Result<Self::Value, M::Error> {
                let mut out = BTreeSet::new();
                while m.next_key::<Name<'_>>()?.is_some() {
                    let Name(name) = m.next_value()?;
                    if !out.contains(name.as_ref()) {
                        out.insert(name.into_owned());
                    }
                }
                Ok(out)
            }
        }
        d.deserialize_map(Names)
    }

    let bytes = crate::fsx::read(idx)?;
    // Serde also accepts a struct's fields as a sequence.
    if !bytes.trim_ascii_start().starts_with(b"{") {
        bail!("{}: expected an index object", idx.display());
    }
    let index: Index = serde_json::from_slice(&bytes).with_context(|| format!("{}: weight_map", idx.display()))?;
    let mut files = Vec::with_capacity(index.weight_map.len());
    for name in index.weight_map {
        // A shard is a file beside the index, never a path out of the folder.
        if !Path::new(&name)
            .components()
            .all(|c| matches!(c, std::path::Component::Normal(_) | std::path::Component::CurDir))
        {
            bail!("{}: bad shard name {name:?}", idx.display());
        }
        files.push(dir.join(name));
    }
    Ok(files)
}

/// The shards of a checkpoint folder that has no index, in order.
fn unindexed_shards(dir: &Path) -> Vec<PathBuf> {
    let mut v: Vec<PathBuf> = std::fs::read_dir(dir).map_or(Vec::new(), |rd| {
        rd.flatten()
            .map(|e| e.path())
            .filter(|p| p.file_name().and_then(|n| n.to_str()).is_some_and(is_shard_name))
            .collect()
    });
    v.sort();
    v
}

/// A weight matrix stored pre-quantized in the checkpoint, borrowed in place.
#[non_exhaustive]
pub enum Stored {
    Q8(QMatrix),
    Q4(Q4Matrix),
}

impl ModelFiles {
    /// Hash the original file bytes before loaders can discard or repack them. Sampling
    /// keeps opening a streamed model bounded even when a shard is tens of GB.
    pub(crate) fn snapshot_shards(&self) -> Result<Vec<u64>> {
        let mut shards = self.shards.iter().map(SafeTensors::snapshot_hash).collect::<Result<Vec<_>>>()?;
        if let Some(pack) = self.lamq() {
            pack.snapshot_shards(&mut shards)?;
        }
        Ok(shards)
    }

    /// No tensors (models whose weights are not safetensors, e.g. Core ML packages).
    pub fn empty() -> Self {
        Self {
            shards: Vec::new(),
            index: HashMap::new(),
            touched: Mutex::new(BTreeMap::new()),
            defer_quantization: false,
            uses: Mutex::new(HashMap::new()),
            dequantized: Mutex::new(HashMap::new()),
            kept_converted: Mutex::new(std::collections::HashSet::new()),
            copies: Mutex::new(HashMap::new()),
            discarded: Mutex::new(Default::default()),
            interleaved: Mutex::new(Default::default()),
            lamq: None,
            gptq_group: None,
        }
    }

    /// Opens one safetensors file as a checkpoint (single-file checkpoints such as Black Forest
    /// Labs' `flux1-dev.safetensors`).
    pub fn open_file(path: &Path, in_memory: bool) -> Result<Self> {
        let shard = SafeTensors::open(path, in_memory)?;
        let index = shard.names().map(|n| (n.clone(), 0)).collect();
        let mut files = Self {
            shards: vec![shard],
            index,
            ..Self::empty()
        };
        files.detect_gptq(path)?;
        Ok(files)
    }

    /// Opens the checkpoint in directory `dir` (safetensors, sharded or not, or
    /// `pytorch_model.bin`), or a single GGUF file.
    pub fn open(dir: &Path, in_memory: bool) -> Result<Self> {
        // Copied into memory only if that leaves the system its reserve (20% of RAM, at most
        // 2 GB): otherwise mapped, its pages then reclaimable page cache.
        // Mapped as well when the active GPU backend asks for it (it keeps its own copy of the
        // weights in the system's memory: `Backend::prefers_mapped_weights`).
        let in_memory = in_memory && !crate::gpu::active().is_some_and(|b| b.prefers_mapped_weights());
        let in_memory = in_memory && {
            let bytes = checkpoint_bytes(dir);
            let fits = crate::platform::fits_in_memory(bytes);
            if !fits {
                eprintln!(
                    "[{:.1} GB of weights would leave less than {:.1} GB of memory available: mapping them instead of loading them]",
                    bytes as f64 / 1e9,
                    crate::platform::memory_reserve() as f64 / 1e9
                );
            }
            fits
        };
        // A LookAtMyQuant pack: its steering file as the checkpoint's tensors, the packed weights
        // beside them (mapped, as the cold experts and the n-gram table are read in place).
        if crate::lamq::is_pack(dir) {
            let mut files = Self::open_file(&dir.join("steering.safetensors"), false)?;
            files.lamq = Some(Box::new(crate::lamq::Pack::open(dir)?));
            return Ok(files);
        }
        if crate::gguf::is_gguf(dir) {
            // A split model (`-00001-of-00009.gguf`): every part, named as the first describes.
            let parts = crate::gguf::split_files(dir)?;
            let mut shards = vec![SafeTensors::open(&parts[0], in_memory)?];
            let h = crate::gguf::header(&parts[0])?;
            let arch = h.arch().to_string();
            for p in &parts[1..] {
                shards.push(SafeTensors::open_part(p, in_memory, Some(&h))?);
            }
            // DeepSeek V4.1 conversions that name the file of their engram tables instead of
            // counting it among their parts: beside the model, or one folder up.
            if let Some(f) = h.get(&format!("{arch}.engram.file")).and_then(crate::gguf::Value::as_str)
                && !f.contains(['/', '\\'])
                && let Some(d) = parts[0].parent()
                && let Some(p) = [d.join(f), d.join("..").join(f)].into_iter().find(|p| p.is_file())
                && !parts.contains(&p)
            {
                shards.push(SafeTensors::open_part(&p, in_memory, Some(&h))?);
            }
            let mut index = HashMap::new();
            for (i, s) in shards.iter().enumerate() {
                for n in s.names() {
                    index.insert(n.clone(), i);
                }
            }
            if let Some(be) = crate::gpu::active() {
                let mut kinds = shards
                    .iter()
                    .flat_map(|s| s.tensors.values())
                    .filter(|t| t.shape.len() >= 2)
                    .filter_map(|t| t.ggml);
                be.prepare_gguf(&mut kinds);
            }
            return Ok(Self {
                shards,
                index,
                touched: Mutex::new(BTreeMap::new()),
                defer_quantization: false,
                uses: Mutex::new(HashMap::new()),
                dequantized: Mutex::new(HashMap::new()),
                kept_converted: Mutex::new(std::collections::HashSet::new()),
                copies: Mutex::new(HashMap::new()),
                discarded: Mutex::new(Default::default()),
                interleaved: Mutex::new(Default::default()),
                lamq: None,
                gptq_group: None,
            });
        }
        // A `.safetensors` file given directly (a sidecar such as MiniMax-H3-Image's PDD heads).
        let mut single = if dir.extension().is_some_and(|e| e == "safetensors") && dir.is_file() {
            dir.to_path_buf()
        } else {
            dir.join("model.safetensors")
        };
        let mut idx = dir.join("model.safetensors.index.json");
        // A single-file checkpoint (e.g. a ComfyUI `*_fp8_e4m3fn_scaled.safetensors`).
        if dir.extension().is_some_and(|e| e == "safetensors") && !crate::fsx::exists(&single) {
            single = dir.to_path_buf();
        }
        // diffusers component folders (`transformer/`, `unet/`): diffusion_pytorch_model.*.
        if !crate::fsx::exists(&single) && !crate::fsx::exists(&idx) {
            let d = dir.join("diffusion_pytorch_model.safetensors");
            let di = dir.join("diffusion_pytorch_model.safetensors.index.json");
            if crate::fsx::exists(&d) || crate::fsx::exists(&di) {
                (single, idx) = (d, di);
            }
        }
        // Mistral's own layout (`consolidated*.safetensors`, native tensor names), which
        // transformers reads through config.json's `transformers_weights`.
        if !crate::fsx::exists(&single) && !crate::fsx::exists(&idx) {
            let named = crate::fsx::read(&dir.join("config.json"))
                .ok()
                .and_then(|b| serde_json::from_slice::<serde_json::Value>(&b).ok())
                .and_then(|c| c["transformers_weights"].as_str().map(str::to_string))
                .filter(|n| !n.contains('/') && !n.starts_with('.'));
            let ci = dir.join(named.as_deref().unwrap_or("consolidated.safetensors.index.json"));
            if crate::fsx::exists(&ci) && ci.to_string_lossy().ends_with(".index.json") {
                idx = ci;
            } else if crate::fsx::exists(&dir.join("consolidated.safetensors")) {
                single = dir.join("consolidated.safetensors");
            }
        }
        let mut files: Vec<PathBuf> = Vec::new();
        let torch = dir.join("pytorch_model.bin");
        let torch_idx = dir.join("pytorch_model.bin.index.json");
        // Sharded PyTorch checkpoints (`pytorch_model-0000N-of-0000M.bin`) share the index format.
        let idx = if !crate::fsx::exists(&idx) && !crate::fsx::exists(&single) && crate::fsx::exists(&torch_idx) {
            torch_idx
        } else {
            idx
        };
        if crate::fsx::exists(&single) {
            files.push(single);
        } else if !crate::fsx::exists(&idx) && crate::fsx::exists(&torch) {
            files.push(torch);
        } else if crate::fsx::exists(&idx) {
            files = indexed_shards(dir, &idx)?;
        } else {
            // Shards without an index (baidu/ERNIE-5.5-Flash-Base ships none).
            files = unindexed_shards(dir);
            if files.is_empty() {
                bail!("no model.safetensors, index or pytorch_model.bin found in {}", dir.display());
            }
        }
        #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
        let decoded = dfloat::open(dir)?;
        #[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
        let decoded = None;
        let shards = if let Some(shards) = decoded {
            shards
        } else {
            files.iter().map(|p| SafeTensors::open(p, in_memory)).collect::<Result<Vec<_>>>()?
        };
        let native_mistral5 = crate::mistral5::is_native(&shards);
        let mut index = HashMap::with_capacity(shards.iter().map(|s| s.tensors.len()).sum());
        // Native Mistral 5 gets indexed as part of renaming below. Only
        // build an earlier index if the MLX annotation pass will read it.
        if !native_mistral5 || shards.iter().any(|s| s.metadata("format") == Some("mlx")) {
            for (i, s) in shards.iter().enumerate() {
                for n in s.names() {
                    index.insert(n.clone(), i);
                }
            }
        }
        let mut files = Self {
            shards,
            index,
            touched: Mutex::new(BTreeMap::new()),
            defer_quantization: false,
            uses: Mutex::new(HashMap::new()),
            dequantized: Mutex::new(HashMap::new()),
            kept_converted: Mutex::new(std::collections::HashSet::new()),
            copies: Mutex::new(HashMap::new()),
            discarded: Mutex::new(Default::default()),
            interleaved: Mutex::new(Default::default()),
            lamq: None,
            gptq_group: None,
        };
        files.detect_gptq(dir)?;
        if files.has(crate::glimmer::ora::SIGNS) {
            let cfg = serde_json::from_slice(&crate::fsx::read(&dir.join("config.json"))?)?;
            crate::glimmer::ora::validate(&cfg)?;
        }
        if let Some(version) = files.metadata("oxinfer_qwen4_mlx")
            && (version != "1" || !files.is_mlx() || files.metadata("oxinfer_quant") != Some("bf16"))
        {
            bail!("unsupported mapped Qwen4 MLX checkpoint metadata");
        }
        if files.is_mlx() {
            let cfg = crate::fsx::read(&dir.join("config.json"))
                .ok()
                .and_then(|b| serde_json::from_slice::<serde_json::Value>(&b).ok())
                .unwrap_or_default();
            files.annotate_mlx(&cfg)?;
            if cfg["model_type"].as_str().is_some_and(crate::qwen4exp::is_model_type) {
                files.rename(crate::qwen4exp::mlx_name);
            }
        }
        // Mistral 5 in Mistral's own layout: its names, but for the vision tower's and the
        // MXFP4 experts' (see `crate::mistral5::native_name`).
        if native_mistral5 {
            let scaled = crate::mistral5::scaled_names(&files.shards);
            files.rename_with_info(|n, info| crate::mistral5::native_name(n, &info.dtype, &scaled));
            if let Some(s) = files.shards.first_mut() {
                s.metadata.insert("naming".into(), "mistral".into());
            }
        }
        // Mistral's own layout (`consolidated*.safetensors`): read under transformers' names.
        else if crate::mistral4::is_native(&files) {
            files.rename(crate::mistral4::native_name);
            // (Query / key rows of the vision tower stay in its interleaved RoPE order.)
            if let Some(s) = files.shards.first_mut() {
                s.metadata.insert("naming".into(), "mistral".into());
            }
        }
        // ERNIE 5.5's own layout, under the names of DeepSeek V4's.
        if crate::deepseek4::is_ernie(&files) {
            files.rename(crate::deepseek4::ernie_name);
        }
        // DeepSeek V4's own layout: the experts' w1 / w2 / w3 under the names the loaders read.
        if crate::deepseek4::is_native(&files) {
            files.rename(crate::deepseek4::native_name);
        }
        // Inkling-2 from mlx-lm (`model.language_model.*`), under the release's names.
        if crate::inkling::is_mlx_layout(&files) {
            files.rename(crate::inkling::mlx_name);
        }
        Ok(files)
    }

    /// The LookAtMyQuant pack this checkpoint is ([`crate::lamq`]), if it is one.
    pub fn lamq(&self) -> Option<&crate::lamq::Pack> {
        self.lamq.as_deref()
    }

    /// [`Self::lamq`], to set its options before a model loads.
    pub fn lamq_mut(&mut self) -> Option<&mut crate::lamq::Pack> {
        self.lamq.as_deref_mut()
    }

    /// Renames tensors: `f` gives the new name of a tensor (None keeps its name).
    pub(crate) fn rename(&mut self, f: impl Fn(&str) -> Option<String>) {
        self.rename_with_info(|name, _| f(name));
    }

    fn rename_with_info(&mut self, f: impl Fn(&str, &TensorInfo) -> Option<String>) {
        self.index.clear();
        for (i, sh) in self.shards.iter_mut().enumerate() {
            let old = std::mem::take(&mut sh.tensors);
            sh.tensors = old.into_iter().map(|(k, v)| (f(&k, &v).unwrap_or(k), v)).collect();
            for n in sh.tensors.keys() {
                self.index.insert(n.clone(), i);
            }
        }
    }

    /// Whether this is an MLX checkpoint (affine-quantized `{name}.weight` + `.scales` + `.biases`).
    pub fn is_mlx(&self) -> bool {
        self.metadata("format") == Some("mlx")
    }

    /// Marks every quantized matrix with its bit width and group size (from config.json's
    /// `quantization`, which may override them per module) and its logical bf16 shape.
    fn annotate_mlx(&mut self, cfg: &serde_json::Value) -> Result<()> {
        let q = cfg.get("quantization").or_else(|| cfg.get("quantization_config"));
        let get = |v: Option<&serde_json::Value>, k: &str, d: usize| v.and_then(|v| v[k].as_u64()).map_or(d, |x| x as usize);
        let (bits, group) = (get(q, "bits", 4), get(q, "group_size", 64));
        // Per-module overrides are keyed by MLX module path, so compare canonical forms.
        let overrides: HashMap<String, (usize, usize)> = q
            .and_then(|q| q.as_object())
            .map(|o| {
                o.iter()
                    .filter(|(_, v)| v.is_object())
                    .map(|(k, v)| (mlx_canonical(k), (get(Some(v), "bits", bits), get(Some(v), "group_size", group))))
                    .collect()
            })
            .unwrap_or_default();
        // Scales and their matrix may sit in different shards. (Byte scales are those of the
        // microscaled formats, NVFP4 / MXFP8, not affine groups: left to the model's loader.)
        let scales: Vec<(String, usize)> = self
            .shards
            .iter()
            .flat_map(|sh| sh.tensors.iter())
            .filter(|(n, t)| n.ends_with(".scales") && t.dtype != "U8")
            .map(|(n, t)| (n.clone(), *t.shape.last().unwrap_or(&0)))
            .collect();
        for (sn, s_cols) in scales {
            let base = &sn[..sn.len() - ".scales".len()];
            // 3D expert tensors have no `.weight` suffix (see `mlx_canonical`).
            let wn = match self.index.contains_key(&format!("{base}.weight")) {
                true => format!("{base}.weight"),
                false => base.to_string(),
            };
            // A multimodal MLX release can store language_model.model.* in
            // the weights but key its per-module overrides by model.*.
            // A saved Qwen4 table uses its canonical shard name, but
            // the retained MLX config still keys overrides by source path.
            let source = base.replace(".ngram_embedding.shard_", ".ngram_embedding.shards.");
            let (bits, group) = overrides
                .get(base)
                .or_else(|| overrides.get(&source))
                .or_else(|| {
                    let module = source.strip_prefix("model.language_model.")?;
                    overrides.get(&format!("model.{module}"))
                })
                .copied()
                .unwrap_or((bits, group));
            let Some(&i) = self.index.get(&wn) else { continue };
            // The dequantizers slice the scales and biases by the matrix's rows and groups:
            // both must be 16-bit words of the matrix's rows by `s_cols`.
            let part = |n: &str| self.info(n).map(|t| (t.dtype.clone(), t.shape.clone()));
            let (scales, biases) = (part(&sn), part(&format!("{base}.biases")));
            let Some(w) = self.shards[i].tensors.get_mut(&wn) else { continue };
            if w.dtype != "U32" || !(2..=3).contains(&w.shape.len()) {
                continue;
            }
            if !(1..=8).contains(&bits) || group == 0 {
                bail!("{wn}: MLX quantization of {bits} bits in groups of {group} is not supported");
            }
            let last = w.shape.len() - 1;
            let n_in = w.shape[last].checked_mul(32).map(|n| n / bits);
            if n_in.is_none() || s_cols.checked_mul(group) != n_in || (w.shape[last] * 32) % bits != 0 {
                bail!(
                    "{wn}: {} packed columns at {bits} bits do not match {s_cols} groups of {group}",
                    w.shape[last]
                );
            }
            let n_in = n_in.unwrap_or(0);
            let rows = &w.shape[..last];
            let fits = |p: &Option<(String, Vec<usize>)>| {
                p.as_ref().is_none_or(|(d, s)| {
                    matches!(d.as_str(), "BF16" | "F16") && s.len() == w.shape.len() && s[..last] == *rows && s[last] == s_cols
                })
            };
            if !fits(&scales) || !fits(&biases) {
                bail!("{wn}: its MLX scales or biases do not match its {:?} rows of {s_cols} groups", rows);
            }
            w.shape[last] = n_in;
            w.dtype = "BF16".into();
            let half = [scales, biases].map(|p| p.is_some_and(|(d, _)| d == "F16"));
            w.mlx = Some(MlxQuant { bits, group, half });
        }
        Ok(())
    }

    /// Raw bytes of tensor `name`, copied out of a host-kept shard if need be.
    fn bytes_cow(&self, name: &str) -> Result<std::borrow::Cow<'_, [u8]>> {
        let i = *self.index.get(name).with_context(|| format!("missing tensor {name}"))?;
        self.shards[i].bytes_cow(name)
    }

    /// The MLX quantization of tensor `name`, if it is an MLX-quantized matrix.
    pub fn mlx(&self, name: &str) -> Option<MlxQuant> {
        self.info(name).and_then(|i| i.mlx)
    }

    /// Preserve MLX's affine uint8 codes, grouped with the original BF16
    /// parameters for the Metal block readers. Unsupported layouts use
    /// the ordinary BF16 expansion.
    pub(crate) fn mlx8(&self, name: &str, n_out: usize, n_in: usize) -> Result<Option<crate::ggml::GgufMatrix>> {
        let Some(info) = self.info(name) else { return Ok(None) };
        let Some(m) = info.mlx else { return Ok(None) };
        if m.bits != 8 || m.group != 64 || m.half != [false; 2] {
            return Ok(None);
        }
        if info.shape != [n_out, n_in] {
            bail!("tensor {name} has shape {:?}, expected [{n_out}, {n_in}]", info.shape);
        }
        let base = name.strip_suffix(".weight").unwrap_or(name);
        let w = self.bytes_cow(name)?;
        let s = self.bytes_cow(&format!("{base}.scales"))?;
        let b = self.bytes_cow(&format!("{base}.biases"))?;
        let groups = w.len() / 64;
        if !w.len().is_multiple_of(64) || s.len() != groups * 2 || b.len() != s.len() {
            bail!("tensor {name} has inconsistent MLX8 group lengths");
        }
        self.note_use(name, true, false);
        self.touch(name);
        let mut packed = PageVec::<u8>::zeroed(groups.checked_mul(68).context("MLX8 size overflow")?);
        let ptr = packed.as_mut_ptr() as usize;
        const GROUPS: usize = 4096;
        pool::run(groups.div_ceil(GROUPS), &|job| {
            let first = job * GROUPS;
            let n = GROUPS.min(groups - first);
            // SAFETY: each job fills disjoint complete groups in the checked
            // allocation above. All jobs finish before the buffer moves.
            let dst = unsafe { std::slice::from_raw_parts_mut((ptr as *mut u8).add(first * 68), n * 68) };
            for (i, block) in dst.as_chunks_mut::<68>().0.iter_mut().enumerate() {
                let g = first + i;
                block[..2].copy_from_slice(&s[g * 2..g * 2 + 2]);
                block[2..4].copy_from_slice(&b[g * 2..g * 2 + 2]);
                block[4..].copy_from_slice(&w[g * 64..g * 64 + 64]);
            }
        });
        Ok(Some(crate::ggml::GgufMatrix::new(
            crate::ggml::GgmlType::MLX8,
            packed.into(),
            n_out,
            n_in,
        )?))
    }

    /// An MLX 4-bit matrix `name` (`[n_out, n_in]`) repacked as Q4 with offsets; None when `name`
    /// is not stored that way.
    pub fn mlx_q4(&self, name: &str, n_out: usize, n_in: usize) -> Result<Option<Q4Matrix>> {
        let Some(info) = self.info(name) else { return Ok(None) };
        let Some(m) = info.mlx else { return Ok(None) };
        if m.bits != 4 || !m.group.is_multiple_of(crate::quant::QBLOCK) {
            return Ok(None);
        }
        if info.shape != [n_out, n_in] {
            bail!("tensor {name} has shape {:?}, expected [{n_out}, {n_in}]", info.shape);
        }
        self.touch(name);
        let base = name.strip_suffix(".weight").unwrap_or(name);
        let (w, s, b) = (
            self.bytes_cow(name)?,
            self.bytes_cow(&format!("{base}.scales"))?,
            self.bytes_cow(&format!("{base}.biases"))?,
        );
        Ok(Some(crate::quant::from_mlx_q4_parts(
            &[(&words::<u32>(&w), &words::<u16>(&s), &words::<u16>(&b), m.half)],
            n_out,
            n_in,
            m.group,
        )))
    }

    /// MLX's 5-bit expert banks can keep the codes in Q5_1. Expand each
    /// affine pair over its 32-value blocks, without a BF16 copy or a
    /// second (lossy) quantization to four bits.
    pub(crate) fn mlx_q5_experts(
        &self,
        name: &str,
        n_exp: usize,
        n_out: usize,
        n_in: usize,
    ) -> Result<Option<Vec<crate::ggml::GgufMatrix>>> {
        let Some(q) = self.mlx(name) else { return Ok(None) };
        if q.bits != 5 || !q.group.is_multiple_of(32) {
            return Ok(None);
        }
        let info = self.info(name).unwrap();
        if info.shape != [n_exp, n_out, n_in] {
            bail!("tensor {name} has shape {:?}, expected [{n_exp}, {n_out}, {n_in}]", info.shape);
        }
        let base = name.strip_suffix(".weight").unwrap_or(name);
        let scale = format!("{base}.scales");
        let bias = format!("{base}.biases");
        self.touch(name);
        let (w, s, b) = (self.bytes_cow(name)?, self.bytes_cow(&scale)?, self.bytes_cow(&bias)?);
        let (s, b) = (words::<u16>(&s), words::<u16>(&b));
        let blocks = n_out * n_in / 32;
        let groups = blocks / (q.group / 32);
        let mut bank = Vec::with_capacity(n_exp);
        bank.resize_with(n_exp, std::sync::OnceLock::new);
        pool::run(n_exp, &|e| {
            let mut data = PageVec::<u8>::zeroed(blocks * 24);
            mlx_q5_blocks(
                &w[e * blocks * 20..(e + 1) * blocks * 20],
                &s[e * groups..(e + 1) * groups],
                &b[e * groups..(e + 1) * groups],
                q.half,
                q.group / 32,
                &mut data,
            );
            let _ = bank[e].set(data);
        });
        let matrices = bank
            .into_iter()
            .map(|data| crate::ggml::GgufMatrix::new(crate::ggml::GgmlType::Q5_1, data.into_inner().unwrap().into(), n_out, n_in))
            .collect::<Result<Vec<_>>>()?;
        Ok(Some(matrices))
    }

    /// The experts of an MLX 4-bit `[n_exp, n_out, n_in]` tensor (MoE `switch_glu` projections),
    /// each repacked as Q4 with offsets; None when `name` is not stored that way.
    pub fn mlx_q4_experts(&self, name: &str, n_exp: usize, n_out: usize, n_in: usize) -> Result<Option<Vec<Q4Matrix>>> {
        let Some(info) = self.info(name) else { return Ok(None) };
        let Some(m) = info.mlx else { return Ok(None) };
        if m.bits != 4 || !m.group.is_multiple_of(crate::quant::QBLOCK) {
            return Ok(None);
        }
        if info.shape != [n_exp, n_out, n_in] {
            bail!("tensor {name} has shape {:?}, expected [{n_exp}, {n_out}, {n_in}]", info.shape);
        }
        self.touch(name);
        let base = name.strip_suffix(".weight").unwrap_or(name);
        let (w, s, b) = (
            self.bytes_cow(name)?,
            self.bytes_cow(&format!("{base}.scales"))?,
            self.bytes_cow(&format!("{base}.biases"))?,
        );
        let (w, s, b) = (words::<u32>(&w), words::<u16>(&s), words::<u16>(&b));
        let (wn, gn) = (n_out * n_in / 8, n_out * n_in / m.group);
        if w.len() != n_exp * wn || s.len() != n_exp * gn || b.len() != n_exp * gn {
            bail!("tensor {name}: MLX parts do not match {n_exp} experts of [{n_out}, {n_in}]");
        }
        Ok(Some(
            (0..n_exp)
                .map(|e| {
                    crate::quant::from_mlx_q4_parts(
                        &[(&w[e * wn..(e + 1) * wn], &s[e * gn..(e + 1) * gn], &b[e * gn..(e + 1) * gn], m.half)],
                        n_out,
                        n_in,
                        m.group,
                    )
                })
                .collect(),
        ))
    }

    /// MLX 4-bit gate and up expert tensors (`[n_exp, n_out, n_in]` each) fused per expert into
    /// one `[2 * n_out, n_in]` Q4 matrix, gate rows then up rows (the layout of transformers'
    /// `gate_up_proj`, which the accelerator's expert path takes); None unless both are stored so.
    pub fn mlx_q4_experts_fused(&self, gate: &str, up: &str, n_exp: usize, n_out: usize, n_in: usize) -> Result<Option<Vec<Q4Matrix>>> {
        let (Some(mg), Some(mu)) = (self.mlx(gate), self.mlx(up)) else {
            return Ok(None);
        };
        if mg.bits != 4 || mu.bits != 4 || mg.group != mu.group || !mg.group.is_multiple_of(crate::quant::QBLOCK) {
            return Ok(None);
        }
        for n in [gate, up] {
            let shape = &self.info(n).unwrap().shape;
            if shape[..] != [n_exp, n_out, n_in] {
                bail!("tensor {n} has shape {shape:?}, expected [{n_exp}, {n_out}, {n_in}]");
            }
            self.touch(n);
        }
        let parts = |n: &str| -> Result<_> {
            let base = n.strip_suffix(".weight").unwrap_or(n);
            Ok((
                self.bytes_cow(n)?,
                self.bytes_cow(&format!("{base}.scales"))?,
                self.bytes_cow(&format!("{base}.biases"))?,
            ))
        };
        let ((gw, gs, gb), (uw, us, ub)) = (parts(gate)?, parts(up)?);
        let (gw, gs, gb) = (words::<u32>(&gw), words::<u16>(&gs), words::<u16>(&gb));
        let (uw, us, ub) = (words::<u32>(&uw), words::<u16>(&us), words::<u16>(&ub));
        let (wn, gn) = (n_out * n_in / 8, n_out * n_in / mg.group);
        if gw.len() != n_exp * wn || uw.len() != n_exp * wn || [gs.len(), gb.len(), us.len(), ub.len()].iter().any(|&n| n != n_exp * gn) {
            bail!("tensors {gate} / {up}: MLX parts do not match {n_exp} experts of [{n_out}, {n_in}]");
        }
        Ok(Some(
            (0..n_exp)
                .map(|e| {
                    let (w, s) = (e * wn..(e + 1) * wn, e * gn..(e + 1) * gn);
                    crate::quant::from_mlx_q4_parts(
                        &[
                            (&gw[w.clone()], &gs[s.clone()], &gb[s.clone()], mg.half),
                            (&uw[w], &us[s.clone()], &ub[s], mu.half),
                        ],
                        n_out,
                        n_in,
                        mg.group,
                    )
                })
                .collect(),
        ))
    }

    /// Reads row-table parts of MLX matrix `name`: (packed values, scales, biases) as byte sources.
    pub fn mlx_parts(&self, name: &str) -> Option<[TablePart<'_>; 3]> {
        self.mlx(name)?;
        let base = name.strip_suffix(".weight").unwrap_or(name);
        let part = |n: &str| -> Option<TablePart<'_>> {
            let i = *self.index.get(n)?;
            let sh = &self.shards[i];
            let t = sh.tensors.get(n)?;
            Some(match &sh.mmap {
                Storage::Host(h) => TablePart::Host(*h, t.start as u64),
                m => TablePart::Mem(&m[t.start..t.end]),
            })
        };
        Some([part(name)?, part(&format!("{base}.scales"))?, part(&format!("{base}.biases"))?])
    }

    /// An MLX-quantized matrix dequantized to bf16 (kept for the lifetime of `self`).
    fn mlx_bf16(&self, name: &str, m: MlxQuant, rows: usize, cols: usize) -> Result<&[u16]> {
        let mut cache = self.dequantized.lock().unwrap();
        if !cache.contains_key(name) {
            let base = name.strip_suffix(".weight").unwrap_or(name);
            let (w, s, b) = (
                self.bytes_cow(name)?,
                self.bytes_cow(&format!("{base}.scales"))?,
                self.bytes_cow(&format!("{base}.biases"))?,
            );
            let (s, b) = (words::<u16>(&s), words::<u16>(&b));
            let mut out = PageVec::<u16>::zeroed(rows * cols);
            if m.byte_groups() {
                mlx_dense_bf16(&w, &s, &b, m, &mut out);
            } else {
                let w = words::<u32>(&w);
                let (wpr, gpr) = (cols * m.bits / 32, cols / m.group);
                let mut row = vec![0f32; cols];
                for r in 0..rows {
                    crate::quant::mlx_dequant_row_typed(
                        &w[r * wpr..(r + 1) * wpr],
                        &s[r * gpr..(r + 1) * gpr],
                        &b[r * gpr..(r + 1) * gpr],
                        m.bits,
                        m.group,
                        m.half,
                        &mut row,
                    );
                    for (o, &v) in out[r * cols..(r + 1) * cols].iter_mut().zip(&row) {
                        *o = half::bf16::from_f32(v).to_bits();
                    }
                }
            }
            cache.insert(name.to_string(), out);
        }
        let v = &cache[name];
        // SAFETY: entries are never removed or replaced, and the PageVec's heap block does not
        // move when the map rehashes, so the slice lives as long as `self`.
        Ok(unsafe { std::slice::from_raw_parts(v.as_ptr(), v.len()) })
    }

    /// The bf16 copy kept under `name` of a tensor stored in a form no loader reads in place
    /// (an EXL3 linear's weight), made by `make` the first time. Not made under the lock:
    /// loaders of other tensors go on meanwhile.
    pub(crate) fn converted(&self, name: &str, make: impl FnOnce() -> Result<PageVec<u16>>) -> Result<&[u16]> {
        if !self.dequantized.lock().unwrap().contains_key(name) {
            let v = make()?;
            self.dequantized.lock().unwrap().entry(name.to_string()).or_insert(v);
        } else {
            // (Handed out before: as a float tensor's copy in `bf16`.)
            self.kept_converted.lock().unwrap().insert(name.to_string());
        }
        let cache = self.dequantized.lock().unwrap();
        let v = &cache[name];
        // SAFETY: as in `mlx_bf16` (an entry leaves through `forget_converted` alone).
        Ok(unsafe { std::slice::from_raw_parts(v.as_ptr(), v.len()) })
    }

    pub fn has(&self, name: &str) -> bool {
        self.index.contains_key(name)
    }

    /// Every tensor name, in no particular order.
    pub fn names(&self) -> impl Iterator<Item = &String> {
        self.index.keys()
    }

    pub fn info(&self, name: &str) -> Option<&TensorInfo> {
        self.index.get(name).and_then(|&i| self.shards[i].info(name))
    }

    pub fn bf16(&self, name: &str) -> Result<&[u16]> {
        let i = *self.index.get(name).with_context(|| format!("missing tensor {name}"))?;
        self.touch(name);
        let info = self.shards[i].info(name).unwrap();
        if let Some(m) = info.mlx {
            let cols = *info.shape.last().unwrap_or(&0);
            let rows = info.shape[..info.shape.len().saturating_sub(1)].iter().product();
            return self.mlx_bf16(name, m, rows, cols);
        }
        let sh = &self.shards[i];
        let host = matches!(sh.mmap, Storage::Host(_));
        if info.dtype == "GGML" {
            // A GGUF block format (a Q8_0 llama.cpp mmproj file's tower read by a bf16 loader):
            // dequantized once into a bf16 copy.
            let mut cache = self.dequantized.lock().unwrap();
            if !cache.contains_key(name) {
                drop(cache);
                let f = self.f32(name)?;
                let mut v = PageVec::<u16>::zeroed(f.len());
                for (o, &x) in v.iter_mut().zip(&f) {
                    *o = half::bf16::from_f32(x).to_bits();
                }
                cache = self.dequantized.lock().unwrap();
                cache.entry(name.to_string()).or_insert(v);
            }
            let v = &cache[name];
            // SAFETY: as in `mlx_bf16`.
            return Ok(unsafe { std::slice::from_raw_parts(v.as_ptr(), v.len()) });
        }
        if info.dtype == "F32" || info.dtype == "F16" {
            // fp32 / fp16 checkpoints (PyTorch files, sentence-transformers heads): a bf16 copy.
            let mut cache = self.dequantized.lock().unwrap();
            if !cache.contains_key(name) {
                // Read in place (a temporary copy from a host-kept shard): only the converted
                // tensor is kept, not a second copy of the float32 bytes.
                let b = sh.bytes_cow(name)?;
                let f32_values = info.dtype == "F32";
                let mut v = PageVec::<u16>::zeroed(b.len() / if f32_values { 4 } else { 2 });
                floats_to_bf16(&b, f32_values, &mut v);
                cache.insert(name.to_string(), v);
            } else {
                // Handed out before and not given back since: whoever has that slice may
                // still read it, so this copy is not one for `forget_converted` to free.
                self.kept_converted.lock().unwrap().insert(name.to_string());
            }
            let v = &cache[name];
            // SAFETY: as in `mlx_bf16`.
            return Ok(unsafe { std::slice::from_raw_parts(v.as_ptr(), v.len()) });
        }
        if info.dtype == "BF16" && (host || !(sh.mmap.as_ptr() as usize + info.start).is_multiple_of(2)) {
            // In a host-kept shard, or unaligned in a mapped file (MLX headers have any length):
            // read an aligned copy.
            let b = self.copy(name)?;
            return Ok(unsafe { std::slice::from_raw_parts(b.as_ptr() as *const u16, b.len() / 2) });
        }
        sh.bf16(name)
    }

    /// Frees the bf16 copy [`Self::bf16`] made of float32 / float16 tensor `name`, once the
    /// caller has quantized it and holds no slice of it. Nothing when another loader said it
    /// keeps a slice ([`Self::keep_converted`]).
    ///
    /// # Safety
    /// No slice returned by [`Self::bf16`] for `name` may be used afterwards, other than by
    /// a holder that called [`Self::keep_converted`] before.
    pub unsafe fn forget_converted(&self, name: &str) {
        if self.kept_converted.lock().unwrap().contains(name) {
            return;
        }
        self.dequantized.lock().unwrap().remove(name);
    }

    /// Says that a slice [`Self::bf16`] returned for `name` is kept for as long as `self`
    /// lives: [`Self::forget_converted`] then leaves the copy of a float32 / float16 tensor
    /// alone ([`Self::bf16`] says so itself when it hands out a copy a second time). A tied embedding table is read by rows from the bf16 copy while the LM head of
    /// the same tensor is quantized from it: freeing the copy after the head (until December
    /// 2026) left the table reading freed memory, so a float32 Gemma checkpoint in `q8` or
    /// `q4` embedded its tokens with whatever the allocator had put there since.
    pub fn keep_converted(&self, name: &str) {
        self.kept_converted.lock().unwrap().insert(name.to_string());
    }

    /// A bf16 convolution weight in torch layout `shape` (`[out, in, spatial...]`). MLX stores
    /// convolutions channels-last (`[out, spatial..., in]`); those are permuted into a copy.
    pub fn bf16_conv(&self, name: &str, shape: &[usize]) -> Result<&[u16]> {
        let info = self.info(name).with_context(|| format!("missing tensor {name}"))?;
        if info.shape == shape {
            return self.bf16(name);
        }
        let mut cl = vec![shape[0]];
        cl.extend_from_slice(&shape[2..]);
        cl.push(shape[1]);
        if !self.is_mlx() || info.shape != cl {
            bail!("tensor {name} has shape {:?}, expected {shape:?}", info.shape);
        }
        let src = self.bf16(name)?;
        let key = format!("{name} (torch layout)");
        let mut cache = self.dequantized.lock().unwrap();
        if !cache.contains_key(&key) {
            let (o, i, sp) = (shape[0], shape[1], shape[2..].iter().product::<usize>());
            let mut v = PageVec::<u16>::zeroed(src.len());
            for a in 0..o {
                for b in 0..i {
                    for c in 0..sp {
                        v[(a * i + b) * sp + c] = src[(a * sp + c) * i + b];
                    }
                }
            }
            cache.insert(key.clone(), v);
        }
        let v = &cache[&key];
        // SAFETY: as in `mlx_bf16`.
        Ok(unsafe { std::slice::from_raw_parts(v.as_ptr(), v.len()) })
    }

    pub fn bytes(&self, name: &str) -> Result<&[u8]> {
        self.touch(name);
        let i = *self.index.get(name).with_context(|| format!("missing tensor {name}"))?;
        if matches!(self.shards[i].mmap, Storage::Host(_)) {
            return self.copy(name);
        }
        self.raw(name)
    }

    /// The extra tensor-wide factor on a Muse Glimmer NVFP4 GGUF matrix.
    /// One E4M3 byte per group of 16 codes is already in the blocks.
    pub(crate) fn gguf_nvfp4_scale(&self, name: &str) -> Result<Option<f32>> {
        if self.metadata("general.architecture") != Some("muse-glimmer") {
            return Ok(None);
        }
        let key = format!("{name}.gguf_scale");
        let info = self.info(&key).with_context(|| format!("missing NVFP4 scale {key}"))?;
        if info.dtype != "F32" || info.shape != [1] {
            bail!("{key}: expected one F32 NVFP4 scale");
        }
        let scale = f32::from_le_bytes(self.bytes(&key)?.try_into().context("NVFP4 scale length")?);
        if !(scale.is_finite() && scale >= f32::MIN_POSITIVE) {
            bail!("{key}: invalid NVFP4 scale {scale}");
        }
        Ok(Some(scale))
    }

    /// Tensor `name` as f32, whatever its float dtype (small vectors: norms, biases).
    pub fn f32(&self, name: &str) -> Result<Vec<f32>> {
        let info = self.info(name).with_context(|| format!("missing tensor {name}"))?;
        if info.mlx.is_some() {
            return Ok(self.bf16(name)?.iter().map(|&v| crate::kernels::bf16_to_f32(v)).collect());
        }
        // GGUF block formats (a converter may quantize a small matrix too) dequantized.
        if let Some(g) = self.ggml(name) {
            let (kind, bytes) = g?;
            if !matches!(
                kind,
                crate::ggml::GgmlType::F32 | crate::ggml::GgmlType::F16 | crate::ggml::GgmlType::BF16
            ) {
                let mut out = vec![0f32; info.shape.iter().product()];
                crate::ggml::dequantize_row(kind, bytes, &mut out);
                if kind == crate::ggml::GgmlType::NVFP4
                    && let Some(scale) = self.gguf_nvfp4_scale(name)?
                {
                    for x in &mut out {
                        *x *= scale;
                    }
                }
                return Ok(out);
            }
        }
        let b = self.bytes(name)?;
        Ok(match info.dtype.as_str() {
            "F32" => b.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect(),
            "BF16" => b
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| crate::kernels::bf16_to_f32(u16::from_le_bytes(*c)))
                .collect(),
            "F16" => b.as_chunks::<2>().0.iter().map(|c| half::f16::from_le_bytes(*c).to_f32()).collect(),
            d => bail!("tensor {name} has dtype {d}, expected a float type"),
        })
    }

    /// An 8-byte-aligned copy of tensor `name`'s bytes, kept for the lifetime of `self`.
    fn copy(&self, name: &str) -> Result<&[u8]> {
        let mut cache = self.copies.lock().unwrap();
        if !cache.contains_key(name) {
            let b = self.bytes_cow(name)?;
            let mut v = PageVec::<u64>::zeroed(b.len().div_ceil(8));
            unsafe { std::ptr::copy_nonoverlapping(b.as_ptr(), v.as_mut_ptr() as *mut u8, b.len()) };
            cache.insert(name.to_string(), (v, b.len()));
        }
        let (v, n) = &cache[name];
        // SAFETY: entries are never removed or replaced, and the PageVec's heap block does not
        // move when the map rehashes, so the slice lives as long as `self`.
        Ok(unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, *n) })
    }

    fn raw(&self, name: &str) -> Result<&[u8]> {
        let i = *self.index.get(name).with_context(|| format!("missing tensor {name}"))?;
        if self.discarded.lock().unwrap().contains(name) {
            bail!("tensor {name} was discarded after its conversion at load");
        }
        if self.interleaved.lock().unwrap().contains(name) {
            bail!("tensor {name} was interleaved for the CPU kernels at load (read it as a matrix)");
        }
        self.shards[i].bytes(name)
    }

    /// GGUF tensor `name` as a `[n_out, n_in]` CPU matrix. Returns its kind,
    /// bytes and whether its rows are interleaved. None for other tensors.
    ///
    /// Eligible matrices in heap shards interleave in place on the first
    /// request ([`crate::ggml::repack_wanted`], [`crate::ggml::can_interleave`]).
    /// Automatic mode skips Q5_K expert banks. Later readers share the same
    /// bytes. Mapped and streamed shards keep the file's layout.
    pub fn ggml_cpu(&self, name: &str, n_out: usize, n_in: usize) -> Option<Result<(crate::ggml::GgmlType, &[u8], bool)>> {
        let info = self.info(name)?;
        let t = info.ggml?;
        Some((|| {
            let kind = crate::ggml::GgmlType::from_id(t).with_context(|| format!("tensor {name}: ggml type {t} is not supported"))?;
            let i = *self.index.get(name).with_context(|| format!("missing tensor {name}"))?;
            if self.interleaved.lock().unwrap().contains(name) {
                self.touch(name);
                return Ok((kind, self.shards[i].bytes(name)?, true));
            }
            // A tensor already read in the file's layout stays so (its readers keep that view).
            let fresh = !self.touched.lock().unwrap().contains_key(name);
            let bytes = self.bytes(name)?;
            let heap = matches!(self.shards[i].mmap, Storage::Heap(..));
            if !(heap
                && fresh
                && crate::ggml::can_interleave(kind, n_out, n_in)
                && bytes.len() == n_out * kind.row_bytes(n_in)
                && crate::ggml::repack::wanted_for(kind, info.shape.len()))
            {
                return Ok((kind, bytes, false));
            }
            let mut done = self.interleaved.lock().unwrap();
            if done.contains(name) {
                // (Interleaved by another thread meanwhile.)
                return Ok((kind, bytes, true));
            }
            // SAFETY: the shard's heap copy is owned by `self` and nothing has read this tensor's
            // bytes before (`fresh`; every reader of an interleaved tensor comes through here,
            // under the lock, and `raw` refuses the others), so no reference to them is live.
            let m = unsafe { std::slice::from_raw_parts_mut(bytes.as_ptr() as *mut u8, bytes.len()) };
            crate::ggml::repack::interleave_in_place(kind, m, n_in);
            done.insert(name.to_string());
            Ok((kind, &*m, true))
        })())
    }

    /// How many tensors [`ModelFiles::ggml_cpu`] interleaved, and their bytes.
    pub fn interleaved(&self) -> (usize, u64) {
        let done = self.interleaved.lock().unwrap();
        let bytes = done.iter().filter_map(|n| self.info(n)).map(|t| (t.end - t.start) as u64).sum();
        (done.len(), bytes)
    }

    /// Gives the memory of tensor `name` back to the system, when its shard was read into memory
    /// and the loader made its own copy of it (a layout the kernels read, such as the NVFP4
    /// experts repacked into ggml blocks): without this the file's bytes would stay beside the
    /// copy for the model's life. Only whole pages inside the tensor are given back; memory-mapped
    /// shards are left alone (their pages are clean and the system reclaims them). Reading the
    /// tensor afterwards is an error.
    pub fn discard(&self, name: &str) {
        let Some(&i) = self.index.get(name) else { return };
        let sh = &self.shards[i];
        let (Storage::Heap(..), Some(t)) = (&sh.mmap, sh.tensors.get(name)) else {
            return;
        };
        self.discarded.lock().unwrap().insert(name.to_string());
        let base = sh.mmap.as_ptr() as usize;
        let (lo, hi) = (
            (base + t.start).next_multiple_of(crate::quant::PAGE),
            (base + t.end) / crate::quant::PAGE * crate::quant::PAGE,
        );
        if hi > lo {
            release_pages(lo, hi - lo);
        }
    }

    fn touch(&self, name: &str) {
        self.touched.lock().unwrap().entry(name.to_string()).or_insert(None);
    }

    /// The tensors no loader has read so far (sorted): what a loader left out of a checkpoint.
    pub fn unread(&self) -> Vec<String> {
        let touched = self.touched.lock().unwrap();
        let mut v: Vec<String> = self.names().filter(|n| !touched.contains_key(*n)).cloned().collect();
        v.sort();
        v
    }

    /// Records whether `name` was used as a matmul weight or as a lookup table (`write_quantized`
    /// puts lookup-only tensors in their own shard).
    pub fn note_use(&self, name: &str, lin: bool, table: bool) {
        let mut u = self.uses.lock().unwrap();
        let e = u.entry(name.to_string()).or_insert((false, false));
        e.0 |= lin;
        e.1 |= table;
    }

    /// Records that the loader quantized tensor `name` to `kind` (see `write_quantized`).
    pub fn mark_quant(&self, name: &str, kind: QKind) {
        self.touched.lock().unwrap().insert(name.to_string(), Some(kind));
    }

    /// For a tensor in a host-kept shard: the file and the tensor's absolute byte offset.
    pub fn host_tensor(&self, name: &str) -> Option<(crate::fsx::HostFile, u64)> {
        let i = *self.index.get(name)?;
        let sh = &self.shards[i];
        match &sh.mmap {
            Storage::Host(h) => sh.tensors.get(name).map(|t| (*h, t.start as u64)),
            _ => None,
        }
    }

    /// Lets the host drop every host-kept shard the model no longer reads: all but those holding
    /// lookup tables (with their MLX scales and biases), which are read row by row while running.
    /// Call once the model is built.
    pub fn release_unused_host_files(&self) {
        let uses = self.uses.lock().unwrap();
        let mut keep = std::collections::HashSet::new();
        for (name, &(_, table)) in uses.iter() {
            if !table {
                continue;
            }
            let base = name.strip_suffix(".weight").unwrap_or(name);
            for n in [name.clone(), format!("{base}.scales"), format!("{base}.biases")]
                .into_iter()
                .chain([".q8", ".q8s", ".q4", ".q4s"].iter().map(|s| format!("{name}{s}")))
            {
                if let Some(&i) = self.index.get(&n) {
                    keep.insert(i);
                }
            }
        }
        for (i, sh) in self.shards.iter().enumerate() {
            if let Storage::Host(h) = &sh.mmap
                && !keep.contains(&i)
            {
                crate::fsx::release_host(*h);
            }
        }
    }

    /// A header metadata value (from the first shard that has it).
    /// A ggml-quantized tensor (GGUF): its type and raw blocks.
    pub fn ggml(&self, name: &str) -> Option<Result<(crate::ggml::GgmlType, &[u8])>> {
        let t = self.info(name)?.ggml?;
        Some((|| {
            let kind = crate::ggml::GgmlType::from_id(t).with_context(|| format!("tensor {name}: ggml type {t} is not supported"))?;
            Ok((kind, self.bytes(name)?))
        })())
    }

    /// Scalar metadata from every shard, including repeated declarations.
    pub(crate) fn metadata_with_prefix<'a>(&'a self, prefix: &'a str) -> impl Iterator<Item = (&'a str, &'a str)> {
        self.shards
            .iter()
            .flat_map(|s| s.metadata.iter())
            .filter(move |(key, _)| key.starts_with(prefix))
            .map(|(key, value)| (key.as_str(), value.as_str()))
    }

    pub fn metadata(&self, key: &str) -> Option<&str> {
        self.shards.iter().find_map(|s| s.metadata.get(key).map(|v| v.as_str()))
    }

    /// The input transform of matmul weight `name` when the checkpoint stores it Hadamard-folded
    /// (see [`crate::hadamard`]), or with `table` the transform that reads rows of lookup table
    /// `name` back. Taking it is recorded: see [`ModelFiles::unclaimed_folds`].
    pub fn fold(&self, name: &str, table: bool) -> Option<std::sync::Arc<crate::hadamard::Fold>> {
        let fs = self.shards.iter().find_map(|s| s.folds.as_ref())?;
        let f = if table { &fs.tables } else { &fs.weights }.get(name)?.clone();
        let mut c = fs.claimed.lock().unwrap();
        if !c.iter().any(|(n, t)| n == name && *t == table) {
            c.push((name.to_string(), table));
        }
        Some(f)
    }

    /// The folded tensors no loader asked the transform of: a model that reads them anyway
    /// computes noise, so loaders of architectures that can be folded check this is empty.
    pub fn unclaimed_folds(&self) -> Vec<String> {
        let Some(fs) = self.shards.iter().find_map(|s| s.folds.as_ref()) else {
            return Vec::new();
        };
        let c = fs.claimed.lock().unwrap();
        let missing = |m: &HashMap<String, std::sync::Arc<crate::hadamard::Fold>>, table: bool| -> Vec<String> {
            m.keys()
                .filter(|n| !c.iter().any(|(x, t)| x == *n && *t == table))
                .cloned()
                .collect()
        };
        let mut v = missing(&fs.weights, false);
        v.extend(missing(&fs.tables, true));
        v.sort();
        v
    }

    /// The pre-quantized form of matrix `name` (`[n_out, n_in]`, or a table of `n_out` rows), if
    /// the checkpoint has one: tensors `{name}.q8` + `{name}.q8s` or `{name}.q4` + `{name}.q4s`.
    ///
    /// # Safety
    /// The returned matrix borrows this checkpoint's memory without a lifetime; the caller must
    /// keep `self` alive (and not move its storage) for as long as the matrix is used. The model
    /// loaders guarantee this by holding a `&'a ModelFiles` for the model's lifetime.
    pub unsafe fn quantized(&self, name: &str, n_out: usize, n_in: usize) -> Result<Option<Stored>> {
        let check = |t: &str, dtype: &str, shape: &[usize]| -> Result<&[u8]> {
            let info = self.info(t).with_context(|| format!("missing tensor {t}"))?;
            if info.dtype != dtype || info.shape != shape {
                bail!("tensor {t} is {} {:?}, expected {dtype} {shape:?}", info.dtype, info.shape);
            }
            let b = self.raw(t)?;
            let align = match dtype {
                "F32" => 4,
                "F16" | "BF16" => 2,
                _ => 1,
            };
            if !(b.as_ptr() as usize).is_multiple_of(align) {
                bail!("tensor {t} is not {align}-byte aligned");
            }
            Ok(b)
        };
        if !n_in.is_multiple_of(crate::quant::QBLOCK) {
            return Ok(None);
        }
        let bpr = n_in / crate::quant::QBLOCK;
        let q8 = format!("{name}.q8");
        let q4 = format!("{name}.q4");
        if self.has(&q8) {
            let q = check(&q8, "I8", &[n_out, n_in])?;
            let sc = check(&format!("{name}.q8s"), "F32", &[n_out, bpr])?;
            self.touched.lock().unwrap().insert(name.to_string(), Some(QKind::Q8));
            let q = unsafe { std::slice::from_raw_parts(q.as_ptr() as *const i8, q.len()) };
            let sc = unsafe { std::slice::from_raw_parts(sc.as_ptr() as *const f32, sc.len() / 4) };
            return Ok(Some(Stored::Q8(QMatrix {
                q: unsafe { QBuf::borrowed(q) },
                scales: unsafe { QBuf::borrowed(sc) },
                n_out,
                n_in,
            })));
        }
        if self.has(&q4) {
            let q = check(&q4, "U8", &[n_out, n_in / 2])?;
            let sc = check(&format!("{name}.q4s"), "F16", &[n_out, bpr])?;
            self.touched.lock().unwrap().insert(name.to_string(), Some(QKind::Q4));
            let sc = unsafe { std::slice::from_raw_parts(sc.as_ptr() as *const u16, sc.len() / 2) };
            let offsets = if self.metadata("oxinfer_qwen4_mlx") == Some("1") {
                let on = format!("{name}.q4o");
                let [rows, groups] = self.info(&on).with_context(|| format!("missing {on}"))?.shape[..] else {
                    bail!("{on}: expected affine offsets");
                };
                if rows != n_out
                    || groups == 0
                    || n_in == 0
                    || !n_in.is_multiple_of(groups)
                    || !(n_in / groups).is_multiple_of(crate::quant::QBLOCK)
                {
                    bail!("{on}: invalid affine group count");
                }
                let b = check(&on, "BF16", &[rows, groups])?;
                // SAFETY: checked BF16 shape and alignment, with the same
                // checkpoint lifetime as the packed data and scales above.
                let data = unsafe { std::slice::from_raw_parts(b.as_ptr().cast::<u16>(), b.len() / 2) };
                Some(crate::quant::Offsets {
                    group: n_in / groups,
                    v: unsafe { QBuf::borrowed(data) },
                })
            } else {
                None
            };
            return Ok(Some(Stored::Q4(Q4Matrix {
                q: unsafe { QBuf::borrowed(q) },
                scales: unsafe { QBuf::borrowed(sc) },
                n_out,
                n_in,
                offsets,
            })));
        }
        Ok(None)
    }

    /// Validates the requested model layout and records its tensors for
    /// `write_quantized`. Inside `load`, native float matrices
    /// marked for Q4/Q8 conversion remain borrowed. Do not run inference
    /// inside this closure. The temporary model cannot escape it.
    ///
    /// The writer performs the actual conversion once, a stripe at a time.
    pub fn plan_quantized(mut self, load: impl FnOnce(&Self) -> Result<()>) -> Result<Self> {
        let _cpu = crate::gpu::cpu_scope(true);
        self.defer_quantization = true;
        load(&self)?;
        self.defer_quantization = false;
        Ok(self)
    }

    /// Once a tensor is written, let the OS reclaim its input pages.
    /// Only do this inside a one-shot conversion with no live inference
    /// model. The in-memory loader and the public writer also serve
    /// callers who keep running inference after saving.
    #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
    fn finish_input(&self, name: &str) {
        #[cfg(unix)]
        if self.defer_quantization
            && let Some(&i) = self.index.get(name)
            && let Storage::Mmap(m, _) = &self.shards[i].mmap
            && let Some(t) = self.shards[i].info(name)
            && t.end - t.start >= 256 << 10
        {
            let b = &m[t.start..t.end];
            release_copied(b.as_ptr() as usize, b.len());
        }
        #[cfg(not(unix))]
        let _ = name;
    }

    /// Writes a checkpoint holding exactly the tensors the loader read: quantized ones as
    /// `{name}.q8|q4` + scales, the rest as stored. Tensors only ever read as lookup tables (never
    /// as a matmul weight) go to a second shard, `model-tables.safetensors`, which a browser host
    /// can keep outside wasm memory and read row by row. Large tensors start on 16 KiB boundaries
    /// so accelerators can map them in place. Returns the files written with their sizes.
    #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
    #[allow(clippy::type_complexity)]
    pub fn write_quantized(&self, dir: &Path, metadata: &[(&str, &str)]) -> Result<Vec<(PathBuf, u64)>> {
        use crate::quant::QBLOCK;
        if self.has(crate::glimmer::ora::SIGNS) {
            bail!("--save-quantized does not convert Ora trellises");
        }
        if self.metadata("format") == Some("gguf") {
            bail!("--save-quantized does not convert GGUF files; load them directly instead");
        }
        if self.is_mlx() {
            bail!("--save-quantized does not convert MLX checkpoints; load them directly instead");
        }
        if self.is_gptq() {
            bail!("--save-quantized does not convert compressed-tensors GPTQ checkpoints, load them directly");
        }
        let touched = self.touched.lock().unwrap().clone();
        let uses = self.uses.lock().unwrap().clone();
        let mut weights: Vec<Planned> = Vec::new();
        let mut tables: Vec<Planned> = Vec::new();
        for (name, kind) in &touched {
            let info = self.info(name).with_context(|| format!("missing tensor {name}"))?.clone();
            let (lin, table) = uses.get(name).copied().unwrap_or((false, false));
            let dst = if table && !lin { &mut tables } else { &mut weights };
            match kind {
                None => {
                    dst.push(Planned::copy(name, &info)?);
                }
                Some(k) => {
                    if !matches!(info.dtype.as_str(), "BF16" | "F16" | "F32") || info.mlx.is_some() {
                        bail!(
                            "tensor {name}: expected a BF16, F16 or F32 tensor for quantization (is {})",
                            info.dtype
                        );
                    }
                    let n_out = info.shape[0];
                    let n_in: usize = info.shape[1..].iter().product();
                    if !n_in.is_multiple_of(QBLOCK) {
                        bail!("tensor {name}: row length {n_in} is not a multiple of {QBLOCK}");
                    }
                    let bpr = n_in / QBLOCK;
                    let (qd, qshape, qbytes, sd, sbytes) = match k {
                        QKind::Q8 => ("I8", vec![n_out, n_in], n_out * n_in, "F32", n_out * bpr * 4),
                        QKind::Q4 => ("U8", vec![n_out, n_in / 2], n_out * n_in / 2, "F16", n_out * bpr * 2),
                    };
                    dst.push(Planned {
                        name: format!("{name}.{}", k.suffix()),
                        dtype: qd,
                        shape: qshape,
                        bytes: qbytes,
                        src: Source::Quantize {
                            name: name.clone(),
                            kind: *k,
                            scales: false,
                        },
                    });
                    dst.push(Planned {
                        name: format!("{name}.{}s", k.suffix()),
                        dtype: sd,
                        shape: vec![n_out, bpr],
                        bytes: sbytes,
                        src: Source::Quantize {
                            name: name.clone(),
                            kind: *k,
                            scales: true,
                        },
                    });
                }
            }
        }
        self.write_shards(dir, weights, tables, metadata)
    }

    /// Save a ModelOpt Glimmer release without first materializing its decoder or
    /// expanding the vision tower. Keep every other tensor, including activation
    /// scales, global factors, and the tower's MXFP8 weights and exponents.
    #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
    pub(crate) fn write_nvfp4(&self, dir: &Path, metadata: &[(&str, &str)]) -> Result<Vec<(PathBuf, u64)>> {
        if self.metadata("oxinfer_nvfp4").is_some() {
            bail!("--save-quantized: this checkpoint already contains mapped NVFP4 blocks");
        }
        let mut plan = Vec::new();
        for name in self.names() {
            if name.ends_with(".weight_scale") && self.has(&format!("{name}_2")) {
                // Consumed by its matching weight, checked below.
                continue;
            }
            let info = self.info(name).unwrap();
            if let Some(weight) = name.strip_suffix("_scale_2").filter(|w| w.ends_with(".weight"))
                && (!self.has(weight) || info.dtype != "F32" || info.end - info.start != 4)
            {
                bail!("{name}: expected one F32 scale for a ModelOpt weight");
            }
            let mut t = Planned::copy(name, info)?;
            if name.ends_with(".weight") && self.has(&format!("{name}_scale_2")) {
                let &[rows, pairs] = info.shape.as_slice() else {
                    bail!("{name}: expected a ModelOpt matrix")
                };
                let cols = pairs.checked_mul(2).context("NVFP4 row too wide")?;
                if info.dtype != "U8" || rows == 0 || cols == 0 || self.has(&format!("{name}_packed")) {
                    bail!("{name}: expected non-empty ModelOpt U8 pairs");
                }
                let src = crate::model::nvfp4_source(self, name, rows, cols)?;
                t.bytes = src.repacked_bytes();
                t.shape = vec![rows, cols / 64, 36];
                t.src = Source::Nvfp4;
            }
            plan.push(t);
        }
        // Keep the norms and factors together so opening a mapped checkpoint
        // does not fault pages next to each of the large weights.
        plan.sort_unstable_by(|a, b| (a.bytes >= 1 << 20, &a.name).cmp(&(b.bytes >= 1 << 20, &b.name)));
        self.write_shards(dir, plan, Vec::new(), metadata)
    }

    #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
    fn write_shards(
        &self,
        dir: &Path,
        weights: Vec<Planned>,
        tables: Vec<Planned>,
        metadata: &[(&str, &str)],
    ) -> Result<Vec<(PathBuf, u64)>> {
        // Clear outputs of an earlier run so the loader does not pick a stale layout.
        for e in std::fs::read_dir(dir)? {
            let e = e?;
            let n = e.file_name().to_string_lossy().to_string();
            if n == "model.safetensors"
                || n == "model.safetensors.index.json"
                || ((n.starts_with("model-weights") || n.starts_with("model-tables")) && n.ends_with(".safetensors"))
            {
                std::fs::remove_file(e.path()).with_context(|| format!("remove {}", e.path().display()))?;
            }
        }
        // Shards of at most SHARD bytes: one allocation per file must stay below 2 GiB in wasm32
        // (isize::MAX), and smaller files download and resume better.
        let split = |plan: Vec<Planned>| -> Vec<Vec<Planned>> {
            let mut out: Vec<Vec<Planned>> = vec![Vec::new()];
            let mut size = 0usize;
            for o in plan {
                let est = o.bytes.next_multiple_of(16384);
                if size > 0 && size + est > SHARD {
                    out.push(Vec::new());
                    size = 0;
                }
                size += est;
                out.last_mut().unwrap().push(o);
            }
            out.retain(|s| !s.is_empty());
            out
        };
        let mut files: Vec<(String, Vec<Planned>)> = Vec::new();
        let weight_shards = split(weights);
        let table_shards = split(tables);
        if table_shards.is_empty() && weight_shards.len() == 1 {
            files.push(("model.safetensors".into(), weight_shards.into_iter().next().unwrap()));
        } else {
            let (nw, nt) = (weight_shards.len(), table_shards.len());
            for (i, p) in weight_shards.into_iter().enumerate() {
                files.push((format!("model-weights-{:05}-of-{:05}.safetensors", i + 1, nw), p));
            }
            for (i, p) in table_shards.into_iter().enumerate() {
                files.push((format!("model-tables-{:05}-of-{:05}.safetensors", i + 1, nt), p));
            }
        }
        let mut written = Vec::new();
        let mut map = serde_json::Map::new();
        let mut total = 0u64;
        let n_files = files.len();
        let mut scratch = SaveScratch::default();
        for (file, plan) in files {
            let p = dir.join(&file);
            let (size, names) = self.write_file(&p, plan, metadata, &mut scratch)?;
            for n in names {
                map.insert(n, serde_json::Value::String(file.clone()));
            }
            total += size;
            written.push((p, size));
        }
        if n_files > 1 {
            let index = serde_json::json!({ "metadata": { "total_size": total }, "weight_map": map });
            std::fs::write(dir.join("model.safetensors.index.json"), serde_json::to_vec_pretty(&index)?)?;
        }
        Ok(written)
    }

    /// Writes one safetensors file from a plan; returns its size and the tensor names (no pads).
    #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
    fn write_file(
        &self,
        out: &Path,
        plan: Vec<Planned>,
        metadata: &[(&str, &str)],
        scratch: &mut SaveScratch,
    ) -> Result<(u64, Vec<String>)> {
        use std::io::Write;
        const BIG: usize = 1 << 20;
        const PAGE_ALIGN: usize = 16384;
        // Lay out with alignment padding (explicit U8 pad tensors keep the buffer hole-free).
        let mut layout: Vec<Planned> = Vec::new();
        let mut off = 0usize;
        for (i, o) in plan.into_iter().enumerate() {
            let align = if o.bytes >= BIG { PAGE_ALIGN } else { 64 };
            let pad = off.next_multiple_of(align) - off;
            if pad > 0 {
                layout.push(Planned {
                    name: format!("__pad.{i}"),
                    dtype: "U8",
                    shape: vec![pad],
                    bytes: pad,
                    src: Source::Pad,
                });
                off += pad;
            }
            off += o.bytes;
            layout.push(o);
        }
        let mut header = serde_json::Map::new();
        let mut meta = serde_json::Map::new();
        for (k, v) in metadata {
            meta.insert(k.to_string(), serde_json::Value::String(v.to_string()));
        }
        header.insert("__metadata__".into(), serde_json::Value::Object(meta));
        let mut off = 0usize;
        for o in &layout {
            header.insert(
                o.name.clone(),
                serde_json::json!({ "dtype": o.dtype, "shape": o.shape, "data_offsets": [off, off + o.bytes] }),
            );
            off += o.bytes;
        }
        let mut hjson = serde_json::to_vec(&header)?;
        // Pad the header with spaces (allowed by the format) so the data starts page-aligned.
        let target = (8 + hjson.len()).next_multiple_of(PAGE_ALIGN) - 8;
        hjson.resize(target, b' ');

        let tmp = out.with_extension("safetensors.partial");
        let mut f = std::io::BufWriter::with_capacity(8 << 20, File::create(&tmp).with_context(|| format!("create {}", tmp.display()))?);
        f.write_all(&(hjson.len() as u64).to_le_bytes())?;
        f.write_all(&hjson)?;
        for o in &layout {
            match &o.src {
                Source::Pad => f.write_all(&vec![0u8; o.bytes])?,
                Source::Copy => {
                    f.write_all(self.raw(&o.name)?)?;
                    self.finish_input(&o.name);
                }
                Source::Mlx(part) => scratch.mlx.write(self, part, &mut f)?,
                Source::Nvfp4 => {
                    let blocks = &mut scratch.blocks;
                    let src = crate::model::nvfp4_source(self, &o.name, o.shape[0], o.shape[1] * 64)?;
                    // Even the embedding and head use only one scratch buffer.
                    const BLOCKS: usize = 1 << 18;
                    for (pairs, scales) in src.packed.chunks(BLOCKS * 32).zip(src.scales.chunks(BLOCKS * 4)) {
                        let n = pairs.len() / 32 * 36;
                        if blocks.len() < n {
                            blocks.resize(n, 0);
                        }
                        crate::model::nvfp4_repack(pairs, scales, &mut blocks[..n]);
                        f.write_all(&blocks[..n])?;
                    }
                    self.finish_input(&o.name);
                    let base = o.name.strip_suffix(".weight").unwrap_or(&o.name);
                    self.finish_input(&format!("{base}.weight_scale"));
                }
                Source::Quantize { name, kind: k, scales } => {
                    if *scales {
                        if scratch.scales.len() != o.bytes {
                            bail!("{name}: invalid quantized scale length");
                        }
                        f.write_all(&scratch.scales)?;
                        scratch.scales.clear();
                    } else {
                        let t = self.info(name).unwrap();
                        let width = *t.shape.last().context("expected a matrix")?;
                        scratch.quantize(&mut f, self.raw(name)?, &t.dtype, width, *k)?;
                        self.finish_input(name);
                    }
                }
            }
        }
        f.flush()?;
        drop(f);
        std::fs::rename(&tmp, out)?;
        let names = layout
            .into_iter()
            .filter(|o| !matches!(o.src, Source::Pad))
            .map(|o| o.name)
            .collect();
        Ok((std::fs::metadata(out)?.len(), names))
    }

    /// Checkpoint size (u64: a browser module's usize is 32-bit, checkpoints can be larger).
    pub fn total_bytes(&self) -> u64 {
        self.shards.iter().map(|s| s.len() as u64).sum()
    }

    /// Every shard's mapping; None if any shard is not memory-mapped (read into RAM, or kept by
    /// a browser host).
    pub fn mappings(&self) -> Option<Vec<MappedFile<'_>>> {
        self.shards.iter().map(|s| s.mapping()).collect()
    }

    pub fn preload(&self) {
        for s in &self.shards {
            s.preload();
        }
    }
}

#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
fn as_bytes<T: Copy>(v: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;
    use crate::quant::{quantize_bf16, quantize_q4};

    /// Writes a minimal bf16 safetensors file with the given 2-D tensors.
    fn write_bf16(path: &Path, tensors: &[(&str, usize, usize, Vec<u16>)]) {
        let mut header = serde_json::Map::new();
        let mut off = 0;
        for (n, r, c, _) in tensors {
            header.insert(
                n.to_string(),
                serde_json::json!({"dtype": "BF16", "shape": [r, c], "data_offsets": [off, off + r * c * 2]}),
            );
            off += r * c * 2;
        }
        let mut h = serde_json::to_vec(&header).unwrap();
        h.resize(h.len().next_multiple_of(8), b' '); // as the format requires
        let mut out = (h.len() as u64).to_le_bytes().to_vec();
        out.extend_from_slice(&h);
        for (.., d) in tensors {
            out.extend(d.iter().flat_map(|v| v.to_le_bytes()));
        }
        std::fs::write(path, out).unwrap();
    }

    #[test]
    fn parallel_read_keeps_padding_zero_and_reports_short_files() {
        let path = crate::testdir::path("parallel-read");
        let data: Vec<_> = (0..(4 << 20) + 17).map(|i| (i * 29) as u8).collect();
        std::fs::write(&path, &data).unwrap();
        let file = File::open(&path).unwrap();
        for pad in [0, 13] {
            let buf = read_file_parallel(&file, data.len(), pad).unwrap();
            assert_eq!(buf.as_ptr().align_offset(crate::quant::PAGE), 0);
            let bytes = as_bytes(&buf);
            assert!(bytes[..pad].iter().all(|&b| b == 0));
            assert_eq!(&bytes[pad..pad + data.len()], data);
            assert!(bytes[pad + data.len()..].iter().all(|&b| b == 0));
        }
        assert!(read_file_parallel(&file, data.len() + 1, 0).is_err());
    }

    #[test]
    fn mlx_direct_bf16_matches_reference_on_partial_jobs() {
        for bits in 1..=8 {
            for (groups, group) in [(7, 32), (2048, 64), (4103, 96)] {
                let n = groups * group;
                let w: Vec<_> = (0..n * bits / 8).map(|i| (i * 57) as u8).collect();
                let codes: Vec<_> = w.as_chunks::<4>().0.iter().copied().map(u32::from_le_bytes).collect();
                let words = |seed| {
                    (0..groups)
                        .map(|i| half::bf16::from_f32((i as f32 - seed) * 0.003).to_bits())
                        .collect::<Vec<_>>()
                };
                let (s, b) = (words(1327.), words(4.));
                let mut y = vec![0; n];
                let q = MlxQuant {
                    bits,
                    group,
                    ..Default::default()
                };
                mlx_dense_bf16(&w, &s, &b, q, &mut y);
                let mut reference = vec![0.; n];
                crate::quant::mlx_dequant_row(&codes, &s, &b, bits, group, &mut reference);
                for (&v, x) in y.iter().zip(reference) {
                    assert_eq!(v, half::bf16::from_f32(x).to_bits());
                }
            }
        }
    }

    #[test]
    fn mlx8_packed_rows_match_the_bf16_expansion() -> Result<()> {
        let dir = crate::testdir::TestDir::new("mlx8-packed-rows");
        let (rows, cols) = (97, 2752);
        let n = rows * cols;
        let groups = n / 64;
        let mut bytes: Vec<u8> = (0..n).map(|i| (i * 127 + 5) as u8).collect();
        for i in 0..groups {
            let scale = (i % 31) as f32 * 0.002 - 0.029;
            bytes.extend(half::bf16::from_f32(scale).to_le_bytes());
        }
        for i in 0..groups {
            bytes.extend(half::bf16::from_f32((i % 13) as f32 * 0.017 - 1.71).to_le_bytes());
        }
        let h = serde_json::to_vec(&serde_json::json!({
            "__metadata__": { "format": "mlx" },
            "proj.weight": { "dtype":"U32", "shape":[rows, cols / 4], "data_offsets":[0, n] },
            "proj.scales": { "dtype":"BF16", "shape":[rows, cols / 64], "data_offsets":[n, n + 2 * groups] },
            "proj.biases": { "dtype":"BF16", "shape":[rows, cols / 64], "data_offsets":[n + 2 * groups, n + 4 * groups] }
        }))?;
        let mut file = (h.len() as u64).to_le_bytes().to_vec();
        file.extend(h);
        file.extend(bytes);
        std::fs::write(dir.join("model.safetensors"), file)?;
        std::fs::write(dir.join("config.json"), r#"{"quantization":{"bits":8,"group_size":64}}"#)?;
        let files = ModelFiles::open(&dir, true)?;
        let packed = files.mlx8("proj.weight", rows, cols)?.unwrap();
        assert_eq!(packed.bytes(), groups * 68);
        assert!(files.mlx8("proj.weight", rows, cols + 64).is_err());
        let mut got = vec![0.0; n];
        packed.dequantize_rows(0, rows, &mut got);
        for (&v, &bits) in got.iter().zip(files.bf16("proj.weight")?) {
            assert_eq!(v.to_bits(), (bits as u32) << 16);
        }
        let mut tile = vec![0.0; 2 * 128];
        assert!(packed.dequantize_block(1, 3, 64, 192, &mut tile));
        for (i, chunk) in tile.as_chunks::<128>().0.iter().enumerate() {
            assert_eq!(chunk, &got[(i + 1) * cols + 64..][..128]);
        }
        // One-token and verification products must retain the reduction
        // order used for the same projection expanded at load.
        for t in [1, 2, 3, 4, 7] {
            let x: Vec<_> = (0..t * cols).map(|i| (i % 127) as f32 * 0.001 - 0.06).collect();
            let mut plain = vec![0.0; t * rows];
            let mut native = vec![0.0; t * rows];
            crate::kernels::matmul(files.bf16("proj.weight")?, rows, cols, &x, t, &mut plain);
            crate::kernels::matmul_quant_multi(&mut [(&packed, &mut native)], &x, t);
            assert_eq!(plain, native, "{t} tokens");
        }
        Ok(())
    }

    #[test]
    fn mlx_qwen4_experts_keep_five_bit_codes_and_per_module_overrides() {
        use crate::model::{Quant, Weight, load_lin_experts};
        let dir = crate::testdir::path("mlx-qwen4-switch");
        std::fs::create_dir_all(&dir).unwrap();
        let mut header = serde_json::json!({"__metadata__": {"format": "mlx"}});
        let mut cfg = serde_json::json!({"model_type": "qwen4_moe", "quantization": {"bits": 4, "group_size": 64}});
        let mut buf = Vec::new();
        let mut add = |n: String, dtype: &str, shape: Vec<usize>, data: &[u8]| {
            let start = buf.len();
            buf.extend_from_slice(data);
            header[n] = serde_json::json!({"dtype": dtype, "shape": shape, "data_offsets": [start, buf.len()]});
        };
        let mut packed = [0u8; 2 * 3 * 80];
        for i in 0..2 * 3 * 128 {
            for j in 0..5 {
                let bit = i * 5 + j;
                packed[bit / 8] |= ((((i + i / 73) >> j) & 1) as u8) << (bit % 8);
            }
        }
        for prefix in ["language_model.model", "mtp"] {
            let p = format!("{prefix}.layers.1.mlp.switch_mlp.down_proj");
            cfg["quantization"][p.trim_start_matches("language_model.")] = serde_json::json!({"bits": 5});
            add(format!("{p}.weight"), "U32", vec![2, 3, 20], &packed);
            for (suffix, first, second) in [("scales", -0.5, 0.25), ("biases", 8., -4.)] {
                let v = [first, second]
                    .map(|x| half::bf16::from_f32(x).to_bits().to_le_bytes())
                    .concat()
                    .repeat(6);
                add(format!("{p}.{suffix}"), "BF16", vec![2, 3, 2], &v);
            }
        }
        let h = serde_json::to_vec(&header).unwrap();
        let mut data = (h.len() as u64).to_le_bytes().to_vec();
        data.extend(h);
        data.extend(buf);
        std::fs::write(dir.join("config.json"), cfg.to_string()).unwrap();
        std::fs::write(dir.join("model.safetensors"), data).unwrap();
        {
            let files = ModelFiles::open(&dir, false).unwrap();
            for prefix in ["model.language_model", "mtp"] {
                let n = format!("{prefix}.layers.1.mlp.experts.down_proj");
                assert_eq!(files.mlx(&n).unwrap().bits, 5);
                let experts = load_lin_experts(&files, &n, 2, 3, 128, Quant::Q4).unwrap();
                for (e, l) in experts.iter().enumerate() {
                    let Weight::Gguf(m) = &l.w else { panic!("expected Q5_1") };
                    assert_eq!(m.kind, crate::ggml::GgmlType::Q5_1);
                    let mut y = [0.; 3 * 128];
                    m.dequantize_rows(0, 3, &mut y);
                    for (j, &v) in y.iter().enumerate() {
                        let i = e * y.len() + j;
                        let code = ((i + i / 73) % 32) as f32;
                        assert_eq!(v, if j % 128 < 64 { 8. - 0.5 * code } else { 0.25 * code - 4. });
                    }
                }
            }
            assert!(files.dequantized.lock().unwrap().is_empty());
        }
        std::fs::remove_dir_all(dir).ok();
    }

    #[test]
    fn float_save_plans_borrow_tables_linears_and_stacked_experts() {
        use crate::model::{Quant, Table, load_lin, load_lin_experts};
        for dtype in ["F16", "F32"] {
            let dir = crate::testdir::path(&format!("save-{dtype}"));
            let out = dir.join("out");
            std::fs::create_dir_all(&out).unwrap();
            let input: Vec<_> = (0..6 * 128).map(|i| ((i * 101 % 73) as f32 - 36.5) / 41.7).collect();
            let (bytes, rounded): (Vec<u8>, Vec<u16>) = if dtype == "F32" {
                (
                    as_bytes(&input).to_vec(),
                    input.iter().map(|&x| half::bf16::from_f32(x).to_bits()).collect(),
                )
            } else {
                let f: Vec<_> = input.iter().map(|&x| half::f16::from_f32(x)).collect();
                (
                    as_bytes(&f).to_vec(),
                    f.iter().map(|x| half::bf16::from_f32(x.to_f32()).to_bits()).collect(),
                )
            };
            let n = bytes.len();
            let header = serde_json::json!({
                "head":{"dtype":dtype,"shape":[6,128],"data_offsets":[0,n]},
                "table":{"dtype":dtype,"shape":[6,128],"data_offsets":[n,n*2]},
                "experts":{"dtype":dtype,"shape":[2,3,128],"data_offsets":[n*2,n*3]},
            });
            let mut h = serde_json::to_vec(&header).unwrap();
            h.resize(h.len().next_multiple_of(8), b' ');
            let mut data = (h.len() as u64).to_le_bytes().to_vec();
            data.extend(h);
            data.extend(bytes.repeat(3));
            std::fs::write(dir.join("model.safetensors"), data).unwrap();
            let files = ModelFiles::open(&dir, false)
                .unwrap()
                .plan_quantized(|f| {
                    load_lin(f, "head", 6, 128, Quant::Q8)?;
                    Table::load(f, "table", 6, 128, Quant::Q4)?;
                    load_lin_experts(f, "experts", 2, 3, 128, Quant::Q4)?;
                    assert!(f.dequantized.lock().unwrap().is_empty());
                    Ok(())
                })
                .unwrap();
            assert!(!files.defer_quantization);
            files.write_quantized(&out, &[("oxinfer_quant", "q4")]).unwrap();
            let saved = ModelFiles::open(&out, false).unwrap();
            let head = quantize_bf16(&rounded, 6, 128);
            assert_eq!(saved.bytes("head.q8").unwrap(), as_bytes(&head.q));
            assert_eq!(saved.bytes("head.q8s").unwrap(), as_bytes(&head.scales));
            let q4 = quantize_q4(&rounded, 6, 128);
            for name in ["table", "experts"] {
                assert_eq!(saved.bytes(&format!("{name}.q4")).unwrap(), &q4.q[..]);
                assert_eq!(saved.bytes(&format!("{name}.q4s")).unwrap(), as_bytes(&q4.scales));
            }
            drop((files, saved));
            std::fs::remove_dir_all(dir).ok();
        }
    }

    #[test]
    fn one_shot_save_releases_only_finished_input_pages() {
        use crate::model::{Quant, load_lin};
        let dir = crate::testdir::path("oneshot-save");
        let out = dir.join("out");
        std::fs::create_dir_all(&out).unwrap();
        // The two inputs share an edge page. The first covers several
        // whole pages and the second has only a few rows.
        let (rows, cols) = (1025, 128);
        let split = rows * cols;
        let x: Vec<_> = (0..split + 3 * cols)
            .map(|i| half::bf16::from_f32((i % 97) as f32 / 79. - 0.5).to_bits())
            .collect();
        let header = serde_json::json!({
            "a":{"dtype":"BF16","shape":[rows,cols],"data_offsets":[0,split*2]},
            "b":{"dtype":"BF16","shape":[3,cols],"data_offsets":[split*2,x.len()*2]},
        });
        let mut h = serde_json::to_vec(&header).unwrap();
        h.resize(h.len().next_multiple_of(8), b' ');
        let mut data = (h.len() as u64).to_le_bytes().to_vec();
        data.extend(h);
        data.extend_from_slice(as_bytes(&x));
        std::fs::write(dir.join("model.safetensors"), data).unwrap();
        let source = ModelFiles::open(&dir, false)
            .unwrap()
            .plan_quantized(|f| {
                load_lin(f, "a", rows, cols, Quant::Q4)?;
                load_lin(f, "b", 3, cols, Quant::Q8)?;
                f.write_quantized(&out, &[("oxinfer_quant", "q4")])?;
                Ok(())
            })
            .unwrap();
        assert_eq!(source.bytes("a").unwrap(), as_bytes(&x[..split]));
        let saved = ModelFiles::open(&out, false).unwrap();
        let a = quantize_q4(&x[..split], rows, cols);
        let b = quantize_bf16(&x[split..], 3, cols);
        assert_eq!(saved.bytes("a.q4").unwrap(), &a.q[..]);
        assert_eq!(saved.bytes("b.q8").unwrap(), as_bytes(&b.q));
        drop((source, saved));
        std::fs::remove_dir_all(dir).ok();
    }

    #[test]
    fn saved_stripes_match_complete_matrices_at_odd_offsets() {
        let (n, m) = (1563, 2688);
        let w: Vec<_> = (0..n * m)
            .map(|i| half::bf16::from_f32(((i * 113) % 233) as f32 / 97. - 1.).to_bits())
            .collect();
        let mut data = vec![0];
        data.extend_from_slice(as_bytes(&w));
        let mut scratch = SaveScratch::default();
        let mut out = Vec::new();
        scratch.quantize(&mut out, &data[1..], "BF16", m, QKind::Q8).unwrap();
        let expected = quantize_bf16(&w, n, m);
        assert!(out == as_bytes(&expected.q));
        assert!(scratch.scales == as_bytes(&expected.scales));
        out.clear();
        scratch.quantize(&mut out, &data[1..], "BF16", m, QKind::Q4).unwrap();
        let expected = quantize_q4(&w, n, m);
        assert!(out == expected.q[..]);
        assert!(scratch.scales == as_bytes(&expected.scales));
        assert!(scratch.quantize(&mut out, &data[2..], "BF16", m, QKind::Q4).is_err());
    }

    #[test]
    fn pre_quantized_round_trip() {
        let dir = crate::testdir::path("qtest");
        let out = dir.join("out");
        std::fs::create_dir_all(&out).unwrap();
        let (r, c) = (48, 96);
        let mk = |seed: u32| -> Vec<u16> {
            (0..r * c)
                .map(|i| ((((i as u32).wrapping_mul(2654435761) ^ seed) >> 20) as f32 / 4096.0 - 0.5).to_bits())
                .map(|b| (b >> 16) as u16)
                .collect()
        };
        let (a, b, t, n) = (mk(1), mk(2), mk(3), mk(4));
        write_bf16(
            &dir.join("model.safetensors"),
            &[
                ("a", r, c, a.clone()),
                ("b", r, c, b.clone()),
                ("tab", r, c, t.clone()),
                ("norm", 1, c, n[..c].to_vec()),
            ],
        );
        let files = ModelFiles::open(&dir, true).unwrap();
        // What a loader does: two matmul weights (q8, q4), a lookup-only table (q4), a raw tensor.
        files.bf16("a").unwrap();
        files.mark_quant("a", QKind::Q8);
        files.note_use("a", true, false);
        files.bf16("b").unwrap();
        files.mark_quant("b", QKind::Q4);
        files.note_use("b", true, false);
        files.bf16("tab").unwrap();
        files.mark_quant("tab", QKind::Q4);
        files.note_use("tab", false, true);
        files.bf16("norm").unwrap();
        let written = files.write_quantized(&out, &[("oxinfer_quant", "q4")]).unwrap();
        assert_eq!(written.len(), 2, "weights and tables shards: {written:?}");

        let back = ModelFiles::open(&out, false).unwrap();
        assert_eq!(back.metadata("oxinfer_quant"), Some("q4"));
        assert_eq!(back.bf16("norm").unwrap(), &n[..c]);
        let (ea, eb, et) = (quantize_bf16(&a, r, c), quantize_q4(&b, r, c), quantize_q4(&t, r, c));
        match unsafe { back.quantized("a", r, c) }.unwrap() {
            Some(Stored::Q8(m)) => assert!(m.q[..] == ea.q[..] && m.scales[..] == ea.scales[..] && m.q.is_borrowed()),
            _ => panic!("a should be stored as q8"),
        }
        match unsafe { back.quantized("b", r, c) }.unwrap() {
            Some(Stored::Q4(m)) => assert!(m.q[..] == eb.q[..] && m.scales[..] == eb.scales[..]),
            _ => panic!("b should be stored as q4"),
        }
        match unsafe { back.quantized("tab", r, c) }.unwrap() {
            Some(Stored::Q4(m)) => assert!(m.q[..] == et.q[..] && m.scales[..] == et.scales[..]),
            _ => panic!("tab should be stored as q4"),
        }
        // Large tensors are page-aligned (none here); every tensor is at least 64-byte aligned.
        for name in ["a.q8", "a.q8s", "b.q4", "b.q4s", "tab.q4"] {
            assert_eq!(back.raw(name).unwrap().as_ptr() as usize % 64, 0, "{name} alignment");
        }
        // Windows cannot remove a shard while its file mapping is live.
        drop(back);
        drop(files);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// compressed-tensors `float-quantized` weights (llm-compressor's FP8 schemes: E4M3 `.weight`
    /// beside a bf16 `.weight_scale` of one factor per output row) load as the scaled values.
    #[test]
    fn fp8_row_scales() {
        let dir = crate::testdir::path("fp8row");
        std::fs::create_dir_all(&dir).unwrap();
        let (r, c) = (6usize, 40usize);
        let w: Vec<u8> = (0..r * c)
            .map(|i| ((i * 37 + 11) % 127) as u8 | ((((i / 3) & 1) as u8) << 7))
            .collect();
        let scales: Vec<f32> = (0..r).map(|i| 0.0078125 * (i + 1) as f32).collect();
        let sb: Vec<u8> = scales.iter().flat_map(|s| ((s.to_bits() >> 16) as u16).to_le_bytes()).collect();
        let header = serde_json::json!({
            "l.weight": {"dtype": "F8_E4M3", "shape": [r, c], "data_offsets": [0, r * c]},
            "l.weight_scale": {"dtype": "BF16", "shape": [r, 1], "data_offsets": [r * c, r * c + r * 2]},
        });
        let mut h = serde_json::to_vec(&header).unwrap();
        h.resize(h.len().next_multiple_of(8), b' ');
        let mut out = (h.len() as u64).to_le_bytes().to_vec();
        out.extend_from_slice(&h);
        out.extend_from_slice(&w);
        out.extend_from_slice(&sb);
        std::fs::write(dir.join("model.safetensors"), out).unwrap();
        {
            let files = ModelFiles::open(&dir, true).unwrap();
            let lin = crate::model::load_lin(&files, "l.weight", r, c, crate::model::Quant::Q4).unwrap();
            // One-hot inputs read the matrix column by column.
            let mut x = vec![0f32; c * c];
            for i in 0..c {
                x[i * c + i] = 1.0;
            }
            let mut y = vec![0f32; c * r];
            crate::model::linear(&lin, r, c, &x, c, &mut y);
            for i in 0..c {
                for o in 0..r {
                    let want = crate::ggml::e4m3_to_f32(w[o * c + i]) * scales[o];
                    let got = y[i * r + o];
                    assert!((want - got).abs() <= 1e-6 * (1.0 + want.abs()), "row {o} col {i}: {got} vs {want}");
                }
            }
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
