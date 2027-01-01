//! llama.cpp / ggml weight formats, as stored in GGUF files: block layouts, exact dequantization
//! and the decode dot products, so GGUF checkpoints run without re-quantizing.
//!
//! A `[n_out, n_in]` matrix is `n_out` rows of `n_in / block_size` consecutive blocks (a GGUF
//! tensor with dims `[ne0, ne1, ..]` has `n_in = ne0` and `n_out` = the product of the rest).
//! Dequantization follows ggml's reference code (`ggml-quants.c`) operation by operation, so it
//! matches it (and gguf-py's numpy version) bit for bit. The decode kernels multiply the stored
//! integers with int8 activations (`QAct`, per-32 scales) and apply the block scales in f32.
//!
//! Every format is first expressed as int8 values with one f32 scale (and, for formats with a
//! min or offset, one f32 offset) per 16 elements (`decode_i8`); that representation serves the
//! portable dot product. The hot formats have NEON kernels in `kernels_ggml.rs` that unpack in
//! registers instead; `kernels_ggml_x86.rs` has the AVX2 ones (bit-identical to the portable
//! path).
//!
//! The block layouts and the i-quant grid tables (`ggml_tables.rs`) come from ggml
//! (<https://github.com/ggml-org/llama.cpp>, MIT License, Copyright (c) 2023-2024 The ggml authors).

use crate::kernels::{QMat, bf16_to_f32};
use crate::quant::{PageVec, PairAct, QAct, QBLOCK, QBuf, f16_to_f32};
use anyhow::{Result, bail};

#[path = "ggml_tables.rs"]
pub(crate) mod tables;
use tables::*;

#[cfg(target_arch = "aarch64")]
#[path = "kernels_ggml.rs"]
mod neon;

#[cfg(target_arch = "x86_64")]
#[path = "kernels_ggml_x86.rs"]
mod avx2;

#[path = "ggml_repack.rs"]
pub mod repack;
pub use repack::{can_interleave, repack_setting, repack_wanted, set_repack};

/// Elements per K-quant / i-quant super-block.
pub const QK_K: usize = 256;

/// ggml tensor types (the numeric values are the GGUF type ids).
#[allow(non_camel_case_types)]
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
#[repr(u32)]
#[non_exhaustive]
pub enum GgmlType {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q2_K = 10,
    Q3_K = 11,
    Q4_K = 12,
    Q5_K = 13,
    Q6_K = 14,
    IQ2_XXS = 16,
    IQ2_XS = 17,
    IQ3_XXS = 18,
    IQ1_S = 19,
    IQ4_NL = 20,
    IQ3_S = 21,
    IQ2_S = 22,
    IQ4_XS = 23,
    IQ1_M = 29,
    BF16 = 30,
    /// Ternary, base-3 packed (five trits per byte), one f16 scale per 256.
    TQ1_0 = 34,
    /// Ternary in 2-bit fields, one f16 scale per 256.
    TQ2_0 = 35,
    /// OCP microscaling FP4: E2M1 values with one E8M0 power-of-two scale per 32 (DeepSeek V4's
    /// experts).
    MXFP4 = 39,
    /// FP8 E4M3 (`float8_e4m3fn`) with block scales ([`GgufMatrix::fp8`]): safetensors FP8 checkpoints,
    /// not a GGUF type (the id is outside GGUF's range, and [`GgmlType::ALL`] leaves it out).
    F8E4M3 = 0x1000,
    /// Plain int8 values times the matrix's block scales ([`GgufMatrix::i8`]: one scale per row
    /// or one for the matrix): ComfyUI's `int8_tensorwise` safetensors weights, not a GGUF type.
    /// Runs through the f32 path, so activations are not rounded.
    I8 = 0x1001,
    /// MLX affine uint8 groups. Each block holds a BF16 scale, a BF16
    /// bias and 64 original codes. Internal storage only, outside GGUF.
    MLX8 = 0x1002,
    /// NVFP4 in ggml's layout (type 40): blocks of 64 E2M1 values with an unsigned E4M3 scale per
    /// 16, here from compressed-tensors checkpoints (MiniMax M3.1's experts) with the tensor's
    /// global scale as a whole-matrix [`BlockScales`]. Runs through the f32 path; GGUF files of
    /// this type (whose global scales are sidecar tensors) are not read.
    NVFP4 = 40,
    /// One bit per weight (`+d` / `-d`), one f16 scale per 128 (the 1-bit Bonsai models).
    Q1_0 = 41,
    /// 2-bit codes `-1, 0, 1, 2` times one f16 scale per 64 (ternary checkpoints in mainline
    /// llama.cpp: Ternary-Bonsai, the expert tensors of some GSQ-RCO files).
    Q2_0 = 42,
    /// PrismML's llama.cpp fork: [`GgmlType::Q2_0`]'s codes with one scale per 128.
    PQ2_0 = 142,
    /// PrismML's llama.cpp fork: [`GgmlType::TQ1_0`]'s base-3 packing with one scale per 128.
    PTQ1_0 = 143,
    /// LookAtMyQuant Lloyd-Max codes ([`crate::lamq`]): 4-bit indices (low nibble first) into the
    /// matrix's table of 16 levels, times a per-row scale. The table and the scales are the
    /// matrix's block scales (`s`: the row scales, then the table). Not a GGUF type.
    LM4 = 0x1100,
    /// [`GgmlType::LM4`] with 5-bit indices (a little-endian bit stream, 32 levels).
    LM5 = 0x1101,
    /// [`GgmlType::LM4`] with 6-bit indices (four in three bytes, 64 levels).
    LM6 = 0x1102,
    /// [`GgmlType::LM4`] with 8-bit indices (256 levels).
    LM8 = 0x1103,
    /// LookAtMyQuant row trellis codes ([`crate::lamq`]): every weight a 12-bit window of the
    /// row's bit stream (1 bit per weight, the last column lowest) indexing the matrix's table of
    /// 4096 values, times a per-row scale (block scales as [`GgmlType::LM4`]'s). Not a GGUF type.
    RTR1 = 0x1110,
    /// [`GgmlType::RTR1`] with 2 bits per weight.
    RTR2 = 0x1111,
    /// [`GgmlType::RTR1`] with 3 bits per weight.
    RTR3 = 0x1112,
    /// [`GgmlType::RTR1`] with 4 bits per weight.
    RTR4 = 0x1113,
}

impl GgmlType {
    pub const ALL: [GgmlType; 29] = [
        GgmlType::F32,
        GgmlType::F16,
        GgmlType::Q4_0,
        GgmlType::Q4_1,
        GgmlType::Q5_0,
        GgmlType::Q5_1,
        GgmlType::Q8_0,
        GgmlType::Q2_K,
        GgmlType::Q3_K,
        GgmlType::Q4_K,
        GgmlType::Q5_K,
        GgmlType::Q6_K,
        GgmlType::IQ2_XXS,
        GgmlType::IQ2_XS,
        GgmlType::IQ3_XXS,
        GgmlType::IQ1_S,
        GgmlType::IQ4_NL,
        GgmlType::IQ3_S,
        GgmlType::IQ2_S,
        GgmlType::IQ4_XS,
        GgmlType::IQ1_M,
        GgmlType::BF16,
        GgmlType::MXFP4,
        GgmlType::TQ1_0,
        GgmlType::TQ2_0,
        GgmlType::Q1_0,
        GgmlType::Q2_0,
        GgmlType::PQ2_0,
        GgmlType::PTQ1_0,
    ];

    /// The type with GGUF id `id`, if supported.
    pub fn from_id(id: u32) -> Option<GgmlType> {
        // (NVFP4 is a GGUF type, read by the kernels, but has no dequantization fixture.)
        Self::ALL.into_iter().chain([GgmlType::NVFP4]).find(|t| *t as u32 == id)
    }
    pub fn id(self) -> u32 {
        self as u32
    }
    pub fn name(self) -> &'static str {
        use GgmlType::*;
        match self {
            F32 => "F32",
            F16 => "F16",
            Q4_0 => "Q4_0",
            Q4_1 => "Q4_1",
            Q5_0 => "Q5_0",
            Q5_1 => "Q5_1",
            Q8_0 => "Q8_0",
            Q2_K => "Q2_K",
            Q3_K => "Q3_K",
            Q4_K => "Q4_K",
            Q5_K => "Q5_K",
            Q6_K => "Q6_K",
            IQ2_XXS => "IQ2_XXS",
            IQ2_XS => "IQ2_XS",
            IQ3_XXS => "IQ3_XXS",
            IQ1_S => "IQ1_S",
            IQ4_NL => "IQ4_NL",
            IQ3_S => "IQ3_S",
            IQ2_S => "IQ2_S",
            IQ4_XS => "IQ4_XS",
            IQ1_M => "IQ1_M",
            BF16 => "BF16",
            MXFP4 => "MXFP4",
            F8E4M3 => "F8_E4M3",
            I8 => "I8",
            MLX8 => "MLX8",
            NVFP4 => "NVFP4",
            TQ1_0 => "TQ1_0",
            TQ2_0 => "TQ2_0",
            Q1_0 => "Q1_0",
            Q2_0 => "Q2_0",
            PQ2_0 => "PQ2_0",
            PTQ1_0 => "PTQ1_0",
            LM4 => "LAMQ_LM4",
            LM5 => "LAMQ_LM5",
            LM6 => "LAMQ_LM6",
            LM8 => "LAMQ_LM8",
            RTR1 => "LAMQ_RTR1",
            RTR2 => "LAMQ_RTR2",
            RTR3 => "LAMQ_RTR3",
            RTR4 => "LAMQ_RTR4",
        }
    }
    /// Elements per block.
    #[inline]
    pub fn block_size(self) -> usize {
        use GgmlType::*;
        match self {
            F32 | F16 | BF16 | F8E4M3 | I8 => 1,
            Q4_0 | Q4_1 | Q5_0 | Q5_1 | Q8_0 | IQ4_NL | MXFP4 => 32,
            LM4 | LM5 | LM6 | LM8 | RTR1 | RTR2 | RTR3 | RTR4 => 32,
            NVFP4 | Q2_0 | MLX8 => 64,
            Q1_0 | PQ2_0 | PTQ1_0 => 128,
            _ => QK_K,
        }
    }
    /// Bytes per block.
    #[inline]
    pub const fn type_size(self) -> usize {
        use GgmlType::*;
        match self {
            F32 => 4,
            F16 | BF16 => 2,
            F8E4M3 | I8 => 1,
            Q4_0 => 18,
            Q4_1 => 20,
            Q5_0 => 22,
            Q5_1 => 24,
            Q8_0 => 34,
            Q2_K => 84,
            Q3_K => 110,
            Q4_K => 144,
            Q5_K => 176,
            Q6_K => 210,
            IQ2_XXS => 66,
            IQ2_XS => 74,
            IQ3_XXS => 98,
            IQ1_S => 50,
            IQ4_NL => 18,
            IQ3_S => 110,
            IQ2_S => 82,
            IQ4_XS => 136,
            IQ1_M => 56,
            MXFP4 => 17,
            NVFP4 => 36,
            MLX8 => 68,
            TQ1_0 => 54,
            TQ2_0 => 66,
            Q1_0 | Q2_0 => 18,
            PQ2_0 => 34,
            PTQ1_0 => 28,
            // Whole bit streams: 32 weights take `bits` 32-bit words' worth of bytes.
            LM4 => 16,
            LM5 => 20,
            LM6 => 24,
            LM8 => 32,
            RTR1 => 4,
            RTR2 => 8,
            RTR3 => 12,
            RTR4 => 16,
        }
    }
    /// Runs through the f32 path (dequantized rows) rather than int8 dot products: plain float
    /// storage, FP8 and LookAtMyQuant's table codes. (NVFP4 takes the int8 kernels: its E2M1
    /// codes doubled, its per-16 scales halved, the tensor-wide factor applied to the sums.)
    pub fn is_float(self) -> bool {
        matches!(
            self,
            GgmlType::F32 | GgmlType::F16 | GgmlType::BF16 | GgmlType::F8E4M3 | GgmlType::I8 | GgmlType::MLX8
        ) || self.is_lamq()
    }
    /// A LookAtMyQuant table-code type ([`GgmlType::LM4`] to [`GgmlType::RTR4`]): its rows decode
    /// only with the matrix's scales and table ([`GgufMatrix::dequantize_rows`]).
    pub fn is_lamq(self) -> bool {
        use GgmlType::*;
        matches!(self, LM4 | LM5 | LM6 | LM8 | RTR1 | RTR2 | RTR3 | RTR4)
    }
    /// Bytes of a row of `n` elements (`n` must be a multiple of the block size).
    pub fn row_bytes(self, n: usize) -> usize {
        n / self.block_size() * self.type_size()
    }
}

impl std::fmt::Display for GgmlType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

/// A `[n_out, n_in]` matrix in a ggml format: rows of `n_in` elements stored as consecutive
/// blocks, `row_bytes` apart. The bytes are owned or borrowed from a mapped GGUF file.
pub struct GgufMatrix {
    pub kind: GgmlType,
    pub data: QBuf<u8>,
    pub n_out: usize,
    pub n_in: usize,
    /// FP8 checkpoints: one scale per block of `rows` x `cols` weights (DeepSeek-style
    /// `weight_scale_inv`, multiplied in).
    pub block_scales: Option<BlockScales>,
    /// Rows interleaved four at a time for the CPU decode kernels ([`repack`]; Q8_0). `row` is
    /// not available then: the dequantizers and unpackers read the rows back.
    pub x4: bool,
}

/// The block scales of an FP8 matrix: scale `(r / rows) * n_in.div_ceil(cols) + c / cols` (see
/// [`BlockScales::get`]) scales weight `(r, c)`.
pub struct BlockScales {
    /// The scales as f32 (empty when `e8m0` holds them).
    pub s: QBuf<f32>,
    /// MXFP8's E8M0 exponent bytes as stored, `2^(e - 127)` (255: NaN), in place of `s`: a
    /// quarter of the memory. Only for FP8 E4M3 matrices, on the CPU kernels and Metal's MXFP8
    /// expert kernels (Inkling-2's CUDA upload expands them; [`e8m0_in_place`]).
    pub e8m0: Option<QBuf<u8>>,
    pub rows: usize,
    pub cols: usize,
}

impl BlockScales {
    /// Scale `i`.
    #[inline(always)]
    pub fn get(&self, i: usize) -> f32 {
        match &self.e8m0 {
            Some(e) => e8m0_to_f32(e[i]),
            None => self.s[i],
        }
    }
    /// The number of scales.
    pub fn len(&self) -> usize {
        self.e8m0.as_ref().map_or(self.s.len(), |e| e.len())
    }
    /// Whether there are none.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Whether MXFP8 matrices keep their E8M0 scale bytes as stored (a quarter of the f32 scales'
/// memory, and mapped from the file instead of copied): always, unless
/// `OXINFER_MXFP8_SCALES=f32` expands them anyway (comparisons). The CPU and Metal kernels decode
/// the bytes; CUDA's FP8 uploads (every model's since December 27, `CudaBackend::upload_fp8`,
/// and Inkling-2's own) expand the bytes of each matrix they copy to the device. (Until
/// December 26 the scales were expanded at load under CUDA: 94 GB of f32 for GLM-5.4's 780 GB
/// MXFP8 release, beside its weights streamed from the file, so a streamed load on a DGX Spark
/// ran out of memory.)
pub fn e8m0_in_place() -> bool {
    std::env::var("OXINFER_MXFP8_SCALES").map_or(true, |v| v != "f32")
}

/// The value of an E8M0 scale byte: `2^(b - 127)` (exact, `2^-127` a subnormal), 255 is NaN.
#[inline(always)]
pub fn e8m0_to_f32(b: u8) -> f32 {
    match b {
        255 => f32::NAN,
        0 => f32::from_bits(0x0040_0000),
        _ => f32::from_bits((b as u32) << 23),
    }
}

/// The value of an FP8 E4M3 (`float8_e4m3fn`: no infinities, 0x7f / 0xff are NaN) byte.
pub fn e4m3_to_f32(b: u8) -> f32 {
    let sign = if b & 0x80 != 0 { -1.0 } else { 1.0 };
    let (e, m) = ((b >> 3) & 0xF, b & 7);
    if e == 0xF && m == 7 {
        return f32::NAN;
    }
    let v = if e == 0 {
        m as f32 / 8.0 * (2f32).powi(-6)
    } else {
        (1.0 + m as f32 / 8.0) * (2f32).powi(e as i32 - 7)
    };
    sign * v
}

/// [`e4m3_to_f32`] of every byte value.
fn e4m3_table() -> &'static [f32; 256] {
    static T: std::sync::OnceLock<[f32; 256]> = std::sync::OnceLock::new();
    T.get_or_init(|| std::array::from_fn(|i| e4m3_to_f32(i as u8)))
}

/// `out[i] = e4m3_to_f32(src[i]) * s` computed from the bits (the values of the table), in a
/// form that vectorizes: the rows of an FP8 matrix are converted on every pass over them.
#[inline(always)]
fn e4m3_scaled_body(src: &[u8], s: f32, out: &mut [f32]) {
    for (o, &b) in out.iter_mut().zip(src) {
        let b = b as u32;
        let (e, m) = ((b >> 3) & 0xF, b & 7);
        // (1 + m / 8) * 2^(e - 7), or m / 8 * 2^-6 for the subnormals (e = 0).
        let normal = ((e + 120) << 23) | (m << 20);
        let subnormal = (m as i32 as f32 * (1.0 / 512.0)).to_bits();
        let magnitude = if e == 0 { subnormal } else { normal };
        let magnitude = if b & 0x7F == 0x7F { 0x7FC0_0000 } else { magnitude };
        *o = f32::from_bits(magnitude | ((b & 0x80) << 24)) * s;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn e4m3_scaled_avx2(src: &[u8], s: f32, out: &mut [f32]) {
    e4m3_scaled_body(src, s, out)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
unsafe fn e4m3_scaled_avx512(src: &[u8], s: f32, out: &mut [f32]) {
    e4m3_scaled_body(src, s, out)
}

/// [`e4m3_scaled_body`] compiled for the widest vectors this CPU has.
fn e4m3_scaled_fn() -> fn(&[u8], f32, &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: each is called only when its features were detected.
        if is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512bw") && is_x86_feature_detected!("avx512vl") {
            return |src, s, out| unsafe { e4m3_scaled_avx512(src, s, out) };
        }
        if is_x86_feature_detected!("avx2") {
            return |src, s, out| unsafe { e4m3_scaled_avx2(src, s, out) };
        }
    }
    e4m3_scaled_body
}

impl GgufMatrix {
    /// An FP8 E4M3 matrix (`n_out` rows of `n_in` bytes) with its block scales (`[n_out /
    /// block.0, n_in / block.1]`, rounded up).
    pub fn fp8(data: QBuf<u8>, scales: QBuf<f32>, n_out: usize, n_in: usize, block: (usize, usize)) -> Result<Self> {
        let want = n_out.div_ceil(block.0) * n_in.div_ceil(block.1);
        if scales.len() != want {
            bail!(
                "FP8 [{n_out}, {n_in}] with {:?} blocks needs {want} scales, got {}",
                block,
                scales.len()
            );
        }
        let mut m = Self::new(GgmlType::F8E4M3, data, n_out, n_in)?;
        m.block_scales = Some(BlockScales {
            s: scales,
            e8m0: None,
            rows: block.0,
            cols: block.1,
        });
        Ok(m)
    }

    /// [`Self::fp8`] with E8M0 exponent bytes for scales (MXFP8), kept as they are: decoded as
    /// the CPU kernels read them, with the same values as their f32 expansion.
    pub fn fp8_e8m0(data: QBuf<u8>, scales: QBuf<u8>, n_out: usize, n_in: usize, block: (usize, usize)) -> Result<Self> {
        let want = n_out.div_ceil(block.0) * n_in.div_ceil(block.1);
        if scales.len() != want {
            bail!(
                "FP8 [{n_out}, {n_in}] with {:?} blocks needs {want} scales, got {}",
                block,
                scales.len()
            );
        }
        let mut m = Self::new(GgmlType::F8E4M3, data, n_out, n_in)?;
        m.block_scales = Some(BlockScales {
            s: crate::quant::PageVec::<f32>::zeroed(0).into(),
            e8m0: Some(scales),
            rows: block.0,
            cols: block.1,
        });
        Ok(m)
    }

    /// An int8 matrix (`n_out` rows of `n_in` bytes) with one scale per row (`scales.len() ==
    /// n_out`) or one for the whole matrix.
    pub fn i8(data: QBuf<u8>, scales: QBuf<f32>, n_out: usize, n_in: usize) -> Result<Self> {
        let rows = match scales.len() {
            1 => n_out,
            l if l == n_out => 1,
            l => bail!("int8 [{n_out}, {n_in}]: {l} scales (expected 1 or {n_out})"),
        };
        let mut m = Self::new(GgmlType::I8, data, n_out, n_in)?;
        m.block_scales = Some(BlockScales {
            s: scales,
            e8m0: None,
            rows,
            cols: n_in,
        });
        Ok(m)
    }

    /// Wraps `data` (`n_out` rows of `kind.row_bytes(n_in)` bytes). Rows must hold whole blocks,
    /// and quantized formats need `n_in` to be a multiple of 32 (the activation block).
    pub fn new(kind: GgmlType, data: QBuf<u8>, n_out: usize, n_in: usize) -> Result<Self> {
        if !n_in.is_multiple_of(kind.block_size()) {
            bail!("{kind} row length {n_in} is not a multiple of the block size {}", kind.block_size());
        }
        if !kind.is_float() && !n_in.is_multiple_of(QBLOCK) {
            bail!("{kind} row length {n_in} is not a multiple of {QBLOCK}");
        }
        let want = n_out * kind.row_bytes(n_in);
        if data.len() != want {
            bail!("{kind} [{n_out}, {n_in}] needs {want} bytes, got {}", data.len());
        }
        Ok(Self {
            kind,
            data,
            n_out,
            n_in,
            block_scales: None,
            x4: false,
        })
    }

    /// Wraps `data`, a matrix already interleaved four rows at a time ([`repack`]).
    pub fn interleaved(kind: GgmlType, data: QBuf<u8>, n_out: usize, n_in: usize) -> Result<Self> {
        if !can_interleave(kind, n_out, n_in) {
            bail!("a {kind} [{n_out}, {n_in}] matrix cannot be interleaved");
        }
        let mut m = Self::new(kind, data, n_out, n_in)?;
        m.x4 = true;
        Ok(m)
    }

    /// [`Self::interleaved`] over borrowed bytes.
    ///
    /// # Safety
    /// As [`Self::borrowed`].
    pub unsafe fn borrowed_interleaved(kind: GgmlType, bytes: &[u8], n_out: usize, n_in: usize) -> Result<Self> {
        Self::interleaved(kind, unsafe { QBuf::borrowed(bytes) }, n_out, n_in)
    }

    /// An owned copy of `self` with its rows interleaved (when [`can_interleave`]; else plain).
    pub fn to_interleaved(&self) -> Result<Self> {
        let mut v = PageVec::<u8>::zeroed(self.data.len());
        v.copy_from_slice(&self.data);
        if self.x4 || !can_interleave(self.kind, self.n_out, self.n_in) || self.block_scales.is_some() {
            let mut m = Self::new(self.kind, v.into(), self.n_out, self.n_in)?;
            m.x4 = self.x4;
            return Ok(m);
        }
        repack::interleave_in_place(self.kind, &mut v, self.n_in);
        Self::interleaved(self.kind, v.into(), self.n_out, self.n_in)
    }

    /// Row `r` in the file's layout, also for an interleaved matrix (copied out then).
    pub fn plain_row(&self, r: usize) -> std::borrow::Cow<'_, [u8]> {
        if !self.x4 {
            return std::borrow::Cow::Borrowed(self.row(r));
        }
        let rb = self.row_bytes();
        let mut v = vec![0u8; rb];
        repack::plain_blocks(self.kind, &self.data, rb, r, 0, self.n_in / self.kind.block_size(), &mut v);
        std::borrow::Cow::Owned(v)
    }

    /// Borrows the raw tensor bytes without copying (e.g. from a mapped GGUF file).
    ///
    /// # Safety
    /// `bytes` must stay valid and unmodified for as long as the matrix is used.
    pub unsafe fn borrowed(kind: GgmlType, bytes: &[u8], n_out: usize, n_in: usize) -> Result<Self> {
        Self::new(kind, unsafe { QBuf::borrowed(bytes) }, n_out, n_in)
    }

    /// Copies the raw tensor bytes into an owned, page-aligned buffer.
    pub fn from_bytes(kind: GgmlType, bytes: &[u8], n_out: usize, n_in: usize) -> Result<Self> {
        let mut v = PageVec::<u8>::zeroed(bytes.len());
        v.copy_from_slice(bytes);
        Self::new(kind, v.into(), n_out, n_in)
    }

    pub fn row_bytes(&self) -> usize {
        self.kind.row_bytes(self.n_in)
    }
    /// Row `r`'s bytes (not for an interleaved matrix: see [`Self::plain_row`]).
    pub fn row(&self, r: usize) -> &[u8] {
        assert!(!self.x4, "row of an interleaved matrix");
        let rb = self.row_bytes();
        &self.data[r * rb..(r + 1) * rb]
    }
    pub fn bytes(&self) -> usize {
        self.data.len()
    }
    /// Dequantizes rows `r0..r1` into `out` (f32 row-major, `(r1 - r0) * n_in`); the same values
    /// as `dequantize_row`, through NEON or AVX2 where available.
    pub fn dequantize_rows(&self, r0: usize, r1: usize, out: &mut [f32]) {
        let n = self.n_in;
        if self.x4 {
            return self.dequantize_x4(r0, r1, 0, n, out);
        }
        if self.kind.is_lamq() {
            self.dequantize_lamq(r0, r1, 0, n, out);
            return;
        }
        if self.block_scales.is_some() || self.kind == GgmlType::I8 {
            self.dequantize_scaled(r0, r1, 0, n, out);
            return;
        }
        for (i, r) in (r0..r1).enumerate() {
            self.dequant_bytes(self.row(r), &mut out[i * n..(i + 1) * n]);
        }
    }

    /// Apply each external scale to its part of a tile, including
    /// partial groups at either end. FP8 widens and scales in one pass.
    fn dequantize_scaled(&self, r0: usize, r1: usize, k0: usize, k1: usize, out: &mut [f32]) {
        let n = k1 - k0;
        if self.kind == GgmlType::I8 {
            for (i, r) in (r0..r1).enumerate() {
                let s = self.block_scales.as_ref().map_or(1.0, |bs| bs.get(r / bs.rows));
                for (o, &q) in out[i * n..(i + 1) * n].iter_mut().zip(&self.row(r)[k0..k1]) {
                    *o = q as i8 as f32 * s;
                }
            }
            return;
        }
        let bs = self.block_scales.as_ref().expect("scaled matrix");
        let ncb = self.n_in.div_ceil(bs.cols);
        let bytes = self.kind.row_bytes(k0)..self.kind.row_bytes(k1);
        let scaled = (self.kind == GgmlType::F8E4M3).then(e4m3_scaled_fn);
        let first = bs.cols - k0 % bs.cols;
        for (i, r) in (r0..r1).enumerate() {
            let src = &self.row(r)[bytes.clone()];
            let dst = &mut out[i * n..(i + 1) * n];
            if scaled.is_none() {
                self.dequant_bytes(src, dst);
            }
            let mut b = (r / bs.rows) * ncb + k0 / bs.cols;
            let mut start = 0;
            while start < n {
                let width = if start == 0 { first } else { bs.cols };
                let end = start + width.min(n - start);
                let s = bs.get(b);
                if let Some(f) = scaled {
                    f(&src[start..end], s, &mut dst[start..end]);
                } else {
                    // A scale on top of what the kind already decodes
                    // (NVFP4's tensor-wide factor, for example).
                    dst[start..end].iter_mut().for_each(|v| *v *= s);
                }
                start = end;
                b += 1;
            }
        }
    }

    fn dequantize_lamq(&self, r0: usize, r1: usize, k0: usize, k1: usize, out: &mut [f32]) {
        let bs = self
            .block_scales
            .as_ref()
            .expect("a LookAtMyQuant matrix without its scales and table");
        let (sc, lut) = bs.s.split_at(self.n_out);
        let n = k1 - k0;
        // Keep the high bytes of a reverse trellis so its first
        // window can overlap the previous tile (see decode_columns).
        let bytes = if crate::lamq::is_trellis(self.kind) {
            self.kind.row_bytes(self.n_in - k1)..self.row_bytes()
        } else {
            self.kind.row_bytes(k0)..self.kind.row_bytes(k1)
        };
        for (i, r) in (r0..r1).enumerate() {
            crate::lamq::decode_columns(self.kind, &self.row(r)[bytes.clone()], sc[r], lut, &mut out[i * n..(i + 1) * n]);
        }
    }

    /// Whole blocks of a row (`src`) into their `o.len()` elements, through NEON or AVX2 where
    /// available. Any external block scales are applied by the caller after expansion.
    fn dequant_bytes(&self, src: &[u8], o: &mut [f32]) {
        #[cfg(target_arch = "aarch64")]
        // SAFETY: `src` holds `o.len()` elements of `kind` and `o` has room for them.
        if unsafe { neon::dequant_row(self.kind, src.as_ptr(), o.len(), o.as_mut_ptr()) } {
            return;
        }
        #[cfg(target_arch = "x86_64")]
        // SAFETY: AVX2 was detected; `src` holds `o.len()` elements of `kind` and `o` has room.
        if crate::kernels::simd::avx2() && unsafe { avx2::dequant_row(self.kind, src, o.len(), o.as_mut_ptr()) } {
            return;
        }
        dequantize_row(self.kind, src, o);
    }

    /// Expand complete groups directly where supported, even within column
    /// tiles. Read single rows for partial groups and other formats.
    fn dequantize_x4(&self, r0: usize, r1: usize, k0: usize, k1: usize, out: &mut [f32]) {
        let (bs, ts) = (self.kind.block_size(), self.kind.type_size());
        let (n, rb) = (k1 - k0, self.row_bytes());
        let mut v = Vec::new();
        let mut r = r0;
        while r < r1 {
            let o = &mut out[(r - r0) * n..];
            #[cfg(target_arch = "aarch64")]
            if r.is_multiple_of(4) && r1 - r >= 4 {
                let g = &self.data[rb * r + 4 * (k0 / bs) * ts..][..4 * (n / bs) * ts];
                // SAFETY: g covers every block of the tile in four rows, and
                // the destination slice holds their four complete expansions.
                if unsafe { neon::dequant_group_x4(self.kind, g.as_ptr(), n, o[..4 * n].as_mut_ptr()) } {
                    r += 4;
                    continue;
                }
            }
            v.resize(n / bs * ts, 0);
            repack::plain_blocks(self.kind, &self.data, rb, r, k0 / bs, k1 / bs, &mut v);
            self.dequant_bytes(&v, &mut o[..n]);
            r += 1;
        }
    }

    /// Columns `k0..k1` of rows `r0..r1` into `out` (f32 row-major, `(r1 - r0) * (k1 - k0)`),
    /// the values [`Self::dequantize_rows`] gives there; false (nothing written) when the
    /// columns do not fall on block boundaries or the matrix has unsupported block scales.
    pub fn dequantize_block(&self, r0: usize, r1: usize, k0: usize, k1: usize, out: &mut [f32]) -> bool {
        let (bs, ts) = (self.kind.block_size(), self.kind.type_size());
        if !k0.is_multiple_of(bs) || !k1.is_multiple_of(bs) || k1 > self.n_in || k0 >= k1 {
            return false;
        }
        if self.kind.is_lamq() {
            if self.block_scales.is_none() {
                return false;
            }
            self.dequantize_lamq(r0, r1, k0, k1, out);
            return true;
        }
        if self.block_scales.is_some() || self.kind == GgmlType::I8 {
            if self.x4 {
                return false;
            }
            self.dequantize_scaled(r0, r1, k0, k1, out);
            return true;
        }
        if self.kind == GgmlType::F8E4M3 {
            return false;
        }
        let n = k1 - k0;
        if self.x4 {
            self.dequantize_x4(r0, r1, k0, k1, out);
            return true;
        }
        for (i, r) in (r0..r1).enumerate() {
            self.dequant_bytes(&self.row(r)[k0 / bs * ts..k1 / bs * ts], &mut out[i * n..(i + 1) * n]);
        }
        true
    }
}

#[inline(always)]
fn f16at(b: &[u8], i: usize) -> f32 {
    f16_to_f32(u16::from_le_bytes([b[i], b[i + 1]]))
}
/// Half the value of an E8M0 scale byte, `2^(e - 128)` (ggml's `GGML_E8M0_TO_FP32_HALF`; the
/// MXFP4 values are stored doubled).
#[inline(always)]
pub(crate) const fn e8m0_half(e: u8) -> f32 {
    if e < 2 {
        f32::from_bits(0x0020_0000 << e)
    } else {
        f32::from_bits((e as u32 - 1) << 23)
    }
}

/// [`ue4m3_half`] of every byte.
pub(crate) fn ue4m3_half_table() -> &'static [f32; 256] {
    static T: std::sync::OnceLock<[f32; 256]> = std::sync::OnceLock::new();
    T.get_or_init(|| std::array::from_fn(|i| ue4m3_half(i as u8)))
}

/// Half the value of an unsigned E4M3 scale byte (ggml's `ggml_ue4m3_to_fp32`: NVFP4's values are
/// stored doubled; 0 and 0x7f decode to 0).
#[inline(always)]
pub(crate) fn ue4m3_half(x: u8) -> f32 {
    if x == 0 || x == 0x7F {
        return 0.0;
    }
    let (e, m) = ((x >> 3) & 0xF, (x & 7) as f32);
    let raw = if e == 0 {
        m * (2f32).powi(-9)
    } else {
        (1.0 + m / 8.0) * (2f32).powi(e as i32 - 7)
    };
    raw * 0.5
}
#[inline(always)]
fn u16at(b: &[u8], i: usize) -> u16 {
    u16::from_le_bytes([b[i], b[i + 1]])
}
#[inline(always)]
fn u32at(b: &[u8], i: usize) -> u32 {
    u32::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]])
}

/// Scale and min `j` (0..8) of a Q4_K / Q5_K block (`get_scale_min_k4`).
#[inline(always)]
fn scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        ((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4), (q[j + 4] >> 4) | ((q[j] >> 6) << 4))
    }
}

/// The 16 signed 6-bit scales of a Q3_K block, unpacked from its 12 bytes (still offset by 32).
#[inline(always)]
fn q3k_scales(s: &[u8]) -> [i8; 16] {
    const KMASK1: u32 = 0x0303_0303;
    const KMASK2: u32 = 0x0f0f_0f0f;
    let a = [u32at(s, 0), u32at(s, 4), u32at(s, 8)];
    let tmp = a[2];
    let aux = [
        (a[0] & KMASK2) | ((tmp & KMASK1) << 4),
        (a[1] & KMASK2) | (((tmp >> 2) & KMASK1) << 4),
        ((a[0] >> 4) & KMASK2) | (((tmp >> 4) & KMASK1) << 4),
        ((a[1] >> 4) & KMASK2) | (((tmp >> 6) & KMASK1) << 4),
    ];
    let mut out = [0i8; 16];
    for (i, w) in aux.iter().enumerate() {
        for (j, b) in w.to_le_bytes().into_iter().enumerate() {
            out[i * 4 + j] = b as i8;
        }
    }
    out
}

#[inline(always)]
fn grid8(g: u64, j: usize) -> u8 {
    (g >> (8 * j)) as u8
}
#[inline(always)]
fn grid4(g: u32, j: usize) -> u8 {
    (g >> (8 * j)) as u8
}

/// The 6-bit scale of IQ4_XS sub-block `ib`, offset by 32.
#[inline(always)]
fn iq4xs_scale(b: &[u8], ib: usize) -> i32 {
    let sh = u16at(b, 2);
    (((b[4 + ib / 2] >> (4 * (ib % 2))) & 0xF) as i32 | ((((sh >> (2 * ib)) & 3) as i32) << 4)) - 32
}

/// The five base-3 digits (0, 1, 2; least significant last) of a TQ1_0 byte: digit `n` is
/// `((b * 3^n mod 256) * 3) >> 8`, ggml's fixed-point reading of `b / 256` as a base-3 fraction.
const TRITS: [[i8; 5]; 256] = {
    let mut t = [[0i8; 5]; 256];
    let mut b = 0;
    while b < 256 {
        let (mut n, mut p) = (0, 1u32);
        while n < 5 {
            let q = (b as u32 * p) & 0xFF;
            t[b][n] = ((q * 3) >> 8) as i8 - 1;
            p *= 3;
            n += 1;
        }
        b += 1;
    }
    t
};

/// One block of a 1-bit / ternary format as int8 values (`kind.block_size()` of them, in `-1..=2`)
/// and the block's scale: element `i` is `q[i] * scale`.
///
/// TQ1_0 and PTQ1_0 store five trits per byte, in runs of bytes whose digits are laid out
/// digit-major (digit `n` of byte `m` of a run of `c` bytes is element `n * c + m`): runs of 32
/// and 16 bytes for TQ1_0's 48, of 16 and 8 for PTQ1_0's 24; the remaining 16 (8) elements are
/// four trits per byte of `qh`, digit-major as well.
fn low_bit_i8(kind: GgmlType, b: &[u8], q: &mut [i8]) -> f32 {
    use GgmlType::*;
    let two_bit = |qs: &[u8], q: &mut [i8]| {
        for (j, v) in q.iter_mut().enumerate() {
            *v = ((qs[j / 4] >> (2 * (j % 4))) & 3) as i8 - 1;
        }
    };
    let trits = |qs: &[u8], runs: &[usize], qh: &[u8], q: &mut [i8]| {
        let (mut at, mut o) = (0, 0);
        for &c in runs {
            for n in 0..5 {
                for m in 0..c {
                    q[o + n * c + m] = TRITS[qs[at + m] as usize][n];
                }
            }
            at += c;
            o += 5 * c;
        }
        for n in 0..4 {
            for (h, &v) in qh.iter().enumerate() {
                q[o + n * qh.len() + h] = TRITS[v as usize][n];
            }
        }
    };
    match kind {
        Q1_0 => {
            for (j, v) in q.iter_mut().enumerate() {
                *v = if b[2 + j / 8] >> (j % 8) & 1 != 0 { 1 } else { -1 };
            }
            f16at(b, 0)
        }
        Q2_0 | PQ2_0 => {
            two_bit(&b[2..], q);
            f16at(b, 0)
        }
        TQ2_0 => {
            // Two runs of 32 bytes, field-major: field `l` of byte `m` is element `32 * l + m`.
            for (j, v) in q.iter_mut().enumerate() {
                let (run, l, m) = (j / 128, (j % 128) / 32, j % 32);
                *v = ((b[32 * run + m] >> (2 * l)) & 3) as i8 - 1;
            }
            f16at(b, 64)
        }
        TQ1_0 => {
            trits(&b[..48], &[32, 16], &b[48..52], q);
            f16at(b, 52)
        }
        PTQ1_0 => {
            trits(&b[..24], &[16, 8], &b[24..26], q);
            f16at(b, 26)
        }
        _ => unreachable!("{kind} is not a low-bit type"),
    }
}

/// Dequantizes one row (`out.len()` elements) of `kind` from its raw bytes.
pub fn dequantize_row(kind: GgmlType, src: &[u8], out: &mut [f32]) {
    use GgmlType::*;
    let n = out.len();
    assert_eq!(src.len(), kind.row_bytes(n), "{kind}: {} bytes for {n} elements", src.len());
    match kind {
        F32 => {
            for (o, c) in out.iter_mut().zip(src.as_chunks::<4>().0) {
                *o = f32::from_le_bytes(*c);
            }
            return;
        }
        F16 => {
            for (o, c) in out.iter_mut().zip(src.as_chunks::<2>().0) {
                *o = f16_to_f32(u16::from_le_bytes(*c));
            }
            return;
        }
        BF16 => {
            for (o, c) in out.iter_mut().zip(src.as_chunks::<2>().0) {
                *o = bf16_to_f32(u16::from_le_bytes(*c));
            }
            return;
        }
        MLX8 => {
            // Match the ordinary BF16 expansion. The fixed group length lets
            // LLVM vectorize this hot path of the load-time device check.
            for (b, y) in src.as_chunks::<68>().0.iter().zip(out.as_chunks_mut::<64>().0) {
                let d = bf16_to_f32(u16::from_le_bytes([b[0], b[1]]));
                let m = bf16_to_f32(u16::from_le_bytes([b[2], b[3]]));
                for (v, &code) in y.iter_mut().zip(&b[4..]) {
                    let bits = (d * code as f32 + m).to_bits();
                    let rounded = bits.wrapping_add(0x7fff + ((bits >> 16) & 1));
                    let nan = (bits & 0x7fff_ffff) > 0x7f80_0000;
                    *v = f32::from_bits((if nan { bits | 0x40_0000 } else { rounded }) & 0xffff_0000);
                }
            }
            return;
        }
        // Unscaled, as F8E4M3 below.
        I8 => {
            for (o, &b) in out.iter_mut().zip(src) {
                *o = b as i8 as f32;
            }
            return;
        }
        // Unscaled (the block scales belong to the matrix, see `GgufMatrix::dequantize_rows`).
        F8E4M3 => {
            let lut = e4m3_table();
            for (o, &b) in out.iter_mut().zip(src) {
                *o = lut[b as usize];
            }
            return;
        }
        // The table indices themselves: the table and the row scales belong to the matrix.
        k if k.is_lamq() => {
            crate::lamq::codes_row(k, src, out);
            return;
        }
        _ => {}
    }
    let (bs, ts) = (kind.block_size(), kind.type_size());
    for (b, y) in src.chunks_exact(ts).zip(out.chunks_exact_mut(bs)) {
        match kind {
            Q4_0 => {
                let d = f16at(b, 0);
                for j in 0..16 {
                    y[j] = ((b[2 + j] & 0xF) as i32 - 8) as f32 * d;
                    y[j + 16] = ((b[2 + j] >> 4) as i32 - 8) as f32 * d;
                }
            }
            Q4_1 => {
                let (d, m) = (f16at(b, 0), f16at(b, 2));
                for j in 0..16 {
                    y[j] = (b[4 + j] & 0xF) as f32 * d + m;
                    y[j + 16] = (b[4 + j] >> 4) as f32 * d + m;
                }
            }
            Q5_0 => {
                let d = f16at(b, 0);
                let qh = u32at(b, 2);
                for j in 0..16 {
                    let h0 = (((qh >> j) << 4) & 0x10) as u8;
                    let h1 = ((qh >> (j + 12)) & 0x10) as u8;
                    y[j] = (((b[6 + j] & 0xF) | h0) as i32 - 16) as f32 * d;
                    y[j + 16] = (((b[6 + j] >> 4) | h1) as i32 - 16) as f32 * d;
                }
            }
            Q5_1 => {
                let (d, m) = (f16at(b, 0), f16at(b, 2));
                let qh = u32at(b, 4);
                for j in 0..16 {
                    let h0 = (((qh >> j) << 4) & 0x10) as u8;
                    let h1 = ((qh >> (j + 12)) & 0x10) as u8;
                    y[j] = ((b[8 + j] & 0xF) | h0) as f32 * d + m;
                    y[j + 16] = ((b[8 + j] >> 4) | h1) as f32 * d + m;
                }
            }
            Q8_0 => {
                let d = f16at(b, 0);
                for j in 0..32 {
                    y[j] = (b[2 + j] as i8) as f32 * d;
                }
            }
            Q2_K => {
                let (d, min) = (f16at(b, 80), f16at(b, 82));
                let (sc, qs) = (&b[0..16], &b[16..80]);
                for n in 0..2 {
                    let q = &qs[32 * n..32 * n + 32];
                    for j in 0..4 {
                        for h in 0..2 {
                            let s = sc[8 * n + 2 * j + h];
                            let (dl, ml) = (d * (s & 0xF) as f32, min * (s >> 4) as f32);
                            let o = &mut y[128 * n + 32 * j + 16 * h..][..16];
                            for l in 0..16 {
                                o[l] = dl * ((q[16 * h + l] >> (2 * j)) & 3) as f32 - ml;
                            }
                        }
                    }
                }
            }
            Q3_K => {
                let d = f16at(b, 108);
                let (hm, qs) = (&b[0..32], &b[32..96]);
                let sc = q3k_scales(&b[96..108]);
                for n in 0..2 {
                    let q = &qs[32 * n..32 * n + 32];
                    for j in 0..4 {
                        let m = 1u8 << (4 * n + j);
                        for h in 0..2 {
                            let dl = d * (sc[8 * n + 2 * j + h] as i32 - 32) as f32;
                            let o = &mut y[128 * n + 32 * j + 16 * h..][..16];
                            for l in 0..16 {
                                let i = 16 * h + l;
                                let v = ((q[i] >> (2 * j)) & 3) as i32 - if hm[i] & m != 0 { 0 } else { 4 };
                                o[l] = dl * v as f32;
                            }
                        }
                    }
                }
            }
            Q4_K | Q5_K => {
                let (d, min) = (f16at(b, 0), f16at(b, 2));
                let sc = &b[4..16];
                let (qh, qs) = if kind == Q5_K {
                    (&b[16..48], &b[48..176])
                } else {
                    (&b[0..0], &b[16..144])
                };
                for j in 0..4 {
                    let q = &qs[32 * j..32 * j + 32];
                    for h in 0..2 {
                        let (s, m) = scale_min_k4(2 * j + h, sc);
                        let (d1, m1) = (d * s as f32, min * m as f32);
                        let o = &mut y[64 * j + 32 * h..][..32];
                        for l in 0..32 {
                            let mut v = (q[l] >> (4 * h)) & 0xF;
                            if kind == Q5_K && qh[l] & (1 << (2 * j + h)) != 0 {
                                v += 16;
                            }
                            o[l] = d1 * v as f32 - m1;
                        }
                    }
                }
            }
            Q6_K => {
                let d = f16at(b, 208);
                for n in 0..2 {
                    let ql = &b[64 * n..64 * n + 64];
                    let qh = &b[128 + 32 * n..128 + 32 * n + 32];
                    let sc = &b[192 + 8 * n..192 + 8 * n + 8];
                    let o = &mut y[128 * n..128 * n + 128];
                    for l in 0..32 {
                        let is = l / 16;
                        let q1 = ((ql[l] & 0xF) | ((qh[l] & 3) << 4)) as i32 - 32;
                        let q2 = ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) as i32 - 32;
                        let q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i32 - 32;
                        let q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i32 - 32;
                        o[l] = d * (sc[is] as i8) as f32 * q1 as f32;
                        o[l + 32] = d * (sc[is + 2] as i8) as f32 * q2 as f32;
                        o[l + 64] = d * (sc[is + 4] as i8) as f32 * q3 as f32;
                        o[l + 96] = d * (sc[is + 6] as i8) as f32 * q4 as f32;
                    }
                }
            }
            IQ2_XXS => {
                let d = f16at(b, 0);
                for ib in 0..8 {
                    let (a0, a1) = (u32at(b, 2 + 8 * ib), u32at(b, 6 + 8 * ib));
                    let db = d * (0.5 + (a1 >> 28) as f32) * 0.25;
                    for l in 0..4 {
                        let g = IQ2XXS_GRID[((a0 >> (8 * l)) & 255) as usize];
                        let signs = KSIGNS_IQ2XS[((a1 >> (7 * l)) & 127) as usize];
                        for j in 0..8 {
                            y[32 * ib + 8 * l + j] = db * grid8(g, j) as f32 * if signs & (1 << j) != 0 { -1.0 } else { 1.0 };
                        }
                    }
                }
            }
            IQ2_XS => {
                let d = f16at(b, 0);
                for ib in 0..8 {
                    let s = b[66 + ib];
                    let db = [d * (0.5 + (s & 0xF) as f32) * 0.25, d * (0.5 + (s >> 4) as f32) * 0.25];
                    for l in 0..4 {
                        let q = u16at(b, 2 + 2 * (4 * ib + l));
                        let g = IQ2XS_GRID[(q & 511) as usize];
                        let signs = KSIGNS_IQ2XS[(q >> 9) as usize];
                        for j in 0..8 {
                            y[32 * ib + 8 * l + j] = db[l / 2] * grid8(g, j) as f32 * if signs & (1 << j) != 0 { -1.0 } else { 1.0 };
                        }
                    }
                }
            }
            IQ2_S => {
                let d = f16at(b, 0);
                let (qs, signs, qh, scales) = (&b[2..34], &b[34..66], &b[66..74], &b[74..82]);
                for ib in 0..8 {
                    let s = scales[ib];
                    let db = [d * (0.5 + (s & 0xF) as f32) * 0.25, d * (0.5 + (s >> 4) as f32) * 0.25];
                    for l in 0..4 {
                        let idx = qs[4 * ib + l] as usize | (((qh[ib] as usize) << (8 - 2 * l)) & 0x300);
                        let g = IQ2S_GRID[idx];
                        let sg = signs[4 * ib + l];
                        for j in 0..8 {
                            y[32 * ib + 8 * l + j] = db[l / 2] * grid8(g, j) as f32 * if sg & (1 << j) != 0 { -1.0 } else { 1.0 };
                        }
                    }
                }
            }
            IQ3_XXS => {
                let d = f16at(b, 0);
                let (qs, ss) = (&b[2..66], &b[66..98]);
                for ib in 0..8 {
                    let aux = u32at(ss, 4 * ib);
                    let db = d * (0.5 + (aux >> 28) as f32) * 0.5;
                    for l in 0..4 {
                        let signs = KSIGNS_IQ2XS[((aux >> (7 * l)) & 127) as usize];
                        let g1 = IQ3XXS_GRID[qs[8 * ib + 2 * l] as usize];
                        let g2 = IQ3XXS_GRID[qs[8 * ib + 2 * l + 1] as usize];
                        let o = &mut y[32 * ib + 8 * l..][..8];
                        for j in 0..4 {
                            o[j] = db * grid4(g1, j) as f32 * if signs & (1 << j) != 0 { -1.0 } else { 1.0 };
                            o[j + 4] = db * grid4(g2, j) as f32 * if signs & (1 << (j + 4)) != 0 { -1.0 } else { 1.0 };
                        }
                    }
                }
            }
            IQ3_S => {
                let d = f16at(b, 0);
                let (qs, qh, signs, scales) = (&b[2..66], &b[66..74], &b[74..106], &b[106..110]);
                for ib in 0..8 {
                    let s = scales[ib / 2] >> (4 * (ib % 2));
                    let db = d * (1 + 2 * (s & 0xF) as i32) as f32;
                    let h = qh[ib] as usize;
                    for l in 0..4 {
                        let g1 = IQ3S_GRID[qs[8 * ib + 2 * l] as usize | ((h << (8 - 2 * l)) & 256)];
                        let g2 = IQ3S_GRID[qs[8 * ib + 2 * l + 1] as usize | ((h << (7 - 2 * l)) & 256)];
                        let sg = signs[4 * ib + l];
                        let o = &mut y[32 * ib + 8 * l..][..8];
                        for j in 0..4 {
                            o[j] = db * grid4(g1, j) as f32 * if sg & (1 << j) != 0 { -1.0 } else { 1.0 };
                            o[j + 4] = db * grid4(g2, j) as f32 * if sg & (1 << (j + 4)) != 0 { -1.0 } else { 1.0 };
                        }
                    }
                }
            }
            IQ1_S => {
                let d = f16at(b, 0);
                for ib in 0..8 {
                    let qh = u16at(b, 34 + 2 * ib);
                    let dl = d * (2 * ((qh >> 12) & 7) + 1) as f32;
                    let delta = if qh & 0x8000 != 0 { -0.125 } else { 0.125 };
                    for l in 0..4 {
                        let g = IQ1S_GRID[b[2 + 4 * ib + l] as usize | ((((qh >> (3 * l)) & 7) as usize) << 8)];
                        for j in 0..8 {
                            y[32 * ib + 8 * l + j] = dl * (grid8(g, j) as i8 as f32 + delta);
                        }
                    }
                }
            }
            IQ1_M => {
                let (qs, qh) = (&b[0..32], &b[32..48]);
                let sc = [u16at(b, 48), u16at(b, 50), u16at(b, 52), u16at(b, 54)];
                let d = f16_to_f32((sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000));
                for ib in 0..8 {
                    let s = sc[ib / 2] >> (6 * (ib % 2));
                    let dl = [d * (2 * (s & 7) + 1) as f32, d * (2 * ((s >> 3) & 7) + 1) as f32];
                    let (h0, h1) = (qh[2 * ib] as usize, qh[2 * ib + 1] as usize);
                    let q = &qs[4 * ib..4 * ib + 4];
                    let idx = [
                        q[0] as usize | ((h0 << 8) & 0x700),
                        q[1] as usize | ((h0 << 4) & 0x700),
                        q[2] as usize | ((h1 << 8) & 0x700),
                        q[3] as usize | ((h1 << 4) & 0x700),
                    ];
                    let dm = |h: usize, bit: usize| if h & bit != 0 { -0.125 } else { 0.125 };
                    let delta = [dm(h0, 0x08), dm(h0, 0x80), dm(h1, 0x08), dm(h1, 0x80)];
                    for l in 0..4 {
                        let g = IQ1S_GRID[idx[l]];
                        for j in 0..8 {
                            y[32 * ib + 8 * l + j] = dl[l / 2] * (grid8(g, j) as i8 as f32 + delta[l]);
                        }
                    }
                }
            }
            IQ4_NL => {
                let d = f16at(b, 0);
                for j in 0..16 {
                    y[j] = d * KVALUES_IQ4NL[(b[2 + j] & 0xF) as usize] as f32;
                    y[j + 16] = d * KVALUES_IQ4NL[(b[2 + j] >> 4) as usize] as f32;
                }
            }
            MXFP4 => {
                let d = e8m0_half(b[0]);
                for j in 0..16 {
                    y[j] = d * KVALUES_MXFP4[(b[1 + j] & 0xF) as usize] as f32;
                    y[j + 16] = d * KVALUES_MXFP4[(b[1 + j] >> 4) as usize] as f32;
                }
            }
            TQ1_0 | TQ2_0 | Q1_0 | Q2_0 | PQ2_0 | PTQ1_0 => {
                let mut q = [0i8; QK_K];
                let d = low_bit_i8(kind, b, &mut q[..y.len()]);
                for (o, &v) in y.iter_mut().zip(&q) {
                    *o = v as f32 * d;
                }
            }
            NVFP4 => {
                // Four sub-blocks of 16: an unsigned E4M3 scale (halved, the values doubled), then
                // 8 bytes holding elements j (low nibble) and j + 8 (high).
                let lut = ue4m3_half_table();
                for s in 0..4 {
                    let d = lut[b[s] as usize];
                    let q = &b[4 + 8 * s..4 + 8 * s + 8];
                    for j in 0..8 {
                        y[16 * s + j] = d * KVALUES_MXFP4[(q[j] & 0xF) as usize] as f32;
                        y[16 * s + j + 8] = d * KVALUES_MXFP4[(q[j] >> 4) as usize] as f32;
                    }
                }
            }
            IQ4_XS => {
                let d = f16at(b, 0);
                for ib in 0..8 {
                    let dl = d * iq4xs_scale(b, ib) as f32;
                    let q = &b[8 + 16 * ib..8 + 16 * ib + 16];
                    for j in 0..16 {
                        y[32 * ib + j] = dl * KVALUES_IQ4NL[(q[j] & 0xF) as usize] as f32;
                        y[32 * ib + j + 16] = dl * KVALUES_IQ4NL[(q[j] >> 4) as usize] as f32;
                    }
                }
            }
            F32 | F16 | BF16 | F8E4M3 | I8 | MLX8 | LM4 | LM5 | LM6 | LM8 | RTR1 | RTR2 | RTR3 | RTR4 => unreachable!(),
        }
    }
}

/// Decodes one block of a quantized `kind` into int8 values `q` (`block_size` of them) with one
/// scale `s` and one offset `m` per 16 elements: element `i` is `s[i/16] * q[i] + m[i/16]` (up to
/// f32 rounding). Returns false when the format has no offsets (`m` is left untouched).
pub fn decode_i8(kind: GgmlType, b: &[u8], q: &mut [i8], s: &mut [f32], m: &mut [f32]) -> bool {
    use GgmlType::*;
    let sign = |signs: u8, j: usize, v: u8| if signs & (1 << j) != 0 { -(v as i8) } else { v as i8 };
    match kind {
        Q4_0 | Q4_1 | Q5_0 | Q5_1 | IQ4_NL => {
            let d = f16at(b, 0);
            let (qs, qh, off) = match kind {
                Q4_0 | IQ4_NL => (&b[2..18], 0, 8),
                Q4_1 => (&b[4..20], 0, 0),
                Q5_0 => (&b[6..22], u32at(b, 2), 16),
                _ => (&b[8..24], u32at(b, 4), 0),
            };
            for j in 0..16 {
                let h0 = (((qh >> j) << 4) & 0x10) as u8;
                let h1 = ((qh >> (j + 12)) & 0x10) as u8;
                let (lo, hi) = ((qs[j] & 0xF) | h0, (qs[j] >> 4) | h1);
                if kind == IQ4_NL {
                    q[j] = KVALUES_IQ4NL[lo as usize];
                    q[j + 16] = KVALUES_IQ4NL[hi as usize];
                } else {
                    q[j] = (lo as i32 - off) as i8;
                    q[j + 16] = (hi as i32 - off) as i8;
                }
            }
            s[..2].fill(d);
            if matches!(kind, Q4_1 | Q5_1) {
                // Centered like Q4_0 / Q5_0 (smaller products with the rounded activations).
                let c = if kind == Q4_1 { 8 } else { 16 };
                for v in q[..32].iter_mut() {
                    *v -= c as i8;
                }
                m[..2].fill(f16at(b, 2) + d * c as f32);
                return true;
            }
            false
        }
        Q8_0 => {
            for j in 0..32 {
                q[j] = b[2 + j] as i8;
            }
            s[..2].fill(f16at(b, 0));
            false
        }
        Q2_K => {
            let (d, min) = (f16at(b, 80), f16at(b, 82));
            for n in 0..2 {
                for j in 0..4 {
                    for h in 0..2 {
                        let g = 8 * n + 2 * j + h;
                        // Centered: q - 2, the offset 2 * s moves into m.
                        s[g] = d * (b[g] & 0xF) as f32;
                        m[g] = 2.0 * s[g] - min * (b[g] >> 4) as f32;
                        for l in 0..16 {
                            q[16 * g + l] = ((b[16 + 32 * n + 16 * h + l] >> (2 * j)) & 3) as i8 - 2;
                        }
                    }
                }
            }
            true
        }
        Q3_K => {
            let d = f16at(b, 108);
            let sc = q3k_scales(&b[96..108]);
            for n in 0..2 {
                for j in 0..4 {
                    for h in 0..2 {
                        let g = 8 * n + 2 * j + h;
                        s[g] = d * (sc[g] as i32 - 32) as f32;
                        for l in 0..16 {
                            let i = 16 * h + l;
                            let v = (b[32 + 32 * n + i] >> (2 * j)) & 3;
                            let hb = b[i] & (1 << (4 * n + j)) != 0;
                            q[16 * g + l] = v as i8 - if hb { 0 } else { 4 };
                        }
                    }
                }
            }
            false
        }
        Q4_K | Q5_K => {
            let (d, min) = (f16at(b, 0), f16at(b, 2));
            let (qh, qs) = if kind == Q5_K {
                (&b[16..48], &b[48..176])
            } else {
                (&b[0..0], &b[16..144])
            };
            for j in 0..4 {
                for h in 0..2 {
                    let (sc, mn) = scale_min_k4(2 * j + h, &b[4..16]);
                    let g = 2 * (2 * j + h);
                    // Centered: q - 8 (q - 16 for Q5_K), the offset moves into m.
                    let off = if kind == Q5_K { 16 } else { 8 };
                    s[g] = d * sc as f32;
                    s[g + 1] = s[g];
                    m[g] = off as f32 * s[g] - min * mn as f32;
                    m[g + 1] = m[g];
                    for l in 0..32 {
                        let mut v = (qs[32 * j + l] >> (4 * h)) & 0xF;
                        if kind == Q5_K && qh[l] & (1 << (2 * j + h)) != 0 {
                            v += 16;
                        }
                        q[64 * j + 32 * h + l] = v as i8 - off;
                    }
                }
            }
            true
        }
        Q6_K => {
            let d = f16at(b, 208);
            for g in 0..16 {
                s[g] = d * (b[192 + g] as i8) as f32;
            }
            for n in 0..2 {
                let ql = &b[64 * n..64 * n + 64];
                let qh = &b[128 + 32 * n..128 + 32 * n + 32];
                let o = &mut q[128 * n..128 * n + 128];
                for l in 0..32 {
                    o[l] = ((ql[l] & 0xF) | ((qh[l] & 3) << 4)) as i8 - 32;
                    o[l + 32] = ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) as i8 - 32;
                    o[l + 64] = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i8 - 32;
                    o[l + 96] = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i8 - 32;
                }
            }
            false
        }
        IQ2_XXS => {
            let d = f16at(b, 0);
            for ib in 0..8 {
                let (a0, a1) = (u32at(b, 2 + 8 * ib), u32at(b, 6 + 8 * ib));
                s[2 * ib] = d * (0.5 + (a1 >> 28) as f32) * 0.25;
                s[2 * ib + 1] = s[2 * ib];
                for l in 0..4 {
                    let g = IQ2XXS_GRID[((a0 >> (8 * l)) & 255) as usize];
                    let signs = KSIGNS_IQ2XS[((a1 >> (7 * l)) & 127) as usize];
                    for j in 0..8 {
                        q[32 * ib + 8 * l + j] = sign(signs, j, grid8(g, j));
                    }
                }
            }
            false
        }
        IQ2_XS | IQ2_S => {
            let d = f16at(b, 0);
            for ib in 0..8 {
                let sc = b[if kind == IQ2_XS { 66 } else { 74 } + ib];
                s[2 * ib] = d * (0.5 + (sc & 0xF) as f32) * 0.25;
                s[2 * ib + 1] = d * (0.5 + (sc >> 4) as f32) * 0.25;
                for l in 0..4 {
                    let (g, signs) = if kind == IQ2_XS {
                        let v = u16at(b, 2 + 2 * (4 * ib + l));
                        (IQ2XS_GRID[(v & 511) as usize], KSIGNS_IQ2XS[(v >> 9) as usize])
                    } else {
                        let idx = b[2 + 4 * ib + l] as usize | (((b[66 + ib] as usize) << (8 - 2 * l)) & 0x300);
                        (IQ2S_GRID[idx], b[34 + 4 * ib + l])
                    };
                    for j in 0..8 {
                        q[32 * ib + 8 * l + j] = sign(signs, j, grid8(g, j));
                    }
                }
            }
            false
        }
        IQ3_XXS => {
            let d = f16at(b, 0);
            for ib in 0..8 {
                let aux = u32at(b, 66 + 4 * ib);
                s[2 * ib] = d * (0.5 + (aux >> 28) as f32) * 0.5;
                s[2 * ib + 1] = s[2 * ib];
                for l in 0..4 {
                    let signs = KSIGNS_IQ2XS[((aux >> (7 * l)) & 127) as usize];
                    let g1 = IQ3XXS_GRID[b[2 + 8 * ib + 2 * l] as usize];
                    let g2 = IQ3XXS_GRID[b[2 + 8 * ib + 2 * l + 1] as usize];
                    for j in 0..4 {
                        q[32 * ib + 8 * l + j] = sign(signs, j, grid4(g1, j));
                        q[32 * ib + 8 * l + j + 4] = sign(signs, j + 4, grid4(g2, j));
                    }
                }
            }
            false
        }
        IQ3_S => {
            let d = f16at(b, 0);
            for ib in 0..8 {
                let sc = b[106 + ib / 2] >> (4 * (ib % 2));
                s[2 * ib] = d * (1 + 2 * (sc & 0xF) as i32) as f32;
                s[2 * ib + 1] = s[2 * ib];
                let h = b[66 + ib] as usize;
                for l in 0..4 {
                    let g1 = IQ3S_GRID[b[2 + 8 * ib + 2 * l] as usize | ((h << (8 - 2 * l)) & 256)];
                    let g2 = IQ3S_GRID[b[2 + 8 * ib + 2 * l + 1] as usize | ((h << (7 - 2 * l)) & 256)];
                    let signs = b[74 + 4 * ib + l];
                    for j in 0..4 {
                        q[32 * ib + 8 * l + j] = sign(signs, j, grid4(g1, j));
                        q[32 * ib + 8 * l + j + 4] = sign(signs, j + 4, grid4(g2, j));
                    }
                }
            }
            false
        }
        // dl * (grid + delta) with delta = +-1/8: q = 8 * grid +- 1 and scale dl / 8.
        IQ1_S => {
            let d = f16at(b, 0);
            for ib in 0..8 {
                let qh = u16at(b, 34 + 2 * ib);
                s[2 * ib] = d * (2 * ((qh >> 12) & 7) + 1) as f32 * 0.125;
                s[2 * ib + 1] = s[2 * ib];
                let delta: i8 = if qh & 0x8000 != 0 { -1 } else { 1 };
                for l in 0..4 {
                    let g = IQ1S_GRID[b[2 + 4 * ib + l] as usize | ((((qh >> (3 * l)) & 7) as usize) << 8)];
                    for j in 0..8 {
                        q[32 * ib + 8 * l + j] = 8 * grid8(g, j) as i8 + delta;
                    }
                }
            }
            false
        }
        IQ1_M => {
            let sc = [u16at(b, 48), u16at(b, 50), u16at(b, 52), u16at(b, 54)];
            let d = f16_to_f32((sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000));
            for ib in 0..8 {
                let sv = sc[ib / 2] >> (6 * (ib % 2));
                s[2 * ib] = d * (2 * (sv & 7) + 1) as f32 * 0.125;
                s[2 * ib + 1] = d * (2 * ((sv >> 3) & 7) + 1) as f32 * 0.125;
                let (h0, h1) = (b[32 + 2 * ib] as usize, b[32 + 2 * ib + 1] as usize);
                let qs = &b[4 * ib..4 * ib + 4];
                let idx = [
                    qs[0] as usize | ((h0 << 8) & 0x700),
                    qs[1] as usize | ((h0 << 4) & 0x700),
                    qs[2] as usize | ((h1 << 8) & 0x700),
                    qs[3] as usize | ((h1 << 4) & 0x700),
                ];
                let dm = |h: usize, bit: usize| if h & bit != 0 { -1i8 } else { 1 };
                let delta = [dm(h0, 0x08), dm(h0, 0x80), dm(h1, 0x08), dm(h1, 0x80)];
                for l in 0..4 {
                    let g = IQ1S_GRID[idx[l]];
                    for j in 0..8 {
                        q[32 * ib + 8 * l + j] = 8 * grid8(g, j) as i8 + delta[l];
                    }
                }
            }
            false
        }
        MXFP4 => {
            s[..2].fill(e8m0_half(b[0]));
            for j in 0..16 {
                q[j] = KVALUES_MXFP4[(b[1 + j] & 0xF) as usize];
                q[j + 16] = KVALUES_MXFP4[(b[1 + j] >> 4) as usize];
            }
            false
        }
        IQ4_XS => {
            let d = f16at(b, 0);
            for ib in 0..8 {
                s[2 * ib] = d * iq4xs_scale(b, ib) as f32;
                s[2 * ib + 1] = s[2 * ib];
                for j in 0..16 {
                    let v = b[8 + 16 * ib + j];
                    q[32 * ib + j] = KVALUES_IQ4NL[(v & 0xF) as usize];
                    q[32 * ib + j + 16] = KVALUES_IQ4NL[(v >> 4) as usize];
                }
            }
            false
        }
        TQ1_0 | TQ2_0 | Q1_0 | Q2_0 | PQ2_0 | PTQ1_0 => {
            let d = low_bit_i8(kind, b, q);
            s.fill(d);
            false
        }
        NVFP4 => {
            let lut = ue4m3_half_table();
            for sb in 0..4 {
                s[sb] = lut[b[sb] as usize];
                for j in 0..8 {
                    let v = b[4 + 8 * sb + j];
                    q[16 * sb + j] = KVALUES_MXFP4[(v & 0xF) as usize];
                    q[16 * sb + j + 8] = KVALUES_MXFP4[(v >> 4) as usize];
                }
            }
            false
        }
        F32 | F16 | BF16 | F8E4M3 | I8 | MLX8 | LM4 | LM5 | LM6 | LM8 | RTR1 | RTR2 | RTR3 | RTR4 => {
            unreachable!("decode_i8 on f32-path type {kind}")
        }
    }
}

/// Activation rows for the dot kernels: token `c` of the quantized input starts at `c * n_in`
/// values / `c * n_in / 32` scales and block sums / `c * n_in / 16` half-block sums.
#[derive(Clone, Copy)]
pub(crate) struct Act {
    pub q: *const i8,
    pub s: *const f32,
    /// Block sums (the NEON kernels' per-32 mins; the portable path uses the half-block sums).
    #[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
    pub f: *const f32,
    pub h: *const f32,
    /// Integer block sums of the int8 values (folds the offset of centered nibble formats).
    #[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
    pub i: *const i32,
    /// `-8` times the integer block sums ([`QAct::neg8`]).
    #[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
    pub n8: *const i32,
    /// `-32` times the integer sums of each half block ([`QAct::neg32h`]).
    #[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
    pub n32h: *const i32,
    pub n_in: usize,
    /// Whether the activations have their [`crate::quant::Q8K`] form: token `c` at `c * n_in`
    /// values `kq`, `c * n_in / 256` scales `kd`, `c * n_in / 32` integer scales `ks` and
    /// `c * n_in / 16` scaled sums `kbs`. (Pointers into a form the activations do not have
    /// dangle: the per-32 ones when `QAct::per32` is off, these when `k` is false.)
    #[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
    pub k: bool,
    #[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
    pub kq: *const i8,
    #[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
    pub kd: *const f32,
    #[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
    pub ks: *const i32,
    #[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
    pub kbs: *const i32,
}

impl Act {
    fn new(xa: &QAct, c0: usize) -> Self {
        let n = xa.n_in;
        let null = std::ptr::null();
        let (kq, kd, ks, kbs) = match &xa.k {
            Some(k) => (k.q.as_ptr(), k.d.as_ptr(), k.s.as_ptr(), k.bs.as_ptr()),
            None => (std::ptr::null(), std::ptr::null(), null, null),
        };
        Self {
            q: xa.q.as_ptr(),
            s: xa.scales.as_ptr(),
            f: xa.fsums.as_ptr(),
            h: xa.hsums.as_ptr(),
            i: xa.sums.as_ptr(),
            n8: xa.neg8.as_ptr(),
            n32h: xa.neg32h.as_ptr(),
            n_in: n,
            k: xa.k.is_some(),
            kq,
            kd,
            ks,
            kbs,
        }
        .at(c0)
    }

    /// The activations from token `c0` on.
    pub(crate) fn at(&self, c0: usize) -> Act {
        let n = self.n_in;
        Act {
            q: self.q.wrapping_add(c0 * n),
            s: self.s.wrapping_add(c0 * n / QBLOCK),
            f: self.f.wrapping_add(c0 * n / QBLOCK),
            h: self.h.wrapping_add(c0 * n / 16),
            i: self.i.wrapping_add(c0 * n / QBLOCK),
            n8: self.n8.wrapping_add(c0 * n / QBLOCK),
            n32h: self.n32h.wrapping_add(c0 * n / 16),
            n_in: n,
            k: self.k,
            kq: self.kq.wrapping_add(c0 * n),
            kd: self.kd.wrapping_add(c0 * n / crate::quant::QK8K),
            ks: self.ks.wrapping_add(c0 * n / 32),
            kbs: self.kbs.wrapping_add(c0 * n / 16),
        }
    }
}

/// Integer dot product of 16 int8 pairs.
#[inline(always)]
unsafe fn dot16(a: *const i8, b: *const i8) -> i32 {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        vaddvq_s32(crate::kernels::simd::sdot(vdupq_n_s32(0), vld1q_s8(a), vld1q_s8(b)))
    }
    #[cfg(not(target_arch = "aarch64"))]
    unsafe {
        let mut s = 0i32;
        for i in 0..16 {
            s += *a.add(i) as i32 * *b.add(i) as i32;
        }
        s
    }
}

/// Portable dot products of one row against TC activation rows through `decode_i8`.
unsafe fn dot_row_generic<const TC: usize>(kind: GgmlType, row: &[u8], x: &Act) -> [f32; TC] {
    let (bs, ts) = (kind.block_size(), kind.type_size());
    let mut q = [0i8; QK_K];
    let mut s = [0f32; QK_K / 16];
    let mut m = [0f32; QK_K / 16];
    let mut acc = [0f32; TC];
    for (bi, blk) in row.chunks_exact(ts).enumerate() {
        let has_min = decode_i8(kind, blk, &mut q[..bs], &mut s[..bs / 16], &mut m[..bs / 16]);
        let e0 = bi * bs;
        for (c, a) in acc.iter_mut().enumerate() {
            let xq = unsafe { x.q.add(c * x.n_in + e0) };
            let xs = unsafe { x.s.add(c * x.n_in / QBLOCK + e0 / QBLOCK) };
            let mut sum = 0f32;
            for g in 0..bs / 16 {
                let isum = unsafe { dot16(q.as_ptr().add(16 * g), xq.add(16 * g)) };
                sum += s[g] * unsafe { *xs.add(g / 2) } * isum as f32;
            }
            if has_min {
                let xh = unsafe { x.h.add(c * x.n_in / 16 + e0 / 16) };
                for g in 0..bs / 16 {
                    sum += m[g] * unsafe { *xh.add(g) };
                }
            }
            *a += sum;
        }
    }
    acc
}

impl GgufMatrix {
    /// The factor of each row that the int8 kernels leave out: block scales as wide as the rows
    /// on a format that has its own scales (NVFP4's tensor-wide scale, the per-expert scales of
    /// unsloth's Inkling-2 files).
    fn sum_factor(&self, r: usize) -> Option<f32> {
        let bs = self.block_scales.as_ref().filter(|_| !self.kind.is_float())?;
        debug_assert!(bs.cols >= self.n_in);
        Some(bs.get(r / bs.rows))
    }

    /// Multiplies the whole matrix by `f` (as a row-wide block scale; see `sum_factor`). Only
    /// for formats of the int8 kernels that have no block scales yet.
    pub fn set_factor(&mut self, f: f32) -> anyhow::Result<()> {
        if self.kind.is_float() || self.block_scales.is_some() {
            anyhow::bail!("a {} matrix cannot take a tensor-wide scale", self.kind);
        }
        let mut s = crate::quant::PageVec::<f32>::zeroed(1);
        s[0] = f;
        self.block_scales = Some(BlockScales {
            s: s.into(),
            e8m0: None,
            rows: self.n_out,
            cols: self.n_in,
        });
        Ok(())
    }

    /// `y[c * ys + r] *= sum_factor(r)` for rows `r0..r1` and `tc` columns.
    unsafe fn apply_factor(&self, tc: usize, y: *mut f32, ys: usize, r0: usize, r1: usize) {
        if self.sum_factor(r0).is_none() {
            return;
        }
        for r in r0..r1 {
            let f = self.sum_factor(r).unwrap();
            for c in 0..tc {
                unsafe { *y.add(c * ys + r) *= f };
            }
        }
    }

    /// Rows `r0..r1` against activation rows `c0..c0+TC`, into `y[c * ys + r]` (c from 0).
    unsafe fn rows_impl<const TC: usize>(&self, xa: &QAct, c0: usize, y: *mut f32, ys: usize, r0: usize, r1: usize) {
        unsafe {
            self.rows_raw::<TC>(xa, c0, y, ys, r0, r1);
            self.apply_factor(TC, y, ys, r0, r1);
        }
    }

    /// [`Self::rows_impl`] without [`Self::sum_factor`].
    unsafe fn rows_raw<const TC: usize>(&self, xa: &QAct, c0: usize, y: *mut f32, ys: usize, r0: usize, r1: usize) {
        let x = Act::new(xa, c0);
        if self.kind.is_float() {
            // Not reached through the matmul driver (float rows take the f32 path); kept correct.
            let mut w = vec![0f32; self.n_in];
            let bpr = self.n_in / QBLOCK;
            for r in r0..r1 {
                self.dequantize_rows(r, r + 1, &mut w);
                for c in 0..TC {
                    let mut acc = 0f32;
                    for (i, &wv) in w.iter().enumerate() {
                        acc += wv * unsafe { *x.q.add(c * self.n_in + i) as f32 * *x.s.add(c * bpr + i / QBLOCK) };
                    }
                    unsafe { *y.add(c * ys + r) = acc };
                }
            }
            return;
        }
        #[cfg(target_arch = "aarch64")]
        if unsafe { neon::rows::<TC>(self, &x, y, ys, r0, r1) } {
            return;
        }
        // Activations per 256 (the K-quants' integer kernels, as on aarch64; an interleaved
        // matrix, from a file repacked elsewhere, through copies of its rows).
        #[cfg(target_arch = "x86_64")]
        if crate::kernels::simd::avx2() && x.k && avx2::q8k_kind(self.kind) {
            // SAFETY: AVX2 was detected; the activations have their per-256 form.
            unsafe { avx2::rows_k::<TC>(self, &x, y, ys, r0, r1) };
            return;
        }
        #[cfg(target_arch = "x86_64")]
        if crate::kernels::simd::avx2() && !self.x4 {
            // SAFETY: AVX2 was detected; bounds per the caller's contract. Bit-identical to the
            // portable kernel below.
            unsafe { avx2::rows::<TC>(self, &x, y, ys, r0, r1) };
            return;
        }
        for r in r0..r1 {
            let o = unsafe { dot_row_generic::<TC>(self.kind, &self.plain_row(r), &x) };
            for c in 0..TC {
                unsafe { *y.add(c * ys + r) = o[c] };
            }
        }
    }
}

impl QMat for GgufMatrix {
    fn n_out(&self) -> usize {
        self.n_out
    }
    fn n_in(&self) -> usize {
        self.n_in
    }
    fn bytes(&self) -> usize {
        self.data.len()
    }
    fn dequantize_rows(&self, r0: usize, r1: usize, out: &mut [f32]) {
        GgufMatrix::dequantize_rows(self, r0, r1, out)
    }
    fn dequantize_block(&self, r0: usize, r1: usize, k0: usize, k1: usize, out: &mut [f32]) -> bool {
        GgufMatrix::dequantize_block(self, r0, r1, k0, k1, out)
    }
    fn dense(&self) -> bool {
        self.kind.is_float()
    }
    fn bf16_dots(&self) -> bool {
        self.kind == GgmlType::MLX8
    }
    #[cfg(target_arch = "aarch64")]
    fn i8_layout(&self) -> Option<crate::kernels::I8Layout> {
        if self.block_scales.is_some() {
            return None;
        }
        neon::i8_layout(self.kind).map(|(sc16, min32)| crate::kernels::I8Layout { sc16, min32 })
    }
    #[cfg(target_arch = "aarch64")]
    unsafe fn fill_k_tile4(&self, r: usize, q: *mut i8, ds: *mut f32, mn: *mut f32, sc: *mut i32, pairs: Option<(usize, usize)>) -> bool {
        self.block_scales.is_none()
            && r.is_multiple_of(4)
            && r + 4 <= self.n_out
            && unsafe { neon::fill_k_tile4(self, r, q, ds, mn, sc, pairs) }
    }
    #[cfg(target_arch = "aarch64")]
    unsafe fn fill_pairs4(&self, r: usize, q: *mut i8, ds: *mut f32, p0: usize, mrp: usize) -> bool {
        self.block_scales.is_none() && r.is_multiple_of(4) && r + 4 <= self.n_out && unsafe { neon::fill_pairs4(self, r, q, ds, p0, mrp) }
    }
    #[cfg(target_arch = "aarch64")]
    unsafe fn fill_tile4(&self, r: usize, q: *mut i8, ds: *mut f32) -> bool {
        self.x4 && r.is_multiple_of(4) && r + 4 <= self.n_out && unsafe { neon::fill_tile4_x4(self, r, q, ds) }
    }
    #[cfg(target_arch = "aarch64")]
    unsafe fn unpack_row_i8(&self, r: usize, q: *mut i8, ds: *mut f32, mn: *mut f32, sc: *mut i32) {
        if self.x4 {
            return unsafe { neon::unpack_row_i8_x4(self, r, q, ds, mn, sc) };
        }
        unsafe { neon::unpack_row_i8(self.kind, self.data.as_ptr().add(r * self.row_bytes()), self.n_in, q, ds, mn, sc) }
    }
    #[cfg(target_arch = "x86_64")]
    fn i8_layout(&self) -> Option<crate::kernels::I8Layout> {
        // Block scales as wide as the rows are a factor of each row's sums (`i8_row_factor`).
        if self
            .block_scales
            .as_ref()
            .is_some_and(|bs| self.kind.is_float() || bs.cols < self.n_in)
        {
            return None;
        }
        avx2::i8_layout(self.kind).map(|(sc16, min32)| crate::kernels::I8Layout { sc16, min32 })
    }
    #[cfg(target_arch = "x86_64")]
    fn i8_row_factor(&self, r: usize) -> Option<f32> {
        self.sum_factor(r)
    }
    #[cfg(target_arch = "x86_64")]
    unsafe fn unpack_cols_i8(&self, r: usize, k0: usize, k1: usize, q: *mut i8, s: *mut f32, m: *mut f32) {
        let (bs, ts) = (self.kind.block_size(), self.kind.type_size());
        debug_assert!(k0.is_multiple_of(bs) && k1.is_multiple_of(bs));
        unsafe { avx2::unpack_cols_i8(self.kind, &self.plain_row(r)[k0 / bs * ts..k1 / bs * ts], q, s, m) }
    }
    unsafe fn rows_t1(&self, xa: &QAct, c: usize, y: *mut f32, r0: usize, r1: usize) {
        unsafe { self.rows_impl::<1>(xa, c, y, 0, r0, r1) }
    }
    fn q8k(&self) -> bool {
        #[cfg(target_arch = "aarch64")]
        {
            neon::q8k_kind(self.kind)
        }
        #[cfg(target_arch = "x86_64")]
        {
            avx2::q8k_kind(self.kind) && crate::kernels::simd::avx2()
        }
        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
        {
            false
        }
    }
    #[cfg(target_arch = "x86_64")]
    fn lanes(&self, t: usize) -> bool {
        // (Matrices that read the per-256 form take it whatever the token count.)
        !self.x4
            && !self.kind.is_float()
            && avx2::lanes_on()
            && avx2::lanes_for(self, t)
            && !(self.q8k() && crate::quant::want_q8k(self.n_in))
    }
    fn multi(&self, t: usize) -> Option<bool> {
        #[cfg(target_arch = "aarch64")]
        {
            // On per-256 activations the K-quants run their one-token kernels on column groups.
            if neon::q8k_kind(self.kind) && crate::quant::act_q8k() {
                return Some(false);
            }
            neon::multi_kind(self.kind, t)
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            let _ = t;
            (!self.kind.is_float()).then_some(false)
        }
    }
    unsafe fn rows_multi(&self, xa: &QAct, pairs: Option<&PairAct>, t: usize, y: *mut f32, r0: usize, r1: usize) -> bool {
        #[cfg(target_arch = "aarch64")]
        {
            unsafe {
                let done = neon::rows_multi(self, &Act::new(xa, 0), pairs, t, y, self.n_out, r0, r1);
                if done {
                    self.apply_factor(t, y, self.n_out, r0, r1);
                }
                done
            }
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            // The portable kernel on column groups (each block decoded once per group; every
            // token's arithmetic is the one-token kernel's).
            let _ = pairs;
            if self.kind.is_float() {
                return false;
            }
            let n = self.n_out;
            // AVX-512 VNNI: the tokens of a group in the lanes of one register, the same bits.
            #[cfg(target_arch = "x86_64")]
            if self.lanes(t) && xa.per32 {
                let la = xa.lanes();
                // Several groups: a tile of rows stays in cache while the groups pass over it.
                let tile = if la.groups.len() > 1 {
                    (64 * 1024 / self.row_bytes().max(1)).max(4)
                } else {
                    r1 - r0
                };
                let mut ta = r0;
                while ta < r1 {
                    let tb = (ta + tile).min(r1);
                    for gi in 0..la.groups.len() {
                        unsafe { avx2::rows_lanes(self, la, gi, y, n, ta, tb) };
                    }
                    ta = tb;
                }
                unsafe { self.apply_factor(t, y, n, r0, r1) };
                return true;
            }
            // The VNNI row kernels: all the tokens in one group, whatever their activations'
            // size (each row is unpacked once; 7 tokens of 9728 inputs in two groups cost a third
            // more).
            #[cfg(target_arch = "x86_64")]
            if avx2::wide_cols(self, t) && t <= crate::kernels::COLS_MAX {
                macro_rules! go {
                    ($TC:literal) => {
                        unsafe { self.rows_impl::<$TC>(xa, 0, y, n, r0, r1) }
                    };
                }
                crate::kernels::with_cols!(t, go);
                return true;
            }
            crate::kernels::col_tiles(t, self.n_in, r0, r1, self.row_bytes(), |c0, c1, ta, tb| {
                let yg = unsafe { y.add(c0 * n) };
                macro_rules! go {
                    ($TC:literal) => {
                        unsafe { self.rows_impl::<$TC>(xa, c0, yg, n, ta, tb) }
                    };
                }
                crate::kernels::with_cols!(c1 - c0, go)
            });
            true
        }
    }
    unsafe fn rows_tc(&self, xa: &QAct, c0: usize, tc: usize, y: *mut f32, r0: usize, r1: usize) {
        unsafe { self.rows_tc_into(xa, c0, tc, y.add(c0 * self.n_out), r0, r1) }
    }
    unsafe fn rows_tc_into(&self, xa: &QAct, c0: usize, tc: usize, y: *mut f32, r0: usize, r1: usize) {
        let n = self.n_out;
        unsafe {
            match tc {
                2 => self.rows_impl::<2>(xa, c0, y, n, r0, r1),
                3 => self.rows_impl::<3>(xa, c0, y, n, r0, r1),
                4 => self.rows_impl::<4>(xa, c0, y, n, r0, r1),
                _ => unreachable!("bad tc {tc}"),
            }
        }
    }
}

fn lcg(seed: &mut u64) -> u64 {
    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    *seed >> 33
}

fn put_f16(b: &mut [u8], i: usize, v: f32) {
    b[i..i + 2].copy_from_slice(&half::f16::from_f32(v).to_bits().to_le_bytes());
}

/// `nb` random blocks of `kind` with sane scales (test data for kernels and benchmarks): random bytes, then every f16 scale field
/// set to a random value of magnitude 2^-10..2^-4 (`signed`: either sign).
pub fn random_blocks(kind: GgmlType, nb: usize, seed: &mut u64) -> Vec<u8> {
    use GgmlType::*;
    let ts = kind.type_size();
    let mut v: Vec<u8> = (0..nb * ts).map(|_| lcg(seed) as u8).collect();
    let rnd = |seed: &mut u64, signed: bool| {
        // Built from bits (2^-10 .. 2^-4) so the fixtures are identical on every target.
        let mag = f32::from_bits(((117 + lcg(seed) % 6) << 23) as u32 | (lcg(seed) as u32 & 0x7f_ffff));
        if signed && lcg(seed) & 1 == 1 { -mag } else { mag }
    };
    for b in v.chunks_exact_mut(ts) {
        match kind {
            F32 => {
                let x = rnd(seed, true) * 64.0;
                b.copy_from_slice(&x.to_le_bytes());
            }
            F16 => put_f16(b, 0, rnd(seed, true) * 64.0),
            BF16 => b.copy_from_slice(&half::bf16::from_f32(rnd(seed, true) * 64.0).to_bits().to_le_bytes()),
            MLX8 => {
                let d = half::bf16::from_f32(rnd(seed, true));
                let bias = half::bf16::from_f32(rnd(seed, true) * 128.0);
                b[..2].copy_from_slice(&d.to_le_bytes());
                b[2..4].copy_from_slice(&bias.to_le_bytes());
            }
            Q4_1 | Q5_1 => {
                put_f16(b, 0, rnd(seed, false));
                put_f16(b, 2, rnd(seed, true) * 8.0);
            }
            Q2_K => {
                put_f16(b, 80, rnd(seed, false));
                put_f16(b, 82, rnd(seed, false));
            }
            Q3_K => put_f16(b, 108, rnd(seed, true)),
            Q4_K | Q5_K => {
                put_f16(b, 0, rnd(seed, false));
                put_f16(b, 2, rnd(seed, false));
            }
            Q6_K => put_f16(b, 208, rnd(seed, true)),
            IQ1_M => {
                let d = half::f16::from_f32(rnd(seed, true)).to_bits();
                for k in 0..4 {
                    let i = 48 + 2 * k;
                    let s = (u16::from_le_bytes([b[i], b[i + 1]]) & 0x0fff) | (((d >> (4 * k)) & 0xF) << 12);
                    b[i..i + 2].copy_from_slice(&s.to_le_bytes());
                }
            }
            TQ1_0 => put_f16(b, 52, rnd(seed, true)),
            TQ2_0 => put_f16(b, 64, rnd(seed, true)),
            PTQ1_0 => put_f16(b, 26, rnd(seed, true)),
            // Scales 2^-10 .. 2^-4 (the doubled values reach 12).
            MXFP4 => b[0] = 118 + (lcg(seed) % 7) as u8,
            _ => put_f16(b, 0, rnd(seed, true)),
        }
    }
    v
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::matmul_quant_multi;

    #[test]
    fn scaled_tiles_match_whole_rows_at_group_boundaries() {
        use crate::quant::PageVec;
        let (m, n) = (7usize, 1088usize);
        let data = || {
            let mut v = PageVec::<u8>::zeroed(m * n);
            for (i, b) in v.iter_mut().enumerate() {
                *b = (i % 113) as u8;
            }
            v.into()
        };
        let scales = |len| {
            let mut v = PageVec::<f32>::zeroed(len);
            for (i, s) in v.iter_mut().enumerate() {
                *s = (i as f32 - 1.0) * 0.125;
            }
            v.into()
        };
        let len = m.div_ceil(3) * n.div_ceil(96);
        let mut exps = PageVec::<u8>::zeroed(len);
        for (i, b) in exps.iter_mut().enumerate() {
            *b = 119 + (i % 17) as u8;
        }
        let mut seed = 5;
        let kind = GgmlType::NVFP4;
        let mut nv = GgufMatrix::from_bytes(kind, &random_blocks(kind, m * n / kind.block_size(), &mut seed), m, n).unwrap();
        nv.set_factor(-0.125).unwrap();
        for mat in [
            nv,
            GgufMatrix::fp8(data(), scales(len), m, n, (3, 96)).unwrap(),
            GgufMatrix::fp8_e8m0(data(), exps.into(), m, n, (3, 96)).unwrap(),
            GgufMatrix::i8(data(), scales(1), m, n).unwrap(),
            GgufMatrix::i8(data(), scales(m), m, n).unwrap(),
        ] {
            let mut rows = vec![0.0; m * n];
            mat.dequantize_rows(0, m, &mut rows);
            for (k0, k1) in [(0, 512), (64, 128), (256, 768), (512, 1024), (1024, n)] {
                let width = k1 - k0;
                let mut tile = vec![0.0; (m - 2) * width];
                assert!(mat.dequantize_block(1, m - 1, k0, k1, &mut tile));
                for (a, b) in tile.chunks_exact(width).zip(rows[n..].chunks_exact(n)) {
                    assert!(
                        a.iter().zip(&b[k0..k1]).all(|(x, y)| x.to_bits() == y.to_bits()),
                        "{} {k0}..{k1}",
                        mat.kind
                    );
                }
            }
        }
    }

    /// The vectorized FP8 conversion gives the table's values bit for bit, for every byte and
    /// at every length (vector tails).
    #[test]
    fn e4m3_scaled_matches_the_table() {
        let bytes: Vec<u8> = (0..=255u8).chain((0..=255u8).rev()).collect();
        for s in [1.0f32, 0.003_741, -2.5] {
            for len in [0usize, 1, 7, 16, 33, 128, 300, 512] {
                for f in [e4m3_scaled_fn(), e4m3_scaled_body as fn(&[u8], f32, &mut [f32])] {
                    let mut out = vec![0f32; len];
                    f(&bytes[..len], s, &mut out);
                    for (&b, &v) in bytes[..len].iter().zip(&out) {
                        let want = e4m3_to_f32(b) * s;
                        assert!(
                            want.to_bits() == v.to_bits() || (want.is_nan() && v.is_nan()),
                            "byte {b:#04x} x {s}: {v} vs {want}"
                        );
                    }
                }
            }
        }
    }

    fn fnv(v: &[f32]) -> u64 {
        let mut h = 0xcbf29ce484222325u64;
        for x in v {
            for b in x.to_bits().to_le_bytes() {
                h = (h ^ b as u64).wrapping_mul(0x100000001b3);
            }
        }
        h
    }

    const FIXTURE_ELEMS: usize = 1024;

    /// The raw blocks behind `dequantization_matches_ggml` (seed depends on the type id).
    fn fixture(kind: GgmlType) -> Vec<u8> {
        let mut seed = 1000 + kind.id() as u64;
        random_blocks(kind, FIXTURE_ELEMS / kind.block_size(), &mut seed)
    }

    /// FNV-1a hashes of the f32 bits of gguf-py's `gguf.quants.dequantize` on `fixture(kind)`
    /// (computed with `OXINFER_GGML_DUMP=dir` + tools/ggml_ref.py). The 1-bit and ternary types
    /// are checked against ggml's C `dequantize_row_*` instead (PQ2_0 and PTQ1_0: the ones of
    /// PrismML's llama.cpp fork, release prism-b12128), see tools/ggml_ref_lowbit.c.
    const REF_HASHES: &[(GgmlType, u64)] = &[
        (GgmlType::BF16, 0x767e77c423088e31),
        (GgmlType::F16, 0xd03c69ee7934955f),
        (GgmlType::F32, 0x8c4157552256808b),
        (GgmlType::IQ1_M, 0x195615d8aa814326),
        (GgmlType::IQ1_S, 0xd6aa790ae5e0991e),
        (GgmlType::IQ2_S, 0xc5aee549b0fd9b52),
        (GgmlType::IQ2_XS, 0xc35698d5139657fd),
        (GgmlType::IQ2_XXS, 0x06589829ff33d4e4),
        (GgmlType::IQ3_S, 0x9ac8f077e004fefd),
        (GgmlType::IQ3_XXS, 0x9a7e32aaa9e093ca),
        (GgmlType::IQ4_NL, 0x9de348f3e6e39671),
        (GgmlType::IQ4_XS, 0xf26fd3824913af96),
        (GgmlType::MXFP4, 0xf64d0292f050737d),
        (GgmlType::Q2_K, 0x44b0a081c4b9c71c),
        (GgmlType::Q3_K, 0x0c8fa80fd8589b8a),
        (GgmlType::Q4_0, 0xc2ac60f0d9d22bc8),
        (GgmlType::Q4_1, 0x8a49b60459c03fa2),
        (GgmlType::Q4_K, 0xde4da39c1d9096b2),
        (GgmlType::Q5_0, 0x46640e791feaf19f),
        (GgmlType::Q5_1, 0xb0fd98e61b74d61d),
        (GgmlType::Q5_K, 0x4be2f59b66cc7042),
        (GgmlType::Q6_K, 0x20a51cc0feaae638),
        (GgmlType::Q8_0, 0x3199be3deddf5c1a),
        (GgmlType::TQ1_0, 0xf3a5080e0f9a82a1),
        (GgmlType::TQ2_0, 0x75f402a30558e65e),
        (GgmlType::Q1_0, 0xd6bb5e18c2c2c8a5),
        (GgmlType::Q2_0, 0x6306138cf9ed98b0),
        (GgmlType::PQ2_0, 0xe1640de0c53de3a7),
        (GgmlType::PTQ1_0, 0xdb481563547c344a),
    ];

    #[test]
    fn dequantization_matches_ggml() {
        if let Ok(dir) = std::env::var("OXINFER_GGML_DUMP") {
            for kind in GgmlType::ALL {
                let raw = fixture(kind);
                let mut y = vec![0f32; FIXTURE_ELEMS];
                dequantize_row(kind, &raw, &mut y);
                std::fs::write(format!("{dir}/{}.bin", kind.name()), &raw).unwrap();
                let bytes: Vec<u8> = y.iter().flat_map(|v| v.to_le_bytes()).collect();
                std::fs::write(format!("{dir}/{}.ours", kind.name()), bytes).unwrap();
            }
        }
        assert_eq!(REF_HASHES.len(), GgmlType::ALL.len());
        for &(kind, want) in REF_HASHES {
            let mut y = vec![0f32; FIXTURE_ELEMS];
            dequantize_row(kind, &fixture(kind), &mut y);
            assert_eq!(fnv(&y), want, "{kind}: dequantized values differ from ggml");
        }
    }

    /// Real tensors (`OXINFER_GGML_REAL=dir` of NAME.bin raw rows, NAME.ref gguf-py values and
    /// NAME.meta "type rows n_in"): bit-exact rows, and matmuls against the f64 product.
    #[test]
    fn real_gguf_tensors() {
        let Ok(dir) = std::env::var("OXINFER_GGML_REAL") else { return };
        crate::pool::init(4);
        let mut seed = 3u64;
        for e in std::fs::read_dir(&dir).unwrap() {
            let p = e.unwrap().path();
            if p.extension().is_none_or(|x| x != "meta") {
                continue;
            }
            let meta = std::fs::read_to_string(&p).unwrap();
            let v: Vec<usize> = meta.split_whitespace().map(|x| x.parse().unwrap()).collect();
            let kind = GgmlType::from_id(v[0] as u32).unwrap();
            let (rows, n_in) = (v[1], v[2]);
            let raw = std::fs::read(p.with_extension("bin")).unwrap();
            let want: Vec<f32> = std::fs::read(p.with_extension("ref"))
                .unwrap()
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect();
            let m = GgufMatrix::from_bytes(kind, &raw, rows, n_in).unwrap();
            let mut wf = vec![0f32; rows * n_in];
            m.dequantize_rows(0, rows, &mut wf);
            assert!(
                wf.iter().zip(&want).all(|(a, b)| a.to_bits() == b.to_bits()),
                "{p:?}: dequantization differs"
            );
            for t in [1usize, 3, 9] {
                let x: Vec<f32> = (0..t * n_in).map(|_| (lcg(&mut seed) % 2001) as f32 / 1000.0 - 1.0).collect();
                let mut y = vec![0f32; t * rows];
                matmul_quant_multi(&mut [(&m, &mut y[..])], &x, t);
                let yr = f32_reference(&wf, rows, n_in, &x, t);
                let rms = (yr.iter().map(|v| v * v).sum::<f32>() / yr.len() as f32).sqrt();
                let err = (y.iter().zip(&yr).map(|(a, b)| (a - b) * (a - b)).sum::<f32>() / yr.len() as f32).sqrt();
                eprintln!(
                    "{} {kind} t={t}: rms error {:.2e} of rms {rms:.3e}",
                    p.file_stem().unwrap().to_string_lossy(),
                    err / rms
                );
                assert!(err <= 2e-2 * rms, "{p:?} t={t}");
            }
        }
    }

    /// `GgufMatrix::dequantize_rows` (NEON on aarch64) is bit-identical to `dequantize_row`.
    #[test]
    fn row_dequantization_paths_agree() {
        for kind in GgmlType::ALL.into_iter().chain([GgmlType::NVFP4]) {
            let raw = fixture(kind);
            let n = FIXTURE_ELEMS / 4;
            let mut m = GgufMatrix::from_bytes(kind, &raw, 4, n).unwrap();
            let mut fast = vec![0f32; FIXTURE_ELEMS];
            m.dequantize_rows(0, 4, &mut fast);
            let mut want = vec![0f32; FIXTURE_ELEMS];
            dequantize_row(kind, &raw, &mut want);
            assert!(fast.iter().zip(&want).all(|(a, b)| a.to_bits() == b.to_bits()), "{kind}");
            if !kind.is_float() {
                m.set_factor(0.37).unwrap();
                m.dequantize_rows(0, 4, &mut fast);
                assert!(
                    fast.iter().zip(&want).all(|(a, b)| a.to_bits() == (b * 0.37).to_bits()),
                    "{kind} with a tensor-wide factor"
                );
            }
        }
    }

    /// `decode_i8` must describe the same values as `dequantize_row`.
    #[test]
    fn int8_decoding_matches_dequantization() {
        for kind in GgmlType::ALL.into_iter().filter(|k| !k.is_float()) {
            let raw = fixture(kind);
            let mut want = vec![0f32; FIXTURE_ELEMS];
            dequantize_row(kind, &raw, &mut want);
            let bs = kind.block_size();
            let (mut q, mut s, mut m) = ([0i8; QK_K], [0f32; 16], [0f32; 16]);
            for (bi, blk) in raw.chunks_exact(kind.type_size()).enumerate() {
                m.fill(0.0);
                decode_i8(kind, blk, &mut q[..bs], &mut s[..bs / 16], &mut m[..bs / 16]);
                for i in 0..bs {
                    let v = s[i / 16] * q[i] as f32 + m[i / 16];
                    let w = want[bi * bs + i];
                    assert!((v - w).abs() <= 1e-6 * w.abs().max(1e-3), "{kind} block {bi} elem {i}: {v} vs {w}");
                }
            }
        }
    }

    #[test]
    fn type_ids_round_trip() {
        for kind in GgmlType::ALL {
            assert_eq!(GgmlType::from_id(kind.id()), Some(kind));
        }
        assert_eq!(GgmlType::from_id(15), None); // Q8_K is not a weight format
        assert_eq!(GgmlType::Q4_K.row_bytes(5120), 20 * 144);
    }

    fn check(name: &str, y: &[f32], yr: &[f32], tol: f32) {
        let (mut max, mut scale) = (0f32, 0f32);
        for (a, b) in y.iter().zip(yr) {
            max = max.max((a - b).abs());
            scale = scale.max(b.abs());
        }
        assert!(max <= tol * scale.max(1e-3), "{name}: max abs diff {max} (scale {scale})");
    }

    /// What the int8 decode path computes, in f64: per 16 elements `s * sum(q * xq) * xs`, plus
    /// `m * sum(x)` over the exact activations for formats with offsets.
    fn int8_reference(m: &GgufMatrix, x: &[f32], t: usize) -> Vec<f32> {
        int8_reference_as(m, x, t, m.q8k())
    }

    /// [`int8_reference`] on the per-256 activations if `k8` (as the K-quants' kernels take them
    /// when they have that form), else per 32 (as the portable kernel does).
    fn int8_reference_as(m: &GgufMatrix, x: &[f32], t: usize, k8: bool) -> Vec<f32> {
        let (n_out, n_in, kind) = (m.n_out, m.n_in, m.kind);
        let xa = crate::quant::quantize_act(x, t, n_in);
        // On the per-256 form: products `s * sum(q * xq) * d * xs` and mins
        // `m * sum(xq) * d * xs`, `xs` the integer scale of the activations' 32 (see `quant::Q8K`).
        if let Some(k) = xa.k.as_ref().filter(|_| k8) {
            let mut y = vec![0f32; t * n_out];
            let (mut q, mut s, mut mn) = ([0i8; QK_K], [0f32; 16], [0f32; 16]);
            for r in 0..n_out {
                for c in 0..t {
                    let mut acc = 0f64;
                    for (bi, blk) in m.row(r).chunks_exact(kind.type_size()).enumerate() {
                        let has_min = decode_i8(kind, blk, &mut q, &mut s, &mut mn);
                        let d = k.d[(c * n_in) / QK_K + bi] as f64;
                        for g in 0..16 {
                            let e = c * n_in + bi * QK_K + 16 * g;
                            let isum: i32 = (0..16).map(|i| q[16 * g + i] as i32 * k.q[e + i] as i32).sum();
                            acc += s[g] as f64 * isum as f64 * d * k.s[e / 32] as f64;
                            if has_min {
                                acc += mn[g] as f64 * k.bs[e / 16] as f64 * d;
                            }
                        }
                    }
                    y[c * n_out + r] = acc as f32;
                }
            }
            return y;
        }
        let bs = kind.block_size();
        let mut y = vec![0f32; t * n_out];
        let (mut q, mut s, mut mn) = ([0i8; QK_K], [0f32; 16], [0f32; 16]);
        for r in 0..n_out {
            for c in 0..t {
                let mut acc = 0f64;
                for (bi, blk) in m.row(r).chunks_exact(kind.type_size()).enumerate() {
                    let has_min = decode_i8(kind, blk, &mut q[..bs], &mut s[..bs / 16], &mut mn[..bs / 16]);
                    for g in 0..bs / 16 {
                        let e = c * n_in + bi * bs + 16 * g;
                        let isum: i32 = (0..16).map(|i| q[16 * g + i] as i32 * xa.q[e + i] as i32).sum();
                        acc += s[g] as f64 * isum as f64 * xa.scales[e / QBLOCK] as f64;
                        if has_min {
                            acc += mn[g] as f64 * x[e..e + 16].iter().map(|&v| v as f64).sum::<f64>();
                        }
                    }
                }
                y[c * n_out + r] = acc as f32;
            }
        }
        y
    }

    fn f32_reference(wf: &[f32], n_out: usize, n_in: usize, x: &[f32], t: usize) -> Vec<f32> {
        let mut y = vec![0f32; t * n_out];
        for c in 0..t {
            for r in 0..n_out {
                let w = &wf[r * n_in..(r + 1) * n_in];
                y[c * n_out + r] = w.iter().zip(&x[c * n_in..(c + 1) * n_in]).map(|(a, b)| (a * b) as f64).sum::<f64>() as f32;
            }
        }
        y
    }

    /// A fused batch mixing GGUF types with Q8 and borrowed BF16 (`Lin::from_gguf`) gives the
    /// same result as each layer alone.
    #[test]
    fn mixed_format_batches_split() {
        crate::pool::init(2);
        let (n_in, mut seed) = (2 * QK_K, 9u64);
        let raw: Vec<(GgmlType, usize, Vec<u8>)> = [
            (GgmlType::Q4_K, 24),
            (GgmlType::Q6_K, 8),
            (GgmlType::BF16, 16),
            (GgmlType::IQ3_S, 8),
        ]
        .into_iter()
        .map(|(k, n)| (k, n, random_blocks(k, n * n_in / k.block_size(), &mut seed)))
        .collect();
        let mut lins: Vec<(crate::model::Lin, usize)> = raw
            .iter()
            .map(|(k, n, b)| (crate::model::Lin::from_gguf(*k, b, *n, n_in).unwrap(), *n))
            .collect();
        assert!(matches!(lins[2].0.w, crate::model::Weight::Bf16(..)));
        let wb: Vec<u16> = (0..16 * n_in)
            .map(|i| half::bf16::from_f32((i % 7) as f32 * 0.01 - 0.03).to_bits())
            .collect();
        lins.push((crate::model::Lin::q8(crate::quant::quantize_bf16(&wb, 16, n_in)), 16));
        for t in [1usize, 3, 9] {
            let x: Vec<f32> = (0..t * n_in).map(|_| (lcg(&mut seed) % 2001) as f32 / 1000.0 - 1.0).collect();
            let mut alone: Vec<Vec<f32>> = Vec::new();
            for (l, n) in &lins {
                let mut y = vec![0f32; t * n];
                crate::model::linear(l, *n, n_in, &x, t, &mut y);
                alone.push(y);
            }
            let mut ys: Vec<Vec<f32>> = lins.iter().map(|(_, n)| vec![0f32; t * n]).collect();
            let mut jobs: Vec<(&crate::model::Lin, usize, &mut [f32])> =
                lins.iter().zip(ys.iter_mut()).map(|((l, n), y)| (l, *n, &mut y[..])).collect();
            crate::model::linear_multi(&mut jobs, n_in, &x, t);
            assert_eq!(ys, alone, "t={t}");
        }
    }

    /// The multi-token decode kernels (SDOT and, where the CPU has it, SMMLA) give every row
    /// bit-identical to the one-token kernel, for every token count.
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn multi_token_kernels_are_batch_invariant() {
        let n_out = 21usize;
        let mm = crate::kernels::cpu_has_i8mm();
        for kind in GgmlType::ALL.into_iter().filter(|k| neon::multi_kind(*k, 2).is_some()) {
            // Block-of-32 formats get a block count that is not a multiple of 4 (tail loops).
            let n_in = if kind.block_size() != 32 { 3 * QK_K } else { 3 * QK_K + 96 };
            let mut seed = 31 + kind.id() as u64;
            let m = GgufMatrix::from_bytes(kind, &random_blocks(kind, n_out * n_in / kind.block_size(), &mut seed), n_out, n_in).unwrap();
            for t in 2..=crate::ggml::neon::MULTI_MAX {
                let x: Vec<f32> = (0..t * n_in).map(|_| (lcg(&mut seed) % 2001) as f32 / 1000.0 - 1.0).collect();
                // Per-32 activations, and per 256 as well (the K-quants' kernels on those).
                for k in [false, n_in.is_multiple_of(QK_K)] {
                    let xa = crate::quant::quantize_act_with(&x, t, n_in, true, k);
                    let pairs = crate::quant::PairAct::new(&xa);
                    let mut y1 = vec![0f32; t * n_out];
                    for c in 0..t {
                        unsafe { m.rows_t1(&xa, c, y1.as_mut_ptr().add(c * n_out), 0, n_out) };
                    }
                    let bits = |v: &[f32]| v.iter().map(|f| f.to_bits()).collect::<Vec<_>>();
                    for p in [None, Some(&pairs)] {
                        if p.is_some() && !(mm && neon::multi_kind(kind, t) == Some(true)) {
                            continue;
                        }
                        let mut y = vec![0f32; t * n_out];
                        // Two row ranges, the first odd-sized (a row-pair tail inside the matrix).
                        unsafe {
                            assert!(neon::rows_multi(&m, &Act::new(&xa, 0), p, t, y.as_mut_ptr(), n_out, 0, 7));
                            assert!(neon::rows_multi(&m, &Act::new(&xa, 0), p, t, y.as_mut_ptr(), n_out, 7, n_out));
                        }
                        assert_eq!(bits(&y), bits(&y1), "{kind} t={t} k={k} smmla={}", p.is_some());
                    }
                }
            }
        }
    }

    /// Multi-token decode passes through the matmul driver (whatever kernels this target picks:
    /// NEON multi-token or column groups, the portable column groups elsewhere, token pairs) give
    /// every token bit-identical rows to a one-token pass, for every quantized type.
    #[test]
    fn multi_token_passes_are_batch_invariant() {
        crate::pool::init(3);
        let n_out = 37usize;
        for kind in GgmlType::ALL.into_iter().filter(|k| !k.is_float()) {
            let n_in = if kind.block_size() != 32 { 3 * QK_K } else { 3 * QK_K + 96 };
            let mut seed = 13 + kind.id() as u64;
            let m = GgufMatrix::from_bytes(kind, &random_blocks(kind, n_out * n_in / kind.block_size(), &mut seed), n_out, n_in).unwrap();
            let run = |x: &[f32], t: usize| {
                let mut y = vec![0f32; t * n_out];
                crate::kernels::matmul_quant_multi_at(&mut [(&m, &mut y[..])], x, t, 15);
                y.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            };
            for t in [2usize, 3, 5, 8, 9, 13, 15] {
                let x: Vec<f32> = (0..t * n_in).map(|_| (lcg(&mut seed) % 2001) as f32 / 1000.0 - 1.0).collect();
                let alone: Vec<u32> = (0..t).flat_map(|c| run(&x[c * n_in..(c + 1) * n_in], 1)).collect();
                assert_eq!(run(&x, t), alone, "{kind} t={t}");
            }
        }
    }

    /// NVFP4 (not a GGUF type of [`GgmlType::ALL`]) on the int8 kernels: the one-token kernel of
    /// this target equals the portable one and the dequantized product (up to the activations'
    /// int8 rounding), with and without a tensor-wide factor; multi-token passes give every row
    /// bit-identical to a one-token pass.
    #[test]
    fn nvfp4_int8_kernels() {
        // (The kernels' own rounding, whatever `OXINFER_ACT_PLANES` says.)
        let _one = crate::quant::act_planes_scope(crate::quant::ActPlanes::ONE);
        crate::pool::init(3);
        assert_eq!(GgmlType::from_id(40), Some(GgmlType::NVFP4));
        let (n_out, n_in) = (19usize, 5 * 64);
        let mut seed = 77u64;
        let mut bytes: Vec<u8> = (0..n_out * n_in / 64 * 36).map(|_| lcg(&mut seed) as u8).collect();
        for b in bytes.as_chunks_mut::<36>().0 {
            for s in &mut b[..4] {
                // Finite scales, around 1 (exponents 5..9 of 15).
                *s = ((5 + lcg(&mut seed) % 5) << 3) as u8 | (lcg(&mut seed) & 7) as u8;
            }
        }
        for factor in [None, Some(0.37f32)] {
            let mut m = GgufMatrix::from_bytes(GgmlType::NVFP4, &bytes, n_out, n_in).unwrap();
            if let Some(f) = factor {
                m.set_factor(f).unwrap();
            }
            let mut w = vec![0f32; n_out * n_in];
            m.dequantize_rows(0, n_out, &mut w);
            for t in [1usize, 2, 5, 9] {
                let x: Vec<f32> = (0..t * n_in).map(|_| (lcg(&mut seed) % 2001) as f32 / 1000.0 - 1.0).collect();
                let xa = crate::quant::quantize_act(&x, t, n_in);
                let mut y1 = vec![0f32; t * n_out];
                for c in 0..t {
                    unsafe { m.rows_t1(&xa, c, y1.as_mut_ptr().add(c * n_out), 0, n_out) };
                    for r in 0..n_out {
                        let exact: f32 = (0..n_in).map(|i| w[r * n_in + i] * x[c * n_in + i]).sum();
                        let mag: f32 = (0..n_in).map(|i| (w[r * n_in + i] * x[c * n_in + i]).abs()).sum();
                        let got = y1[c * n_out + r];
                        // (The activations are rounded to int8 per 32: under 1% of each product.)
                        assert!((got - exact).abs() <= 0.01 * mag + 1e-3, "row {r}: {got} vs {exact} (of {mag})");
                        let x1 = Act::new(&xa, c);
                        let mut portable = unsafe { dot_row_generic::<1>(GgmlType::NVFP4, m.row(r), &x1)[0] };
                        if let Some(f) = factor {
                            portable *= f;
                        }
                        assert!(
                            (got - portable).abs() <= 1e-4 * (1.0 + got.abs()),
                            "row {r}: {got} vs portable {portable}"
                        );
                    }
                }
                if t > 1 {
                    let mut y = vec![0f32; t * n_out];
                    crate::kernels::matmul_quant_multi_at(&mut [(&m, &mut y[..])], &x, t, 15);
                    let bits = |v: &[f32]| v.iter().map(|f| f.to_bits()).collect::<Vec<_>>();
                    assert_eq!(bits(&y), bits(&y1), "t={t} factor={factor:?}");
                }
                // Two and three activation planes: each token's one-token bits, and the
                // dequantized product.
                for (np, tol) in [(2usize, 2e-4f32), (3, 2e-5)] {
                    let _planes = crate::quant::act_planes_scope(crate::quant::ActPlanes::all(np));
                    let mut y = vec![0f32; t * n_out];
                    crate::kernels::matmul_quant_multi_at(&mut [(&m, &mut y[..])], &x, t, 15);
                    for c in 0..t {
                        let mut yc = vec![0f32; n_out];
                        crate::kernels::matmul_quant_multi_at(&mut [(&m, &mut yc[..])], &x[c * n_in..(c + 1) * n_in], 1, 15);
                        let bits = |v: &[f32]| v.iter().map(|f| f.to_bits()).collect::<Vec<_>>();
                        assert_eq!(bits(&y[c * n_out..(c + 1) * n_out]), bits(&yc), "t={t} token {c}, {np} planes");
                        for r in 0..n_out {
                            let exact: f32 = (0..n_in).map(|i| w[r * n_in + i] * x[c * n_in + i]).sum();
                            let mag: f32 = (0..n_in).map(|i| (w[r * n_in + i] * x[c * n_in + i]).abs()).sum();
                            let got = yc[r];
                            assert!(
                                (got - exact).abs() <= tol * mag + 1e-4,
                                "{np} planes, row {r}: {got} vs {exact} (of {mag})"
                            );
                        }
                    }
                }
            }
        }
    }

    /// The portable dot product (used where no SIMD kernel exists) against the reference, also on
    /// targets where the matmul driver would pick a NEON kernel.
    #[test]
    fn portable_dot_matches_reference() {
        let (n_out, n_in, t) = (5usize, 2 * QK_K, 3usize);
        for kind in GgmlType::ALL.into_iter().filter(|k| !k.is_float()) {
            let mut seed = 5 + kind.id() as u64;
            let m = GgufMatrix::from_bytes(kind, &random_blocks(kind, n_out * n_in / kind.block_size(), &mut seed), n_out, n_in).unwrap();
            let x: Vec<f32> = (0..t * n_in).map(|_| (lcg(&mut seed) % 2001) as f32 / 1000.0 - 1.0).collect();
            let xa = crate::quant::quantize_act(&x, t, n_in);
            let act = Act::new(&xa, 0);
            let mut y = vec![0f32; t * n_out];
            for r in 0..n_out {
                let o = unsafe { dot_row_generic::<3>(kind, m.row(r), &act) };
                for c in 0..t {
                    y[c * n_out + r] = o[c];
                }
            }
            check(&format!("{kind} portable"), &y, &int8_reference_as(&m, &x, t, false), 1e-4);
        }
    }

    /// Decode (t = 1..4, int8 activations: NEON and portable kernels), prefill (t >= 8, f32 GEMM)
    /// and grouped matmuls against references, for every type.
    #[test]
    fn gguf_matmuls_match_reference() {
        // (The kernels' own rounding, whatever `OXINFER_ACT_PLANES` says.)
        let _one = crate::quant::act_planes_scope(crate::quant::ActPlanes::ONE);
        crate::pool::init(3);
        let n_out = 21usize;
        for kind in GgmlType::ALL {
            // Block-of-32 formats get a block count that is not a multiple of 4 (tail loops).
            let n_in = if kind.block_size() != 32 { 3 * QK_K } else { 3 * QK_K + 96 };
            let mut seed = 77 + kind.id() as u64;
            let raw = random_blocks(kind, n_out * n_in / kind.block_size(), &mut seed);
            let m = GgufMatrix::from_bytes(kind, &raw, n_out, n_in).unwrap();
            let mut wf = vec![0f32; n_out * n_in];
            m.dequantize_rows(0, n_out, &mut wf);
            for t in [1usize, 2, 3, 4, 5, 8, 11] {
                let x: Vec<f32> = (0..t * n_in).map(|_| (lcg(&mut seed) % 2001) as f32 / 1000.0 - 1.0).collect();
                // (`decode_max_tokens` is this test thread's own: 7.)
                let yr = if t > crate::kernels::decode_max_tokens() || kind.is_float() {
                    f32_reference(&wf, n_out, n_in, &x, t)
                } else {
                    int8_reference(&m, &x, t)
                };
                let mut y = vec![0f32; t * n_out];
                matmul_quant_multi(&mut [(&m, &mut y[..])], &x, t);
                check(&format!("{kind} t={t}"), &y, &yr, 1e-4);
                // Sanity check of the int8 path against the exact product.
                check(&format!("{kind} t={t} vs f32"), &y, &f32_reference(&wf, n_out, n_in, &x, t), 3e-2);
            }
            // Grouped (MoE) prefill: two experts of this type over 8 + 16 tokens.
            let m2 = GgufMatrix::from_bytes(kind, &random_blocks(kind, n_out * n_in / kind.block_size(), &mut seed), n_out, n_in).unwrap();
            let mut wf2 = vec![0f32; n_out * n_in];
            m2.dequantize_rows(0, n_out, &mut wf2);
            let x: Vec<f32> = (0..24 * n_in).map(|_| (lcg(&mut seed) % 2001) as f32 / 1000.0 - 1.0).collect();
            let mut y = vec![0f32; 24 * n_out];
            crate::kernels::matmul_quant_grouped(&[&m, &m2], &[(0, 8), (8, 16)], &x, &mut y);
            let mut yr = f32_reference(&wf, n_out, n_in, &x[..8 * n_in], 8);
            yr.extend(f32_reference(&wf2, n_out, n_in, &x[8 * n_in..], 16));
            check(&format!("{kind} grouped"), &y, &yr, 1e-4);
        }
    }

    /// Decode passes of 2 to 15 tokens give every token the bits of its one-token pass, for every
    /// quantized type (on x86-64 with AVX-512 VNNI: the kernels that hold the tokens in the lanes
    /// of a register, four rows at a time and the rest one by one, over more inputs than they
    /// unpack at once).
    #[test]
    fn decode_tokens_have_one_token_bits() {
        // (The kernels' own rounding, whatever `OXINFER_ACT_PLANES` says.)
        let _one = crate::quant::act_planes_scope(crate::quant::ActPlanes::ONE);
        crate::pool::init(3);
        crate::kernels::set_decode_max_tokens(15);
        let n_out = 23usize;
        for kind in GgmlType::ALL {
            if kind.is_float() {
                continue;
            }
            let n_in = if kind.block_size() != 32 { 9 * QK_K } else { 9 * QK_K + 96 };
            let mut seed = 1234 + kind.id() as u64;
            let raw = random_blocks(kind, n_out * n_in / kind.block_size(), &mut seed);
            let m = GgufMatrix::from_bytes(kind, &raw, n_out, n_in).unwrap();
            for t in [2usize, 3, 4, 7, 8, 9, 15] {
                // (Some tokens much larger than others: their scales differ.)
                let x: Vec<f32> = (0..t * n_in)
                    .map(|i| ((lcg(&mut seed) % 2001) as f32 / 1000.0 - 1.0) * (1 + (i / n_in) % 3) as f32)
                    .collect();
                let mut y = vec![0f32; t * n_out];
                matmul_quant_multi(&mut [(&m, &mut y[..])], &x, t);
                for c in 0..t {
                    let xc = &x[c * n_in..(c + 1) * n_in];
                    let mut y1 = vec![0f32; n_out];
                    matmul_quant_multi(&mut [(&m, &mut y1[..])], xc, 1);
                    let got: Vec<u32> = y[c * n_out..(c + 1) * n_out].iter().map(|v| v.to_bits()).collect();
                    let want: Vec<u32> = y1.iter().map(|v| v.to_bits()).collect();
                    assert_eq!(got, want, "{kind}, token {c} of {t}");
                    // And the one-token kernels (x86-64: four rows at a time, then the rest)
                    // have the portable kernel's (on per-32 activations: those per 256 have
                    // the reference of `gguf_matmuls_match_reference`).
                    #[cfg(not(target_arch = "aarch64"))]
                    if !(m.q8k() && crate::quant::want_q8k(n_in)) {
                        let xa = crate::quant::quantize_act(xc, 1, n_in);
                        let act = Act::new(&xa, 0);
                        let portable: Vec<u32> = (0..n_out)
                            .map(|r| unsafe { dot_row_generic::<1>(kind, m.row(r), &act) }[0].to_bits())
                            .collect();
                        assert_eq!(want, portable, "{kind}, token {c} of {t}: portable kernel");
                    }
                }
            }
        }
    }

    /// Activations in two and three int8 planes ([`crate::quant::ActPlanes`]): every quantized
    /// type's decode products are then the float products of what the weights dequantize to (to
    /// 1e-4 of the outputs' scale and to float rounding; one plane is 2e-3 to 3e-2 away), and a
    /// pass of 2 to 15 tokens still gives every token the bits of its one-token pass.
    #[test]
    fn activation_planes_are_nearly_exact() {
        crate::pool::init(3);
        crate::kernels::set_decode_max_tokens(15);
        let n_out = 23usize;
        let mut worst = [0f32; 4];
        for kind in GgmlType::ALL {
            if kind.is_float() {
                continue;
            }
            let n_in = if kind.block_size() != 32 { 3 * QK_K } else { 3 * QK_K + 96 };
            let mut seed = 4321 + kind.id() as u64;
            let raw = random_blocks(kind, n_out * n_in / kind.block_size(), &mut seed);
            let m = GgufMatrix::from_bytes(kind, &raw, n_out, n_in).unwrap();
            let mut wf = vec![0f32; n_out * n_in];
            m.dequantize_rows(0, n_out, &mut wf);
            for t in [1usize, 2, 3, 7, 8, 9, 15] {
                // (Heavy tails: a few values far larger than their block's others.)
                let x: Vec<f32> = (0..t * n_in)
                    .map(|i| {
                        let v = (lcg(&mut seed) % 2001) as f32 / 1000.0 - 1.0;
                        if i % 13 == 0 { 9.0 * v } else { v * v * v }
                    })
                    .collect();
                let yr = f32_reference(&wf, n_out, n_in, &x, t);
                let far = |y: &[f32]| {
                    let scale = yr.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-3);
                    y.iter().zip(&yr).fold(0f32, |m, (a, b)| m.max((a - b).abs())) / scale
                };
                for (np, tol) in [(1, 1e-1), (2, 2e-4), (3, 2e-5)] {
                    let _planes = crate::quant::act_planes_scope(crate::quant::ActPlanes::all(np));
                    let mut y = vec![0f32; t * n_out];
                    matmul_quant_multi(&mut [(&m, &mut y[..])], &x, t);
                    // The same bits with a buffer for one token's rows, and for one row.
                    if np > 1 && t > 1 {
                        let bits = |v: &[f32]| v.iter().map(|f| f.to_bits()).collect::<Vec<_>>();
                        // And with the rows a token at a time, and in runs of 16 and of 6.
                        for runs in [0usize, 16, 6] {
                            let before = crate::kernels::PLANE_RUNS.swap(runs + 1, std::sync::atomic::Ordering::Relaxed);
                            let mut yn = vec![0f32; t * n_out];
                            matmul_quant_multi(&mut [(&m, &mut yn[..])], &x, t);
                            crate::kernels::PLANE_RUNS.store(before, std::sync::atomic::Ordering::Relaxed);
                            assert_eq!(bits(&yn), bits(&y), "{kind} t={t}, {np} planes, runs of {runs}");
                        }
                        for cap in [np * n_out, n_out] {
                            let before = crate::kernels::PLANES_TMP_MAX.swap(cap, std::sync::atomic::Ordering::Relaxed);
                            let mut yn = vec![0f32; t * n_out];
                            matmul_quant_multi(&mut [(&m, &mut yn[..])], &x, t);
                            crate::kernels::PLANES_TMP_MAX.store(before, std::sync::atomic::Ordering::Relaxed);
                            assert_eq!(bits(&yn), bits(&y), "{kind} t={t}, {np} planes, a buffer of {cap}");
                        }
                    }
                    for c in 0..t {
                        let mut yc = vec![0f32; n_out];
                        matmul_quant_multi(&mut [(&m, &mut yc[..])], &x[c * n_in..(c + 1) * n_in], 1);
                        let got: Vec<u32> = y[c * n_out..(c + 1) * n_out].iter().map(|v| v.to_bits()).collect();
                        let want: Vec<u32> = yc.iter().map(|v| v.to_bits()).collect();
                        assert_eq!(got, want, "{kind}, token {c} of {t}, {np} planes");
                    }
                    assert!(far(&y) < tol, "{kind} t={t}: {np} planes {:.1e} from the float product", far(&y));
                    worst[np] = worst[np].max(far(&y));
                }
            }
        }
        eprintln!(
            "[int8 activation planes, of the float products' scale: one {:.1e}, two {:.1e}, three {:.1e}]",
            worst[1], worst[2], worst[3]
        );
    }

    /// Interleaved matrices ([`repack`]) give every output bit-identical to the plain matrix's:
    /// the one-token kernel (whole groups and row ranges that cut groups), 2-4 token tiles,
    /// multi-token passes of every width, the matmul driver (decode and prefill GEMMs), and the
    /// dequantizers and int8 unpackers the prefill GEMMs read.
    #[test]
    fn interleaved_rows_match_plain() {
        crate::pool::init(3);
        let bits = |v: &[f32]| v.iter().map(|f| f.to_bits()).collect::<Vec<_>>();
        for kind in [GgmlType::Q8_0, GgmlType::Q4_0, GgmlType::Q4_K, GgmlType::Q5_K, GgmlType::Q6_K] {
            // Block counts with and without a tail of the steps of four.
            for (n_out, n_in) in [(24usize, 8 * 32), (40, 13 * 32), (8, 3 * 32)] {
                let n_in = if kind.block_size() == QK_K {
                    (n_in / 32usize).div_ceil(4) * QK_K
                } else {
                    n_in
                };
                let mut seed = 101 + n_in as u64;
                let raw = random_blocks(kind, n_out * n_in / kind.block_size(), &mut seed);
                let m = GgufMatrix::from_bytes(kind, &raw, n_out, n_in).unwrap();
                let x4 = m.to_interleaved().unwrap();
                assert!(x4.x4);
                for r in 0..n_out {
                    assert_eq!(x4.plain_row(r), m.plain_row(r), "row {r}");
                }
                let (mut a, mut b) = (vec![0f32; n_out * n_in], vec![0f32; n_out * n_in]);
                m.dequantize_rows(0, n_out, &mut a);
                x4.dequantize_rows(0, n_out, &mut b);
                assert_eq!(bits(&a), bits(&b), "{kind} dequantize_rows");
                // Rows that cut the groups of four (whole groups and single rows).
                let mut c = vec![0f32; (n_out - 4) * n_in];
                x4.dequantize_rows(3, n_out - 1, &mut c);
                assert_eq!(bits(&c), bits(&a[3 * n_in..(n_out - 1) * n_in]), "{kind} dequantize_rows 3..");
                let k = (if n_in > kind.block_size() { kind.block_size() } else { 0 }, n_in);
                let (mut a, mut b) = (vec![0f32; 5 * (k.1 - k.0)], vec![0f32; 5 * (k.1 - k.0)]);
                assert!(m.dequantize_block(3, 8, k.0, k.1, &mut a));
                assert!(x4.dequantize_block(3, 8, k.0, k.1, &mut b));
                assert_eq!(bits(&a), bits(&b), "{kind} dequantize_block");
                #[cfg(target_arch = "aarch64")]
                if let Some(lay) = m.i8_layout() {
                    assert_eq!(x4.i8_layout(), Some(lay));
                    let bpr = n_in / 32;
                    for r in 0..n_out {
                        let (mut q0, mut q1) = (vec![0i8; n_in], vec![0i8; n_in]);
                        let (mut d0, mut d1) = (vec![0f32; bpr], vec![0f32; bpr]);
                        let (mut m0, mut m1) = (vec![0f32; bpr], vec![0f32; bpr]);
                        let (mut s0, mut s1) = (vec![0i32; n_in / 16], vec![0i32; n_in / 16]);
                        unsafe {
                            m.unpack_row_i8(r, q0.as_mut_ptr(), d0.as_mut_ptr(), m0.as_mut_ptr(), s0.as_mut_ptr());
                            x4.unpack_row_i8(r, q1.as_mut_ptr(), d1.as_mut_ptr(), m1.as_mut_ptr(), s1.as_mut_ptr());
                        }
                        assert_eq!(
                            (q0, bits(&d0), bits(&m0), s0),
                            (q1, bits(&d1), bits(&m1), s1),
                            "{kind} unpack_row_i8 row {r}"
                        );
                    }
                    // The int8 GEMM's four-row tiles, straight from the groups (the formats
                    // without offsets or scales per 16).
                    assert!(!unsafe { m.fill_tile4(0, std::ptr::null_mut(), std::ptr::null_mut()) });
                    for r in (0..n_out).step_by(4).filter(|_| !lay.min32 && !lay.sc16) {
                        let (mut tq, mut td) = (vec![0i8; bpr * 128], vec![0f32; bpr * 4]);
                        assert!(unsafe { x4.fill_tile4(r, tq.as_mut_ptr(), td.as_mut_ptr()) });
                        for i in 0..4 {
                            let (mut q, mut d) = (vec![0i8; n_in], vec![0f32; bpr]);
                            let (mut mn, mut sc) = (vec![0f32; bpr], vec![0i32; n_in / 16]);
                            unsafe { m.unpack_row_i8(r + i, q.as_mut_ptr(), d.as_mut_ptr(), mn.as_mut_ptr(), sc.as_mut_ptr()) };
                            for b in 0..bpr {
                                assert_eq!(td[4 * b + i].to_bits(), d[b].to_bits(), "{kind} tile scale");
                                for e in 0..32 {
                                    assert_eq!(tq[b * 128 + 16 * (e / 4) + 4 * i + e % 4], q[32 * b + e], "{kind} tile value");
                                }
                            }
                        }
                    }
                }
                for t in 1..=16usize {
                    let x: Vec<f32> = (0..t * n_in).map(|_| (lcg(&mut seed) % 2001) as f32 / 1000.0 - 1.0).collect();
                    // Activations per 32, and per 256 too (the K-quants' kernels on those).
                    for k in [false, n_in.is_multiple_of(QK_K)] {
                        let xa = crate::quant::quantize_act_with(&x, t, n_in, true, k);
                        let mut y0 = vec![0f32; t * n_out];
                        for c in 0..t {
                            unsafe { m.rows_t1(&xa, c, y0.as_mut_ptr().add(c * n_out), 0, n_out) };
                        }
                        // One token at a time, in ranges that cut groups of four.
                        let mut y1 = vec![0f32; t * n_out];
                        for c in 0..t {
                            for (r0, r1) in [(0, 3), (3, 9.min(n_out)), (9.min(n_out), n_out)] {
                                unsafe { x4.rows_t1(&xa, c, y1.as_mut_ptr().add(c * n_out), r0, r1) };
                            }
                        }
                        assert_eq!(bits(&y1), bits(&y0), "{kind} [{n_out}, {n_in}] t={t} k={k} rows_t1");
                        if (2..=4).contains(&t) {
                            let mut y2 = vec![0f32; t * n_out];
                            unsafe { x4.rows_tc(&xa, 0, t, y2.as_mut_ptr(), 1, n_out) };
                            unsafe { x4.rows_tc(&xa, 0, t, y2.as_mut_ptr(), 0, 1) };
                            assert_eq!(bits(&y2), bits(&y0), "{kind} t={t} k={k} rows_tc");
                        }
                        if t >= 2 {
                            let pairs = crate::quant::PairAct::new(&xa);
                            let mut y3 = vec![0f32; t * n_out];
                            unsafe {
                                assert!(x4.rows_multi(&xa, Some(&pairs), t, y3.as_mut_ptr(), 0, 7));
                                assert!(x4.rows_multi(&xa, Some(&pairs), t, y3.as_mut_ptr(), 7, n_out));
                            }
                            assert_eq!(bits(&y3), bits(&y0), "{kind} t={t} k={k} rows_multi");
                        }
                    }
                    // The driver: decode kernels up to 16 tokens, prefill GEMMs past 4.
                    for decode_max in [16usize, 4] {
                        let (mut ya, mut yb) = (vec![0f32; t * n_out], vec![0f32; t * n_out]);
                        crate::kernels::matmul_quant_multi_at(&mut [(&m, &mut ya[..])], &x, t, decode_max);
                        crate::kernels::matmul_quant_multi_at(&mut [(&x4, &mut yb[..])], &x, t, decode_max);
                        assert_eq!(bits(&yb), bits(&ya), "{kind} t={t} driver decode_max={decode_max}");
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod e8m0_tests {
    use super::*;
    use crate::kernels::matmul_quant_multi;

    /// E8M0 bytes decoded in the kernels give the bits of their f32 expansion (the loaders'
    /// `2^(e - 127)`, NaN for 255): the byte itself, dequantized rows, and matmuls of 1 and 40
    /// tokens.
    #[test]
    fn e8m0_scales_match_f32_expansion() {
        for b in 0..=255u8 {
            let want = if b == 255 { f32::NAN } else { (2f32).powi(b as i32 - 127) };
            assert_eq!(e8m0_to_f32(b).to_bits(), want.to_bits(), "byte {b}");
        }
        crate::pool::init(4);
        let (n_out, n_in) = (70usize, 256usize);
        let mut seed = 3u64;
        let mut next = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) as u32
        };
        // Finite E4M3 bytes (no 0x7f / 0xff) and exponents around 1 (some extreme ones).
        let data: Vec<u8> = (0..n_out * n_in)
            .map(|_| {
                let b = (next() & 0xFF) as u8;
                if b & 0x7F == 0x7F { b & 0xF0 } else { b }
            })
            .collect();
        let e8: Vec<u8> = (0..n_out * n_in / 32)
            .map(|i| match i % 37 {
                0 => 0,
                1 => 1,
                2 => 250,
                _ => 120 + (next() % 14) as u8,
            })
            .collect();
        let f: Vec<f32> = e8.iter().map(|&b| (2f32).powi(b as i32 - 127)).collect();
        let pv = |v: &[u8]| {
            let mut p = crate::quant::PageVec::<u8>::zeroed(v.len());
            p.copy_from_slice(v);
            p
        };
        let mut fs = crate::quant::PageVec::<f32>::zeroed(f.len());
        fs.copy_from_slice(&f);
        let a = GgufMatrix::fp8(pv(&data).into(), fs.into(), n_out, n_in, (1, 32)).unwrap();
        let b = GgufMatrix::fp8_e8m0(pv(&data).into(), pv(&e8).into(), n_out, n_in, (1, 32)).unwrap();
        let (mut da, mut db) = (vec![0f32; n_out * n_in], vec![0f32; n_out * n_in]);
        a.dequantize_rows(0, n_out, &mut da);
        b.dequantize_rows(0, n_out, &mut db);
        assert!(da.iter().zip(&db).all(|(x, y)| x.to_bits() == y.to_bits()), "dequantized rows");
        for t in [1usize, 40] {
            let x: Vec<f32> = (0..t * n_in).map(|i| ((i * 7919) % 2001) as f32 / 1000.0 - 1.0).collect();
            let (mut ya, mut yb) = (vec![0f32; t * n_out], vec![0f32; t * n_out]);
            matmul_quant_multi(&mut [(&a, &mut ya[..])], &x, t);
            matmul_quant_multi(&mut [(&b, &mut yb[..])], &x, t);
            assert!(ya.iter().zip(&yb).all(|(x, y)| x.to_bits() == y.to_bits()), "{t} tokens");
        }
    }
}
